"""Performance boosting of the FR3 (PD + gravity compensation in Gazebo) around cylindrical obstacles.

Same structure as experiments/minimal_example/run.py:
  1. dataset: process-noise rollouts w collected in Gazebo (dataset.pt), split into train / validation;
  2. plant: FrankaSystem (franka_sys.py), PD closed loop with joint 7 locked;
  3. controller: PerfBoostController with the DeepSSM of Massai et al. (SSM_MASSAI);
  4. loss: FrankaLoss (LQ + log barriers on the distances from the cylinders), optionally inside the
     Sinkhorn DRO loss with a fixed lambda;
  5. training with Adam (PerfBoostController.fit);
  6. evaluation on train and validation rollouts: loss and number of collisions with the cylinders.

Run from the thesis root:  .venv/bin/python DRO_PB_via_SSM/plants/franka/run.py [--epochs 50] [--dro True]
"""
import argparse
import logging
import os
import sys as _sys
from datetime import datetime

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import torch
from torch.utils.data import DataLoader

HERE = os.path.dirname(os.path.abspath(__file__))
BASE_DIR = os.path.dirname(os.path.dirname(HERE))
_sys.path.insert(1, BASE_DIR)

from config import device
from plants.franka import FrankaSystem, load_dataset
from controllers.PB_controller import PerfBoostController
from loss_functions import FrankaLoss, SinkhornDROLoss
from assistive_functions import WrapLogger


def str2bool(v):
    return str(v).lower() in ('true', '1', 'yes')


# ----- Configuration -----
parser = argparse.ArgumentParser(description='Performance boosting of the FR3 around cylinders.')
parser.add_argument('--random-seed', type=int, default=5)
parser.add_argument('--num-threads', type=int, default=4, help='CPU threads used by torch (16 available).')
parser.add_argument('--run-name', type=str, default=None)
parser.add_argument('--init-from', type=str, default=None,
                    help='saved_results folder of a previous run: start from its controller (and Adam state, if saved).')
# dataset
parser.add_argument('--num-rollouts', type=int, default=30, help='rollouts of dataset.pt used (train + validation).')
parser.add_argument('--validation-frac', type=float, default=0.25)
parser.add_argument('--substeps', type=int, default=10,
                    help='PD steps (1 ms) per PB step: 10 -> PB at 100 Hz (dataset_100Hz.pt), 1 -> 1 kHz (dataset.pt).')
parser.add_argument('--horizon', type=float, default=3.0,
                    help='[s] rollout horizon: the noise sequences are cut or padded with w = 0 at the end.')
# controller
parser.add_argument('--dim-internal', type=int, default=8, help='width of the SSM stages.')
parser.add_argument('--output-amplification', type=float, default=5.0)
parser.add_argument('--massai-gamma', type=float, default=1000.0, help='prescribed L2 bound of M (None: no certificate).')
parser.add_argument('--zero-input-after-w0', type=str2bool, default=False,
                    help='switch: M receives only the reconstructed w_0, then zeros (open loop).')
parser.add_argument('--saturate-u', type=str2bool, default=True,
                    help='smooth saturation u = u_max tanh(v / u_max) of the PB torque at the URDF effort limits.')
# loss
parser.add_argument('--q-weight', type=float, default=1.0)
parser.add_argument('--dq-weight', type=float, default=0.1)
parser.add_argument('--alpha-u', type=float, default=1e-3)
parser.add_argument('--alpha-obst', type=float, default=10.0)
parser.add_argument('--act-dist', type=float, default=0.08,
                    help='[m] activation distance of the obstacle barrier from the (enlarged) cylinder surface; '
                         '< 0.097 so that the barrier is zero in q0 and q_d.')
parser.add_argument('--obstacle-centers', type=float, nargs='+', default=[0.217082, 0.217082, 0.217082, -0.217082],
                    help='[m] x1 y1 x2 y2 ...: axes of the cylinders (worlds/default.sdf of franka_ros2).')
parser.add_argument('--obstacle-radius', type=float, default=0.12,
                    help='[m] cylinder radius (0.03 in Gazebo) + margin for the thickness of the links.')
parser.add_argument('--barrier-delta', type=float, default=1e-3)
parser.add_argument('--points-per-segment', type=int, default=4,
                    help='points checked by the barrier on each segment O_i-O_i+1 of the kinematic chain, i = 2..6 '
                         '(2: frame origins O3..O7 and midpoints, 10 points; 4: also the midpoints between them, 20).')
parser.add_argument('--alpha-jl', type=float, default=1000.0, help='weight of the joint-limit penalty.')
parser.add_argument('--jl-margin', type=float, default=0.1, help='[rad] the penalty starts jl_margin before the URDF limits.')
# Sinkhorn DRO (fixed lambda)
parser.add_argument('--dro', type=str2bool, default=False, help='Sinkhorn DRO loss (True) or nominal loss (False).')
parser.add_argument('--sinkhorn-lambda', type=float, default=5e5)
parser.add_argument('--sinkhorn-eps', type=float, default=1e-4)
parser.add_argument('--sinkhorn-level', type=int, default=2)
parser.add_argument('--sinkhorn-estimator', type=str, default='SG', choices=['SG', 'RT-MLMC'])
parser.add_argument('--sinkhorn-reference', type=str, default='lebesgue', choices=['lebesgue', 'gaussian'])
# optimizer
parser.add_argument('--batch-size', type=int, default=5)
parser.add_argument('--epochs', type=int, default=200)
parser.add_argument('--lr', type=float, default=2e-3)
parser.add_argument('--log-epoch', type=int, default=None, help='default: epochs / 10.')
parser.add_argument('--return-best', type=str2bool, default=True)
parser.add_argument('--early-stopping', type=str2bool, default=True)
parser.add_argument('--n-logs-no-change', type=int, default=5)
parser.add_argument('--tol-percentage', type=float, default=0.05)
args = parser.parse_args()
args.log_epoch = args.log_epoch or max(1, args.epochs // 10)
torch.set_num_threads(args.num_threads)
torch.manual_seed(args.random_seed)

# ----- SET UP LOGGER -----
now = datetime.now().strftime("%m_%d_%H_%M_%S")
run_name = args.run_name if args.run_name is not None else 'perf_boost_franka_' + ('dro' if args.dro else 'nominal')
save_folder = os.path.join(HERE, 'saved_results', run_name + '_' + now)
os.makedirs(save_folder)
logging.basicConfig(filename=os.path.join(save_folder, 'log'), format='%(asctime)s %(message)s', filemode='w')
logger = logging.getLogger('perf_boost_franka')
logger.setLevel(logging.DEBUG)
logger = WrapLogger(logger)
logger.info('[INFO] arguments: ' + ', '.join('%s=%s' % (k, v) for k, v in vars(args).items()))

# ------------ 1. Dataset ------------
sys = FrankaSystem(substeps=args.substeps).to(device)    # one step = substeps Euler steps of 1 ms
dataset_file = 'dataset.pt' if args.substeps == 1 else 'dataset_%iHz.pt' % round(1 / sys.dt_pb)
data = load_dataset(os.path.join(HERE, dataset_file))[:args.num_rollouts].to(device)  # (N, T, state_dim), w_0 = x_0 - xbar
# horizon: the collected rollouts end when the PD alone reaches the set-point (~1.2 s); after that w = 0
n_steps = int(round(args.horizon / sys.dt_pb))
if n_steps > data.shape[1]:
    data = torch.cat((data, data.new_zeros(data.shape[0], n_steps - data.shape[1], data.shape[2])), dim=1)
data = data[:, :n_steps]
perm = torch.randperm(data.shape[0])
n_valid = int(args.validation_frac * data.shape[0])
valid_data, train_data = data[perm[:n_valid]], data[perm[n_valid:]]
train_dataloader = DataLoader(train_data, batch_size=args.batch_size, shuffle=True)
logger.info('[INFO] dataset %s: %i train and %i validation rollouts of %i steps (PB at %i Hz, horizon %.2f s)'
            % (dataset_file, train_data.shape[0], valid_data.shape[0], data.shape[1], round(1 / sys.dt_pb), args.horizon))

# ------------ 2. Plant ------------
# FrankaSystem (sys) is built in section 1: its PB sampling time selects the dataset

# ------------ 3. Controller ------------
def build_controller():
    return PerfBoostController(noiseless_forward=sys.noiseless_forward,
                               input_init=sys.x_init,
                               output_init=sys.u_init,
                               nn_type='SSM_MASSAI',
                               output_amplification=args.output_amplification,
                               zero_input_after_w0=args.zero_input_after_w0,
                               # effort limits of the active joints (87 Nm joints 1-4, 12 Nm joints 5-6)
                               output_saturation=torch.tensor(sys.model.effortLimit) if args.saturate_u else None,
                               # DeepSSM of Massai et al. (controllers/ssm_massai.py)
                               massai_param='l2ru',
                               massai_d_model=args.dim_internal,
                               massai_d_state=args.dim_internal,
                               massai_n_layers=2,
                               massai_gamma=args.massai_gamma,
                               massai_train_gamma=True,
                               massai_ff='LGLU2',
                               massai_scale=1.0,
                               massai_d_hidden=4,
                               massai_nl_layers=3,
                               massai_init='eye',
                               massai_mode='loop',
                               ).to(device)


ctl = build_controller()
logger.info('[INFO] controller: SSM_MASSAI with %i parameters' % ctl.num_params)
optimizer_state = None
if args.init_from is not None:
    init_dir = args.init_from if os.path.isabs(args.init_from) else os.path.join(HERE, 'saved_results', args.init_from)
    ctl.emme.load_state_dict(torch.load(os.path.join(init_dir, 'trained_controller.pt'), map_location=device))
    if os.path.isfile(os.path.join(init_dir, 'optimizer.pt')):
        optimizer_state = torch.load(os.path.join(init_dir, 'optimizer.pt'), map_location=device)
    logger.info('[INFO] controller initialized from %s (Adam state %s)'
                % (init_dir, 'loaded' if optimizer_state is not None else 'not available: new optimizer'))


class ZeroController:
    """Pre-stabilizing PD controller only (u = 0)."""
    def reset(self):
        pass

    def __call__(self, x):
        return torch.zeros(x.shape[0], 1, sys.in_dim, dtype=x.dtype, device=x.device)


# ------------ 4. Loss ------------
loss_fn = FrankaLoss(
    xbar=sys.xbar, q_weight=args.q_weight, dq_weight=args.dq_weight, alpha_u=args.alpha_u,
    alpha_obst=args.alpha_obst, act_dist=args.act_dist, barrier_delta=args.barrier_delta,
    obstacle_center=torch.tensor(args.obstacle_centers).reshape(-1, 2).tolist(),
    obstacle_radius=args.obstacle_radius, alpha_jl=args.alpha_jl, jl_margin=args.jl_margin,
    points_per_segment=args.points_per_segment,
)
train_loss_fn = SinkhornDROLoss(
    base_loss=loss_fn, lam=args.sinkhorn_lambda, eps=args.sinkhorn_eps, level=args.sinkhorn_level,
    estimator=args.sinkhorn_estimator, reference=args.sinkhorn_reference,
) if args.dro else loss_fn


def evaluate(controller, eval_data, name):
    """Loss and collisions with the cylinders on the given rollouts."""
    with torch.no_grad():
        x_log, _, u_log = sys.rollout(controller=controller, data=eval_data, train=False)
        loss = loss_fn(x_log, u_log).item()
    n_steps, n_rollouts = loss_fn.count_collisions(x_log)
    n_jl_steps, n_jl_rollouts = loss_fn.count_joint_limit_violations(x_log)
    surface_dist = (loss_fn.distance_sq(x_log).sqrt() - loss_fn.obstacle_radius).amin()
    logger.info('    %-32s loss = %.4f -- collisions: %i time steps in %i/%i rollouts -- min distance from the surface = %.4f m'
                ' -- joint limits exceeded: %i time steps in %i rollouts -- max |u| = %.1f Nm'
                % (name, loss, n_steps, n_rollouts, eval_data.shape[0], surface_dist,
                   n_jl_steps, n_jl_rollouts, u_log.abs().max()))
    return x_log, u_log


logger.info('\n[INFO] before training')
x_pd, _ = evaluate(ZeroController(), valid_data, 'PD only (u = 0), validation')
evaluate(ctl, valid_data, ('initial PB (loaded)' if args.init_from else 'untrained PB') + ', validation')

# ------------ 5. Training ------------
ctl.fit(
    sys=sys, train_dataloader=train_dataloader, valid_data=valid_data,
    lr=args.lr, loss_fn=train_loss_fn, epochs=args.epochs, log_epoch=args.log_epoch,
    return_best=args.return_best, logger=logger, early_stopping=args.early_stopping,
    n_logs_no_change=args.n_logs_no_change, tol_percentage=args.tol_percentage,
    optimizer_state=optimizer_state,
)

# ------ 6. Save and evaluate the trained model ------
torch.save(ctl.emme.state_dict(), os.path.join(save_folder, 'trained_controller.pt'))
torch.save(ctl.optimizer.state_dict(), os.path.join(save_folder, 'optimizer.pt'))   # to resume the training
logger.info('[INFO] saved trained model.')
logger.info('\n[INFO] after training')
evaluate(ctl, train_data, 'trained PB, train')
x_pb, u_pb = evaluate(ctl, valid_data, 'trained PB, validation')

# plot: joint 1 and minimum distance from the cylinder surface on the validation rollouts
t = torch.arange(valid_data.shape[1]) * sys.dt_pb
fig, ax = plt.subplots(1, 3, figsize=(15, 4))
for k in range(valid_data.shape[0]):
    ax[0].plot(t, x_pd[k, :, 0].cpu(), color='tab:gray', lw=0.8, label='PD' if k == 0 else None)
    ax[0].plot(t, x_pb[k, :, 0].cpu(), color='tab:blue', lw=0.8, label='PD + PB' if k == 0 else None)
    for x_log, color in ((x_pd, 'tab:gray'), (x_pb, 'tab:blue')):
        s = loss_fn.distance_sq(x_log[k:k + 1]).sqrt().amin(-1)[0] - loss_fn.obstacle_radius
        ax[1].plot(t, s.cpu(), color=color, lw=0.8)
    ax[2].plot(t, u_pb[k].cpu(), lw=0.6)
ax[0].axhline(sys.xbar[0, 0].item(), color='k', ls='--', lw=0.8)
ax[0].set(xlabel='t [s]', ylabel='q1 [rad]', title='Joint 1 (validation)'); ax[0].legend()
ax[1].axhline(0, color='r', lw=0.8)
ax[1].set(xlabel='t [s]', ylabel='min distance [m]', title='Distance from the cylinder surfaces')
ax[2].set(xlabel='t [s]', ylabel='u [Nm]', title='PB torque (validation)')
for a in ax:
    a.grid(alpha=0.3)
fig.tight_layout()
fig.savefig(os.path.join(save_folder, 'validation.pdf'))
logger.info('[INFO] results saved in ' + save_folder)
