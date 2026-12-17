import os, sys, math
import logging
import torch
from datetime import datetime
from torch.utils.data import DataLoader

BASE_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
print(BASE_DIR)
sys.path.insert(1, BASE_DIR)

from config import device
from arg_parser import argument_parser, print_args
from plants import RobotsSystem, RobotsDataset
from plot_functions import plot_trajectories, plot_traj_vs_time
from controllers.PB_controller import PerfBoostController
from loss_functions import RobotsLoss, SinkhornDROLoss
from loss_functions.sinkhorn_loss import rho_bar, dual_objective, lambda_bisection
from assistive_functions import WrapLogger

# ----- Configuration -----
args = argument_parser()
args.nn_type = 'SSM_MASSAI'  # the controller below uses the DeepSSM of Massai et al. (used in log and folder names)

# ----- SET UP LOGGER -----
now = datetime.now().strftime("%m_%d_%H_%M_%S")
save_path = os.path.join(BASE_DIR, 'experiments', 'minimal_example', 'saved_results')
run_name = args.run_name if args.run_name is not None else 'perf_boost_'+args.nn_type
save_folder = os.path.join(save_path, run_name+'_'+now)
os.makedirs(save_folder)
logging.basicConfig(filename=os.path.join(save_folder, 'log'), format='%(asctime)s %(message)s', filemode='w')
logger = logging.getLogger('perf_boost_'+args.nn_type+'_')
logger.setLevel(logging.DEBUG)
logger = WrapLogger(logger)

# ----- parse and set experiment arguments -----
msg = print_args(args)
logger.info(msg)
torch.manual_seed(args.random_seed)

# ------------ 1. Dataset ------------
dataset = RobotsDataset(random_seed=args.random_seed, horizon=args.horizon, std_ini=args.std_init_plant, n_agents=2,
                        std_process=args.std_process)
# divide to train and test
train_data_full, test_data = dataset.get_data(num_train_samples=args.num_rollouts, num_test_samples=500)
train_data_full, test_data = train_data_full.to(device), test_data.to(device)
# validation data
if args.early_stopping or args.return_best:
    valid_inds = torch.randperm(train_data_full.shape[0])[:int(args.validation_frac*train_data_full.shape[0])]
    train_inds = [ind for ind in range(train_data_full.shape[0]) if ind not in valid_inds]
    valid_data = train_data_full[valid_inds, :, :]
    train_data = train_data_full[train_inds, :, :]
else:
    valid_data = None
    train_data = train_data_full
# data for plots
t_ext = args.horizon * 4
plot_data = torch.zeros(1, t_ext, train_data.shape[-1], device=device)
plot_data[:, 0, :] = (dataset.x0.detach() - dataset.xbar)
plot_data = plot_data.to(device)
# batch the data
train_dataloader = DataLoader(train_data, batch_size=args.batch_size, shuffle=True)

# ------------ 2. Plant ------------
plant_input_init = None     # all zero
plant_state_init = None     # same as xbar
sys = RobotsSystem(xbar=dataset.xbar,
                   x_init=plant_state_init,
                   u_init=plant_input_init,
                   linear_plant=args.linearize_plant,
                   k=args.spring_const
                   ).to(device)

# ------------ 3. Controller ------------
def build_controller():
    return PerfBoostController(noiseless_forward=sys.noiseless_forward,
                               input_init=sys.x_init,
                               output_init=sys.u_init,
                               nn_type='SSM_MASSAI',
                               output_amplification=args.output_amplification,
                               # DeepSSM of Massai et al. (controllers/ssm_massai.py)
                               massai_param='l2ru',              # LTI core: 'l2ru' (psi_gamma), 'zak' (kappa_gamma), 'l2n', 'l2nt', 'tv', 'tvc', 'lru'
                               massai_d_model=args.dim_internal,  # width of the stages; for 'l2ru' the square core size n
                               massai_d_state=args.dim_internal,  # state size of the core (ignored by 'l2ru')
                               massai_n_layers=2,                 # number r of stages
                               massai_gamma=args.massai_gamma,    # prescribed L2-bound gamma_hat of M (None -> no certificate)
                               massai_train_gamma=True,           # trainable per-core bounds gamma_i
                               massai_ff='LGLU2',                 # Lipschitz nonlinearity mu_i
                               massai_scale=1.0,                  # initial Lipschitz bound zeta_i of mu_i
                               massai_d_hidden=4,                 # hidden width of mu_i
                               massai_nl_layers=3,                # hidden layers of mu_i
                               massai_init='eye',                 # core initialization
                               massai_mode='loop',                # simulation of the recurrence
                               ).to(device)


ctl = build_controller()

logger.info('[INFO] The internal operator emme is of type ' + args.nn_type + ' with %i parameters.' % ctl.num_params)

# closed-loop trajectory with the pre-stabilizing controller only (u = 0), plotted for comparison
class ZeroController:
    def reset(self):
        pass

    def __call__(self, x):
        return torch.zeros(x.shape[0], 1, sys.in_dim, device=x.device)


with torch.no_grad():
    x_prestab, _, _ = sys.rollout(ZeroController(), plot_data)

# plot closed-loop trajectories before training the controller
logger.info('Plotting closed-loop trajectories before training the controller...')
x_log, _, u_log = sys.rollout(ctl, plot_data)
filename = os.path.join(save_folder, 'CL_init.pdf')
plot_trajectories(
    x_log[0, :, :],  # remove extra dim due to batching
    dataset.xbar, sys.n_agents, filename=filename, text="CL - before training", T=t_ext,
    label='PB, untrained network', x_prestab=x_prestab[0, :, :]
)
plot_traj_vs_time(
    args.horizon, sys.n_agents, 
    x_log[0, :args.horizon, :], u_log[0, :args.horizon, :], 
    filename = os.path.join(save_folder, 'Traj_init.pdf'),
    text="Trajectories - initial controller"
)
total_n_params = sum(p.numel() for p in ctl.parameters() if p.requires_grad)
logger.info("[INFO] Number of parameters: %i" % total_n_params)

# ------------ 4. Loss ------------
Q = torch.kron(torch.eye(args.n_agents), torch.eye(4)).to(device)   # TODO: move to args and print info
loss_fn = RobotsLoss(
    Q=Q, alpha_u=args.alpha_u, xbar=dataset.xbar,
    loss_bound=None, sat_bound=None,
    alpha_col=args.alpha_col, alpha_obst=args.alpha_obst,
    min_dist=args.min_dist if args.col_av else None,
    n_agents=sys.n_agents,
    col_loss=args.col_loss, col_act_dist=args.col_act_dist, barrier_delta=args.barrier_delta,
)
# counts collisions (distance < collision_dist) also when the collision term is not in the loss (--col-av False)
collision_counter = RobotsLoss(Q=Q, xbar=dataset.xbar, alpha_col=1.0, min_dist=args.collision_dist,
                               n_agents=sys.n_agents)
# training loss: Sinkhorn DRO (eq. (14) of Wang et al.) around the nominal loss, or the nominal loss itself.
# loss_fn (nominal) is still used below for validation, evaluation and collision counting.
def make_sinkhorn_loss(lam):
    return SinkhornDROLoss(
        base_loss=loss_fn, lam=lam, eps=args.sinkhorn_eps, level=args.sinkhorn_level,
        estimator=args.sinkhorn_estimator,  # 'SG' (eq. (15)) or 'RT-MLMC' (eq. (17))
        reference=args.sinkhorn_reference,  # nu: 'lebesgue' or 'gaussian' (= N(0, I))
    )


def train(controller, train_loss_fn, epochs):
    controller.fit(
        sys=sys, train_dataloader=train_dataloader, valid_data=valid_data,
        lr=args.lr, loss_fn=train_loss_fn, epochs=epochs, log_epoch=args.log_epoch,
        return_best=args.return_best, logger=logger, early_stopping=args.early_stopping,
        n_logs_no_change=args.n_logs_no_change, tol_percentage=args.tol_percentage
    )


# ------------ 5. Training ------------
if args.dro and (args.lambda_bisection or args.psi_eval):
    # dual problem (D): min_{lambda >= 0} Psi(lambda) = lambda * rho_bar + min_theta F(theta; lambda)
    m = 2 ** args.sinkhorn_level
    rho_offset = rho_bar(0.0, args.sinkhorn_eps, train_data, args.sinkhorn_reference)     # rho_bar - rho
    if args.sinkhorn_rho is None:
        # interior minimum of Psi needs 0 < rho_bar < eps*log(m) (with m perturbed samples per x):
        # default rho_bar in the middle of this range
        args.sinkhorn_rho = 0.5 * args.sinkhorn_eps * math.log(m) - rho_offset
    rho_bar_value = args.sinkhorn_rho + rho_offset
    logger.info('\n[INFO] lambda bisection: rho = %.6g -- rho_bar = %.6g -- interior optimum needs 0 < rho_bar < eps*log(m) = %.6g'
                % (args.sinkhorn_rho, rho_bar_value, args.sinkhorn_eps * math.log(m)))
    assert rho_bar_value > 0, 'rho_bar = %.6g <= 0: the Sinkhorn DRO problem is infeasible, increase --sinkhorn-rho.' % rho_bar_value
    eval_data = valid_data if valid_data is not None else train_data      # Psi_hat is estimated on the validation set

if args.dro and args.lambda_bisection:
    # lambda searched in [0, lambda_max] with the bisection of Algorithm 3 (Wang, Gao, Xie)
    search_epochs = args.epochs if args.lambda_search_epochs is None else args.lambda_search_epochs
    trained = {}                                                          # lambda -> trained controller

    def psi_hat(lam):
        """Oracle of Algorithm 3: train a controller with this lambda (same initialization), return Psi_hat(lambda)."""
        logger.info('\n[lambda bisection] training with lambda = %.6g (lambda*eps = %.4g)' % (lam, lam * args.sinkhorn_eps))
        torch.manual_seed(args.random_seed)
        controller = build_controller()
        sinkhorn_loss = make_sinkhorn_loss(lam)
        train(controller, sinkhorn_loss, search_epochs)
        psi = dual_objective(sinkhorn_loss, sys, controller, eval_data, rho_bar_value, n_repeats=args.lambda_eval_repeats)
        trained[lam] = controller
        logger.info('[lambda bisection] lambda = %.6g -> Psi_hat = %.4f' % (lam, psi))
        return psi

    lam_star, psi_values = lambda_bisection(psi_hat, 0.0, args.lambda_max, args.max_iter_lambda_sinkhorn, logger)
    logger.info('\n[INFO] lambda bisection finished: %i controllers trained' % len(psi_values))
    for lam in sorted(psi_values):
        logger.info('    lambda = %-12.6g Psi_hat = %.4f%s' % (lam, psi_values[lam], '   <-- lambda*' if lam == lam_star else ''))
    ctl = trained[lam_star]
elif args.dro and args.psi_eval:
    # one oracle call of the bisection for the given lambda (same initialization and steps as psi_hat above),
    # so that the bisection can be run with the trainings of each round in parallel processes
    lam = args.sinkhorn_lambda
    logger.info('\n[lambda oracle] training with lambda = %.6g (lambda*eps = %.4g)' % (lam, lam * args.sinkhorn_eps))
    torch.manual_seed(args.random_seed)
    ctl = build_controller()
    sinkhorn_loss = make_sinkhorn_loss(lam)
    train(ctl, sinkhorn_loss, args.epochs)
    psi = dual_objective(sinkhorn_loss, sys, ctl, eval_data, rho_bar_value, n_repeats=args.lambda_eval_repeats)
    logger.info('[lambda oracle] lambda = %.6g -> Psi_hat = %.4f' % (lam, psi))
elif args.dro:
    train(ctl, make_sinkhorn_loss(args.sinkhorn_lambda), args.epochs)    # fixed lambda
else:
    train(ctl, loss_fn, args.epochs)                                      # nominal loss (SAA)

# ------ 6. Save and evaluate the trained model ------
# save
res_dict = ctl.emme.state_dict()
res_dict['Q'] = Q  # Include loss function parameters for completeness
filename = os.path.join(save_folder, 'trained_controller'+'.pt')
torch.save(res_dict, filename)
logger.info('[INFO] saved trained model.')

# evaluate on the train data
logger.info('\n[INFO] evaluating the trained controller on %i training rollouts.' % train_data.shape[0])
with torch.no_grad():
    x_log, _, u_log = sys.rollout(
        controller=ctl, data=train_data, train=False,
    )   # use the entire train data, not a batch
    # evaluate losses
    loss = loss_fn.forward(x_log, u_log)
    msg = 'Loss: %.4f' % loss
# count collisions
num_col = collision_counter.count_collisions(x_log)
msg += ' -- Number of collisions = %i' % num_col
logger.info(msg)

# evaluate on the test data
logger.info('\n[INFO] evaluating the trained controller on %i test rollouts.' % test_data.shape[0])
with torch.no_grad():
    # simulate over horizon steps
    x_log, _, u_log = sys.rollout(
        controller=ctl, data=test_data, train=False,
    )
    # loss
    test_loss = loss_fn.forward(x_log, u_log).item()
    msg = "Loss: %.4f" % test_loss
# count collisions
num_col = collision_counter.count_collisions(x_log)
msg += ' -- Number of collisions = %i' % num_col
logger.info(msg)

# plot closed-loop trajectories using the trained controller
logger.info('Plotting closed-loop trajectories using the trained controller...')
x_log, _, u_log = sys.rollout(ctl, plot_data)
filename = os.path.join(save_folder, 'CL_trained.pdf')
plot_trajectories(
    x_log[0, :, :],  # remove extra dim due to batching
    dataset.xbar, sys.n_agents, filename=filename, text="CL - trained controller", T=t_ext,
    obstacle_centers=loss_fn.obstacle_centers,
    obstacle_covs=loss_fn.obstacle_covs,
    label='PB, trained network', x_prestab=x_prestab[0, :, :]
)
plot_traj_vs_time(
    args.horizon, 
    sys.n_agents, x_log[0, :args.horizon, :], u_log[0, :args.horizon, :], 
    filename = os.path.join(save_folder, 'Traj_trained.pdf'),
    text="Trajectories - trained controller"
)
