
import sys, os, logging, torch
from datetime import datetime
from torch.utils.data import DataLoader
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import scipy.linalg

BASE_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
print(BASE_DIR)
sys.path.insert(1, BASE_DIR)

# the controllable canonical form of the random system is badly conditioned: simulate in double precision
torch.set_default_dtype(torch.float64)

from config import device
from arg_parser import argument_parser, print_args
from plants import LTISystem, LTIDataset, random_stable_system
from controllers.PB_controller import PerfBoostController
from controllers.linear_feedback import LinearFeedbackController, CausalLinearFeedbackController
from loss_functions import LQLossFH
from assistive_functions import WrapLogger


# ----- SET UP LOGGER -----
now = datetime.now().strftime("%m_%d_%H_%M_%S")
save_path = os.path.join(BASE_DIR, 'experiments', 'LTI', 'saved_results')
save_folder = os.path.join(save_path, 'perf_boost_'+now)
os.makedirs(save_folder)
logging.basicConfig(filename=os.path.join(save_folder, 'log'), format='%(asctime)s %(message)s', filemode='w')
logger = logging.getLogger('perf_boost_')
logger.setLevel(logging.DEBUG)
logger = WrapLogger(logger)

# ----- parse and set experiment arguments -----
args = argument_parser()
msg = print_args(args)
logger.info(msg)
torch.manual_seed(args.random_seed)

# ------------ 0. Plant matrices ------------
n = args.state_dim
if args.random_system:
    # random stable system: eigenvalues of A in [eig_low, eig_high), controllable canonical form, change of basis M
    M = torch.eye(n) if args.M is None else torch.tensor(args.M).reshape(n, n)
    args.A, args.B, eigenvalues = random_stable_system(n, M, args.eig_low, args.eig_high, random_seed=args.random_seed)
    logger.info('[INFO] random stable system: eigenvalues of A = %s' % [round(v, 4) for v in eigenvalues.tolist()])
else:
    assert args.A is not None and args.B is not None, 'pass --A and --B, or use --random-system True'
    args.A, args.B = torch.tensor(args.A).reshape(n, n), torch.tensor(args.B).reshape(n, 1)
logger.info('[INFO] A =\n%s\n[INFO] B =\n%s' % (args.A, args.B))

# ------------ 1. Dataset ------------
dataset = LTIDataset(
    random_seed=args.random_seed, horizon=args.horizon, state_dim=args.state_dim,
    std_ini=args.std_ini, std_process=args.std_process
)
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
# batch the data
train_dataloader = DataLoader(train_data, batch_size=args.batch_size, shuffle=True)

# ------------ 2. Plant ------------
sys = LTISystem(A=args.A, B=args.B).to(device)
m = sys.in_dim

# ------------ 3. Loss: LQ cost 1/T sum_t (x_t^T Q x_t + u_t^T R u_t) ------------
loss_fn = LQLossFH(Q=args.Q_weight * torch.eye(n), R=args.R_weight * torch.eye(m))

# ------------ 4. Controllers ------------
# PB controller: u = M(w_hat), w_hat_t = x_t - (A x_{t-1} + B u_{t-1}), M = SSM L2RU with certified L2 bound
pb_ctl = PerfBoostController(noiseless_forward=sys.noiseless_forward,
                             input_init=sys.x_init,
                             output_init=sys.u_init,
                             nn_type='SSM_MASSAI',
                             output_amplification=args.output_amplification,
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
# causal time-varying linear state feedback with memory, u_t = sum_{s<=t} K_{t,s} x_s (block lower-triangular K
# of shape (T*m, T*n)), started at K = 0 (open loop, stable since A is stable)
lin_ctl = CausalLinearFeedbackController(dim_in=n, dim_out=m, horizon=args.horizon).to(device)
logger.info('[INFO] causal linear controller: %i effective parameters (n m T (T+1) / 2)' % int(lin_ctl.mask.sum().item()))


class ZeroController(torch.nn.Module):
    """u = 0: the open-loop (pre-stabilized) system, for reference."""
    def forward(self, x):
        return torch.zeros(*x.shape[:-1], m, dtype=x.dtype, device=x.device)

    def reset(self):
        pass


def closed_loop_spectral_radius(K):
    """Spectral radius of A + B K^T (closed loop of x_{t+1} = A x_t + B u_t with u_t = x_t K)."""
    return torch.linalg.eigvals(sys.A + sys.B @ K.detach().T).abs().max().item()


# ------------ 5. Training (same procedure for both controllers: PerfBoostController.fit) ------------
def train(controller, name, lr, epochs, log_epoch):
    logger.info('\n[INFO] training the %s controller' % name)
    PerfBoostController.fit(
        controller, sys=sys, train_dataloader=train_dataloader, valid_data=valid_data,
        lr=lr, loss_fn=loss_fn, epochs=epochs, log_epoch=log_epoch,
        return_best=args.return_best, logger=logger, early_stopping=args.early_stopping,
        n_logs_no_change=args.n_logs_no_change, tol_percentage=args.tol_percentage
    )


if args.train_pb:
    train(pb_ctl, 'PB', args.lr, args.epochs, args.log_epoch)
train(lin_ctl, 'causal linear (u_t = sum_s K_ts x_s)', args.lr_linear, args.epochs_linear, args.log_epoch_linear)

# ------------ 6. Save and evaluate ------------
if args.train_pb:
    torch.save(pb_ctl.emme.state_dict(), os.path.join(save_folder, 'trained_pb_controller.pt'))
torch.save(lin_ctl.state_dict(), os.path.join(save_folder, 'trained_causal_linear_controller.pt'))
torch.save({'A': sys.A, 'B': sys.B}, os.path.join(save_folder, 'system.pt'))
logger.info('[INFO] saved trained models and system matrices.')

# reference: infinite-horizon LQR from the discrete algebraic Riccati equation, u = -K_lqr x
A_np, B_np = sys.A.cpu().numpy(), sys.B.cpu().numpy()
Q_np, R_np = args.Q_weight * torch.eye(n).numpy(), args.R_weight * torch.eye(m).numpy()
P = scipy.linalg.solve_discrete_are(A_np, B_np, Q_np, R_np)
K_lqr = torch.tensor(scipy.linalg.solve(R_np + B_np.T @ P @ B_np, B_np.T @ P @ A_np))       # (m, n)
lqr_ctl = LinearFeedbackController(dim_in=n, dim_out=m, K=-K_lqr.T).to(device)
logger.info('[INFO] reference LQR (DARE): K^T = %s -- spectral radius of A + B K^T = %.4f'
            % ([round(v, 4) for v in (-K_lqr.T).flatten().tolist()], closed_loop_spectral_radius(-K_lqr.T)))

# reference: optimal parameters of the causal linear class for this cost, i.e. the finite-horizon LQR from the
# backward Riccati recursion. The cost penalizes x_t, u_t for t = 0..T-1 and x_T does not enter it, so P_T = 0 and
#   K_t = (R + B^T P_{t+1} B)^{-1} B^T P_{t+1} A,   P_t = Q + A^T P_{t+1} (A - B K_t),   u_t = -K_t x_t,
# i.e. diagonal blocks K_{t,t} = -K_t and zero off-diagonal blocks (no memory is needed with i.i.d. noise).
T = args.horizon
P_next = torch.zeros(n, n)
K_opt = torch.zeros(T * m, T * n)
Q_t, R_t = args.Q_weight * torch.eye(n), args.R_weight * torch.eye(m)
for t in reversed(range(T)):
    K_t = torch.linalg.solve(R_t + sys.B.T @ P_next @ sys.B, sys.B.T @ P_next @ sys.A)         # (m, n)
    K_opt[m * t:m * (t + 1), n * t:n * (t + 1)] = -K_t
    P_next = Q_t + sys.A.T @ P_next @ (sys.A - sys.B @ K_t)
opt_ctl = CausalLinearFeedbackController(dim_in=n, dim_out=m, horizon=T, K=K_opt).to(device)
logger.info('[INFO] optimal causal linear controller (finite-horizon Riccati): K_{0,0} = %s, K_{T-1,T-1} = %s'
            % ([round(v, 4) for v in opt_ctl.gain_block(0, 0).flatten().tolist()],
               [round(v, 4) for v in opt_ctl.gain_block(T - 1, T - 1).flatten().tolist()]))

controllers = {'open loop (u = 0)': ZeroController(), 'causal linear K': lin_ctl, 'PB': pb_ctl,
               'optimal causal K (Riccati)': opt_ctl, 'LQR (DARE, reference)': lqr_ctl}
if not args.train_pb:
    controllers.pop('PB')
with torch.no_grad():
    for set_name, data in [('train', train_data), ('test', test_data)]:
        msg = '\n[INFO] LQ cost on %i %s rollouts:' % (data.shape[0], set_name)
        for name, ctl in controllers.items():
            x_log, _, u_log = sys.rollout(ctl, data)
            msg += ' -- %s: %.4f' % (name, loss_fn(x_log, u_log).item())
        logger.info(msg)

# ------------ 7. Plots: one test trajectory ------------
with torch.no_grad():
    fig, axs = plt.subplots(1, 2, figsize=(12, 4))
    colors = {'open loop (u = 0)': '#999999', 'causal linear K': '#2a78d6', 'PB': '#eb6834',
              'optimal causal K (Riccati)': '#4a3aa7', 'LQR (DARE, reference)': '#1baf7a'}
    for name, ctl in controllers.items():
        col = colors[name]
        x_log, _, u_log = sys.rollout(ctl, test_data[0:1])
        t = range(x_log.shape[1])
        axs[0].plot(t, x_log[0].norm(dim=-1), color=col, lw=2, label=name)
        axs[1].plot(t, u_log[0, :, 0], color=col, lw=2, label=name)
    axs[0].set_title('state norm |x_t| (test trajectory 0)'); axs[1].set_title('control input u_t (first component)')
    for ax in axs:
        ax.set_xlabel('t'); ax.grid(True, color='#e5e5e5'); ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(os.path.join(save_folder, 'trajectories.pdf'), bbox_inches='tight')
logger.info('[INFO] saved plots in %s' % save_folder)
