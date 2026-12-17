import argparse, math


# argument parser
def argument_parser():
    parser = argparse.ArgumentParser(description="LTI experiment.")

    # experiment
    parser.add_argument('--random-seed', type=int, default=5, help='Random seed. Default is 5.')

    # dataset
    parser.add_argument('--horizon', type=int, default=10, help='Time horizon for the computation. Default is 10.')
    parser.add_argument('--state-dim', type=int, default=1, help='Number of states of the LTI Plant. Default is 1.')
    parser.add_argument('--num-rollouts', type=int, default=30, help='Number of rollouts in the training data. Default is 30.')
    parser.add_argument('--std-ini', type=float, default=0.2, help='std of the initial condition around x_init (t = 0). Default is 0.2.')
    parser.add_argument('--std-process', type=float, default=0.05, help='std of the process noise w_t at every time step t >= 1. Default is 0.05.')

    # plant: x_t = A x_{t-1} + B u_{t-1} + w_t
    parser.add_argument('--A', type=float, nargs='+', default=None,
                        help='State matrix A, row by row (state_dim^2 values). Default None: overwritten by the random '
                             'stable system built in run.py (see --random-system).')
    parser.add_argument('--B', type=float, nargs='+', default=None,
                        help='Input matrix B, a column of state_dim values. Default None: overwritten by the random stable system.')
    parser.add_argument('--random-system', type=str2bool, default=True,
                        help='Build A, B randomly (plants/LTI/random_system.py), overwriting --A and --B. Default is True.')
    parser.add_argument('--M', type=float, nargs='+', default=None,
                        help='Invertible change-of-basis matrix M, row by row (state_dim^2 values): A = inv(M) A_prov M, '
                             'B = inv(M) B_prov. Default None: identity.')
    parser.add_argument('--eig-low', type=float, default=-1.0, help='Lower end of the interval of the eigenvalues of A. Default is -1.0.')
    parser.add_argument('--eig-high', type=float, default=-0.5, help='Upper end (excluded) of the interval of the eigenvalues of A. Default is -0.5.')

    # loss: LQ cost 1/T sum_t (x_t^T Q x_t + u_t^T R u_t)
    parser.add_argument('--Q-weight', type=float, default=1.0, help='Q = Q_weight * I. Default is 1.0.')
    parser.add_argument('--R-weight', type=float, default=1.0, help='R = R_weight * I. Default is 1.0.')

    # controllers
    parser.add_argument('--dim-internal', type=int, default=8, help='Size n of the square L2RU core of the PB operator M. Default is 8.')
    parser.add_argument('--massai-gamma', type=float, default=10.0, help='Certified L2 bound gamma_hat of the PB operator M. Default is 10.0.')
    parser.add_argument('--output-amplification', type=float, default=1.0, help='Scaling of the PB output. Default is 1.0.')
    parser.add_argument('--train-pb', type=str2bool, default=True, help='Train and evaluate the PB controller. Default is True.')

    # optimizer
    parser.add_argument('--batch-size', type=int, default=5, help='Number of forward trajectories of the closed-loop system at each step. Default is 5.')
    parser.add_argument('--epochs', type=int, default=200, help='Training epochs of the PB controller. Default is 200.')
    parser.add_argument('--epochs-linear', type=int, default=1000, help='Training epochs of the causal linear controller. Default is 1000.')
    parser.add_argument('--lr', type=float, default=2e-3, help='Learning rate of Adam for the PB controller. Default is 2e-3.')
    parser.add_argument('--lr-linear', type=float, default=1e-4,
                        help='Learning rate of Adam for the causal linear controller (T(T+1)/2 blocks K_ts: with larger '
                             'values the training diverges, e.g. 2e-2 for T = 50). Default is 1e-4.')
    parser.add_argument('--log-epoch', type=int, default=-1, help='Logging frequency in epochs. Default: epochs/10.')
    parser.add_argument('--return-best', type=str2bool, default=True, help='Return the best model on the validation data. Default is True.')
    # optimizer - early stopping
    parser.add_argument('--early-stopping', type=str2bool, default=False, help='Stop SGD if validation loss does not significantly decrease. Default is False.')
    parser.add_argument('--validation-frac', type=float, default=0.25, help='Fraction of data used for validation. Default is 0.25.')
    parser.add_argument('--n-logs-no-change', type=int, default=5, help='Early stopping if the validation loss does not improve by at least tol percentage during the last n_logs_no_change logged epochs. Default is 5.')
    parser.add_argument('--tol-percentage', type=float, default=0.05, help='Early stopping if the validation loss does not improve by at least tol percentage during the last n_logs_no_change logged epochs. Default is 0.05%.')
    
    args = parser.parse_args()
    if args.log_epoch == -1:
        args.log_epoch = max(1, math.ceil(args.epochs / 10))
    args.log_epoch_linear = max(1, math.ceil(args.epochs_linear / 10))

    return args


def print_args(args):
    msg = '\n[INFO] Dataset: horizon: %i -- state_dim: %i -- num_rollouts: %i -- std_ini: %.3f -- std_process: %.3f' % (
        args.horizon, args.state_dim, args.num_rollouts, args.std_ini, args.std_process)
    msg += '\n[INFO] Plant: random stable system: %s' % args.random_system
    if args.random_system:
        msg += ' -- eigenvalues of A in [%g, %g) -- M: %s' % (args.eig_low, args.eig_high,
                                                             'identity' if args.M is None else args.M)
    msg += '\n[INFO] Loss: LQ with Q = %g I, R = %g I' % (args.Q_weight, args.R_weight)
    msg += '\n[INFO] PB controller: SSM_MASSAI l2ru, n = %i, gamma_hat = %g, output_amplification = %g' % (
        args.dim_internal, args.massai_gamma, args.output_amplification)
    msg += '\n[INFO] Optimizer: Adam lr %.1e (linear controller: %.1e) -- epochs: %i (linear controller: %i) -- batch_size: %i -- return best: %s -- early stopping: %s' % (
        args.lr, args.lr_linear, args.epochs, args.epochs_linear, args.batch_size, args.return_best, args.early_stopping)
    return msg

def str2bool(v):
    if isinstance(v, bool):
        return v
    if v.lower() in ('yes', 'true', 'True', 't', 'T', 'y', '1'):
        return True
    elif v.lower() in ('no', 'false', 'False', 'f', 'F', 'n', '0'):
        return False
    else:
        raise argparse.ArgumentTypeError('Boolean value expected.')