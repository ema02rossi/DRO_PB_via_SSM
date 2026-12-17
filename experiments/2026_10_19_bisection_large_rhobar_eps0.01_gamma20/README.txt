Experiment 2026-10-19: bisection on lambda with rho_bar > eps*ln(m)  ->  lambda* -> 0 (empirical check)
=====================================================================================================
Theory. Psi(lambda) = lambda*rho_bar + F(lambda), with
    F(lambda) = min_theta  lambda*eps * E_x log( 1/m sum_j exp(f_theta(z_j)/(lambda*eps)) ),   m = 2^L samples.
For fixed theta, dF/dlambda = -eps * E_x KL(w_x || uniform), with w_x = softmax(f(z_j)/(lambda*eps)), and
0 <= KL <= ln m (envelope theorem: the same holds at the optimal theta). Hence
    Psi'(lambda) in [rho_bar - eps*ln m, rho_bar].
If rho_bar > eps*ln m, Psi' > 0 everywhere: Psi is increasing, its minimum is at lambda = 0 (worst case over the
m samples), and the bisection of Algorithm 3 (which never queries the end points) keeps choosing the left-most
inner point: the best lambda halves at every iteration, lambda_t = lambda_max / 2^(t+2) -> 0.
NB: 2*eps*ln(2) = eps*ln(4) = eps*ln(m) for L = 2 is exactly the threshold (Psi' >= 0 only), so here
rho_bar = 2*eps*ln(m) = 4*eps*ln(2) = 0.0277 (twice the threshold 0.0139).

Setting (via minimal_example/run.py):
  loss: tracking + control + obstacles (alpha_obst 5e3); robot-robot collision term OFF (--col-av False)
  data: T=100, std_ini 0.2, std_process 0.05, 30 rollouts (23 train / 7 val), seed 5
  controller: SSM_MASSAI l2ru, n=8, r=2, LGLU2, output_amplification 1, gamma_hat 20
  optimizer: Adam lr 2e-3, 200 epochs for every lambda, batch 5, no early stopping, return best on validation
  DRO: Sinkhorn SG, lebesgue, eps 0.01, L=2 (m=4); bisection on [0, 8e4], 5 iterations (3 + 2*5 = 13 trainings),
       rho_bar = 0.027726 (--sinkhorn-rho 11.096898 = rho_bar - eps*d/2*ln(2*pi*eps), d = 800);
       Psi_hat on the validation set, 10 repeats

controllers/DRO_bisection_*   log with Psi_hat for every lambda; trained_controller.pt = controller of lambda*
analyze_bisection.py          Psi_hat, F_hat = Psi_hat - lambda*rho_bar, slopes vs the bounds, best lambda per
                              iteration -> bisection.pdf/.png, bisection.txt
