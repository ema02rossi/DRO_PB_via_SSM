Experiment 2026-10-19: Sinkhorn DRO with bisection on lambda (Algorithm 3) vs PB, eps = 0.01, gamma_hat = 20
==========================================================================================================
Training setting (via minimal_example/run.py):
  loss: tracking + control + obstacles (alpha_obst 5e3); robot-robot collision term OFF (--col-av False)
  data: T=100, std_ini 0.2, std_process 0.05, 30 rollouts (23 train / 7 val), 500 test, seed 5
  controller: SSM_MASSAI l2ru, n=8, r=2, LGLU2, output_amplification 1, gamma_hat 20
  optimizer: Adam lr 2e-3, 200 epochs (also for every lambda of the bisection), batch 5, no early stopping,
             return best on validation
  DRO: Sinkhorn SG, lebesgue (Q = N(x, eps I)), eps 0.01, L=2 (4 samples per x)
       bisection on lambda in [0, lambda_max = 8e4] (lambda*eps in [0, 800]; sigma at init ~ 189 -> lambda ~ 1.9e4),
       max_iter 3 -> 3 + 2*3 = 9 trainings; rho_bar = 0.5*eps*ln(4) (default); Psi_hat on the validation set, 10 repeats
  PB: nominal loss (--dro False)

controllers/
  PB_*                nominal training
  DRO_bisection_*     DRO with lambda* from the bisection (the log lists Psi_hat for every lambda)
  DRO_fixedlambda_*   reference: eps 0.01 with fixed lambda 1.89e4 (lambda*eps = sigma = 189), copy of
                      ../2026_10_19_DRO_robustness_shifted_noise/controllers/DRO_eps1e-2_*
NB: with the bisection every lambda restarts from torch.manual_seed(5) + build_controller(), so its initialization
    differs from the one of PB / fixed-lambda runs (built after the dataset split): validation at epoch 0 is ~390
    instead of ~207-222.

Test: eval_robustness.py -> nominal test (std_process 0.05) and shifted tests (0.1, 0.15, 0.2), 500 sequences each
      (data/ copied from ../2026_10_19_DRO_robustness_shifted_noise, same sequences), results.txt, robustness.pdf
