Experiment 2026-10-19: robustness of Sinkhorn DRO vs PB to a shift of the process noise
=======================================================================================
Question: controllers trained on nominal data (std_process 0.05) are tested on data with larger
process noise (std_process 0.1, 0.15, 0.2). DRO should degrade less than PB.

Training setting (all controllers, via minimal_example/run.py):
  loss: tracking + control + obstacles (alpha_obst 5e3); robot-robot collision term OFF (--col-av False)
  data: T=100, std_ini 0.2, std_process 0.05, 30 rollouts (23 train / 7 val), seed 5
  controller: SSM_MASSAI l2ru, n=8, r=2, LGLU2, output_amplification 1, gamma_hat 20
  optimizer: Adam lr 2e-3, 200 epochs, batch 5, no early stopping, return best on validation
  DRO: Sinkhorn SG, lebesgue (Q = N(x, eps I)), L=2, fixed lambda with lambda*eps = sigma (cost spread over
       the perturbations, initial controller), no bisection

controllers/
  PB_gamma20_*            nominal training (copy of minimal_example/.../prova1/PB_gamma20)
  DRO_eps1e-4_*           eps 1e-4, lambda 1.37e5 (copy of .../prova2/SG_lebesgue)
  DRO_eps1e-3_*           eps 1e-3, lambda 6.81e4 (lambda*eps = 68)    [new]
  DRO_eps1e-2_*           eps 1e-2, lambda 1.89e4 (lambda*eps = 189)   [new]
  DRO_eps0.1_lastepoch_*  eps 0.1,  lambda 2.95e3 (lambda*eps = 295), last-epoch model, trained on all 30
                          samples (no validation) (copy of .../prova4/DRO_SG_lebesgue_eps0.1_lastepoch)

Test: eval_robustness.py -> 500 fresh sequences per std_process (data/, seed 2026), results.txt, robustness.pdf
