Experiment 2026-10-19: effect of the robot-robot collision term on the optimization, eps = 0.01, gamma_hat = 20
=============================================================================================================
Question: with the collision term in the loss, does the nominal PB training have gradient problems
(loss/gradient spikes, validation loss that grows)? How does the Sinkhorn DRO training behave?

Collision term (loss_functions/robots_loss.py, f_loss_ca), per time step and pair of robots:
    alpha_col * 1/(d^2 + 1e-3) * 1{d < 1.2},   alpha_col = 100, min_dist = 1.0
discontinuous at d = 1.2 and near-singular for d -> 0.

Training setting (via minimal_example/run.py):
  loss: tracking + control + obstacles (alpha_obst 5e3) + COLLISION TERM (--col-av True, alpha_col 100, min_dist 1)
  data: T=100, std_ini 0.2, std_process 0.05, 30 rollouts (23 train / 7 val), 500 test, seed 5
  controller: SSM_MASSAI l2ru, n=8, r=2, LGLU2, output_amplification 1, gamma_hat 20
  optimizer: Adam lr 2e-3, 200 epochs, batch 5, no early stopping, return best on validation
  DRO: Sinkhorn SG, lebesgue, eps 0.01, L=2, fixed lambda 1.85e4 (lambda*eps = 185 = sigma of the cost over
       the perturbations, initial controller), no bisection

controllers/
  PB_col_*          nominal training with the collision term
  DRO_col_eps1e-2_* Sinkhorn DRO with the collision term

gradient_diagnostics.py: instrumented PB training (same setting) with and without the collision term,
  logging gradient norm and batch loss at every Adam step -> diagnostics/, gradient_diagnostics.pdf/.txt
