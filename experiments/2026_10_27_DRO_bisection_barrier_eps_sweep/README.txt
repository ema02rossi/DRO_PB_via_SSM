Experiment 2026-10-27: Sinkhorn DRO with bisection on lambda, increasing epsilon, log-barrier collision term
==========================================================================================================
Goal: a family of DRO controllers (eps = 1e-4, 1e-3, 1e-2, 5e-2) to be compared with the nominal PB
(../2026_10_27_collision_barrier_gamma20/controllers/PB_barrier_*) on test data with increasing process noise.

Setting (same as PB_barrier, except the training loss):
  loss: tracking + control + obstacles (alpha_obst 5e3) + collision relaxed log barrier (alpha_col 100,
        min_dist 1, activation 1.2, delta 0.1)  [--col-loss barrier]
  data: T=100, std_ini 0.2, std_process 0.05, 30 rollouts (23 train / 7 val), seed 5
  controller: SSM_MASSAI l2ru, n=8, r=2, LGLU2, output_amplification 1, gamma_hat 20
  optimizer: Adam lr 2e-3, 200 epochs for every lambda, batch 5, no early stopping, return best on validation
  DRO: Sinkhorn SG, lebesgue, L=2 (m=4), rho_bar = 0.5*eps*ln(m) (default)
       bisection (Algorithm 3) on [0, lambda_max], max_iter 3 -> 9 trainings per eps,
       lambda_max = sigma/eps, sigma = spread of the cost over the 4 perturbations (initial controller):
         eps 1e-4: sigma  86.8 -> lambda_max 8.7e5
         eps 1e-3: sigma 245.1 -> lambda_max 2.5e5
         eps 1e-2: sigma 523.5 -> lambda_max 5.2e4
         eps 5e-2: sigma 554.6 -> lambda_max 1.1e4
NB: in the bisection every lambda restarts from torch.manual_seed(5) + build_controller(), so the initialization
    differs from the one of PB_barrier.
