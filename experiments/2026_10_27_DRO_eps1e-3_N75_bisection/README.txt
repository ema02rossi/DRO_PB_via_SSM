Experiment 2026-10-27: Sinkhorn DRO, eps = 1e-3, bisection on lambda, 75 training samples
==========================================================================================
Question: with the same larger dataset (100 rollouts: 75 train / 25 validation), is DRO (eps = 1e-3) worse than the
nominal PB (../2026_10_27_collision_barrier_gamma20/controllers/PB_barrier_N100_*)?

Setting (same as PB_barrier_N100, except the training loss):
  loss: tracking + control + obstacles (alpha_obst 5e3) + collision relaxed log barrier (alpha_col 100, min_dist 1,
        activation 1.2, delta 0.1)
  data: T=100, std_ini 0.2, std_process 0.05, 100 rollouts (75 train / 25 val), seed 5
  controller: SSM_MASSAI l2ru, n=8, r=2, LGLU2, output_amplification 1, gamma_hat 20
  optimizer: Adam lr 2e-3, 200 epochs for every lambda, batch 5 (15 batches per epoch), no early stopping, return best
  DRO: Sinkhorn SG, lebesgue, eps 1e-3, L=2 (m=4), rho_bar = 0.5*eps*ln(m) (default)
       bisection (Algorithm 3) on [0, 6.25e4] (lambda*eps up to 62.5; with 23 samples lambda* was at lambda*eps ~ 7.8),
       max_iter 3 -> 9 trainings, run with bisect_parallel.py: the oracle calls of each round in parallel processes
       (run.py --psi-eval True: same initialization and steps as the sequential bisection).

bisect_parallel.py      driver of the bisection          bisection_driver.log  progress
bisection.txt           Psi_hat for every lambda, lambda* and its controller folder
controllers/lambda_*    one trained controller (and log with Psi_hat) per lambda
