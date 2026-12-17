Experiment 2026-10-27: nominal PB with the relaxed log-barrier collision term (--col-loss barrier)
====================================================================================================
Question: does replacing the discontinuous collision term 1/(d^2+1e-3)*1{d<1.2} with a continuous relaxed
log barrier make the PB training decrease the loss instead of stalling / exploding?

Setting (identical to ../2026_10_19_collision_term_eps0.01_gamma20/controllers/PB_col_*, except the collision term):
  loss: tracking + control + obstacles (alpha_obst 5e3) + collision term, alpha_col 100, min_dist 1
        collision term: relaxed log barrier, activation distance 1.2, delta 0.1 (loss_functions/robots_loss.py)
  data: T=100, std_ini 0.2, std_process 0.05, 30 rollouts (23 train / 7 val), 500 test, seed 5
  controller: SSM_MASSAI l2ru, n=8, r=2, LGLU2, output_amplification 1, gamma_hat 20
  optimizer: Adam lr 2e-3, 200 epochs, batch 5, no early stopping, return best on validation
  training: nominal (--dro False)

controllers/PB_barrier_N100_*: same setting with a larger dataset, --num-rollouts 100 (75 train / 25 validation),
  batch 5 -> 15 batches per epoch, 200 epochs. Question: with more data, does nominal PB beat the DRO controllers
  of ../2026_10_27_DRO_bisection_barrier_eps_sweep (trained on 23 samples)?
