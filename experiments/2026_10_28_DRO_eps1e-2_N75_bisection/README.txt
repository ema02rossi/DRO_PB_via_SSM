Experiment 2026-10-28: Sinkhorn DRO, eps = 1e-2, bisection on lambda, 75 training samples
==========================================================================================
Question: with 75 training samples, does DRO with eps = 1e-2 (the value that, with 23 samples, halved the collisions
under a shift of the process noise) give robustness with respect to the nominal PB with the same data
(../2026_10_27_collision_barrier_gamma20/controllers/PB_barrier_N100_*)?
Same setting as ../2026_10_27_DRO_eps1e-3_N75_bisection, except:
  eps = 1e-2 (perturbation std 0.1 per component), bisection on [0, 2e4] (lambda*eps up to 200; with 23 samples
  lambda* was at lambda*eps ~ 81), max_iter 3 -> 9 trainings, oracle calls of each round in parallel.

bisect_parallel.py, bisection_driver.log, bisection.txt, controllers/lambda_*  as in the eps = 1e-3 experiment
eval_robustness.py -> results.txt, robustness.pdf/png (PB and DRO eps=1e-2 with 75 and 23 samples)
