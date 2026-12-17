Experiment 2026-11-02: bias of the Sinkhorn DRO gradient estimators (SG, RT-MLMC) on an LTI system with LQ cost
================================================================================================================
gradient_bias.py: for a fixed causal linear gain K (finite-horizon LQR) and a fixed batch of n = 100 disturbance
sequences, every experiment draws new kernel samples z ~ Q_{w_i,eps} and computes G_est(K) - G_exact(K), where
G_exact is the closed-form gradient (inner expectation as a Gaussian integral; formula checked against autograd of the
closed-form objective). 1000 experiments for every L = 1..8, estimators: SG with 2^L samples, RT-MLMC truncated at L
(Wang, Gao, Xie) and untruncated randomized MLMC (p_l ∝ 2^{-1.5 l}, capped at l = 16).
Setting: n_x = 3, T = 10 (stacked dim 30), eps = 0.01, nu = N(0, I), transport cost ||x - z||^2, lambda = 5 x minimum.
Outputs: results.txt, histograms.pdf/png (projected error per L), bias_vs_L.pdf/png (mean projected error, 95% CI).
