"""
Bias of the Sinkhorn DRO gradient estimators (SG and MLMC) on an LTI system with LQ cost, against the exact gradient.

Stacked signals over the horizon T: x, w in R^{T n}, u in R^{T m}, x = Z (A x + B u) + w with A = blkdiag(A, ..., A),
B = blkdiag(B, ..., B) and Z the block down-shift (identity blocks on the sub-diagonal, so x_0 = w_0). With the causal
linear feedback u = K x (K block lower-triangular, shape (T m, T n)):
    Phi_x = (I - Z (A + B K))^{-1},  Phi_u = K Phi_x,  Phi = [Phi_x; Phi_u],  f_K(z) = z' Phi' C Phi z,  C = blkdiag(Q, R).

Objective (dual of Sinkhorn DRO at fixed lambda), batch of n data sequences w_i, kernel Q_{w,eps} for the transport cost
||x - z||^2 and the Gaussian reference measure nu = N(m, Sigma):
    F(K) = (1/n) sum_i lam eps log E_{z ~ Q_{w_i,eps}} exp(f_K(z) / (lam eps)),
    Q_{w,eps} = N(S c(w), S),  S^{-1} = (2/eps) I + Sigma^{-1},  c(w) = (2/eps) w + Sigma^{-1} m.

Since grad_K f_K(z) = 2 Gamma z z' Phi_x' (Gamma as in the formula below), every estimator of grad F only differs in its
estimate of the second moment of z under the tilted Gaussian P*_i ∝ exp(f/(lam eps)) Q_{w_i,eps} = N(A^{-1} c_i, A^{-1}):
    exact:   E_{P*_i}[z z'] = A^{-1} + A^{-1} c_i c_i' A^{-1},   A = (2/eps) I + Sigma^{-1} - (2/(lam eps)) Phi' C Phi
             G(K) = Pi_K[ (2/n) sum_i Gamma (A^{-1} + A^{-1} c_i c_i' A^{-1}) Phi_x' ]
             Gamma = (I + B' Z' Phi_x' K') R Phi_u + B' Z' Phi_x' Q Phi_x
    SG:      self-normalized importance sampling with 2^L samples per w_i (softmax weights): unbiased for grad F^L
    RT-MLMC: random level l ~ p_l = 2^-l / (2 - 2^-L), l = 0..L, antithetic difference / p_l (Wang, Gao, Xie): unbiased
             for grad F^L, the same target as SG with 2^L samples
    RMLMC:   randomized MLMC without truncation (Blanchet, Glynn): p_l ∝ 2^{-r l}, l = 0, 1, ..., unbiased for grad F
             (in practice the levels are capped at a very high value, see --rmlmc-cap)
Pi_K is the block lower-triangular projection (same mask for all the estimators).

Each experiment draws new kernel samples for the same fixed batch of n data sequences and records G_est - G_exact.
Outputs (in this folder): results.txt, histograms.pdf/png, bias_vs_L.pdf/png, projected_errors.pt.

Usage:  ../../../.venv/bin/python gradient_bias.py [--experiments 1000 --L-max 8 ...]
"""
import os, sys, math, argparse, time
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(1, os.path.dirname(os.path.dirname(HERE)))
import torch
torch.set_default_dtype(torch.float64)
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from plants import LTIDataset, random_stable_system

parser = argparse.ArgumentParser(description="Bias of SG / MLMC gradient estimators vs the exact gradient (LTI, LQ cost).")
parser.add_argument('--state-dim', type=int, default=3)
parser.add_argument('--horizon', type=int, default=10)
parser.add_argument('--batch', type=int, default=100, help='Number n of data sequences w_i (fixed for all the experiments).')
parser.add_argument('--experiments', type=int, default=1000, help='Experiments (new kernel samples) per value of L.')
parser.add_argument('--L-min', type=int, default=1)
parser.add_argument('--L-max', type=int, default=8)
parser.add_argument('--eps', type=float, default=0.01)
parser.add_argument('--lam-factor', type=float, default=5.0, help='lambda = lam_factor * smallest lambda with A > 0.')
parser.add_argument('--std-ini', type=float, default=0.2)
parser.add_argument('--std-process', type=float, default=0.05)
parser.add_argument('--rmlmc-r', type=float, default=1.5, help='Decay rate r of p_l ∝ 2^{-r l} for the untruncated RMLMC.')
parser.add_argument('--rmlmc-cap', type=int, default=16, help='Cap of the levels of the untruncated RMLMC (bias ~ 2^-cap).')
parser.add_argument('--seed', type=int, default=5)
args = parser.parse_args()
torch.manual_seed(args.seed)

# ---------------- system, stacked operators and the causal gain K ----------------
n_x, T = args.state_dim, args.horizon
A1, B1, _ = random_stable_system(n_x, torch.eye(n_x), random_seed=args.seed)
m_u = B1.shape[1]
d, du = T * n_x, T * m_u                                       # stacked state / input dimensions
A = torch.kron(torch.eye(T), A1)                               # blkdiag(A, ..., A)
B = torch.kron(torch.eye(T), B1)                               # blkdiag(B, ..., B)
Z = torch.kron(torch.diag(torch.ones(T - 1), -1), torch.eye(n_x))   # block down-shift
Q = torch.eye(d)
R = torch.eye(du)
C = torch.block_diag(Q, R)
mask = torch.kron(torch.tril(torch.ones(T, T)), torch.ones(m_u, n_x))   # Pi_K: block lower-triangular

# K = finite-horizon LQR (backward Riccati, P_T = 0): diagonal blocks -K_t, causal
K = torch.zeros(du, d)
P_next = torch.zeros(n_x, n_x)
for t in reversed(range(T)):
    K_t = torch.linalg.solve(torch.eye(m_u) + B1.T @ P_next @ B1, B1.T @ P_next @ A1)
    K[m_u * t:m_u * (t + 1), n_x * t:n_x * (t + 1)] = -K_t
    P_next = torch.eye(n_x) + A1.T @ P_next @ (A1 - B1 @ K_t)

Phi_x = torch.linalg.solve(torch.eye(d) - Z @ (A + B @ K), torch.eye(d))
Phi_u = K @ Phi_x
Phi = torch.cat((Phi_x, Phi_u), 0)
G = Phi.T @ C @ Phi
G = 0.5 * (G + G.T)                                            # f_K(z) = z' G z
BtZtPhixt = B.T @ Z.T @ Phi_x.T
Gamma = (torch.eye(du) + BtZtPhixt @ K.T) @ R @ Phi_u + BtZtPhixt @ Q @ Phi_x


def to_gradient(moment_sum, n):
    """G = Pi_K[(2/n) Gamma (sum_i second moment_i) Phi_x']."""
    return mask * ((2.0 / n) * Gamma @ moment_sum @ Phi_x.T)


# ---------------- reference measure, kernel, lambda ----------------
eps = args.eps
Sigma_inv, m_ref = torch.eye(d), torch.zeros(d)                # nu = N(0, I)
S_inv = (2.0 / eps) * torch.eye(d) + Sigma_inv                 # kernel precision
S = torch.linalg.inv(S_inv)
S_chol = torch.linalg.cholesky(S)
# A = S^{-1} - (2/(lam eps)) G > 0  <=>  lam > (2/eps) lambda_max(S^{1/2} G S^{1/2}) (S is a multiple of I here)
lam_min = (2.0 / eps) * torch.linalg.eigvalsh(S_chol.T @ G @ S_chol).max().item()
lam = args.lam_factor * lam_min
tau = lam * eps                                                # temperature lam * eps
Am = S_inv - (2.0 / tau) * G
Am = 0.5 * (Am + Am.T)
Am_inv = torch.linalg.inv(Am)

# ---------------- fixed batch of data sequences and exact gradient ----------------
data = LTIDataset(random_seed=args.seed, horizon=T, state_dim=n_x, std_ini=args.std_ini,
                  std_process=args.std_process)._generate_data(args.batch).reshape(args.batch, d)
n = args.batch
c = (2.0 / eps) * data + Sigma_inv @ m_ref                     # c_i, shape (n, d)
mu_kernel = c @ S.T                                            # means of Q_{w_i,eps}
Y = c @ Am_inv.T                                               # A^{-1} c_i (tilted means)
G_exact = to_gradient(n * Am_inv + Y.T @ Y, n)


def F_closed_form(Kv):
    """F(K) up to a K-independent constant, for the autograd check of the gradient formula."""
    Px = torch.linalg.solve(torch.eye(d) - Z @ (A + B @ Kv), torch.eye(d))
    Ph = torch.cat((Px, Kv @ Px), 0)
    Gv = Ph.T @ C @ Ph
    Av = S_inv - (2.0 / tau) * 0.5 * (Gv + Gv.T)
    quad = (c @ torch.linalg.solve(Av, c.T)).diagonal()
    return (tau * (-0.5 * torch.logdet(Av) + 0.5 * quad)).mean()


Kv = K.clone().requires_grad_(True)
F_closed_form(Kv).backward()
check = (mask * Kv.grad - G_exact).norm() / G_exact.norm()


# ---------------- estimators of sum_i E_{P*_i}[z z'] ----------------
def kernel_samples(mu, k):
    """k samples of Q_{w,eps} = N(mu, S) for each row of mu: shape (rows, k, d)."""
    return mu[:, None, :] + torch.randn(mu.shape[0], k, d) @ S_chol.T


def snis_moment(z):
    """Self-normalized importance sampling of E_{P*}[z z'] from kernel samples z (rows, k, d): shape (rows, d, d)."""
    f = torch.einsum('rkd,de,rke->rk', z, G, z)
    w = torch.softmax(f / tau, dim=1)
    return torch.einsum('rk,rkd,rke->rde', w, z, z)


def sg_moment_sum(L):
    z = kernel_samples(mu_kernel, 2 ** L)
    return snis_moment(z).sum(0)


def mlmc_moment_sum(levels, probs):
    """Sum over the batch of the (R)MLMC estimates: level l_i ~ probs, antithetic difference / p_l."""
    total = torch.zeros(d, d)
    for l in levels.unique().tolist():
        idx = (levels == l).nonzero().flatten()
        z = kernel_samples(mu_kernel[idx], 2 ** l)
        est = snis_moment(z)
        if l > 0:
            half = 2 ** (l - 1)
            est = est - 0.5 * snis_moment(z[:, :half]) - 0.5 * snis_moment(z[:, half:])
        total += est.sum(0) / probs[l]
    return total


# ---------------- experiments ----------------
Ls = list(range(args.L_min, args.L_max + 1))
rm_probs = torch.tensor([2.0 ** (-args.rmlmc_r * l) for l in range(args.rmlmc_cap + 1)])
rm_probs = rm_probs / rm_probs.sum()
direction = G_exact / G_exact.norm()
errors = {}                                                    # (estimator, L) -> (experiments, du, d) errors
t0 = time.time()
for L in Ls:
    p_L = torch.tensor([2.0 ** -l for l in range(L + 1)]) / (2 - 2.0 ** -L)
    for name in ("SG", "RT-MLMC"):
        errs = []
        for _ in range(args.experiments):
            if name == "SG":
                g = to_gradient(sg_moment_sum(L), n)
            else:
                g = to_gradient(mlmc_moment_sum(torch.multinomial(p_L, n, replacement=True), p_L), n)
            errs.append(g - G_exact)
        errors[(name, L)] = torch.stack(errs)
    print(f"L = {L} done ({time.time() - t0:.0f} s)", flush=True)
errs = []
for _ in range(args.experiments):
    g = to_gradient(mlmc_moment_sum(torch.multinomial(rm_probs, n, replacement=True), rm_probs), n)
    errs.append(g - G_exact)
errors[("RMLMC", None)] = torch.stack(errs)
print(f"untruncated RMLMC done ({time.time() - t0:.0f} s)", flush=True)


def summary(e):
    """Projected error on the exact-gradient direction (relative), mean relative bias and its 95% CI."""
    proj = (e * direction).sum((1, 2)) / G_exact.norm()
    mean_err = e.mean(0)
    rel_bias = (mean_err.norm() / G_exact.norm()).item()
    return proj, proj.mean().item(), 1.96 * proj.std().item() / math.sqrt(len(proj)), rel_bias, \
        (e.norm(dim=(1, 2)) / G_exact.norm()).mean().item()


lines = [f"LTI: n_x = {n_x}, T = {T}, stacked dim d = {d}; batch n = {n}; experiments per setting = {args.experiments}",
         f"eps = {eps}, nu = N(0, I), lam = {lam:.4g} ({args.lam_factor} x the minimum {lam_min:.4g}), lam*eps = {tau:.4g}",
         f"K = finite-horizon LQR (causal); ||G_exact||_F = {G_exact.norm():.4g}",
         f"check of the gradient formula against autograd of the closed-form F: relative difference {check:.2e}", "",
         f"{'estimator':10s} {'L':>3s} {'samples/w':>10s} | {'mean projected error (rel.)':>28s} | "
         f"{'||mean error||/||G||':>20s} {'mean ||error||/||G||':>21s}"]
for (name, L), e in errors.items():
    proj, pm, ci, rb, rn = summary(e)
    if name == "SG":
        cost = 2 ** L
    elif name == "RT-MLMC":
        cost = (L + 1) / (2 - 2.0 ** -L)
    else:
        cost = sum(p * 2 ** l for l, p in enumerate(rm_probs.tolist()))
    lines.append(f"{name:10s} {('-' if L is None else str(L)):>3s} {cost:10.2f} | {pm:+14.4e} ± {ci:10.2e} | {rb:20.4e} {rn:21.4e}")
lines += ["", "mean projected error = mean over experiments of <G_est - G_exact, G_exact>/||G_exact||^2 (signed, relative); "
          "± 95% CI. A CI that excludes 0 means a bias.",
          "||mean error||/||G|| = norm of the error averaged over the experiments (bias + residual noise ~ 1/sqrt(experiments)).",
          f"samples/w: SG 2^L; RT-MLMC expected (L+1)/(2-2^-L); RMLMC expected sum_l p_l 2^l (r = {args.rmlmc_r}, cap {args.rmlmc_cap})."]
txt = "\n".join(lines)
print(txt)
open(os.path.join(HERE, "results.txt"), "w").write(txt + "\n")
# projected relative errors of every experiment, for the thesis histograms (plot_thesis.py)
torch.save({f"{name}_{'inf' if L is None else L}": summary(e)[0] for (name, L), e in errors.items()},
           os.path.join(HERE, "projected_errors.pt"))

# ---------------- figures ----------------
cols = {"SG": "#eb6834", "RT-MLMC": "#2a78d6", "RMLMC": "#1baf7a"}
ncol = 3
nrow = math.ceil((len(Ls) + 1) / ncol)                                  # + 1 panel for the untruncated RMLMC
fig, axs = plt.subplots(nrow, ncol, figsize=(4 * ncol, 3.2 * nrow), squeeze=False)
for k, L in enumerate(Ls):
    ax = axs[k // ncol][k % ncol]
    data_h = {name: summary(errors[(name, L)])[0].numpy() for name in ("SG", "RT-MLMC")}
    lo = min(v.min() for v in data_h.values()); hi = max(v.max() for v in data_h.values())
    bins = torch.linspace(lo, hi, 50).numpy()
    for name, v in data_h.items():
        ax.hist(v, bins=bins, color=cols[name], alpha=0.55, label=f"{name} (mean {v.mean():+.2e})")
        ax.axvline(v.mean(), color=cols[name], lw=2)
    ax.axvline(0, color="black", lw=1, ls=":")
    ax.set_title(f"L = {L}", fontsize=10)
    ax.set_xlabel("<G_est - G_exact, G_exact> / ||G_exact||²", fontsize=8)
    ax.legend(frameon=False, fontsize=7)
# last panel: untruncated RMLMC (no truncation level L)
ax = axs[len(Ls) // ncol][len(Ls) % ncol]
v = summary(errors[("RMLMC", None)])[0].numpy()
ax.hist(v, bins=50, color=cols["RMLMC"], alpha=0.55, label=f"RMLMC (mean {v.mean():+.2e})")
ax.axvline(v.mean(), color=cols["RMLMC"], lw=2)
ax.axvline(0, color="black", lw=1, ls=":")
ax.set_title("untruncated RMLMC (L = ∞)", fontsize=10)
ax.set_xlabel("<G_est - G_exact, G_exact> / ||G_exact||²", fontsize=8)
ax.legend(frameon=False, fontsize=7)
for k in range(len(Ls) + 1, nrow * ncol):
    axs[k // ncol][k % ncol].axis("off")
fig.suptitle("Projected gradient error over %i experiments (fixed batch of %i sequences)" % (args.experiments, n), y=1.01)
fig.tight_layout()
for ext in ("pdf", "png"):
    fig.savefig(os.path.join(HERE, f"histograms.{ext}"), bbox_inches="tight", dpi=130)

fig, ax = plt.subplots(figsize=(6.5, 4.2))
for name in ("SG", "RT-MLMC"):
    pm = [summary(errors[(name, L)])[1] for L in Ls]
    ci = [summary(errors[(name, L)])[2] for L in Ls]
    ax.errorbar(Ls, pm, yerr=ci, fmt="-o", color=cols[name], lw=2, capsize=3, label=name)
_, pm_r, ci_r, _, _ = summary(errors[("RMLMC", None)])
x_inf = Ls[-1] + 1.5                                                    # untruncated RMLMC, separate point "L = inf"
ax.errorbar([x_inf], [pm_r], yerr=[ci_r], fmt="s", ms=7, color=cols["RMLMC"], capsize=3,
            label="untruncated RMLMC (L = ∞)")
ax.axvline(Ls[-1] + 0.75, color="#bbbbbb", lw=1, ls="--")
ax.set_xticks(Ls + [x_inf])
ax.set_xticklabels([str(L) for L in Ls] + ["∞"])
ax.axhline(0, color="black", lw=1, ls=":")
ax.set_xlabel("L (SG uses 2^L samples per sequence; RT-MLMC levels up to L)")
ax.set_ylabel("mean projected error (relative)")
ax.set_title("Bias of the gradient estimators vs L (95% CI)", fontsize=10)
ax.grid(True, color="#e5e5e5"); ax.set_axisbelow(True)
ax.legend(frameon=False, fontsize=8)
fig.tight_layout()
for ext in ("pdf", "png"):
    fig.savefig(os.path.join(HERE, f"bias_vs_L.{ext}"), bbox_inches="tight", dpi=130)
print("figures saved in", HERE)
