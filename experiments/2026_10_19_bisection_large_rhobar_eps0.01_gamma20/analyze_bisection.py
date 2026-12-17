"""
Empirical check that, with rho_bar > eps*ln(m), the bisection on lambda (Algorithm 3) drives lambda to 0.
Reads the log of controllers/DRO_bisection_* and produces bisection.txt and bisection.pdf/.png:
  - Psi_hat(lambda) and F_hat(lambda) = Psi_hat - lambda*rho_bar for every queried lambda;
  - finite-difference slopes compared with the bounds Psi' in [rho_bar - eps ln m, rho_bar], F' in [-eps ln m, 0];
  - best lambda after each iteration vs lambda_max / 2^(t+2).
F_hat does not depend on rho_bar (training only sees lambda), so Psi_hat for another rho_bar' is F_hat + lambda*rho_bar'.
"""
import os, re, glob, math
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
log = open(os.path.join(sorted(glob.glob(os.path.join(HERE, "controllers", "DRO_bisection_*")))[-1], "log")).read()
rho_bar = float(re.search(r"rho_bar = ([0-9.e+-]+)", log).group(1))
eps_ln_m = float(re.search(r"eps\*log\(m\) = ([0-9.e+-]+)", log).group(1))
eps = float(re.search(r"eps: ([0-9.e+-]+)", log).group(1))
lam_max = float(re.search(r"lambda bisection on \[0, ([0-9.e+-]+)\]", log).group(1))
queries = [(float(l), float(p)) for l, p in re.findall(r"lambda = ([0-9.e+]+) -> Psi_hat = ([0-9.-]+)", log)]
iters = [(int(t), float(l), float(p)) for t, l, p in
         re.findall(r"iteration (\d+)/\d+: interval .*?best lambda so far ([0-9.e+]+) \(Psi = ([0-9.-]+)\)", log)]
first = min(queries[:3], key=lambda q: q[1])
best = [(0, first[0])] + [(t, l) for t, l, _ in iters]

pts = sorted(queries)
lam = [p[0] for p in pts]
psi = [p[1] for p in pts]
F = [p - l * rho_bar for l, p in pts]

lower = rho_bar - eps_ln_m
lines = [f"rho_bar = {rho_bar:.6g}, eps*ln(m) = {eps_ln_m:.6g}  ->  Psi' >= rho_bar - eps ln m = {lower:.6g}"
         + (" > 0: Psi increasing, lambda* = 0" if lower > 0 else " (< 0: interior minimum possible)"), "",
         f"{'lambda':>8s} {'lambda*eps':>10s} {'Psi_hat':>9s} {'F_hat':>9s} | slope to next: {'dPsi/dlam':>10s} {'dF/dlam':>10s}  in bounds?"]
for k in range(len(lam)):
    line = f"{lam[k]:8.0f} {lam[k] * eps:10.2f} {psi[k]:9.2f} {F[k]:9.2f} |"
    if k + 1 < len(lam):
        dpsi = (psi[k + 1] - psi[k]) / (lam[k + 1] - lam[k])
        dF = (F[k + 1] - F[k]) / (lam[k + 1] - lam[k])
        ok = (rho_bar - eps_ln_m) <= dpsi <= rho_bar
        line += f"                {dpsi:10.5f} {dF:10.5f}  {'yes' if ok else 'NO'}"
    lines.append(line)
lines += ["", f"{'iteration':>9s} {'best lambda':>12s} {'lambda_max/2^(t+2)':>19s}"]
for t, l in best:
    lines.append(f"{t:9d} {l:12.6g} {lam_max / 2 ** (t + 2):19.6g}")
txt = "\n".join(lines)
print(txt)
open(os.path.join(HERE, "bisection.txt"), "w").write(txt + "\n")

# figure
order = {l: k + 1 for k, (l, _) in enumerate(queries)}
fig, axs = plt.subplots(1, 2, figsize=(12, 4.2))
ax = axs[0]
ax.plot([l * eps for l in lam], psi, "-o", lw=2, ms=6, color="#2a78d6",
        label=r"$\hat\Psi(\lambda)$, $\bar\rho = 2\varepsilon\ln m$ = %.4f" % rho_bar)
ax.plot([l * eps for l in lam], [f + l * 0.5 * eps_ln_m for l, f in zip(lam, F)], "--", lw=1.5, color="#86b6ef",
        label=r"same $\hat F$, $\bar\rho = \frac{1}{2}\varepsilon\ln m$ = %.4f" % (0.5 * eps_ln_m))
ax.plot([l * eps for l in lam], F, "-o", lw=2, ms=6, color="#eb6834", label=r"$\hat F(\lambda)$")
for l, p in zip(lam, psi):
    ax.annotate(str(order[l]), (l * eps, p), textcoords="offset points", xytext=(0, 7), ha="center", fontsize=8, color="#555555")
ax.set_xscale("log")
ax.set_xlabel(r"$\lambda\varepsilon$  ($\varepsilon$ = %g, log scale; numbers = query order)" % eps)
ax.set_title(r"Dual objective along the bisection", fontsize=11)
ax.legend(frameon=False, fontsize=9)
ax = axs[1]
ax.semilogy([t for t, _ in best], [l for _, l in best], "-o", lw=2, ms=7, color="#2a78d6", label=r"best $\lambda$ after iteration $t$")
ts = [t for t, _ in best]
ax.semilogy(ts, [lam_max / 2 ** (t + 2) for t in ts], ":", lw=1.5, color="#555555", label=r"$\lambda_{max}/2^{t+2}$ (left-most inner point)")
ax.set_xticks(ts)
ax.set_xlabel("bisection iteration t")
ax.set_title(r"$\lambda^\star \to 0$ when $\bar\rho > \varepsilon \ln m$", fontsize=11)
ax.legend(frameon=False, fontsize=9)
for ax in axs:
    ax.grid(True, color="#e5e5e5", lw=0.8); ax.set_axisbelow(True)
    for s in ["top", "right"]:
        ax.spines[s].set_visible(False)
fig.tight_layout()
for ext in ["pdf", "png"]:
    fig.savefig(os.path.join(HERE, f"bisection.{ext}"), bbox_inches="tight", dpi=150)
