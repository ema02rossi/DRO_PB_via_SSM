"""Psi_hat(lambda) = lambda * rho_bar + F_hat(lambda) of the bisection (Algorithm 3), read from the DRO log."""
import os, re, glob
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
log = open(os.path.join(sorted(glob.glob(os.path.join(HERE, "controllers", "DRO_bisection_*")))[-1], "log")).read()
rho_bar = float(re.search(r"rho_bar = ([0-9.e+-]+)", log).group(1))
eps = float(re.search(r"eps: ([0-9.e+-]+)", log).group(1))
pts = sorted((float(l), float(p)) for l, p in re.findall(r"lambda = ([0-9.e+]+) -> Psi_hat = ([0-9.-]+)", log))
order = [float(l) for l, _ in re.findall(r"lambda = ([0-9.e+]+) -> Psi_hat = ([0-9.-]+)", log)]
lam = [p[0] for p in pts]
psi = [p[1] for p in pts]
F = [p - l * rho_bar for l, p in pts]

fig, ax = plt.subplots(figsize=(6.5, 4))
ax.plot([l * eps for l in lam], psi, "-o", lw=2, ms=6, color="#2a78d6", label=r"$\hat\Psi(\lambda) = \lambda\bar\rho + \hat F(\lambda)$")
ax.plot([l * eps for l in lam], F, "-o", lw=2, ms=6, color="#eb6834", label=r"$\hat F(\lambda)$")
for k, l in enumerate(order):
    ax.annotate(str(k + 1), (l * eps, dict(pts)[l]), textcoords="offset points", xytext=(0, 7), ha="center", fontsize=8, color="#555555")
i = psi.index(min(psi))
ax.scatter([lam[i] * eps], [psi[i]], s=140, facecolors="none", edgecolors="#2a78d6", lw=1.5)
ax.set_xlabel(r"$\lambda\varepsilon$  ($\varepsilon$ = %g, $\bar\rho$ = %.4g)" % (eps, rho_bar))
ax.set_title("Bisection on λ (numbers = query order)", fontsize=11)
ax.grid(True, color="#e5e5e5", lw=0.8); ax.set_axisbelow(True)
for s in ["top", "right"]:
    ax.spines[s].set_visible(False)
ax.legend(frameon=False)
fig.tight_layout()
for ext in ["pdf", "png"]:
    fig.savefig(os.path.join(HERE, f"bisection.{ext}"), bbox_inches="tight", dpi=150)
for l, p, f in zip(lam, psi, F):
    print(f"lambda {l:8.0f}  lambda*eps {l*eps:6.0f}  Psi_hat {p:8.2f}  F_hat {f:7.2f}")
