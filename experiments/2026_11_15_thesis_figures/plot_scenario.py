"""
Presentation figure of the mountains scenario (Presentazione/figures/mountain_scenario.pdf): the square [-2, 2]^2,
the two Gaussian mountains of RobotsLoss, the nominal initial positions and targets of the two vehicles and the
straight paths of the pre-stabilizing controller alone (same style as mountain_traiettorie.pdf).

Run:  ../../../.venv/bin/python plot_scenario.py
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
BASE_DIR = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(1, BASE_DIR)
import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from loss_functions import RobotsLoss

OUT = os.path.join(os.path.dirname(BASE_DIR), "Presentazione", "figures", "mountain_scenario.pdf")
XBAR = torch.tensor([-2, 2, 0, 0, 2., 2, 0, 0])
plt.rcParams.update({"font.size": 9, "legend.fontsize": 8, "pdf.fonttype": 42})

loss = RobotsLoss(Q=torch.eye(8), alpha_u=0.1 / 400, xbar=XBAR, alpha_col=100, alpha_obst=5e3, min_dist=1.0,
                  n_agents=2, col_loss="barrier")

fig, ax = plt.subplots(figsize=(3.4, 3.4))
yy, xx = np.meshgrid(np.linspace(-3, 3, 200), np.linspace(-3, 3, 200))
zz = np.zeros_like(xx)
for c, cov in zip(loss.obstacle_centers, loss.obstacle_covs):
    c, cov = c.flatten().cpu().numpy(), cov.flatten().cpu().numpy()
    zz += np.exp(-0.5 * ((xx - c[0]) ** 2 / cov[0] + (yy - c[1]) ** 2 / cov[1])) / (2 * np.pi * np.sqrt(cov.prod()))
ax.pcolormesh(xx, yy, zz, cmap="Greys", shading="gouraud", vmin=0, vmax=zz.max() * 1.1, rasterized=True)
ax.plot([-2, 2, 2, -2, -2], [-2, -2, 2, 2, -2], ":", color="gray", lw=0.8)
# vehicle 1: (2, -2) -> (-2, 2); vehicle 2: (-2, -2) -> (2, 2); paths of the pre-stabilizing controller alone
for (p0, pbar, col, lab) in (((2, -2), (-2, 2), "tab:blue", "vehicle 1"), ((-2, -2), (2, 2), "tab:orange", "vehicle 2")):
    ax.annotate("", xy=pbar, xytext=p0, arrowprops=dict(arrowstyle="->", color=col, lw=1.2, ls="--"))
    ax.plot(*p0, "o", color=col, ms=7, label=lab)
    ax.plot(*pbar, "*", color=col, ms=11)
ax.set(xlim=(-3, 3), ylim=(-3, 3), aspect="equal", xlabel="$x$", ylabel="$y$")
ax.legend(loc="upper center", bbox_to_anchor=(0.5, 1.13), ncol=2, frameon=False)
fig.tight_layout(pad=0.3)
fig.savefig(OUT, dpi=300)
print("saved", os.path.abspath(OUT))
