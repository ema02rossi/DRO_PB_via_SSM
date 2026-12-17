"""
Presentation figure (Presentazione/figures/mountain_traiettorie_smooth.pdf): trajectories of the PB and DRO
(eps = 1e-2) controllers of mountain_traiettorie.pdf (N = 23 training rollouts), simulated WITHOUT process noise:
only the initial condition w_0 of the test sequences (sigma_w = 0.05 test set, sigma_0 = 0.2) is kept and
w_t = 0 for t >= 1, both in the plant and therefore in the reconstructed disturbance, so the trajectories are smooth.

Run:  ../../../.venv/bin/python plot_smooth_trajectories.py
"""
import glob
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
EXP = os.path.dirname(HERE)
BASE_DIR = os.path.dirname(EXP)
sys.path.insert(1, BASE_DIR)
import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from config import device
from plants import RobotsSystem
from controllers.PB_controller import PerfBoostController
from loss_functions import RobotsLoss

torch.set_num_threads(2)
OUT = os.path.join(os.path.dirname(BASE_DIR), "Presentazione", "figures", "mountain_traiettorie_smooth.pdf")
XBAR = torch.tensor([-2, 2, 0, 0, 2., 2, 0, 0])
plt.rcParams.update({"font.size": 9, "axes.titlesize": 9, "legend.fontsize": 8, "pdf.fonttype": 42})

# same plant, loss and controllers as make_figures.py
sys_ = RobotsSystem(xbar=XBAR, linear_plant=False, k=1.0).to(device)
loss = RobotsLoss(Q=torch.eye(8), alpha_u=0.1 / 400, xbar=XBAR, alpha_col=100, alpha_obst=5e3, min_dist=1.0,
                  n_agents=2, col_loss="barrier")


def load(folder):
    st = torch.load(os.path.join(folder, "trained_controller.pt"), map_location=device)
    st.pop("Q")
    c = PerfBoostController(noiseless_forward=sys_.noiseless_forward, input_init=sys_.x_init, output_init=sys_.u_init,
        nn_type='SSM_MASSAI', output_amplification=1.0, massai_param='l2ru', massai_d_model=8, massai_d_state=8,
        massai_n_layers=2, massai_gamma=20.0, massai_train_gamma=True, massai_ff='LGLU2', massai_scale=1.0,
        massai_d_hidden=4, massai_nl_layers=3, massai_init='eye', massai_mode='loop').to(device)
    c.emme.load_state_dict(st)
    return c


panels = [
    ("PB", glob.glob(os.path.join(EXP, "2026_10_27_collision_barrier_gamma20", "controllers", "PB_barrier_1*"))[0]),
    (r"DRO, $\epsilon = 10^{-2}$",
     glob.glob(os.path.join(EXP, "2026_10_27_DRO_bisection_barrier_eps_sweep", "controllers", "DRO_bis_eps1e-2_*"))[0]),
]

# test sequences: keep w_0 (initial condition), remove the process noise w_t, t >= 1
data = torch.load(os.path.join(EXP, "2026_10_27_DRO_bisection_barrier_eps_sweep", "data", "test_stdproc0.05.pt")).to(device)
data[:, 1:, :] = 0.0


def mountains(ax):
    yy, xx = np.meshgrid(np.linspace(-3, 3, 200), np.linspace(-3, 3, 200))
    zz = np.zeros_like(xx)
    for c, cov in zip(loss.obstacle_centers, loss.obstacle_covs):
        c, cov = c.flatten().cpu().numpy(), cov.flatten().cpu().numpy()
        zz += np.exp(-0.5 * ((xx - c[0]) ** 2 / cov[0] + (yy - c[1]) ** 2 / cov[1])) / (2 * np.pi * np.sqrt(cov.prod()))
    ax.pcolormesh(xx, yy, zz, cmap="Greys", shading="gouraud", vmin=0, vmax=zz.max() * 1.1, rasterized=True)


n_show = 10
fig, axs = plt.subplots(1, len(panels), figsize=(5.2, 2.95))
with torch.no_grad():
    for ax, (title, folder) in zip(axs, panels):
        x, _, _ = sys_.rollout(load(folder), data)
        coll = ((x[:, :, 0:2] - x[:, :, 4:6]).norm(dim=-1) < 1.0).any(-1).float().mean().item()
        mountains(ax)
        xs = x[:n_show].cpu()
        for k in range(n_show):
            ax.plot(xs[k, :, 0], xs[k, :, 1], color="tab:blue", lw=0.8, alpha=0.85)
            ax.plot(xs[k, :, 4], xs[k, :, 5], color="tab:orange", lw=0.8, alpha=0.85)
        ax.plot([2, -2], [-2, -2], "o", color="k", ms=3)
        ax.plot([-2, 2], [2, 2], "*", color="k", ms=6)
        ax.set(xlim=(-3, 3), ylim=(-3, 3), xticks=[], yticks=[], aspect="equal", title=title)
        print(f"{title}: collisions in {100 * coll:.1f}% of the {data.shape[0]} noise-free rollouts")
fig.tight_layout(pad=0.6)
fig.savefig(OUT, dpi=300)
print("saved", os.path.abspath(OUT))
