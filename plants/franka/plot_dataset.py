"""Thesis figure of the FR3 process-noise dataset (Presentazione/figures/franka_dataset.pdf).

Left: joint 1 position q_1(t) of the 30 PD rollouts collected in Gazebo (raw rollouts at 1 kHz).
Right: norm of the position and velocity parts of the disturbance w_t at 100 Hz (dataset_100Hz.pt, t >= 1),
       mean over the rollouts and range (min-max).

Run from the thesis root:  .venv/bin/python DRO_PB_via_SSM/plants/franka/plot_dataset.py [--en]
(--en: English labels, saved in Presentazione/figures/en for main_english_version.tex)
"""
import glob
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
RAW_DIR = os.path.expanduser("~/franka/franka_ros2/pb_dataset/dataset_grezzo")
EN = "--en" in sys.argv
tr = lambda it, en: en if EN else it   # label in the language of the figure
OUT = os.path.join(HERE, "..", "..", "..", "Presentazione", "figures", *(["en"] if EN else []), "franka_dataset.pdf")
plt.rcParams.update({"font.size": 9, "legend.fontsize": 8, "pdf.fonttype": 42})

fig, axs = plt.subplots(1, 2, figsize=(6.3, 2.6))
# joint 1 of the raw rollouts
for f in sorted(glob.glob(os.path.join(RAW_DIR, "rollout_*.npz"))):
    raw = np.load(f)
    t = np.arange(len(raw["q"])) * float(raw["dt"])
    axs[0].plot(t, raw["q"][:, 0], color="tab:blue", lw=0.6, alpha=0.6)
axs[0].axhline(np.pi / 2, color="k", ls="--", lw=0.8)
axs[0].set(xlabel="$t$ [s]", ylabel="$q_1$ [rad]")
axs[0].text(0.02, np.pi / 2 - 0.12, r"$q_{d,1} = \pi/2$", fontsize=8)

# norm of the disturbance at 100 Hz
data = torch.load(os.path.join(HERE, "dataset_100Hz.pt"))
w = data["dataset"][:, 1:, :].numpy()                 # t >= 1 (w_0 is the initial condition)
n = w.shape[2] // 2
t = np.arange(1, w.shape[1] + 1) * data["dt"]
for part, sl, col, lab in (("q", slice(0, n), "tab:orange", tr(r"$\|w_{q,t}\|$ (posizioni)", r"$\|w_{q,t}\|$ (positions)")),
                           ("dq", slice(n, 2 * n), "tab:green", tr(r"$\|w_{\dot q,t}\|$ (velocità)", r"$\|w_{\dot q,t}\|$ (velocities)"))):
    nrm = np.linalg.norm(w[:, :, sl], axis=2)
    axs[1].plot(t, nrm.mean(0), color=col, lw=1.3, label=lab)
    axs[1].fill_between(t, nrm.min(0), nrm.max(0), color=col, alpha=0.25, lw=0)
axs[1].set_yscale("log")
axs[1].set(xlabel="$t$ [s]", ylabel=tr("norma del disturbo", "disturbance norm"))
axs[1].legend(frameon=False, loc="center right")
for ax in axs:
    ax.grid(alpha=0.3)
fig.tight_layout(pad=0.4)
fig.savefig(OUT)
print("saved", os.path.abspath(OUT))
