"""Thesis figure of the FR3 task (Presentazione/figures/franka_compito.pdf): top view of the arm in the initial
configuration q0 and in the set-point q_d, with the points checked by the obstacle barrier of FrankaLoss
(points_per_segment = 4: 20 points), the two cylinders (real radius, radius of the loss, activation distance),
the end-effector path of the PD controller and the start / goal markers of the Gazebo world.

Run from the thesis root:  .venv/bin/python DRO_PB_via_SSM/plants/franka/plot_task.py [--en]
(--en: English labels, saved in Presentazione/figures/en for main_english_version.tex)
"""
import math
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pinocchio as pin
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(1, os.path.dirname(os.path.dirname(HERE)))
from loss_functions import FrankaLoss
from plants.franka.franka_sys import Q_DESIRED

EN = "--en" in sys.argv
tr = lambda it, en: en if EN else it   # label in the language of the figure
OUT = os.path.join(HERE, "..", "..", "..", "Presentazione", "figures", *(["en"] if EN else []), "franka_compito.pdf")
plt.rcParams.update({"font.size": 9, "legend.fontsize": 7.5, "pdf.fonttype": 42})

CENTERS = [(0.217082, 0.217082), (0.217082, -0.217082)]
R_REAL, R_LOSS, S_ATT = 0.03, 0.12, 0.08
q_d = np.array(Q_DESIRED)
q_0 = q_d.copy()
q_0[0] = 0.0

loss = FrankaLoss(xbar=torch.zeros(1, 12), obstacle_center=CENTERS, obstacle_radius=R_LOSS, act_dist=S_ATT,
                  points_per_segment=4)
model = pin.buildModelFromUrdf(os.path.join(HERE, "fr3.urdf"))
data = model.createData()


def arm(q):
    """Origins O1..O7 (as in the loss), end effector (fr3_link8) and the 20 barrier points."""
    qt = torch.tensor(q[:6], dtype=torch.float64).reshape(1, 6)
    origins = loss.frame_origins(qt)[0].numpy()
    points = loss.barrier_points(torch.cat([qt, torch.zeros(1, 6, dtype=torch.float64)], 1).reshape(1, 1, 12))[0, 0].numpy()
    pin.framesForwardKinematics(model, data, q)
    ee = data.oMf[model.getFrameId("fr3_link8")].translation.copy()
    return origins, ee, points


fig, ax = plt.subplots(figsize=(5.0, 5.6))
for k, (cx, cy) in enumerate(CENTERS):
    ax.add_patch(plt.Circle((cx, cy), R_LOSS + S_ATT, color="tab:blue", alpha=0.07, lw=0,
                            label=tr("zona di attivazione della barriera", "activation region of the barrier") if k == 0 else None))
    ax.add_patch(plt.Circle((cx, cy), R_LOSS, fill=False, ls="--", color="tab:blue", lw=1,
                            label=tr(r"raggio nella loss $r = 0.12\,$m", r"radius in the loss $r = 0.12\,$m") if k == 0 else None))
    ax.add_patch(plt.Circle((cx, cy), R_REAL, color="tab:blue", lw=0,
                            label=tr(r"cilindro ($0.03\,$m)", r"cylinder ($0.03\,$m)") if k == 0 else None))
    ax.text(cx + 0.02, cy + (0.13 if cy > 0 else -0.16), tr("cilindro", "cylinder") + f" {k + 1}", fontsize=8, color="tab:blue")
th = np.linspace(0, math.pi / 2, 100)
ee0 = arm(q_0)[1]
rad = math.hypot(ee0[0], ee0[1])
ax.plot(rad * np.cos(th), rad * np.sin(th), ":", color="gray", lw=1, label=tr("percorso dell'estremità (solo PD)", "end-effector path (PD only)"))
for q, col, lab in ((q_0, "tab:green", tr("configurazione iniziale $q_0$", "initial configuration $q_0$")), (q_d, "tab:red", tr("configurazione finale $q_d$", "final configuration $q_d$"))):
    origins, ee, points = arm(q)
    chain = np.vstack([origins, ee])
    ax.plot(chain[:, 0], chain[:, 1], "-", color=col, lw=2.5, alpha=0.45, label=lab)
    ax.plot(points[:, 0], points[:, 1], "o", color=col, ms=2.5)
    ax.plot(ee[0], ee[1], "o", color=col, ms=8, mfc="none", mew=1.5)
ax.plot([], [], "o", color="k", ms=2.5, label=tr("punti della barriera (20)", "barrier points (20)"))
ax.plot(0, 0, "ks", ms=6, label=tr("base del robot", "robot base"))
ax.set(xlabel="$x$ [m]", ylabel="$y$ [m]", aspect="equal", xlim=(-0.25, 0.62), ylim=(-0.5, 0.55))
ax.grid(alpha=0.3)
ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=2, frameon=False)
fig.tight_layout(pad=0.3)
fig.savefig(OUT)
print("saved", os.path.abspath(OUT), "| end-effector radius", round(rad, 4))
