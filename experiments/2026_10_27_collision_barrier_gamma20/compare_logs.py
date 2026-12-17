"""
Compare the nominal PB trained with the original collision term (inverse, discontinuous) and with the relaxed
log barrier: training/validation histories from the logs, and common metrics on the same data
(tracking + control, obstacles, both collision terms, number of collisions).
Outputs: comparison.txt, training_curves.pdf/.png
"""
import os, sys, re, glob
HERE = os.path.dirname(os.path.abspath(__file__))
BASE_DIR = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(1, BASE_DIR)
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from config import device
from plants import RobotsSystem, RobotsDataset
from controllers.PB_controller import PerfBoostController
from loss_functions import RobotsLoss

RUNS = {
    "PB inverse (2026-10-19)": glob.glob(os.path.join(HERE, "..", "2026_10_19_collision_term_eps0.01_gamma20", "controllers", "PB_col_*"))[0],
    "PB barrier": sorted(glob.glob(os.path.join(HERE, "controllers", "PB_barrier_*")))[-1],
}

torch.manual_seed(5)
ds = RobotsDataset(random_seed=5, horizon=100, std_ini=0.2, n_agents=2, std_process=0.05)
train_full, test = ds.get_data(num_train_samples=30, num_test_samples=500)
vi = torch.randperm(30)[:7]
train = train_full[[i for i in range(30) if i not in vi]]
s = RobotsSystem(xbar=ds.xbar, linear_plant=False, k=1.0).to(device)
common = dict(Q=torch.eye(8), alpha_u=0.1 / 400, xbar=ds.xbar, alpha_obst=5e3, alpha_col=100, min_dist=1.0, n_agents=2)
L_inv = RobotsLoss(**common, col_loss="inverse")
L_bar = RobotsLoss(**common, col_loss="barrier")


def build():
    return PerfBoostController(noiseless_forward=s.noiseless_forward, input_init=s.x_init, output_init=s.u_init,
        nn_type='SSM_MASSAI', output_amplification=1.0, massai_param='l2ru', massai_d_model=8, massai_d_state=8,
        massai_n_layers=2, massai_gamma=20.0, massai_train_gamma=True, massai_ff='LGLU2', massai_scale=1.0,
        massai_d_hidden=4, massai_nl_layers=3, massai_init='eye', massai_mode='loop').to(device)


def history(folder):
    txt = open(os.path.join(folder, "log")).read()
    h = [(int(e), float(tr), float(v)) for e, tr, v in
         re.findall(r"Epoch: (\d+) --- train loss: ([\d.]+) ---\|\|--- validation loss: ([\d.]+)", txt)]
    return h


def metrics(c, data):
    x, _, u = s.rollout(c, data)
    xb = x.reshape(*x.shape, 1)
    col_inv = (L_inv.alpha_col * L_inv.f_loss_ca(xb)).flatten()
    col_bar = (L_bar.alpha_col * L_bar.f_loss_ca(xb)).flatten()
    obst = (L_inv.alpha_obst * L_inv.f_loss_obst(xb)).flatten()
    tot_inv = L_inv(x, u, reduction="none")
    rest = tot_inv - col_inv - obst                                    # tracking + control
    return dict(rest=rest.mean().item(), obst=obst.mean().item(), col_inv=col_inv.mean().item(),
                col_bar=col_bar.mean().item(), no_col=(rest + obst).mean().item(),
                coll=float(L_inv.count_collisions(x)), umax=u.abs().max().item())


lines = ["Training / validation history (each run with its own loss; logged every 20 epochs)", ""]
hist = {}
for name, f in RUNS.items():
    h = history(f); hist[name] = h
    best = min(h, key=lambda p: p[2])
    lines.append(f"{name}:")
    lines.append("  epoch      " + " ".join(f"{e:7d}" for e, _, _ in h))
    lines.append("  train      " + " ".join(f"{t:7.1f}" for _, t, _ in h))
    lines.append("  validation " + " ".join(f"{v:7.1f}" for _, _, v in h))
    lines.append(f"  validation: start {h[0][2]:.1f}, best {best[2]:.1f} at epoch {best[0]}, end {h[-1][2]:.1f} "
                 f"({100 * (best[2] - h[0][2]) / h[0][2]:+.0f}% best vs start)")
    lines.append("")

lines.append("Returned controllers, common metrics (same data, same definitions for both):")
lines.append(f"{'run':26s} {'set':5s} | {'track+u':>8s} {'obst':>8s} {'no-col tot':>10s} | {'col inv':>8s} {'col bar':>8s} | {'#coll':>6s} {'max|u|':>6s}")
with torch.no_grad():
    for name, f in RUNS.items():
        st = torch.load(os.path.join(f, "trained_controller.pt"), map_location=device); st.pop("Q")
        c = build(); c.emme.load_state_dict(st)
        for sname, data in [("train", train), ("test", test)]:
            r = metrics(c, data)
            lines.append(f"{name:26s} {sname:5s} | {r['rest']:8.2f} {r['obst']:8.2f} {r['no_col']:10.2f} | "
                         f"{r['col_inv']:8.2f} {r['col_bar']:8.2f} | {r['coll']:6.0f} {r['umax']:6.2f}")
lines += ["", "track+u = tracking + control; no-col tot = track+u + obstacles (identical definition for both runs);",
          "col inv / col bar = collision term (x alpha_col 100) with the original / barrier definition; #coll = distance < 1"]
txt = "\n".join(lines)
print(txt)
open(os.path.join(HERE, "comparison.txt"), "w").write(txt + "\n")

fig, axs = plt.subplots(1, 2, figsize=(11, 3.8))
for ax, (name, h), col in zip(axs, hist.items(), ["#eb6834", "#2a78d6"]):
    ax.plot([p[0] for p in h], [p[1] for p in h], "-o", lw=1.5, ms=4, color=col, alpha=0.45, label="train (batch)")
    ax.plot([p[0] for p in h], [p[2] for p in h], "-o", lw=2, ms=5, color=col, label="validation")
    ax.set_title(name + (": inverse collision term" if "inverse" in name else ": log-barrier collision term"), fontsize=10)
    ax.set_xlabel("epoch"); ax.set_ylabel("loss (own definition)")
    ax.grid(True, color="#e5e5e5", lw=0.8); ax.set_axisbelow(True)
    for sp in ["top", "right"]:
        ax.spines[sp].set_visible(False)
    ax.legend(frameon=False)
fig.tight_layout()
for ext in ["pdf", "png"]:
    fig.savefig(os.path.join(HERE, f"training_curves.{ext}"), bbox_inches="tight", dpi=150)
