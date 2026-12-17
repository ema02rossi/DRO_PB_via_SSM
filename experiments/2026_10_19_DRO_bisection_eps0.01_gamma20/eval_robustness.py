"""
Robustness of PB vs Sinkhorn DRO (eps = 0.01, lambda from the bisection) to a distribution shift of the process noise.

All controllers in ./controllers were trained on the nominal data (std_process = 0.05, std_ini = 0.2,
gamma_hat = 20, collision term off). Here they are tested on fresh datasets with larger process noise.
Every controller sees exactly the same test sequences, so the differences w.r.t. PB are paired.

Run from anywhere:  ../../../.venv/bin/python eval_robustness.py
Outputs: data/test_stdproc*.pt, results.txt, robustness.pdf/.png
"""
import os, sys, glob, re
HERE = os.path.dirname(os.path.abspath(__file__))
BASE_DIR = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(1, BASE_DIR)
import torch
import matplotlib, matplotlib.ticker
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from config import device
from plants import RobotsSystem, RobotsDataset
from controllers.PB_controller import PerfBoostController
from loss_functions import RobotsLoss

STD_PROCESS = [0.05, 0.1, 0.15, 0.2]   # 0.05 = nominal (training) value
N_TEST, STD_INI, T, GAMMA = 500, 0.2, 100, 20.0
XBAR = torch.tensor([-2, 2, 0, 0, 2., 2, 0, 0])
X0 = torch.tensor([2., -2, 0, 0, -2, -2, 0, 0])

sys_ = RobotsSystem(xbar=XBAR, linear_plant=False, k=1.0).to(device)
loss = RobotsLoss(Q=torch.eye(8), alpha_u=0.1 / 400, xbar=XBAR, alpha_col=None, alpha_obst=5e3, min_dist=None, n_agents=2)
counter = RobotsLoss(Q=torch.eye(8), xbar=XBAR, alpha_col=1.0, min_dist=1.0, n_agents=2)


def build():
    return PerfBoostController(noiseless_forward=sys_.noiseless_forward, input_init=sys_.x_init, output_init=sys_.u_init,
        nn_type='SSM_MASSAI', output_amplification=1.0, massai_param='l2ru', massai_d_model=8, massai_d_state=8,
        massai_n_layers=2, massai_gamma=GAMMA, massai_train_gamma=True, massai_ff='LGLU2', massai_scale=1.0,
        massai_d_hidden=4, massai_nl_layers=3, massai_init='eye', massai_mode='loop').to(device)


def test_data(std_process):
    """500 fresh sequences: t = 0 initial condition (x0 - xbar) + N(0, std_ini^2), t >= 1 process noise N(0, std_process^2)."""
    path = os.path.join(HERE, "data", f"test_stdproc{std_process}.pt")
    if not os.path.isfile(path):
        ds = RobotsDataset.__new__(RobotsDataset)
        ds.horizon, ds.n_agents, ds.std_ini, ds.std_process, ds.x0, ds.xbar = T, 2, STD_INI, std_process, X0, XBAR
        torch.manual_seed(2026)
        os.makedirs(os.path.dirname(path), exist_ok=True)
        torch.save(ds._generate_data(N_TEST), path)
    return torch.load(path).to(device)


def per_rollout_cost(controller, data):
    x, _, u = sys_.rollout(controller, data)
    return loss(x, u, reduction="none"), float(counter.count_collisions(x))


def label(folder):
    name = os.path.basename(folder)
    if name.startswith("PB"):
        return "PB"
    if name.startswith("DRO_bisection"):
        lam = re.findall(r"lambda bisection finished.*?<-- lambda\*", open(os.path.join(folder, "log")).read(), re.S)
        lam = re.findall(r"lambda = ([0-9.e+-]+)\s+Psi_hat = [0-9.-]+\s+<-- lambda\*", lam[0])[0] if lam else "?"
        return f"DRO bisection (λ* = {float(lam):.3g})"
    return "DRO fixed λ = 1.89e4"


def eps_of(lbl):
    return {"PB": 0}.get(lbl, 1 if "fixed" in lbl else 2)


controllers = {}
for f in sorted(glob.glob(os.path.join(HERE, "controllers", "*"))):
    if not os.path.isfile(os.path.join(f, "trained_controller.pt")):
        continue
    st = torch.load(os.path.join(f, "trained_controller.pt"), map_location=device); st.pop("Q")
    c = build(); c.emme.load_state_dict(st)
    controllers[label(f)] = c
controllers = dict(sorted(controllers.items(), key=lambda kv: eps_of(kv[0])))

res = {}
with torch.no_grad():
    for sp in STD_PROCESS:
        data = test_data(sp)
        for name, c in controllers.items():
            res[(name, sp)] = per_rollout_cost(c, data)

lines = [f"{'std_process':>11s} {'controller':32s} {'mean loss':>9s} {'median':>7s} {'p90':>7s} {'coll':>6s} | "
         f"{'diff vs PB (paired)':>22s} {'rel.':>7s}"]
for sp in STD_PROCESS:
    f_pb = res[("PB", sp)][0]
    for name in controllers:
        f, col = res[(name, sp)]
        line = f"{sp:11.2f} {name:32s} {f.mean():9.2f} {f.median():7.2f} {f.quantile(0.9):7.2f} {col:6.0f} | "
        if name != "PB":
            d = f - f_pb
            ci = 1.96 * d.std() / len(d) ** 0.5
            line += f"{d.mean():+10.2f} ± {ci:6.2f}    {100 * d.mean() / f_pb.mean():+6.1f}%"
        lines.append(line)
    lines.append("")
txt = "\n".join(lines)
print(txt)
open(os.path.join(HERE, "results.txt"), "w").write(
    txt + "\nloss = tracking + control + obstacles (no collision term); coll = robot-robot collisions (distance < 1)\n"
          "diff vs PB = mean of (cost_DRO - cost_PB) over the same 500 sequences, ± 95% confidence interval\n")

# figure: (left) mean test loss vs std_process; (right) paired difference w.r.t. PB in %, with 95% CI.
shown = list(controllers)
palette = dict(zip(shown, ["#eb6834", "#86b6ef", "#184f95"]))
fig, axs = plt.subplots(1, 2, figsize=(11, 4))
for name in shown:
    axs[0].plot(STD_PROCESS, [res[(name, sp)][0].mean().item() for sp in STD_PROCESS], "-o", lw=2, ms=6,
                color=palette[name], label=name, ls="--" if name == "PB" else "-")
    if name == "PB":
        continue
    rel, err = [], []
    for sp in STD_PROCESS:
        d, f_pb = res[(name, sp)][0] - res[("PB", sp)][0], res[("PB", sp)][0].mean()
        rel.append(100 * d.mean().item() / f_pb.item())
        err.append(100 * 1.96 * d.std().item() / len(d) ** 0.5 / f_pb.item())
    axs[1].errorbar(STD_PROCESS, rel, yerr=err, fmt="-o", lw=2, ms=6, capsize=4, color=palette[name], label=name)
axs[1].axhline(0, color="#eb6834", lw=1.5, ls="--", label="PB")
axs[0].set_title("Test loss (500 rollouts), γ̂ = 20, ε = 0.01", fontsize=11)
axs[1].set_title("Difference w.r.t. PB (paired, 95% CI)", fontsize=11)
axs[1].yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(decimals=0))
for ax in axs:
    ax.axvline(0.05, color="#999999", lw=1, ls=":")
    ax.set_xticks(STD_PROCESS)
    ax.set_xlabel("std of the process noise in the test data (training: 0.05)")
    ax.grid(True, color="#e5e5e5", lw=0.8); ax.set_axisbelow(True)
    for s_ in ["top", "right"]:
        ax.spines[s_].set_visible(False)
axs[0].legend(frameon=False)
fig.tight_layout()
for ext in ["pdf", "png"]:
    fig.savefig(os.path.join(HERE, f"robustness.{ext}"), bbox_inches="tight", dpi=150)
