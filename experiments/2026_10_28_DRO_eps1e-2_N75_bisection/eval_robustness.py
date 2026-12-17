"""
Robustness test with 75 training samples: nominal PB vs Sinkhorn DRO (eps = 1e-2, lambda* from the parallel
bisection of this folder); the same two methods with 23 samples are added for reference. All trained with
std_process = 0.05, the log-barrier collision term and gamma_hat 20.
Test on fresh datasets with increasing process noise; every controller sees exactly the same sequences, so the
differences with respect to PB are paired.

Run:  ../../../.venv/bin/python eval_robustness.py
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

STD_PROCESS = [0.05, 0.1, 0.15, 0.2]   # 0.05 = training value
N_TEST, STD_INI, T, GAMMA = 500, 0.2, 100, 20.0
XBAR = torch.tensor([-2, 2, 0, 0, 2., 2, 0, 0])
X0 = torch.tensor([2., -2, 0, 0, -2, -2, 0, 0])
PB_DIR = os.path.join(HERE, "..", "2026_10_27_collision_barrier_gamma20", "controllers")
REF = "PB (N=75)"
SWEEP_DIR = os.path.join(HERE, "..", "2026_10_27_DRO_bisection_barrier_eps_sweep", "controllers")

sys_ = RobotsSystem(xbar=XBAR, linear_plant=False, k=1.0).to(device)
loss = RobotsLoss(Q=torch.eye(8), alpha_u=0.1 / 400, xbar=XBAR, alpha_col=100, alpha_obst=5e3, min_dist=1.0,
                  n_agents=2, col_loss="barrier")


def build():
    return PerfBoostController(noiseless_forward=sys_.noiseless_forward, input_init=sys_.x_init, output_init=sys_.u_init,
        nn_type='SSM_MASSAI', output_amplification=1.0, massai_param='l2ru', massai_d_model=8, massai_d_state=8,
        massai_n_layers=2, massai_gamma=GAMMA, massai_train_gamma=True, massai_ff='LGLU2', massai_scale=1.0,
        massai_d_hidden=4, massai_nl_layers=3, massai_init='eye', massai_mode='loop').to(device)


def load(folder):
    st = torch.load(os.path.join(folder, "trained_controller.pt"), map_location=device); st.pop("Q")
    c = build(); c.emme.load_state_dict(st)
    return c


def test_data(std_process):
    """Same sequences as ../2026_10_27_DRO_bisection_barrier_eps_sweep/data. 500 fresh sequences: t = 0 initial condition (x0 - xbar) + N(0, std_ini^2), t >= 1 process noise N(0, std_process^2)."""
    path = os.path.join(HERE, "..", "2026_10_27_DRO_bisection_barrier_eps_sweep", "data", f"test_stdproc{std_process}.pt")
    if not os.path.isfile(path):
        ds = RobotsDataset.__new__(RobotsDataset)
        ds.horizon, ds.n_agents, ds.std_ini, ds.std_process, ds.x0, ds.xbar = T, 2, STD_INI, std_process, X0, XBAR
        torch.manual_seed(2026)
        os.makedirs(os.path.dirname(path), exist_ok=True)
        torch.save(ds._generate_data(N_TEST), path)
    return torch.load(path).to(device)


def evaluate(c, data):
    x, _, u = sys_.rollout(c, data)
    xb = x.reshape(*x.shape, 1)
    tot = loss(x, u, reduction="none")
    col = (loss.alpha_col * loss.f_loss_ca(xb)).flatten()
    return tot, tot - col, float(loss.count_collisions(x))


controllers = {}
for f in sorted(glob.glob(os.path.join(PB_DIR, "PB_barrier_*"))):
    if os.path.isfile(os.path.join(f, "trained_controller.pt")):
        controllers["PB (N=75)" if "N100" in f else "PB (N=23)"] = load(f)
star = re.search(r"controllers/(\S+)", open(os.path.join(HERE, "bisection.txt")).read().split("lambda* =")[-1]).group(1)
controllers["DRO eps=1e-2 (N=75)"] = load(os.path.join(HERE, "controllers", star))
controllers["DRO eps=1e-2 (N=23)"] = load(glob.glob(os.path.join(SWEEP_DIR, "DRO_bis_eps1e-2_*"))[0])
order = ["PB (N=75)", "DRO eps=1e-2 (N=75)", "PB (N=23)", "DRO eps=1e-2 (N=23)"]
controllers = {k: controllers[k] for k in order if k in controllers}

res = {}
with torch.no_grad():
    for sp in STD_PROCESS:
        data = test_data(sp)
        for name, c in controllers.items():
            res[(name, sp)] = evaluate(c, data)

lines = [f"{'std_process':>11s} {'controller':22s} {'loss':>8s} {'no-col':>8s} {'median':>7s} {'p90':>8s} {'#coll':>6s} | "
         f"{'diff vs ' + REF + ' (paired)':>26s} {'rel.':>7s}"]
for sp in STD_PROCESS:
    ref = res[(REF, sp)][0]
    for name in controllers:
        tot, nocol, coll = res[(name, sp)]
        line = (f"{sp:11.2f} {name:22s} {tot.mean():8.2f} {nocol.mean():8.2f} {tot.median():7.2f} "
                f"{tot.quantile(0.9):8.2f} {coll:6.0f} | ")
        if name != REF:
            d = tot - ref
            ci = 1.96 * d.std() / len(d) ** 0.5
            line += f"{d.mean():+14.2f} ± {ci:7.2f}    {100 * d.mean() / ref.mean():+6.1f}%"
        lines.append(line)
    lines.append("")
txt = "\n".join(lines)
print(txt)
open(os.path.join(HERE, "results.txt"), "w").write(
    txt + "\nloss = tracking + control + obstacles + collision log barrier (as in training); no-col = loss without the "
          "collision term;\n#coll = robot-robot collisions (distance < 1); diff = mean of (cost - cost of PB N=23) on the "
          "same 500 sequences, ± 95% confidence interval\n")

# figure: mean test loss vs std_process (left) and paired difference w.r.t. PB N=23 in % (right)
palette = ["#c98500", "#1c5cab", "#eb6834", "#86b6ef"]
fig, axs = plt.subplots(1, 2, figsize=(12, 4.2))
for (name, _), col in zip(controllers.items(), palette):
    pb = name.startswith("PB")
    axs[0].plot(STD_PROCESS, [res[(name, sp)][0].mean().item() for sp in STD_PROCESS], "-o", lw=2, ms=5,
                color=col, label=name, ls="--" if pb else "-")
    if name == REF:
        continue
    rel, err = [], []
    for sp in STD_PROCESS:
        d, r = res[(name, sp)][0] - res[(REF, sp)][0], res[(REF, sp)][0].mean()
        rel.append(100 * d.mean().item() / r.item())
        err.append(100 * 1.96 * d.std().item() / len(d) ** 0.5 / r.item())
    axs[1].errorbar(STD_PROCESS, rel, yerr=err, fmt="-o", lw=2, ms=5, capsize=3, color=col, label=name,
                    ls="--" if pb else "-")
axs[1].axhline(0, color=palette[0], lw=1.5, ls="--")
axs[0].set_yscale("log")
axs[0].set_title("Test loss (500 rollouts), γ̂ = 20, log-barrier collision term", fontsize=10)
axs[1].set_title(f"Difference w.r.t. {REF} (paired, 95% CI)", fontsize=10)
axs[1].yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(decimals=0))
for ax in axs:
    ax.axvline(0.05, color="#999999", lw=1, ls=":")
    ax.set_xticks(STD_PROCESS)
    ax.set_xlabel("std of the process noise in the test data (training: 0.05)")
    ax.grid(True, color="#e5e5e5", lw=0.8); ax.set_axisbelow(True)
    for s_ in ["top", "right"]:
        ax.spines[s_].set_visible(False)
axs[0].legend(frameon=False, fontsize=8)
fig.tight_layout()
for ext in ["pdf", "png"]:
    fig.savefig(os.path.join(HERE, f"robustness.{ext}"), bbox_inches="tight", dpi=150)
