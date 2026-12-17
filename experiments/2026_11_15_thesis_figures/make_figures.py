"""
Figures and tables of the thesis section "Risultati" of the mountain scenario (chapter Experiments).

Uses the controllers already trained in
  ../2026_10_27_collision_barrier_gamma20            nominal PB, N = 23 and N = 75 training samples
  ../2026_10_27_DRO_bisection_barrier_eps_sweep      Sinkhorn DRO with bisection on lambda, eps = 1e-4 ... 5e-2, N = 23
  ../2026_10_27_DRO_eps1e-3_N75_bisection            Sinkhorn DRO, eps = 1e-3, N = 75
  ../2026_10_28_DRO_eps1e-2_N75_bisection            Sinkhorn DRO, eps = 1e-2, N = 75
and the test sets of ../2026_10_27_DRO_bisection_barrier_eps_sweep/data (500 sequences per process-noise level).

Run:  ../../../.venv/bin/python make_figures.py [--en]
(--en: English labels, figures saved in Presentazione/figures/en for main_english_version.tex; results.txt is not rewritten)
Outputs (in Presentazione/figures): mountain_traiettorie.pdf, mountain_bisezione.pdf, mountain_robustezza.pdf;
results.txt here (numbers used in the text and in the tables).
mountain_traiettorie.pdf uses the switch zero_input_after_w0 of PerfBoostController: the operator M receives the
reconstructed w_0 only, then zeros (open loop); results.txt also reports the open-loop statistics.
"""
import glob
import os
import re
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
EN = "--en" in sys.argv
tr = lambda it, en: en if EN else it   # label in the language of the figure
FIG_DIR = os.path.join(os.path.dirname(BASE_DIR), "Presentazione", "figures", *(["en"] if EN else []))
STD_PROCESS = [0.05, 0.1, 0.15, 0.2]   # 0.05 = training value
XBAR = torch.tensor([-2, 2, 0, 0, 2., 2, 0, 0])
plt.rcParams.update({"font.size": 9, "axes.titlesize": 9, "legend.fontsize": 8, "pdf.fonttype": 42})

sys_ = RobotsSystem(xbar=XBAR, linear_plant=False, k=1.0).to(device)
loss = RobotsLoss(Q=torch.eye(8), alpha_u=0.1 / 400, xbar=XBAR, alpha_col=100, alpha_obst=5e3, min_dist=1.0,
                  n_agents=2, col_loss="barrier")


def build():
    return PerfBoostController(noiseless_forward=sys_.noiseless_forward, input_init=sys_.x_init, output_init=sys_.u_init,
        nn_type='SSM_MASSAI', output_amplification=1.0, massai_param='l2ru', massai_d_model=8, massai_d_state=8,
        massai_n_layers=2, massai_gamma=20.0, massai_train_gamma=True, massai_ff='LGLU2', massai_scale=1.0,
        massai_d_hidden=4, massai_nl_layers=3, massai_init='eye', massai_mode='loop').to(device)


def load(folder):
    st = torch.load(os.path.join(folder, "trained_controller.pt"), map_location=device)
    st.pop("Q")
    c = build()
    c.emme.load_state_dict(st)
    return c


class ZeroController:
    """Pre-stabilizing controller only (u = 0)."""
    def reset(self):
        pass

    def __call__(self, x):
        return torch.zeros(x.shape[0], 1, 4, dtype=x.dtype, device=x.device)


def test_data(sp):
    return torch.load(os.path.join(EXP, "2026_10_27_DRO_bisection_barrier_eps_sweep", "data", f"test_stdproc{sp}.pt")).to(device)


def lambda_star_folder(exp):
    txt = open(os.path.join(EXP, exp, "bisection.txt")).read().split("lambda* =")[-1]
    return os.path.join(EXP, exp, "controllers", re.search(r"controllers/(\S+)", txt).group(1))


pb_dir = os.path.join(EXP, "2026_10_27_collision_barrier_gamma20", "controllers")
sweep_dir = os.path.join(EXP, "2026_10_27_DRO_bisection_barrier_eps_sweep", "controllers")
EPS_LABEL = {"1e-4": r"10^{-4}", "1e-3": r"10^{-3}", "1e-2": r"10^{-2}", "5e-2": r"5\cdot 10^{-2}"}
folders = {
    "PB, N=23": glob.glob(os.path.join(pb_dir, "PB_barrier_1*"))[0],
    "PB, N=75": glob.glob(os.path.join(pb_dir, "PB_barrier_N100_*"))[0],
}
for e in EPS_LABEL:
    folders[f"DRO eps={e}, N=23"] = glob.glob(os.path.join(sweep_dir, f"DRO_bis_eps{e}_*"))[0]
folders["DRO eps=1e-3, N=75"] = lambda_star_folder("2026_10_27_DRO_eps1e-3_N75_bisection")
folders["DRO eps=1e-2, N=75"] = lambda_star_folder("2026_10_28_DRO_eps1e-2_N75_bisection")
controllers = {name: load(f) for name, f in folders.items()}


def tex_name(name):
    if name.startswith("PB"):
        return "PB" + (" ($N = 75$)" if "75" in name else "")
    e = re.search(r"eps=(\S+),", name).group(1)
    return rf"DRO $\epsilon = {EPS_LABEL[e]}$" + (" ($N = 75$)" if "75" in name else "")


# ---------------- evaluation on the test sets ----------------
def evaluate(c, data):
    x, _, u = sys_.rollout(c, data)
    tot = loss(x, u, reduction="none").flatten()
    d = (x[:, :, 0:2] - x[:, :, 4:6]).norm(dim=-1)                 # distance between the two vehicles, (S, T)
    coll = (d < 1.0)
    return dict(loss=tot, coll_steps=coll.sum(-1).float(), coll_rollouts=coll.any(-1).float(), x=x)


res = {}
with torch.no_grad():
    for sp in STD_PROCESS:
        data = test_data(sp)
        res[("u = 0", sp)] = evaluate(ZeroController(), data)
        for name, c in controllers.items():
            res[(name, sp)] = evaluate(c, data)

lines = [f"{'std':>5s} {'controller':22s} {'loss':>8s} {'95% CI':>7s} {'median':>8s} {'p90':>8s} "
         f"{'coll steps/rollout':>18s} {'% rollouts coll':>15s} | {'diff vs PB same N (paired)':>28s}"]
for sp in STD_PROCESS:
    for name in ["u = 0"] + list(controllers):
        r = res[(name, sp)]
        l = r["loss"]
        line = (f"{sp:5.2f} {name:22s} {l.mean():8.2f} {1.96 * l.std() / len(l) ** 0.5:7.2f} {l.median():8.2f} "
                f"{l.quantile(0.9):8.2f} {r['coll_steps'].mean():18.3f} {100 * r['coll_rollouts'].mean():15.1f} | ")
        if name.startswith("DRO"):
            ref = res[("PB, N=75" if "75" in name else "PB, N=23", sp)]["loss"]
            dd = l - ref
            line += f"{dd.mean():+9.2f} ± {1.96 * dd.std() / len(dd) ** 0.5:6.2f} ({100 * dd.mean() / ref.mean():+6.1f}%)"
        lines.append(line)
    lines.append("")
txt = "\n".join(lines)
print(txt)
if not EN:
    open(os.path.join(HERE, "results.txt"), "w").write(
        "Test on 500 sequences per process-noise std (training: 0.05); loss = training loss (tracking + control + obstacles"
        " + collision log barrier);\ncoll steps/rollout = time steps with distance < 1 per rollout; % rollouts coll = rollouts"
        " with at least one collision;\ndiff = paired mean difference w.r.t. the nominal PB with the same N, ± 95% CI\n\n" + txt + "\n")

# ---------------- open loop: M receives w_0 only (switch zero_input_after_w0) ----------------
res_ol = {}
with torch.no_grad():
    for sp in STD_PROCESS:
        data = test_data(sp)
        res_ol[("u = 0", sp)] = res[("u = 0", sp)]
        for name, c in controllers.items():
            c.zero_input_after_w0 = True
            res_ol[(name, sp)] = evaluate(c, data)
            c.zero_input_after_w0 = False
lines_ol = [f"{'std':>5s} {'controller':22s} {'loss':>8s} {'95% CI':>7s} {'coll steps/rollout':>18s} "
            f"{'% rollouts coll':>15s} | {'closed loop: loss, % coll':>26s}"]
for sp in STD_PROCESS:
    for name in controllers:
        r, rc = res_ol[(name, sp)], res[(name, sp)]
        l = r["loss"]
        lines_ol.append(f"{sp:5.2f} {name:22s} {l.mean():8.2f} {1.96 * l.std() / len(l) ** 0.5:7.2f} "
                        f"{r['coll_steps'].mean():18.3f} {100 * r['coll_rollouts'].mean():15.1f} | "
                        f"{rc['loss'].mean():14.2f} {100 * rc['coll_rollouts'].mean():10.1f}")
    lines_ol.append("")
txt_ol = "\n".join(lines_ol)
print(txt_ol)
if not EN:
    with open(os.path.join(HERE, "results.txt"), "a") as f:
        f.write("\nOPEN LOOP (switch zero_input_after_w0: M receives the reconstructed w_0, then zeros), same test sets:\n\n"
                + txt_ol + "\n")

# ---------------- figure 1: trajectories, open loop (M receives w_0 only) ----------------
def mountains(ax):
    yy, xx = np.meshgrid(np.linspace(-3, 3, 200), np.linspace(-3, 3, 200))
    zz = np.zeros_like(xx)
    for c, cov in zip(loss.obstacle_centers, loss.obstacle_covs):
        c, cov = c.flatten().cpu().numpy(), cov.flatten().cpu().numpy()
        zz += np.exp(-0.5 * ((xx - c[0]) ** 2 / cov[0] + (yy - c[1]) ** 2 / cov[1])) / (2 * np.pi * np.sqrt(cov.prod()))
    ax.pcolormesh(xx, yy, zz, cmap="Greys", shading="gouraud", vmin=0, vmax=zz.max() * 1.1, rasterized=True)


n_show = 10
panels = [("u = 0", tr("solo controllore prestabilizzante", "pre-stabilizing controller only")), ("PB, N=23", "PB"),
          ("DRO eps=1e-2, N=23", r"DRO, $\epsilon = 10^{-2}$")]
fig, axs = plt.subplots(2, 3, figsize=(6.3, 4.4))
for row, sp in enumerate([0.05, 0.15]):
    for col, (name, title) in enumerate(panels):
        ax = axs[row, col]
        mountains(ax)
        x = res_ol[(name, sp)]["x"][:n_show].cpu()
        for k in range(n_show):
            ax.plot(x[k, :, 0], x[k, :, 1], color="tab:blue", lw=0.7, alpha=0.8)
            ax.plot(x[k, :, 4], x[k, :, 5], color="tab:orange", lw=0.7, alpha=0.8)
        ax.plot([2, -2], [-2, -2], "o", color="k", ms=3)
        ax.plot([-2, 2], [2, 2], "*", color="k", ms=6)
        r = res_ol[(name, sp)]
        ax.text(0.03, 0.03, tr("collisioni", "collisions") + f": {100 * r['coll_rollouts'].mean():.0f}% " + tr("dei rollout", "of the rollouts"),
                transform=ax.transAxes, fontsize=7, bbox=dict(fc="white", ec="none", alpha=0.8, pad=1.5))
        ax.set(xlim=(-3, 3), ylim=(-3, 3), xticks=[], yticks=[], aspect="equal")
        if row == 0:
            ax.set_title(title)
        if col == 0:
            ax.set_ylabel(rf"$\sigma_w = {sp}$")
fig.tight_layout(pad=0.4)
fig.savefig(os.path.join(FIG_DIR, "mountain_traiettorie.pdf"), dpi=300)

# ---------------- figure 2: Psi_hat(lambda) of the bisections (N = 23) ----------------
fig, axs = plt.subplots(1, 4, figsize=(6.3, 1.9))
for ax, e in zip(axs, EPS_LABEL):
    log = open(os.path.join(folders[f"DRO eps={e}, N=23"], "log")).read()
    pts = sorted({float(a): float(b) for a, b in re.findall(r"lambda = ([\d.e+]+) -> Psi_hat = ([\d.]+)", log)}.items())
    lam, psi = np.array(pts).T
    star = lam[psi.argmin()]
    ax.plot(lam * float(e), psi, "-o", color="tab:blue", ms=3, lw=1)
    ax.plot(star * float(e), psi.min(), "*", color="tab:red", ms=9, zorder=3)
    ax.set_title(rf"$\epsilon = {EPS_LABEL[e]}$")
    ax.set_xlabel(r"$\lambda\epsilon$")
    ax.grid(alpha=0.3)
axs[0].set_ylabel(r"$\widehat\Psi(\lambda)$")
fig.tight_layout(pad=0.4)
fig.savefig(os.path.join(FIG_DIR, "mountain_bisezione.pdf"))

# ---------------- figure 3: robustness to the process-noise shift ----------------
styles = {"PB, N=23": ("k", "--", "s"), "PB, N=75": ("k", "--", "s"),
          "DRO eps=1e-4, N=23": ("#9ecae1", "-", "o"), "DRO eps=1e-3, N=23": ("#4292c6", "-", "o"),
          "DRO eps=1e-2, N=23": ("#08519c", "-", "o"), "DRO eps=5e-2, N=23": ("#08306b", ":", "o"),
          "DRO eps=1e-3, N=75": ("#4292c6", "-", "o"), "DRO eps=1e-2, N=75": ("#08519c", "-", "o")}
groups = [[n for n in controllers if n.endswith("N=23")], [n for n in controllers if n.endswith("N=75")]]
fig, axs = plt.subplots(2, 2, figsize=(6.3, 4.6))
for row, names in enumerate(groups):
    for name in names:
        c, ls, mk = styles[name]
        kw = dict(color=c, ls=ls, marker=mk, ms=3.5, lw=1.3, label=tex_name(name).replace(" ($N = 75$)", ""))
        axs[row, 0].plot(STD_PROCESS, [res[(name, sp)]["loss"].mean().item() for sp in STD_PROCESS], **kw)
        axs[row, 1].plot(STD_PROCESS, [100 * res[(name, sp)]["coll_rollouts"].mean().item() for sp in STD_PROCESS], **kw)
    axs[row, 0].set_yscale("log")
    axs[row, 0].set_ylabel(f"$N = {23 if row == 0 else 75}$\n" + tr("costo medio di test", "mean test cost"))
    axs[row, 1].set_ylabel(tr("rollout con collisioni [%]", "rollouts with collisions [%]"))
    axs[row, 1].legend(frameon=False, fontsize=7)
for ax in axs.flat:
    ax.axvline(0.05, color="#999999", lw=0.8, ls=":")
    ax.set_xticks(STD_PROCESS)
    ax.grid(alpha=0.3)
for ax in axs[1]:
    ax.set_xlabel(tr(r"$\sigma_w$ dei dati di test (addestramento: $0.05$)", r"$\sigma_w$ of the test data (training: $0.05$)"))
fig.tight_layout(pad=0.4)
fig.savefig(os.path.join(FIG_DIR, "mountain_robustezza.pdf"))
print("figures saved in", FIG_DIR)
