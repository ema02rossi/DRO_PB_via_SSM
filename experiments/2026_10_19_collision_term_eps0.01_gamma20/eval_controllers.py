"""
Loss terms of the controllers in ./controllers on the training set (23) and on the nominal test set (500),
plus the validation history from their logs. Outputs: results.txt, validation_curves.pdf/.png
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

torch.manual_seed(5)
ds = RobotsDataset(random_seed=5, horizon=100, std_ini=0.2, n_agents=2, std_process=0.05)
train_full, test = ds.get_data(num_train_samples=30, num_test_samples=500)
vi = torch.randperm(30)[:7]
train = train_full[[i for i in range(30) if i not in vi]]
s = RobotsSystem(xbar=ds.xbar, linear_plant=False, k=1.0).to(device)
L = RobotsLoss(Q=torch.eye(8), alpha_u=0.1 / 400, xbar=ds.xbar, alpha_col=100, alpha_obst=5e3, min_dist=1.0, n_agents=2)


def build():
    return PerfBoostController(noiseless_forward=s.noiseless_forward, input_init=s.x_init, output_init=s.u_init,
        nn_type='SSM_MASSAI', output_amplification=1.0, massai_param='l2ru', massai_d_model=8, massai_d_state=8,
        massai_n_layers=2, massai_gamma=20.0, massai_train_gamma=True, massai_ff='LGLU2', massai_scale=1.0,
        massai_d_hidden=4, massai_nl_layers=3, massai_init='eye', massai_mode='loop').to(device)


def terms(c, data):
    x, _, u = s.rollout(c, data)
    xb = x.reshape(*x.shape, 1)
    tot = L(x, u, reduction="none")
    co = (L.alpha_col * L.f_loss_ca(xb)).flatten()
    ob = (L.alpha_obst * L.f_loss_obst(xb)).flatten()
    return dict(tot=tot.mean().item(), co=co.mean().item(), ob=ob.mean().item(), rest=(tot - co - ob).mean().item(),
                med=tot.median().item(), p90=tot.quantile(0.9).item(), mx=tot.max().item(),
                coll=float(L.count_collisions(x)), umax=u.abs().max().item())


runs = {}
for f in sorted(glob.glob(os.path.join(HERE, "controllers", "*"))):
    if os.path.isfile(os.path.join(f, "trained_controller.pt")):
        runs["PB" if os.path.basename(f).startswith("PB") else "DRO ε = 0.01"] = f

lines = [f"{'run':12s} | {'val ep0':>8s} {'val best':>8s} {'@ep':>4s} {'val end':>8s} | {'set':5s} {'loss':>8s} {'track+u':>8s} "
         f"{'obst':>8s} {'collis.':>8s} {'median':>7s} {'p90':>7s} {'max':>8s} {'#coll':>6s} {'max|u|':>6s}"]
hist = {}
with torch.no_grad():
    for name, f in runs.items():
        h = [(int(e), float(v)) for e, v in re.findall(r"Epoch: (\d+) .*?validation loss: ([\d.]+)", open(os.path.join(f, "log")).read())]
        hist[name] = h
        best = min(h, key=lambda p: p[1])
        st = torch.load(os.path.join(f, "trained_controller.pt"), map_location=device); st.pop("Q")
        c = build(); c.emme.load_state_dict(st)
        for sname, data in [("train", train), ("test", test)]:
            r = terms(c, data)
            lines.append(f"{name:12s} | {h[0][1]:8.2f} {best[1]:8.2f} {best[0]:4d} {h[-1][1]:8.2f} | {sname:5s} {r['tot']:8.2f} {r['rest']:8.2f} "
                         f"{r['ob']:8.2f} {r['co']:8.2f} {r['med']:7.2f} {r['p90']:7.2f} {r['mx']:8.1f} {r['coll']:6.0f} {r['umax']:6.2f}")
txt = "\n".join(lines)
print(txt)
open(os.path.join(HERE, "results.txt"), "w").write(
    txt + "\n\nloss = tracking + control + obstacles + collision term (alpha_col 100, min_dist 1); "
          "#coll = robot-robot collisions (distance < 1); returned model = best validation among logged epochs\n")

fig, ax = plt.subplots(figsize=(6.5, 4))
for (name, h), col in zip(hist.items(), ["#2a78d6", "#eb6834"]):
    ax.plot([p[0] for p in h], [p[1] for p in h], "-o", lw=2, ms=5, color=col, label=name, ls="--" if name == "PB" else "-")
ax.set_xlabel("epoch"); ax.set_title("Validation loss (7 rollouts), with collision term", fontsize=11)
ax.grid(True, color="#e5e5e5", lw=0.8); ax.set_axisbelow(True)
for sp in ["top", "right"]:
    ax.spines[sp].set_visible(False)
ax.legend(frameon=False)
fig.tight_layout()
for ext in ["pdf", "png"]:
    fig.savefig(os.path.join(HERE, f"validation_curves.{ext}"), bbox_inches="tight", dpi=150)
