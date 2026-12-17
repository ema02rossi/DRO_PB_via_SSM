"""
Optimization diagnostics of the nominal PB training with and without the robot-robot collision term.

Same setting as controllers/PB_* (gamma_hat 20, Adam lr 2e-3, 200 epochs, batch 5, std_process 0.05), but every
Adam step is logged: batch loss, collision part of the loss, gradient norm of the whole loss and of the collision
term alone. The validation loss (7 samples) is logged every 10 epochs.

The collision term (loss_functions/robots_loss.py, f_loss_ca) is, per time step and pair of robots,
    alpha_col * 1/(d^2 + 1e-3) * 1{d < min_dist + 0.2}
- it jumps from 0 to alpha_col/1.44 when d crosses 1.2 (discontinuity: the indicator is detached, no gradient);
- it grows up to alpha_col * 1000 for d -> 0, with derivative w.r.t. d^2 up to alpha_col * 1e6 (near-singular).

Usage:  ../../../.venv/bin/python gradient_diagnostics.py --col True|False   (one training per call)
        ../../../.venv/bin/python gradient_diagnostics.py --plot             (figure from the saved logs)
"""
import os, sys, argparse, time
HERE = os.path.dirname(os.path.abspath(__file__))
BASE_DIR = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(1, BASE_DIR)
import torch
from torch.utils.data import DataLoader
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from config import device
from plants import RobotsSystem, RobotsDataset
from controllers.PB_controller import PerfBoostController
from loss_functions import RobotsLoss

parser = argparse.ArgumentParser()
parser.add_argument("--col", type=lambda s: s.lower() == "true", default=True)
parser.add_argument("--plot", action="store_true")
parser.add_argument("--epochs", type=int, default=200)
args = parser.parse_args()
OUT = os.path.join(HERE, "diagnostics")
os.makedirs(OUT, exist_ok=True)


def run(col):
    # data and split as in minimal_example/run.py
    torch.manual_seed(5)
    ds = RobotsDataset(random_seed=5, horizon=100, std_ini=0.2, n_agents=2, std_process=0.05)
    train_full, _ = ds.get_data(num_train_samples=30, num_test_samples=500)
    vi = torch.randperm(30)[:7]
    train = train_full[[i for i in range(30) if i not in vi]]
    valid = train_full[vi]
    s = RobotsSystem(xbar=ds.xbar, linear_plant=False, k=1.0).to(device)
    loss = RobotsLoss(Q=torch.eye(8), alpha_u=0.1 / 400, xbar=ds.xbar, alpha_col=100 if col else None,
                      alpha_obst=5e3, min_dist=1.0 if col else None, n_agents=2)
    col_term = RobotsLoss(Q=torch.eye(8), xbar=ds.xbar, alpha_col=100, min_dist=1.0, n_agents=2)
    ctl = PerfBoostController(noiseless_forward=s.noiseless_forward, input_init=s.x_init, output_init=s.u_init,
        nn_type='SSM_MASSAI', output_amplification=1.0, massai_param='l2ru', massai_d_model=8, massai_d_state=8,
        massai_n_layers=2, massai_gamma=20.0, massai_train_gamma=True, massai_ff='LGLU2', massai_scale=1.0,
        massai_d_hidden=4, massai_nl_layers=3, massai_init='eye', massai_mode='loop').to(device)
    params = [p for p in ctl.parameters() if p.requires_grad]
    opt = torch.optim.Adam(params, lr=2e-3)
    loader = DataLoader(train, batch_size=5, shuffle=True)

    def collision_only(x):
        return 100 * col_term.f_loss_ca(x.reshape(*x.shape, 1)).mean()

    log = {"step_loss": [], "step_col": [], "grad_norm": [], "grad_norm_col": [], "val_epoch": [], "val": [], "val_col": []}
    t0 = time.time()
    for epoch in range(args.epochs + 1):
        if epoch % 10 == 0:
            with torch.no_grad():
                x, _, u = s.rollout(ctl, valid)
                log["val_epoch"].append(epoch)
                log["val"].append(loss(x, u).item())
                log["val_col"].append(collision_only(x).item())
            print(f"epoch {epoch:4d} | val loss {log['val'][-1]:9.2f} (collision part {log['val_col'][-1]:8.2f}) | {time.time() - t0:5.0f} s",
                  flush=True)
        if epoch == args.epochs:
            break
        for batch in loader:
            x, _, u = s.rollout(ctl, batch, train=True)
            # gradient of the collision term alone (diagnostic, not used for the update)
            c = collision_only(x)
            g_col = torch.autograd.grad(c, params, retain_graph=True, allow_unused=True)
            log["grad_norm_col"].append(torch.sqrt(sum((g ** 2).sum() for g in g_col if g is not None)).item())
            # Adam step on the training loss
            opt.zero_grad()
            l = loss(x, u)
            l.backward()
            log["grad_norm"].append(torch.sqrt(sum((p.grad ** 2).sum() for p in params if p.grad is not None)).item())
            log["step_loss"].append(l.item())
            log["step_col"].append(c.item())
            opt.step()
    torch.save(log, os.path.join(OUT, f"log_col{col}.pt"))


def plot():
    logs = {c: torch.load(os.path.join(OUT, f"log_col{c}.pt")) for c in [False, True]}
    colors = {False: "#2a78d6", True: "#eb6834"}
    names = {False: "without collision term", True: "with collision term"}
    fig, axs = plt.subplots(1, 3, figsize=(15, 4))
    for c, lg in logs.items():
        steps = range(len(lg["grad_norm"]))
        axs[0].plot(steps, lg["grad_norm"], lw=0.8, color=colors[c], label=names[c])
        axs[1].plot(steps, lg["step_loss"], lw=0.8, color=colors[c], label=names[c])
        axs[2].plot(lg["val_epoch"], lg["val"], "-o", lw=2, ms=4, color=colors[c], label=names[c] + " (total)")
        if c:
            axs[2].plot(lg["val_epoch"], lg["val_col"], "--", lw=1.5, color=colors[c], label="collision part")
    axs[0].set_yscale("log"); axs[0].set_title("Gradient norm at each Adam step", fontsize=11); axs[0].set_xlabel("step (5 per epoch)")
    axs[1].set_yscale("log"); axs[1].set_title("Training loss of the batch (log scale)", fontsize=11); axs[1].set_xlabel("step (5 per epoch)")
    axs[2].set_title("Validation loss (7 rollouts)", fontsize=11); axs[2].set_xlabel("epoch")
    for ax in axs:
        ax.grid(True, color="#e5e5e5", lw=0.8); ax.set_axisbelow(True)
        for s in ["top", "right"]:
            ax.spines[s].set_visible(False)
        ax.legend(frameon=False, fontsize=9)
    fig.tight_layout()
    for ext in ["pdf", "png"]:
        fig.savefig(os.path.join(HERE, f"gradient_diagnostics.{ext}"), bbox_inches="tight", dpi=150)

    lines = [f"{'':24s} {'median |g|':>10s} {'p99 |g|':>10s} {'max |g|':>10s} {'max/median':>10s} | {'median loss':>11s} {'max loss':>9s} | "
             f"{'val ep0':>8s} {'val min':>8s} {'val end':>8s}"]
    for c, lg in logs.items():
        g, L = torch.tensor(lg["grad_norm"]), torch.tensor(lg["step_loss"])
        lines.append(f"{names[c]:24s} {g.median():10.3g} {g.quantile(0.99):10.3g} {g.max():10.3g} {g.max() / g.median():10.1f} | "
                     f"{L.median():11.2f} {L.max():9.2f} | {lg['val'][0]:8.2f} {min(lg['val']):8.2f} {lg['val'][-1]:8.2f}")
    lg = logs[True]
    gc, g = torch.tensor(lg["grad_norm_col"]), torch.tensor(lg["grad_norm"])
    frac = (gc > 0.5 * g).float().mean().item()
    lines.append(f"\nwith collision term: steps where the collision gradient is > 50% of the total gradient norm: {100 * frac:.1f}%")
    lines.append(f"with collision term: steps with zero collision gradient (no pair closer than 1.2): {100 * (gc == 0).float().mean():.1f}%")
    txt = "\n".join(lines)
    print(txt)
    open(os.path.join(HERE, "gradient_diagnostics.txt"), "w").write(txt + "\n")


if args.plot:
    plot()
else:
    run(args.col)
