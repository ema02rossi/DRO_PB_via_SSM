"""
Thesis version (Italian labels) of bias_vs_L, drawn from the numbers in results.txt (no new experiments).
Left: mean projected relative error of SG, RT-MLMC and untruncated RMLMC with 95% CI (= bias_vs_L.png).
Right: mean relative norm of the error, E||G_est - G_exact|| / ||G_exact|| (bias + variance).

Second figure: histograms.png of gradient_bias.py with Italian labels (projected relative error over the 1000
experiments, SG and RT-MLMC for every L, untruncated MLMC in the last panel), from projected_errors.pt.

Run:  ../../../.venv/bin/python plot_thesis.py [--en]
      ->  Presentazione/figures/gradient_bias.pdf, Presentazione/figures/gradient_bias_hist.pdf
      (--en: English labels, saved in Presentazione/figures/en for main_english_version.tex)
"""
import os
import re
import sys
import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
EN = "--en" in sys.argv
tr = lambda it, en: en if EN else it   # label in the language of the figure
FIG_DIR = os.path.join(HERE, "..", "..", "..", "Presentazione", "figures", *(["en"] if EN else []))
OUT = os.path.join(FIG_DIR, "gradient_bias.pdf")
plt.rcParams.update({"font.size": 9, "legend.fontsize": 8, "pdf.fonttype": 42})

rows = {}
for line in open(os.path.join(HERE, "results.txt")):
    m = re.match(r"(SG|RT-MLMC|RMLMC)\s+(\S+)\s+([\d.]+) \|\s+([-+\d.e]+) ±\s+([\d.e+-]+) \|\s+([\d.e+-]+)\s+([\d.e+-]+)", line)
    if m:
        name, L = m.group(1), m.group(2)
        rows[(name, None if L == "-" else int(L))] = [float(m.group(i)) for i in (3, 4, 5, 6, 7)]

Ls = sorted(L for (n, L) in rows if n == "SG")
x_inf = Ls[-1] + 1.5
cols = {"SG": "#eb6834", "RT-MLMC": "#2a78d6", "RMLMC": "#1baf7a"}
fig, axs = plt.subplots(1, 2, figsize=(6.3, 2.8))
for name in ("SG", "RT-MLMC"):
    pm = [rows[(name, L)][1] for L in Ls]
    ci = [rows[(name, L)][2] for L in Ls]
    axs[0].errorbar(Ls, pm, yerr=ci, fmt="-o", color=cols[name], lw=1.5, ms=4, capsize=2.5, label=name)
    axs[1].plot(Ls, [rows[(name, L)][4] for L in Ls], "-o", color=cols[name], lw=1.5, ms=4, label=name)
_, pm_r, ci_r, _, err_r = rows[("RMLMC", None)]
axs[0].errorbar([x_inf], [pm_r], yerr=[ci_r], fmt="s", ms=5, color=cols["RMLMC"], capsize=2.5,
                label=tr(r"MLMC non troncato ($L = \infty$)", r"untruncated MLMC ($L = \infty$)"))
axs[1].plot([x_inf], [err_r], "s", ms=5, color=cols["RMLMC"], label=tr(r"MLMC non troncato ($L = \infty$)", r"untruncated MLMC ($L = \infty$)"))
axs[0].axhline(0, color="black", lw=0.8, ls=":")
axs[0].set_ylabel(tr("errore proiettato medio (relativo)", "mean projected error (relative)"))
axs[1].set_ylabel(r"$\mathbb{E}\,\|\hat G - \nabla F\| \,/\, \|\nabla F\|$")
axs[1].set_yscale("log")
for ax in axs:
    ax.axvline(Ls[-1] + 0.75, color="#bbbbbb", lw=0.8, ls="--")
    ax.set_xticks(Ls + [x_inf])
    ax.set_xticklabels([str(L) for L in Ls] + [r"$\infty$"])
    ax.set_xlabel(tr(r"livello $L$", r"level $L$"))
    ax.grid(alpha=0.3)
axs[0].legend(frameon=False, loc="lower right")
fig.tight_layout(pad=0.4)
fig.savefig(OUT)
print("saved", os.path.abspath(OUT))

# ---------------- histograms of the projected relative error ----------------
# same layout as histograms.png of gradient_bias.py (one panel per L with SG and RT-MLMC, last panel the
# untruncated MLMC, counts over the experiments, 50 bins per panel), with Italian labels and no suptitle
proj = {k: v.numpy() for k, v in torch.load(os.path.join(HERE, "projected_errors.pt")).items()}
ncol = 3
nrow = int(np.ceil((len(Ls) + 1) / ncol))
fig, axs = plt.subplots(nrow, ncol, figsize=(6.3, 2.05 * nrow), squeeze=False)
for k, L in enumerate(Ls):
    ax = axs[k // ncol][k % ncol]
    data_h = {name: proj[f"{name}_{L}"] for name in ("SG", "RT-MLMC")}
    bins = np.linspace(min(v.min() for v in data_h.values()), max(v.max() for v in data_h.values()), 50)
    for name, v in data_h.items():
        ax.hist(v, bins=bins, color=cols[name], alpha=0.55, label=f"{name} ({tr('media', 'mean')} {v.mean():+.1e})")
        ax.axvline(v.mean(), color=cols[name], lw=1.5)
    ax.axvline(0, color="black", lw=0.8, ls=":")
    ax.set_title(f"$L = {L}$", fontsize=8)
for k in range(len(Ls)):
    axs[k // ncol][k % ncol].legend(frameon=False, fontsize=5.5, loc="upper right")
ax = axs[len(Ls) // ncol][len(Ls) % ncol]
v = proj["RMLMC_inf"]
ax.hist(v, bins=50, color=cols["RMLMC"], alpha=0.55, label=f"MLMC ({tr('media', 'mean')} {v.mean():+.1e})")
ax.axvline(v.mean(), color=cols["RMLMC"], lw=1.5)
ax.axvline(0, color="black", lw=0.8, ls=":")
ax.set_title(tr(r"MLMC non troncato ($L = \infty$)", r"untruncated MLMC ($L = \infty$)"), fontsize=8)
ax.legend(frameon=False, fontsize=5.5, loc="upper right")
for k in range(len(Ls) + 1, nrow * ncol):
    axs[k // ncol][k % ncol].axis("off")
for a in axs.flat:
    a.tick_params(labelsize=6.5)
for a in axs[-1]:
    a.set_xlabel(tr("errore proiettato relativo", "relative projected error"), fontsize=7)
for a in axs[:, 0]:
    a.set_ylabel(tr("ripetizioni", "repetitions"), fontsize=7)
fig.tight_layout(pad=0.3, h_pad=0.6, w_pad=0.6)
fig.savefig(os.path.join(FIG_DIR, "gradient_bias_hist.pdf"))
print("saved", os.path.abspath(os.path.join(FIG_DIR, "gradient_bias_hist.pdf")))
