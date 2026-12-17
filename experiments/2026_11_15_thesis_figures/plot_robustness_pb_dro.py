"""
Presentation figure (Presentazione/figures/mountain_robustezza_pb_dro.pdf): same layout and style as the English
mountain_robustezza.pdf of make_figures.py, but with the nominal PB and the DRO controller with eps = 1e-2 only.
The numbers are read from results.txt (closed-loop test results), so no simulation is repeated.

Run:  ../../../.venv/bin/python plot_robustness_pb_dro.py
"""
import os
import re

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "..", "..", "..", "Presentazione", "figures", "mountain_robustezza_pb_dro.pdf")
STD_PROCESS = [0.05, 0.1, 0.15, 0.2]
plt.rcParams.update({"font.size": 9, "axes.titlesize": 9, "legend.fontsize": 8, "pdf.fonttype": 42})

# closed-loop table of results.txt (the open-loop table follows "OPEN LOOP")
txt = open(os.path.join(HERE, "results.txt")).read().split("OPEN LOOP")[0]
res = {}
for m in re.finditer(r"^\s*([\d.]+) (PB, N=\d+|DRO eps=1e-2, N=\d+)\s+([\d.]+)\s+[\d.]+\s+[\d.]+\s+[\d.]+\s+[\d.]+\s+([\d.]+)",
                     txt, re.M):
    res[(m.group(2), float(m.group(1)))] = (float(m.group(3)), float(m.group(4)))

styles = {"PB": ("k", "--", "s"), "DRO": ("#08519c", "-", "o")}
fig, axs = plt.subplots(2, 2, figsize=(6.3, 4.6))
for row, n in enumerate((23, 75)):
    for name, label, key in ((f"PB, N={n}", "PB", "PB"), (f"DRO eps=1e-2, N={n}", r"DRO $\epsilon = 10^{-2}$", "DRO")):
        c, ls, mk = styles[key]
        kw = dict(color=c, ls=ls, marker=mk, ms=3.5, lw=1.3, label=label)
        axs[row, 0].plot(STD_PROCESS, [res[(name, sp)][0] for sp in STD_PROCESS], **kw)
        axs[row, 1].plot(STD_PROCESS, [res[(name, sp)][1] for sp in STD_PROCESS], **kw)
    axs[row, 0].set_yscale("log")
    axs[row, 0].set_ylabel(f"$N = {n}$\nmean test cost")
    axs[row, 1].set_ylabel("rollouts with collisions [%]")
    axs[row, 1].legend(frameon=False, fontsize=7)
for ax in axs.flat:
    ax.axvline(0.05, color="#999999", lw=0.8, ls=":")
    ax.set_xticks(STD_PROCESS)
    ax.grid(alpha=0.3)
for ax in axs[1]:
    ax.set_xlabel(r"$\sigma_w$ of the test data (training: $0.05$)")
fig.tight_layout(pad=0.4)
fig.savefig(OUT)
print("saved", os.path.abspath(OUT))
for k, v in sorted(res.items()):
    print(k, v)
