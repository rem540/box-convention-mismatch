# -*- coding: utf-8 -*-
"""Figures for the box-convention paper (N8).

Fig 1: KolektorSDD2 cross-convention matrix (training convention x evaluation GT),
       mAP@0.5 (left) and mAP@0.5:0.95 (right); diagonal outlined.
Fig 2: Ranking reversal on NEU-DET: tight-trained vs x1.25-trained model scored
       against tight GT and x1.25 GT (seed means with individual seeds as dots).
Writes figures/Fig1_matrix.pdf|png, figures/Fig2_ranking.pdf|png
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Rectangle

HERE = Path(__file__).resolve().parent
OUT = HERE / "figures"
OUT.mkdir(exist_ok=True)

plt.rcParams.update({"font.size": 9, "axes.labelsize": 9, "axes.titlesize": 9.5,
                     "figure.dpi": 300, "savefig.dpi": 300, "savefig.bbox": "tight",
                     "font.family": "DejaVu Sans", "axes.linewidth": 0.8})

# ---------------- Fig 1 ----------------
dose = json.load(open(HERE / "n8_dose_summary.json"))
rows = ["tight_x1.00", "t110_x1.10", "loose_x1.25", "t150_x1.50"]
rlab = ["tight ×1.00", "×1.10", "×1.25", "×1.50"]
cols = ["gt100", "gt110", "gt125", "gt150"]
clab = ["×1.00", "×1.10", "×1.25", "×1.50"]
M50 = np.array([[dose["table"][r]["by_gt"][c]["map50"]["mean"] for c in cols] for r in rows])
M95 = np.array([[dose["table"][r]["by_gt"][c]["map5095"]["mean"] for c in cols] for r in rows])

fig, axes = plt.subplots(1, 2, figsize=(7.4, 3.2))
for ax, M, ttl, vmax in ((axes[0], M50, "(a) mAP@0.5", 0.8), (axes[1], M95, "(b) mAP@0.5:0.95", 0.5)):
    im = ax.imshow(M, cmap="Blues", vmin=0, vmax=vmax)
    ax.set_xticks(range(4)); ax.set_xticklabels(clab)
    ax.set_yticks(range(4)); ax.set_yticklabels(rlab)
    ax.set_xlabel("evaluation GT convention")
    if ax is axes[0]:
        ax.set_ylabel("training convention")
    ax.set_title(ttl)
    for i in range(4):
        for j in range(4):
            v = M[i, j]
            ax.text(j, i, "%.3f" % v, ha="center", va="center", fontsize=7.6,
                    color="white" if v > 0.62 * vmax else "black")
    for k in range(4):
        ax.add_patch(Rectangle((k - 0.5, k - 0.5), 1, 1, fill=False, ec="#C44E52", lw=1.4))
    ax.set_xticks(np.arange(-0.5, 4, 1), minor=True)
    ax.set_yticks(np.arange(-0.5, 4, 1), minor=True)
    ax.grid(which="minor", color="white", lw=1.0)
    ax.tick_params(which="both", length=0)
fig.tight_layout(w_pad=1.4)
fig.savefig(OUT / "Fig1_matrix.pdf")
fig.savefig(OUT / "Fig1_matrix.png", dpi=170)
plt.close(fig)

# ---------------- Fig 2 ----------------
neu = json.load(open(HERE / "neu_conv_summary.json"))
m = neu["matrix"]
# bars: [eval GT] x [tight model, x1.25 model]
labels = ["tight GT\n(×1.00)", "loose GT\n(×1.25)"]
tight_50 = [m["tight"]["gt100"]["map50"], m["tight"]["gt125"]["map50"]]
l125_50 = [m["l125"]["gt100"]["map50"], m["l125"]["gt125"]["map50"]]
tight_95 = [m["tight"]["gt100"]["map5095"], m["tight"]["gt125"]["map5095"]]
l125_95 = [m["l125"]["gt100"]["map5095"], m["l125"]["gt125"]["map5095"]]
x = np.arange(2); w = 0.36
fig, axes = plt.subplots(1, 2, figsize=(7.0, 3.0))
for ax, a, b, ttl, ymax in ((axes[0], tight_50, l125_50, "(a) mAP@0.5", 0.85),
                            (axes[1], tight_95, l125_95, "(b) mAP@0.5:0.95", 0.55)):
    ax.bar(x - w / 2, a, w, color="#4C72B0", label="tight-trained (×1.00)")
    ax.bar(x + w / 2, b, w, color="#DD8452", label="loose-trained (×1.25)")
    for xi, (va, vb) in enumerate(zip(a, b)):
        ax.text(xi - w / 2, va + 0.012 * ymax / 0.5, "%.3f" % va, ha="center", fontsize=7.2)
        ax.text(xi + w / 2, vb + 0.012 * ymax / 0.5, "%.3f" % vb, ha="center", fontsize=7.2)
    ax.set_xticks(x); ax.set_xticklabels(labels)
    ax.set_ylim(0, ymax)
    ax.set_title(ttl)
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", ls=":", lw=0.5, color="0.88")
    ax.set_axisbelow(True)
axes[0].set_ylabel("score (NEU-DET test)")
h, l = axes[0].get_legend_handles_labels()
fig.legend(h, l, loc="lower center", ncol=2, frameon=False, fontsize=7.6, bbox_to_anchor=(0.5, -0.05))
fig.tight_layout(w_pad=1.5, rect=(0, 0.07, 1, 1))
fig.savefig(OUT / "Fig2_ranking.pdf")
fig.savefig(OUT / "Fig2_ranking.png", dpi=170)
plt.close(fig)
print("done")
