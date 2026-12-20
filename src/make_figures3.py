# -*- coding: utf-8 -*-
"""Cross-domain figure."""
import json
import os

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FIG = os.path.join(ROOT, "figures")
RES = os.path.join(ROOT, "results")
CLASSES = ["cardboard", "glass", "metal", "paper", "plastic", "trash"]
CN = {"cardboard": "纸板", "glass": "玻璃", "metal": "金属",
      "paper": "纸张", "plastic": "塑料", "trash": "其他垃圾"}
COLORS = ["#4E79A7", "#F28E2B", "#59A14F", "#E15759"]

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "SimSun"]
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["figure.dpi"] = 200

D = json.load(open(os.path.join(RES, "cross_domain.json"), encoding="utf-8"))
series = [
    ("TrashNet→TrashNet", D["trashnet->realwaste"]["in_domain"]["per_class_recall"]),
    ("TrashNet→RealWaste", D["trashnet->realwaste"]["cross_domain"]["per_class_recall"]),
    ("RealWaste→RealWaste", D["realwaste->trashnet"]["in_domain"]["per_class_recall"]),
    ("RealWaste→TrashNet", D["realwaste->trashnet"]["cross_domain"]["per_class_recall"]),
]

x = np.arange(len(CLASSES))
w = 0.2
fig, ax = plt.subplots(figsize=(6.8, 3.0))
for i, (lab, rec) in enumerate(series):
    vals = [rec[c] for c in CLASSES]
    ax.bar(x + (i - 1.5) * w, vals, w, label=lab, color=COLORS[i],
           edgecolor="white", linewidth=0.5)
ax.set_xticks(x)
ax.set_xticklabels([CN[c] for c in CLASSES], fontsize=8.5)
ax.set_ylabel("召回率", fontsize=9)
ax.set_ylim(0, 1.05)
ax.legend(fontsize=7, frameon=False, ncol=2)
ax.spines[["top", "right"]].set_visible(False)
ax.tick_params(labelsize=8)
fig.savefig(os.path.join(FIG, "fig_11_cross.png"), bbox_inches="tight")
plt.close(fig)
print("saved fig_11_cross.png")
