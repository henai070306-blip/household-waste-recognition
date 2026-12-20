# -*- coding: utf-8 -*-
"""Figures for the journal-style paper (v2 merged dataset)."""
import csv
import json
import os
import random
import sys

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(ROOT, "data")
FIG = os.path.join(ROOT, "figures")
RES = os.path.join(ROOT, "results")
CLASSES = ["cardboard", "glass", "metal", "paper", "plastic", "trash"]
CN = {"cardboard": "纸板", "glass": "玻璃", "metal": "金属",
      "paper": "纸张", "plastic": "塑料", "trash": "其他垃圾"}
os.makedirs(FIG, exist_ok=True)

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "SimSun"]
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["figure.dpi"] = 200
plt.rcParams["savefig.bbox"] = "tight"
plt.rcParams["axes.edgecolor"] = "#444444"
plt.rcParams["axes.linewidth"] = 0.8
COLORS = ["#4E79A7", "#F28E2B", "#59A14F", "#E15759", "#B07AA1", "#76B7B2"]


def index():
    return list(csv.DictReader(open(os.path.join(DATA, "index2.csv"), encoding="utf-8")))


def fig_class_dist():
    rows = index()
    tn = [sum(1 for r in rows if r["cls"] == c and r["domain"] == "trashnet") for c in CLASSES]
    rw = [sum(1 for r in rows if r["cls"] == c and r["domain"] == "realwaste") for c in CLASSES]
    x = np.arange(len(CLASSES))
    fig, ax = plt.subplots(figsize=(7.2, 3.3))
    b1 = ax.bar(x, tn, 0.56, label="TrashNet（白底）", color=COLORS[0], edgecolor="white", linewidth=0.6)
    b2 = ax.bar(x, rw, 0.56, bottom=tn, label="RealWaste（实拍）", color=COLORS[1],
                edgecolor="white", linewidth=0.6)
    for i, c in enumerate(CLASSES):
        ax.text(i, tn[i] + rw[i] + 20, str(tn[i] + rw[i]), ha="center", va="bottom", fontsize=7.5)
    ax.set_xticks(x)
    ax.set_xticklabels([CN[c] for c in CLASSES], fontsize=9)
    ax.set_ylabel("图像数量", fontsize=9)
    ax.set_title("合并数据集（6 114 张）的类别构成", fontsize=10)
    ax.legend(fontsize=8, frameon=False)
    ax.spines[["top", "right"]].set_visible(False)
    ax.tick_params(labelsize=8)
    fig.savefig(os.path.join(FIG, "fig_01_class_dist2.png"))
    plt.close(fig)


def fig_samples(n_per=2):
    rows = index()
    rng = random.Random(7)
    fig, axes = plt.subplots(2, 6, figsize=(7.8, 3.0))
    for i, dom in enumerate(("trashnet", "realwaste")):
        for j, c in enumerate(CLASSES):
            pool = [r["rel"] for r in rows if r["cls"] == c and r["domain"] == dom]
            rel = rng.choice(pool)
            im = Image.open(os.path.join(DATA, "merged", rel.replace("/", os.sep))).convert("RGB")
            axes[i, j].imshow(im)
            axes[i, j].set_xticks([])
            axes[i, j].set_yticks([])
            if i == 0:
                axes[i, j].set_title(CN[c], fontsize=8.5, pad=3)
            if j == 0:
                axes[i, j].set_ylabel("白底" if dom == "trashnet" else "实拍", fontsize=8.5)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "fig_02_samples2.png"), bbox_inches="tight")
    plt.close(fig)


def fig_dup():
    labels = ["无像素校验", "MAD≤20", "MAD≤15", "MAD≤12", "MAD≤10"]
    max_size = [371, 187, 38, 25, 10]
    members = [563, 353, 215, 130, 94]
    x = np.arange(len(labels))
    fig, ax = plt.subplots(figsize=(5.6, 3.1))
    bars = ax.bar(x, max_size, 0.56, color=COLORS[3], edgecolor="white", linewidth=0.6)
    for rect, v in zip(bars, max_size):
        ax.text(rect.get_x() + rect.get_width() / 2, v + 6, str(v), ha="center", va="bottom", fontsize=7.5)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=8.5)
    ax.set_ylabel("最大簇规模 / 张", fontsize=9)
    ax.set_xlabel("dHash ≤ 6 之后的像素校验阈值", fontsize=9)
    ax.set_title("像素校验对最大近重复簇规模的影响", fontsize=9.5)
    ax.spines[["top", "right"]].set_visible(False)
    ax.tick_params(labelsize=8)
    fig.savefig(os.path.join(FIG, "fig_03_dup2.png"))
    plt.close(fig)


def fig_ablation():
    R = json.load(open(os.path.join(RES, "experiments2.json"), encoding="utf-8"))["runs"]

    def get(tag):
        return R[tag]["metrics"]["accuracy"]

    groups = [
        ("手工特征", ["hand|softmax|aug|no_cw", "hand|svm|aug|no_cw", "hand|knn|aug|no_cw", "hand|mlp|aug|no_cw"]),
        ("深度特征", ["deep|softmax|aug|no_cw", "deep|svm|aug|no_cw", "deep|knn|aug|no_cw", "deep|mlp|aug|no_cw"]),
        ("特征融合", ["fused|softmax|aug|no_cw", "fused|svm|aug|no_cw", "fused|knn|aug|no_cw", "fused|mlp|aug|no_cw"]),
    ]
    names = ["Softmax", "线性 SVM", "kNN", "MLP"]
    x = np.arange(len(groups))
    w = 0.2
    fig, ax = plt.subplots(figsize=(6.6, 3.2))
    for i, nm in enumerate(names):
        accs = [get(g[1][i]) for g in groups]
        b = ax.bar(x + (i - 1.5) * w, accs, w, label=nm, color=COLORS[i], edgecolor="white", linewidth=0.6)
        for rect, v in zip(b, accs):
            ax.text(rect.get_x() + rect.get_width() / 2, v + 0.008, f"{v:.3f}", ha="center",
                    va="bottom", fontsize=6.0, rotation=90)
    ax.set_xticks(x)
    ax.set_xticklabels([g[0] for g in groups], fontsize=9)
    ax.set_ylabel("测试准确率", fontsize=9)
    ax.set_ylim(0.5, 0.92)
    ax.legend(fontsize=7.5, frameon=False, ncol=4, loc="lower center", bbox_to_anchor=(0.5, -0.30))
    ax.spines[["top", "right"]].set_visible(False)
    ax.tick_params(labelsize=8)
    fig.savefig(os.path.join(FIG, "fig_05_ablation2.png"), bbox_inches="tight")
    plt.close(fig)


def fig_cm():
    S = json.load(open(os.path.join(RES, "finetune_stats2.json"), encoding="utf-8"))
    cm = np.array(S["ft_confusion"], dtype=float)
    cmn = cm / cm.sum(1, keepdims=True)
    fig, ax = plt.subplots(figsize=(4.6, 4.0))
    im = ax.imshow(cmn, cmap="Blues", vmin=0, vmax=1)
    for i in range(len(CLASSES)):
        for j in range(len(CLASSES)):
            ax.text(j, i, f"{int(cm[i, j])}\n{cmn[i, j]*100:.0f}%", ha="center", va="center",
                    fontsize=6.2, color="white" if cmn[i, j] > 0.55 else "#222222")
    ax.set_xticks(range(len(CLASSES)))
    ax.set_yticks(range(len(CLASSES)))
    ax.set_xticklabels([CN[c] for c in CLASSES], fontsize=8, rotation=30, ha="right")
    ax.set_yticklabels([CN[c] for c in CLASSES], fontsize=8)
    ax.set_xlabel("预测类别", fontsize=9)
    ax.set_ylabel("真实类别", fontsize=9)
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03).ax.tick_params(labelsize=7)
    fig.savefig(os.path.join(FIG, "fig_07_cm2.png"))
    plt.close(fig)


def fig_curve():
    R = json.load(open(os.path.join(RES, "experiments2.json"), encoding="utf-8"))
    F = json.load(open(os.path.join(RES, "finetune2.json"), encoding="utf-8"))
    lc = R["learning_curve"]
    fig, axes = plt.subplots(1, 2, figsize=(7.4, 2.8))
    xs = [d["n_train_images"] for d in lc]
    ys = [d["test_acc"] for d in lc]
    axes[0].plot(xs, ys, "o-", color=COLORS[0], ms=4, lw=1.2)
    for xv, yv in zip(xs, ys):
        axes[0].annotate(f"{yv:.3f}", (xv, yv), textcoords="offset points", xytext=(0, 7),
                         fontsize=6.5, ha="center")
    axes[0].set_xlabel("训练图像数", fontsize=8.5)
    axes[0].set_ylabel("测试准确率", fontsize=8.5)
    axes[0].grid(alpha=0.3, lw=0.5)
    axes[0].tick_params(labelsize=7.5)
    axes[0].spines[["top", "right"]].set_visible(False)

    h = F["history"]
    ep = [d["epoch"] for d in h]
    va = [d["val_acc"] for d in h]
    axes[1].plot(ep, va, "s-", color=COLORS[1], ms=3.5, lw=1.2)
    axes[1].set_xlabel("微调轮次", fontsize=8.5)
    axes[1].set_ylabel("验证准确率", fontsize=8.5)
    axes[1].set_xticks(ep[::2])
    axes[1].grid(alpha=0.3, lw=0.5)
    axes[1].tick_params(labelsize=7.5)
    axes[1].spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "fig_08_curve2.png"), bbox_inches="tight")
    plt.close(fig)


def fig_errors(n=12):
    sys.path.insert(0, os.path.join(ROOT, "src"))
    import experiments as E
    H, D, y, sp, order = E.load()
    te = sp == "test"
    yte = y[te]
    pred = np.load(os.path.join(RES, "ft_pred_tta42.npy"))
    rels = np.array(order)[te]
    idx = [i for i in range(len(yte)) if pred[i] != yte[i]][:n]
    cols = 4
    rows = (len(idx) + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(6.4, 1.78 * rows))
    axes = np.atleast_2d(axes)
    for k, i in enumerate(idx):
        ax = axes[k // cols, k % cols]
        im = Image.open(os.path.join(DATA, "merged", rels[i].replace("/", os.sep))).convert("RGB")
        ax.imshow(im)
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_xlabel(f"真实:{CN[CLASSES[yte[i]]]} 预测:{CN[CLASSES[pred[i]]]}", fontsize=6.4)
    for j in range(len(idx), rows * cols):
        axes[j // cols, j % cols].axis("off")
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "fig_09_errors2.png"), bbox_inches="tight")
    plt.close(fig)


def fig_domain():
    P = json.load(open(os.path.join(RES, "per_domain2.json"), encoding="utf-8"))
    x = np.arange(len(CLASSES))
    w = 0.36
    fig, ax = plt.subplots(figsize=(6.6, 3.0))
    a = [P["trashnet"]["per_class_recall"][c] for c in CLASSES]
    b = [P["realwaste"]["per_class_recall"][c] for c in CLASSES]
    ax.bar(x - w / 2, a, w, label="TrashNet", color=COLORS[0], edgecolor="white", linewidth=0.6)
    ax.bar(x + w / 2, b, w, label="RealWaste", color=COLORS[1], edgecolor="white", linewidth=0.6)
    ax.set_xticks(x)
    ax.set_xticklabels([CN[c] for c in CLASSES], fontsize=8.5)
    ax.set_ylabel("召回率", fontsize=9)
    ax.set_ylim(0, 1.05)
    ax.legend(fontsize=8, frameon=False)
    ax.spines[["top", "right"]].set_visible(False)
    ax.tick_params(labelsize=8)
    fig.savefig(os.path.join(FIG, "fig_10_domain2.png"), bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    fig_class_dist()
    fig_samples()
    fig_dup()
    fig_ablation()
    fig_cm()
    fig_curve()
    fig_errors()
    fig_domain()
    print("figures written to", FIG)
    for f in sorted(os.listdir(FIG)):
        if f.endswith("2.png"):
            print("  ", f)
