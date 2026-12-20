# -*- coding: utf-8 -*-
"""Grad-CAM visualisation for the fine-tuned MobileNetV2."""
import os
import sys

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image
from torchvision.models import mobilenet_v2

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
import dsconf  # noqa: E402
import experiments as E  # noqa: E402
import finetune as FT  # noqa: E402

CN = {"cardboard": "纸板", "glass": "玻璃", "metal": "金属",
      "paper": "纸张", "plastic": "塑料", "trash": "其他垃圾"}
FIG = os.path.join(ROOT, "figures")

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "SimSun"]
plt.rcParams["axes.unicode_minus"] = False


def load_model():
    model = mobilenet_v2(weights=None)
    model.classifier[1] = nn.Linear(model.classifier[1].in_features, 6)
    ck = torch.load(os.path.join(ROOT, "models", f"finetune{dsconf.DS}.pt"), map_location="cpu")
    model.load_state_dict(ck["state_dict"])
    model.eval()
    return model


def to_tensor(im):
    a = np.asarray(im).astype(np.float32) / 255.0
    a = (a - FT.MEAN) / FT.STD
    return torch.from_numpy(a.transpose(2, 0, 1)).unsqueeze(0)


def gradcam(model, x, cls):
    store = {}

    def fwd(m, inp, out):
        store["a"] = out

    def bwd(m, gi, go):
        store["g"] = go[0]

    h1 = model.features[-1].register_forward_hook(fwd)
    h2 = model.features[-1].register_full_backward_hook(bwd)
    model.zero_grad()
    out = model(x)
    out[0, cls].backward()
    h1.remove()
    h2.remove()
    a, g = store["a"].detach(), store["g"].detach()
    w = g.mean(dim=(2, 3), keepdim=True)
    cam = F.relu((w * a).sum(1)).squeeze()
    cam = cam / (cam.max() + 1e-8)
    return cam


def overlay(im, cam):
    c = cam.numpy()
    c = np.array(Image.fromarray((c * 255).astype(np.uint8)).resize((224, 224), Image.BILINEAR)) / 255.0
    base = np.asarray(im.resize((224, 224))).astype(np.float32) / 255.0
    heat = plt.get_cmap("jet")(c)[..., :3]
    return np.clip(0.45 * base + 0.55 * heat, 0, 1)


def main():
    model = load_model()
    H, D, y, sp, order = E.load()
    te = sp == "test"
    yte = y[te]
    rels = [r for r, m in zip(order, te) if m]
    pred = np.load(os.path.join(ROOT, "results", "ft_pred_tta42.npy"))
    ok = [i for i in range(len(yte)) if pred[i] == yte[i]]
    bad = [i for i in range(len(yte)) if pred[i] != yte[i]]
    rng = np.random.default_rng(7)
    picks_ok = list(rng.choice(ok, 4, replace=False))
    picks_bad = list(rng.choice(bad, 4, replace=False))
    picks = picks_ok + picks_bad

    fig, axes = plt.subplots(2, 4, figsize=(7.4, 4.0))
    for k, i in enumerate(picks):
        ax = axes[k // 4, k % 4]
        im = FT.open_image(os.path.join(dsconf.IMG_ROOT, rels[i].replace("/", os.sep)))
        x = to_tensor(FT.center_crop(FT.resize_short(im)))
        cls = int(pred[i])
        cam = gradcam(model, x, cls)
        ax.imshow(overlay(im, cam))
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_title(f"{CN[E.CLASSES[yte[i]]]}→{CN[E.CLASSES[pred[i]]]}", fontsize=7)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "fig_12_gradcam.png"), bbox_inches="tight", dpi=200)
    plt.close(fig)
    print("saved fig_12_gradcam.png")


if __name__ == "__main__":
    main()
