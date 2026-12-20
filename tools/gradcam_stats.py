# -*- coding: utf-8 -*-
"""Quantify where Grad-CAM mass falls: object centre vs image border."""
import os
import sys

import numpy as np
import torch
from PIL import Image

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
sys.path.insert(0, os.path.join(ROOT, "tools"))
import dsconf  # noqa: E402
import experiments as E  # noqa: E402
import finetune as FT  # noqa: E402
import gradcam as G  # noqa: E402


def main():
    model = G.load_model()
    H, D, y, sp, order = E.load()
    te = sp == "test"
    yte = y[te]
    rels = [r for r, m in zip(order, te) if m]
    pred = np.load(os.path.join(ROOT, "results", "ft_pred_tta42.npy"))
    rng = np.random.default_rng(0)
    idx = list(rng.choice(len(yte), 80, replace=False))
    rows = []
    for i in idx:
        im = FT.open_image(os.path.join(dsconf.IMG_ROOT, rels[i].replace("/", os.sep)))
        x = G.to_tensor(FT.center_crop(FT.resize_short(im)))
        cam = G.gradcam(model, x, int(pred[i])).numpy()
        cam = cam / (cam.sum() + 1e-8)
        m = 0.2
        k = int(cam.shape[0] * m)
        mask = np.ones_like(cam, dtype=bool)
        mask[k:-k, k:-k] = False
        rows.append((int(pred[i] == yte[i]), float(cam[mask].sum())))
    ok = np.array([r[1] for r in rows if r[0] == 1])
    bad = np.array([r[1] for r in rows if r[0] == 0])
    print(f"n_ok={len(ok)} border_mass_ok={ok.mean():.3f} n_bad={len(bad)} border_mass_bad={bad.mean():.3f}")
    open(os.path.join(ROOT, "results", "gradcam_stats.txt"), "w", encoding="utf-8").write(
        f"n_ok={len(ok)} border_mass_ok={ok.mean():.3f}\n"
        f"n_bad={len(bad)} border_mass_bad={bad.mean():.3f}\n")


if __name__ == "__main__":
    main()
