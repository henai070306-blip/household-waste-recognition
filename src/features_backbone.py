# -*- coding: utf-8 -*-
"""Extract frozen features from additional torchvision backbones (same views/split).

Usage:  python src/features_backbone.py resnet18
        python src/features_backbone.py efficientnet_b0
        python src/features_backbone.py mobilenet_v3_small
Saves data/feat_<name><DS>.npy of shape (n, 4, d).
"""
import csv
import os
import sys
import time

import numpy as np
import torch
from torchvision import models

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
import dsconf
import features as F

# torchvision weights expect ImageNet statistics, NOT the (x-0.5)/0.5 used by
# the ONNX MobileNetV2 (onnx-community/mobilenet_v2_1.0_224).  Reusing F.to_input
# here was a bug: ResNet18 / EfficientNet-B0 were extracted with the wrong input
# normalization.  See course notes 17.2 (weights must match their input spec).
IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def to_input_imagenet(im):
    a = np.asarray(im, dtype=np.float32) / 255.0
    a = (a - IMAGENET_MEAN) / IMAGENET_STD
    return np.transpose(a, (2, 0, 1))


BACKBONES = {
    "mobilenet_v2": (models.mobilenet_v2, models.MobileNet_V2_Weights.IMAGENET1K_V1, "classifier"),
    "resnet18": (models.resnet18, models.ResNet18_Weights.IMAGENET1K_V1, "fc"),
    "resnet50": (models.resnet50, models.ResNet50_Weights.IMAGENET1K_V1, "fc"),
    "efficientnet_b0": (models.efficientnet_b0, models.EfficientNet_B0_Weights.IMAGENET1K_V1, "classifier"),
    "mobilenet_v3_small": (models.mobilenet_v3_small, models.MobileNet_V3_Small_Weights.IMAGENET1K_V1, "classifier"),
}


def main():
    name = sys.argv[1]
    torch.set_num_threads(8)
    ctor, weights, head = BACKBONES[name]
    model = ctor(weights=weights)
    setattr(model, head, torch.nn.Identity())
    model.eval()

    rows = F.load_index()
    n = len(rows)
    print(f"{name}: {n} images", flush=True)

    out = []
    buf, buf_n = [], 0
    t0 = time.time()
    with torch.no_grad():
        for k, r in enumerate(rows):
            p = os.path.join(F.IMG_ROOT, r["rel"].replace("/", os.sep))
            views = F.make_views(p, seed=1000 + k)
            for v in views:
                x = to_input_imagenet(v)
                buf.append(x)
                if len(buf) >= 64:
                    t = torch.from_numpy(np.stack(buf))
                    out.append(model(t).numpy())
                    buf = []
            if (k + 1) % 500 == 0:
                print(f"  {k+1}/{n}  {time.time()-t0:.0f}s", flush=True)
        if buf:
            out.append(model(torch.from_numpy(np.stack(buf))).detach().numpy())
    D = np.concatenate(out).reshape(n, 4, -1).astype(np.float32)
    print("shape", D.shape, f"{time.time()-t0:.0f}s", flush=True)
    dst = os.path.join(dsconf.DATA, f"feat_{name}{dsconf.DS}.npy")
    np.save(dst, D)
    print("saved", dst)


if __name__ == "__main__":
    main()
