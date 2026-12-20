# -*- coding: utf-8 -*-
"""Object/background control for the fine-tuned MobileNetV2.

For each test image (the same 224x224 center view used by the fine-tuned
model), build two proxies:

  object      : central f x f crop, resized back to 224
  background  : central f x f region replaced by the mean colour of the
                outer ring (the object is removed, the background remains)

The same model, weights and preprocessing are used for full / object /
background; only the input region changes.  This is a coarse proxy, not a
segmentation mask, so the result is evidence about the central region rather
than a proof about every possible background cue.
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import torch
import torch.nn as nn
from PIL import Image
from torchvision.models import mobilenet_v2

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
import dsconf  # noqa: E402
import finetune as FT  # noqa: E402

CLASSES = FT.CLASSES
SIZE = 224


def load_model(path=None):
    path = path or os.path.join(ROOT, "models", f"finetune{dsconf.DS}.pt")
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    model = mobilenet_v2(weights=None)
    model.classifier[1] = nn.Linear(model.classifier[1].in_features, len(CLASSES))
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    print(f"loaded {path} (best_val={ckpt.get('best_val')})", flush=True)
    return model


def base_image(path):
    im = FT.open_image(path)
    im = FT.resize_short(im, 256)
    return FT.center_crop(im, SIZE)


def object_crop(im, frac):
    s = int(round(SIZE * frac))
    l = (SIZE - s) // 2
    return im.crop((l, l, l + s, l + s)).resize((SIZE, SIZE), Image.BICUBIC)


def background_only(im, frac):
    a = np.asarray(im, dtype=np.float32).copy()
    s = int(round(SIZE * frac))
    l = (SIZE - s) // 2
    mask = np.ones((SIZE, SIZE), dtype=bool)
    mask[l:l + s, l:l + s] = False
    mean = a[mask].mean(axis=0)
    a[l:l + s, l:l + s] = mean
    return Image.fromarray(a.astype(np.uint8))


@torch.no_grad()
def predict(model, images, batch=64, flip=False):
    outs = []
    for i in range(0, len(images), batch):
        chunk = images[i:i + batch]
        x = torch.stack([FT.to_tensor(im) for im in chunk])
        logits = model(x)
        if flip:
            xf = torch.stack([FT.to_tensor(im.transpose(Image.FLIP_LEFT_RIGHT))
                              for im in chunk])
            logits = (logits + model(xf)) / 2
        outs.append(logits.numpy())
    return np.concatenate(outs, axis=0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="")
    ap.add_argument("--tag", default="")
    args = ap.parse_args()
    torch.set_num_threads(8)
    rows = FT.read_index()
    te = [r for r in rows if r["split"] == "test"]
    y = np.array([CLASSES.index(r["cls"]) for r in te])
    counts = np.bincount(y, minlength=len(CLASSES))
    maj = int(counts.argmax())
    print(f"test {len(te)}  majority {CLASSES[maj]} {counts[maj] / len(te):.4f}",
          flush=True)

    model = load_model(args.ckpt or None)
    bases = []
    t0 = time.time()
    for i, r in enumerate(te):
        p = os.path.join(dsconf.IMG_ROOT, r["rel"].replace("/", os.sep))
        bases.append(base_image(p))
        if (i + 1) % 200 == 0:
            print(f"  loaded {i + 1}/{len(te)} ({time.time() - t0:.0f}s)", flush=True)

    results = {
        "n_test": len(te),
        "majority_class": CLASSES[maj],
        "majority_baseline": round(float(counts[maj] / len(te)), 4),
        "fractions": {},
    }
    for frac in (0.5, 0.6, 0.7):
        conds = {
            "full": bases,
            "object": [object_crop(im, frac) for im in bases],
            "background": [background_only(im, frac) for im in bases],
        }
        res = {}
        for name, imgs in conds.items():
            for flip in (False, True):
                tag = f"{name}_{'flip' if flip else 'single'}"
                t1 = time.time()
                pred = predict(model, imgs, flip=flip).argmax(1)
                m = FT.metrics(y, pred)
                res[tag] = {"accuracy": round(m["accuracy"], 4),
                            "macro_f1": round(m["macro_f1"], 4),
                            "per_class": m["per_class"],
                            "confusion": m["confusion"]}
                print(f"frac {frac} {tag}: acc {m['accuracy']:.4f} "
                      f"f1 {m['macro_f1']:.4f} ({time.time() - t1:.1f}s)",
                      flush=True)
        results["fractions"][str(frac)] = res

    out = dsconf.res(f"object_background{args.tag}.json")
    json.dump(results, open(out, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print("wrote", out, flush=True)


if __name__ == "__main__":
    main()
