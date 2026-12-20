# -*- coding: utf-8 -*-
"""Segmentation-mask object/background control for the fine-tuned model.

Same model, weights and 224x224 center view as the centre-proxy control, but
the object/background regions come from GrabCut masks instead of a rectangle.
"""
import argparse
import json
import os
import sys
import time

import numpy as np
from PIL import Image

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
sys.path.insert(0, os.path.join(ROOT, "tools"))
import dsconf  # noqa: E402
import finetune as FT  # noqa: E402
import object_background_control as OBC  # noqa: E402

CLASSES = FT.CLASSES
SIZE = 224


def resize_short_mask(im, short=256):
    w, h = im.size
    if w <= h:
        nw, nh = short, int(round(h * short / w))
    else:
        nw, nh = int(round(w * short / h)), short
    return im.resize((nw, nh), Image.NEAREST)


def mask_file(mask_dir, rel):
    stem = os.path.splitext(rel)[0]
    return os.path.join(mask_dir, stem.replace("/", os.sep) + ".png")


def base_mask(path):
    m = Image.open(path).convert("L")
    m = resize_short_mask(m, 256)
    return FT.center_crop(m, SIZE)


def replace(im, mask, keep_object):
    a = np.asarray(im, dtype=np.float32).copy()
    m = np.asarray(mask) > 127
    if not (~m).any() or not m.any():
        return im
    bg = a[~m].mean(axis=0)
    if keep_object:
        a[~m] = bg
    else:
        a[m] = bg
    return Image.fromarray(a.astype(np.uint8))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="")
    ap.add_argument("--mask_dir", default="masks")
    ap.add_argument("--tag", default="")
    args = ap.parse_args()
    torch_mod = OBC.torch
    torch_mod.set_num_threads(8)
    rows = FT.read_index()
    te = [r for r in rows if r["split"] == "test"]
    y = np.array([CLASSES.index(r["cls"]) for r in te])
    mask_dir = os.path.join(ROOT, args.mask_dir)
    model = OBC.load_model(args.ckpt or None)

    full, obj, bg = [], [], []
    areas, areas_dom = [], {}
    t0 = time.time()
    for i, r in enumerate(te):
        p = os.path.join(dsconf.IMG_ROOT, r["rel"].replace("/", os.sep))
        mp = mask_file(mask_dir, r["rel"])
        im = OBC.base_image(p)
        m = base_mask(mp)
        if m.size != im.size:
            m = m.resize(im.size, Image.NEAREST)
        full.append(im)
        obj.append(replace(im, m, True))
        bg.append(replace(im, m, False))
        area = float((np.asarray(m) > 127).mean())
        areas.append(area)
        areas_dom.setdefault(r.get("domain", "?"), []).append(area)
        if (i + 1) % 100 == 0:
            print(f"  loaded {i + 1}/{len(te)} ({time.time() - t0:.0f}s)", flush=True)

    out = {
        "n_test": len(te),
        "mask_dir": args.mask_dir,
        "mask_area_mean": round(float(np.mean(areas)), 4),
        "mask_area_min": round(float(np.min(areas)), 4),
        "mask_area_max": round(float(np.max(areas)), 4),
        "mask_area_by_domain": {k: round(float(np.mean(v)), 4)
                                for k, v in areas_dom.items()},
        "conditions": {},
    }
    for name, imgs in (("full", full), ("object", obj), ("background", bg)):
        res = {}
        for flip in (False, True):
            tag = f"{name}_{'flip' if flip else 'single'}"
            t1 = time.time()
            pred = OBC.predict(model, imgs, flip=flip).argmax(1)
            m = FT.metrics(y, pred)
            res[tag] = {"accuracy": round(m["accuracy"], 4),
                        "macro_f1": round(m["macro_f1"], 4),
                        "per_class": m["per_class"],
                        "confusion": m["confusion"]}
            print(f"{tag}: acc {m['accuracy']:.4f} f1 {m['macro_f1']:.4f} "
                  f"({time.time() - t1:.1f}s)", flush=True)
        out["conditions"][name] = res

    path = dsconf.res(f"seg_control{args.tag}.json")
    json.dump(out, open(path, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print("wrote", path, flush=True)


if __name__ == "__main__":
    main()
