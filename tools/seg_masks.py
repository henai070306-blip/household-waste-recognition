# -*- coding: utf-8 -*-
"""Generate GrabCut object masks for the merged waste dataset.

The masks are saved at the same 256-short-side geometry used by the
fine-tuned model's preprocessing, so they can be cropped / flipped together
with the image.  A centre rectangle is only the initialisation; GrabCut
refines the boundary.  The script can write a contact sheet for inspection.

  python tools/seg_masks.py --sample 20
  python tools/seg_masks.py --split train,test
"""
import argparse
import os
import sys
import time

import cv2
import numpy as np
from PIL import Image

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
import dsconf  # noqa: E402
import finetune as FT  # noqa: E402

SHORT = 256


def grabcut_mask(im):
    """im: PIL RGB image already resized to short side 256."""
    rgb = np.asarray(im, dtype=np.uint8)
    bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    h, w = bgr.shape[:2]
    # 4% margin; GrabCut treats the outside as sure background.
    mx, my = max(2, int(round(w * 0.04))), max(2, int(round(h * 0.04)))
    rect = (mx, my, w - 2 * mx, h - 2 * my)
    mask = np.zeros((h, w), dtype=np.uint8)
    bgd = np.zeros((1, 65), np.float64)
    fgd = np.zeros((1, 65), np.float64)
    try:
        cv2.grabCut(bgr, mask, rect, bgd, fgd, 5, cv2.GC_INIT_WITH_RECT)
        fg = np.where((mask == cv2.GC_FGD) | (mask == cv2.GC_PR_FGD),
                      255, 0).astype(np.uint8)
    except cv2.error:
        fg = np.zeros((h, w), dtype=np.uint8)
    # Keep the largest component, fill holes, smooth.
    n, labels, stats, _ = cv2.connectedComponentsWithStats(fg, 8)
    if n > 1:
        areas = stats[1:, cv2.CC_STAT_AREA]
        best = 1 + int(np.argmax(areas))
        fg = np.where(labels == best, 255, 0).astype(np.uint8)
    contours, _ = cv2.findContours(fg, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    filled = np.zeros_like(fg)
    cv2.drawContours(filled, contours, -1, 255, cv2.FILLED)
    filled = cv2.GaussianBlur(filled, (5, 5), 0)
    filled = np.where(filled > 127, 255, 0).astype(np.uint8)
    frac = float((filled > 0).mean())
    if frac < 0.02 or frac > 0.98:
        # Fallback to the centre 60% rectangle used in the proxy control.
        filled = np.zeros((h, w), dtype=np.uint8)
        sh, sw = int(round(h * 0.6)), int(round(w * 0.6))
        lh, lw = (h - sh) // 2, (w - sw) // 2
        filled[lh:lh + sh, lw:lw + sw] = 255
    return filled


def mask_path(out_dir, rel):
    stem = os.path.splitext(rel)[0]
    return os.path.join(out_dir, stem.replace("/", os.sep) + ".png")


def contact_sheet(items, path, cols=4):
    """items: list of (PIL image, mask). Overlay background in red."""
    if not items:
        return
    rows = (len(items) + cols - 1) // cols
    cell = 224
    sheet = Image.new("RGB", (cols * cell, rows * cell), (255, 255, 255))
    for k, (im, mask) in enumerate(items):
        im = im.resize((cell, cell), Image.BICUBIC)
        m = np.asarray(mask.resize((cell, cell), Image.NEAREST)) > 127
        a = np.asarray(im, dtype=np.uint8).copy()
        a[~m] = (220, 40, 40)
        sheet.paste(Image.fromarray(a), ((k % cols) * cell, (k // cols) * cell))
    sheet.save(path)
    print("wrote", path, flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="train,test")
    ap.add_argument("--sample", type=int, default=0, help="only first N per domain")
    ap.add_argument("--out", default="masks")
    ap.add_argument("--sheet", default="results/seg_sample.png")
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--num_shards", type=int, default=1)
    args = ap.parse_args()
    splits = set(s.strip() for s in args.split.split(",") if s.strip())
    out_dir = os.path.join(ROOT, args.out)
    rows = [r for r in FT.read_index() if r["split"] in splits]
    if args.sample:
        picked, seen = [], {}
        for r in rows:
            d = r.get("domain", "?")
            if seen.get(d, 0) < args.sample:
                picked.append(r)
                seen[d] = seen.get(d, 0) + 1
        rows = picked
    if args.num_shards > 1:
        rows = [r for i, r in enumerate(rows) if i % args.num_shards == args.shard]
    print(f"{len(rows)} images, splits={sorted(splits)}, shard={args.shard}/{args.num_shards}",
          flush=True)
    items, t0 = [], time.time()
    for i, r in enumerate(rows):
        p = os.path.join(dsconf.IMG_ROOT, r["rel"].replace("/", os.sep))
        try:
            im = FT.resize_short(FT.open_image(p), SHORT)
            m = grabcut_mask(im)
        except Exception as e:  # noqa: BLE001
            print("skip", r["rel"], e, flush=True)
            continue
        mp = mask_path(out_dir, r["rel"])
        os.makedirs(os.path.dirname(mp), exist_ok=True)
        Image.fromarray(m).save(mp)
        if len(items) < 24:
            items.append((im, Image.fromarray(m)))
        if (i + 1) % 50 == 0:
            print(f"  {i + 1}/{len(rows)} ({time.time() - t0:.0f}s)", flush=True)
    contact_sheet(items, os.path.join(ROOT, args.sheet))
    print(f"done {len(rows)} in {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
