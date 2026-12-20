# -*- coding: utf-8 -*-
"""Step 1 (v2): merge TrashNet + RealWaste into one six-class index.

Outputs under data/:
  merged/<cls>/<file>     hard links to the source images
  index2.csv              rel, cls, domain, w, h, mode, format, bytes, md5, dhash, split
  quality2.json           audit summary
  split2.json             train/val/test assignment (group-aware, stratified by class and domain)
  dup_groups2.json        near-duplicate groups
"""
import csv
import hashlib
import json
import os
import random
from collections import Counter, defaultdict

import numpy as np
from PIL import Image

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(ROOT, "data")
TRASHNET = os.path.join(DATA, "trashnet")
REALWASTE = os.path.join(DATA, "external", "realwaste_raw")
MERGED = os.path.join(DATA, "merged")

CLASSES = ["cardboard", "glass", "metal", "paper", "plastic", "trash"]
RW_PREFIX = {
    "Cardboard_": "cardboard",
    "Glass_": "glass",
    "Metal_": "metal",
    "Paper_": "paper",
    "Plastic_": "plastic",
    "Miscellaneous Trash_": "trash",
}
THR = 6


def md5_of(path, chunk=1 << 20):
    h = hashlib.md5()
    with open(path, "rb") as f:
        while True:
            b = f.read(chunk)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def dhash(img, size=8):
    g = img.convert("L").resize((size + 1, size), Image.LANCZOS)
    px = list(g.getdata())
    bits = 0
    k = 0
    for r in range(size):
        row = px[r * (size + 1):(r + 1) * (size + 1)]
        for c in range(size):
            bits |= (1 if row[c] < row[c + 1] else 0) << k
            k += 1
    return bits


def main():
    rows, corrupt = [], []
    os.makedirs(MERGED, exist_ok=True)
    for cls in CLASSES:
        os.makedirs(os.path.join(MERGED, cls), exist_ok=True)

    # ---- TrashNet ----
    for cls in CLASSES:
        d = os.path.join(TRASHNET, cls)
        for fn in sorted(os.listdir(d)):
            src = os.path.join(d, fn)
            rel = f"{cls}/{fn}"
            dst = os.path.join(MERGED, cls, fn)
            if not os.path.exists(dst):
                os.link(src, dst)
            rows.append({"rel": rel, "cls": cls, "domain": "trashnet", "src": src})

    # ---- RealWaste ----
    rw_dir = REALWASTE
    if not os.path.isdir(rw_dir):
        raise SystemExit(f"missing {rw_dir}")
    for fn in sorted(os.listdir(rw_dir)):
        if not fn.lower().endswith((".jpg", ".jpeg", ".png")):
            continue
        cls = None
        for pre, c in RW_PREFIX.items():
            if fn.startswith(pre):
                cls = c
                break
        if cls is None:
            continue
        rel = f"{cls}/rw_{fn}"
        dst = os.path.join(MERGED, cls, "rw_" + fn)
        if not os.path.exists(dst):
            os.link(os.path.join(rw_dir, fn), dst)
        rows.append({"rel": rel, "cls": cls, "domain": "realwaste",
                     "src": os.path.join(rw_dir, fn)})

    print("total", len(rows), Counter(r["cls"] for r in rows), flush=True)

    for r in rows:
        p = r["src"]
        rec = {"bytes": os.path.getsize(p)}
        try:
            with Image.open(p) as im:
                im.load()
                rec["w"], rec["h"] = im.size
                rec["mode"] = im.mode
                rec["format"] = im.format
            rec["md5"] = md5_of(p)
            with Image.open(p) as im:
                rec["dhash"] = dhash(im)
        except Exception as e:  # noqa: BLE001
            corrupt.append({"rel": r["rel"], "error": repr(e)})
            rec.update({"w": 0, "h": 0, "mode": "?", "format": "?", "md5": "", "dhash": 0})
        r.update(rec)

    # ---- near-duplicate clusters (blocked numpy popcount) ----
    hashes = np.array([r["dhash"] for r in rows], dtype=np.uint64)
    n = len(rows)
    parent = list(range(n))

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a, b):
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra

    pairs = 0
    blk = 512
    for i0 in range(0, n, blk):
        hi = min(i0 + blk, n)
        sub = hashes[i0:hi][:, None] ^ hashes[None, :]
        cnt = np.bitwise_count(sub)
        ii, jj = np.where(cnt <= THR)
        for a, b in zip(ii.tolist(), jj.tolist()):
            a += i0
            if b > a:
                union(a, b)
                pairs += 1
        del sub, cnt

    groups = defaultdict(list)
    for i, r in enumerate(rows):
        groups[find(i)].append(i)
    comps = [v for v in groups.values() if len(v) > 1]
    comps.sort(key=len, reverse=True)
    cross_class = sum(1 for g in comps if len({rows[i]["cls"] for i in g}) > 1)
    cross_domain = sum(1 for g in comps if len({rows[i]["domain"] for i in g}) > 1)
    print(f"near-dup groups={len(comps)} members={sum(len(g) for g in comps)} "
          f"cross-class={cross_class} cross-domain={cross_domain} pairs={pairs}", flush=True)

    # ---- grouped stratified split (class x domain cells) ----
    rng = random.Random(20261017)
    total_cell = Counter((r["cls"], r["domain"]) for r in rows)
    target = {"train": 0.70, "val": 0.15, "test": 0.15}
    cur = {s: Counter() for s in target}

    comp_ids = sorted(groups.items(), key=lambda kv: -len(kv[1]))
    rng.shuffle(comp_ids)
    comp_ids.sort(key=lambda kv: -len(kv[1]))

    assign = {}
    for _, members in comp_ids:
        cell = Counter((rows[i]["cls"], rows[i]["domain"]) for i in members)
        best, best_score = None, None
        for s in ("train", "val", "test"):
            score = 0.0
            for k, cnt in cell.items():
                want = target[s] * total_cell[k]
                score += (want - cur[s][k]) / max(want, 1e-6)
            score += rng.random() * 1e-3
            if best_score is None or score > best_score:
                best, best_score = s, score
        for i in members:
            assign[rows[i]["rel"]] = best
            cur[best][(rows[i]["cls"], rows[i]["domain"])] += 1

    print("split sizes:", {s: sum(1 for v in assign.values() if v == s) for s in target})
    for c in CLASSES:
        for d in ("trashnet", "realwaste"):
            print(f"  {c:10s} {d:9s} " + " ".join(f"{s}={cur[s][(c,d)]:4d}" for s in ("train", "val", "test")))

    # ---- write ----
    with open(os.path.join(DATA, "index2.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["rel", "cls", "domain", "w", "h", "mode", "format",
                                          "bytes", "md5", "dhash", "split"])
        w.writeheader()
        for r in rows:
            w.writerow({"rel": r["rel"], "cls": r["cls"], "domain": r["domain"],
                        "w": r["w"], "h": r["h"], "mode": r["mode"], "format": r["format"],
                        "bytes": r["bytes"], "md5": r["md5"],
                        "dhash": format(r["dhash"], "016x"), "split": assign[r["rel"]]})

    quality = {
        "n_total": len(rows),
        "n_corrupt": len(corrupt),
        "corrupt": corrupt[:20],
        "class_counts": dict(Counter(r["cls"] for r in rows)),
        "domain_counts": dict(Counter(r["domain"] for r in rows)),
        "class_domain": {f"{c}|{d}": v for (c, d), v in total_cell.items()},
        "near_dup_groups": len(comps),
        "near_dup_images": sum(len(g) for g in comps),
        "cross_class_dup_groups": cross_class,
        "cross_domain_dup_groups": cross_domain,
        "dup_threshold_hamming": THR,
        "split_sizes": {s: sum(1 for v in assign.values() if v == s) for s in target},
        "split_by_cell": {s: {f"{c}|{d}": cur[s][(c, d)] for c in CLASSES
                              for d in ("trashnet", "realwaste")} for s in target},
        "total_bytes": sum(r["bytes"] for r in rows),
    }
    json.dump(quality, open(os.path.join(DATA, "quality2.json"), "w", encoding="utf-8"),
              ensure_ascii=False, indent=2)
    json.dump(assign, open(os.path.join(DATA, "split2.json"), "w", encoding="utf-8"),
              ensure_ascii=False, indent=1)
    json.dump({"threshold": THR, "groups": [[rows[i]["rel"] for i in g] for g in comps]},
              open(os.path.join(DATA, "dup_groups2.json"), "w", encoding="utf-8"),
              ensure_ascii=False, indent=1)
    print("wrote index2.csv, quality2.json, split2.json, dup_groups2.json")


if __name__ == "__main__":
    main()
