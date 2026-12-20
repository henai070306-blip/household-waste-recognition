# -*- coding: utf-8 -*-
"""Audit the near-duplicate detector.

The split was built on connected components of dHash Hamming <= 6.  Transitive
closure at that threshold chains visually similar but distinct photos together,
so this script measures how tight each component really is and recomputes the
genuine near-duplicate set with a strict criterion.

Writes results/dup_audit.json
"""
import json
import os
import sys
from collections import Counter

import numpy as np
from PIL import Image

sys.path.insert(0, os.path.abspath("src"))
from experiments import load, CLASSES

ROOT = "data/trashnet"
N = 32


def gray32(path):
    im = Image.open(os.path.join(ROOT, path)).convert("L").resize((N, N), Image.BILINEAR)
    return np.asarray(im, dtype=np.float64)


def dhash64(a):
    small = np.asarray(Image.fromarray(a.astype(np.uint8)).resize((9, 8), Image.BILINEAR))
    return (small[:, 1:] > small[:, :-1]).flatten()


def main():
    H, D, y, sp, order = load()
    groups = json.load(open("data/dup_groups.json", encoding="utf-8"))["groups"]
    idx = {p: i for i, p in enumerate(order)}

    cache = {}

    def feat(p):
        if p not in cache:
            g = gray32(p)
            cache[p] = (g, dhash64(g))
        return cache[p]

    rows = []
    for gi, g in enumerate(groups):
        gs = [feat(p) for p in g]
        n = len(g)
        if n == 1:
            continue
        hm, pm = 0, 0.0
        for i in range(n):
            for j in range(i + 1, n):
                hm = max(hm, int(np.sum(gs[i][1] != gs[j][1])))
                pm = max(pm, float(np.abs(gs[i][0] - gs[j][0]).mean()))
        cls = Counter(CLASSES[y[idx[p]]] for p in g)
        rows.append({"group": gi, "n": n, "max_hamming": hm, "max_pix_mad": round(pm, 2),
                     "n_classes": len(cls), "classes": dict(cls),
                     "split": dict(Counter(sp[idx[p]] for p in g))})

    rows.sort(key=lambda r: -r["n"])
    print("groups with >=2 images:", len(rows))
    for r in rows[:6]:
        print(" ", r["n"], "imgs  max_hamming", r["max_hamming"],
              " max_pix_mad", r["max_pix_mad"], " classes", r["n_classes"])

    # ---- strict criterion: hamming <= 2 AND mean abs pixel diff < 8
    pairs = []
    for gi, g in enumerate(groups):
        gs = [feat(p) for p in g]
        for i in range(len(g)):
            for j in range(i + 1, len(g)):
                h = int(np.sum(gs[i][1] != gs[j][1]))
                if h > 2:
                    continue
                mad = float(np.abs(gs[i][0] - gs[j][0]).mean())
                if mad < 8:
                    pairs.append((g[i], g[j], h, mad))
    print("strict near-duplicate pairs:", len(pairs))

    parent = {}

    def find(x):
        parent.setdefault(x, x)
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for a, b, _, _ in pairs:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[ra] = rb
    comp = {}
    for p in list(parent):
        comp.setdefault(find(p), []).append(p)
    strict_groups = [sorted(v) for v in comp.values() if len(v) > 1]
    strict_groups.sort(key=lambda v: -len(v))
    n_strict_imgs = sum(len(v) for v in strict_groups)
    cross = [v for v in strict_groups if len({CLASSES[y[idx[p]]] for p in v}) > 1]
    print(f"strict groups: {len(strict_groups)} covering {n_strict_imgs} images, "
          f"cross-class: {len(cross)}")
    for v in strict_groups[:8]:
        print("  ", len(v), "imgs", sorted({CLASSES[y[idx[p]]] for p in v}))

    out = {
        "loose": {"threshold": 6, "n_groups": len(rows),
                  "n_images": int(sum(r["n"] for r in rows)),
                  "largest": rows[0],
                  "max_hamming_overall": max(r["max_hamming"] for r in rows),
                  "max_pix_mad_overall": max(r["max_pix_mad"] for r in rows)},
        "strict": {"criterion": "dHash hamming<=2 and 32x32 mean abs diff<8",
                   "n_pairs": len(pairs), "n_groups": len(strict_groups),
                   "n_images": n_strict_imgs, "n_cross_class": len(cross),
                   "groups": strict_groups,
                   "largest": len(strict_groups[0]) if strict_groups else 0},
        "groups_detail": rows,
    }
    json.dump(out, open("results/dup_audit.json", "w", encoding="utf-8"),
              ensure_ascii=False, indent=1)
    print("wrote results/dup_audit.json")


if __name__ == "__main__":
    main()
