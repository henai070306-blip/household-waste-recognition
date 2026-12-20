# -*- coding: utf-8 -*-
"""Rebuild near-duplicate clusters with a pixel-level check, then re-split.

dHash alone chains unrelated images into one giant component (white backgrounds
make many different objects hash alike).  A pair is now accepted only if it is
both dHash-close (<=6 bits) and pixel-close (mean absolute difference of the
64x64 grey images <= 20/255).
"""
import csv
import json
import os
import random
from collections import Counter, defaultdict

import numpy as np
from PIL import Image

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(ROOT, "data")
MERGED = os.path.join(DATA, "merged")
CLASSES = ["cardboard", "glass", "metal", "paper", "plastic", "trash"]
THR = 6
MAD_THR = 10.0


def main():
    rows = list(csv.DictReader(open(os.path.join(DATA, "index2.csv"), encoding="utf-8")))
    n = len(rows)
    hs = np.array([int(r["dhash"], 16) for r in rows], dtype=np.uint64)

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

    # candidate pairs from dHash, then verify with pixel MAD
    cache = {}

    def small(i):
        if i not in cache:
            p = os.path.join(MERGED, rows[i]["rel"].replace("/", os.sep))
            im = Image.open(p).convert("L").resize((64, 64), Image.BILINEAR)
            cache[i] = np.asarray(im, dtype=np.float32)
        return cache[i]

    cand = 0
    kept = 0
    blk = 512
    for i0 in range(0, n, blk):
        hi = min(i0 + blk, n)
        sub = hs[i0:hi][:, None] ^ hs[None, :]
        cnt = np.bitwise_count(sub)
        ii, jj = np.where(cnt <= THR)
        for a, b in zip(ii.tolist(), jj.tolist()):
            a += i0
            if b <= a:
                continue
            cand += 1
            mad = float(np.abs(small(a) - small(b)).mean())
            if mad <= MAD_THR:
                union(a, b)
                kept += 1
        del sub, cnt

    groups = defaultdict(list)
    for i in range(n):
        groups[find(i)].append(i)
    comps = [v for v in groups.values() if len(v) > 1]
    comps.sort(key=len, reverse=True)
    cross_class = sum(1 for g in comps if len({rows[i]["cls"] for i in g}) > 1)
    cross_domain = sum(1 for g in comps if len({rows[i]["domain"] for i in g}) > 1)
    print(f"candidate pairs={cand} kept={kept} groups={len(comps)} "
          f"members={sum(len(g) for g in comps)} max={len(comps[0]) if comps else 0} "
          f"cross-class={cross_class} cross-domain={cross_domain}", flush=True)

    # ---- split ----
    rng = random.Random(20261017)
    total_cell = Counter((r["cls"], r["domain"]) for r in rows)
    target = {"train": 0.70, "val": 0.15, "test": 0.15}
    cur = {s: Counter() for s in target}
    comp_ids = list(groups.items())
    rng.shuffle(comp_ids)
    comp_ids.sort(key=lambda kv: -len(kv[1]))
    assign = {}
    for _, members in comp_ids:
        cell = Counter((rows[i]["cls"], rows[i]["domain"]) for i in members)
        best, best_score = None, None
        for s in ("train", "val", "test"):
            score = 0.0
            for k, cnt_ in cell.items():
                want = target[s] * total_cell[k]
                score += (want - cur[s][k]) / max(want, 1e-6)
            score += rng.random() * 1e-3
            if best_score is None or score > best_score:
                best, best_score = s, score
        for i in members:
            assign[rows[i]["rel"]] = best
            cur[best][(rows[i]["cls"], rows[i]["domain"])] += 1

    print("split", {s: sum(1 for v in assign.values() if v == s) for s in target})
    for c in CLASSES:
        for d in ("trashnet", "realwaste"):
            print(f"  {c:10s} {d:9s} " + " ".join(f"{s}={cur[s][(c,d)]:4d}" for s in ("train", "val", "test")))

    # rewrite index2.csv split column
    for r in rows:
        r["split"] = assign[r["rel"]]
    with open(os.path.join(DATA, "index2.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    json.dump(assign, open(os.path.join(DATA, "split2.json"), "w", encoding="utf-8"),
              ensure_ascii=False, indent=1)
    json.dump({"threshold": THR, "mad_threshold": MAD_THR,
               "groups": [[rows[i]["rel"] for i in g] for g in comps]},
              open(os.path.join(DATA, "dup_groups2.json"), "w", encoding="utf-8"),
              ensure_ascii=False, indent=1)

    q = json.load(open(os.path.join(DATA, "quality2.json"), encoding="utf-8"))
    q.update({"near_dup_groups": len(comps), "near_dup_images": sum(len(g) for g in comps),
              "cross_class_dup_groups": cross_class, "cross_domain_dup_groups": cross_domain,
              "dup_mad_threshold": MAD_THR,
              "split_sizes": {s: sum(1 for v in assign.values() if v == s) for s in target},
              "split_by_cell": {s: {f"{c}|{d}": cur[s][(c, d)] for c in CLASSES
                                    for d in ("trashnet", "realwaste")} for s in target}})
    json.dump(q, open(os.path.join(DATA, "quality2.json"), "w", encoding="utf-8"),
              ensure_ascii=False, indent=2)
    print("rewrote index2.csv, split2.json, dup_groups2.json, quality2.json")


if __name__ == "__main__":
    main()
