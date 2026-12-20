# -*- coding: utf-8 -*-
"""Audit dHash-only chains on the merged dataset (v2).

The final split uses both dHash and a pixel-level check (tools/rededup.py).
This script quantifies what would happen with dHash alone, which is the
"371 images in one chain" number quoted in the paper.

Writes results/dup_audit2.json.
"""
import csv
import json
import os
from collections import Counter, defaultdict

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
INDEX = os.path.join(ROOT, "data", "index2.csv")
OUT = os.path.join(ROOT, "results", "dup_audit2.json")
THR = 6


def main():
    rows = list(csv.DictReader(open(INDEX, encoding="utf-8")))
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

    pairs = 0
    for i in range(n):
        j = np.arange(i + 1, n, dtype=np.int64)
        if len(j) == 0:
            continue
        cnt = np.bitwise_count(hs[j] ^ hs[i])
        for k in j[cnt <= THR]:
            union(i, int(k))
            pairs += 1

    groups = defaultdict(list)
    for i in range(n):
        groups[find(i)].append(i)
    comps = [v for v in groups.values() if len(v) > 1]
    big = max(comps, key=len) if comps else []
    quality = json.load(open(os.path.join(ROOT, "data", "quality2.json"), encoding="utf-8"))
    out = {
        "criterion": "dHash Hamming <= 6, transitive closure (no pixel check)",
        "threshold": THR,
        "n_candidate_pairs": pairs,
        "n_groups": len(comps),
        "n_images": sum(len(v) for v in comps),
        "largest": {
            "n": len(big),
            "classes": dict(Counter(rows[i]["cls"] for i in big)),
            "splits": dict(Counter(rows[i]["split"] for i in big)),
        },
        "strict": {
            "criterion": "dHash Hamming <= 6 and 64x64 grey MAD <= 10 (tools/rededup.py)",
            "n_groups": quality["near_dup_groups"],
            "n_images": quality["near_dup_images"],
        },
    }
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    json.dump(out, open(OUT, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print(json.dumps(out, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
