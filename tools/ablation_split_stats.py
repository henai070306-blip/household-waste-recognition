# -*- coding: utf-8 -*-
"""How many near-duplicate test images does each 5.8 split have?"""
import csv
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "tools"))
sys.path.insert(0, os.path.join(ROOT, "src"))
import protocol_ablation as P  # noqa: E402

rows = P.build()
splits = P.make_splits(rows)
groups = json.load(open(os.path.join(ROOT, "data", "dup_groups2.json"), encoding="utf-8"))["groups"]
cluster_of = {r: i for i, g in enumerate(groups) for r in g}
out = {}
for name, sp in splits.items():
    test = [r for r in rows if sp[r["rel"]] == "test"]
    test_groups = {}
    for r in test:
        c = cluster_of.get(r["rel"])
        if c is not None:
            test_groups.setdefault(c, []).append(r["rel"])
    # clusters split across train and test (leakage opportunity)
    split_clusters = []
    for c, g in enumerate(groups):
        s = {sp[r] for r in g}
        if "test" in s and "train" in s:
            split_clusters.append(len(g))
    out[name] = {
        "n_test": len(test),
        "n_test_cluster_images": sum(len(v) for v in test_groups.values()),
        "n_test_clusters": len(test_groups),
        "test_cluster_sizes": sorted([len(v) for v in test_groups.values()], reverse=True),
        "n_clusters_split_train_test": len(split_clusters),
        "split_cluster_sizes": sorted(split_clusters, reverse=True),
    }
    print(name, out[name])
json.dump(out, open(os.path.join(ROOT, "results", "ablation_split_stats.json"), "w",
                     encoding="utf-8"), ensure_ascii=False, indent=1)
print("wrote results/ablation_split_stats.json")
