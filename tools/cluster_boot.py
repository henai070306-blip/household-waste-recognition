# -*- coding: utf-8 -*-
"""Cluster-level vs image-level bootstrap confidence intervals.

The test images are not independent: near-duplicate clusters contribute several
images each.  An image-level bootstrap treats them as independent and therefore
understates the interval.  This script reports both, for the best frozen model.
"""
import json
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
import classifiers as C
import dsconf
import experiments as E


def boot_ci(correct, groups, n_boot=2000, seed=0):
    """Resample whole groups with replacement; groups is a list of index arrays."""
    rng = np.random.default_rng(seed)
    accs = []
    g = len(groups)
    for _ in range(n_boot):
        pick = rng.integers(0, g, g)
        idx = np.concatenate([groups[i] for i in pick])
        accs.append(correct[idx].mean())
    lo, hi = np.percentile(accs, [2.5, 97.5])
    return float(np.mean(accs)), float(lo), float(hi)


def main():
    H, D, y, sp, order = E.load()
    tr, va, te = sp == "train", sp == "val", sp == "test"
    res = json.load(open(dsconf.res("experiments.json"), encoding="utf-8"))
    best = res["best"]
    Cbest = best.get("C", 1e-4)
    kind = best["tag"].split("|")[0]

    X = E.prep(kind, H, D)
    Xtr, Xte, ytr, yte = X[tr], X[te], y[tr], y[te]
    A = E.stack(Xtr, np.arange(len(Xtr)), [0, 1, 2, 3])
    ya = np.tile(ytr, 4)
    mdl = C.fit_softmax(A, ya, E.K, C=Cbest)
    p = np.mean([C.predict_proba_softmax(mdl, Xte[:, v]) for v in range(4)], axis=0)
    pred = p.argmax(1)
    correct = (pred == yte).astype(float)

    # cluster id of every test image (singletons are their own group)
    groups_raw = json.load(open(dsconf.DUP, encoding="utf-8"))["groups"]
    cid = {}
    for gi, g in enumerate(groups_raw):
        for r in g:
            cid[r] = gi
    nxt = len(groups_raw)
    rels = np.array(order)[te]
    cids = []
    for r in rels:
        if r not in cid:
            cid[r] = nxt
            nxt += 1
        cids.append(cid[r])
    cids = np.array(cids)

    img_groups = [np.array([i]) for i in range(len(yte))]
    clu_groups = [np.where(cids == c)[0] for c in np.unique(cids)]

    out = {
        "tag": best["tag"],
        "n_test": int(len(yte)),
        "n_clusters": int(len(clu_groups)),
        "accuracy": float(correct.mean()),
        "image_bootstrap": dict(zip(("mean", "lo", "hi"),
                                    boot_ci(correct, img_groups))),
        "cluster_bootstrap": dict(zip(("mean", "lo", "hi"),
                                      boot_ci(correct, clu_groups))),
    }
    for k in ("image_bootstrap", "cluster_bootstrap"):
        b = out[k]
        print(f"{k:18s} mean={b['mean']:.4f} CI=[{b['lo']:.4f}, {b['hi']:.4f}] width={b['hi']-b['lo']:.4f}")
    json.dump(out, open(dsconf.res("cluster_boot.json"), "w", encoding="utf-8"),
              ensure_ascii=False, indent=1)
    print("wrote", dsconf.res("cluster_boot.json"))


if __name__ == "__main__":
    main()
