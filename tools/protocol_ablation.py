# -*- coding: utf-8 -*-
"""Ablation of the evaluation protocol: cluster awareness and domain stratification.

Splits compared (all with identical per-class / per-cell split sizes):
  ours        class+domain stratified, cluster aware (the split used in the paper)
  class_cluster  class stratified, cluster aware, domain ignored
  class_random   class stratified, random images (clusters broken)
  domain_random  class+domain stratified, random images (clusters broken)
"""
import csv
import json
import os
import random
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))
import classifiers as C  # noqa: E402
import dsconf  # noqa: E402
import experiments as E  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(ROOT, "data")
RES = os.path.join(ROOT, "results")
CLASSES = E.CLASSES


def build():
    rows = list(csv.DictReader(open(os.path.join(DATA, "index2.csv"), encoding="utf-8")))
    groups = json.load(open(os.path.join(DATA, "dup_groups2.json"), encoding="utf-8"))["groups"]
    cid = {}
    for i, g in enumerate(groups):
        for r in g:
            cid[r] = i
    nxt = len(groups)
    for r in rows:
        if r["rel"] not in cid:
            cid[r["rel"]] = nxt
            nxt += 1
    for r in rows:
        r["cluster"] = cid[r["rel"]]
    return rows


def counts(rows):
    """Per (class, domain) split counts of the reference protocol."""
    out = {}
    for r in rows:
        key = (r["cls"], r["domain"])
        out.setdefault(key, {"train": 0, "val": 0, "test": 0})
        out[key][r["split"]] += 1
    return out


def assign_clusters(rels, clusters, target, rng):
    """Assign whole clusters to splits so that sizes approximate target."""
    by_c = {}
    for rel in rels:
        by_c.setdefault(clusters[rel], []).append(rel)
    keys = list(by_c.keys())
    rng.shuffle(keys)
    keys.sort(key=lambda k: -len(by_c[k]))
    need = dict(target)
    out = {}
    for k in keys:
        members = by_c[k]
        # put the cluster into the split with the largest remaining need
        best = max(("train", "val", "test"), key=lambda s: need[s])
        for rel in members:
            out[rel] = best
        need[best] -= len(members)
    return out


def assign_random(rels, target, rng):
    rels = list(rels)
    rng.shuffle(rels)
    out = {}
    i = 0
    for s in ("train", "val", "test"):
        for rel in rels[i:i + target[s]]:
            out[rel] = s
        i += target[s]
    for rel in rels[i:]:
        out[rel] = "train"
    return out


def make_splits(rows):
    ref = counts(rows)
    clusters = {r["rel"]: r["cluster"] for r in rows}
    splits = {}
    rng = random.Random(20261017)

    # ours
    splits["ours"] = {r["rel"]: r["split"] for r in rows}

    # class + cluster, domain ignored
    out = {}
    for cls in CLASSES:
        rels = [r["rel"] for r in rows if r["cls"] == cls]
        tgt = {s: sum(ref[(cls, d)][s] for d in ("trashnet", "realwaste"))
               for s in ("train", "val", "test")}
        out.update(assign_clusters(rels, clusters, tgt, rng))
    splits["class_cluster"] = out

    # class only, random
    out = {}
    for cls in CLASSES:
        rels = [r["rel"] for r in rows if r["cls"] == cls]
        tgt = {s: sum(ref[(cls, d)][s] for d in ("trashnet", "realwaste"))
               for s in ("train", "val", "test")}
        out.update(assign_random(rels, tgt, rng))
    splits["class_random"] = out

    # class + domain, random
    out = {}
    for cls in CLASSES:
        for dom in ("trashnet", "realwaste"):
            rels = [r["rel"] for r in rows if r["cls"] == cls and r["domain"] == dom]
            out.update(assign_random(rels, dict(ref[(cls, dom)]), rng))
    splits["domain_random"] = out
    return splits


def eval_split(sp, y, X, order):
    idx = {r: i for i, r in enumerate(order)}
    s = np.array([sp[r] for r in order])
    tr, va, te = s == "train", s == "val", s == "test"
    best, bestc = None, None
    for c in (1e-4, 1e-3, 1e-2, 1e-1, 1.0):
        m = C.fit_softmax(E.stack(X[tr], np.arange(int(tr.sum())), range(4)),
                          np.tile(y[tr], 4), E.K, C=c)
        p = np.mean([C.predict_proba_softmax(m, X[va, v]) for v in range(4)], axis=0)
        acc = float((p.argmax(1) == y[va]).mean())
        if best is None or acc > best:
            best, bestc = acc, c
    m = C.fit_softmax(E.stack(X[tr], np.arange(int(tr.sum())), range(4)),
                      np.tile(y[tr], 4), E.K, C=bestc)
    p = np.mean([C.predict_proba_softmax(m, X[te, v]) for v in range(4)], axis=0)
    met = C.metrics(y[te], p.argmax(1), E.K, CLASSES)
    return {"C": bestc, "val_acc": round(best, 4), "test_accuracy": round(float(met["accuracy"]), 4),
            "test_macro_f1": round(float(met["macro_f1"]), 4), "n_test": int(te.sum())}


def main():
    rows = build()
    splits = make_splits(rows)
    H, D, y, sp, order = E.load()
    X = E.prep("fused", H, D)
    out = {}
    for name, sp in splits.items():
        out[name] = eval_split(sp, y, X, order)
        print(name, out[name], flush=True)
    json.dump(out, open(os.path.join(RES, "protocol_ablation.json"), "w", encoding="utf-8"),
              ensure_ascii=False, indent=1)
    print("wrote protocol_ablation.json")


if __name__ == "__main__":
    main()
