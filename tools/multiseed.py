# -*- coding: utf-8 -*-
"""Repeat the grouped split with 10 seeds and re-evaluate the best frozen model.

Reports mean +/- std of test accuracy and macro-F1 across splits, which is the
honest way to state how much of a difference is due to the split itself.
"""
import json
import os
import random
import sys
from collections import Counter, defaultdict

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
import classifiers as C
import dsconf
import experiments as E

SEEDS = [20261017, 1, 2, 3, 4, 5, 6, 7, 8, 9]


def assign_split(rows, groups, seed):
    """rows: list of dicts with cls/domain/rel; groups: list of rel lists."""
    rng = random.Random(seed)
    total = Counter((r["cls"], r["domain"]) for r in rows)
    target = {"train": 0.70, "val": 0.15, "test": 0.15}
    cur = {s: Counter() for s in target}
    assign = {}
    # rebuild the component list exactly as the data-prep script does: union-find
    # roots in first-appearance order, singletons included
    pos = {r["rel"]: i for i, r in enumerate(rows)}
    comps = [list(g) for g in groups]
    seen = {r for g in comps for r in g}
    comps += [[r["rel"]] for r in rows if r["rel"] not in seen]
    comps.sort(key=lambda g: min(pos[m] for m in g))
    rng.shuffle(comps)
    comps.sort(key=len, reverse=True)
    by_rel = {r["rel"]: r for r in rows}
    for members in comps:
        cell = Counter((by_rel[m]["cls"], by_rel[m]["domain"]) for m in members)
        best, best_score = None, None
        for s in ("train", "val", "test"):
            score = 0.0
            for k, cnt in cell.items():
                want = target[s] * total[k]
                score += (want - cur[s][k]) / max(want, 1e-6)
            score += rng.random() * 1e-3
            if best_score is None or score > best_score:
                best, best_score = s, score
        for m in members:
            assign[m] = best
            cur[best][(by_rel[m]["cls"], by_rel[m]["domain"])] += 1
    return assign


def main():
    import csv

    rows = list(csv.DictReader(open(dsconf.INDEX, encoding="utf-8")))
    groups = json.load(open(dsconf.DUP, encoding="utf-8"))["groups"]
    # singletons as their own groups
    seen = set()
    for g in groups:
        seen.update(g)
    for r in rows:
        if r["rel"] not in seen:
            groups.append([r["rel"]])
            seen.add(r["rel"])

    H, D, y, _, order = E.load()
    res = json.load(open(dsconf.res("experiments.json"), encoding="utf-8"))
    Cbest = res["best"].get("C", 1e-4)
    kind = res["best"]["tag"].split("|")[0]
    X = E.prep(kind, H, D)
    pos = {r: i for i, r in enumerate(order)}
    gidx = [[pos[r] for r in g] for g in groups]

    out = []
    for seed in SEEDS:
        assign = assign_split(rows, groups, seed)
        tr = np.array([assign[r] == "train" for r in order])
        te = np.array([assign[r] == "test" for r in order])
        Xtr, Xte, ytr, yte = X[tr], X[te], y[tr], y[te]
        A = E.stack(Xtr, np.arange(len(Xtr)), [0, 1, 2, 3])
        mdl = C.fit_softmax(A, np.tile(ytr, 4), E.K, C=Cbest)
        p = np.mean([C.predict_proba_softmax(mdl, Xte[:, v]) for v in range(4)], axis=0)
        pred = p.argmax(1)
        m = C.metrics(yte, pred, E.K, E.CLASSES)
        rec = {"seed": seed, "n_train": int(tr.sum()), "n_test": int(te.sum()),
               "accuracy": round(m["accuracy"], 4), "macro_f1": round(m["macro_f1"], 4)}
        out.append(rec)
        print(rec, flush=True)

    acc = np.array([r["accuracy"] for r in out])
    f1 = np.array([r["macro_f1"] for r in out])
    summary = {"n_seeds": len(out), "acc_mean": float(acc.mean()), "acc_std": float(acc.std(ddof=1)),
               "f1_mean": float(f1.mean()), "f1_std": float(f1.std(ddof=1))}
    print(summary)
    json.dump({"runs": out, "summary": summary},
              open(dsconf.res("multiseed.json"), "w", encoding="utf-8"),
              ensure_ascii=False, indent=1)
    print("wrote", dsconf.res("multiseed.json"))


if __name__ == "__main__":
    main()
