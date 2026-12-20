# -*- coding: utf-8 -*-
"""Evaluate one frozen feature file with the same protocol as the main experiments.

Usage: python tools/eval_backbone.py resnet18 [efficientnet_b0 ...]
Writes results/backbones<DS>.json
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


def _fit_eval(X, y, tr, va, te):
    best, bestc = -1, None
    for c in (1e-4, 1e-3, 1e-2, 1e-1, 1.0):
        mdl = C.fit_softmax(E.stack(X[tr], np.arange(int(tr.sum())), range(4)),
                            np.tile(y[tr], 4), E.K, C=c)
        p = np.mean([C.predict_proba_softmax(mdl, X[va, v]) for v in range(4)], axis=0)
        acc = float((p.argmax(1) == y[va]).mean())
        if acc > best:
            best, bestc = acc, c
    mdl = C.fit_softmax(E.stack(X[tr], np.arange(int(tr.sum())), range(4)),
                        np.tile(y[tr], 4), E.K, C=bestc)
    p = np.mean([C.predict_proba_softmax(mdl, X[te, v]) for v in range(4)], axis=0)
    m = C.metrics(y[te], p.argmax(1), E.K, E.CLASSES)
    return bestc, best, m


def evaluate(name):
    path = os.path.join(dsconf.DATA, f"feat_{name}{dsconf.DS}.npy")
    F = np.load(path)
    H, D, y, sp, order = E.load()
    tr, va, te = sp == "train", sp == "val", sp == "test"

    X = E._zscore(F.astype(np.float64))
    Cc, va_acc, m = _fit_eval(X, y, tr, va, te)
    alone = {"C": Cc, "val_acc": va_acc, "test_accuracy": round(float(m["accuracy"]), 4),
             "test_macro_f1": round(float(m["macro_f1"]), 4)}

    Xf = E._zscore(np.concatenate([H.astype(np.float64), F.astype(np.float64)], axis=2))
    Cc2, va2, m2 = _fit_eval(Xf, y, tr, va, te)
    fused = {"C": Cc2, "val_acc": va2, "test_accuracy": round(float(m2["accuracy"]), 4),
             "test_macro_f1": round(float(m2["macro_f1"]), 4)}

    return {"backbone": name, "dim": int(F.shape[2]), "alone": alone, "fused": fused}


def main():
    names = sys.argv[1:]
    out = []
    for n in names:
        r = evaluate(n)
        print(r, flush=True)
        out.append(r)
    json.dump(out, open(dsconf.res("backbones.json"), "w", encoding="utf-8"),
              ensure_ascii=False, indent=1)
    print("wrote", dsconf.res("backbones.json"))


if __name__ == "__main__":
    main()
