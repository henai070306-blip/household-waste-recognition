# -*- coding: utf-8 -*-
"""Leave-one-source-out cross-domain evaluation with frozen fused features."""
import csv
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))
import classifiers as C  # noqa: E402
import dsconf  # noqa: E402
import experiments as E  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(ROOT, "data")
RES = os.path.join(ROOT, "results")


def main():
    H, D, y, sp, order = E.load()
    rows = {r["rel"]: r for r in csv.DictReader(open(os.path.join(DATA, "index2.csv"),
                                                     encoding="utf-8"))}
    dom = np.array([rows[r]["domain"] for r in order])
    X0 = np.concatenate([H.astype(np.float64), D.astype(np.float64)], axis=2)

    out = {}
    for src, tgt in (("trashnet", "realwaste"), ("realwaste", "trashnet")):
        tr = (sp == "train") & (dom == src)
        va = (sp == "val") & (dom == src)
        te_src = (sp == "test") & (dom == src)
        te_tgt = (sp == "test") & (dom == tgt)

        flat = X0[tr].reshape(-1, X0.shape[2])
        mu, sd = flat.mean(0), flat.std(0) + 1e-8
        X = (X0 - mu) / sd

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

        res = {"C": bestc, "val_acc": round(best, 4), "n_train": int(tr.sum())}
        for name, mask in (("in_domain", te_src), ("cross_domain", te_tgt)):
            p = np.mean([C.predict_proba_softmax(m, X[mask, v]) for v in range(4)], axis=0)
            met = C.metrics(y[mask], p.argmax(1), E.K, E.CLASSES)
            res[name] = {
                "n": int(mask.sum()),
                "accuracy": round(float(met["accuracy"]), 4),
                "macro_f1": round(float(met["macro_f1"]), 4),
                "per_class_recall": {c: round(float(met["per_class"][c]["recall"]), 4)
                                     for c in E.CLASSES},
            }
        out[f"{src}->{tgt}"] = res
        print(src, "->", tgt, res["in_domain"]["accuracy"], res["cross_domain"]["accuracy"],
              flush=True)

    json.dump(out, open(os.path.join(RES, "cross_domain.json"), "w", encoding="utf-8"),
              ensure_ascii=False, indent=1)
    print("wrote cross_domain.json")


if __name__ == "__main__":
    main()
