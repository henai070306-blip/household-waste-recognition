# -*- coding: utf-8 -*-
"""Per-domain evaluation of the best frozen model (trashnet vs realwaste test images)."""
import csv
import json
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
import classifiers as C
import dsconf
import experiments as E


def main():
    H, D, y, sp, order = E.load()
    tr, te = sp == "train", sp == "test"
    res = json.load(open(dsconf.res("experiments.json"), encoding="utf-8"))
    Cbest = res["best"].get("C", 1e-4)
    kind = res["best"]["tag"].split("|")[0]
    X = E.prep(kind, H, D)
    Xtr, Xte, ytr, yte = X[tr], X[te], y[tr], y[te]
    mdl = C.fit_softmax(E.stack(Xtr, np.arange(len(Xtr)), [0, 1, 2, 3]),
                        np.tile(ytr, 4), E.K, C=Cbest)
    p = np.mean([C.predict_proba_softmax(mdl, Xte[:, v]) for v in range(4)], axis=0)
    pred = p.argmax(1)

    dom = {r["rel"]: r["domain"] for r in csv.DictReader(open(dsconf.INDEX, encoding="utf-8"))}
    rels = np.array(order)[te]
    doms = np.array([dom[r] for r in rels])

    out = {"tag": res["best"]["tag"], "overall": float((pred == yte).mean())}
    for d in ("trashnet", "realwaste"):
        m = doms == d
        md = C.metrics(yte[m], pred[m], E.K, E.CLASSES)
        out[d] = {
            "n": int(m.sum()),
            "accuracy": round(float(md["accuracy"]), 4),
            "macro_f1": round(float(md["macro_f1"]), 4),
            "per_class_recall": {E.CLASSES[i]: round(float(md["per_class"][E.CLASSES[i]]["recall"]), 4)
                                 for i in range(E.K)},
            "confusion": md["confusion"],
        }
        print(d, "n=", int(m.sum()), "acc=", out[d]["accuracy"], "macroF1=", out[d]["macro_f1"])
    json.dump(out, open(dsconf.res("per_domain.json"), "w", encoding="utf-8"),
              ensure_ascii=False, indent=1)
    print("wrote", dsconf.res("per_domain.json"))


if __name__ == "__main__":
    main()
