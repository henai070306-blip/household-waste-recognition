# -*- coding: utf-8 -*-
"""McNemar and bootstrap: fine-tuned MobileNetV2 vs the best frozen pipeline."""
import json
import os
import sys

import numpy as np
from scipy import stats

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
import classifiers as C
import dsconf
import experiments as E

CLASSES = E.CLASSES
K = E.K


def boot(ok, n_boot=4000, seed=0):
    rng = np.random.default_rng(seed)
    n = len(ok)
    accs = np.array([ok[rng.integers(0, n, n)].mean() for _ in range(n_boot)])
    return float(np.percentile(accs, 2.5)), float(np.percentile(accs, 97.5))


def main():
    H, D, y, sp, order = E.load()
    tr, te = sp == "train", sp == "test"
    exp = json.load(open(dsconf.res("experiments.json"), encoding="utf-8"))
    X = E.prep("fused", H, D)
    mdl = C.fit_softmax(E.stack(X[tr], np.arange(int(tr.sum())), range(4)),
                        np.tile(y[tr], 4), K, C=exp["hyperparameters"]["fused"]["C_softmax"])
    probs = np.mean([C.predict_proba_softmax(mdl, X[te, v]) for v in range(4)], axis=0)
    frozen = probs.argmax(1)
    yte = y[te]
    ft = np.load(dsconf.res("ft_pred_tta4.npy"))
    ft_single = np.load(dsconf.res("ft_pred_single.npy"))

    out = {"n_test": int(te.sum())}
    for name, pred in (("frozen_fused_softmax", frozen), ("finetune_tta4", ft),
                       ("finetune_single", ft_single)):
        out[name] = {"accuracy": float((pred == yte).mean())}

    def mcnemar(a, b, la, lb):
        a_only = int(np.sum((a == yte) & (b != yte)))
        b_only = int(np.sum((a != yte) & (b == yte)))
        p = float(stats.binomtest(a_only, a_only + b_only, 0.5).pvalue) if a_only + b_only else 1.0
        return {"a": la, "b": lb, "a_only_correct": a_only, "b_only_correct": b_only,
                "p_value": p}

    out["mcnemar"] = [mcnemar(ft, frozen, "finetune_tta4", "frozen_fused_softmax"),
                      mcnemar(ft, ft_single, "finetune_tta4", "finetune_single")]

    ok_ft = (ft == yte).astype(np.float64)
    ok_fz = (frozen == yte).astype(np.float64)
    for name, ok in (("bootstrap_ft", ok_ft), ("bootstrap_frozen", ok_fz)):
        lo, hi = boot(ok)
        out[name] = {"accuracy": float(ok.mean()), "ci95": [lo, hi]}

    rng = np.random.default_rng(7)
    n = len(yte)
    diffs = np.array([ok_ft[s].mean() - ok_fz[s].mean()
                      for s in (rng.integers(0, n, n) for _ in range(4000))])
    out["paired_bootstrap_diff"] = {"mean": float(diffs.mean()),
                                    "ci95": [float(np.percentile(diffs, 2.5)),
                                             float(np.percentile(diffs, 97.5))]}

    cm = np.zeros((K, K), dtype=int)
    for t, p in zip(yte, ft):
        cm[t, p] += 1
    pairs = []
    for i in range(K):
        for j in range(K):
            if i != j and cm[i, j]:
                pairs.append((int(cm[i, j]), CLASSES[i], CLASSES[j]))
    pairs.sort(reverse=True)
    out["ft_top_errors"] = [{"count": c, "true": a, "pred": b} for c, a, b in pairs[:8]]
    out["ft_confusion"] = cm.tolist()
    out["n_errors_ft"] = int((ft != yte).sum())
    out["n_errors_frozen"] = int((frozen != yte).sum())

    json.dump(out, open(dsconf.res("finetune_stats.json"), "w", encoding="utf-8"),
              ensure_ascii=False, indent=1)
    print(json.dumps({k: v for k, v in out.items() if k != "ft_confusion"},
                     ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
