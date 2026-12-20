# -*- coding: utf-8 -*-
"""Leakage injection on a FIXED test set (course 2.5.11).

The paper's 5.8 compares four splits that each have their own test set, so the
accuracy gap mixes split protocol with test-set difficulty.  This script keeps
the paper's 918-image test set fixed and only changes the training set:

  base   : the paper's cluster-aware training set (4274 images)
  exact  : base minus 19 train images plus the 19 test images that belong to
           near-duplicate clusters (exact-copy leakage, upper bound)
  aug    : base minus 19 train images plus 19 re-cropped copies of those test
           images (near-duplicate leakage, no pixel-identical copy)

Removed train images are matched by (class, domain) to the injected images so
the training composition stays the same.  C is selected on the unchanged
validation set, once with the main protocol (val view 0) and once with the
5.8 protocol (val TTA4).  Results -> results/leakage_fixed_test.json
"""
import csv
import json
import os
import random
import sys

import numpy as np
from PIL import Image

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
import classifiers as C  # noqa: E402
import dsconf  # noqa: E402
import experiments as E  # noqa: E402
import features as F  # noqa: E402
from handcraft import handcrafted  # noqa: E402

VIEWS = [0, 1, 2, 3]
GRID = (1e-4, 1e-3, 1e-2, 1e-1, 1.0)


def build_inputs():
    H, D, y, sp, order = E.load()
    rows = {r["rel"]: r for r in csv.DictReader(open(dsconf.INDEX, encoding="utf-8"))}
    groups = json.load(open(dsconf.DUP, encoding="utf-8"))["groups"]
    idx = {r: i for i, r in enumerate(order)}
    test_groups = [g for g in groups if all(sp[idx[r]] == "test" for r in g)]
    test_cluster_idx = np.array([idx[r] for g in test_groups for r in g], dtype=int)
    return H, D, y, sp, order, rows, test_groups, test_cluster_idx


def zscore_params(H, D):
    flat = np.concatenate([H.astype(np.float64), D.astype(np.float64)], axis=2)
    flat = flat.reshape(-1, flat.shape[2])
    return flat.mean(0), flat.std(0) + 1e-8


def apply_z(H, D, mu, sd):
    return (np.concatenate([H.astype(np.float64), D.astype(np.float64)], axis=2) - mu) / sd


def extract_copies(rels, seeds):
    """Handcrafted + ONNX MobileNetV2 features for re-cropped copies of `rels`."""
    import onnxruntime as ort
    so = ort.SessionOptions()
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    sess = ort.InferenceSession(os.path.join(ROOT, "models", "mobilenetv2_feat.onnx"),
                                so, providers=["CPUExecutionProvider"])
    H, D = [], []
    for rel, seed in zip(rels, seeds):
        p = os.path.join(dsconf.IMG_ROOT, rel.replace("/", os.sep))
        views = F.make_views(p, seed=seed)
        H.append([handcrafted(v) for v in views])
        D.append(F.deep_features(sess, [F.to_input(v) for v in views]))
        print(f"  copy {rel} seed={seed}", flush=True)
    return np.stack([np.stack(v) for v in H]).astype(np.float32), \
        np.stack(D).reshape(len(rels), 4, -1).astype(np.float32)


def fit_and_eval(Xtr, ytr, Xva, yva, Xte, yte):
    """Return both C-selection protocols (val view 0 / val TTA4) for one train set."""
    Atr = E.stack(Xtr, np.arange(len(Xtr)), VIEWS)
    ytr_a = np.tile(ytr, 4)
    best = {"main": (-1.0, None), "tta": (-1.0, None)}
    for c in GRID:
        m = C.fit_softmax(Atr, ytr_a, E.K, C=c)
        p0 = C.predict_proba_softmax(m, Xva[:, 0])
        a0 = float((p0.argmax(1) == yva).mean())
        pt = np.mean([C.predict_proba_softmax(m, Xva[:, v]) for v in VIEWS], axis=0)
        at = float((pt.argmax(1) == yva).mean())
        if a0 > best["main"][0]:
            best["main"] = (a0, c)
        if at > best["tta"][0]:
            best["tta"] = (at, c)
        print(f"    C={c:<6} val_view0={a0:.4f} val_TTA4={at:.4f}", flush=True)
    out = {}
    for key, (val_acc, c) in best.items():
        m = C.fit_softmax(Atr, ytr_a, E.K, C=c)
        p = np.mean([C.predict_proba_softmax(m, Xte[:, v]) for v in VIEWS], axis=0)
        met = C.metrics(yte, p.argmax(1), E.K, E.CLASSES)
        out[key] = {"C": c, "val_acc": val_acc, "test_accuracy": float(met["accuracy"]),
                    "test_macro_f1": float(met["macro_f1"]),
                    "pred": p.argmax(1).astype(int)}
    return out


def main():
    H, D, y, sp, order, rows, test_groups, test_cluster_idx = build_inputs()
    mu, sd = zscore_params(H, D)
    X = apply_z(H, D, mu, sd)
    tr = np.where(sp == "train")[0]
    va = np.where(sp == "val")[0]
    te = np.where(sp == "test")[0]
    print(f"train={len(tr)} val={len(va)} test={len(te)}", flush=True)
    print(f"test clusters={len(test_groups)} images={len(test_cluster_idx)}", flush=True)
    print("cluster sizes", [len(g) for g in test_groups], flush=True)

    # match removed train images by (class, domain)
    rng = random.Random(20261017)
    used = set()
    remove = []
    for i in test_cluster_idx:
        cell = (rows[order[i]]["cls"], rows[order[i]]["domain"])
        cand = [j for j in tr if (rows[order[j]]["cls"], rows[order[j]]["domain"]) == cell
                and j not in used]
        j = rng.choice(cand)
        used.add(j)
        remove.append(j)
    remove = np.array(remove, dtype=int)
    keep = np.array([j for j in tr if j not in set(remove.tolist())], dtype=int)
    print(f"removed train images={len(remove)} kept={len(keep)}", flush=True)

    results = {"n_train_base": len(tr), "n_test": len(te),
               "n_test_clusters": len(test_groups),
               "test_cluster_sizes": [len(g) for g in test_groups],
               "n_test_cluster_images": len(test_cluster_idx)}

    # base
    print("== base ==", flush=True)
    results["base"] = fit_and_eval(X[tr], y[tr], X[va], y[va], X[te], y[te])

    # exact-copy leakage: add the 19 test images themselves
    print("== exact ==", flush=True)
    tr_exact = np.concatenate([keep, test_cluster_idx])
    results["exact"] = fit_and_eval(X[tr_exact], y[tr_exact], X[va], y[va], X[te], y[te])

    # near-duplicate leakage: add re-cropped copies (new random-crop seeds)
    print("== augmented ==", flush=True)
    rels = [order[i] for i in test_cluster_idx]
    H_add, D_add = extract_copies(rels, [9000 + k for k in range(len(rels))])
    X_add = apply_z(H_add, D_add, mu, sd)
    X_tr_aug = np.concatenate([X[keep], X_add], axis=0)
    y_tr_aug = np.concatenate([y[keep], y[test_cluster_idx]])
    results["aug"] = fit_and_eval(X_tr_aug, y_tr_aug, X[va], y[va], X[te], y[te])

    # subset accuracy on the 19 leaked test images
    pos = {int(i): k for k, i in enumerate(te)}
    sub = np.array([pos[int(i)] for i in test_cluster_idx])
    for cond in ("base", "exact", "aug"):
        for key in ("main", "tta"):
            pred = results[cond][key]["pred"][sub]
            acc = float((pred == y[test_cluster_idx]).mean())
            results[cond][key]["test_cluster_acc"] = acc
            results[cond][key]["test_cluster_correct"] = int((pred == y[test_cluster_idx]).sum())
            del results[cond][key]["pred"]
        results[cond]["test_cluster_acc"] = results[cond]["main"]["test_cluster_acc"]

    # paired flips on the 19 images (base wrong -> leaky right)
    results["n_wrong_base"] = len(sub) - results["base"]["main"]["test_cluster_correct"]
    results["n_wrong_exact"] = len(sub) - results["exact"]["main"]["test_cluster_correct"]
    results["n_wrong_aug"] = len(sub) - results["aug"]["main"]["test_cluster_correct"]
    json.dump(results, open(dsconf.res("leakage_fixed_test.json"), "w", encoding="utf-8"),
              ensure_ascii=False, indent=1)
    print(json.dumps(results, ensure_ascii=False, indent=1), flush=True)
    print("wrote", dsconf.res("leakage_fixed_test.json"))


if __name__ == "__main__":
    main()
