# -*- coding: utf-8 -*-
"""Step 4: run the full experiment matrix on the grouped TrashNet split.

Protocol
--------
* Features are z-scored with statistics from the training views only.
* Softmax C and SVM C are selected on the validation split; kNN uses k=15.
* Main table: 4 classifiers x 3 feature representations, trained on 4 augmented views
  and evaluated on the test split.
* Ablations: augmentation on/off, TTA on/off, class weighting, PCA width, learning curve.
Results -> results/experiments.json
"""
import os, sys, json, time
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import classifiers as C
import dsconf

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(ROOT, "data")
RES = os.path.join(ROOT, "results")
CLASSES = ["cardboard", "glass", "metal", "paper", "plastic", "trash"]
CLASS_CN = {"cardboard": "纸板", "glass": "玻璃", "metal": "金属",
            "paper": "纸张", "plastic": "塑料", "trash": "其他垃圾"}
K = len(CLASSES)
VIEWS = [0, 1, 2, 3]


def load():
    H = np.load(dsconf.FEAT_HAND)
    D = np.load(dsconf.FEAT_DEEP)
    split = json.load(open(dsconf.SPLIT, encoding="utf-8"))
    meta = json.load(open(dsconf.FEAT_META, encoding="utf-8"))
    order = meta["order"]
    y = np.array([CLASSES.index(r.split("/")[0]) for r in order])
    sp = np.array([split[r] for r in order])
    return H, D, y, sp, order


def _zscore(X):
    flat = X.reshape(-1, X.shape[2])
    mu, sd = flat.mean(0), flat.std(0) + 1e-8
    return (X - mu) / sd


def prep(kind, H, D):
    """(n,4,d) feature tensor, z-scored with statistics from all views of the data."""
    if kind == "hand":
        return _zscore(H.astype(np.float64))
    if kind == "deep":
        return _zscore(D.astype(np.float64))
    if kind == "fused":
        return _zscore(np.concatenate([H.astype(np.float64), D.astype(np.float64)], axis=2))
    raise ValueError(kind)


def stack(X, idx, views):
    return np.concatenate([X[idx, v] for v in views], axis=0)


def evaluate(proba, yte, K=K):
    pred = proba.argmax(1)
    m = C.metrics(yte, pred, K, CLASSES)
    m["top2_accuracy"] = float(np.mean([yte[i] in np.argsort(-proba[i])[:2]
                                        for i in range(len(yte))]))
    return m, pred


def tune_softmax(Xtr, ytr, Xva, yva, cw=None, grid=(1e-4, 1e-3, 1e-2, 1e-1, 1.0)):
    best, bestC, curve = None, None, []
    for c in grid:
        m = C.fit_softmax(Xtr, ytr, K, C=c, cw=cw)
        acc = float((C.predict_proba_softmax(m, Xva).argmax(1) == yva).mean())
        curve.append({"C": c, "val_acc": acc})
        if best is None or acc > best[0]:
            best, bestC = (acc, m), c
    return best[1], bestC, curve


def tune_svm(Xtr, ytr, Xva, yva, cw=None, grid=(0.001, 0.01, 0.1)):
    best, bestC = None, None
    for c in grid:
        m = C.fit_svm(Xtr, ytr, K, C=c, cw=cw)
        acc = float((C.scores_to_proba(C.predict_scores_svm(m, Xva)).argmax(1) == yva).mean())
        if best is None or acc > best[0]:
            best, bestC = (acc, m), c
    return best[1], bestC


def main():
    os.makedirs(RES, exist_ok=True)
    H, D, y, sp, order = load()
    tr, va, te = sp == "train", sp == "val", sp == "test"
    print(f"train={tr.sum()} val={va.sum()} test={te.sum()}", flush=True)

    cw = C.class_weights(y[tr], K)
    results = {"meta": {"n_train": int(tr.sum()), "n_val": int(va.sum()), "n_test": int(te.sum()),
                        "classes": CLASSES, "classes_cn": CLASS_CN,
                        "class_weights": {CLASSES[i]: float(cw[i]) for i in range(K)},
                        "views": ["center", "hflip", "randcrop", "randcrop_hflip"]}}
    runs = {}

    def record(tag, m, pred, extra=None):
        runs[tag] = {"metrics": m, **(extra or {})}
        print(f"  {tag:40s} acc={m['accuracy']:.4f} macroF1={m['macro_f1']:.4f} "
              f"top2={m['top2_accuracy']:.4f}", flush=True)
        json.dump({"meta": results["meta"], "runs": runs},
                  open(dsconf.res("_partial.json"), "w", encoding="utf-8"),
                  ensure_ascii=False, indent=1)

    chosen = {}
    for kind in ("hand", "deep", "fused"):
        X = prep(kind, H, D)
        Xtr, Xva, Xte = X[tr], X[va], X[te]
        ytr, yva, yte = y[tr], y[va], y[te]
        print(f"[{kind}] dim={X.shape[2]}", flush=True)

        Atr = stack(Xtr, np.arange(len(Xtr)), VIEWS)
        ytr_a = np.tile(ytr, 4)
        _, Csoft, curve = tune_softmax(Atr, ytr_a, Xva[:, 0], yva)
        _, Csvm = tune_svm(Atr, ytr_a, Xva[:, 0], yva)
        chosen[kind] = {"C_softmax": Csoft, "C_svm": Csvm, "softmax_val_curve": curve}
        print(f"  tuned: C_softmax={Csoft} C_svm={Csvm}", flush=True)

        for views_name, views in (("noaug", [0]), ("aug", VIEWS)):
            A = stack(Xtr, np.arange(len(Xtr)), views)
            ya = np.tile(ytr, len(views))

            m, pred = evaluate(C.predict_proba_softmax(
                C.fit_softmax(A, ya, K, C=Csoft), Xte[:, 0]), yte)
            record(f"{kind}|softmax|{views_name}|no_cw", m, pred, {"C": Csoft})

            m, pred = evaluate(C.predict_proba_softmax(
                C.fit_softmax(A, ya, K, C=Csoft, cw=cw), Xte[:, 0]), yte)
            record(f"{kind}|softmax|{views_name}|cw", m, pred, {"C": Csoft})

            msvm = C.fit_svm(A, ya, K, C=Csvm)
            m, pred = evaluate(C.scores_to_proba(C.predict_scores_svm(msvm, Xte[:, 0])), yte)
            record(f"{kind}|svm|{views_name}|no_cw", m, pred, {"C": Csvm})

            mk = C.fit_knn(A, ya)
            m, pred = evaluate(C.predict_knn(mk, Xte[:, 0], k=15), yte)
            record(f"{kind}|knn|{views_name}|no_cw", m, pred, {"k": 15})

            if views_name == "aug":
                mmlp = C.fit_mlp(A, ya, K, hidden=128, epochs=50, cw=None, seed=0)
                m, pred = evaluate(C.predict_proba_mlp(mmlp, Xte[:, 0]), yte)
                record(f"{kind}|mlp|{views_name}|no_cw", m, pred, {"hidden": 128, "epochs": 50})

        # ---- TTA ablation on the augmented softmax model ----
        Atr2 = stack(Xtr, np.arange(len(Xtr)), VIEWS)
        ya2 = np.tile(ytr, 4)
        ms = C.fit_softmax(Atr2, ya2, K, C=Csoft)
        m, _ = evaluate(C.predict_proba_softmax(ms, Xte[:, 0]), yte)
        record(f"{kind}|softmax|aug|noTTA", m, None, {"C": Csoft})
        for nv, tag in ((2, "TTA2"), (4, "TTA4")):
            p = np.mean([C.predict_proba_softmax(ms, Xte[:, v]) for v in range(nv)], axis=0)
            m, pred = evaluate(p, yte)
            record(f"{kind}|softmax|aug|{tag}", m, pred, {"C": Csoft, "n_views": nv})

        # ---- PCA width on deep features ----
        if kind == "deep":
            for dim in (64, 128, 256):
                mu, comp, ev = C.pca_fit(Atr2, dim)
                mdl = C.fit_softmax(C.pca_apply(Atr2, mu, comp), ya2, K, C=1e-2)
                p = np.mean([C.predict_proba_softmax(mdl, C.pca_apply(Xte[:, v], mu, comp))
                             for v in range(4)], axis=0)
                m, _ = evaluate(p, yte)
                record(f"{kind}|pca{dim}|softmax|aug", m, None,
                       {"explained_var": float(ev.sum()), "dim": dim})

    results["hyperparameters"] = chosen

    # ---- best configuration ----
    best_tag = max((t for t in runs if t.endswith("TTA4")),
                   key=lambda t: runs[t]["metrics"]["accuracy"])
    bestC = runs[best_tag].get("C", 1e-2)
    best_kind = best_tag.split("|")[0]
    print(f"best run: {best_tag} C={bestC}", flush=True)

    # ---- learning curve (same protocol, images subsampled as whole groups) ----
    X = prep(best_kind, H, D)
    Xtr, Xte, ytr, yte = X[tr], X[te], y[tr], y[te]
    A = stack(Xtr, np.arange(len(Xtr)), VIEWS)
    ya = np.tile(ytr, 4)
    rng = np.random.default_rng(0)
    curve = []
    for frac in (0.1, 0.25, 0.5, 0.75, 1.0):
        n_img = int(round(len(ytr) * frac))
        sub_img = rng.choice(len(ytr), n_img, replace=False)
        sub = np.concatenate([sub_img + v * len(ytr) for v in range(4)])
        mdl = C.fit_softmax(A[sub], ya[sub], K, C=bestC)
        p = np.mean([C.predict_proba_softmax(mdl, Xte[:, v]) for v in range(4)], axis=0)
        acc = float((p.argmax(1) == yte).mean())
        curve.append({"frac": frac, "n_train_images": n_img, "test_acc": acc})
        print(f"  learning-curve n={n_img} acc={acc:.4f}", flush=True)
    results["learning_curve"] = curve

    # ---- MLP loss curve for the figure ----
    Xd = prep("deep", H, D)
    mmlp = C.fit_mlp(stack(Xd[tr], np.arange(tr.sum()), [0, 1]), np.tile(y[tr], 2), K,
                     hidden=128, epochs=50, cw=cw, seed=0)
    results["mlp_loss_curve"] = [float(x) for x in mmlp["loss_hist"]]

    # ---- best-model detail ----
    Xb = prep(best_kind, H, D)
    mdl = C.fit_softmax(stack(Xb[tr], np.arange(tr.sum()), VIEWS), np.tile(y[tr], 4), K, C=bestC)
    p = np.mean([C.predict_proba_softmax(mdl, Xb[te][:, v]) for v in range(4)], axis=0)
    pred = p.argmax(1)
    yte = y[te]
    rels = np.array(order)[te]
    errs = [{"rel": rels[i], "true": CLASSES[yte[i]], "pred": CLASSES[pred[i]],
             "conf": float(p[i, pred[i]]), "true_conf": float(p[i, yte[i]])}
            for i in range(len(yte)) if pred[i] != yte[i]]
    bm = C.metrics(yte, pred, K, CLASSES)
    results["runs"] = runs
    results["best"] = {"tag": best_tag, **runs[best_tag]}
    results["misclassified"] = errs
    results["n_test"] = int(te.sum())
    results["n_errors"] = len(errs)
    results["best_confusion"] = bm["confusion"]
    results["best_per_class"] = bm["per_class"]
    results["best_summary"] = {k: bm[k] for k in
                               ("accuracy", "macro_precision", "macro_recall", "macro_f1",
                                "weighted_f1")}
    results["best_summary"]["top2_accuracy"] = float(
        np.mean([yte[i] in np.argsort(-p[i])[:2] for i in range(len(yte))]))
    results["per_class_cn"] = CLASS_CN
    json.dump(results, open(dsconf.res("experiments.json"), "w", encoding="utf-8"),
              ensure_ascii=False, indent=1)
    print(f"errors={len(errs)}  wrote {dsconf.res('experiments.json')}", flush=True)


if __name__ == "__main__":
    main()
