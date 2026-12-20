# -*- coding: utf-8 -*-
"""Unsupervised domain adaptation on frozen fused features (leave-one-source-out).

Only the unlabelled target training features are used for adaptation; target
validation/test labels are never used for training or model selection.
"""
import argparse
import csv
import json
import os
import sys
import time

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
import classifiers as C  # noqa: E402
import dsconf  # noqa: E402
import experiments as E  # noqa: E402

RES = os.path.join(ROOT, "results")
DATA = os.path.join(ROOT, "data")
C_GRID = (1e-4, 1e-3, 1e-2, 1e-1, 1.0)
VIEWS = 4


def predict(model, X):
    return np.mean([C.predict_proba_softmax(model, X[:, v]) for v in range(VIEWS)], axis=0)


def fit_eval(Xtr, ytr, Xva, yva, Xte, yte, K, grid=C_GRID):
    best, bestc = None, None
    for c in grid:
        m = C.fit_softmax(E.stack(Xtr, np.arange(len(ytr)), range(VIEWS)),
                          np.tile(ytr, VIEWS), K, C=c)
        acc = float((predict(m, Xva).argmax(1) == yva).mean())
        if best is None or acc > best:
            best, bestc = acc, c
    m = C.fit_softmax(E.stack(Xtr, np.arange(len(ytr)), range(VIEWS)),
                      np.tile(ytr, VIEWS), K, C=bestc)
    p = predict(m, Xte)
    met = C.metrics(yte, p.argmax(1), K, E.CLASSES)
    return m, best, bestc, met


def pack(m, va, c, met, **extra):
    out = {"C": c, "val_acc": round(float(va), 4),
           "accuracy": round(float(met["accuracy"]), 4),
           "macro_f1": round(float(met["macro_f1"]), 4),
           "per_class_recall": {k: round(float(v["recall"]), 4)
                                for k, v in met["per_class"].items()}}
    out.update(extra)
    return out


def coral(Xs, Xt, reg=1e-2):
    Xs2 = Xs.reshape(-1, Xs.shape[2])
    Xt2 = Xt.reshape(-1, Xt.shape[2])
    mu_s, mu_t = Xs2.mean(0), Xt2.mean(0)
    d = Xs2.shape[1]
    Cs = np.cov(Xs2, rowvar=False) + reg * np.eye(d)
    Ct = np.cov(Xt2, rowvar=False) + reg * np.eye(d)
    es, vs = np.linalg.eigh(Cs)
    et, vt = np.linalg.eigh(Ct)
    es = np.maximum(es, 1e-8)
    et = np.maximum(et, 1e-8)
    A = (vs @ np.diag(es ** -0.5) @ vs.T) @ (vt @ np.diag(et ** 0.5) @ vt.T)
    return A, mu_s, mu_t


def mmd_select(Xs, Xt, k):
    ms = Xs.reshape(-1, Xs.shape[2]).mean(0)
    mt = Xt.reshape(-1, Xt.shape[2]).mean(0)
    idx = np.argsort((ms - mt) ** 2)[:k]
    return np.sort(idx)


def fit_pca(X, k, n_iter=2, random_state=0):
    """Randomized PCA (no sklearn dependency)."""
    rng = np.random.RandomState(random_state)
    X = np.asarray(X, dtype=np.float64)
    mu = X.mean(0)
    Xc = X - mu
    n, d = Xc.shape
    k = min(k, min(n, d))
    l = min(k + 10, min(n, d))
    Q = rng.randn(d, l)
    Y = Xc @ Q
    for _ in range(n_iter):
        Q, _ = np.linalg.qr(Xc.T @ Y)
        Y = Xc @ Q
    Q, _ = np.linalg.qr(Y)
    B = Q.T @ Xc
    _, _, Vt = np.linalg.svd(B, full_matrices=False)
    return mu, Vt[:k]


def transform_pca(X, mu, components):
    return (np.asarray(X, dtype=np.float64) - mu) @ components.T


def pseudo_train(Xsrc, Xtgt, y, tr_s, tr_t, va_s, te_t, m_base, n_per_class, thr,
                 rounds, K):
    Xtr = Xsrc[tr_s]
    ytr = y[tr_s]
    Xtgt_tr = Xtgt[tr_t]
    Xva = Xsrc[va_s]
    yva = y[va_s]
    Xte = Xtgt[te_t]
    yte = y[te_t]
    m = m_base
    n_sel = 0
    for _ in range(rounds):
        p = predict(m, Xtgt_tr)
        conf = p.max(1)
        pred = p.argmax(1)
        idx = []
        for k in range(K):
            cand = np.where((pred == k) & (conf >= thr))[0]
            if len(cand) == 0:
                continue
            order = cand[np.argsort(-conf[cand])][:n_per_class]
            idx.extend(order.tolist())
        idx = np.array(sorted(idx), dtype=int)
        n_sel = len(idx)
        if n_sel == 0:
            break
        Xtr2 = np.concatenate([Xtr, Xtgt_tr[idx]], axis=0)
        ytr2 = np.concatenate([ytr, pred[idx]], axis=0)
        m, va, c, met = fit_eval(Xtr2, ytr2, Xva, yva, Xte, yte, K)
    if n_sel == 0:
        va = float((predict(m, Xva).argmax(1) == yva).mean())
        met = C.metrics(yte, predict(m, Xte).argmax(1), K, E.CLASSES)
        c = None
    return m, va, c, met, n_sel


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pca", type=int, default=256)
    ap.add_argument("--mmd_pca_k", type=int, default=128)
    ap.add_argument("--mmd_feat_k", type=int, default=512)
    ap.add_argument("--pseudo_n", type=int, default=100)
    ap.add_argument("--pseudo_thr", type=float, default=0.5)
    ap.add_argument("--rounds", type=int, default=1)
    args = ap.parse_args()

    H, D, y, sp, order = E.load()
    rows = {r["rel"]: r for r in csv.DictReader(open(os.path.join(DATA, "index2.csv"),
                                                     encoding="utf-8"))}
    dom = np.array([rows[r]["domain"] for r in order])
    X0 = np.concatenate([H.astype(np.float64), D.astype(np.float64)], axis=2)
    out = {}
    for src, tgt in (("trashnet", "realwaste"), ("realwaste", "trashnet")):
        t0 = time.time()
        tr_s = (sp == "train") & (dom == src)
        va_s = (sp == "val") & (dom == src)
        te_t = (sp == "test") & (dom == tgt)
        tr_t = (sp == "train") & (dom == tgt)
        tr_all = tr_s | tr_t
        K = E.K
        print(f"=== {src} -> {tgt} (train {int(tr_s.sum())}/{int(tr_t.sum())}, "
              f"test {int(te_t.sum())}) ===", flush=True)

        flat = X0[tr_s].reshape(-1, X0.shape[2])
        mu, sd = flat.mean(0), flat.std(0) + 1e-8
        X = (X0 - mu) / sd
        flat_t = X0[tr_t].reshape(-1, X0.shape[2])
        mu_t, sd_t = flat_t.mean(0), flat_t.std(0) + 1e-8
        Xt = (X0 - mu_t) / sd_t

        res = {"src": src, "tgt": tgt, "n_train_src": int(tr_s.sum()),
               "n_train_tgt": int(tr_t.sum()), "n_test_tgt": int(te_t.sum()),
               "n_val_src": int(va_s.sum()),
               "pca": args.pca, "mmd_pca_k": args.mmd_pca_k,
               "mmd_feat_k": args.mmd_feat_k, "pseudo_n": args.pseudo_n,
               "pseudo_thr": args.pseudo_thr, "pseudo_rounds": args.rounds,
               "methods": {}}

        m_base, va_base, c_base, met_base = fit_eval(
            X[tr_s], y[tr_s], X[va_s], y[va_s], X[te_t], y[te_t], K)
        res["methods"]["baseline"] = pack(m_base, va_base, c_base, met_base)
        print("baseline", res["methods"]["baseline"]["accuracy"],
              res["methods"]["baseline"]["macro_f1"], flush=True)

        m_t, va_t, c_t, met_t = fit_eval(
            X[tr_s], y[tr_s], X[va_s], y[va_s], Xt[te_t], y[te_t], K)
        res["methods"]["target_zscore"] = pack(m_t, va_t, c_t, met_t)
        print("target_zscore", res["methods"]["target_zscore"]["accuracy"],
              res["methods"]["target_zscore"]["macro_f1"], flush=True)

        # PCA on the unlabelled source+target training features (view 0).
        mu_p, comp_p = fit_pca(X0[tr_all][:, 0], args.pca, random_state=0)
        P = np.stack([transform_pca(X0[:, v], mu_p, comp_p) for v in range(VIEWS)], axis=1)
        sd_p = P[tr_all].reshape(-1, P.shape[2]).std(0) + 1e-8
        P = P / sd_p
        m_p, va_p, c_p, met_p = fit_eval(
            P[tr_s], y[tr_s], P[va_s], y[va_s], P[te_t], y[te_t], K)
        res["methods"]["pca"] = pack(m_p, va_p, c_p, met_p)
        print("pca", res["methods"]["pca"]["accuracy"], res["methods"]["pca"]["macro_f1"],
              flush=True)

        A, mu_s, mu_t = coral(P[tr_s], P[tr_t])
        Ps = (P - mu_s) @ A + mu_t
        m_c, va_c, c_c, met_c = fit_eval(
            Ps[tr_s], y[tr_s], Ps[va_s], y[va_s], P[te_t], y[te_t], K)
        res["methods"]["coral"] = pack(m_c, va_c, c_c, met_c)
        print("coral", res["methods"]["coral"]["accuracy"], res["methods"]["coral"]["macro_f1"],
              flush=True)

        sel_p = mmd_select(P[tr_s], P[tr_t], args.mmd_pca_k)
        m_mp, va_mp, c_mp, met_mp = fit_eval(
            P[tr_s][:, :, sel_p], y[tr_s], P[va_s][:, :, sel_p], y[va_s],
            P[te_t][:, :, sel_p], y[te_t], K)
        res["methods"]["mmd_pca"] = pack(m_mp, va_mp, c_mp, met_mp)
        print("mmd_pca", res["methods"]["mmd_pca"]["accuracy"],
              res["methods"]["mmd_pca"]["macro_f1"], flush=True)

        sel_f = mmd_select(X[tr_s], X[tr_t], args.mmd_feat_k)
        m_mf, va_mf, c_mf, met_mf = fit_eval(
            X[tr_s][:, :, sel_f], y[tr_s], X[va_s][:, :, sel_f], y[va_s],
            X[te_t][:, :, sel_f], y[te_t], K)
        res["methods"]["mmd_feat"] = pack(m_mf, va_mf, c_mf, met_mf)
        print("mmd_feat", res["methods"]["mmd_feat"]["accuracy"],
              res["methods"]["mmd_feat"]["macro_f1"], flush=True)

        m_ps, va_ps, c_ps, met_ps, n_ps = pseudo_train(
            X, X, y, tr_s, tr_t, va_s, te_t, m_base, args.pseudo_n,
            args.pseudo_thr, args.rounds, K)
        res["methods"]["pseudo"] = pack(m_ps, va_ps, c_ps, met_ps, n_pseudo=n_ps)
        print("pseudo", res["methods"]["pseudo"]["accuracy"],
              res["methods"]["pseudo"]["macro_f1"], "n", n_ps, flush=True)

        m_tp, va_tp, c_tp, met_tp, n_tp = pseudo_train(
            X, Xt, y, tr_s, tr_t, va_s, te_t, m_t, args.pseudo_n,
            args.pseudo_thr, args.rounds, K)
        res["methods"]["target_zscore_pseudo"] = pack(
            m_tp, va_tp, c_tp, met_tp, n_pseudo=n_tp)
        print("target_zscore_pseudo",
              res["methods"]["target_zscore_pseudo"]["accuracy"],
              res["methods"]["target_zscore_pseudo"]["macro_f1"], flush=True)

        m_cp, va_cp, c_cp, met_cp, n_cp = pseudo_train(
            Ps, P, y, tr_s, tr_t, va_s, te_t, m_c, args.pseudo_n,
            args.pseudo_thr, args.rounds, K)
        res["methods"]["coral_pseudo"] = pack(
            m_cp, va_cp, c_cp, met_cp, n_pseudo=n_cp)
        print("coral_pseudo", res["methods"]["coral_pseudo"]["accuracy"],
              res["methods"]["coral_pseudo"]["macro_f1"], flush=True)

        out[f"{src}->{tgt}"] = res
        print(f"done {src}->{tgt} in {time.time() - t0:.0f}s", flush=True)

    path = os.path.join(RES, "domain_adapt2.json")
    json.dump(out, open(path, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print("wrote", path, flush=True)


if __name__ == "__main__":
    main()
