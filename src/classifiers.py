# -*- coding: utf-8 -*-
"""Step 3: NumPy/SciPy classifiers (scikit-learn's native module is blocked on this host).

Implements multinomial logistic regression (L-BFGS), one-vs-rest squared-hinge linear SVM,
cosine k-NN, and a one-hidden-layer MLP trained with Adam.
"""
import numpy as np
from scipy.optimize import minimize


# ---------------- preprocessing ----------------
def l2norm(X):
    n = np.linalg.norm(X, axis=1, keepdims=True)
    return X / np.maximum(n, 1e-8)


def standardize(Xtr, Xte):
    mu = Xtr.mean(0, keepdims=True)
    sd = Xtr.std(0, keepdims=True) + 1e-8
    return (Xtr - mu) / sd, (Xte - mu) / sd


def pca_fit(X, k):
    mu = X.mean(0, keepdims=True)
    Xc = X - mu
    U, S, Vt = np.linalg.svd(Xc, full_matrices=False)
    k = min(k, Vt.shape[0])
    comp = Vt[:k]
    ev = (S[:k] ** 2) / max((S ** 2).sum(), 1e-12)
    return mu, comp, ev


def pca_apply(X, mu, comp):
    return (X - mu) @ comp.T


def class_weights(y, K):
    cnt = np.bincount(y, minlength=K).astype(np.float64)
    w = len(y) / (K * np.maximum(cnt, 1))
    return w


# ---------------- multinomial logistic regression ----------------
def fit_softmax(X, y, K, C=1.0, cw=None, maxiter=400):
    n, d = X.shape
    Y = np.zeros((n, K))
    Y[np.arange(n), y] = 1.0
    sw = np.ones(n) if cw is None else cw[y]
    sw = sw / sw.sum()

    def obj(theta):
        W = theta[:d * K].reshape(d, K)
        b = theta[d * K:]
        Z = X @ W + b
        Z -= Z.max(1, keepdims=True)
        P = np.exp(Z)
        P /= P.sum(1, keepdims=True)
        loss = -(sw * np.log(np.maximum(P[np.arange(n), y], 1e-12))).sum()
        loss += 0.5 * C * (W ** 2).sum()
        G = (P - Y) * sw[:, None]
        gW = X.T @ G + C * W
        gb = G.sum(0)
        return loss, np.concatenate([gW.ravel(), gb])

    theta0 = np.zeros(d * K + K)
    res = minimize(obj, theta0, jac=True, method="L-BFGS-B",
                   options={"maxiter": maxiter, "maxfun": maxiter * 2})
    W = res.x[:d * K].reshape(d, K)
    b = res.x[d * K:]
    return {"W": W, "b": b, "loss": float(res.fun), "nit": int(res.nit)}


def predict_proba_softmax(m, X):
    Z = X @ m["W"] + m["b"]
    Z -= Z.max(1, keepdims=True)
    P = np.exp(Z)
    return P / P.sum(1, keepdims=True)


# ---------------- one-vs-rest squared hinge SVM ----------------
def fit_svm(X, y, K, C=1.0, cw=None, maxiter=400):
    n, d = X.shape
    sw = np.ones(n) if cw is None else cw[y]
    W = np.zeros((d, K))
    b = np.zeros(K)
    for k in range(K):
        t = np.where(y == k, 1.0, -1.0)

        def obj(theta):
            w = theta[:d]
            bb = theta[d]
            f = X @ w + bb
            m = 1.0 - t * f
            act = m > 0
            loss = 0.5 * (w @ w) + C * (sw[act] * m[act] ** 2).sum()
            g = -2.0 * C * (sw[act] * m[act] * t[act])
            gw = w + X[act].T @ g
            gb = g.sum()
            return loss, np.concatenate([gw, [gb]])

        r = minimize(obj, np.zeros(d + 1), jac=True, method="L-BFGS-B",
                     options={"maxiter": maxiter})
        W[:, k] = r.x[:d]
        b[k] = r.x[d]
    return {"W": W, "b": b}


def predict_scores_svm(m, X):
    return X @ m["W"] + m["b"]


def scores_to_proba(S):
    S = S - S.max(1, keepdims=True)
    P = np.exp(S)
    return P / P.sum(1, keepdims=True)


# ---------------- cosine kNN ----------------
def fit_knn(Xtr, ytr):
    return {"X": l2norm(Xtr), "y": ytr}


def predict_knn(m, X, k=15):
    Xn = l2norm(X)
    S = Xn @ m["X"].T
    idx = np.argpartition(-S, kth=min(k, S.shape[1] - 1), axis=1)[:, :k]
    out = np.zeros((X.shape[0], int(m["y"].max()) + 1))
    for i in range(X.shape[0]):
        nb = idx[i]
        w = np.maximum(S[i, nb], 0) + 1e-6
        np.add.at(out[i], m["y"][nb], w)
    return out / out.sum(1, keepdims=True)


# ---------------- one-hidden-layer MLP ----------------
def fit_mlp(X, y, K, hidden=128, epochs=50, lr=3e-3, wd=1e-4, bs=128,
            cw=None, seed=0, verbose=False):
    rng = np.random.default_rng(seed)
    X = np.ascontiguousarray(X, dtype=np.float32)
    n, d = X.shape
    W1 = rng.normal(0, np.sqrt(2.0 / d), (d, hidden)).astype(np.float32)
    b1 = np.zeros(hidden, dtype=np.float32)
    W2 = rng.normal(0, np.sqrt(2.0 / hidden), (hidden, K)).astype(np.float32)
    b2 = np.zeros(K, dtype=np.float32)
    params = [W1, b1, W2, b2]
    ms = [np.zeros_like(p) for p in params]
    vs = [np.zeros_like(p) for p in params]
    sw = np.ones(n, dtype=np.float32) if cw is None else cw[y].astype(np.float32)
    sw = sw / sw.mean()
    step = 0
    hist = []
    for ep in range(epochs):
        perm = rng.permutation(n)
        tot = 0.0
        for i in range(0, n, bs):
            b = perm[i:i + bs]
            xb, yb, wb = X[b], y[b], sw[b]
            h = xb @ W1 + b1
            hr = np.maximum(h, 0)
            z = hr @ W2 + b2
            z -= z.max(1, keepdims=True)
            p = np.exp(z)
            p /= p.sum(1, keepdims=True)
            loss = -(wb * np.log(np.maximum(p[np.arange(len(b)), yb], 1e-12))).mean()
            tot += loss * len(b)
            g = p.copy()
            g[np.arange(len(b)), yb] -= 1
            g *= (wb / len(b))[:, None]
            gW2 = hr.T @ g + wd * W2
            gb2 = g.sum(0)
            gh = (g @ W2.T) * (h > 0)
            gW1 = xb.T @ gh + wd * W1
            gb1 = gh.sum(0)
            grads = [gW1, gb1, gW2, gb2]
            step += 1
            for j, (p_, g_) in enumerate(zip(params, grads)):
                ms[j] = 0.9 * ms[j] + 0.1 * g_
                vs[j] = 0.999 * vs[j] + 0.001 * (g_ ** 2)
                mh = ms[j] / (1 - 0.9 ** step)
                vh = vs[j] / (1 - 0.999 ** step)
                p_ -= lr * mh / (np.sqrt(vh) + 1e-8)
        hist.append(tot / n)
        if verbose and (ep + 1) % 20 == 0:
            print(f"    epoch {ep+1} loss {hist[-1]:.4f}")
    return {"W1": W1, "b1": b1, "W2": W2, "b2": b2, "loss_hist": hist}


def predict_proba_mlp(m, X):
    h = np.maximum(X @ m["W1"] + m["b1"], 0)
    z = h @ m["W2"] + m["b2"]
    z -= z.max(1, keepdims=True)
    p = np.exp(z)
    return p / p.sum(1, keepdims=True)


# ---------------- metrics ----------------
def metrics(y, pred, K, labels=None):
    labels = labels or list(range(K))
    cm = np.zeros((K, K), dtype=int)
    for t, p in zip(y, pred):
        cm[t, p] += 1
    P, R, F1, sup = [], [], [], []
    for k in range(K):
        tp = cm[k, k]
        fp = cm[:, k].sum() - tp
        fn = cm[k, :].sum() - tp
        prec = tp / (tp + fp) if tp + fp else 0.0
        rec = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
        P.append(prec); R.append(rec); F1.append(f1); sup.append(int(cm[k, :].sum()))
    acc = float((y == pred).mean())
    return {"accuracy": acc, "macro_precision": float(np.mean(P)),
            "macro_recall": float(np.mean(R)), "macro_f1": float(np.mean(F1)),
            "weighted_f1": float(np.average(F1, weights=sup)),
            "per_class": {labels[k]: {"precision": P[k], "recall": R[k], "f1": F1[k],
                                      "support": sup[k]} for k in range(K)},
            "confusion": cm.tolist()}
