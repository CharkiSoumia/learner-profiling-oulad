"""Profile models (unsupervised), soft memberships, dynamic smoothing and trajectory features."""
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans, AgglomerativeClustering
from sklearn.mixture import GaussianMixture
from sklearn.neural_network import MLPRegressor
from sklearn.metrics import silhouette_score, davies_bouldin_score, adjusted_rand_score

ALGOS = ["kmeans", "gmm", "ward", "ae_kmeans"]


def _softmax_neg(d2, tau):
    z = -d2 / tau
    z -= z.max(1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(1, keepdims=True)


class ProfileModel:
    """Fitted on normalised profile features X (n, p). Provides hard labels and soft memberships."""

    def __init__(self, algo="kmeans", k=4, seed=0, max_fit=60000):
        self.algo, self.k, self.seed, self.max_fit = algo, k, seed, max_fit

    def _sub(self, X, n):
        rng = np.random.default_rng(self.seed)
        return X if len(X) <= n else X[rng.choice(len(X), n, replace=False)]

    def fit(self, X):
        X = np.asarray(X, np.float32)
        Xs = self._sub(X, self.max_fit)
        a = self.algo
        if a == "kmeans":
            self.km = KMeans(self.k, n_init=5, random_state=self.seed).fit(Xs)
            self.cent = self.km.cluster_centers_
        elif a == "gmm":
            self.gm = GaussianMixture(self.k, covariance_type="full", n_init=2, reg_covar=1e-4, random_state=self.seed).fit(Xs)
        elif a == "ward":
            sub = self._sub(X, 6000)
            lab = AgglomerativeClustering(self.k, linkage="ward").fit_predict(sub)
            self.cent = np.stack([sub[lab == j].mean(0) for j in range(self.k)])
        elif a == "ae_kmeans":
            p = X.shape[1]
            h = max(6, p // 2); b = max(3, p // 4)
            Xa = self._sub(X, 12000)
            self.ae = MLPRegressor(hidden_layer_sizes=(h, b, h), activation="relu", max_iter=40, random_state=self.seed, early_stopping=True).fit(Xa, Xa)
            Z = self._enc(Xs)
            self.km = KMeans(self.k, n_init=5, random_state=self.seed).fit(Z)
            self.cent = self.km.cluster_centers_
        else:
            raise ValueError(a)
        # data-driven scale for the soft assignment of distance-based models
        if a != "gmm":
            Z = self._enc(Xs) if a == "ae_kmeans" else Xs
            d2 = ((Z[:, None, :] - self.cent[None]) ** 2).sum(2) if len(Z) < 20000 else \
                ((Z[:20000, None, :] - self.cent[None]) ** 2).sum(2)
            self.tau = float(np.median(d2.min(1))) + 1e-6
        return self

    def _enc(self, X):
        W, b = self.ae.coefs_, self.ae.intercepts_
        z = np.maximum(0, X @ W[0] + b[0])
        return np.maximum(0, z @ W[1] + b[1])

    def proba(self, X):
        X = np.asarray(X, np.float32)
        if self.algo == "gmm":
            return self.gm.predict_proba(X)
        Z = self._enc(X) if self.algo == "ae_kmeans" else X
        d2 = ((Z[:, None, :] - self.cent[None]) ** 2).sum(2)
        return _softmax_neg(d2, self.tau)

    def predict(self, X):
        return self.proba(X).argmax(1)

    def internal_scores(self, X, n=8000):
        Xs = self._sub(np.asarray(X, np.float32), n)
        lab = self.predict(Xs)
        if len(np.unique(lab)) < 2:
            return dict(silhouette=np.nan, dbi=np.nan, bic=np.nan)
        out = dict(silhouette=silhouette_score(Xs, lab), dbi=davies_bouldin_score(Xs, lab))
        out["bic"] = self.gm.bic(Xs) if self.algo == "gmm" else np.nan
        return out


def bootstrap_stability(algo, k, X, B=8, frac=0.5, seed=0, n_eval=6000):
    """Mean ARI between assignments of models fitted on independent half-samples, on a common evaluation set."""
    rng = np.random.default_rng(seed)
    X = np.asarray(X, np.float32)
    ev = X[rng.choice(len(X), min(n_eval, len(X)), replace=False)]
    labs = []
    for b in range(B):
        idx = rng.choice(len(X), int(frac * len(X)), replace=False)
        m = ProfileModel(algo, k, seed=seed + b + 1, max_fit=20000).fit(X[idx])
        labs.append(m.predict(ev))
    aris = [adjusted_rand_score(labs[i], labs[j]) for i in range(B) for j in range(i + 1, B)]
    return float(np.mean(aris)), float(np.std(aris))


def order_profiles(pm, X_ref, eng_cols_idx):
    """Return a permutation so that profile 0 is the least engaged (mean of engagement ranks) ... k-1 the most."""
    P = pm.proba(X_ref).argmax(1)
    score = np.array([X_ref[P == j][:, eng_cols_idx].mean() if (P == j).any() else 0.5 for j in range(pm.k)])
    return np.argsort(score)


# ---------- dynamics -----------------------------------------------------------------------------------

def to_tensor(L, P, W, N):
    """Scatter membership rows (len(L), k) of long table L into a tensor (N, W, k) with NaN where absent."""
    T = np.full((N, W, P.shape[1]), np.nan, np.float32)
    T[L["eid"].to_numpy(), L["week"].to_numpy() - 1] = P
    return T


def smooth_labels(T, delta=0.0):
    """Hysteresis: switch hard profile only if new posterior exceeds the current one by > delta."""
    N, W, k = T.shape
    lab = np.full((N, W), -1, np.int16)
    cur = np.full(N, -1)
    for w in range(W):
        P = T[:, w]
        ok = ~np.isnan(P[:, 0])
        cand = np.where(ok, np.nan_to_num(P).argmax(1), -1)
        new = ok & (cur < 0)
        cur[new] = cand[new]
        have = ok & (cur >= 0)
        idx = np.nonzero(have)[0]
        pc = P[idx, cand[idx]]; pcur = P[idx, cur[idx]]
        sw = pc - pcur > delta
        cur[idx[sw]] = cand[idx[sw]]
        lab[:, w] = np.where(ok, cur, -1)
    return lab


def flicker_rate(lab, min_week=3):
    """Mean fraction of enrolments whose hard profile changes between consecutive weeks."""
    r = []
    for w in range(min_week, lab.shape[1]):
        both = (lab[:, w] >= 0) & (lab[:, w - 1] >= 0)
        if both.sum() > 50:
            r.append((lab[both, w] != lab[both, w - 1]).mean())
    return float(np.mean(r))


def trajectory_features(L, lab, risky, k):
    """Per (eid, week) trajectory summaries computed from past labels only (causal)."""
    N, W = lab.shape
    sw = np.zeros((N, W), np.float32); dw = np.zeros((N, W), np.float32); run = np.zeros((N, W), np.float32)
    first = np.full((N, W), np.nan, np.float32)
    risk_mask = np.isin(lab, list(risky)) & (lab >= 0)
    for w in range(W):
        if w > 0:
            changed = (lab[:, w] != lab[:, w - 1]) & (lab[:, w] >= 0) & (lab[:, w - 1] >= 0)
            sw[:, w] = sw[:, w - 1] + changed
            dw[:, w] = dw[:, w - 1] + risk_mask[:, w]
            run[:, w] = np.where(risk_mask[:, w], run[:, w - 1] + 1, 0)
            first[:, w] = np.where(np.isnan(first[:, w - 1]) & risk_mask[:, w], w + 1, first[:, w - 1])
        else:
            dw[:, w] = risk_mask[:, w]; run[:, w] = risk_mask[:, w]
            first[:, w] = np.where(risk_mask[:, w], 1, np.nan)
    e, wk = L["eid"].to_numpy(), L["week"].to_numpy() - 1
    out = pd.DataFrame({"traj_switches": sw[e, wk], "traj_risk_weeks": dw[e, wk], "traj_risk_run": run[e, wk],
                        "traj_first_risk": np.nan_to_num(first[e, wk], nan=0.0)}, index=L.index)
    out["traj_lag_label"] = np.where(wk > 0, lab[e, np.maximum(wk - 1, 0)], -1)
    return out


def transition_matrix(lab, k, weeks=None):
    M = np.zeros((k, k))
    for w in range(1, lab.shape[1]):
        if weeks is not None and w not in weeks:
            continue
        both = (lab[:, w] >= 0) & (lab[:, w - 1] >= 0)
        a, b = lab[both, w - 1], lab[both, w]
        np.add.at(M, (a, b), 1)
    return M / np.maximum(M.sum(1, keepdims=True), 1)


# ---------- online HMM comparator (pure numpy: no compiler needed) --------------------------------------

class DiagGaussHMM:
    """Diagonal-Gaussian HMM trained by Baum-Welch on left-aligned, masked sequences (N, T, d).
    `filter` returns the causal (online) posterior P(state_t | x_1..t), never using future weeks."""

    def __init__(self, k, n_iter=30, seed=0, tol=1e-4, reg=1e-3):
        self.k, self.n_iter, self.seed, self.tol, self.reg = k, n_iter, seed, tol, reg

    def _logb(self, X):
        N, T, d = X.shape
        out = np.empty((N, T, self.k))
        for j in range(self.k):
            out[:, :, j] = -0.5 * ((((X - self.mu[j]) ** 2) / self.var[j]).sum(-1) + np.log(2 * np.pi * self.var[j]).sum())
        return out

    def _emis(self, X):
        lb = self._logb(X)
        mx = lb.max(2, keepdims=True)
        return np.exp(lb - mx), mx[:, :, 0]

    def _forward(self, B, M):
        N, T, k = B.shape
        tiny = 1e-300
        alpha = np.zeros((N, T, k)); c = np.ones((N, T))
        a = self.pi[None] * B[:, 0]; c0 = a.sum(1) + tiny
        alpha[:, 0] = a / c0[:, None]; c[:, 0] = c0
        for t in range(1, T):
            a = (alpha[:, t - 1] @ self.A) * B[:, t]
            ct = a.sum(1) + tiny
            a = a / ct[:, None]
            m = M[:, t]
            alpha[:, t] = np.where(m[:, None], a, alpha[:, t - 1])
            c[:, t] = np.where(m, ct, 1.0)
        return alpha, c

    def fit(self, X, M):
        from sklearn.cluster import KMeans
        k = self.k
        pooled = X[M]
        km = KMeans(k, n_init=3, random_state=self.seed).fit(pooled[np.random.default_rng(self.seed).choice(len(pooled), min(50000, len(pooled)), replace=False)])
        lab = km.predict(pooled)
        self.mu = km.cluster_centers_.copy()
        self.var = np.stack([pooled[lab == j].var(0) + self.reg if (lab == j).sum() > 2 else pooled.var(0) + self.reg for j in range(k)])
        self.A = np.full((k, k), 0.2 / max(k - 1, 1)); np.fill_diagonal(self.A, 0.8)
        self.pi = np.full(k, 1.0 / k)
        N, T, d = X.shape
        prev = -np.inf; self.ll_trace = []
        for it in range(self.n_iter):
            B, mx = self._emis(X)
            alpha, c = self._forward(B, M)
            ll = float((np.log(c) + np.where(M, mx, 0.0))[M].sum())
            self.ll_trace.append(ll / M.sum())
            beta = np.ones_like(alpha)
            for t in range(T - 2, -1, -1):
                m = M[:, t + 1]
                b = ((B[:, t + 1] * beta[:, t + 1]) @ self.A.T) / c[:, t + 1][:, None]
                beta[:, t] = np.where(m[:, None], b, 1.0)
            gamma = alpha * beta
            gamma /= gamma.sum(2, keepdims=True) + 1e-300
            gamma *= M[:, :, None]
            xi = np.zeros((k, k))
            for t in range(T - 1):
                w = (B[:, t + 1] * beta[:, t + 1]) / c[:, t + 1][:, None] * M[:, t + 1][:, None]
                xi += (alpha[:, t][:, :, None] * self.A[None] * w[:, None, :]).sum(0)
            self.pi = gamma[:, 0].sum(0) / gamma[:, 0].sum()
            self.A = xi / (xi.sum(1, keepdims=True) + 1e-300)
            g = gamma.reshape(-1, k); Xf = X.reshape(-1, d)
            den = g.sum(0) + 1e-12
            self.mu = (g.T @ Xf) / den[:, None]
            self.var = np.stack([(g[:, j:j + 1] * (Xf - self.mu[j]) ** 2).sum(0) / den[j] + self.reg for j in range(k)])
            if abs(ll - prev) / max(abs(ll), 1) < self.tol:
                break
            prev = ll
        return self

    def filter(self, X, M):
        B, _ = self._emis(X)
        alpha, _ = self._forward(B, M)
        return alpha
