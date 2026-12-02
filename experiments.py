"""Experiments E1-E8 of the dynamic learner-profiling study. See README.md for the protocol."""
import json
import os
import time
import warnings

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import adjusted_rand_score, roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
import xgboost as xgb

import features as F
import profiling as P
import evaluation as E

warnings.filterwarnings("ignore")

CTX = ["date_registration", "num_of_prev_attempts", "studied_credits", "prestart_clicks"]
EXTRA = ["clicks_cum", "active_days_cum", "trend14", "n_due", "n_sub", "no_due"]
RANKF = ["r_" + f for f in F.PROFILE_FEATS]
RAWF = F.PROFILE_FEATS + EXTRA + CTX + RANKF
TRAJ = ["traj_switches", "traj_risk_weeks", "traj_risk_run", "traj_first_risk", "traj_lag_label"]
PW = list(range(2, 25, 2))  # weeks used to fit the profile model

C = dict(blue="#2a78d6", orange="#eb6834", aqua="#1baf7a", violet="#6250d6", yellow="#eda100",
         magenta="#e87ba4", green="#008300", red="#e34948", ink="#0b0b0b", grey="#52514e", light="#d9d8d3")
SERIES = [C["blue"], C["orange"], C["aqua"], C["violet"], C["magenta"], C["yellow"], C["green"], C["red"]]


class Cfg:
    def __init__(self, fast=False, out="results", stamp=""):
        self.fast = fast
        self.out = out
        self.stamp = stamp
        self.eval_weeks = [4, 8, 12, 16, 20] if fast else list(range(2, 25, 2))
        self.sub_weeks = [8, 16] if fast else [4, 8, 12, 16, 20]
        self.kgrid = [3, 4, 5] if fast else [3, 4, 5, 6, 7, 8]
        self.B = 60 if fast else 300
        self.stab_B = 4 if fast else 10
        self.algos = ["kmeans", "gmm"] if fast else P.ALGOS
        self.alphas = [0.3, 0.6, 1.0] if fast else [0.15, 0.3, 0.5, 0.75, 1.0]
        self.deltas = [0.0, 0.2] if fast else [0.0, 0.1, 0.25]
        self.seed = 0
        os.makedirs(f"{out}/tables", exist_ok=True)
        os.makedirs(f"{out}/figs", exist_ok=True)

    def save(self, df, name):
        df.to_csv(f"{self.out}/tables/{self.stamp}{name}.csv", index=False)
        return df


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


# ------------------------------------------------------------------ plotting helpers
def _plt():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 9, "axes.edgecolor": C["grey"], "axes.labelcolor": C["ink"], "text.color": C["ink"],
                         "xtick.color": C["grey"], "ytick.color": C["grey"], "axes.spines.top": False, "axes.spines.right": False,
                         "axes.grid": True, "grid.color": "#ececea", "grid.linewidth": 0.6, "axes.axisbelow": True,
                         "legend.frameon": False, "figure.dpi": 150, "savefig.bbox": "tight"})
    return plt


def savefig(cfg, fig, name):
    fig.tight_layout()
    fig.savefig(f"{cfg.out}/figs/{cfg.stamp}{name}.png", dpi=300)
    fig.savefig(f"{cfg.out}/figs/{cfg.stamp}{name}.pdf")
    import matplotlib.pyplot as plt
    plt.close(fig)


# ------------------------------------------------------------------ splits & folds
def temporal_masks(L):
    yr = L.code_presentation.str[:4]
    return (yr == "2013").to_numpy(), (yr == "2014").to_numpy()


def lomo_masks(L, mod):
    te = (L.code_module == mod).to_numpy()
    return ~te, te


class Fold:
    """Profile model fitted on TRAIN only; memberships and trajectories for train and test rows."""

    def __init__(self, L, tr_mask, te_mask, algo, k, norm="rank", feats=None, seed=0, delta=0.0, refit_on_test=False):
        self.algo, self.k, self.norm, self.delta = algo, k, norm, delta
        self.feats = feats or F.PROFILE_FEATS
        te_students = set(L.loc[te_mask, "id_student"])
        tr = L[tr_mask & ~L.id_student.isin(te_students).to_numpy()]  # no student in both sets
        te = L[te_mask]
        self.n_removed = int((tr_mask).sum() - len(tr))
        fit_df = tr if not refit_on_test else te
        fit_df = fit_df[fit_df.week.isin(PW)]
        self._prep_fit(fit_df)
        self.pm = P.ProfileModel(algo, k, seed=seed).fit(self._X(fit_df))
        eng = [self.feats.index(f) for f in ("ema_clicks", "ema_active_days") if f in self.feats]
        Xr = self._X(fit_df)
        self.perm = P.order_profiles(self.pm, Xr, eng if eng else [0])
        self.tr = self._attach(tr); self.te = self._attach(te)
        trw = self.tr[self.tr.week.isin(PW)]
        rate = trw.groupby("hard").y_adv.mean().reindex(range(k)).fillna(0)
        self.risky = set(rate.sort_values(ascending=False).index[:max(1, int(np.ceil(k / 3)))])
        self.mcols = [f"M{j}" for j in range(k)]
        self._traj()

    def _prep_fit(self, df):
        if self.norm == "z":
            d = df[self.feats]
            self.med = d.median().fillna(0.0)          # a feature can be entirely missing in a small cohort
            self.mu = d.fillna(self.med).mean().fillna(0.0)
            sd = d.fillna(self.med).std().fillna(1.0)
            self.sd = sd.where(sd > 1e-9, 1.0)

    def _X(self, df):
        if self.norm == "rank":
            X = df[["r_" + f for f in self.feats]].to_numpy(np.float32)
        else:
            X = ((df[self.feats].fillna(self.med) - self.mu) / self.sd).to_numpy(np.float32)
        return np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)

    def _attach(self, df):
        df = df.copy()
        M = self.pm.proba(self._X(df))[:, self.perm]
        for j in range(self.k):
            df[f"M{j}"] = M[:, j]
        df["hard"] = M.argmax(1)
        return df

    def _traj(self):
        D = pd.concat([self.tr, self.te])
        N = int(D.eid.max()) + 1
        M = D[self.mcols].to_numpy(np.float32)
        T = P.to_tensor(D, M, F.MAX_WEEK, N)
        lab = P.smooth_labels(T, self.delta)
        self.lab = lab
        tf = P.trajectory_features(D, lab, self.risky, self.k)
        D = pd.concat([D, tf], axis=1)
        D["hard_s"] = lab[D.eid.to_numpy(), D.week.to_numpy() - 1]
        n = len(self.tr)
        self.tr, self.te = D.iloc[:n].copy(), D.iloc[n:].copy()

    def sets(self):
        M, T = self.mcols, TRAJ
        return {"CTX": CTX, "PF15": RANKF, "PROF": M, "PROF_T": M + T, "RAW": RAWF,
                "RAW+PROF": RAWF + M, "RAW+PROF_T": RAWF + M + T}


XGB_P = dict(n_estimators=250, max_depth=4, learning_rate=0.05, subsample=0.8, colsample_bytree=0.8,
             min_child_weight=5, n_jobs=2, tree_method="hist", eval_metric="logloss", verbosity=0)


def make_model(kind, seed=0, xgb_params=None):
    if kind == "lr":
        return make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                             LogisticRegression(C=0.5, max_iter=1000))
    p = dict(XGB_P); p.update(xgb_params or {}); p["random_state"] = seed
    return xgb.XGBClassifier(**p)


SPECS = [("CTX", "lr"), ("PF15", "lr"), ("PROF", "lr"), ("PROF_T", "lr"), ("RAW", "lr"),
         ("RAW", "xgb"), ("RAW+PROF", "xgb"), ("RAW+PROF_T", "xgb")]


def mname(s):
    return f"{s[0]}|{s[1]}"


def run_week(fold, week, target, specs, xgb_params=None, seed=0):
    tr = fold.tr[fold.tr.week == week]; te = fold.te[fold.te.week == week]
    tr = tr[tr[target].notna()]; te = te[te[target].notna()]
    if len(tr) < 200 or len(te) < 100 or tr[target].nunique() < 2 or te[target].nunique() < 2:
        return None
    S = fold.sets(); out = {}
    for s in specs:
        cols = S[s[0]]
        m = make_model(s[1], seed, xgb_params).fit(tr[cols].to_numpy(np.float32), tr[target].astype(int))
        out[mname(s)] = m.predict_proba(te[cols].to_numpy(np.float32))[:, 1]
    return te[target].to_numpy().astype(int), out, te["id_student"].to_numpy(), te


def tune_xgb(fold, week=8, seed=0):
    """Small grouped-CV grid on TRAIN only (RAW+PROF_T features)."""
    tr = fold.tr[fold.tr.week == week]
    cols = fold.sets()["RAW+PROF_T"]
    X = tr[cols].to_numpy(np.float32); y = tr["y_adv"].to_numpy(); g = tr.id_student.to_numpy()
    best, bp = -1, {}
    for d in (3, 5):
        for n in (150, 300):
            sc = []
            for a, b in GroupKFold(3).split(X, y, g):
                m = make_model("xgb", seed, dict(max_depth=d, n_estimators=n)).fit(X[a], y[a])
                sc.append(roc_auc_score(y[b], m.predict_proba(X[b])[:, 1]))
            if np.mean(sc) > best:
                best, bp = np.mean(sc), dict(max_depth=d, n_estimators=n)
    return bp


# =================================================================== E1: profile construction
def e1_construction(L, cfg):
    log("E1 profile construction")
    trm, tem = temporal_masks(L)
    tr = L[trm & ~L.id_student.isin(set(L.loc[tem, "id_student"])).to_numpy()]
    tr = tr[tr.week.isin(PW)]
    X = tr[RANKF].to_numpy(np.float32)
    rows = []
    for algo in cfg.algos:
        for k in cfg.kgrid:
            pm = P.ProfileModel(algo, k, seed=cfg.seed).fit(X)
            sc = pm.internal_scores(X)
            ari, sd = P.bootstrap_stability(algo, k, X, B=cfg.stab_B, seed=cfg.seed)
            rows.append(dict(algo=algo, k=k, **sc, stability_ari=ari, stability_sd=sd))
            log("  ", algo, k, f"sil={sc['silhouette']:.3f} ari={ari:.3f}")
    T = cfg.save(pd.DataFrame(rows), "E1_internal_validity")
    # pre-specified rule: highest bootstrap stability among candidates with silhouette >= 0.8 x best, k >= 3
    ok = T[T.silhouette >= 0.8 * T.silhouette.max()]
    best = ok.sort_values(["stability_ari", "silhouette"], ascending=False).iloc[0]
    sel = dict(algo=best.algo, k=int(best.k))
    # figure
    plt = _plt()
    fig, ax = plt.subplots(1, 2, figsize=(7.2, 2.8))
    for i, a in enumerate(cfg.algos):
        d = T[T.algo == a]
        ax[0].plot(d.k, d.silhouette, marker="o", color=SERIES[i], label=a)
        ax[1].plot(d.k, d.stability_ari, marker="o", color=SERIES[i], label=a)
    ax[0].set_ylabel("Silhouette"); ax[1].set_ylabel("Bootstrap stability (ARI)")
    for a in ax:
        a.set_xlabel("Number of profiles k")
    h, l = ax[0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=4, fontsize=7, frameon=False, bbox_to_anchor=(0.5, 1.07))
    savefig(cfg, fig, "F4_k_selection")
    log("  selected:", sel)
    return sel, T


def e1_downstream(L, cfg, sel):
    """Same k, every algorithm: downstream utility of the profile alone (LR on memberships) at the alert budget."""
    trm, tem = temporal_masks(L)
    rows = []
    for algo in cfg.algos:
        f = Fold(L, trm, tem, algo, sel["k"], seed=cfg.seed)
        for w in cfg.sub_weeks:
            r = run_week(f, w, "y_adv", [("PROF", "lr")])
            if r is None:
                continue
            y, sc, g, _ = r
            pt, dr = E.paired_bootstrap(y, sc, g, ("ap", "p@20"), B=cfg.B // 2, seed=cfg.seed)
            for m in ("ap", "p@20"):
                lo, hi = E.ci(dr[("PROF|lr", m)])
                rows.append(dict(algo=algo, week=w, metric=m, est=pt[("PROF|lr", m)], lo=lo, hi=hi))
    return cfg.save(pd.DataFrame(rows), "E1b_algorithm_downstream")


def profile_table(L, cfg, fold):
    """T6: profile characterisation on the test cohort at two weeks."""
    rows = []
    for w in (8, 16):
        d = fold.te[fold.te.week == w]
        for j in range(fold.k):
            s = d[d.hard == j]
            r = dict(week=w, profile=j, n=len(s), share=len(s) / max(len(d), 1),
                     adverse=s.y_adv.mean(), withdrawn=(s.need_type == 2).mean(), fail=(s.need_type == 1).mean(),
                     risky=int(j in fold.risky))
            for f in F.PROFILE_FEATS:
                r[f] = s[f].median()
            rows.append(r)
    return cfg.save(pd.DataFrame(rows), "T6_profile_characterisation")


# =================================================================== E2: validity under distribution shift
def e2_shift(L, cfg, sel):
    log("E2 shift validity")
    rows = []
    folds = [("temporal 2013->2014",) + temporal_masks(L)]
    for m in sorted(L.code_module.unique()):
        folds.append((f"LOMO {m}",) + lomo_masks(L, m))
    for name, trm, tem in folds:
        if tem.sum() < 500 or trm.sum() < 500:
            continue
        for norm in ("rank", "z"):
            f = Fold(L, trm, tem, sel["algo"], sel["k"], norm=norm, seed=cfg.seed)
            ref = Fold(L, trm, tem, sel["algo"], sel["k"], norm=norm, seed=cfg.seed + 1, refit_on_test=True)
            for w in (8, 16):
                dtr = f.tr[f.tr.week == w]; dte = f.te[f.te.week == w]
                dref = ref.te[ref.te.week == w]
                if len(dte) < 100:
                    continue
                v_tr, _ = E.cramers_v(dtr.hard, dtr.y_adv)
                v_te, _ = E.cramers_v(dte.hard, dte.y_adv)
                v_ref, _ = E.cramers_v(dref.hard, dref.y_adv)
                ari = adjusted_rand_score(dte.hard.to_numpy(), dref.set_index("eid").loc[dte.eid, "hard"].to_numpy())
                # centroid shift (matched by Hungarian) in rank/z space, mean euclid distance
                a = f.pm.cent if hasattr(f.pm, "cent") else f.pm.gm.means_
                b = ref.pm.cent if hasattr(ref.pm, "cent") else ref.pm.gm.means_
                if a.shape == b.shape:
                    D = ((a[:, None] - b[None]) ** 2).sum(2) ** 0.5
                    r_, c_ = linear_sum_assignment(D); shift = float(D[r_, c_].mean())
                else:
                    shift = np.nan
                rows.append(dict(fold=name, norm=norm, week=w, ari_transfer_vs_refit=ari, V_train=v_tr, V_test_transferred=v_te,
                                 V_test_refit=v_ref, retention=v_te / v_tr if v_tr else np.nan, centroid_shift=shift,
                                 n_test=len(dte)))
        log("  ", name)
    T = cfg.save(pd.DataFrame(rows), "E2_shift_validity")
    # figure: ARI and retention, rank vs z-score, over LOMO folds + temporal
    plt = _plt()
    fig, ax = plt.subplots(1, 2, figsize=(7.2, 2.9))
    d = T[T.week == 8]
    for i, nm in enumerate(["rank", "z"]):
        s = d[d.norm == nm]
        x = np.arange(len(s)) + (i - 0.5) * 0.38
        ax[0].bar(x, s.ari_transfer_vs_refit, width=0.36, color=SERIES[i], label="cohort rank" if nm == "rank" else "global z-score")
        ax[1].bar(x, s.retention, width=0.36, color=SERIES[i])
    labs = list(d[d.norm == "rank"].fold)
    for a_ in ax:
        a_.set_xticks(np.arange(len(labs))); a_.set_xticklabels([l.replace("temporal 2013->2014", "temporal").replace("LOMO ", "") for l in labs], rotation=45, ha="right")
    ax[0].set_ylabel("ARI (transferred vs refit)"); ax[1].set_ylabel("V retention (test / train)")
    ax[1].axhline(1, color=C["grey"], lw=0.8, ls=":")
    ax[0].set_ylim(0, 1.12); ax[1].set_ylim(0, 1.45)
    ax[0].legend(fontsize=7, loc="upper center", ncol=2, frameon=False)
    savefig(cfg, fig, "F9_shift_validity")
    return T


# =================================================================== E3: incremental value under an alert budget
CONTRASTS = [("RAW+PROF|xgb", "RAW|xgb"), ("RAW+PROF_T|xgb", "RAW|xgb"), ("RAW+PROF_T|xgb", "RAW+PROF|xgb"),
             ("PROF_T|lr", "PROF|lr"), ("PROF|lr", "PF15|lr"), ("PROF|lr", "CTX|lr"), ("RAW|xgb", "RAW|lr")]


def e3_incremental(L, cfg, sel, fold):
    log("E3 incremental value")
    bp = tune_xgb(fold, seed=cfg.seed); log("  tuned xgb", bp)
    rows, crow, cal, preds = [], [], [], {}
    for target, weeks in (("y_adv", cfg.eval_weeks), ("y_wd", cfg.sub_weeks), ("y_short", cfg.sub_weeks)):
        for w in weeks:
            r = run_week(fold, w, target, SPECS, xgb_params=bp, seed=cfg.seed)
            if r is None:
                continue
            y, sc, g, te = r
            if target == "y_adv":
                preds[w] = (te.index.to_numpy(), sc)
            pt, dr = E.paired_bootstrap(y, sc, g, B=cfg.B, seed=cfg.seed)
            for (n, m), v in pt.items():
                lo, hi = E.ci(dr[(n, m)])
                rows.append(dict(target=target, week=w, model=n, metric=m, est=v, lo=lo, hi=hi, prevalence=y.mean(), n=len(y)))
            for n, s in sc.items():
                cal.append(dict(target=target, week=w, model=n, brier=float(np.mean((s - y) ** 2)), ece=E.ece(y, s)))
            for a, b in CONTRASTS:
                for m in ("ap", "p@20", "auc"):
                    d, lo, hi, p = E.diff_ci(dr[(a, m)], dr[(b, m)])
                    crow.append(dict(target=target, week=w, a=a, b=b, metric=m, diff=d, lo=lo, hi=hi, p_raw=p))
            if target == "y_adv" and w == 8:  # profile retention ratio with CI (ratio of paired draws)
                ra = dr[("PROF|lr", "ap")] / dr[("RAW|xgb", "ap")]
                crow.append(dict(target=target, week=w, a="PROF|lr", b="RAW|xgb", metric="retention_AP_ratio",
                                 diff=float(np.nanmean(ra)), lo=float(np.nanpercentile(ra, 2.5)), hi=float(np.nanpercentile(ra, 97.5)), p_raw=np.nan))
                thr = np.linspace(0.05, 0.6, 24)
                nb = {n: E.net_benefit(y, s, thr) for n, s in sc.items() if n in ("RAW|xgb", "RAW+PROF_T|xgb", "PROF|lr", "CTX|lr")}
                nb["treat all"] = y.mean() - (1 - y.mean()) * thr / (1 - thr)
                pd.DataFrame(dict(threshold=thr, **nb)).to_csv(f"{cfg.out}/tables/{cfg.stamp}E3_net_benefit_w8.csv", index=False)
        log("  done", target)
    R = cfg.save(pd.DataFrame(rows), "E3_performance")
    Cx = pd.DataFrame(crow)
    Cx["p_holm"] = np.nan
    for _, ix in Cx[Cx.p_raw.notna()].groupby(["target", "metric"]).groups.items():  # Holm within each (target, metric) family
        Cx.loc[ix, "p_holm"] = E.holm(Cx.loc[ix, "p_raw"].to_numpy())
    cfg.save(Cx, "E3_contrasts")
    cfg.save(pd.DataFrame(cal), "E3_calibration")
    # figure F8: early-detection curves (precision@20% by week)
    plt = _plt()
    fig, ax = plt.subplots(1, 2, figsize=(7.4, 2.9))
    show = [("CTX|lr", "context only", C["light"]), ("PROF|lr", "profile (k dims)", C["orange"]),
            ("RAW|xgb", "raw features", C["blue"]), ("RAW+PROF_T|xgb", "raw + profile + trajectory", C["violet"])]
    for j, m in enumerate(("p@20", "ap")):
        d = R[(R.target == "y_adv") & (R.metric == m)]
        for n, lab, col in show:
            s = d[d.model == n].sort_values("week")
            ax[j].plot(s.week, s.est, color=col, marker="o", ms=3, label=lab)
            ax[j].fill_between(s.week, s.lo, s.hi, color=col, alpha=0.15, lw=0)
        ax[j].set_xlabel("Week of the course"); ax[j].set_ylabel("Precision @ 20% alerts" if m == "p@20" else "Average precision")
    ax[0].legend(fontsize=7)
    savefig(cfg, fig, "F8_early_detection")
    nbp = f"{cfg.out}/tables/{cfg.stamp}E3_net_benefit_w8.csv"
    if os.path.exists(nbp):
        nb = pd.read_csv(nbp)
        fig, a_ = plt.subplots(figsize=(3.8, 2.8))
        cols = {"RAW|xgb": C["blue"], "RAW+PROF_T|xgb": C["violet"], "PROF|lr": C["orange"], "CTX|lr": C["light"], "treat all": C["grey"]}
        for n, col in cols.items():
            if n in nb:
                a_.plot(nb.threshold, nb[n], color=col, label=n.replace("|", " "), ls=":" if n == "treat all" else "-")
        a_.axhline(0, color=C["ink"], lw=0.6); a_.set_ylim(-0.05, None)
        a_.set_xlabel("Decision threshold"); a_.set_ylabel("Net benefit (week 8)"); a_.legend(fontsize=6)
        savefig(cfg, fig, "F10_net_benefit")
    return bp, preds, R, Cx


# =================================================================== E4: stability-reactivity trade-off
def e4_stability_reactivity(info, ar, L0, cfg, sel):
    log("E4 stability-reactivity")
    rows = []
    draws_all = {}
    for alpha in cfg.alphas:
        La = F.assemble(info, ar, alpha) if alpha != 0.5 else L0
        trm, tem = temporal_masks(La)
        for delta in cfg.deltas:
            f = Fold(La, trm, tem, sel["algo"], sel["k"], seed=cfg.seed, delta=delta)
            flick = P.flicker_rate(f.lab[:, :24])
            # reactivity: LR on smoothed one-hot profile + trajectory, alert budget 20%
            S = []
            alerts = {}
            wk_draws = []
            for w in cfg.eval_weeks:
                tr = f.tr[f.tr.week == w]; te = f.te[f.te.week == w]
                if len(tr) < 200 or te.y_adv.nunique() < 2:
                    continue
                oh = lambda d: np.eye(f.k)[np.clip(d.hard_s.to_numpy().astype(int), 0, f.k - 1)]
                Xtr = np.hstack([oh(tr), tr[TRAJ].to_numpy()]); Xte = np.hstack([oh(te), te[TRAJ].to_numpy()])
                m = make_model("lr").fit(Xtr, tr.y_adv)
                s = m.predict_proba(Xte)[:, 1]
                yv = te.y_adv.to_numpy()
                S.append(E.precision_at(yv, s, 0.2))
                alerts[w] = (te, E.topk_mask(s, 0.2))
                rg = np.random.default_rng(1000 + w)  # same seed per week for every config -> paired resamples
                wk_draws.append([E.precision_at(yv[ix], s[ix], 0.2) for ix in
                                 (E.cluster_indices(te.id_student.to_numpy(), rg) for _ in range(max(60, cfg.B // 3)))])
            lead = lead_times(alerts, boot=cfg.B, seed=cfg.seed)
            md = np.mean(np.array(wk_draws), axis=0)  # mean over weeks, per bootstrap draw
            draws_all[(alpha, delta)] = md
            rows.append(dict(alpha=alpha, delta=delta, flicker=flick, p20_mean=float(np.mean(S)),
                             p20_lo=float(np.percentile(md, 2.5)), p20_hi=float(np.percentile(md, 97.5)), **lead))
            log(f"   a={alpha} d={delta} flicker={flick:.3f} p20={np.mean(S):.3f}")
    T = pd.DataFrame(rows)
    ref = (max(cfg.alphas), min(cfg.deltas))  # most reactive, no hysteresis = reference
    T["p20_diff_vs_ref"] = [float(np.mean(draws_all[(r.alpha, r.delta)] - draws_all[ref])) for r in T.itertuples()]
    T["p20_diff_lo"] = [float(np.percentile(draws_all[(r.alpha, r.delta)] - draws_all[ref], 2.5)) for r in T.itertuples()]
    T["p20_diff_hi"] = [float(np.percentile(draws_all[(r.alpha, r.delta)] - draws_all[ref], 97.5)) for r in T.itertuples()]
    cfg.save(T, "E4_stability_reactivity")
    plt = _plt()
    fig, ax = plt.subplots(1, 2, figsize=(7.2, 2.9))
    for i, d in enumerate(sorted(T.delta.unique())):
        s = T[T.delta == d].sort_values("alpha")
        ax[0].plot(s.flicker, s.p20_mean, marker="o", color=SERIES[i], label=f"hysteresis {d}")
        ax[1].plot(s.flicker, s.lead_share_14d, marker="o", color=SERIES[i])
        for _, r in s.iterrows():
            ax[0].annotate(f"{r.alpha:g}", (r.flicker, r.p20_mean), fontsize=6, xytext=(2, 3), textcoords="offset points", color=C["grey"])
    ax[0].set_xlabel("Profile flicker rate (weekly label changes)"); ax[0].set_ylabel("Mean precision @ 20% alerts")
    ax[1].set_xlabel("Profile flicker rate"); ax[1].set_ylabel("Withdrawals alerted >= 14 d ahead")
    ax[0].legend(fontsize=7)
    savefig(cfg, fig, "F11_stability_reactivity")
    return T


def lead_times(alerts, horizon=14, boot=0, seed=0):
    """alerts: week -> (test frame, alert mask). Lead time (days) between the first alert and unregistration,
    for enrolments that later unregistered. boot>0 adds student-level bootstrap CIs."""
    first, unreg, sid = {}, {}, {}
    for w in sorted(alerts):
        te, mask = alerts[w]
        c = 7 * w - 1
        d = te[mask]
        for eid in d.eid.to_numpy():
            if eid not in first:
                first[eid] = c
        wd = te[(te.need_type == 2) & te.date_unregistration.notna()]
        for eid, u, s_ in zip(wd.eid.to_numpy(), wd.date_unregistration.to_numpy(), wd.id_student.to_numpy()):
            unreg[eid] = u; sid[eid] = s_
    nan = dict(lead_share_any=np.nan, lead_share_14d=np.nan, lead_median_days=np.nan)
    if not unreg:
        return nan
    eids = list(unreg)
    leads = np.array([unreg[e] - first[e] if e in first and first[e] < unreg[e] else np.nan for e in eids])
    stu = np.array([sid[e] for e in eids])
    ok = ~np.isnan(leads)
    out = dict(lead_share_any=float(ok.mean()), lead_share_14d=float((leads >= horizon).mean()),
               lead_median_days=float(np.nanmedian(leads)) if ok.any() else np.nan, n_withdrawals=len(eids))
    if boot:
        rng = np.random.default_rng(seed); sh = []
        for _ in range(boot):
            ix = E.cluster_indices(stu, rng)
            sh.append((leads[ix] >= horizon).mean())
        out["lead_share_14d_lo"], out["lead_share_14d_hi"] = E.ci(np.array(sh))
    return out


# =================================================================== E5: trajectory, Markov dynamics, HMM comparator, lead time
def e5_dynamics(L, cfg, sel, fold, bp, preds):
    log("E5 dynamics")
    out = {}
    # transition matrix on test cohort, weeks 5..20
    Mt = P.transition_matrix(fold.lab, fold.k, weeks=set(range(4, 20)))
    pd.DataFrame(Mt, columns=[f"to_{j}" for j in range(fold.k)]).assign(**{"from": range(fold.k)}).to_csv(
        f"{cfg.out}/tables/{cfg.stamp}E5_transition_matrix.csv", index=False)
    # expected hitting time to a risky profile from each non-risky profile (weeks)
    risky = sorted(fold.risky); non = [j for j in range(fold.k) if j not in risky]
    if non:
        Q = Mt[np.ix_(non, non)]
        try:
            h = np.linalg.solve(np.eye(len(non)) - Q, np.ones(len(non)))
        except np.linalg.LinAlgError:
            h = np.full(len(non), np.nan)
        pd.DataFrame(dict(profile=non, expected_weeks_to_risky=h)).to_csv(f"{cfg.out}/tables/{cfg.stamp}E5_hitting_time.csv", index=False)
    # lead time of competing alert systems (20% budget)
    rows = []
    for name in ("CTX|lr", "PROF|lr", "PROF_T|lr", "RAW|xgb", "RAW+PROF_T|xgb"):
        al = {}
        for w, (ix, sc) in preds.items():
            te = fold.te.loc[ix]
            al[w] = (te, E.topk_mask(sc[name], 0.2))
        ld = lead_times(al, boot=cfg.B, seed=cfg.seed)
        # student-level bootstrap CI for the 14-day share
        wd = fold.te[(fold.te.need_type == 2) & fold.te.date_unregistration.notna()]
        rows.append(dict(model=name, **ld))
    cfg.save(pd.DataFrame(rows), "E5_lead_time")
    # online HMM comparator (filtered, causal): Gaussian HMM on weekly rank features
    try:
        rows2 = hmm_comparator(L, cfg, sel, fold, bp)
        cfg.save(pd.DataFrame(rows2), "E5_hmm_comparator")
    except Exception as e:  # keep the pipeline running; report in log
        import traceback; traceback.print_exc()
        log("  HMM comparator FAILED (rest of the pipeline continues):", repr(e))
    # figure: transition heatmap
    plt = _plt()
    fig, ax = plt.subplots(figsize=(3.6, 3.0))
    im = ax.imshow(Mt, cmap="Blues", vmin=0, vmax=1)
    for i in range(fold.k):
        for j in range(fold.k):
            ax.text(j, i, f"{Mt[i, j]:.2f}", ha="center", va="center", fontsize=6, color="white" if Mt[i, j] > 0.55 else C["ink"])
    ax.set_xlabel("Profile at week t+1"); ax.set_ylabel("Profile at week t")
    ax.set_xticks(range(fold.k)); ax.set_yticks(range(fold.k)); ax.grid(False)
    savefig(cfg, fig, "F7_transitions")
    return out


def _pack(df, cols, max_week=24):
    """Left-aligned (N, T, d) tensor + mask from a long table; returns row -> (n, t) maps."""
    d = df[df.week <= max_week].sort_values(["eid", "week"])
    n = pd.factorize(d.eid)[0]
    t = d.groupby("eid", sort=False).cumcount().to_numpy()
    X = np.zeros((n.max() + 1, t.max() + 1, len(cols)), np.float64); M = np.zeros(X.shape[:2], bool)
    X[n, t] = d[cols].to_numpy(np.float64); M[n, t] = True
    return d, X, M, n, t


def hmm_comparator(L, cfg, sel, fold, bp):
    """Online (filtered, causal) Gaussian-HMM state posterior as an alternative to the clustering profile."""
    k = sel["k"]
    dtr, Xtr, Mtr, ntr, ttr = _pack(fold.tr, RANKF)
    h = P.DiagGaussHMM(k, n_iter=15 if cfg.fast else 40, seed=cfg.seed).fit(Xtr, Mtr)
    Htr = pd.DataFrame(h.filter(Xtr, Mtr)[ntr, ttr], index=dtr.index, columns=[f"H{j}" for j in range(k)])
    dte, Xte, Mte, nte, tte = _pack(fold.te, RANKF)
    Hte = pd.DataFrame(h.filter(Xte, Mte)[nte, tte], index=dte.index, columns=[f"H{j}" for j in range(k)])
    pd.DataFrame(dict(state=range(k), self_transition=np.diag(h.A), loglik_per_obs=h.ll_trace[-1])).to_csv(
        f"{cfg.out}/tables/{cfg.stamp}E5_hmm_fit.csv", index=False)
    rows = []
    for w in cfg.sub_weeks:
        tr_w = dtr[dtr.week == w]; te_w = dte[dte.week == w]
        y, yt = tr_w.y_adv.to_numpy(), te_w.y_adv.to_numpy()
        if len(np.unique(yt)) < 2 or len(np.unique(y)) < 2:
            continue
        S = fold.sets(); res = {}
        for nm, a_, b_ in (("HMM_filtered|lr", Htr.loc[tr_w.index].to_numpy(), Hte.loc[te_w.index].to_numpy()),
                           ("PROF_T|lr", tr_w[S["PROF_T"]].to_numpy(), te_w[S["PROF_T"]].to_numpy()),
                           ("PROF|lr", tr_w[fold.mcols].to_numpy(), te_w[fold.mcols].to_numpy())):
            res[nm] = make_model("lr").fit(a_, y).predict_proba(b_)[:, 1]
        pt, dr = E.paired_bootstrap(yt, res, te_w.id_student.to_numpy(), ("ap", "p@20"), B=cfg.B, seed=cfg.seed)
        for (n_, mt), v in pt.items():
            lo, hi = E.ci(dr[(n_, mt)])
            rows.append(dict(week=w, model=n_, metric=mt, est=v, lo=lo, hi=hi))
    return rows


# =================================================================== E6: need typing
def e6_need_typing(L, cfg, sel, fold):
    log("E6 need typing")
    rows, rows2 = [], []
    for w in cfg.sub_weeks:
        d = fold.te[fold.te.week == w]
        for need, col in (("adverse", "y_adv"), ("withdrawal<=28d", "y_wd"), ("assessment shortfall", "y_short"), ("silent 28d", "y_silent")):
            dd = d[d[col].notna()]
            v, p = E.cramers_v(dd.hard, dd[col])
            rows.append(dict(week=w, need=need, cramers_v=v, p=p, n=len(dd)))
        # profile x need-type composition
        ct = pd.crosstab(d.hard, d.need_type, normalize="index")
        for j in ct.index:
            rows2.append(dict(week=w, profile=j, n=int((d.hard == j).sum()), pass_or_distinction=ct.loc[j].get(0, 0), fail=ct.loc[j].get(1, 0),
                              withdrawn=ct.loc[j].get(2, 0)))
    cfg.save(pd.DataFrame(rows), "E6_profile_need_association")
    cfg.save(pd.DataFrame(rows2), "E6_profile_need_composition")
    # among adverse outcomes: can the profile tell WHICH need (fail vs withdraw)? => which intervention
    rows3 = []
    for w in cfg.sub_weeks:
        tr = fold.tr[(fold.tr.week == w) & (fold.tr.y_adv == 1)]; te = fold.te[(fold.te.week == w) & (fold.te.y_adv == 1)]
        if len(tr) < 100 or te.need_type.nunique() < 2:
            continue
        ytr = (tr.need_type == 2).astype(int); yte = (te.need_type == 2).astype(int).to_numpy()
        S = fold.sets(); sc = {}
        for nm in ("CTX", "PROF", "PROF_T", "RAW"):
            sc[nm] = make_model("lr").fit(tr[S[nm]].to_numpy(), ytr).predict_proba(te[S[nm]].to_numpy())[:, 1]
        pt, dr = E.paired_bootstrap(yte, sc, te.id_student.to_numpy(), ("auc",), B=cfg.B, seed=cfg.seed)
        for (n, m), v in pt.items():
            lo, hi = E.ci(dr[(n, m)]); rows3.append(dict(week=w, model=n, task="withdraw vs fail | adverse", auc=v, lo=lo, hi=hi, n=len(yte)))
    cfg.save(pd.DataFrame(rows3), "E6_need_type_discrimination")
    # figure F6: need composition per profile at week 8
    plt = _plt()
    c2 = pd.DataFrame(rows2)
    w = 8 if 8 in cfg.sub_weeks else cfg.sub_weeks[0]
    s = c2[c2.week == w].sort_values("profile")
    fig, ax = plt.subplots(figsize=(4.6, 2.9))
    x = np.arange(len(s)); bot = np.zeros(len(s))
    for nm, col in (("pass_or_distinction", C["aqua"]), ("fail", C["orange"]), ("withdrawn", C["violet"])):
        ax.bar(x, s[nm], bottom=bot, color=col, width=0.7, label=nm.replace("_", " "), edgecolor="white", linewidth=1)
        bot += s[nm].to_numpy()
    ax.set_xticks(x); ax.set_xticklabels([f"P{j}\n(n={n})" for j, n in zip(s.profile, s.n)], fontsize=7)
    ax.set_ylabel(f"Final outcome share (week {w})"); ax.legend(fontsize=7, ncol=3, loc="upper center", bbox_to_anchor=(0.5, 1.15))
    savefig(cfg, fig, "F6_need_by_profile")
    # figure F5: profile characterisation (median rank of each feature block per profile)
    d = fold.te[fold.te.week == w]
    fig, ax = plt.subplots(figsize=(6.0, 2.9))
    blocks = list(F.BLOCKS)
    for j in range(fold.k):
        s_ = d[d.hard == j]
        vals = [s_[["r_" + f for f in F.BLOCKS[b]]].mean().mean() for b in blocks]
        ax.plot(blocks, vals, marker="o", color=SERIES[j % 8], label=f"P{j} (n={len(s_)})")
    ax.set_ylabel("Mean cohort-relative rank"); ax.set_ylim(0, 1); ax.legend(fontsize=6, ncol=2)
    savefig(cfg, fig, "F5_profiles")


# =================================================================== E7: fairness and proxy audit
def e7_fairness(L, cfg, sel, fold, bp):
    log("E7 fairness")
    rows, prox = [], []
    te_all = fold.te
    for w in cfg.sub_weeks[:3] if not cfg.fast else cfg.sub_weeks:
        r = run_week(fold, w, "y_adv", [("RAW+PROF_T", "xgb")], xgb_params=bp, seed=cfg.seed)
        if r is None:
            continue
        y, sc, g, te = r
        s = sc["RAW+PROF_T|xgb"]; flag = E.topk_mask(s, 0.2)
        te = te.copy(); te["flag"] = flag; te["y"] = y
        te["age2"] = np.where(te.age_band == "0-35", "0-35", "35+")
        im = te.imd_band.astype(str)
        te["imd3"] = np.where(im.isin(["0-10%", "10-20", "20-30%"]), "IMD low", np.where(im.isin(["70-80%", "80-90%", "90-100%"]), "IMD high", "IMD mid"))
        for attr in ("gender", "disability", "age2", "imd3"):
            for val, d in te.groupby(attr):
                if len(d) < 50:
                    continue
                rows.append(dict(week=w, attribute=attr, group=val, n=len(d), alert_rate=d.flag.mean(),
                                 tpr=d.flag[d.y == 1].mean() if (d.y == 1).any() else np.nan,
                                 fpr=d.flag[d.y == 0].mean() if (d.y == 0).any() else np.nan,
                                 ppv=d.y[d.flag].mean() if d.flag.any() else np.nan, base_rate=d.y.mean()))
        # bootstrap CI for the max-min TPR gap per attribute
        rng = np.random.default_rng(cfg.seed)
        for attr in ("gender", "disability", "age2", "imd3"):
            gaps = []
            for _ in range(cfg.B):
                ix = E.cluster_indices(te.id_student.to_numpy(), rng)
                b = te.iloc[ix]
                t = b[b.y == 1].groupby(attr).flag.mean()
                gaps.append(t.max() - t.min() if len(t) > 1 else np.nan)
            lo, hi = E.ci(np.array(gaps))
            rows.append(dict(week=w, attribute=attr, group="__TPR_gap__", n=len(te), alert_rate=np.nan, tpr=float(np.nanmean(gaps)), fpr=lo, ppv=hi, base_rate=np.nan))
        # proxy audit: can the profile memberships predict a sensitive attribute? (AUC, trained on train, tested on test)
        trw = fold.tr[fold.tr.week == w]; tew = fold.te[fold.te.week == w]
        for attr, pos in (("gender", "F"), ("disability", "Y")):
            ytr = (trw[attr] == pos).astype(int); yte = (tew[attr] == pos).astype(int)
            if yte.nunique() < 2 or ytr.nunique() < 2:
                continue
            for nm, cols in (("PROF", fold.mcols), ("PF15", RANKF)):
                m = make_model("lr").fit(trw[cols].to_numpy(), ytr)
                prox.append(dict(week=w, attribute=attr, features=nm, auc=roc_auc_score(yte, m.predict_proba(tew[cols].to_numpy())[:, 1])))
    cfg.save(pd.DataFrame(rows), "E7_fairness_audit")
    cfg.save(pd.DataFrame(prox), "E7_proxy_audit")
    plt = _plt()
    d = pd.DataFrame(rows)
    d = d[(d.group != "__TPR_gap__")]
    if len(d):
        w = d.week.max()
        d = d[d.week == w]
        fig, ax = plt.subplots(figsize=(4.8, 2.9))
        lab = [f"{a}: {g}" for a, g in zip(d.attribute, d.group)]
        y = np.arange(len(d))
        ax.scatter(d.tpr, y, color=C["blue"], s=14, label="recall (TPR)", zorder=3)
        ax.scatter(d.fpr, y, color=C["orange"], s=14, label="false-alarm rate", zorder=3)
        ax.set_yticks(y); ax.set_yticklabels(lab, fontsize=6); ax.set_xlabel(f"Rate at 20% alert budget (week {w})")
        ax.legend(fontsize=7); ax.invert_yaxis()
        savefig(cfg, fig, "F12_fairness")


# =================================================================== E8: ablations and sensitivity
def e8_ablation(L, cfg, sel):
    log("E8 ablation / sensitivity")
    trm, tem = temporal_masks(L)
    rows = []

    def score(f, tag, **meta):
        for w in cfg.sub_weeks[:3] if not cfg.fast else cfg.sub_weeks:
            r = run_week(f, w, "y_adv", [("PROF", "lr"), ("PROF_T", "lr")], seed=cfg.seed)
            if r is None:
                continue
            y, sc, g, _ = r
            pt, dr = E.paired_bootstrap(y, sc, g, ("ap", "p@20"), B=max(40, cfg.B // 3), seed=cfg.seed)
            for (n, m), v in pt.items():
                lo, hi = E.ci(dr[(n, m)])
                rows.append(dict(variant=tag, week=w, model=n, metric=m, est=v, lo=lo, hi=hi, **meta))
    score(Fold(L, trm, tem, sel["algo"], sel["k"], seed=cfg.seed), "full")
    for b, fs in F.BLOCKS.items():
        feats = [f for f in F.PROFILE_FEATS if f not in fs]
        score(Fold(L, trm, tem, sel["algo"], sel["k"], feats=feats, seed=cfg.seed), f"minus_{b}", kind="block")
    for k in cfg.kgrid:
        score(Fold(L, trm, tem, sel["algo"], k, seed=cfg.seed), f"k={k}", kind="k")
    for s in range(1, 3):
        score(Fold(L, trm, tem, sel["algo"], sel["k"], seed=cfg.seed + s), f"seed={cfg.seed + s}", kind="seed")
    return cfg.save(pd.DataFrame(rows), "E8_ablation_sensitivity")


# =================================================================== E3b: predictive transfer across modules
def e3b_lomo(L, cfg, sel, bp):
    """Does the profile keep its predictive value on a module never seen in training?"""
    log("E3b leave-one-module-out predictive transfer")
    rows = []
    specs = [("CTX", "lr"), ("PF15", "lr"), ("PROF", "lr"), ("RAW", "xgb")]
    for m in sorted(L.code_module.unique()):
        trm, tem = lomo_masks(L, m)
        if tem.sum() < 500 or trm.sum() < 500:
            continue
        f = Fold(L, trm, tem, sel["algo"], sel["k"], seed=cfg.seed)
        for w in cfg.sub_weeks:
            r = run_week(f, w, "y_adv", specs, xgb_params=bp, seed=cfg.seed)
            if r is None:
                continue
            y, sc, g, _ = r
            pt, dr = E.paired_bootstrap(y, sc, g, ("ap", "p@20"), B=max(60, cfg.B // 3), seed=cfg.seed)
            ratio = dr[("PROF|lr", "ap")] / dr[("RAW|xgb", "ap")]
            for (n_, mt), v in pt.items():
                lo, hi = E.ci(dr[(n_, mt)])
                rows.append(dict(held_out_module=m, week=w, model=n_, metric=mt, est=v, lo=lo, hi=hi, prevalence=y.mean(), n=len(y),
                                 retention_ap=float(pt[("PROF|lr", "ap")] / pt[("RAW|xgb", "ap")]),
                                 retention_lo=float(np.nanpercentile(ratio, 2.5)), retention_hi=float(np.nanpercentile(ratio, 97.5))))
        log("  held out", m)
    T = cfg.save(pd.DataFrame(rows), "E3b_lomo_transfer")
    return T
