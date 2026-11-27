"""Leakage-safe weekly feature construction for OULAD.

Every feature of (enrolment i, week w) uses ONLY events with day <= c = 7*w - 1.
The risk set at week w contains enrolments registered by c and not yet
unregistered at c (a student who has already withdrawn is not "at risk" any more:
including them is a frequent source of leakage in the literature).
"""
import numpy as np
import pandas as pd

MAX_WEEK = 26
GROUPS = ["social", "content", "assess", "nav", "other"]
ACT2GROUP = {
    "forumng": "social", "oucollaborate": "social", "ouelluminate": "social", "ouwiki": "social",
    "resource": "content", "oucontent": "content", "page": "content", "glossary": "content",
    "folder": "content", "htmlactivity": "content", "dualpane": "content", "repeatactivity": "content",
    "quiz": "assess", "questionnaire": "assess", "externalquiz": "assess", "dataplus": "assess",
    "homepage": "nav", "subpage": "nav", "url": "nav", "sharedsubpage": "nav",
}
KEY = ["code_module", "code_presentation", "id_student"]

# profile features, by block (used for ablation); all end up rank-normalised within cohort-week
BLOCKS = {
    "engagement": ["ema_clicks", "ema_active_days", "coverage", "social_share", "assess_share"],
    "regularity": ["gap_std", "burstiness", "max_gap", "days_since_last", "first_active_day"],
    "progression": ["submit_ratio", "mean_lateness"],
    "performance": ["attainment", "mean_score_sub", "score_delta"],
}
PROFILE_FEATS = [f for b in BLOCKS.values() for f in b]
SENSITIVE = ["gender", "disability", "age_band", "imd_band", "region", "highest_education"]


def load(data_dir):
    """Reads the 7 OULAD CSV files (memory-lean dtypes for the 10M-row studentVle table)."""
    t = {n: pd.read_csv(f"{data_dir}/{n}.csv") for n in
         ["courses", "assessments", "vle", "studentInfo", "studentRegistration", "studentAssessment"]}
    t["studentVle"] = pd.read_csv(f"{data_dir}/studentVle.csv", dtype={
        "code_module": "category", "code_presentation": "category", "id_student": "int32",
        "id_site": "int32", "date": "int16", "sum_click": "int16"})
    return t


def build_base(t, max_week=MAX_WEEK, verbose=True):
    """Returns (info, arrays) where arrays holds weekly/cumulative matrices that do not depend on alpha."""
    log = print if verbose else (lambda *a, **k: None)
    info = t["studentInfo"].drop_duplicates(KEY).merge(
        t["studentRegistration"].drop_duplicates(KEY), on=KEY, how="left").merge(
        t["courses"], on=["code_module", "code_presentation"], how="left")
    info = info.reset_index(drop=True)
    info["eid"] = np.arange(len(info))
    info["cohort"] = info.code_module + "_" + info.code_presentation
    N, W, D, G = len(info), max_week, max_week * 7, len(GROUPS)
    log(f"[features] {N} enrolments, {W} weeks")

    sv = t["studentVle"].merge(info[KEY + ["eid"]], on=KEY, how="inner")
    site_act = t["vle"].drop_duplicates("id_site").set_index("id_site")["activity_type"]
    gmap = site_act.map(lambda a: GROUPS.index(ACT2GROUP.get(a, "other")))
    sv["g"] = sv["id_site"].map(gmap).fillna(GROUPS.index("other")).astype(np.int64)
    eid = sv["eid"].to_numpy(np.int64); date = sv["date"].to_numpy(np.int64); clk = sv["sum_click"].to_numpy(np.float64)
    gg = sv["g"].to_numpy(np.int64)

    pre = np.bincount(eid[date < 0], weights=clk[date < 0], minlength=N)
    m = (date >= 0) & (date < D)
    daily_g = np.zeros(N * D * G, dtype=np.float64)
    flat = (eid[m] * D + date[m]) * G + gg[m]
    daily_g += np.bincount(flat, weights=clk[m], minlength=N * D * G)
    daily_g = daily_g.reshape(N, D, G).astype(np.float32)
    tot = daily_g.sum(2)

    # distinct resources first seen by day
    first = sv.loc[m].groupby(["eid", "id_site"], sort=False)["date"].min().reset_index()
    newsite = np.bincount(first["eid"].to_numpy(np.int64) * D + first["date"].to_numpy(np.int64), minlength=N * D).reshape(N, D)
    cov_cum = np.cumsum(newsite, 1).astype(np.float32)
    del sv, first

    # weekly increments
    wk_clicks = tot.reshape(N, W, 7).sum(2)
    wk_active = (tot > 0).reshape(N, W, 7).sum(2).astype(np.float32)
    wk_g = daily_g.reshape(N, W, 7, G).sum(2)
    cum = np.cumsum(tot, 1)
    act = tot > 0

    # running gap statistics, snapshotted at each week end
    last = np.full(N, -1); n_gap = np.zeros(N); s_gap = np.zeros(N); q_gap = np.zeros(N); mx = np.zeros(N)
    first_day = np.full(N, np.nan)
    snap = {k: np.zeros((N, W), np.float32) for k in ["n_gap", "s_gap", "q_gap", "mx", "dsl", "first_day"]}
    for d in range(D):
        a = act[:, d]
        hp = a & (last >= 0)
        if hp.any():
            gp = (d - last[hp] - 1).astype(np.float64)
            n_gap[hp] += 1; s_gap[hp] += gp; q_gap[hp] += gp ** 2; mx[hp] = np.maximum(mx[hp], gp)
        newly = a & np.isnan(first_day)
        first_day[newly] = d
        last[a] = d
        if (d + 1) % 7 == 0:
            w = (d + 1) // 7 - 1
            snap["n_gap"][:, w] = n_gap; snap["s_gap"][:, w] = s_gap; snap["q_gap"][:, w] = q_gap
            snap["mx"][:, w] = mx
            snap["dsl"][:, w] = np.where(last >= 0, d - last, d + 1)
            snap["first_day"][:, w] = np.where(np.isnan(first_day), d + 1, first_day)

    # assessments (non-exam, dated). Banked results are excluded: they are prior-attempt information.
    A = t["assessments"]
    A = A[(A.assessment_type != "Exam") & A["date"].notna()].copy()
    A["cohort"] = A.code_module + "_" + A.code_presentation
    A = A.sort_values(["cohort", "date", "id_assessment"])
    A["col"] = A.groupby("cohort").cumcount()
    Amax = int(A["col"].max()) + 1
    coh_list = sorted(info.cohort.unique()); coh_idx = {c: i for i, c in enumerate(coh_list)}
    due = np.full((len(coh_list), Amax), np.nan, np.float32); wt = np.zeros((len(coh_list), Amax), np.float32)
    for r in A.itertuples():
        due[coh_idx[r.cohort], r.col] = r.date; wt[coh_idx[r.cohort], r.col] = r.weight
    acol = A.set_index("id_assessment")[["cohort", "col"]]
    SA = t["studentAssessment"]
    SA = SA[(SA.is_banked == 0) & SA.id_assessment.isin(acol.index)].copy()
    SA["cohort"] = SA.id_assessment.map(acol["cohort"]); SA["col"] = SA.id_assessment.map(acol["col"])
    ia = A.drop_duplicates("cohort")  # for module/pres split
    cm = info.drop_duplicates("cohort").set_index("cohort")[["code_module", "code_presentation"]]
    SA = SA.merge(cm, left_on="cohort", right_index=True)
    SA = SA.merge(info[KEY + ["eid"]], on=KEY, how="inner")
    sub_date = np.full((N, Amax), np.nan, np.float32); score = np.full((N, Amax), np.nan, np.float32)
    sub_date[SA.eid.to_numpy(), SA.col.to_numpy()] = SA.date_submitted.to_numpy()
    score[SA.eid.to_numpy(), SA.col.to_numpy()] = SA.score.to_numpy()
    coh_of = info.cohort.map(coh_idx).to_numpy()
    arrays = dict(pre=pre.astype(np.float32), tot=tot, cum=cum, wk_clicks=wk_clicks, wk_active=wk_active, wk_g=wk_g,
                  cov_cum=cov_cum, snap=snap, due=due, wt=wt, sub_date=sub_date, score=score, coh_of=coh_of,
                  coh_list=coh_list, N=N, W=W, D=D)
    return info, arrays


def ema(x, alpha):
    """x: (N, W, ...) -> exponential moving average along axis 1 (x_ema(t)=a*x(t)+(1-a)*x_ema(t-1))."""
    out = np.empty_like(x, dtype=np.float32)
    out[:, 0] = x[:, 0]
    for w in range(1, x.shape[1]):
        out[:, w] = alpha * x[:, w] + (1 - alpha) * out[:, w - 1]
    return out


def assemble(info, ar, alpha=0.5, horizon=28):
    """Long table (one row per enrolment x week in the risk set) with features, flags and targets."""
    N, W, D = ar["N"], ar["W"], ar["D"]
    ec = ema(ar["wk_clicks"], alpha); ea = ema(ar["wk_active"], alpha); eg = ema(ar["wk_g"], alpha)
    sn = ar["snap"]
    due = ar["due"][ar["coh_of"]]; wt = ar["wt"][ar["coh_of"]]
    sub, sc = ar["sub_date"], ar["score"]
    cum, tot = ar["cum"], ar["tot"]
    reg = info["date_registration"].fillna(-999).to_numpy()
    unreg = info["date_unregistration"].to_numpy(np.float64)
    fr = info["final_result"].to_numpy()
    rows = []
    for w in range(1, W + 1):
        c = 7 * w - 1; wi = w - 1
        n_due_m = (due <= c) & ~np.isnan(due)
        sub_m = sub <= c
        both = n_due_m & sub_m
        n_due = n_due_m.sum(1); n_both = both.sum(1)
        with np.errstate(invalid="ignore", divide="ignore"):
            submit_ratio = np.where(n_due > 0, n_both / np.maximum(n_due, 1), np.nan)
            wsum = (wt * n_due_m).sum(1)
            attain = np.where(wsum > 0, (np.nan_to_num(sc) * wt * both).sum(1) / np.maximum(wsum, 1e-9), np.nan)
            ns = sub_m.sum(1)
            mean_sub = np.where(ns > 0, (np.nan_to_num(sc) * sub_m).sum(1) / np.maximum(ns, 1), np.nan)
            late = np.where(n_both > 0, (np.nan_to_num(sub - due) * both).sum(1) / np.maximum(n_both, 1), np.nan)
            # last submitted score vs mean of earlier ones
            sdm = np.where(sub_m, sub, -1e9)
            lastj = sdm.argmax(1)
            last_sc = sc[np.arange(N), lastj]
            tot_sc = (np.nan_to_num(sc) * sub_m).sum(1)
            delta = np.where(ns >= 2, last_sc - (tot_sc - np.nan_to_num(last_sc)) / np.maximum(ns - 1, 1), np.nan)
        ng = sn["n_gap"][:, wi]
        with np.errstate(invalid="ignore", divide="ignore"):
            mu = np.where(ng > 0, sn["s_gap"][:, wi] / np.maximum(ng, 1), 0.0)
            var = np.where(ng > 1, sn["q_gap"][:, wi] / np.maximum(ng, 1) - mu ** 2, 0.0)
            sd = np.sqrt(np.maximum(var, 0))
            burst = np.where((sd + mu) > 0, (sd - mu) / (sd + mu + 1e-9), 0.0)
        dsl = sn["dsl"][:, wi]
        maxg = np.maximum(sn["mx"][:, wi], dsl - 0)
        tg = eg[:, wi]; ttot = tg.sum(1) + 1.0
        # recent trend: last 14d vs previous 14d clicks
        wdt = max(3, min(14, (c + 1) // 2))
        rec = cum[:, c] - cum[:, c - wdt] if c - wdt >= 0 else cum[:, c]
        prv = cum[:, c - wdt] - cum[:, c - 2 * wdt] if c - 2 * wdt >= 0 else np.zeros(N)
        # risk set
        in_rs = (reg <= c) & (np.isnan(unreg) | (unreg > c))
        # targets
        wd_soon = (fr == "Withdrawn") & ~np.isnan(unreg) & (unreg > c) & (unreg <= c + horizon)
        # next-assessment shortfall
        nxt = (due > c) & (due <= c + horizon)
        has_next = nxt.any(1)
        j = np.where(nxt, due, 1e9).argmin(1)
        sd_j = sub[np.arange(N), j]; sc_j = sc[np.arange(N), j]; due_j = due[np.arange(N), j]
        short = np.where(has_next, (np.isnan(sd_j) | (sd_j > due_j + 7) | (np.nan_to_num(sc_j, nan=0) < 40)).astype(float), np.nan)
        if c + horizon < D:
            silent = ((cum[:, c + horizon] - cum[:, c]) == 0).astype(float)
        else:
            silent = np.full(N, np.nan)
        df = pd.DataFrame({
            "eid": np.arange(N), "week": w,
            "ema_clicks": np.log1p(ec[:, wi].sum(1) if ec.ndim > 2 else ec[:, wi]),
            "ema_active_days": ea[:, wi], "coverage": ar["cov_cum"][:, c],
            "social_share": tg[:, 0] / ttot, "assess_share": tg[:, 2] / ttot,
            "gap_std": sd, "burstiness": burst, "max_gap": maxg, "days_since_last": dsl, "first_active_day": sn["first_day"][:, wi],
            "submit_ratio": submit_ratio, "mean_lateness": late,
            "attainment": attain, "mean_score_sub": mean_sub, "score_delta": delta,
            # extra raw features (supervised baselines only)
            "clicks_cum": np.log1p(cum[:, c]), "active_days_cum": (tot[:, :c + 1] > 0).sum(1),
            "trend14": np.log1p(rec) - np.log1p(prv), "n_due": n_due, "n_sub": ns, "no_due": (n_due == 0).astype(np.float32),
            "prestart_clicks": np.log1p(ar["pre"]),
            "in_rs": in_rs, "y_wd": wd_soon.astype(float), "y_short": short, "y_silent": silent,
        })
        rows.append(df[in_rs])
    L = pd.concat(rows, ignore_index=True)
    # EMA of clicks must be total clicks: recompute properly (wk_clicks is already total)
    L = L.drop(columns=["in_rs"])
    static = info[["eid", "cohort", "code_module", "code_presentation", "id_student", "final_result", "date_registration",
                   "date_unregistration", "num_of_prev_attempts", "studied_credits"] + SENSITIVE]
    L = L.merge(static, on="eid", how="left")
    L["y_adv"] = L.final_result.isin(["Fail", "Withdrawn"]).astype(int)
    L["need_type"] = L.final_result.map({"Pass": 0, "Distinction": 0, "Fail": 1, "Withdrawn": 2}).astype(int)
    # cohort-relative percentile ranks (comparable across modules/presentations); NaN -> neutral 0.5
    g = L.groupby(["cohort", "week"], sort=False)
    for f in PROFILE_FEATS:
        L["r_" + f] = g[f].rank(pct=True).fillna(0.5).astype(np.float32)
    return L
