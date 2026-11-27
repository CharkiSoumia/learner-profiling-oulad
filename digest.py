"""Compact text digest of all results: ONE file to copy-paste into the conversation.

    python digest.py results            (also called automatically at the end of run_all.py)
"""
import glob
import json
import os
import sys

import numpy as np
import pandas as pd

pd.set_option("display.width", 250)
pd.set_option("display.max_columns", 40)
pd.set_option("display.max_rows", 400)


def _t(out, stamp, name):
    p = f"{out}/tables/{stamp}{name}.csv"
    return pd.read_csv(p) if os.path.exists(p) else None


def _fmt(d, nd=3):
    return d.round(nd).to_string(index=False)


def _with_ci(d, keys, cols=("est", "lo", "hi"), nd=3):
    d = d.copy()
    d["value"] = d.apply(lambda r: f"{r[cols[0]]:.{nd}f} [{r[cols[1]]:.{nd}f},{r[cols[2]]:.{nd}f}]", axis=1)
    return d


def make_digest(out):
    stamp = "SYNTHETIC_" if glob.glob(f"{out}/tables/SYNTHETIC_*") and not glob.glob(f"{out}/tables/E1_*") else ""
    L = []
    add = L.append
    add(f"##### DIGEST ({'SYNTHETIC - NOT REAL RESULTS' if stamp else 'REAL DATA'}) #####")
    sp = f"{out}/{stamp}RUN_SUMMARY.json"
    if os.path.exists(sp):
        s = json.load(open(sp))
        add("== RUN_SUMMARY ==")
        for k, v in s.items():
            add(f"{k}: {v}")
    d = _t(out, stamp, "E1_internal_validity")
    if d is not None:
        add("\n== E1 internal validity (train 2013) =="); add(_fmt(d))
    d = _t(out, stamp, "E1b_algorithm_downstream")
    if d is not None:
        d = _with_ci(d, None)
        add("\n== E1b downstream utility per algorithm (PROF|lr) =="); add(d.pivot_table(index=["algo", "week"], columns="metric", values="value", aggfunc="first").to_string())
    d = _t(out, stamp, "T6_profile_characterisation")
    if d is not None:
        add("\n== T6 profile characterisation (test cohort, medians) =="); add(_fmt(d, 2))
    d = _t(out, stamp, "E2_shift_validity")
    if d is not None:
        add("\n== E2 shift validity, week 8 =="); add(_fmt(d[d.week == 8].drop(columns=["week"])))
        g = d.groupby(["norm", "week"])[["ari_transfer_vs_refit", "retention", "centroid_shift"]].agg(["mean", "std"])
        add("\n-- E2 mean/sd over folds (all)"); add(g.round(3).to_string())
    d = _t(out, stamp, "E3_performance")
    if d is not None:
        d = _with_ci(d, None)
        main = d[(d.target == "y_adv") & d.metric.isin(["ap", "p@20", "auc", "r@20", "p@40", "r@40"])]
        pv_all = d.drop_duplicates(["target", "week"])[["target", "week", "prevalence", "n"]].round(3)
        add("\n== Prevalence of each target in the test set (share of positives) and n =="); add(pv_all.to_string(index=False))
        wk = sorted(main.week.unique())
        keep = [w for w in wk if w in (4, 8, 12, 16, 20)] or wk
        for m in ("p@20", "r@20", "p@40", "r@40", "ap", "auc"):
            add(f"\n== E3 y_adv {m} (estimate [95% CI]) ==")
            add(main[(main.metric == m) & main.week.isin(keep)].pivot_table(index="model", columns="week", values="value", aggfunc="first").to_string())
        pv = main[main.week == keep[min(1, len(keep) - 1)]][["prevalence", "n"]].iloc[0]
        add(f"(prevalence and n at week {keep[min(1, len(keep) - 1)]}: {pv.prevalence:.3f}, {int(pv.n)})")
        pr = d[d.metric == "ap"].drop_duplicates(["target", "week"])[["target", "week", "prevalence", "n"]]
        add("\n== prevalence and n per target and week =="); add(_fmt(pr))
        for tg in ("y_wd", "y_short"):
            o = d[(d.target == tg) & d.metric.isin(["ap", "p@20"])]
            if len(o):
                add(f"\n== E3 {tg} (estimate [95% CI]) ==")
                for m in ("ap", "p@20"):
                    add(f"-- {m}")
                    add(o[o.metric == m].pivot_table(index="model", columns="week", values="value", aggfunc="first").to_string())
    d = _t(out, stamp, "E3_contrasts")
    if d is not None:
        m = d[d.target == "y_adv"].copy()
        m = m[m.metric.isin(["ap", "p@20", "retention_AP_ratio"])]
        m["diff [CI]"] = m.apply(lambda r: f"{r['diff']:.3f} [{r.lo:.3f},{r.hi:.3f}]", axis=1)
        m["p_holm"] = m.p_holm.round(4)
        add("\n== E3 paired contrasts, y_adv (Holm within target x metric) ==")
        add(m[["week", "a", "b", "metric", "diff [CI]", "p_holm"]].to_string(index=False))
    d = _t(out, stamp, "E3_calibration")
    if d is not None:
        add("\n== E3 calibration (y_adv, mean over weeks) =="); add(d[d.target == "y_adv"].groupby("model")[["brier", "ece"]].mean().round(4).to_string())
    d = _t(out, stamp, "E3b_lomo_transfer")
    if d is not None:
        d = d[d.metric == "ap"]
        d["AP [CI]"] = d.apply(lambda r: f"{r.est:.3f} [{r.lo:.3f},{r.hi:.3f}]", axis=1)
        add("\n== E3b leave-one-module-out, AP (held-out module never seen in training) ==")
        add(d.pivot_table(index=["held_out_module", "week"], columns="model", values="AP [CI]", aggfunc="first").to_string())
        rr = d[d.model == "PROF|lr"][["held_out_module", "week", "retention_ap", "retention_lo", "retention_hi", "prevalence", "n"]]
        add("-- retention = AP(profile)/AP(raw xgb)"); add(_fmt(rr))
    for nm, title in (("E4_stability_reactivity", "E4 stability-reactivity"), ("E5_hmm_fit", "E5 HMM fit"), ("E5_lead_time", "E5 lead time (20% budget)"),
                      ("E5_transition_matrix", "E5 transition matrix (test, weeks 4-19)"), ("E5_hitting_time", "E5 expected weeks to risky profile")):
        d = _t(out, stamp, nm)
        if d is not None:
            add(f"\n== {title} =="); add(_fmt(d))
    d = _t(out, stamp, "E5_hmm_comparator")
    if d is not None:
        d = _with_ci(d, None)
        add("\n== E5 HMM comparator =="); add(d.pivot_table(index=["metric", "model"], columns="week", values="value", aggfunc="first").to_string())
    for nm, title in (("E6_profile_need_association", "E6 association profile x need"), ("E6_profile_need_composition", "E6 outcome composition per profile"),
                      ("E6_need_type_discrimination", "E6 withdraw-vs-fail discrimination among adverse")):
        d = _t(out, stamp, nm)
        if d is not None:
            add(f"\n== {title} =="); add(_fmt(d))
    d = _t(out, stamp, "E7_fairness_audit")
    if d is not None:
        w = d.week.min()
        add(f"\n== E7 fairness audit (week {w}; __TPR_gap__ row: tpr=mean gap, fpr=CI low, ppv=CI high) =="); add(_fmt(d[d.week == w]))
    d = _t(out, stamp, "E7_proxy_audit")
    if d is not None:
        add("\n== E7 proxy audit (AUC of predicting sensitive attribute from profile) =="); add(_fmt(d))
    d = _t(out, stamp, "E8_ablation_sensitivity")
    if d is not None:
        d = _with_ci(d, None)
        w8 = d[(d.metric == "ap") & (d.model == "PROF|lr")]
        add("\n== E8 ablation/sensitivity, AP of PROF|lr (estimate [CI]) =="); add(w8.pivot_table(index="variant", columns="week", values="value", aggfunc="first").to_string())
        w8 = d[(d.metric == "p@20") & (d.model == "PROF|lr")]
        add("\n-- p@20"); add(w8.pivot_table(index="variant", columns="week", values="value", aggfunc="first").to_string())
    txt = "\n".join(L)
    p = f"{out}/{stamp}DIGEST.txt"
    open(p, "w", encoding="utf-8").write(txt)
    return txt, p


if __name__ == "__main__":
    t, p = make_digest(sys.argv[1] if len(sys.argv) > 1 else "results")
    print(t); print("\n>>> written to", p)
