"""Run the whole dynamic learner-profiling study (E1-E8).

    python run_all.py --data /path/to/oulad_csv_dir --out results [--fast]

Outputs: results/tables/*.csv, results/figs/*.png|pdf, results/RUN_SUMMARY.json
If SYNTHETIC.txt exists in the data dir, every output file is prefixed SYNTHETIC_ (smoke test only).
"""
import argparse
import hashlib
import json
import os
import platform
import sys
import time

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

import features as F
import experiments as X
import evaluation as E


def sanity_checks(t, info, ar, L, cfg, week=8):
    """Leakage and correctness tests. Raises on failure."""
    res = {}
    c = 7 * week - 1
    # 1. risk set: nobody who unregistered at or before c is present
    d = L[L.week == week]
    res["risk_set_clean"] = bool((d.date_unregistration.isna() | (d.date_unregistration > c)).all())
    # 2. causality: features at `week` computed from data truncated at day c must be identical
    t2 = dict(t)
    t2["studentVle"] = t["studentVle"][t["studentVle"].date <= c]
    t2["studentAssessment"] = t["studentAssessment"][t["studentAssessment"].date_submitted <= c]
    info2, ar2 = F.build_base(t2, verbose=False)
    L2 = F.assemble(info2, ar2, 0.5)
    a = L[L.week == week].set_index("eid")[F.PROFILE_FEATS].sort_index()
    b = L2[L2.week == week].set_index("eid")[F.PROFILE_FEATS].sort_index()
    common = a.index.intersection(b.index)
    diff = np.nanmax(np.abs(a.loc[common].to_numpy(float) - b.loc[common].to_numpy(float)))
    res["causality_max_abs_diff"] = float(diff)
    res["causality_ok"] = bool(diff < 1e-3)
    # 3. negative control: permuted labels must give AUC ~ 0.5 with the full model
    trm, tem = X.temporal_masks(L)
    rng = np.random.default_rng(cfg.seed)
    Lp = L.copy()
    Lp["y_adv"] = Lp.groupby("id_student")["y_adv"].transform(lambda s: s.iloc[0])  # per-student label
    stu = Lp.id_student.unique(); perm = dict(zip(stu, rng.permutation(Lp.groupby("id_student").y_adv.first().reindex(stu).to_numpy())))
    Lp["y_adv"] = Lp.id_student.map(perm)
    f = X.Fold(Lp, trm, tem, "kmeans", 4, seed=cfg.seed)
    r = X.run_week(f, week, "y_adv", [("RAW", "xgb")], seed=cfg.seed)
    res["negative_control_auc"] = float(roc_auc_score(r[0], r[1]["RAW|xgb"])) if r else np.nan
    res["negative_control_ok"] = bool(abs(res["negative_control_auc"] - 0.5) < 0.04) if r else False
    # 4. student overlap between train and test is empty after filtering
    res["train_students_removed_for_overlap"] = int(f.n_removed)
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", default="results")
    ap.add_argument("--fast", action="store_true", help="reduced grids/bootstraps for a smoke test")
    ap.add_argument("--skip", default="", help="comma list of experiments to skip, e.g. E4,E5")
    a = ap.parse_args()
    synthetic = os.path.exists(os.path.join(a.data, "SYNTHETIC.txt"))
    cfg = X.Cfg(fast=a.fast, out=a.out, stamp="SYNTHETIC_" if synthetic else "")
    skip = set(a.skip.split(",")) if a.skip else set()
    t0 = time.time()
    X.log("loading", a.data, "(SYNTHETIC - smoke test)" if synthetic else "")
    t = F.load(a.data)
    info, ar = F.build_base(t)
    L = F.assemble(info, ar, 0.5)
    X.log("long table", L.shape, "students", L.id_student.nunique(), "cohorts", L.cohort.nunique())
    summary = dict(synthetic=synthetic, fast=a.fast, python=sys.version.split()[0], platform=platform.platform(),
                   n_enrolments=int(len(info)), n_rows=int(len(L)), seed=cfg.seed)
    summary["sanity"] = sanity_checks(t, info, ar, L, cfg)
    X.log("sanity:", summary["sanity"])
    assert summary["sanity"]["risk_set_clean"] and summary["sanity"]["causality_ok"], "LEAKAGE CHECK FAILED"
    sel, _ = X.e1_construction(L, cfg)
    summary["selected_profile_model"] = sel
    X.e1_downstream(L, cfg, sel)
    trm, tem = X.temporal_masks(L)
    fold = X.Fold(L, trm, tem, sel["algo"], sel["k"], seed=cfg.seed)
    summary["train_students_removed_for_overlap"] = fold.n_removed
    X.profile_table(L, cfg, fold)
    if "E2" not in skip:
        X.e2_shift(L, cfg, sel)
    bp, preds = {}, {}
    if "E3" not in skip:
        bp, preds, _, _ = X.e3_incremental(L, cfg, sel, fold)
        summary["xgb_params"] = bp
    if "E3b" not in skip:
        X.e3b_lomo(L, cfg, sel, bp)
    if "E4" not in skip:
        X.e4_stability_reactivity(info, ar, L, cfg, sel)
    if "E5" not in skip and preds:
        X.e5_dynamics(L, cfg, sel, fold, bp, preds)
    if "E6" not in skip:
        X.e6_need_typing(L, cfg, sel, fold)
    if "E7" not in skip:
        X.e7_fairness(L, cfg, sel, fold, bp)
    if "E8" not in skip:
        X.e8_ablation(L, cfg, sel)
    summary["runtime_min"] = round((time.time() - t0) / 60, 1)
    with open(f"{a.out}/{cfg.stamp}RUN_SUMMARY.json", "w") as f:
        json.dump(summary, f, indent=2, default=str)
    X.log("done in", summary["runtime_min"], "min")
    import digest
    txt, p = digest.make_digest(a.out)
    print("\n" + "=" * 70 + "\nCOPY EVERYTHING BELOW (or open the file) AND PASTE IT IN THE CONVERSATION\nfile:", p, "\n" + "=" * 70)
    print(txt)


if __name__ == "__main__":
    main()
