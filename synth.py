"""Synthetic stand-in with the exact OULAD schema (7 CSV files).

PURPOSE: smoke-testing the pipeline only. Results computed from this data have
NO scientific value and must never be reported. A marker file SYNTHETIC.txt is
written next to the CSVs so every output is stamped.
"""
import argparse
import os
import numpy as np
import pandas as pd

ACT = ["resource", "oucontent", "url", "homepage", "subpage", "glossary", "forumng", "oucollaborate",
       "quiz", "questionnaire", "page", "externalquiz", "ouwiki", "dataplus"]


def make(out, n_per_cohort=200, seed=0):
    rng = np.random.default_rng(seed)
    os.makedirs(out, exist_ok=True)
    mods = ["AAA", "BBB", "CCC", "DDD", "EEE", "FFF", "GGG"]
    pres = ["2013B", "2013J", "2014B", "2014J"]
    cohorts = [(m, p) for m in mods for p in pres if not (m in ("AAA", "GGG") and p in ("2013B", "2014B"))]
    pool = np.arange(100000, 100000 + int(len(cohorts) * n_per_cohort * 0.75))
    courses, assess, vle, info, reg, sa, svle = [], [], [], [], [], [], []
    aid, sid = 1000, 5000
    for ci, (m, p) in enumerate(cohorts):
        L = 240 if p.endswith("B") else 268
        courses.append((m, p, L))
        mod_f = 0.7 + 0.1 * mods.index(m)
        shift = 1.15 if p.startswith("2014") else 1.0
        # assessments
        dues = [20, 50, 85, 120, 155, 190]
        a_ids = []
        for j, d in enumerate(dues):
            aid += 1
            a_ids.append(aid)
            assess.append((m, p, aid, "CMA" if j < 2 else "TMA", d, 10 if j < 2 else 16))
        aid += 1
        assess.append((m, p, aid, "Exam", np.nan if ci % 3 == 0 else L - 2, 100))
        # sites
        n_sites = 80
        site_ids = np.arange(sid, sid + n_sites); sid += n_sites
        act_types = rng.choice(ACT, size=n_sites, p=np.array([14, 18, 6, 4, 8, 3, 12, 5, 8, 3, 8, 2, 4, 5]) / 100)
        for s, a in zip(site_ids, act_types):
            vle.append((s, m, p, a, np.nan, np.nan))
        # students
        ids = rng.choice(pool, size=n_per_cohort, replace=False)
        typ = rng.choice(4, size=n_per_cohort, p=[0.30, 0.30, 0.15, 0.25])
        ability = rng.normal(0, 1, n_per_cohort) + np.array([0.7, 0.2, 0.0, -0.8])[typ]
        pact = np.array([0.80, 0.50, 0.30, 0.18])[typ] * mod_f * np.minimum(1.0, shift)
        clk = np.array([5.0, 3.5, 6.0, 2.0])[typ] * mod_f * shift
        hz = np.array([0.0006, 0.0010, 0.0030, 0.0090])[typ]
        # dropout day
        drop = rng.geometric(hz * (1.5 - 0.3 * ability.clip(-1, 1)))
        withdrawn = drop < L - 10
        drop = np.where(withdrawn, drop, L + 50)
        D = L
        days = np.arange(D)
        alive = days[None, :] < drop[:, None]
        # crammers: activity peaks before due dates
        near_due = np.zeros(D)
        for d in dues:
            near_due[max(0, d - 6):d + 1] = 1
        pa = pact[:, None] * np.ones((1, D))
        pa = np.where((typ == 2)[:, None], 0.08 + 0.7 * near_due[None, :], pa)
        pa = pa * (0.9 + 0.2 * rng.random((n_per_cohort, 1)))
        active = (rng.random((n_per_cohort, D)) < pa) & alive
        # rows
        si, di = np.nonzero(active)
        nrow = 1 + rng.poisson(1.3, size=len(si))
        si = np.repeat(si, nrow); di = np.repeat(di, nrow)
        site = rng.choice(site_ids, size=len(si))
        click = 1 + rng.poisson(clk[si])
        # a little pre-start activity
        pre = rng.random(n_per_cohort) < 0.3 * (typ < 2)
        pi_ = np.nonzero(pre)[0]
        si = np.concatenate([si, pi_]); di = np.concatenate([di, -rng.integers(1, 15, len(pi_))])
        site = np.concatenate([site, rng.choice(site_ids, len(pi_))]); click = np.concatenate([click, np.ones(len(pi_), int)])
        svle.append(pd.DataFrame({"code_module": m, "code_presentation": p, "id_student": ids[si],
                                  "id_site": site, "date": di, "sum_click": click}))
        # assessments submissions
        n_active = active.sum(1)
        for j, a_id in enumerate(a_ids):
            d = dues[j]
            psub = np.clip(0.35 + 0.5 * (n_active / (n_active.max() + 1)) + 0.1 * ability, 0.02, 0.98)
            psub = np.where(drop > d, psub, 0.0)
            sub = rng.random(n_per_cohort) < psub
            late = np.where(typ == 2, rng.integers(-1, 6, n_per_cohort), rng.integers(-5, 3, n_per_cohort))
            score = np.clip(np.round(rng.normal(62 + 14 * ability, 14)), 0, 100)
            for k in np.nonzero(sub)[0]:
                sa.append((a_id, ids[k], d + late[k], int(rng.random() < 0.01), score[k]))
        # outcome
        total = 0.5 * ability + 0.01 * n_active + rng.normal(0, 0.6, n_per_cohort)
        res = np.where(total < 0.1, "Fail", np.where(total > 1.6, "Distinction", "Pass"))
        res = np.where(withdrawn, "Withdrawn", res)
        gender = rng.choice(["M", "F"], n_per_cohort)
        age = rng.choice(["0-35", "35-55", "55<="], n_per_cohort, p=[0.7, 0.28, 0.02])
        imd = rng.choice(["0-10%", "10-20", "20-30%", "30-40%", "40-50%", "50-60%", "60-70%", "70-80%", "80-90%", "90-100%"], n_per_cohort)
        dis = rng.choice(["N", "Y"], n_per_cohort, p=[0.9, 0.1])
        for k in range(n_per_cohort):
            info.append((m, p, ids[k], gender[k], "Region", "A Level or Equivalent", imd[k], age[k],
                         int(rng.random() < 0.15), int(rng.choice([60, 90, 120])), dis[k], res[k]))
            dreg = -int(rng.integers(5, 120))
            dun = float(drop[k]) if withdrawn[k] else np.nan
            if withdrawn[k] and rng.random() < 0.03:
                dun = np.nan
            reg.append((m, p, ids[k], float(dreg), dun))
    pd.DataFrame(courses, columns=["code_module", "code_presentation", "module_presentation_length"]).to_csv(f"{out}/courses.csv", index=False)
    pd.DataFrame(assess, columns=["code_module", "code_presentation", "id_assessment", "assessment_type", "date", "weight"]).to_csv(f"{out}/assessments.csv", index=False)
    pd.DataFrame(vle, columns=["id_site", "code_module", "code_presentation", "activity_type", "week_from", "week_to"]).to_csv(f"{out}/vle.csv", index=False)
    pd.DataFrame(info, columns=["code_module", "code_presentation", "id_student", "gender", "region", "highest_education", "imd_band", "age_band",
                                "num_of_prev_attempts", "studied_credits", "disability", "final_result"]).to_csv(f"{out}/studentInfo.csv", index=False)
    pd.DataFrame(reg, columns=["code_module", "code_presentation", "id_student", "date_registration", "date_unregistration"]).to_csv(f"{out}/studentRegistration.csv", index=False)
    pd.DataFrame(sa, columns=["id_assessment", "id_student", "date_submitted", "is_banked", "score"]).to_csv(f"{out}/studentAssessment.csv", index=False)
    pd.concat(svle).to_csv(f"{out}/studentVle.csv", index=False)
    with open(f"{out}/SYNTHETIC.txt", "w") as f:
        f.write("SYNTHETIC DATA - smoke test only. Not OULAD. Never report results from this.\n")
    print("synthetic data written to", out)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--n", type=int, default=200)
    a = ap.parse_args()
    make(a.out, a.n)
