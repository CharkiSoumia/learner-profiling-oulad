# Learner profiling on OULAD: code for the experiments

Code that reproduces every table and figure of the article

> *AI-Based Learner Modeling for Adaptive Learning in Higher Education: A Framework for Dynamic Student Profiling*
> (Soumia CHARKI, 2026).  Article DOI: [article DOI]  ·  Archive DOI of this code: 10.5281/zenodo.24573587

The code builds a dynamic, cohort-relative learner profile from 15 causal weekly indicators of the Open University
Learning Analytics Dataset (OULAD) and runs the eight experiments (E1 to E8) described in the article.

## Requirements

* Python 3.10 or newer (the reported run used Python 3.14 on Windows 11).
* The packages in `requirements.txt`:

```bash
pip install -r requirements.txt
```

## Data

OULAD is **not** included in this repository. Download the seven CSV files from
<https://analyse.kmi.open.ac.uk/open-dataset> (released by the Open University under CC BY 4.0, Kuzilek et al., 2017) and unzip
them into one folder. The folder must contain `courses.csv`, `assessments.csv`, `vle.csv`, `studentInfo.csv`,
`studentRegistration.csv`, `studentAssessment.csv` and `studentVle.csv`.

## Run

```bash
python check_env.py /path/to/oulad                        # 1. checks the packages and the 7 files
python run_all.py --data /path/to/oulad --out results     # 2. full study
python run_all.py --data /path/to/oulad --out results --fast     # quick check (reduced grids and bootstraps)
python run_all.py --data /path/to/oulad --out results --skip E4,E8   # skip some experiments
```

The full run on the real data took 42.6 minutes on a Windows 11 laptop (seed 0). The `--fast` option is only a smoke
test: its numbers must not be compared with the article.

## Outputs

| Path | Content |
|---|---|
| `results/tables/*.csv` | one CSV per table of the study (the folder shipped here is the full run reported in the article) |
| `results/figs/*.png`, `*.pdf` | the figures |
| `results/RUN_SUMMARY.json` | environment, sanity checks (risk set, causality test, negative control), selected profile model |
| `results/DIGEST.txt` | text digest of every table |

Before any experiment, `run_all.py` runs the sanity checks and stops if one fails.

## Files

| File | Role |
|---|---|
| `features.py` | loads the seven OULAD files, builds the causal weekly features, the four feature blocks and the targets |
| `profiling.py` | profile models (k-means, GMM, Ward, autoencoder plus k-means), bootstrap stability, ordering, smoothing, hysteresis, trajectory features, transition matrix, NumPy hidden Markov model |
| `evaluation.py` | alert-budget metrics, calibration, net benefit, student-level paired bootstrap, Holm correction, Cramér's V |
| `experiments.py` | the experiments E1 to E8 |
| `run_all.py`, `digest.py`, `check_env.py` | orchestration, digest of results, environment check |
| `synth.py` | writes a **synthetic** dataset with the OULAD schema, to test that the code runs. Every output computed from it is prefixed `SYNTHETIC_` and must never be reported |

## Experiments

| Exp. | Question | Why it is different |
|---|---|---|
| E1 | Which profile model is internally valid? | k chosen by a **pre-specified rule on training data only** (bootstrap stability ≥ silhouette), outcomes never used |
| E2 | Does a profile model stay valid when the world changes? | Train 2013 → test 2014, and **leave-one-module-out** (7 folds). Measures transfer ARI, centroid shift, and **need-association retention**; compares cohort-rank vs global z-score normalisation |
| E3 | Does the profile add anything beyond the features it is built from? | Honest test: GBM on raw features vs GBM + profile; **profile retention ratio** (k-dimensional profile vs full model); **fixed alert budget** (precision@10/20 %, recall@20/30 %), calibration (Brier, ECE), **decision-curve net benefit**; student-level paired bootstrap, Holm correction |
| E3b | Does the profile keep its value on a module never seen in training? | Leave-one-module-out **predictive** transfer, retention ratio AP(profile)/AP(raw GBM) per held-out module with CI |
| E4 | What is the price of a stable profile? | **Stability–reactivity trade-off** of dynamic profiling: EMA α × hysteresis δ, flicker rate against early-warning precision and lead time (Pareto) |
| E5 | Does the trajectory carry information the snapshot does not? | Causal trajectory features, Markov transition matrix, expected time to a risky profile, **online (filtered) HMM comparator**, **lead time** before withdrawal |
| E6 | Do profiles identify *which* need a student has? | Association with 4 need types (adverse outcome, withdrawal ≤ 28 d, next-assessment shortfall, silent 28 d) and discrimination of **withdraw vs fail** among adverse outcomes: the link to which intervention to choose |
| E7 | Is the profile fair? | Sensitive attributes excluded from the profile; alert rate, TPR, FPR, PPV per group at the 20 % budget, TPR-gap bootstrap CI, **proxy audit** (can the profile predict gender or disability?) |
| E8 | What drives the result? | Leave-one-block-out (engagement, regularity, progression, performance), k sensitivity, seed sensitivity |

## Leakage controls (all enforced in code)

* Features at week *w* use only days ≤ 7w−1. `run_all.py` **proves it**: it recomputes week-8 features from data truncated at that day and
  checks that they are identical (`causality_max_abs_diff`). The run aborts if this fails.
* Risk set: students already unregistered at day *c* are removed from that week's evaluation.
* No student appears in both train and test (overlapping students are removed from train).
* Banked assessment results and exams are excluded.
* Outcomes are never used to build a profile. They only label which profiles are "risky" (from the training set), and validate.
* Negative control: with labels permuted across students, the full model must have AUC ≈ 0.5 (`negative_control_auc`).
* Profile features are cohort-relative percentile ranks, so a "high" value means the same thing across modules.
* Hyperparameters of XGBoost are tuned by grouped CV on the **training** set only.

## Reproducibility notes

* The random seed is fixed (`seed = 0`). Results can still differ in the last decimals across package versions and platforms.
* Bootstrap sizes: 300 student-level resamples for the main comparisons, fewer for some secondary analyses (see the article, Section 9).
* Associations in this study are not causal effects: the study is observational, and no alert was issued to real students.

## Licence and citation

Code under the MIT licence (see `LICENSE`). If you use it, please cite the article and this archive (`CITATION.cff`).
