# EvoEnsemble-AI

**A multi-dataset machine-learning benchmarking and evolutionary feature-optimisation framework for autism screening data.**
Base classifiers -> ensembles -> Mutual-Information and Genetic-Algorithm feature selection -> re-evaluation on reduced data -> GA-optimised adaptive weighted stacking (research extension).

> **Research screening prototype. Not clinically validated, not a diagnostic system, not a clinical decision tool.** The labels in the supplied datasets are
> questionnaire-derived screening outcomes.

---------------------------------------------------------------------------------------------------

## 0. The one thing to know before you run anything

Your six `Stage0_No_Result_No_ScreeningScore` files no longer contain the `result` / screening-score column, **but the ten questionnaire items A1-A10 are still there and the
label is a threshold on their sum** (100 % agreement in D1, D3, D4, D6, D7; 90.9 % in D2). Any model given the items re-learns the scoring rule and scores ~0.96-1.00 - that is
circular, not diagnostic skill. The pipeline therefore runs **two feature views for every dataset and reports them separately**:

| view | columns | meaning |
|---|---|---|
| `as_provided` | everything supplied (row ids removed) | what you gave me; scores are inflated by label circularity |
| `leakage_controlled` | A1-A10 (and D2's SRS / CARS clinical scales) removed | honest, weak-signal benchmark |

`python main.py audit` proves this on your data and writes `reports/dataset_audit_report__*.md`. Details: `docs/DATASET_NOTES.md`.

---------------------------------------------------------------------------------------------------

## 1. Repository map

```
EvoEnsemble-AI/
├── README.md                      <- this file
├── main.py                        <- CLI: doctor | audit | prepare | stage1 | stage2 | stage12 | stage3 | stage4 | compare | plots | report | advanced | interpret | all | dashboard
├── requirements.txt               <- numpy pandas scipy scikit-learn xgboost deap matplotlib seaborn joblib openpyxl PyYAML
├── requirements-dev.txt           <- + pytest            requirements-optional.txt <- streamlit, shap
├── pytest.ini   .gitignore
├── configs/
│   ├── datasets.yaml              <- the six datasets, label column, feature views, cleaning rules
│   └── experiment.yaml            <- profiles smoke | quick | standard | thorough, model lists, MI / GA / advanced settings
├── datasets/
│   ├── raw/                       <- your six .xlsx files (unchanged)
│   ├── processed/                 <- clean, training-ready CSV + schema JSON            (python main.py prepare)
│   └── reduced/                   <- MI / GA reduced datasets, selection on all rows (documentation copies only)
├── src/
│   ├── data_collection/           loader.py (load, clean, views)  audit.py (quality + leakage + overlap)
│   ├── preprocessing/             schema.py  pipeline.py (ColumnTransformer)  splits.py (grouped CV)  cleaning.py
│   ├── base_models/               registry.py                 KNN, SVM, LogReg, NaiveBayes, DecisionTree + grids
│   ├── ensemble/                  voting.py  averaging.py  bagging.py  boosting.py  stacking.py  registry.py
│   ├── feature_selection/         mutual_information.py  genetic_algorithm.py  evaluator.py  selector.py  reduce.py
│   ├── evaluation/                runner.py (one outer fold)  stages.py  context.py  metrics.py  complexity.py
│   │                              aggregate.py (Tables 1-4)  comparison.py  reporting.py  interpretability.py
│   ├── advanced/                  ga_adaptive_stacking.py     research extension (GA-AWS)
│   ├── visualization/             plots.py
│   └── utils/                     config.py  io.py (versioned results)  logging_utils.py  markdown.py  seed.py
├── dashboard/app.py               <- Streamlit experiment dashboard (optional)
├── notebooks/01_results_explorer.ipynb
├── scripts/                       setup.ps1  run_all.ps1  setup.sh  run_all.sh
├── tests/                         47 tests: schema, loader, splits, preprocessing, metrics, result store, feature selection,
│                                  ensembles, audit, advanced, end-to-end pipeline, CLI
├── docs/                          METHODOLOGY.md  TEAM_ROADMAP.md  RESULT_SCHEMA.md  DATASET_NOTES.md
├── reports/                       generated markdown reports (audit, summary)
└── results/                       audit/  base_classifiers/  ensembles/  feature_selection/  reduced_datasets/
                                   comparisons/  advanced/  plots/  logs/            (versioned: __v001, __v002, ...)
```

---------------------------------------------------------------------------------------------------

## 2. Run it - step by step

Needs **Python 3.10 - 3.12**. The six `.xlsx` files are already in `datasets/raw/` (keep the file names, or edit `configs/datasets.yaml`).

### Windows 11 (PowerShell)
```powershell
cd C:\path\to\EvoEnsemble-AI                      # keep the path short
python -m venv .venv                              # or: py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1                      # if blocked: Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
python -m pip install --upgrade pip
pip install -r requirements-dev.txt               # core + pytest

python main.py doctor                             # checks Python, libraries, the six datasets, write access
python main.py audit                              # data quality + label-leakage audit  (~5 s)
pytest                                            # 47 tests, ~40 s

python main.py all --profile smoke                # pipeline check, minutes  (NOT for reporting)
python main.py all --profile quick --n-jobs 8     # first real run
python main.py advanced --profile quick --n-jobs 8
python main.py compare --profile quick            # re-run after `advanced` so it is included
python main.py plots   --profile quick
python main.py report  --profile quick
```
(`.\scripts\setup.ps1` and `.\scripts\run_all.ps1 -Profile quick -NJobs 8` do the same.)

### macOS / Linux
```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements-dev.txt
python main.py doctor && python main.py audit && pytest
bash scripts/run_all.sh quick 8                   # all + advanced + compare + plots + report
```

### Step-by-step meaning
| # | Command | What happens | Output |
|---|---|---|---|
| 1 | `python main.py doctor` | environment + data check | console |
| 2 | `python main.py audit` | quality, duplicates, outliers, correlations, **leakage test**, overlap between files | `results/audit/`, `reports/dataset_audit_report__*.md` |
| 3 | `python main.py prepare` | clean, training-ready CSVs (no fitted statistics) | `datasets/processed/` |
| 4 | `python main.py stage12` | **Stage 1** 5 base classifiers + **Stage 2** 13 ensembles, nested CV | `results/base_classifiers/`, `results/ensembles/` |
| 5 | `python main.py stage3` | **Stage 3** Mutual Information + Genetic Algorithm selection inside every training fold | `results/feature_selection/`, `datasets/reduced/` |
| 6 | `python main.py stage4` | **Stage 4** all models again on the reduced features (needs step 5, same profile) | `results/reduced_datasets/` |
| 7 | `python main.py compare` | TABLE 1-4, original-vs-reduced (paired), best models, feature-selection report | `results/comparisons/` (+ `.xlsx` with 80+ sheets) |
| 8 | `python main.py plots` | heatmaps, boxplots, confusion matrices, ROC/PR, time, GA history, selection frequency | `results/plots/` |
| 9 | `python main.py report` | one markdown report with every table | `reports/summary_report__*.md` |
| 10 | `python main.py advanced` | GA-optimised adaptive weighted stacking vs baselines (`--fs ga` uses the GA masks) | `results/advanced/` |
| 11 | `python main.py interpret` | unit-level permutation importance (indicative) | `results/comparisons/`, `results/plots/` |
| 12 | `python main.py dashboard` | Streamlit dashboard (`pip install streamlit` first) | browser |

`python main.py all` = steps 2, 3, 4, 5, 6, 7, 8, 9. `stage1` / `stage2` run one stage alone (`stage2` re-tunes the base models it needs; `stage12` shares the work).

Useful flags: `--profile smoke|quick|standard|thorough`, `--datasets D1,D3`, `--views leakage_controlled`, `--n-jobs 8`, `--seed 7`, `--overwrite`, `--no-predictions`, `--results-dir`, `--reports-dir`.
Example - only the honest view of one dataset: `python main.py all --profile quick --datasets D3 --views leakage_controlled`.

### Profiles (`configs/experiment.yaml`)
| profile | outer CV | tuning | GA (population x generations, lambda) | purpose |
|---|---|---|---|---|
| `smoke` | 3 folds x 1 | none (defaults) | 8 x 3, fixed lambda | check that the pipeline runs |
| `quick` | 5 x 1 | small grids, inner 3 | 20 x 8, lambda tuned on training data | first real results |
| `standard` | 5 x 2 | small grids, inner 3 | 30 x 15, lambda tuned | **numbers for reports** |
| `thorough` | 5 x 3 | medium grids, inner 5 | 50 x 30, lambda tuned | overnight run |

**Measured here (1 sandbox core):** `smoke`, all 6 datasets x 2 views x stages 1-4 + compare/plots/report: about 8 minutes. `quick`: about 25-30 s per outer fold for stages 1+2, 16-17 s for stage 3 and
roughly twice stages 1+2 for stage 4 (D6 and D3) -> on the order of 100 minutes single-core for all 12 dataset-views (D1/D2 are larger and slower);
with `--n-jobs 5` or more expect very roughly 20-40 minutes *(estimate - the full quick/standard/thorough runs were not executed here)*. `standard` ~2x `quick`; `thorough` is an overnight job.
Parallelism is across outer folds, so `--n-jobs` beyond the number of folds (5 / 10 / 15) does not help.

---------------------------------------------------------------------------------------------------

## 3. Where to look

| You want | Open |
|---|---|
| leakage / duplicates / overlap | `reports/dataset_audit_report__*.md`, `results/audit/*.csv` |
| everything in one page | `reports/summary_report__*.md` |
| TABLE 1-4 for every metric | `results/comparisons/result_tables_1_to_4__v001.xlsx` (sheet `T1_asprov_f1`, `T2_leakctl_roc_auc`, `T3_asprov_ga_f1`, `T4_leakctl_mi_accuracy`, ...) |
| fold-level numbers | `results/base_classifiers/`, `results/ensembles/`, `results/reduced_datasets/` (schema: `docs/RESULT_SCHEMA.md`) |
| which features MI / GA keep | `results/feature_selection/feature_selection_report__*.csv`, plots `fs_selection_frequency_*`, `datasets/reduced/` |
| original vs reduced | `results/comparisons/original_vs_reduced_summary__*.csv` (+ `_by_model`, `_paired_folds`), plot `delta_f1_reduced_vs_original` |
| the research extension | `results/advanced/advanced_vs_baselines__*.csv`, plot `advanced_vs_baselines` |
| exact settings of a run | `results/logs/run_manifest__<run_id>.json` (config, library versions, SHA-256 of each dataset) |

The folder `results/` shipped in this zip is a **reference run with the `smoke` profile** (3 folds, no tuning, tiny GA) on all six datasets, `advanced` on D4/D6/D7 -
it demonstrates the outputs and proves the pipeline runs; **do not quote its numbers in a report.** Re-run with `standard`.

## 4. How to read the results
* Compare views: `as_provided` high scores are circular; use `leakage_controlled`.
* With 60-70 % positives, F1 of ~0.8 can be "predict everybody positive" (the audit prints that trivial F1: D1 0.82, D2 0.78, D3 0.42, D4 0.81, D6 0.75, D7 0.65). Judge by ROC-AUC, balanced accuracy, MCC.
* Reference smoke run, `leakage_controlled`, best ROC-AUC over all models: D1 0.63, D2 0.75, D3 0.76, D4 0.73, D6 0.67, D7 0.60 - weak signal, as expected without the items.
* Ensembles did not consistently beat the best single classifier (`ensemble_vs_best_base`); fewer features did not consistently help (`original_vs_reduced_summary`): mean delta F1 is close to zero and within fold-to-fold variation (D6 has only 104 rows).
* Reference smoke run: the best ensemble beat the best single classifier in 5 of 12 dataset-views (delta F1 -0.041 .. +0.019); reduced features raised mean F1 in 24 and lowered it in 24 of 48 dataset/view/method/stage cells (delta -0.054 .. +0.038, typical fold std 0.031).
* Paired Wilcoxon p-values need >= 6 paired folds: they are `NaN` for `smoke` (3) and `quick` (5); use `standard` (10) or `thorough` (15). Folds share training rows, so treat p-values as descriptive.
* Treat D1/D4 and D2/D6/D7 as possibly overlapping (audit) and never merge the files.

## 5. How the experiments avoid leakage (checklist - details in `docs/METHODOLOGY.md`)
1. Scaling, imputation, encoding: inside `Pipeline`, fitted on training rows of each fold only.
2. Identical rows are grouped (`StratifiedGroupKFold`), so duplicates never cross train/test; splits are identical across views, models and stages.
3. Hyper-parameters, MI's k, GA fitness and lambda, calibration, stacking meta-features, ensemble weights: inner CV on the training fold only (a unit test flips the test labels and checks that selection does not change).
4. Stage 4 uses per-fold feature masks - never a reduced dataset built from all rows.
5. Fixed seeds, versioned result files, run manifest with dataset hashes and library versions.

## 6. Configure / extend
* new dataset: add a block to `configs/datasets.yaml` (file, id columns, `score_like_columns`, valid ranges) -> it appears in every stage.
* choose models: `models.base` / `models.ensemble` in `configs/experiment.yaml`; add a model = a `ModelSpec` in `src/base_models/registry.py` or `src/ensemble/*.py`.
* grids: `ModelSpec.grids` (`small`, `medium`); GA / MI settings: `feature_selection:` in the YAML.
* optional extras: `pip install -r requirements-optional.txt` (Streamlit dashboard, SHAP).

## 7. What was and was not executed when this repository was produced
Executed (Linux sandbox, Python 3.12, scikit-learn 1.9, xgboost 3.4, deap 1.4): the **47 unit / integration tests (all pass)**; the full `smoke` pipeline on **all six datasets** (audit, prepare, stages 1-4, compare, plots, report, interpret);
`advanced` on D4, D6, D7 and once with GA masks; the parallel path (`--n-jobs 2`); medium tuning grids + lambda-validation GA on one D6 fold; one `quick` fold each on D6 and D3; the Streamlit dashboard through Streamlit's headless `AppTest`.
**Not executed:** complete `quick` / `standard` / `thorough` runs; `advanced` on D1/D2/D3; Windows itself (code is plain Python / joblib and should behave the same - run `doctor` first); the optional SHAP function.

## 8. Limitations (be honest in your report)
Questionnaire-derived labels, not diagnoses - not clinically validated. Circular label on the as-provided view. Same data family -> weak evidence of generalisation. Small samples (D6 n = 104) and no participant ids (only exact duplicates are grouped).
Possible overlap D1/D4 and D2/D6/D7. Dataset provenance and licences of the six files are unknown to me - verify before publishing the data. The GA-AWS extension is experimental and not shown to be better.

## 9. Troubleshooting
| Symptom | Fix |
|---|---|
| `Activate.ps1 cannot be loaded` | `Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass` |
| `[FAIL] xgboost` / import errors | `pip install -r requirements.txt` (XGBoost can be removed from `models.ensemble` in the YAML) |
| `FileNotFoundError ... Stage-3 selection` | run `python main.py stage3 --profile <same profile>` before `stage4` |
| `No fold results for profile 'quick'` | `compare/plots/report` need the same `--profile` as the runs |
| out of memory / laptop hot | lower `--n-jobs`; use `--views leakage_controlled`; `--no-predictions` |
| results folder grows | versions accumulate by design (`__v001`, `__v002`); delete old ones or use `--overwrite` |
| parallel workers cannot import `src` | `$env:PYTHONPATH = "."` (PowerShell) / `export PYTHONPATH=.`, or run with `--n-jobs 1` |
| `git add` ignores results / data | `.gitignore` excludes generated results, processed and reduced data and reports; delete those lines if you want to commit them (check dataset licences first) |
