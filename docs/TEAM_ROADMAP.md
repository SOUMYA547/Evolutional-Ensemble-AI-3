# Six-member roadmap, interfaces and rules

## Ownership
| Member | Owns (code) | Deliverables | Tests to keep green |
|---|---|---|---|
| **M1 Data** | `src/data_collection/`, `src/preprocessing/`, `configs/datasets.yaml` | audit report + `docs/DATASET_NOTES.md` kept current, provenance/licence check for all six files, overlap decision for D1/D4 and D2/D6/D7, processed datasets | `test_loader`, `test_schema`, `test_splits`, `test_preprocessing`, `test_audit` |
| **M2 Base models** | `src/base_models/registry.py` | Stage-1 tables (TABLE 1), justification of grids, best classifier per dataset | `test_ensembles` (members), `test_metrics` |
| **M3 Bagging + boosting** | `src/ensemble/bagging.py`, `boosting.py` | Stage-2 bagging/RF/ET/AdaBoost/GB/XGB columns, variance-vs-bias discussion, optional LightGBM/CatBoost spec | `test_ensembles` |
| **M4 Voting / averaging / stacking** | `src/ensemble/voting.py`, `averaging.py`, `stacking.py`, `registry.py` | voting/averaging/stacking columns, calibration analysis (Brier), proof that stacking uses OOF features | `test_ensembles` |
| **M5 Feature selection** | `src/feature_selection/`, `src/advanced/` | MI + GA runs, lambda analysis, stability report, GA-AWS experiment | `test_feature_selection`, `test_advanced` |
| **M6 Integration** | `src/evaluation/`, `src/visualization/`, `main.py`, `dashboard/`, `reports/` | Stage-4 comparison, plots, final report, README, CI-style `pytest` run before every merge | `test_pipeline_integration`, `test_cli`, `test_result_store` |

## Shared interfaces (do not change without telling M6)
* `DatasetBundle(X, y, groups, schema, units, item_cols, score_like_cols, meta)` - produced by `load_dataset` / `apply_view`.
* `ModelSpec(name, family, display, factory(seed), prep, grids)` - every single-estimator model; heterogeneous ensembles are builders in `src/ensemble/registry.py`.
* `FoldTask` -> `evaluate_fold(task)` / `select_fold(task)` in `src/evaluation/runner.py`: one outer fold, returns rows with the schema in `docs/RESULT_SCHEMA.md`.
* Result files: `results/<area>/<stem>__vNNN.csv`, never overwritten.

## Rules for everyone (same experimental rules)
1. Never touch test labels: no tuning, feature selection, calibration, thresholds or ensemble weights from test rows.
2. Every fitted object lives inside a pipeline or inside `evaluate_fold`; no global `fit` on the full dataset.
3. Fixed seeds from `configs/experiment.yaml`; never `random.seed` inside library code (GA functions restore the global RNG state).
4. New model / metric -> unit test + schema note; no results typed by hand - every number comes from a CSV.
5. Report `leakage_controlled` results next to `as_provided` ones, and F1 next to ROC-AUC / balanced accuracy / MCC.
6. Before a merge: `pytest` (47 tests, ~40 s) and `python main.py all --profile smoke --datasets D6`.

## Suggested order of work
1. (M1) `doctor` -> `audit` -> read `reports/dataset_audit_report__*.md` -> settle provenance/overlap questions.
2. (M2, M3, M4) review models with `python main.py stage12 --profile quick --datasets D6`.
3. (M5) `stage3` and inspect `selection_frequency` / `ga_fitness_history` plots.
4. (M6) `stage4` -> `compare` -> `plots` -> `report`.
5. (all) final numbers with `--profile standard` (or `thorough` overnight), then `advanced`.
6. (M6) dashboard only after step 5 is reproducible.
