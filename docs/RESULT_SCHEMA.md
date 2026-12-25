# Result schema and file naming (shared by all team members)

Every result file is a CSV written by `ResultStore`: `<stem>__vNNN.csv`. Existing versions are **never overwritten** (v001, v002, ...). `--overwrite` replaces the newest
version in place. Aggregation always uses the newest version *of the requested profile* per stem (profiles are never mixed silently).

## Folders

| Folder | Content |
|---|---|
| `results/audit/` | `dataset_quality`, `leakage_audit`, `cross_dataset_overlap`, `feature_correlations`, `feature_units` |
| `results/base_classifiers/` | Stage 1 `fold_results__<ds>__<view>__stage1_base__none` (+ `predictions__...csv.gz`) |
| `results/ensembles/` | Stage 2 `fold_results__<ds>__<view>__stage2_ensemble__none` |
| `results/feature_selection/` | Stage 3: `selection_folds__<ds>__<view>`, `ga_fitness_history__`, `ga_lambda_search__`, `mi_scores__`, `mi_k_curve__`, `feature_selection_report`, `feature_selection_unit_frequency` |
| `results/reduced_datasets/` | Stage 4 `fold_results__<ds>__<view>__stage4_{base,ensemble}__{mi,ga}` and `fulldata_selection_summary__` |
| `results/comparisons/` | `summary_all_models`, `best_model_per_dataset`, `ensemble_vs_best_base`, `original_vs_reduced_*`, `result_tables_1_to_4__vNNN.xlsx`, `summary_report` |
| `results/advanced/` | GA-adaptive-stacking runs and `advanced_vs_baselines` |
| `results/plots/` | PNG figures |
| `results/logs/` | `run_manifest__<run_id>.json` (config, library versions, dataset SHA-256), run logs, `model_errors__...` if a model failed |
| `datasets/processed/` | cleaned, training-ready CSV + `*_schema.json` (no fitted statistics) |
| `datasets/reduced/` | MI/GA-reduced datasets, selection fitted on ALL rows (documentation only, **never evaluate on them**) |

`stage` values: `stage1_base`, `stage2_ensemble`, `stage4_base`, `stage4_ensemble`, `advanced`, `adv_ref_base`, `adv_ref_ensemble`.
`fs_method`: `none` | `mi` | `ga`.   `view`: `as_provided` | `leakage_controlled`.

## `fold_results__*` (one row = one model on one outer test fold)

`run_id, profile, config_hash, dataset_id, view, fs_method, repeat, fold, seed, n_train, n_test, n_units_total, n_units_selected, n_cols_total, n_cols_selected,
stage, model, model_family, accuracy, precision, recall, f1, balanced_accuracy, mcc, specificity, tn, fp, fn, tp, roc_auc, pr_auc, brier,
tune_time_s, fit_time_s, predict_time_s, predict_ms_per_row, best_params (JSON), complexity, complexity_unit, n_encoded_features`

* positive class = 1 (screening-positive). `predict_time_s` = time of `predict` on the test fold. `fit_time_s` = refit with the tuned parameters on the training fold;
  `tune_time_s` = inner-CV grid search (for voting/averaging/stacking: sum of the members' tuning times).
* `complexity` units differ by family (`complexity_unit`: tree nodes / parameters / support vectors / stored samples / sum of member sizes).
* Hard voting has no probabilities: its `roc_auc` uses the vote share (coarse).

## `predictions__*.csv.gz`
`dataset_id, view, stage, fs_method, model, repeat, fold, profile, row_idx, y_true, y_pred, y_score` (row_idx = position in the cleaned dataset).

## `selection_folds__*`
`run_id, profile, dataset_id, view, method (mi|ga), repeat, fold, seed, outer_folds, outer_repeats, base_seed, n_units_total, n_units_selected, n_cols_total,
n_cols_selected, reduction_units_pct, reduction_cols_pct, selected_units (JSON list), inner_score, runtime_s, n_unique_evals, mi_k, ga_lambda, ga_generations_run, ga_best_fitness, ga_params`

Feature reduction % = (original - selected) / original x 100, reported for selection **units** (feature groups) and for **columns** (one-hot columns).

## Naming rules
* dataset ids `D1..`, views and stages exactly as above, models by their registry key (`KNN, SVM, LogReg, NaiveBayes, DecisionTree, hard_voting, soft_voting, weighted_soft_voting,
  prob_averaging, weighted_prob_averaging, bagging, random_forest, extra_trees, adaboost, gradient_boosting, xgboost, stacking_lr, stacking_rf, ga_adaptive_stacking`).
* new model -> add a `ModelSpec` (single estimator) in `src/base_models/registry.py` / `src/ensemble/*.py` or a builder in `src/ensemble/registry.py`; add its name to `configs/experiment.yaml`.
