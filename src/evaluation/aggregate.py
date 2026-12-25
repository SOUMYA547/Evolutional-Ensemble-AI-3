"""Load fold-level results, summarise (mean +/- std over outer folds) and build Tables 1-4."""
from __future__ import annotations

import re
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from src.base_models.registry import BASE_SPECS
from src.ensemble.registry import ENSEMBLE_DISPLAY
from src.evaluation.metrics import METRIC_COLUMNS

RESULT_SUBDIRS = ["base_classifiers", "ensembles", "reduced_datasets", "advanced"]
TABLE_METRICS = ["f1", "accuracy", "precision", "recall", "roc_auc", "balanced_accuracy", "mcc"]
MODEL_DISPLAY = {**{n: s.display for n, s in BASE_SPECS.items()}, **ENSEMBLE_DISPLAY, "ga_adaptive_stacking": "GA-Adaptive Stacking"}
TABLE1_ORDER = ["KNN", "SVM", "LogReg", "NaiveBayes", "DecisionTree"]
TABLE2_ORDER = ["hard_voting", "soft_voting", "weighted_soft_voting", "prob_averaging", "bagging", "random_forest", "adaboost",
                "gradient_boosting", "stacking_lr", "weighted_prob_averaging", "extra_trees", "xgboost", "stacking_rf"]
VIEW_SHORT = {"as_provided": "asprov", "leakage_controlled": "leakctl"}


def load_tables(store, subdirs: List[str], prefix: str, profile: Optional[str] = None) -> Tuple[pd.DataFrame, Optional[str]]:
    """Read every versioned ``<prefix>*__vNNN.csv`` and keep, per file stem, the newest version of the chosen profile
    (default: the profile of the most recent run) -> never silently mixes profiles."""
    rx = re.compile(rf"^({re.escape(prefix)}.+)__v(\d+)\.csv(?:\.gz)?$")
    frames = []
    for sd in subdirs:
        for p in store.dir(sd).iterdir():
            m = rx.match(p.name)
            if m:
                df = pd.read_csv(p)
                df["__stem"], df["__version"] = m.group(1), int(m.group(2))
                frames.append(df)
    if not frames:
        return pd.DataFrame(), None
    allf = pd.concat(frames, ignore_index=True)
    if profile is None:
        profile = str(allf.sort_values("run_id").iloc[-1]["profile"]) if "run_id" in allf.columns else str(allf.iloc[-1]["profile"])
    sub = allf[allf["profile"] == profile]
    keep = sub.groupby("__stem")["__version"].transform("max") == sub["__version"]
    return sub[keep].reset_index(drop=True), profile


def load_fold_results(store, profile: Optional[str] = None) -> Tuple[pd.DataFrame, Optional[str]]:
    return load_tables(store, RESULT_SUBDIRS, "fold_results__", profile)


def summarize(df: pd.DataFrame) -> pd.DataFrame:
    keys = ["dataset_id", "view", "stage", "fs_method", "model", "model_family"]
    agg = {m: ["mean", "std"] for m in METRIC_COLUMNS if m in df.columns}
    agg.update({"fit_time_s": ["mean", "std"], "predict_time_s": ["mean"], "predict_ms_per_row": ["mean"], "tune_time_s": ["mean"],
                "complexity": ["mean"], "n_cols_selected": ["mean"], "n_units_selected": ["mean"], "fold": ["count"]})
    g = df.groupby(keys).agg(agg)
    g.columns = [f"{a}_{b}" for a, b in g.columns]
    g = g.rename(columns={"fold_count": "n_folds"}).reset_index()
    return g


def _short(view: str) -> str:
    return VIEW_SHORT.get(view, view[:8])


def metric_table(summary: pd.DataFrame, metric: str, stage: str, fs: str, view: str, order: List[str], numeric: bool = False) -> pd.DataFrame:
    s = summary[(summary.stage == stage) & (summary.fs_method == fs) & (summary.view == view)]
    if s.empty or f"{metric}_mean" not in s.columns:
        return pd.DataFrame()
    models = [m for m in order if m in set(s.model)] + sorted(set(s.model) - set(order))
    out = {}
    for m in models:
        sm = s[s.model == m].set_index("dataset_id")
        if numeric:
            out[MODEL_DISPLAY.get(m, m)] = sm[f"{metric}_mean"]
        else:
            out[MODEL_DISPLAY.get(m, m)] = sm.apply(lambda r: f"{r[f'{metric}_mean']:.3f} ± {0 if np.isnan(r[f'{metric}_std']) else r[f'{metric}_std']:.3f}", axis=1)
    df = pd.DataFrame(out)
    df.index.name = "Dataset"
    return df


def build_tables(summary: pd.DataFrame) -> Dict[str, pd.DataFrame]:
    """TABLE 1 (base) / 2 (ensembles) / 3 (base, reduced) / 4 (ensembles, reduced) for every view, fs method and metric."""
    tables: Dict[str, pd.DataFrame] = {}
    views = sorted(summary.view.unique()) if len(summary) else []
    for view in views:
        for metric in TABLE_METRICS:
            t = metric_table(summary, metric, "stage1_base", "none", view, TABLE1_ORDER)
            if len(t):
                tables[f"T1_{_short(view)}_{metric}"] = t
            t = metric_table(summary, metric, "stage2_ensemble", "none", view, TABLE2_ORDER)
            if len(t):
                tables[f"T2_{_short(view)}_{metric}"] = t
            for fs in ("mi", "ga"):
                t = metric_table(summary, metric, "stage4_base", fs, view, TABLE1_ORDER)
                if len(t):
                    tables[f"T3_{_short(view)}_{fs}_{metric}"] = t
                t = metric_table(summary, metric, "stage4_ensemble", fs, view, TABLE2_ORDER)
                if len(t):
                    tables[f"T4_{_short(view)}_{fs}_{metric}"] = t
    return tables


def best_models(summary: pd.DataFrame, metric: str = "f1") -> pd.DataFrame:
    """Best model (highest mean metric; ties -> faster fit) per dataset / view / stage / feature-selection method."""
    rows = []
    for (ds, view, stage, fs), g in summary.groupby(["dataset_id", "view", "stage", "fs_method"]):
        g = g.sort_values([f"{metric}_mean", "fit_time_s_mean"], ascending=[False, True])
        b = g.iloc[0]
        rows.append({"dataset_id": ds, "view": view, "stage": stage, "fs_method": fs, "best_model": b["model"], f"{metric}_mean": b[f"{metric}_mean"],
                     f"{metric}_std": b[f"{metric}_std"], "accuracy_mean": b["accuracy_mean"], "roc_auc_mean": b["roc_auc_mean"],
                     "balanced_accuracy_mean": b["balanced_accuracy_mean"], "mcc_mean": b["mcc_mean"], "n_models": len(g)})
    return pd.DataFrame(rows)


def base_vs_ensemble(summary: pd.DataFrame) -> pd.DataFrame:
    """Does the best ensemble beat the best individual classifier? (Stage 2 vs Stage 1, same folds)."""
    rows = []
    for (ds, view), g in summary[summary.fs_method == "none"].groupby(["dataset_id", "view"]):
        b = g[g.stage == "stage1_base"].sort_values("f1_mean", ascending=False)
        e = g[g.stage == "stage2_ensemble"].sort_values("f1_mean", ascending=False)
        if b.empty or e.empty:
            continue
        rows.append({"dataset_id": ds, "view": view, "best_base": b.iloc[0].model, "best_base_f1": b.iloc[0].f1_mean,
                     "best_ensemble": e.iloc[0].model, "best_ensemble_f1": e.iloc[0].f1_mean,
                     "delta_f1": e.iloc[0].f1_mean - b.iloc[0].f1_mean,
                     "ensemble_beats_base": bool(e.iloc[0].f1_mean > b.iloc[0].f1_mean + 1e-9)})
    return pd.DataFrame(rows)


def write_tables_xlsx(path, tables: Dict[str, pd.DataFrame]) -> None:
    readme = pd.DataFrame({"sheet": list(tables), "rows": [len(t) for t in tables.values()]})
    with pd.ExcelWriter(path, engine="openpyxl") as xw:
        pd.DataFrame({"info": ["EvoEnsemble-AI result tables (mean ± std over outer CV folds).",
                               "T1 base classifiers | T2 ensembles | T3 base on reduced data | T4 ensembles on reduced data.",
                               "Sheet name = table _ view _ [feature selection] _ metric. asprov = as-provided view, leakctl = leakage-controlled view.",
                               "Research screening prototype - not a clinical decision tool."]}).to_excel(xw, sheet_name="README", index=False)
        readme.to_excel(xw, sheet_name="INDEX", index=False)
        for name, t in tables.items():
            t.to_excel(xw, sheet_name=name[:31])
