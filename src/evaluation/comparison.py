"""Original-vs-reduced comparison, feature-selection report and advanced-extension comparison."""
from __future__ import annotations

import itertools
import json
from typing import Dict, List

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

PAIR_KEYS = ["dataset_id", "view", "model", "repeat", "fold"]
DELTA_METRICS = ["f1", "accuracy", "balanced_accuracy", "roc_auc", "mcc", "fit_time_s", "predict_time_s", "complexity"]


def _wilcoxon_p(x: np.ndarray) -> float:
    x = np.asarray(x, float)
    x = x[~np.isnan(x)]
    if len(x) < 6 or np.allclose(x, 0):
        return float("nan")
    try:
        return float(wilcoxon(x, zero_method="zsplit").pvalue)
    except ValueError:
        return float("nan")


def paired_original_vs_reduced(df: pd.DataFrame) -> pd.DataFrame:
    orig = df[(df.fs_method == "none") & df.stage.isin(["stage1_base", "stage2_ensemble"])]
    red = df[df.fs_method.isin(["mi", "ga"]) & df.stage.isin(["stage4_base", "stage4_ensemble"])]
    if orig.empty or red.empty:
        return pd.DataFrame()
    cols = DELTA_METRICS + ["n_cols_selected", "n_units_selected", "n_cols_total", "n_units_total"]
    m = red[PAIR_KEYS + ["fs_method", "stage"] + cols].merge(orig[PAIR_KEYS + cols], on=PAIR_KEYS, suffixes=("_red", "_orig"))
    for c in DELTA_METRICS:
        m[f"delta_{c}"] = m[f"{c}_red"] - m[f"{c}_orig"]
    m["reduction_cols_pct"] = 100.0 * (1 - m["n_cols_selected_red"] / m["n_cols_total_orig"])
    m["reduction_units_pct"] = 100.0 * (1 - m["n_units_selected_red"] / m["n_units_total_orig"])
    return m


def summarize_pairs(pairs: pd.DataFrame) -> pd.DataFrame:
    if pairs.empty:
        return pd.DataFrame()
    rows = []
    for (ds, view, fs, stage, model), g in pairs.groupby(["dataset_id", "view", "fs_method", "stage", "model"]):
        rows.append({"dataset_id": ds, "view": view, "fs_method": fs, "stage": stage, "model": model, "n_pairs": len(g),
                     "f1_orig_mean": g.f1_orig.mean(), "f1_red_mean": g.f1_red.mean(), "delta_f1_mean": g.delta_f1.mean(),
                     "delta_f1_std": g.delta_f1.std(), "f1_orig_std": g.f1_orig.std(), "f1_red_std": g.f1_red.std(),
                     "delta_accuracy_mean": g.delta_accuracy.mean(), "delta_balanced_accuracy_mean": g.delta_balanced_accuracy.mean(),
                     "delta_roc_auc_mean": g.delta_roc_auc.mean(), "delta_mcc_mean": g.delta_mcc.mean(),
                     "delta_fit_time_s_mean": g.delta_fit_time_s.mean(), "delta_predict_time_s_mean": g.delta_predict_time_s.mean(),
                     "delta_complexity_mean": g.delta_complexity.mean(), "reduction_cols_pct": g.reduction_cols_pct.mean(),
                     "reduction_units_pct": g.reduction_units_pct.mean(), "wilcoxon_p_f1": _wilcoxon_p(g.delta_f1.to_numpy())})
    return pd.DataFrame(rows)


def family_level(pair_summary: pd.DataFrame) -> pd.DataFrame:
    """One row per dataset / view / feature-selection method / stage: averages over all models."""
    if pair_summary.empty:
        return pd.DataFrame()
    g = pair_summary.groupby(["dataset_id", "view", "fs_method", "stage"])
    out = g.agg(n_models=("model", "count"), mean_delta_f1=("delta_f1_mean", "mean"), share_models_improved=("delta_f1_mean", lambda s: float((s > 1e-9).mean())),
                mean_delta_accuracy=("delta_accuracy_mean", "mean"), mean_delta_roc_auc=("delta_roc_auc_mean", "mean"),
                mean_delta_fit_time_s=("delta_fit_time_s_mean", "mean"), mean_delta_predict_time_s=("delta_predict_time_s_mean", "mean"),
                mean_delta_complexity=("delta_complexity_mean", "mean"), reduction_cols_pct=("reduction_cols_pct", "mean"),
                reduction_units_pct=("reduction_units_pct", "mean"), mean_f1_std_orig=("f1_orig_std", "mean"), mean_f1_std_red=("f1_red_std", "mean")).reset_index()
    return out


# ----------------------------------------------------------------------------- feature selection report
def jaccard_stability(sets: List[set]) -> float:
    if len(sets) < 2:
        return float("nan")
    vals = [len(a & b) / len(a | b) if (a | b) else 1.0 for a, b in itertools.combinations(sets, 2)]
    return float(np.mean(vals))


def feature_selection_report(sel: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (ds, view, method), g in sel.groupby(["dataset_id", "view", "method"]):
        sets = [set(json.loads(s)) for s in g.selected_units]
        freq = pd.Series([u for s in sets for u in s]).value_counts() / len(sets)
        rows.append({"dataset_id": ds, "view": view, "method": method, "n_folds": len(g), "n_units_original": int(g.n_units_total.iloc[0]),
                     "n_cols_original": int(g.n_cols_total.iloc[0]), "n_units_selected_mean": g.n_units_selected.mean(),
                     "n_units_selected_min": int(g.n_units_selected.min()), "n_units_selected_max": int(g.n_units_selected.max()),
                     "n_cols_selected_mean": g.n_cols_selected.mean(), "reduction_units_pct_mean": g.reduction_units_pct.mean(),
                     "reduction_cols_pct_mean": g.reduction_cols_pct.mean(), "selection_time_s_mean": g.runtime_s.mean(),
                     "selection_time_s_total": g.runtime_s.sum(), "stability_jaccard": jaccard_stability(sets),
                     "units_selected_in_all_folds": ";".join(freq[freq >= 0.999].index), "units_selected_in_majority": ";".join(freq[freq >= 0.5].index),
                     "ga_lambda_mean": g.ga_lambda.mean() if method == "ga" else np.nan,
                     "ga_generations_run_mean": g.ga_generations_run.mean() if method == "ga" else np.nan,
                     "mi_k_mean": g.mi_k.mean() if method == "mi" else np.nan})
    return pd.DataFrame(rows)


def unit_frequency(sel: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (ds, view, method), g in sel.groupby(["dataset_id", "view", "method"]):
        sets = [set(json.loads(s)) for s in g.selected_units]
        for u, c in pd.Series([u for s in sets for u in s]).value_counts().items():
            rows.append({"dataset_id": ds, "view": view, "method": method, "unit": u, "selection_frequency": c / len(sets)})
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------------- advanced extension
def _best_by_mean(df: pd.DataFrame, metric="f1") -> str:
    return df.groupby("model")[metric].mean().idxmax()


def advanced_comparison(adv: pd.DataFrame, stage4: pd.DataFrame) -> pd.DataFrame:
    """GA-AWS vs best individual classifier, RF, AdaBoost, soft voting, stacking and the best feature-selected model (same outer folds).
    Comparators picked post hoc by mean test F1 are favourable to the baseline (conservative for GA-AWS)."""
    rows = []
    if adv.empty:
        return pd.DataFrame()
    for (ds, view, fs), g in adv.groupby(["dataset_id", "view", "fs_method"]):
        prop = g[g.stage == "advanced"].set_index(["repeat", "fold"])["f1"]
        if prop.empty:
            continue
        comps: Dict[str, pd.Series] = {}
        base = g[g.stage == "adv_ref_base"]
        if len(base):
            bm = _best_by_mean(base)
            comps[f"best individual classifier ({bm})"] = base[base.model == bm].set_index(["repeat", "fold"])["f1"]
        ens = g[g.stage == "adv_ref_ensemble"]
        for m in ens.model.unique():
            comps[f"{m}"] = ens[ens.model == m].set_index(["repeat", "fold"])["f1"]
        if not stage4.empty:
            s4 = stage4[(stage4.dataset_id == ds) & (stage4.view == view)]
            for method in ("mi", "ga"):
                sm = s4[s4.fs_method == method]
                if len(sm):
                    bm = _best_by_mean(sm)
                    comps[f"best feature-selected model ({method.upper()}: {bm})"] = sm[sm.model == bm].set_index(["repeat", "fold"])["f1"]
        for name, ser in comps.items():
            joined = pd.concat([prop.rename("adv"), ser.rename("ref")], axis=1).dropna()
            d = (joined.adv - joined.ref).to_numpy()
            rows.append({"dataset_id": ds, "view": view, "fs_method": fs, "comparator": name, "n_folds": len(joined),
                         "ga_aws_f1_mean": joined.adv.mean(), "comparator_f1_mean": joined.ref.mean(), "delta_f1_mean": d.mean() if len(d) else np.nan,
                         "folds_better": int((d > 1e-9).sum()), "folds_tied": int((np.abs(d) <= 1e-9).sum()), "folds_worse": int((d < -1e-9).sum()),
                         "wilcoxon_p": _wilcoxon_p(d)})
    return pd.DataFrame(rows)
