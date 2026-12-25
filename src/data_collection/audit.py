"""Dataset validation, data-quality and TARGET-LEAKAGE audit (+ cross-dataset overlap check)."""
from __future__ import annotations

import itertools
import logging
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold, cross_val_predict

from src.data_collection.loader import DatasetBundle
from src.preprocessing.pipeline import make_pipeline
from src.utils.markdown import df_to_markdown

log = logging.getLogger("evoensemble")


# --------------------------------------------------------------------------- quality
def quality_row(b: DatasetBundle) -> Dict[str, Any]:
    X, y, sch = b.X, b.y, b.schema
    n = len(y)
    g = pd.Series(b.groups)
    sizes = g.value_counts()
    dup_ids = sizes[sizes > 1].index
    dup_rows = int(g.isin(dup_ids).sum())
    conflicting = int((pd.DataFrame({"g": b.groups, "y": y}).groupby("g")["y"].nunique() > 1).sum())
    outl, extreme = 0, 0
    for c in [c for c, t in sch.items() if t == "numeric"]:
        v = X[c].dropna().to_numpy(float)
        if len(v) < 4:
            continue
        q1, q3 = np.percentile(v, [25, 75])
        iqr = q3 - q1
        outl += int(((v < q1 - 1.5 * iqr) | (v > q3 + 1.5 * iqr)).sum())
        extreme += int(((v < q1 - 3 * iqr) | (v > q3 + 3 * iqr)).sum())
    age_col = b.meta.get("age_column")
    pos = int(y.sum())
    return {
        "dataset_id": b.dataset_id, "name": b.name, "population": b.meta.get("population", ""), "instrument": b.meta.get("instrument", ""),
        "label_type": b.meta.get("label_type", ""), "rows_raw": b.meta["rows_raw"], "rows_used": n,
        "feature_columns": b.n_columns, "selection_units": b.n_units,
        "n_binary": sum(t == "binary" for t in sch.values()), "n_numeric": sum(t == "numeric" for t in sch.values()),
        "n_categorical": sum(t == "categorical" for t in sch.values()),
        "missing_cells": int(X.isna().sum().sum()), "missing_pct": float(100 * X.isna().to_numpy().mean()),
        "duplicate_groups": int(len(dup_ids)), "duplicate_rows": dup_rows, "duplicate_pct": float(100 * dup_rows / n),
        "duplicate_groups_conflicting_label": conflicting,
        "positives": pos, "negatives": n - pos, "positive_rate": pos / n, "imbalance_ratio": max(pos, n - pos) / max(1, min(pos, n - pos)),
        "numeric_outliers_iqr1.5": outl, "numeric_outliers_iqr3": extreme,
        "age_min": float(X[age_col].min()) if age_col in X.columns else np.nan,
        "age_max": float(X[age_col].max()) if age_col in X.columns else np.nan,
        "range_violations": str(b.meta.get("range_violations", {})), "constant_columns_dropped": ",".join(b.meta.get("constant_columns_dropped", [])),
        "id_columns_dropped": ",".join(b.meta.get("id_columns_dropped", [])), "source_file": b.meta["source_file"], "sha256": b.meta["sha256"],
    }


# --------------------------------------------------------------------------- leakage
def _probe_cv(b: DatasetBundle, columns: List[str], seed: int, n_splits: int = 5) -> Dict[str, float]:
    if not columns:
        return {"f1": np.nan, "roc_auc": np.nan, "n": 0}
    splits = list(StratifiedGroupKFold(n_splits, shuffle=True, random_state=seed).split(np.zeros(len(b.y)), b.y, b.groups))
    pipe = make_pipeline(LogisticRegression(max_iter=2000), columns, b.schema, "scaled")
    proba = cross_val_predict(pipe, b.X, b.y, cv=splits, method="predict_proba")[:, 1]
    return {"f1": float(f1_score(b.y, (proba >= 0.5).astype(int), zero_division=0)),
            "roc_auc": float(roc_auc_score(b.y, proba)), "n": len(columns)}


def leakage_audit(b: DatasetBundle, seed: int = 42) -> Dict[str, Any]:
    y, items = b.y, b.item_cols
    out: Dict[str, Any] = {"dataset_id": b.dataset_id, "n_item_cols": len(items), "item_cols": ",".join(items),
                           "score_like_cols": ",".join(b.score_like_cols)}
    if items:
        S = b.X[items].to_numpy(float).sum(axis=1)
        best_t, best_acc = 0, -1.0
        for t in range(0, len(items) + 2):
            acc = float(((S >= t).astype(int) == y).mean())
            if acc > best_acc + 1e-12:
                best_t, best_acc = t, acc
        sep = bool(S[y == 1].min() > S[y == 0].max()) if (y == 1).any() and (y == 0).any() else False
        out.update(best_item_sum_threshold=best_t, threshold_rule_agreement=best_acc, separable_by_item_sum=sep)
    else:
        out.update(best_item_sum_threshold=np.nan, threshold_rule_agreement=np.nan, separable_by_item_sum=False)
    excluded = set(items) | set(b.score_like_cols)
    non_items = [c for c in b.X.columns if c not in excluded]
    for tag, cols in (("items_only", items), ("non_item_features", non_items), ("all_features", list(b.X.columns))):
        r = _probe_cv(b, cols, seed)
        out[f"probe_{tag}_f1"], out[f"probe_{tag}_auc"], out[f"probe_{tag}_n_cols"] = r["f1"], r["roc_auc"], r["n"]
    aucs = {}
    for c in b.X.columns:
        if b.schema[c] == "categorical" or b.X[c].nunique() < 2:
            continue
        v = b.X[c].astype(float)
        try:
            aucs[c] = float(roc_auc_score(y, v.fillna(v.median())))
        except ValueError:
            continue
    if aucs:
        cbest = max(aucs, key=lambda k: abs(aucs[k] - 0.5))
        out["max_single_feature"], out["max_single_feature_auc"] = cbest, max(aucs[cbest], 1 - aucs[cbest])
    pos_rate = float(y.mean())
    out["positive_rate"] = pos_rate
    out["trivial_all_positive_f1"] = 2 * pos_rate / (1 + pos_rate)       # F1 of predicting "positive" for everybody
    out["majority_class_accuracy"] = max(pos_rate, 1 - pos_rate)
    out["risk_level"], out["verdict"] = _risk(out, b)
    return out


def _risk(o: Dict[str, Any], b: DatasetBundle):
    agree = o.get("threshold_rule_agreement", np.nan)
    if o["n_item_cols"] and not np.isnan(agree) and agree >= 0.999:
        return "CRITICAL", (f"label == (sum of {o['n_item_cols']} items >= {o['best_item_sum_threshold']}) for {agree:.1%} of rows: "
                            "the target is a deterministic function of the items. Scores on the as-provided view are circular.")
    if o["n_item_cols"] and not np.isnan(agree) and agree >= 0.95:
        return "HIGH", f"label follows an item-sum threshold for {agree:.1%} of rows; near-circular."
    if (o["n_item_cols"] and not np.isnan(agree) and agree >= 0.85) or o["score_like_cols"]:
        return "MEDIUM", (f"item-sum rule agrees on {agree:.1%} of rows" if o["n_item_cols"] else "") + \
               ("; clinical rating-scale columns present (diagnostic-instrument proxies)." if o["score_like_cols"] else ".")
    return "LOW", "no deterministic item rule found."


def correlated_pairs(b: DatasetBundle, threshold: float = 0.9, top: int = 10) -> pd.DataFrame:
    X = b.X.copy()
    for c in X.columns:
        if b.schema[c] == "categorical":
            X[c] = pd.factorize(X[c])[0]
    corr = X.astype(float).corr().abs()
    pairs = []
    cols = list(corr.columns)
    for i, j in itertools.combinations(range(len(cols)), 2):
        r = corr.iat[i, j]
        if not np.isnan(r) and r >= threshold:
            pairs.append((cols[i], cols[j], float(r)))
    pairs.sort(key=lambda t: -t[2])
    return pd.DataFrame([{"dataset_id": b.dataset_id, "feature_a": a, "feature_b": c, "abs_pearson_r": r} for a, c, r in pairs[:top]],
                        columns=["dataset_id", "feature_a", "feature_b", "abs_pearson_r"])


def _key_frame(b: DatasetBundle) -> Optional[pd.DataFrame]:
    age, sex = b.meta.get("age_column"), b.meta.get("sex_column")
    if len(b.item_cols) != 10 or age not in b.X.columns or sex not in b.X.columns:
        return None
    k = pd.DataFrame({f"A{i + 1}": b.X[c].to_numpy() for i, c in enumerate(b.item_cols)})
    k["age"], k["sex"], k["y"] = b.X[age].to_numpy(), b.X[sex].to_numpy(), b.y
    return k


def cross_dataset_overlap(bundles: Dict[str, DatasetBundle]) -> pd.DataFrame:
    """Share of rows of dataset A whose (items, age, sex, label) key also occurs in dataset B (same age unit only).
    An UPPER bound for true duplicates: chance collisions are possible among short binary patterns."""
    keys = {d: _key_frame(b) for d, b in bundles.items()}
    rows = []
    for a, b in itertools.combinations(bundles, 2):
        if keys[a] is None or keys[b] is None or bundles[a].meta.get("age_unit") != bundles[b].meta.get("age_unit"):
            continue
        ta = set(map(tuple, keys[a].astype(float).round(3).to_numpy().tolist()))
        tb = set(map(tuple, keys[b].astype(float).round(3).to_numpy().tolist()))
        fa = keys[a].astype(float).round(3).apply(tuple, axis=1).isin(tb).mean()
        fb = keys[b].astype(float).round(3).apply(tuple, axis=1).isin(ta).mean()
        rows.append({"dataset_a": a, "dataset_b": b, "age_unit": bundles[a].meta.get("age_unit"), "rows_a": len(keys[a]), "rows_b": len(keys[b]),
                     "shared_distinct_keys": len(ta & tb), "frac_rows_a_in_b": float(fa), "frac_rows_b_in_a": float(fb),
                     "interpretation": "POSSIBLE OVERLAP - verify source before treating as independent" if max(fa, fb) >= 0.10 else "low"})
    return pd.DataFrame(rows, columns=["dataset_a", "dataset_b", "age_unit", "rows_a", "rows_b", "shared_distinct_keys",
                                       "frac_rows_a_in_b", "frac_rows_b_in_a", "interpretation"])


def units_table(bundles: Dict[str, DatasetBundle]) -> pd.DataFrame:
    rows = []
    for d, b in bundles.items():
        for u, cols in b.units.items():
            rows.append({"dataset_id": d, "unit": u, "n_columns": len(cols), "columns": ";".join(cols) if len(cols) <= 6 else ";".join(cols[:6]) + ";..."})
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- orchestration
def run_audit(bundles: Dict[str, DatasetBundle], store, seed: int, reports_dir: Path, run_id: str) -> Dict[str, pd.DataFrame]:
    quality = pd.DataFrame([quality_row(b) for b in bundles.values()])
    leak = pd.DataFrame([leakage_audit(b, seed) for b in bundles.values()])
    corr = pd.concat([correlated_pairs(b) for b in bundles.values()], ignore_index=True)
    overlap = cross_dataset_overlap(bundles)
    units = units_table(bundles)
    for name, df in (("dataset_quality", quality), ("leakage_audit", leak), ("feature_correlations", corr),
                     ("cross_dataset_overlap", overlap), ("feature_units", units)):
        store.save_df(df, "audit", name)
    md = render_report(quality, leak, overlap, corr, run_id)
    Path(reports_dir).mkdir(parents=True, exist_ok=True)
    store.root.parent.joinpath("reports")
    path = store.save_text(md, "audit", "dataset_audit_report")
    (Path(reports_dir) / f"dataset_audit_report__{run_id}.md").write_text(md, encoding="utf-8")
    log.info("audit report: %s", path)
    return {"quality": quality, "leakage": leak, "correlations": corr, "overlap": overlap, "units": units}


def render_report(quality, leak, overlap, corr, run_id: str) -> str:
    q = quality[["dataset_id", "population", "rows_used", "feature_columns", "selection_units", "missing_pct", "duplicate_pct",
                 "positive_rate", "imbalance_ratio", "age_min", "age_max"]]
    lk = leak[["dataset_id", "risk_level", "best_item_sum_threshold", "threshold_rule_agreement", "probe_items_only_f1",
               "probe_non_item_features_f1", "probe_non_item_features_auc", "probe_all_features_f1", "trivial_all_positive_f1",
               "majority_class_accuracy", "max_single_feature", "max_single_feature_auc"]]
    lines = [f"# Dataset audit report  (run {run_id})", "",
             "> Research screening prototype - not a clinical decision tool. All numbers are computed from the supplied files.", "",
             "## 1. Data quality", df_to_markdown(q), "",
             "## 2. Target-leakage / circularity audit  (KEY FINDING)", df_to_markdown(lk), "",
             "`threshold_rule_agreement` = accuracy of the rule *label = (sum of A1..A10 >= t)*.  `probe_*` = 5-fold grouped-CV logistic regression "
             "on items only / without items / everything.  `trivial_all_positive_f1` = F1 you get by predicting *positive for everybody* - compare any F1 "
             "against it (with a majority-positive class a high F1 can mean no skill); always read AUC / balanced accuracy / MCC too.", ""]
    for _, r in leak.iterrows():
        lines.append(f"* **{r['dataset_id']} - {r['risk_level']}**: {r['verdict']}")
    lines += ["", "## 3. Cross-dataset overlap (same age unit)", df_to_markdown(overlap), "",
              "Overlap fractions are upper bounds (short binary patterns can collide by chance). Treat flagged pairs as non-independent until the source is checked.", "",
              "## 4. Highly correlated feature pairs (|r| >= 0.9)", df_to_markdown(corr) if len(corr) else "_none_", ""]
    return "\n".join(lines)
