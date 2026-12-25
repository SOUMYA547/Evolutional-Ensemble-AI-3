"""METHOD 1 - Mutual Information (filter) feature selection with training-only k selection.

1. MI between every column and the target (sklearn estimators; binary/categorical = discrete, numeric = k-NN estimator)
2. a selection unit (feature group) scores the MAX MI of its columns
3. units are ranked; the number of units k is chosen by inner-CV on the TRAINING fold only
"""
from __future__ import annotations

import time
from typing import Any, Dict, List

import numpy as np
import pandas as pd
from sklearn.feature_selection import mutual_info_classif

from src.feature_selection.evaluator import UnitEvaluator


def column_mi(X: pd.DataFrame, y: np.ndarray, schema: Dict[str, str], seed: int, n_neighbors: int = 3) -> pd.Series:
    cols = list(X.columns)
    arr = np.zeros((len(X), len(cols)), dtype=float)
    discrete = np.zeros(len(cols), dtype=bool)
    for j, c in enumerate(cols):
        s = X[c]
        if schema[c] == "categorical":
            arr[:, j] = pd.factorize(s.astype("object").fillna("__missing__"))[0]
            discrete[j] = True
        else:
            v = s.astype(float).to_numpy()
            if np.isnan(v).any():
                fill = np.nanmedian(v) if not np.isnan(v).all() else 0.0
                v = np.where(np.isnan(v), fill, v)
            arr[:, j] = v
            discrete[j] = schema[c] == "binary"
    mi = mutual_info_classif(arr, y, discrete_features=discrete, n_neighbors=n_neighbors, random_state=seed)
    return pd.Series(mi, index=cols)


def unit_scores(X, y, schema, units, seed, n_neighbors=3) -> pd.DataFrame:
    cmi = column_mi(X, y, schema, seed, n_neighbors)
    rows = [{"unit": u, "mi_score": float(cmi[cols].max()), "n_columns": len(cols)} for u, cols in units.items()]
    df = pd.DataFrame(rows).sort_values(["mi_score", "unit"], ascending=[False, True]).reset_index(drop=True)
    df["rank"] = np.arange(1, len(df) + 1)
    return df


def _k_candidates(n_units: int) -> List[int]:
    if n_units <= 30:
        return list(range(1, n_units + 1))
    ks = sorted(set([1, 2, 3, 4, 5, 6, 8, 10, 12, 15, 20, 25, 30, 40, 50, n_units]))
    return [k for k in ks if k <= n_units]


def select_mi(evaluator: UnitEvaluator, X: pd.DataFrame, y: np.ndarray, schema, units, mi_cfg: Dict[str, Any],
              seed: int) -> Dict[str, Any]:
    t0 = time.perf_counter()
    scores = unit_scores(X, y, schema, units, seed, int(mi_cfg.get("n_neighbors", 3)))
    ranked = scores["unit"].tolist()
    curve = []
    for k in _k_candidates(len(ranked)):
        mean, std = evaluator.score(ranked[:k])
        curve.append({"k": k, "inner_score_mean": mean, "inner_score_std": std})
    curve_df = pd.DataFrame(curve)
    best_mean = curve_df["inner_score_mean"].max()
    if mi_cfg.get("k_rule", "best") == "one_se":
        row_best = curve_df.loc[curve_df["inner_score_mean"].idxmax()]
        se = row_best["inner_score_std"] / np.sqrt(max(1, len(evaluator.folds)))
        ok = curve_df[curve_df["inner_score_mean"] >= best_mean - se]
    else:
        ok = curve_df[curve_df["inner_score_mean"] >= best_mean - 1e-12]
    k = int(ok["k"].min())              # parsimony on ties: fewest units
    return {"method": "mi", "units": ranked[:k], "k": k, "scores": scores, "k_curve": curve_df,
            "inner_score": float(curve_df.loc[curve_df["k"] == k, "inner_score_mean"].iloc[0]),
            "runtime_s": time.perf_counter() - t0, "n_unique_evals": evaluator.n_evals}
