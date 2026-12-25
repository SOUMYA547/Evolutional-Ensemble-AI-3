"""Single entry point used by Stage 3: feature selection on TRAINING rows only."""
from __future__ import annotations

from typing import Any, Dict, List

import numpy as np
import pandas as pd

from src.feature_selection.evaluator import UnitEvaluator
from src.feature_selection.genetic_algorithm import select_ga
from src.feature_selection.mutual_information import select_mi
from src.preprocessing.splits import inner_splits


def select_units_for_fold(method: str, X_tr: pd.DataFrame, y_tr: np.ndarray, g_tr: np.ndarray, schema: Dict[str, str],
                          units: Dict[str, List[str]], cfg: Dict[str, Any], seed: int) -> Dict[str, Any]:
    """Run MI or GA selection. Inputs are the TRAINING rows of one outer fold - the function has no access to test data."""
    fs = cfg["feature_selection"]
    metric = fs.get("fitness_metric", "f1")
    splits = inner_splits(y_tr, g_tr, cfg["inner_folds"], seed)
    evaluator = UnitEvaluator(X_tr, y_tr, schema, units, splits, fs.get("fitness_model", "LogReg"), seed, metric)
    if method == "mi":
        res = select_mi(evaluator, X_tr, y_tr, schema, units, fs["mi"], seed)
    elif method == "ga":
        res = select_ga(evaluator, X_tr, y_tr, g_tr, schema, units, fs["ga"], cfg["inner_folds"],
                        fs.get("fitness_model", "LogReg"), metric, seed)
    else:
        raise ValueError(f"unknown feature selection method '{method}'")
    res["n_units_selected"] = len(res["units"])
    res["n_cols_selected"] = len(evaluator.columns(res["units"]))
    return res
