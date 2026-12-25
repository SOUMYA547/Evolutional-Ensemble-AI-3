"""Training-side evaluator shared by MI k-selection, GA fitness and lambda tuning.

It only ever sees the TRAINING rows of the current outer fold (split further into inner folds) - never test rows or test labels.
Results are cached per unit-subset, so repeated candidates (frequent in a GA) cost nothing.
"""
from __future__ import annotations

from typing import Dict, List, Sequence, Tuple

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import balanced_accuracy_score, f1_score, matthews_corrcoef

from src.base_models.registry import BASE_SPECS, build_pipeline

METRICS = {
    "f1": lambda y, p: f1_score(y, p, zero_division=0),
    "balanced_accuracy": balanced_accuracy_score,
    "mcc": matthews_corrcoef,
}


class UnitEvaluator:
    def __init__(self, X: pd.DataFrame, y: np.ndarray, schema: Dict[str, str], units: Dict[str, List[str]],
                 splits, model_name: str = "LogReg", seed: int = 0, metric: str = "f1"):
        self.X = X.reset_index(drop=True)
        self.y = np.asarray(y)
        self.schema, self.units = schema, units
        self.model_name, self.seed, self.metric = model_name, seed, metric
        self.metric_fn = METRICS[metric]
        self.spec = BASE_SPECS[model_name]
        self.folds = [(self.X.iloc[tr], self.y[tr], self.X.iloc[va], self.y[va]) for tr, va in splits]
        self.cache: Dict[frozenset, Tuple[float, float]] = {}
        self.n_evals = 0

    def columns(self, unit_names: Sequence[str]) -> List[str]:
        wanted = {c for u in unit_names for c in self.units[u]}
        return [c for c in self.X.columns if c in wanted]

    def score(self, unit_names: Sequence[str]) -> Tuple[float, float]:
        """(mean, std) of the chosen metric over the inner folds for this unit subset."""
        key = frozenset(unit_names)
        if key in self.cache:
            return self.cache[key]
        cols = self.columns(unit_names)
        pipe0 = build_pipeline(self.spec, cols, self.schema, self.seed)
        vals = []
        for Xt, yt, Xv, yv in self.folds:
            try:
                m = clone(pipe0).fit(Xt, yt)
                vals.append(float(self.metric_fn(yv, m.predict(Xv))))
            except Exception:
                vals.append(0.0)
        res = (float(np.mean(vals)), float(np.std(vals)))
        self.cache[key] = res
        self.n_evals += 1
        return res
