"""Model interpretability: unit-level (grouped) permutation importance, plus an OPTIONAL SHAP summary.

Permutation importance here is indicative only: it uses ONE grouped hold-out split of the data.
SHAP is an optional extra (`pip install shap`); that code path is NOT covered by the test-suite.
"""
from __future__ import annotations

from typing import Any, Dict

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

from src.base_models.registry import BASE_SPECS, build_pipeline
from src.ensemble.registry import TREE_ENSEMBLE_SPECS
from src.preprocessing.splits import outer_splits


def unit_permutation_importance(bundle, model_name: str = "random_forest", seed: int = 42, n_repeats: int = 15) -> pd.DataFrame:
    specs = {**BASE_SPECS, **TREE_ENSEMBLE_SPECS}
    if model_name not in specs:
        raise ValueError(f"unknown model '{model_name}'")
    _, _, tr, te = outer_splits(bundle.y, bundle.groups, 5, 1, seed)[0]
    X_tr, y_tr = bundle.X.iloc[tr].reset_index(drop=True), bundle.y[tr]
    X_te, y_te = bundle.X.iloc[te].reset_index(drop=True), bundle.y[te]
    pipe = build_pipeline(specs[model_name], list(bundle.X.columns), bundle.schema, seed).fit(X_tr, y_tr)
    base = f1_score(y_te, pipe.predict(X_te), zero_division=0)
    rng = np.random.default_rng(seed)
    rows = []
    for unit, cols in bundle.units.items():
        drops = []
        for _ in range(n_repeats):
            Xp = X_te.copy()
            perm = rng.permutation(len(Xp))
            Xp[cols] = X_te[cols].to_numpy()[perm]               # all columns of a unit are permuted jointly
            drops.append(base - f1_score(y_te, pipe.predict(Xp), zero_division=0))
        rows.append({"dataset_id": bundle.dataset_id, "view": bundle.view, "model": model_name, "unit": unit, "n_columns": len(cols),
                     "importance_f1_drop_mean": float(np.mean(drops)), "importance_f1_drop_std": float(np.std(drops)), "baseline_f1": float(base)})
    return pd.DataFrame(rows).sort_values("importance_f1_drop_mean", ascending=False).reset_index(drop=True)


def shap_summary(bundle, model_name: str = "random_forest", seed: int = 42, out_png=None) -> Any:
    """OPTIONAL. Tree-model SHAP summary on one grouped hold-out split. Requires the `shap` package."""
    try:
        import shap
        import matplotlib.pyplot as plt
    except ImportError as exc:                                    # pragma: no cover
        raise ImportError("SHAP is optional: pip install shap") from exc
    specs = {**BASE_SPECS, **TREE_ENSEMBLE_SPECS}
    _, _, tr, te = outer_splits(bundle.y, bundle.groups, 5, 1, seed)[0]
    pipe = build_pipeline(specs[model_name], list(bundle.X.columns), bundle.schema, seed).fit(bundle.X.iloc[tr], bundle.y[tr])
    Xt = pipe.named_steps["prep"].transform(bundle.X.iloc[te])
    names = list(pipe.named_steps["prep"].get_feature_names_out())
    explainer = shap.TreeExplainer(pipe.named_steps["clf"])
    values = explainer.shap_values(Xt)
    values = values[1] if isinstance(values, list) else (values[..., 1] if getattr(values, "ndim", 2) == 3 else values)
    shap.summary_plot(values, Xt, feature_names=names, show=False)
    if out_png:
        plt.savefig(out_png, dpi=140, bbox_inches="tight")
        plt.close()
    return values
