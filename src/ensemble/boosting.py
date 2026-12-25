"""Boosting family: sequential learners, each one correcting the errors of the previous ones."""
from __future__ import annotations

import importlib.util

from sklearn.ensemble import AdaBoostClassifier, GradientBoostingClassifier
from sklearn.tree import DecisionTreeClassifier

from src.base_models.registry import ModelSpec

XGBOOST_AVAILABLE = importlib.util.find_spec("xgboost") is not None


def _xgb(seed: int):
    from xgboost import XGBClassifier
    return XGBClassifier(n_estimators=150, max_depth=3, learning_rate=0.1, subsample=0.9, colsample_bytree=0.9,
                         eval_metric="logloss", tree_method="hist", n_jobs=1, random_state=seed, verbosity=0)


BOOSTING_SPECS = {
    "adaboost": ModelSpec(
        "adaboost", "boosting", "AdaBoost",
        lambda s: AdaBoostClassifier(estimator=DecisionTreeClassifier(max_depth=1, random_state=s), n_estimators=100,
                                     learning_rate=1.0, random_state=s), prep="tree",
        grids={"small": {"clf__n_estimators": [50, 150], "clf__learning_rate": [0.1, 1.0]},
               "medium": {"clf__n_estimators": [50, 100, 200], "clf__learning_rate": [0.05, 0.1, 0.5, 1.0],
                          "clf__estimator__max_depth": [1, 2]}}),
    "gradient_boosting": ModelSpec(
        "gradient_boosting", "boosting", "Gradient Boosting",
        lambda s: GradientBoostingClassifier(n_estimators=100, learning_rate=0.1, max_depth=3, random_state=s), prep="tree",
        grids={"small": {"clf__learning_rate": [0.05, 0.1], "clf__max_depth": [2, 3]},
               "medium": {"clf__n_estimators": [100, 200], "clf__learning_rate": [0.03, 0.1], "clf__max_depth": [2, 3, 4],
                          "clf__subsample": [0.8, 1.0]}}),
}
if XGBOOST_AVAILABLE:
    BOOSTING_SPECS["xgboost"] = ModelSpec(
        "xgboost", "boosting", "XGBoost", _xgb, prep="tree",
        grids={"small": {"clf__max_depth": [2, 4], "clf__learning_rate": [0.05, 0.1]},
               "medium": {"clf__n_estimators": [100, 250], "clf__max_depth": [2, 3, 5], "clf__learning_rate": [0.03, 0.1],
                          "clf__subsample": [0.8, 1.0]}})
