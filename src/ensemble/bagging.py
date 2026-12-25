"""Bagging family: bootstrap aggregation (parallel learners, variance reduction)."""
from __future__ import annotations

from sklearn.ensemble import BaggingClassifier, ExtraTreesClassifier, RandomForestClassifier
from sklearn.tree import DecisionTreeClassifier

from src.base_models.registry import ModelSpec

BAGGING_SPECS = {
    "bagging": ModelSpec(
        "bagging", "bagging", "Bagging",
        lambda s: BaggingClassifier(estimator=DecisionTreeClassifier(random_state=s), n_estimators=50, bootstrap=True,
                                    random_state=s, n_jobs=1), prep="tree",
        grids={"small": {"clf__n_estimators": [50, 100], "clf__max_samples": [0.7, 1.0]},
               "medium": {"clf__n_estimators": [50, 100, 200], "clf__max_samples": [0.5, 0.7, 1.0], "clf__max_features": [0.7, 1.0]}}),
    "random_forest": ModelSpec(
        "random_forest", "bagging", "Random Forest",
        lambda s: RandomForestClassifier(n_estimators=100, random_state=s, n_jobs=1), prep="tree",
        grids={"small": {"clf__max_depth": [None, 6], "clf__min_samples_leaf": [1, 3]},
               "medium": {"clf__n_estimators": [100, 300], "clf__max_depth": [None, 5, 10], "clf__min_samples_leaf": [1, 3, 5],
                          "clf__max_features": ["sqrt", 0.5]}}),
    "extra_trees": ModelSpec(
        "extra_trees", "bagging", "Extra Trees",
        lambda s: ExtraTreesClassifier(n_estimators=100, random_state=s, n_jobs=1), prep="tree",
        grids={"small": {"clf__max_depth": [None, 6], "clf__min_samples_leaf": [1, 3]},
               "medium": {"clf__n_estimators": [100, 300], "clf__max_depth": [None, 5, 10], "clf__min_samples_leaf": [1, 3, 5],
                          "clf__max_features": ["sqrt", 0.5]}}),
}
