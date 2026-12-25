"""Heterogeneous stacking with out-of-fold (OOF) meta-features.

Base learners are full Pipelines; the meta-learner is trained ONLY on their out-of-fold predicted probabilities, produced with
the (group-aware) inner splits of the current training fold -> no leakage between base learners and the meta-learner.
"""
from __future__ import annotations

from typing import Dict

from sklearn.ensemble import RandomForestClassifier, StackingClassifier
from sklearn.linear_model import LogisticRegression


def build_stacking(members: Dict[str, object], final: str, cv, seed: int) -> StackingClassifier:
    estimators = [(n, p) for n, p in members.items()]
    if final == "logreg":
        meta = LogisticRegression(C=1.0, max_iter=2000, random_state=seed)
    elif final == "rf":
        meta = RandomForestClassifier(n_estimators=200, max_depth=4, min_samples_leaf=3, random_state=seed, n_jobs=1)
    else:
        raise ValueError(f"unknown meta-learner '{final}'")
    return StackingClassifier(estimators=estimators, final_estimator=meta, cv=cv, stack_method="predict_proba",
                              passthrough=False, n_jobs=1)
