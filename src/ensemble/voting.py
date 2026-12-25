"""Voting ensembles over heterogeneous, already-configured pipelines.

Members are full Pipelines (own preprocessing) fitted on the training rows only.
 * HardVotingEnsemble      - majority vote of predicted classes (ties -> class 0; with 5 members no ties)
 * SoftVotingEnsemble      - (weighted) mean of RAW predict_proba
 * PerformanceWeightedSoftVoting - soft voting with weights proportional to out-of-fold F1 on the TRAINING data
"""
from __future__ import annotations

from typing import List, Optional, Tuple

import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin, clone
from sklearn.metrics import f1_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict

Estimators = List[Tuple[str, object]]


class MemberEnsemble(ClassifierMixin, BaseEstimator):
    """Shared helpers: fit clones of the members, expose positive-class probabilities."""

    def _fit_members(self, X, y):
        self.classes_ = np.array([0, 1])
        self.estimators_ = [(n, clone(e).fit(X, y)) for n, e in self.estimators]
        return self

    def _member_proba(self, X) -> np.ndarray:
        return np.column_stack([e.predict_proba(X)[:, 1] for _, e in self.estimators_])

    def predict(self, X):
        return (self.predict_proba(X)[:, 1] > 0.5).astype(int)


class HardVotingEnsemble(MemberEnsemble):
    def __init__(self, estimators: Estimators):
        self.estimators = estimators

    def fit(self, X, y):
        return self._fit_members(X, y)

    def predict_proba(self, X):
        votes = np.column_stack([np.asarray(e.predict(X)).astype(int) for _, e in self.estimators_])
        share = votes.mean(axis=1)          # vote share; used as a coarse score for ROC-AUC
        return np.column_stack([1 - share, share])


class SoftVotingEnsemble(MemberEnsemble):
    def __init__(self, estimators: Estimators, weights: Optional[List[float]] = None):
        self.estimators = estimators
        self.weights = weights

    def fit(self, X, y):
        return self._fit_members(X, y)

    def _w(self) -> np.ndarray:
        w = np.ones(len(self.estimators_)) if self.weights is None else np.asarray(self.weights, float)
        return w / w.sum()

    def predict_proba(self, X):
        p = self._member_proba(X) @ self._w()
        return np.column_stack([1 - p, p])


class PerformanceWeightedSoftVoting(MemberEnsemble):
    """Weights = (out-of-fold F1 of each member on the training data) ** weight_power, normalised."""

    def __init__(self, estimators: Estimators, cv=None, weight_power: float = 2.0, seed: int = 0):
        self.estimators = estimators
        self.cv = cv
        self.weight_power = weight_power
        self.seed = seed

    def fit(self, X, y):
        cv = self.cv if self.cv is not None else StratifiedKFold(3, shuffle=True, random_state=self.seed)
        f1s = []
        for _, e in self.estimators:
            oof = cross_val_predict(clone(e), X, y, cv=cv, method="predict_proba")[:, 1]
            f1s.append(f1_score(y, (oof >= 0.5).astype(int), zero_division=0))
        w = np.clip(np.asarray(f1s, float), 1e-6, None) ** self.weight_power
        self.weights_ = w / w.sum()
        self.oof_f1_ = np.asarray(f1s)
        return self._fit_members(X, y)

    def predict_proba(self, X):
        p = self._member_proba(X) @ self.weights_
        return np.column_stack([1 - p, p])
