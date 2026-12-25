"""Probability averaging.

Difference to soft voting: members are first CALIBRATED (Platt/isotonic, fitted on training data only), so the
averaged numbers are comparable probabilities. Optional weights = inverse out-of-fold Brier score of the raw members.
Use only when members expose predict_proba (all five Stage-1 classifiers do).
"""
from __future__ import annotations

from typing import Optional

import numpy as np
from sklearn.base import clone
from sklearn.calibration import CalibratedClassifierCV
from sklearn.metrics import brier_score_loss
from sklearn.model_selection import StratifiedKFold, cross_val_predict

from src.ensemble.voting import Estimators, MemberEnsemble


class ProbabilityAveragingEnsemble(MemberEnsemble):
    def __init__(self, estimators: Estimators, calibrate: bool = True, method: str = "sigmoid", cv=3,
                 weighting: str = "uniform", seed: int = 0):
        self.estimators = estimators
        self.calibrate = calibrate
        self.method = method
        self.cv = cv
        self.weighting = weighting        # uniform | brier
        self.seed = seed

    def fit(self, X, y):
        self.classes_ = np.array([0, 1])
        members = []
        for n, e in self.estimators:
            m = CalibratedClassifierCV(estimator=clone(e), method=self.method, cv=self.cv) if self.calibrate else clone(e)
            members.append((n, m.fit(X, y)))
        self.estimators_ = members
        m_ = len(members)
        if self.weighting == "brier":
            cv_oof = self.cv if not isinstance(self.cv, int) else StratifiedKFold(self.cv, shuffle=True, random_state=self.seed)
            brier = []
            for _, e in self.estimators:
                oof = cross_val_predict(clone(e), X, y, cv=cv_oof, method="predict_proba")[:, 1]
                brier.append(brier_score_loss(y, np.clip(oof, 0, 1)))
            w = 1.0 / np.clip(np.asarray(brier, float), 1e-6, None)
            self.weights_ = w / w.sum()
        else:
            self.weights_ = np.full(m_, 1.0 / m_)
        return self

    def predict_proba(self, X):
        p = self._member_proba(X) @ self.weights_
        return np.column_stack([1 - p, p])
