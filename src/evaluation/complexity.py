"""Model-complexity estimates (units differ by model family; compare within a family only)."""
from __future__ import annotations

from typing import Any, Dict, Tuple

import numpy as np


def _final(est):
    return est.named_steps["clf"] if hasattr(est, "named_steps") and "clf" in est.named_steps else est


def _n_in(est) -> float:
    try:
        clf = _final(est)
        return float(getattr(clf, "n_features_in_", np.nan))
    except Exception:
        return float("nan")


def _count(est) -> Tuple[float, str]:
    m = _final(est)
    name = type(m).__name__
    try:
        if name == "DecisionTreeClassifier":
            return float(m.tree_.node_count), "tree nodes"
        if name in ("RandomForestClassifier", "ExtraTreesClassifier", "BaggingClassifier", "AdaBoostClassifier"):
            return float(sum(e.tree_.node_count for e in m.estimators_)), "tree nodes"
        if name == "GradientBoostingClassifier":
            return float(sum(e.tree_.node_count for e in m.estimators_.ravel())), "tree nodes"
        if name == "XGBClassifier":
            return float(sum(d.count("\n") for d in m.get_booster().get_dump())), "tree nodes"
        if name == "LogisticRegression":
            return float(m.coef_.size + m.intercept_.size), "parameters"
        if name == "SVC":
            return float(m.support_vectors_.shape[0]), "support vectors"
        if name == "KNeighborsClassifier":
            return float(m._fit_X.shape[0]), "stored samples"
        if name == "BernoulliNB":
            return float(m.feature_log_prob_.size + m.class_log_prior_.size), "parameters"
        if hasattr(m, "estimators_") and name in ("HardVotingEnsemble", "SoftVotingEnsemble", "PerformanceWeightedSoftVoting",
                                                  "ProbabilityAveragingEnsemble", "StackingClassifier"):
            total = 0.0
            for item in m.estimators_:
                sub = item[1] if isinstance(item, tuple) else item
                if hasattr(sub, "estimator") or hasattr(sub, "calibrated_classifiers_"):          # calibrated wrapper
                    cc = sub.calibrated_classifiers_[0].estimator
                    total += _count(cc)[0] * len(sub.calibrated_classifiers_)
                else:
                    total += _count(sub)[0]
            if name == "StackingClassifier":
                total += _count(m.final_estimator_)[0]
            return float(total), "sum of member sizes"
        if name == "GAAdaptiveStacking":
            return float(m.complexity_), "sum of member sizes"
    except Exception:
        pass
    return float("nan"), "n/a"


def estimate_complexity(est) -> Dict[str, Any]:
    c, unit = _count(est)
    return {"complexity": c, "complexity_unit": unit, "n_encoded_features": _n_in(est)}
