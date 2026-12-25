"""Registry of Stage-2 ensembles."""
from __future__ import annotations

from typing import Any, Dict, List

from src.base_models.registry import ModelSpec
from src.ensemble.averaging import ProbabilityAveragingEnsemble
from src.ensemble.bagging import BAGGING_SPECS
from src.ensemble.boosting import BOOSTING_SPECS
from src.ensemble.stacking import build_stacking
from src.ensemble.voting import HardVotingEnsemble, PerformanceWeightedSoftVoting, SoftVotingEnsemble

TREE_ENSEMBLE_SPECS: Dict[str, ModelSpec] = {**BAGGING_SPECS, **BOOSTING_SPECS}

HETERO_DISPLAY = {
    "hard_voting": "Hard Voting", "soft_voting": "Soft Voting", "weighted_soft_voting": "Weighted Voting",
    "prob_averaging": "Probability Averaging", "weighted_prob_averaging": "Weighted Prob. Averaging",
    "stacking_lr": "Stacking (LR meta)", "stacking_rf": "Stacking (RF meta)",
}
ENSEMBLE_DISPLAY = {**HETERO_DISPLAY, **{k: v.display for k, v in TREE_ENSEMBLE_SPECS.items()}}
ENSEMBLE_FAMILY = {"hard_voting": "voting", "soft_voting": "voting", "weighted_soft_voting": "voting",
                   "prob_averaging": "averaging", "weighted_prob_averaging": "averaging",
                   "stacking_lr": "stacking", "stacking_rf": "stacking",
                   **{k: v.family for k, v in TREE_ENSEMBLE_SPECS.items()}}


def is_hetero(name: str) -> bool:
    return name in HETERO_DISPLAY


def build_hetero(name: str, members: Dict[str, Any], inner_splits, seed: int, opts: Dict[str, Any]):
    est = [(n, p) for n, p in members.items()]
    cal = opts.get("calibration_method", "sigmoid")
    if name == "hard_voting":
        return HardVotingEnsemble(est)
    if name == "soft_voting":
        return SoftVotingEnsemble(est)
    if name == "weighted_soft_voting":
        return PerformanceWeightedSoftVoting(est, cv=inner_splits, seed=seed)
    if name == "prob_averaging":
        return ProbabilityAveragingEnsemble(est, calibrate=True, method=cal, cv=inner_splits, weighting="uniform", seed=seed)
    if name == "weighted_prob_averaging":
        return ProbabilityAveragingEnsemble(est, calibrate=True, method=cal, cv=inner_splits, weighting="brier", seed=seed)
    if name == "stacking_lr":
        return build_stacking(members, "logreg", inner_splits, seed)
    if name == "stacking_rf":
        return build_stacking(members, "rf", inner_splits, seed)
    raise ValueError(f"unknown heterogeneous ensemble '{name}'")


def all_ensemble_names() -> List[str]:
    return list(HETERO_DISPLAY) + list(TREE_ENSEMBLE_SPECS)
