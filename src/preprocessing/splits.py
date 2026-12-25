"""Outer / inner cross-validation splits.

* Groups (participant id when available, otherwise identical-row hash groups) never straddle train/test.
* Splits depend only on (y, groups, seed) -> identical across feature views, models and stages.
"""
from __future__ import annotations

from typing import List, Optional, Tuple

import numpy as np
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold

Split = Tuple[np.ndarray, np.ndarray]


def _splitter(n_splits: int, seed: int, use_groups: bool):
    if use_groups:
        return StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    return StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)


def outer_splits(y: np.ndarray, groups: Optional[np.ndarray], n_splits: int, n_repeats: int,
                 seed: int) -> List[Tuple[int, int, np.ndarray, np.ndarray]]:
    """[(repeat, fold, train_idx, test_idx), ...]"""
    out = []
    X_dummy = np.zeros(len(y))
    for r in range(n_repeats):
        sp = _splitter(n_splits, seed + r, groups is not None)
        for f, (tr, te) in enumerate(sp.split(X_dummy, y, groups)):
            out.append((r, f, tr, te))
    return out


def inner_splits(y: np.ndarray, groups: Optional[np.ndarray], n_splits: int, seed: int) -> List[Split]:
    """Partitioning inner splits (positions relative to the array passed in) used for tuning,
    GA fitness, stacking out-of-fold predictions and ensemble weights."""
    sp = _splitter(n_splits, seed, groups is not None)
    return [(tr, va) for tr, va in sp.split(np.zeros(len(y)), y, groups)]
