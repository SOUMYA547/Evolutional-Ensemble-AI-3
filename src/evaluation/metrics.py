"""Evaluation metrics (positive class = 1 = screening-positive 'ASD traits')."""
from __future__ import annotations

from typing import Dict, Optional

import numpy as np
from sklearn.metrics import (accuracy_score, average_precision_score, balanced_accuracy_score, brier_score_loss, confusion_matrix,
                             f1_score, matthews_corrcoef, precision_score, recall_score, roc_auc_score)

METRIC_COLUMNS = ["accuracy", "precision", "recall", "f1", "roc_auc", "pr_auc", "balanced_accuracy", "mcc", "brier", "specificity"]


def compute_metrics(y_true, y_pred, y_score: Optional[np.ndarray] = None) -> Dict[str, float]:
    y_true = np.asarray(y_true).astype(int)
    y_pred = np.asarray(y_pred).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    out = {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "mcc": float(matthews_corrcoef(y_true, y_pred)),
        "specificity": float(tn / (tn + fp)) if (tn + fp) else float("nan"),
        "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp),
        "roc_auc": float("nan"), "pr_auc": float("nan"), "brier": float("nan"),
    }
    if y_score is not None and len(np.unique(y_true)) == 2:
        s = np.asarray(y_score, float)
        out["roc_auc"] = float(roc_auc_score(y_true, s))
        out["pr_auc"] = float(average_precision_score(y_true, s))
        out["brier"] = float(brier_score_loss(y_true, np.clip(s, 0, 1)))
    return out
