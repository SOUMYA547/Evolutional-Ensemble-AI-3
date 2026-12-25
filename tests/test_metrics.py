import numpy as np

from src.evaluation.metrics import compute_metrics


def test_confusion_counts_and_scores():
    y = np.array([1, 1, 0, 0, 1, 0])
    p = np.array([1, 0, 0, 1, 1, 0])
    s = np.array([0.9, 0.4, 0.2, 0.6, 0.8, 0.1])
    m = compute_metrics(y, p, s)
    assert (m["tp"], m["fn"], m["fp"], m["tn"]) == (2, 1, 1, 2)
    assert m["accuracy"] == 4 / 6 and m["precision"] == 2 / 3 and m["recall"] == 2 / 3 and abs(m["f1"] - 2 / 3) < 1e-12
    assert 0.8 < m["roc_auc"] <= 1 and 0 <= m["brier"] <= 1 and abs(m["specificity"] - 2 / 3) < 1e-12


def test_single_class_test_fold_does_not_crash():
    m = compute_metrics([1, 1, 1], [1, 0, 1], [0.9, 0.2, 0.8])
    assert np.isnan(m["roc_auc"]) and m["recall"] == 2 / 3
