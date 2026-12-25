import numpy as np

from src.data_collection.audit import correlated_pairs, cross_dataset_overlap, leakage_audit, quality_row
from tests.conftest import make_toy_bundle


def test_leakage_audit_flags_item_sum_rule(toy):
    r = leakage_audit(toy, seed=0)
    assert r["risk_level"] == "CRITICAL" and r["best_item_sum_threshold"] == 6 and r["threshold_rule_agreement"] == 1.0
    assert r["probe_items_only_f1"] > 0.9 and r["probe_non_item_features_auc"] < 0.7


def test_quality_row_counts_duplicates(toy_dups):
    q = quality_row(toy_dups)
    assert q["duplicate_rows"] >= 50 and q["rows_used"] == 145 and q["missing_cells"] == 0


def test_overlap_detects_shared_rows():
    a = make_toy_bundle(n=100, seed=1, dataset_id="A")
    b = make_toy_bundle(n=100, seed=2, dataset_id="B")
    b.X.iloc[:40] = a.X.iloc[:40].to_numpy()
    b.y[:40] = a.y[:40]
    df = cross_dataset_overlap({"A": a, "B": b})
    assert len(df) == 1 and df.iloc[0]["frac_rows_b_in_a"] >= 0.4 and "OVERLAP" in df.iloc[0]["interpretation"]


def test_correlated_pairs_finds_duplicate_columns(toy):
    b = make_toy_bundle(seed=5)
    b.X["copy_of_age"] = b.X["age"]
    b.schema["copy_of_age"] = "numeric"
    assert (correlated_pairs(b)["abs_pearson_r"] > 0.99).any()
