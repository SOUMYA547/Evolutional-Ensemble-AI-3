import numpy as np
import pandas as pd
import pytest

from src.data_collection.loader import DatasetBundle, compute_duplicate_groups
from src.preprocessing.schema import auto_unit_groups, build_units, infer_schema
from src.utils.config import load_experiment_config


def make_toy_bundle(n=150, seed=0, dataset_id="T1", duplicates=0):
    """Questionnaire-like toy data: label = (sum of 10 binary items >= 6)  -> circular on purpose."""
    rng = np.random.default_rng(seed)
    items = rng.integers(0, 2, size=(n, 10))
    y = (items.sum(1) >= 6).astype(int)
    X = pd.DataFrame({f"A{i + 1}_Score": items[:, i] for i in range(10)})
    X["age"] = rng.integers(4, 12, n).astype(float)
    X["gender"] = rng.integers(0, 2, n)
    X["jundice"] = rng.integers(0, 2, n)
    eth = rng.integers(0, 3, n)
    for k in range(3):
        X[f"ethnicity_{k}"] = (eth == k).astype(int)
    if duplicates:
        X = pd.concat([X, X.iloc[:duplicates]], ignore_index=True)
        y = np.concatenate([y, y[:duplicates]])
    schema = infer_schema(X)
    groups_ = auto_unit_groups(list(X.columns), {c: t == "binary" for c, t in schema.items()})
    units = build_units(list(X.columns), groups_)
    meta = {"rows_raw": len(X), "source_file": "toy.xlsx", "sha256": "0" * 64, "population": "toy", "instrument": "toy", "label_type": "toy",
            "age_column": "age", "sex_column": "gender", "age_unit": "years", "range_violations": {}, "constant_columns_dropped": [],
            "id_columns_dropped": []}
    return DatasetBundle(dataset_id, "toy", "as_provided", X, y, compute_duplicate_groups(X), schema, units,
                         item_cols=[f"A{i + 1}_Score" for i in range(10)], score_like_cols=[], meta=meta)


@pytest.fixture(scope="session")
def toy():
    return make_toy_bundle()


@pytest.fixture(scope="session")
def toy_dups():
    return make_toy_bundle(n=120, duplicates=25, seed=3)


@pytest.fixture()
def tiny_cfg():
    return load_experiment_config("smoke", overrides={
        "outer_folds": 3, "models": {"base": ["LogReg", "DecisionTree", "NaiveBayes"], "ensemble": ["soft_voting", "random_forest", "stacking_lr"]},
        "feature_selection": {"ga": {"population_size": 6, "generations": 2, "patience": 2}},
        "advanced": {"population_size": 6, "generations": 2, "patience": 2, "meta_candidates": ["logreg"]}})
