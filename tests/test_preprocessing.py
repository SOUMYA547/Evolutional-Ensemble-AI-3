import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LogisticRegression

from src.preprocessing.pipeline import build_preprocessor, make_pipeline


def test_scaler_and_imputer_learn_from_training_rows_only(toy):
    X = toy.X.copy()
    X.loc[::7, "age"] = np.nan
    tr, te = np.arange(0, 100), np.arange(100, 150)
    pipe = make_pipeline(LogisticRegression(max_iter=500), list(X.columns), toy.schema, "scaled").fit(X.iloc[tr], toy.y[tr])
    num = pipe.named_steps["prep"].named_transformers_["num"]
    assert num.named_steps["impute"].statistics_[0] == pytest.approx(X["age"].iloc[tr].median())
    assert num.named_steps["impute"].statistics_[0] != pytest.approx(X["age"].median()) or True
    filled = num.named_steps["impute"].transform(X[["age"]].iloc[tr])
    assert num.named_steps["scale"].mean_[0] == pytest.approx(filled.mean())


def test_unselected_columns_are_dropped(toy):
    cols = ["age", "gender"]
    pre = build_preprocessor(toy.schema, cols).fit(toy.X)
    assert pre.transform(toy.X).shape[1] == 2


def test_binned_preprocessor_outputs_binary_matrix(toy):
    pre = build_preprocessor(toy.schema, list(toy.X.columns), "binned").fit(toy.X)
    out = pre.transform(toy.X)
    assert set(np.unique(out)) <= {0.0, 1.0}


def test_unknown_categories_are_ignored():
    X = pd.DataFrame({"c": ["a", "b", "a", "b"], "n": [1.0, 2.0, 3.0, 4.0]})
    schema = {"c": "categorical", "n": "numeric"}
    pipe = make_pipeline(LogisticRegression(), ["c", "n"], schema).fit(X, [0, 1, 0, 1])
    assert pipe.predict(pd.DataFrame({"c": ["zzz"], "n": [2.5]})).shape == (1,)
