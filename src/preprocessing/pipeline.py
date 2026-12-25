"""Leak-free preprocessing: every transformer lives inside a Pipeline and is fitted on training rows only."""
from __future__ import annotations

from typing import Dict, Sequence

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import KBinsDiscretizer, OneHotEncoder, StandardScaler


def build_preprocessor(schema: Dict[str, str], columns: Sequence[str], kind: str = "scaled") -> ColumnTransformer:
    """ColumnTransformer for the given raw columns.

    kind='scaled' : numeric -> median impute + StandardScaler (KNN / SVM / LR / ...)
    kind='tree'   : numeric -> median impute only (tree ensembles)
    kind='binned' : numeric -> median impute + 5 uniform bins, one-hot (Bernoulli Naive Bayes)
    binary        -> most-frequent impute (passthrough values)
    categorical   -> most-frequent impute + one-hot (unknown categories ignored)
    """
    cols = list(columns)
    num = [c for c in cols if schema[c] == "numeric"]
    binc = [c for c in cols if schema[c] == "binary"]
    cat = [c for c in cols if schema[c] == "categorical"]
    transformers = []
    if num:
        if kind == "binned":
            steps = [("impute", SimpleImputer(strategy="median")),
                     ("bin", KBinsDiscretizer(n_bins=5, encode="onehot-dense", strategy="uniform"))]
        elif kind == "tree":
            steps = [("impute", SimpleImputer(strategy="median"))]
        else:
            steps = [("impute", SimpleImputer(strategy="median")), ("scale", StandardScaler())]
        transformers.append(("num", Pipeline(steps), num))
    if binc:
        transformers.append(("bin", Pipeline([("impute", SimpleImputer(strategy="most_frequent"))]), binc))
    if cat:
        transformers.append(("cat", Pipeline([("impute", SimpleImputer(strategy="most_frequent")),
                                              ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False))]), cat))
    if not transformers:
        raise ValueError("build_preprocessor: no columns selected")
    return ColumnTransformer(transformers, remainder="drop", sparse_threshold=0.0, verbose_feature_names_out=False)


def make_pipeline(estimator, columns: Sequence[str], schema: Dict[str, str], prep_kind: str = "scaled") -> Pipeline:
    """Pipeline([prep, clf]) restricted to ``columns`` (unselected columns are dropped by the ColumnTransformer)."""
    return Pipeline([("prep", build_preprocessor(schema, columns, prep_kind)), ("clf", estimator)])
