"""Stage-1 base classifiers and the generic ModelSpec used by all single-estimator models."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Sequence

from sklearn.naive_bayes import BernoulliNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

from src.preprocessing.pipeline import make_pipeline


@dataclass(frozen=True)
class ModelSpec:
    name: str
    family: str                       # base | bagging | boosting
    display: str
    factory: Callable[[int], Any]     # seed -> unfitted estimator
    prep: str = "scaled"              # scaled | tree | binned   (see preprocessing.pipeline)
    grids: Dict[str, Dict[str, list]] = field(default_factory=dict)   # tuning_level -> param grid ("clf__*" keys)


def get_grid(spec: ModelSpec, level: Optional[str]) -> Dict[str, list]:
    if level in (None, "none", ""):
        return {}
    return dict(spec.grids.get(level, spec.grids.get("small", {})))


def build_pipeline(spec: ModelSpec, columns: Sequence[str], schema: Dict[str, str], seed: int,
                   params: Optional[Dict[str, Any]] = None):
    pipe = make_pipeline(spec.factory(seed), columns, schema, spec.prep)
    if params:
        pipe.set_params(**params)
    return pipe


BASE_SPECS: Dict[str, ModelSpec] = {
    "KNN": ModelSpec(
        "KNN", "base", "KNN", lambda s: KNeighborsClassifier(n_neighbors=7),
        grids={"small": {"clf__n_neighbors": [5, 11, 21], "clf__weights": ["uniform", "distance"]},
               "medium": {"clf__n_neighbors": [3, 5, 7, 11, 15, 21], "clf__weights": ["uniform", "distance"], "clf__p": [1, 2]}}),
    "SVM": ModelSpec(
        "SVM", "base", "SVM", lambda s: SVC(kernel="rbf", C=1.0, probability=True, random_state=s),
        grids={"small": {"clf__C": [0.1, 1, 10], "clf__kernel": ["linear", "rbf"]},
               "medium": {"clf__C": [0.1, 1, 10, 100], "clf__kernel": ["linear", "rbf"], "clf__gamma": ["scale", "auto"]}}),
    "LogReg": ModelSpec(
        "LogReg", "base", "Logistic Regression", lambda s: LogisticRegression(C=1.0, max_iter=2000, random_state=s),
        grids={"small": {"clf__C": [0.1, 1, 10]},
               "medium": {"clf__C": [0.01, 0.1, 1, 10, 100], "clf__class_weight": [None, "balanced"]}}),
    "NaiveBayes": ModelSpec(
        "NaiveBayes", "base", "Naive Bayes", lambda s: BernoulliNB(alpha=1.0), prep="binned",
        grids={"small": {"clf__alpha": [0.1, 1.0]},
               "medium": {"clf__alpha": [0.01, 0.1, 0.5, 1.0, 2.0], "clf__fit_prior": [True, False]}}),
    "DecisionTree": ModelSpec(
        "DecisionTree", "base", "Decision Tree", lambda s: DecisionTreeClassifier(max_depth=5, random_state=s),
        grids={"small": {"clf__max_depth": [3, 6, None], "clf__min_samples_leaf": [1, 5]},
               "medium": {"clf__max_depth": [2, 3, 5, 8, None], "clf__min_samples_leaf": [1, 3, 5, 10], "clf__criterion": ["gini", "entropy"]}}),
}


def base_model_names() -> List[str]:
    return list(BASE_SPECS)
