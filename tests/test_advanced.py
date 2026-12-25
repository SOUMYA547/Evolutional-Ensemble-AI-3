import numpy as np

from src.advanced.ga_adaptive_stacking import GAAdaptiveStacking, decode
from src.base_models.registry import BASE_SPECS, build_pipeline
from src.preprocessing.splits import inner_splits, outer_splits

GA = {"population_size": 6, "generations": 2, "crossover_prob": 0.8, "mutation_prob": 0.4, "tournament_size": 3, "elite_size": 1,
      "patience": 2, "penalty": 0.01, "meta_candidates": ["logreg"]}


def test_decode_never_returns_empty_ensemble():
    dec = decode(np.zeros(2 * 3 + 4), 3, ["logreg", "rf"])
    assert dec["sel"].sum() == 1 and 0.3 <= dec["tau"] <= 0.7 and 0 <= dec["gamma"] <= 3


def test_ga_aws_fit_predict_deterministic(toy):
    _, _, tr, te = outer_splits(toy.y, toy.groups, 3, 1, 42)[0]
    Xtr, ytr, Xte = toy.X.iloc[tr].reset_index(drop=True), toy.y[tr], toy.X.iloc[te].reset_index(drop=True)
    cols = list(toy.X.columns)
    members = [(n, build_pipeline(BASE_SPECS[n], cols, toy.schema, 1)) for n in ("LogReg", "DecisionTree", "NaiveBayes")]
    inner = inner_splits(ytr, toy.groups[tr], 3, 1)
    a = GAAdaptiveStacking(members, inner, GA, 7).fit(Xtr, ytr)
    b = GAAdaptiveStacking(members, inner, GA, 7).fit(Xtr, ytr)
    pa = a.predict_proba(Xte)
    assert pa.shape == (len(te), 2) and ((pa >= 0) & (pa <= 1)).all()
    assert a.report_["weights"] == b.report_["weights"] and np.allclose(pa, b.predict_proba(Xte))
    assert len(a.report_["selected_learners"]) >= 1 and a.complexity_ > 0
