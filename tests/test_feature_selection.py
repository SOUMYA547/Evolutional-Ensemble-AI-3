import numpy as np
import pandas as pd

from src.feature_selection.evaluator import UnitEvaluator
from src.feature_selection.genetic_algorithm import run_ga
from src.feature_selection.mutual_information import unit_scores
from src.feature_selection.selector import select_units_for_fold
from src.evaluation.runner import FoldTask, select_fold
from src.preprocessing.splits import inner_splits, outer_splits
from src.utils.config import load_experiment_config

CFG = load_experiment_config("smoke", overrides={"feature_selection": {"ga": {"population_size": 10, "generations": 5, "patience": 5}}})


def _signal_data(n=240, seed=0):
    rng = np.random.default_rng(seed)
    X = pd.DataFrame({f"noise{i}": rng.integers(0, 2, n) for i in range(6)})
    sig = rng.integers(0, 2, n)
    X["signal"] = sig
    y = np.where(rng.random(n) < 0.9, sig, 1 - sig)                  # 90 % agreement with `signal`
    schema = {c: "binary" for c in X.columns}
    units = {c: [c] for c in X.columns}
    return X, y, schema, units


def test_mi_ranks_informative_feature_first():
    X, y, schema, units = _signal_data()
    assert unit_scores(X, y, schema, units, 0).iloc[0]["unit"] == "signal"


def test_ga_selects_signal_and_penalty_shrinks_subset():
    X, y, schema, units = _signal_data()
    ev = UnitEvaluator(X, y, schema, units, inner_splits(y, np.arange(len(y)), 3, 0), "LogReg", 0)
    free = run_ga(ev, list(units), CFG["feature_selection"]["ga"], 0.0, 1)
    pen = run_ga(ev, list(units), CFG["feature_selection"]["ga"], 0.15, 1)
    assert "signal" in free["units"] and "signal" in pen["units"]
    assert len(pen["units"]) <= len(free["units"]) and len(pen["units"]) <= 3


def test_ga_deterministic_and_elitist():
    X, y, schema, units = _signal_data()
    ga = CFG["feature_selection"]["ga"]
    ev1 = UnitEvaluator(X, y, schema, units, inner_splits(y, np.arange(len(y)), 3, 0), "LogReg", 0)
    ev2 = UnitEvaluator(X, y, schema, units, inner_splits(y, np.arange(len(y)), 3, 0), "LogReg", 0)
    a, b = run_ga(ev1, list(units), ga, 0.02, 5), run_ga(ev2, list(units), ga, 0.02, 5)
    assert a["units"] == b["units"] and a["fitness"] == b["fitness"]
    best = a["history"]["best_fitness"].to_numpy()
    assert (np.diff(best) >= -1e-12).all()                           # elitism: best fitness never decreases


def test_selection_never_uses_test_labels(toy):
    r, f, tr, te = outer_splits(toy.y, toy.groups, 3, 1, 42)[0]
    base = dict(dataset_id="T", view="as_provided", fs_method="none", repeat=r, fold=f, train_idx=tr, test_idx=te, X=toy.X, groups=toy.groups,
                schema=toy.schema, units=toy.units, cfg=CFG)
    y_flipped = toy.y.copy()
    y_flipped[te] = 1 - y_flipped[te]
    a = select_fold(FoldTask(y=toy.y, **base))
    b = select_fold(FoldTask(y=y_flipped, **base))
    for m in ("mi", "ga"):
        assert a["results"][m]["units"] == b["results"][m]["units"]


def test_mi_selector_returns_units_and_curve(toy):
    r, f, tr, te = outer_splits(toy.y, toy.groups, 3, 1, 42)[0]
    res = select_units_for_fold("mi", toy.X.iloc[tr].reset_index(drop=True), toy.y[tr], toy.groups[tr], toy.schema, toy.units, CFG, 1)
    assert 1 <= res["k"] <= len(toy.units) and len(res["k_curve"]) == len(toy.units) and set(res["units"]) <= set(toy.units)
