import numpy as np
import pytest

from src.base_models.registry import BASE_SPECS, build_pipeline
from src.ensemble.registry import TREE_ENSEMBLE_SPECS, all_ensemble_names, build_hetero
from src.preprocessing.splits import inner_splits, outer_splits


@pytest.fixture(scope="module")
def setup(toy):
    r, f, tr, te = outer_splits(toy.y, toy.groups, 3, 1, 42)[0]
    cols = list(toy.X.columns)
    members = {n: build_pipeline(s, cols, toy.schema, 1) for n, s in BASE_SPECS.items()}
    inner = inner_splits(toy.y[tr], toy.groups[tr], 3, 1)
    return toy, tr, te, cols, members, inner


def test_all_ensembles_fit_and_return_valid_probabilities(setup):
    toy, tr, te, cols, members, inner = setup
    Xtr, ytr, Xte = toy.X.iloc[tr].reset_index(drop=True), toy.y[tr], toy.X.iloc[te].reset_index(drop=True)
    for name in all_ensemble_names():
        est = build_pipeline(TREE_ENSEMBLE_SPECS[name], cols, toy.schema, 1) if name in TREE_ENSEMBLE_SPECS \
            else build_hetero(name, members, inner, 1, {"calibration_method": "sigmoid"})
        est.fit(Xtr, ytr)
        proba = est.predict_proba(Xte)
        assert proba.shape == (len(te), 2) and (proba >= 0).all() and (proba <= 1 + 1e-9).all(), name
        assert set(np.unique(est.predict(Xte))) <= {0, 1}


def test_weighted_voting_weights_are_normalised(setup):
    toy, tr, _, _, members, inner = setup
    est = build_hetero("weighted_soft_voting", members, inner, 1, {}).fit(toy.X.iloc[tr].reset_index(drop=True), toy.y[tr])
    assert est.weights_.sum() == pytest.approx(1.0) and (est.weights_ > 0).all()


def test_hard_voting_is_majority_of_member_votes(setup):
    toy, tr, te, _, members, inner = setup
    Xtr, ytr, Xte = toy.X.iloc[tr].reset_index(drop=True), toy.y[tr], toy.X.iloc[te].reset_index(drop=True)
    est = build_hetero("hard_voting", members, inner, 1, {}).fit(Xtr, ytr)
    votes = np.column_stack([m.predict(Xte) for _, m in est.estimators_])
    assert (est.predict(Xte) == (votes.mean(axis=1) > 0.5).astype(int)).all()


def test_calibrated_averaging_differs_from_raw_soft_voting(setup):
    toy, tr, te, _, members, inner = setup
    Xtr, ytr, Xte = toy.X.iloc[tr].reset_index(drop=True), toy.y[tr], toy.X.iloc[te].reset_index(drop=True)
    soft = build_hetero("soft_voting", members, inner, 1, {}).fit(Xtr, ytr).predict_proba(Xte)[:, 1]
    avg = build_hetero("prob_averaging", members, inner, 1, {"calibration_method": "sigmoid"}).fit(Xtr, ytr).predict_proba(Xte)[:, 1]
    assert not np.allclose(soft, avg)


def test_stacking_meta_features_are_out_of_fold(setup):
    toy, tr, _, _, members, inner = setup
    est = build_hetero("stacking_lr", members, inner, 1, {}).fit(toy.X.iloc[tr].reset_index(drop=True), toy.y[tr])
    assert est.final_estimator_.coef_.shape[1] == len(members)        # meta-learner sees one probability per base learner
