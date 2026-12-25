"""End-to-end smoke test on synthetic data: stages 1-4, compare, report, advanced (no real datasets needed)."""
import json

import pandas as pd

from src.evaluation import reporting, stages
from src.evaluation.context import Context
from src.utils.io import ResultStore
from src.utils.logging_utils import setup_logging


def _ctx(tmp_path, toy, cfg):
    dcfg = {"data_dir": "x", "views": {"as_provided": {"drop_items": False, "drop_score_like": False},
                                       "leakage_controlled": {"drop_items": True, "drop_score_like": True}},
            "datasets": {"T1": {"file": "toy.xlsx"}}}
    ctx = Context(cfg, dcfg, ResultStore(tmp_path / "results"), setup_logging(None, "WARNING"), "20260101-000000-smoke", ["T1"],
                  ["as_provided", "leakage_controlled"], root=tmp_path, reports_dir=tmp_path / "reports")
    ctx._cache["T1"] = toy
    return ctx


def test_full_pipeline_smoke(tmp_path, toy, tiny_cfg):
    ctx = _ctx(tmp_path, toy, tiny_cfg)
    stages.run_eval_stage(ctx, ("base", "ensemble"))
    stages.run_selection_stage(ctx)
    stages.run_stage4(ctx)
    art = reporting.run_compare(ctx)
    fold = art["fold"]
    assert set(fold.stage) == {"stage1_base", "stage2_ensemble", "stage4_base", "stage4_ensemble"}
    assert set(fold[fold.stage == "stage1_base"].model) == {"LogReg", "DecisionTree", "NaiveBayes"}
    # as-provided view is circular -> near perfect; controlled view carries no signal -> clearly worse
    best = art["best"].set_index(["view", "stage", "fs_method"])
    assert best.loc[("as_provided", "stage1_base", "none"), "roc_auc_mean"] > 0.9
    assert best.loc[("leakage_controlled", "stage1_base", "none"), "roc_auc_mean"] < 0.75
    assert best.loc[("as_provided", "stage1_base", "none"), "f1_mean"] > best.loc[("leakage_controlled", "stage1_base", "none"), "f1_mean"] + 0.1
    # feature selection artefacts + reduced datasets
    assert len(art["fs_report"]) == 4 and (tmp_path / "datasets" / "reduced").glob("T1__*__fulldata_selection.csv")
    sel = pd.read_csv(ctx.store.latest_path("feature_selection", "selection_folds__T1__as_provided"))
    assert set(sel.method) == {"mi", "ga"} and all(len(json.loads(s)) >= 1 for s in sel.selected_units)
    # paired original-vs-reduced comparison is on identical folds
    assert len(art["pairs"]) > 0 and art["pairs"][["repeat", "fold"]].drop_duplicates().shape[0] == 3
    md = reporting.run_report(ctx)
    assert "label circularity" in md and "TABLE 1" in md and "TABLE 4" in md
    assert list(ctx.store.dir("comparisons").glob("result_tables_1_to_4__v*.xlsx"))
    n = reporting.run_plots(ctx)
    assert n >= 10


def test_stage4_requires_stage3(tmp_path, toy, tiny_cfg):
    import pytest
    ctx = _ctx(tmp_path, toy, tiny_cfg)
    with pytest.raises(FileNotFoundError, match="stage3"):
        stages.run_stage4(ctx)


def test_advanced_stage_and_comparison(tmp_path, toy, tiny_cfg):
    ctx = _ctx(tmp_path, toy, tiny_cfg)
    ctx.cfg["advanced"]["baselines"] = ["random_forest", "soft_voting"]
    ctx.cfg["advanced"]["pool"] = ["LogReg", "DecisionTree", "NaiveBayes"]
    ctx.views = ["as_provided"]
    stages.run_advanced_stage(ctx)
    art = reporting.collect(ctx)
    assert "advanced" in set(art["fold"].stage) and len(art["advanced"]) >= 3
    assert {"random_forest", "soft_voting"} <= set(art["advanced"].comparator)


def test_versioned_outputs_are_never_overwritten(tmp_path, toy, tiny_cfg):
    ctx = _ctx(tmp_path, toy, tiny_cfg)
    ctx.views = ["as_provided"]
    stages.run_eval_stage(ctx, ("base",))
    stages.run_eval_stage(ctx, ("base",))
    assert len(ctx.store.versions("base_classifiers", "fold_results__T1__as_provided__stage1_base__none")) == 2
