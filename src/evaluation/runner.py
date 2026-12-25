"""Fold-level runner: one outer fold = one self-contained, leak-free experiment.

Inside a fold (training rows only): inner splits -> [feature selection result is passed in] -> hyper-parameter tuning ->
fit -> predict the untouched test rows -> metrics, timings, complexity.
"""
from __future__ import annotations

import json
import logging
import time
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.model_selection import GridSearchCV

from src.base_models.registry import BASE_SPECS, ModelSpec, build_pipeline, get_grid
from src.ensemble.registry import ENSEMBLE_DISPLAY, ENSEMBLE_FAMILY, TREE_ENSEMBLE_SPECS, build_hetero, is_hetero
from src.evaluation.complexity import estimate_complexity
from src.evaluation.metrics import compute_metrics
from src.feature_selection.selector import select_units_for_fold
from src.preprocessing.splits import inner_splits

log = logging.getLogger("evoensemble")


@dataclass
class FoldTask:
    dataset_id: str
    view: str
    fs_method: str                       # none | mi | ga
    repeat: int
    fold: int
    train_idx: np.ndarray
    test_idx: np.ndarray
    X: pd.DataFrame
    y: np.ndarray
    groups: np.ndarray
    schema: Dict[str, str]
    units: Dict[str, List[str]]
    cfg: Dict[str, Any]
    components: Tuple[str, ...] = ("base", "ensemble")      # base | ensemble | advanced
    selected_units: Optional[List[str]] = None
    run_id: str = ""
    tag: str = ""                        # "" | "adv"  (reference runs of the advanced extension)


def fold_seed(cfg: Dict[str, Any], repeat: int, fold: int) -> int:
    return int(cfg["seed"]) + 1000 * int(repeat) + int(fold)


def stage_name(component: str, fs_method: str, tag: str = "") -> str:
    if component == "advanced":
        return "advanced"
    if tag == "adv":
        return f"adv_ref_{component}"
    return f"stage{1 if component == 'base' else 2}_{component}" if fs_method == "none" else f"stage4_{component}"


def _tune(spec: ModelSpec, columns, schema, X_tr, y_tr, splits, seed, level, scoring) -> Tuple[Dict[str, Any], float]:
    grid = get_grid(spec, level)
    if not grid:
        return {}, 0.0
    t0 = time.perf_counter()
    try:
        gs = GridSearchCV(build_pipeline(spec, columns, schema, seed), grid, cv=splits, scoring=scoring, refit=False,
                          n_jobs=1, error_score=np.nan)
        gs.fit(X_tr, y_tr)
        params = dict(gs.best_params_)
    except Exception as exc:                                               # fall back to defaults, keep running
        log.warning("tuning failed for %s: %r (defaults used)", spec.name, exc)
        params = {}
    return params, time.perf_counter() - t0


def evaluate_fold(task: FoldTask) -> Dict[str, Any]:
    cfg, comps = task.cfg, set(task.components)
    seed = fold_seed(cfg, task.repeat, task.fold)
    X_tr = task.X.iloc[task.train_idx].reset_index(drop=True)
    y_tr, g_tr = task.y[task.train_idx], task.groups[task.train_idx]
    X_te = task.X.iloc[task.test_idx].reset_index(drop=True)
    y_te = task.y[task.test_idx]

    sel_units = task.selected_units if task.selected_units is not None else list(task.units)
    keep = {c for u in sel_units for c in task.units[u]}
    columns = [c for c in task.X.columns if c in keep]
    inner = inner_splits(y_tr, g_tr, cfg["inner_folds"], seed)
    level, scoring = cfg.get("tuning_level", "small"), cfg.get("scoring", "f1")

    base_info = {"run_id": task.run_id, "profile": cfg["profile"], "config_hash": cfg["config_hash"], "dataset_id": task.dataset_id,
                 "view": task.view, "fs_method": task.fs_method, "repeat": task.repeat, "fold": task.fold, "seed": seed,
                 "n_train": len(y_tr), "n_test": len(y_te), "n_units_total": len(task.units), "n_units_selected": len(sel_units),
                 "n_cols_total": task.X.shape[1], "n_cols_selected": len(columns)}
    rows: List[Dict[str, Any]] = []
    preds: List[pd.DataFrame] = []
    errors: List[Dict[str, Any]] = []

    def run(stage: str, name: str, family: str, est, tune_time: float, params) -> None:
        try:
            t0 = time.perf_counter()
            est.fit(X_tr, y_tr)
            fit_t = time.perf_counter() - t0
            t0 = time.perf_counter()
            pred = np.asarray(est.predict(X_te)).astype(int)
            pred_t = time.perf_counter() - t0
            proba = np.asarray(est.predict_proba(X_te))[:, 1]
        except Exception as exc:
            errors.append({**base_info, "stage": stage, "model": name, "error": repr(exc)})
            log.warning("[%s/%s %s r%df%d] %s failed: %r", task.dataset_id, task.view, task.fs_method, task.repeat, task.fold, name, exc)
            return
        p = params() if callable(params) else params
        rows.append({**base_info, "stage": stage, "model": name, "model_family": family, **compute_metrics(y_te, pred, proba),
                     "tune_time_s": tune_time, "fit_time_s": fit_t, "predict_time_s": pred_t,
                     "predict_ms_per_row": 1000.0 * pred_t / max(1, len(y_te)), "best_params": json.dumps(p, default=str),
                     **estimate_complexity(est)})
        if cfg.get("store_predictions", True):
            preds.append(pd.DataFrame({"dataset_id": task.dataset_id, "view": task.view, "stage": stage, "fs_method": task.fs_method,
                                       "model": name, "repeat": task.repeat, "fold": task.fold, "profile": cfg["profile"], "row_idx": task.test_idx,
                                       "y_true": y_te, "y_pred": pred, "y_score": proba}))

    base_names = [n for n in cfg["models"]["base"] if n in BASE_SPECS]
    ens_names = [n for n in cfg["models"].get("ensemble", []) if n in ENSEMBLE_DISPLAY]
    hetero_names = [n for n in ens_names if is_hetero(n)]
    tree_names = [n for n in ens_names if n in TREE_ENSEMBLE_SPECS]

    tuned: Dict[str, Tuple[Dict[str, Any], float]] = {}
    need_members = ("base" in comps) or ("advanced" in comps) or ("ensemble" in comps and hetero_names)
    if need_members:
        wanted = list(base_names)
        if "advanced" in comps:
            wanted += [n for n in cfg["advanced"]["pool"] if n in BASE_SPECS and n not in wanted]
        for name in wanted:
            tuned[name] = _tune(BASE_SPECS[name], columns, task.schema, X_tr, y_tr, inner, seed, level, scoring)

    if "base" in comps:
        for name in base_names:
            params, tt = tuned[name]
            run(stage_name("base", task.fs_method, task.tag), name, "base",
                build_pipeline(BASE_SPECS[name], columns, task.schema, seed, params), tt, params)

    if "ensemble" in comps:
        stage = stage_name("ensemble", task.fs_method, task.tag)
        if hetero_names:
            if len(base_names) < 2:
                log.warning("heterogeneous ensembles need >= 2 base models; skipped")
            else:
                members = {n: build_pipeline(BASE_SPECS[n], columns, task.schema, seed, tuned[n][0]) for n in base_names}
                tune_sum = float(sum(tuned[n][1] for n in base_names))
                member_params = {n: tuned[n][0] for n in base_names}
                for name in hetero_names:
                    est = build_hetero(name, members, inner, seed, cfg.get("ensembles", {}))
                    run(stage, name, ENSEMBLE_FAMILY[name], est, tune_sum, member_params)
        for name in tree_names:
            spec = TREE_ENSEMBLE_SPECS[name]
            params, tt = _tune(spec, columns, task.schema, X_tr, y_tr, inner, seed, level, scoring)
            run(stage, name, spec.family, build_pipeline(spec, columns, task.schema, seed, params), tt, params)

    if "advanced" in comps:
        from src.advanced.ga_adaptive_stacking import GAAdaptiveStacking
        pool = [n for n in cfg["advanced"]["pool"] if n in BASE_SPECS]
        members = [(n, build_pipeline(BASE_SPECS[n], columns, task.schema, seed, tuned[n][0])) for n in pool]
        est = GAAdaptiveStacking(members=members, cv=inner, ga=cfg["advanced"], seed=seed)
        run("advanced", "ga_adaptive_stacking", "advanced", est, float(sum(tuned[n][1] for n in pool)), lambda: est.report_)

    return {"rows": rows, "preds": preds, "errors": errors}


def select_fold(task: FoldTask, methods: Tuple[str, ...] = ("mi", "ga")) -> Dict[str, Any]:
    """Stage 3 for one outer fold. ONLY training rows are passed to the selectors."""
    seed = fold_seed(task.cfg, task.repeat, task.fold)
    X_tr = task.X.iloc[task.train_idx].reset_index(drop=True)
    y_tr, g_tr = task.y[task.train_idx], task.groups[task.train_idx]
    out = {m: select_units_for_fold(m, X_tr, y_tr, g_tr, task.schema, task.units, task.cfg, seed) for m in methods}
    return {"dataset_id": task.dataset_id, "view": task.view, "repeat": task.repeat, "fold": task.fold, "seed": seed, "results": out}
