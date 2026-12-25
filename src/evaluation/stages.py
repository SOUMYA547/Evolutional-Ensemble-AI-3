"""Stage orchestration (Stage 1+2, Stage 3, Stage 4, advanced) with versioned CSV output."""
from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from src.evaluation.context import Context
from src.evaluation.runner import FoldTask, evaluate_fold, fold_seed, select_fold
from src.feature_selection.reduce import save_reduced_dataset
from src.feature_selection.selector import select_units_for_fold
from src.preprocessing.splits import outer_splits

STAGE_SUBDIR = {"stage1_base": "base_classifiers", "stage2_ensemble": "ensembles", "stage4_base": "reduced_datasets",
                "stage4_ensemble": "reduced_datasets", "advanced": "advanced", "adv_ref_base": "advanced",
                "adv_ref_ensemble": "advanced"}


# ----------------------------------------------------------------------------- helpers
def make_tasks(ctx: Context, bundle, fs_method: str, components: Tuple[str, ...], selections: Optional[Dict] = None,
               tag: str = "") -> List[FoldTask]:
    cfg = ctx.cfg
    tasks = []
    for r, f, tr, te in outer_splits(bundle.y, bundle.groups, cfg["outer_folds"], cfg["outer_repeats"], cfg["seed"]):
        tasks.append(FoldTask(dataset_id=bundle.dataset_id, view=bundle.view, fs_method=fs_method, repeat=r, fold=f, train_idx=tr,
                              test_idx=te, X=bundle.X, y=bundle.y, groups=bundle.groups, schema=bundle.schema, units=bundle.units,
                              cfg=cfg, components=components, selected_units=None if selections is None else selections[(r, f)],
                              run_id=ctx.run_id, tag=tag))
    return tasks


def run_tasks(fn: Callable, tasks: List[Any], n_jobs: int, ctx: Context, label: str) -> List[Any]:
    log = ctx.logger
    n = len(tasks)
    if n_jobs == 1 or n == 1:
        out = []
        for i, t in enumerate(tasks, 1):
            t0 = time.perf_counter()
            out.append(fn(t))
            log.info("%s  fold %d/%d done (%.1fs)", label, i, n, time.perf_counter() - t0)
        return out
    from joblib import Parallel, delayed
    try:
        gen = Parallel(n_jobs=n_jobs, return_as="generator")(delayed(fn)(t) for t in tasks)
        out = []
        for i, res in enumerate(gen, 1):
            out.append(res)
            log.info("%s  fold %d/%d done", label, i, n)
        return out
    except TypeError:                                              # very old joblib: no return_as
        return Parallel(n_jobs=n_jobs)(delayed(fn)(t) for t in tasks)


def _save_eval_results(ctx: Context, ds: str, view: str, fs: str, results: List[Dict[str, Any]]) -> List[Path]:
    rows = [r for res in results for r in res["rows"]]
    errors = [e for res in results for e in res["errors"]]
    saved = []
    if rows:
        df = pd.DataFrame(rows)
        for stage, sdf in df.groupby("stage"):
            subdir = STAGE_SUBDIR[stage]
            saved.append(ctx.store.save_df(sdf, subdir, f"fold_results__{ds}__{view}__{stage}__{fs}"))
        if ctx.cfg.get("store_predictions", True):
            pdf = pd.concat([p for res in results for p in res["preds"]], ignore_index=True)
            for stage, sdf in pdf.groupby("stage"):
                ctx.store.save_df(sdf, STAGE_SUBDIR[stage], f"predictions__{ds}__{view}__{stage}__{fs}", compress=True)
    if errors:
        ctx.store.save_df(pd.DataFrame(errors), "logs", f"model_errors__{ds}__{view}__{fs}")
        ctx.logger.warning("%d model/fold failures recorded (results/logs)", len(errors))
    return saved


# ----------------------------------------------------------------------------- stage 1 + 2
def run_eval_stage(ctx: Context, components: Tuple[str, ...], fs_method: str = "none", tag: str = "") -> None:
    for ds, view, bundle in ctx.iter_bundles():
        selections = load_selections(ctx, ds, view, fs_method) if fs_method != "none" else None
        tasks = make_tasks(ctx, bundle, fs_method, components, selections, tag)
        label = f"[{ds}/{view}/{fs_method}/{'+'.join(components)}]"
        ctx.logger.info("%s %d folds, n_jobs=%s", label, len(tasks), ctx.cfg["n_jobs"])
        results = run_tasks(evaluate_fold, tasks, ctx.cfg["n_jobs"], ctx, label)
        for p in _save_eval_results(ctx, ds, view, fs_method, results):
            ctx.logger.info("saved %s", p)


# ----------------------------------------------------------------------------- stage 3
def run_selection_stage(ctx: Context) -> None:
    cfg = ctx.cfg
    for ds, view, bundle in ctx.iter_bundles():
        tasks = make_tasks(ctx, bundle, "none", ("select",))
        label = f"[{ds}/{view}/select]"
        ctx.logger.info("%s %d folds (MI + GA)", label, len(tasks))
        results = run_tasks(select_fold, tasks, cfg["n_jobs"], ctx, label)
        sel_rows, hist_rows, mi_rows, lam_rows, curve_rows = [], [], [], [], []
        for res in results:
            for method, r in res["results"].items():
                n_u, n_c = bundle.n_units, bundle.n_columns
                sel_rows.append({
                    "run_id": ctx.run_id, "profile": cfg["profile"], "dataset_id": ds, "view": view, "method": method,
                    "repeat": res["repeat"], "fold": res["fold"], "seed": res["seed"], "outer_folds": cfg["outer_folds"],
                    "outer_repeats": cfg["outer_repeats"], "base_seed": cfg["seed"], "n_units_total": n_u,
                    "n_units_selected": r["n_units_selected"], "n_cols_total": n_c, "n_cols_selected": r["n_cols_selected"],
                    "reduction_units_pct": 100.0 * (n_u - r["n_units_selected"]) / n_u,
                    "reduction_cols_pct": 100.0 * (n_c - r["n_cols_selected"]) / n_c,
                    "selected_units": json.dumps(r["units"]), "inner_score": r["inner_score"], "runtime_s": r["runtime_s"],
                    "n_unique_evals": r["n_unique_evals"], "mi_k": r.get("k", np.nan), "ga_lambda": r.get("lambda", np.nan),
                    "ga_generations_run": r.get("generations_run", np.nan), "ga_best_fitness": r.get("fitness", np.nan),
                    "ga_params": json.dumps({k: v for k, v in cfg["feature_selection"]["ga"].items()}) if method == "ga" else ""})
                key = {"dataset_id": ds, "view": view, "method": method, "repeat": res["repeat"], "fold": res["fold"],
                       "profile": cfg["profile"], "run_id": ctx.run_id}
                if method == "ga":
                    h = r["history"].copy()
                    for k, v in key.items():
                        h[k] = v
                    hist_rows.append(h)
                    if r.get("lambda_search") is not None:
                        l = r["lambda_search"].copy()
                        for k, v in key.items():
                            l[k] = v
                        lam_rows.append(l)
                else:
                    s = r["scores"].copy()
                    c = r["k_curve"].copy()
                    for k, v in key.items():
                        s[k], c[k] = v, v
                    mi_rows.append(s)
                    curve_rows.append(c)
        ctx.store.save_df(pd.DataFrame(sel_rows), "feature_selection", f"selection_folds__{ds}__{view}")
        if hist_rows:
            ctx.store.save_df(pd.concat(hist_rows, ignore_index=True), "feature_selection", f"ga_fitness_history__{ds}__{view}")
        if lam_rows:
            ctx.store.save_df(pd.concat(lam_rows, ignore_index=True), "feature_selection", f"ga_lambda_search__{ds}__{view}")
        if mi_rows:
            ctx.store.save_df(pd.concat(mi_rows, ignore_index=True), "feature_selection", f"mi_scores__{ds}__{view}")
            ctx.store.save_df(pd.concat(curve_rows, ignore_index=True), "feature_selection", f"mi_k_curve__{ds}__{view}")
        _fulldata_selection(ctx, bundle)


def _fulldata_selection(ctx: Context, bundle) -> None:
    """Selection on ALL rows -> reduced dataset files for documentation / external use. NEVER used for evaluation (it saw all labels)."""
    cfg = ctx.cfg
    rows = []
    for method in ("mi", "ga"):
        r = select_units_for_fold(method, bundle.X, bundle.y, bundle.groups, bundle.schema, bundle.units, cfg, cfg["seed"])
        path = save_reduced_dataset(bundle, r["units"], method, ctx.root / "datasets" / "reduced",
                                    "Selection used ALL labels - for documentation/inspection only. Do NOT evaluate models on this file.",
                                    profile=cfg["profile"], overwrite=ctx.store.overwrite)
        rows.append({"dataset_id": bundle.dataset_id, "view": bundle.view, "method": method, "n_units_original": bundle.n_units,
                     "n_units_selected": r["n_units_selected"], "n_cols_original": bundle.n_columns, "n_cols_selected": r["n_cols_selected"],
                     "selected_units": json.dumps(r["units"]), "runtime_s": r["runtime_s"], "file": str(path.relative_to(ctx.root))})
    ctx.store.save_df(pd.DataFrame(rows), "reduced_datasets", f"fulldata_selection_summary__{bundle.dataset_id}__{bundle.view}")


def load_selections(ctx: Context, ds: str, view: str, method: str) -> Dict[Tuple[int, int], List[str]]:
    cfg = ctx.cfg
    versions = ctx.store.versions("feature_selection", f"selection_folds__{ds}__{view}")
    for _, path in reversed(versions):
        df = pd.read_csv(path)
        df = df[df["method"] == method]
        if df.empty:
            continue
        ok = (df["profile"].iloc[0] == cfg["profile"] and int(df["outer_folds"].iloc[0]) == cfg["outer_folds"]
              and int(df["outer_repeats"].iloc[0]) == cfg["outer_repeats"] and int(df["base_seed"].iloc[0]) == cfg["seed"])
        if ok:
            return {(int(r.repeat), int(r.fold)): json.loads(r.selected_units) for r in df.itertuples()}
    raise FileNotFoundError(f"No Stage-3 selection found for {ds}/{view}/{method} with profile '{cfg['profile']}' and the same fold/seed "
                            f"settings. Run `python main.py stage3 --profile {cfg['profile']}` first.")


# ----------------------------------------------------------------------------- stage 4 + advanced
def run_stage4(ctx: Context) -> None:
    for fs in ("mi", "ga"):
        run_eval_stage(ctx, ("base", "ensemble"), fs_method=fs)


def run_advanced_stage(ctx: Context, fs_method: str = "none") -> None:
    """GA-optimised adaptive weighted stacking vs reference models, evaluated on the SAME outer folds.
    fs_method = none | mi | ga  (mi/ga reuse the Stage-3 per-fold feature masks)."""
    ctx.cfg["models"]["ensemble"] = list(ctx.cfg["advanced"]["baselines"])
    run_eval_stage(ctx, ("base", "ensemble", "advanced"), fs_method=fs_method, tag="adv")
