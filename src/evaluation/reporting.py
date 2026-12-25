"""Post-processing: comparison tables (CSV + XLSX), figures and the markdown summary report."""
from __future__ import annotations

from typing import Any, Dict

import numpy as np
import pandas as pd

from src.evaluation.aggregate import (MODEL_DISPLAY, build_tables, best_models, base_vs_ensemble, load_fold_results, load_tables, summarize,
                                      write_tables_xlsx, _short)
from src.evaluation.comparison import (advanced_comparison, family_level, feature_selection_report, paired_original_vs_reduced,
                                       summarize_pairs, unit_frequency)
from src.evaluation.context import Context
from src.utils.markdown import df_to_markdown
from src.visualization import plots


def _filt(ctx: Context, df: pd.DataFrame) -> pd.DataFrame:
    if df is None or df.empty or "dataset_id" not in df.columns:
        return df
    return df[df.dataset_id.isin(ctx.dataset_ids) & df.view.isin(ctx.views)]


def collect(ctx: Context) -> Dict[str, Any]:
    prof = ctx.cfg["profile"]
    df, _ = load_fold_results(ctx.store, prof)
    if df.empty:
        any_df, _ = load_fold_results(ctx.store, None)
        avail = sorted(any_df["profile"].unique()) if len(any_df) else []
        raise FileNotFoundError(f"No fold results for profile '{prof}'. Profiles with results: {avail or 'none'}. "
                                f"Run the stages first (python main.py stage12 --profile {prof}).")
    df = _filt(ctx, df)
    summary = summarize(df)
    art: Dict[str, Any] = {"fold": df, "summary": summary, "tables": build_tables(summary), "best": best_models(summary),
                           "base_vs_ens": base_vs_ensemble(summary)}
    pairs = paired_original_vs_reduced(df)
    art["pairs"], art["pair_summary"] = pairs, summarize_pairs(pairs)
    art["family"] = family_level(art["pair_summary"])
    sel, _ = load_tables(ctx.store, ["feature_selection"], "selection_folds__", prof)
    sel = _filt(ctx, sel)
    art["selection"] = sel
    art["fs_report"] = feature_selection_report(sel) if len(sel) else pd.DataFrame()
    art["unit_freq"] = unit_frequency(sel) if len(sel) else pd.DataFrame()
    hist, _ = load_tables(ctx.store, ["feature_selection"], "ga_fitness_history__", prof)
    art["ga_history"] = _filt(ctx, hist)
    adv = df[df.stage.isin(["advanced", "adv_ref_base", "adv_ref_ensemble"])]
    s4 = df[df.stage.isin(["stage4_base", "stage4_ensemble"])]
    art["advanced"] = advanced_comparison(adv, s4) if len(adv) else pd.DataFrame()
    return art


# ----------------------------------------------------------------------------- compare
def run_compare(ctx: Context) -> Dict[str, Any]:
    art = collect(ctx)
    s = ctx.store
    s.save_df(art["summary"], "comparisons", "summary_all_models")
    s.save_df(art["best"], "comparisons", "best_model_per_dataset")
    s.save_df(art["base_vs_ens"], "comparisons", "ensemble_vs_best_base")
    if len(art["pairs"]):
        s.save_df(art["pairs"], "comparisons", "original_vs_reduced_paired_folds")
        s.save_df(art["pair_summary"], "comparisons", "original_vs_reduced_by_model")
        s.save_df(art["family"], "comparisons", "original_vs_reduced_summary")
    if len(art["fs_report"]):
        s.save_df(art["fs_report"], "feature_selection", "feature_selection_report")
        s.save_df(art["unit_freq"], "feature_selection", "feature_selection_unit_frequency")
    if len(art["advanced"]):
        s.save_df(art["advanced"], "advanced", "advanced_vs_baselines")
    xlsx = s.next_path("comparisons", "result_tables_1_to_4", ".xlsx")
    write_tables_xlsx(xlsx, art["tables"])
    ctx.logger.info("tables workbook: %s  (%d sheets)", xlsx, len(art["tables"]))
    return art


# ----------------------------------------------------------------------------- plots
def _best_overall(summary: pd.DataFrame, stages, fs: str) -> pd.DataFrame:
    d = summary[summary.stage.isin(stages) & (summary.fs_method == fs)].sort_values(["f1_mean", "fit_time_s_mean"], ascending=[False, True])
    d = d.groupby(["dataset_id", "view"], as_index=False).first()
    return d.rename(columns={"model": "best_model"})[["dataset_id", "view", "stage", "fs_method", "best_model"]]


def run_plots(ctx: Context) -> int:
    art = collect(ctx)
    summary, fold = art["summary"], art["fold"]
    prof = ctx.cfg["profile"]
    pred, _ = load_tables(ctx.store, ["base_classifiers", "ensembles", "reduced_datasets", "advanced"], "predictions__", prof)
    pred = _filt(ctx, pred)
    n = 0

    def save(fig, name):
        nonlocal n
        if fig is not None:
            ctx.store.save_fig(fig, "plots", name)
            n += 1

    views = sorted(summary.view.unique())
    from src.evaluation.aggregate import TABLE1_ORDER, TABLE2_ORDER, metric_table
    for v in views:
        sv = _short(v)
        save(plots.heatmap(metric_table(summary, "f1", "stage1_base", "none", v, TABLE1_ORDER, numeric=True), f"TABLE 1 - base classifiers, mean F1 ({v})"), f"heatmap_T1_f1_{sv}")
        save(plots.heatmap(metric_table(summary, "f1", "stage2_ensemble", "none", v, TABLE2_ORDER, numeric=True), f"TABLE 2 - ensembles, mean F1 ({v})"), f"heatmap_T2_f1_{sv}")
        for fs in ("mi", "ga"):
            save(plots.heatmap(metric_table(summary, "f1", "stage4_base", fs, v, TABLE1_ORDER, numeric=True), f"TABLE 3 - base on {fs.upper()}-reduced data, mean F1 ({v})"), f"heatmap_T3_f1_{sv}_{fs}")
            save(plots.heatmap(metric_table(summary, "f1", "stage4_ensemble", fs, v, TABLE2_ORDER, numeric=True), f"TABLE 4 - ensembles on {fs.upper()}-reduced data, mean F1 ({v})"), f"heatmap_T4_f1_{sv}_{fs}")
        save(plots.fold_boxplot(fold, "stage1_base", "none", v), f"boxplot_f1_base_{sv}")
        save(plots.fold_boxplot(fold, "stage2_ensemble", "none", v), f"boxplot_f1_ensembles_{sv}")
        best = _best_overall(summary[summary.view == v], ["stage1_base", "stage2_ensemble"], "none")
        if len(pred) and len(best):
            save(plots.confusion_grid(pred, best, f"Pooled confusion matrices of the best Stage 1/2 model ({v})"), f"confusion_best_{sv}")
            save(plots.roc_pr(pred, best, f"Best Stage 1/2 model per dataset ({v})"), f"roc_pr_best_{sv}")
        save(plots.fs_frequency_grid(art["unit_freq"], v) if len(art["unit_freq"]) else None, f"fs_selection_frequency_{sv}")
    save(plots.time_bars(summary, ["stage1_base"], "Training / prediction time - base classifiers"), "time_base_classifiers")
    save(plots.time_bars(summary, ["stage2_ensemble"], "Training / prediction time - ensembles"), "time_ensembles")
    if len(art["fs_report"]):
        save(plots.fs_reduction(art["fs_report"]), "fs_reduction")
        save(plots.ga_history(art["ga_history"]) if len(art["ga_history"]) else None, "ga_fitness_history")
    save(plots.delta_f1(art["family"]) if len(art["family"]) else None, "delta_f1_reduced_vs_original")
    save(plots.advanced_bars(art["advanced"]) if len(art["advanced"]) else None, "advanced_vs_baselines")
    ctx.logger.info("%d figures written to results/plots", n)
    return n


# ----------------------------------------------------------------------------- report
def _tbl(art, key):
    t = art["tables"].get(key)
    return df_to_markdown(t.reset_index()) if t is not None and len(t) else "_(not available)_"


def run_report(ctx: Context) -> str:
    art = collect(ctx)
    cfg = ctx.cfg
    leak = ctx.store.load_latest_df("audit", "leakage_audit")
    views = sorted(art["summary"].view.unique())
    L = [f"# EvoEnsemble-AI - experiment summary", "",
         f"* run: `{ctx.run_id}`  |  profile: **{cfg['profile']}**  |  outer CV: {cfg['outer_folds']} folds x {cfg['outer_repeats']} repeat(s)  |  inner folds: {cfg['inner_folds']}  |  tuning: {cfg['tuning_level']}  |  seed: {cfg['seed']}",
         f"* datasets: {', '.join(sorted(art['summary'].dataset_id.unique()))}  |  views: {', '.join(views)}",
         "", "> **Research screening prototype - not clinically validated and not a clinical decision tool.** All numbers below are computed from the supplied datasets "
         "by the code in this repository (mean ± std over outer cross-validation folds, positive class = ASD-traits label).", ""]
    L += ["## 1. Read this first - label circularity", ""]
    if leak is not None and len(leak):
        L.append(df_to_markdown(leak[[c for c in ["dataset_id", "risk_level", "best_item_sum_threshold", "threshold_rule_agreement", "probe_non_item_features_f1",
                                       "probe_non_item_features_auc", "trivial_all_positive_f1"] if c in leak.columns]]))
        L += ["", "Datasets flagged **CRITICAL** have a label that is a deterministic function of the questionnaire items. On the `as_provided` view (items kept) "
              "near-perfect scores are therefore an artefact of how the label was built, **not evidence of diagnostic ability**. Use the `leakage_controlled` view for honest signal "
              "and read F1 together with balanced accuracy, MCC and ROC-AUC (F1 alone rewards predicting the majority-positive class).", ""]
    else:
        L += ["_Run `python main.py audit` to add the leakage audit._", ""]
    L += ["## 2. Best model per dataset", "", df_to_markdown(art["best"][art["best"].stage.isin(["stage1_base", "stage2_ensemble"])].drop(columns=["n_models"])), ""]
    for tag, title in (("T1", "TABLE 1 - base classifiers (F1)"), ("T2", "TABLE 2 - ensembles (F1)")):
        L += [f"## {title}", ""]
        for v in views:
            L += [f"**view: {v}**", "", _tbl(art, f"{tag}_{_short(v)}_f1"), ""]
    L += ["Accuracy, precision, recall, ROC-AUC, balanced accuracy and MCC tables: `results/comparisons/result_tables_1_to_4__vNNN.xlsx`.", "",
          "## 3. Do ensembles beat the best single classifier?", "", df_to_markdown(art["base_vs_ens"]) if len(art["base_vs_ens"]) else "_n/a_", ""]
    if len(art["fs_report"]):
        fr = art["fs_report"][["dataset_id", "view", "method", "n_units_original", "n_cols_original", "n_units_selected_mean", "reduction_units_pct_mean",
                               "reduction_cols_pct_mean", "selection_time_s_mean", "stability_jaccard", "units_selected_in_majority"]]
        L += ["## 4. Feature-selection report (per outer fold, training data only)", "", df_to_markdown(fr), "",
              "`stability_jaccard` = mean pairwise Jaccard similarity of the selected sets across folds (1 = identical every fold).", ""]
        L += ["## 5. Reduced datasets", ""]
        for tag, title in (("T3", "TABLE 3 - base classifiers on reduced data (F1)"), ("T4", "TABLE 4 - ensembles on reduced data (F1)")):
            L += [f"### {title}", ""]
            for v in views:
                for fs in ("mi", "ga"):
                    L += [f"**{v} - {fs.upper()}**", "", _tbl(art, f"{tag}_{_short(v)}_{fs}_f1"), ""]
        if len(art["family"]):
            L += ["## 6. Original vs reduced (paired on identical folds)", "", df_to_markdown(art["family"]), "",
                  "`mean_delta_f1` > 0 means the reduced feature set scored higher on average over all models. Fewer features do not automatically mean better scores - "
                  "check `share_models_improved`, the paired Wilcoxon p-values in `results/comparisons/original_vs_reduced_by_model__vNNN.csv`, "
                  "fold stability (`mean_f1_std_*`) and the time/complexity deltas.", ""]
    if len(art["advanced"]):
        L += ["## 7. Research extension: GA-optimised adaptive weighted stacking (GA-AWS)", "", df_to_markdown(art["advanced"]), "",
              "Treat as an experiment, not an assumed improvement: comparators were chosen post hoc by mean test F1 (favourable to the baseline).", ""]
    L += ["## Limitations", "",
          "* Questionnaire-derived screening labels, not clinical diagnoses. Datasets share one provenance family (ASDTests-style apps) - possible overlap is listed in the audit report.",
          "* No participant identifiers: identical rows are grouped so duplicates never cross train/test, but repeated respondents cannot be detected.",
          "* Small samples (D6: 104 rows) -> wide fold-to-fold variance; do not over-interpret rankings.",
          "* Results depend on the profile used (`smoke` = pipeline check only). Report `standard`/`thorough` numbers.", ""]
    md = "\n".join(L)
    path = ctx.store.save_text(md, "comparisons", "summary_report")
    (ctx.reports_path / f"summary_report__{ctx.run_id}.md").write_text(md, encoding="utf-8")
    ctx.logger.info("report: %s", path)
    return md


# ----------------------------------------------------------------------------- interpretability
def run_interpret(ctx: Context, model_name: str = "random_forest") -> pd.DataFrame:
    from src.evaluation.interpretability import unit_permutation_importance
    frames = [unit_permutation_importance(b, model_name, ctx.cfg["seed"]) for _, _, b in ctx.iter_bundles()]
    df = pd.concat(frames, ignore_index=True)
    ctx.store.save_df(df, "comparisons", f"permutation_importance_{model_name}")
    import matplotlib.pyplot as plt
    import seaborn as sns
    for view, g in df.groupby("view"):
        top = g.sort_values("importance_f1_drop_mean", ascending=False).groupby("dataset_id").head(6)
        fig, ax = plt.subplots(figsize=(9, max(4, 0.32 * len(top) + 1.5)))
        sns.barplot(data=top, y=top.dataset_id + " / " + top.unit, x="importance_f1_drop_mean", ax=ax, color="#3b7dd8")
        ax.set_xlabel("F1 drop when the feature group is permuted (one grouped hold-out split)")
        ax.set_ylabel("")
        ax.set_title(f"Unit permutation importance - {model_name} - view: {view}")
        ctx.store.save_fig(fig, "plots", f"permutation_importance_{_short(view)}")
    return df
