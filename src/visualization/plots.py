"""Figures (matplotlib / seaborn, non-interactive backend). Every function returns a Figure or None when there is nothing to draw."""
from __future__ import annotations

import json
from typing import Dict, List, Optional

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import auc, confusion_matrix, precision_recall_curve, roc_curve

from src.evaluation.aggregate import MODEL_DISPLAY

sns.set_theme(style="whitegrid", context="notebook")


def heatmap(matrix: pd.DataFrame, title: str, vmin: float = 0.0, vmax: float = 1.0, fmt: str = ".2f"):
    if matrix is None or matrix.empty:
        return None
    fig, ax = plt.subplots(figsize=(max(6, 0.95 * matrix.shape[1] + 2), max(3, 0.6 * matrix.shape[0] + 1.5)))
    sns.heatmap(matrix.astype(float), annot=True, fmt=fmt, cmap="viridis", vmin=vmin, vmax=vmax, cbar_kws={"label": "mean over outer folds"}, ax=ax)
    ax.set_title(title)
    ax.set_xlabel("")
    plt.setp(ax.get_xticklabels(), rotation=35, ha="right")
    return fig


def fold_boxplot(df: pd.DataFrame, stage: str, fs: str, view: str, metric: str = "f1", title: str = ""):
    d = df[(df.stage == stage) & (df.fs_method == fs) & (df.view == view)].copy()
    if d.empty:
        return None
    d["Model"] = d.model.map(lambda m: MODEL_DISPLAY.get(m, m))
    fig, ax = plt.subplots(figsize=(max(8, 0.9 * d.Model.nunique() + 3), 5))
    sns.boxplot(data=d, x="Model", y=metric, hue="dataset_id", ax=ax, fliersize=2)
    ax.set_title(title or f"{metric} across outer folds - {stage} / {fs} / {view}")
    plt.setp(ax.get_xticklabels(), rotation=35, ha="right")
    ax.legend(title="Dataset", bbox_to_anchor=(1.01, 1), loc="upper left")
    return fig


def _pooled(pred: pd.DataFrame, row) -> pd.DataFrame:
    return pred[(pred.dataset_id == row.dataset_id) & (pred.view == row.view) & (pred.stage == row.stage) &
                (pred.fs_method == row.fs_method) & (pred.model == row.best_model)]


def confusion_grid(pred: pd.DataFrame, best: pd.DataFrame, title: str):
    if best.empty or pred.empty:
        return None
    n = len(best)
    cols = min(3, n)
    rows = int(np.ceil(n / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(4.2 * cols, 3.8 * rows), squeeze=False)
    for ax, (_, r) in zip(axes.ravel(), best.iterrows()):
        p = _pooled(pred, r)
        if p.empty:
            ax.axis("off")
            continue
        cm = confusion_matrix(p.y_true, p.y_pred, labels=[0, 1])
        sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", cbar=False, ax=ax, xticklabels=["neg", "pos"], yticklabels=["neg", "pos"])
        ax.set_title(f"{r.dataset_id}: {MODEL_DISPLAY.get(r.best_model, r.best_model)}", fontsize=10)
        ax.set_xlabel("predicted")
        ax.set_ylabel("true")
    for ax in axes.ravel()[n:]:
        ax.axis("off")
    fig.suptitle(title, y=1.02)
    fig.tight_layout()
    return fig


def roc_pr(pred: pd.DataFrame, best: pd.DataFrame, title: str):
    if best.empty or pred.empty:
        return None
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 4.6))
    for _, r in best.iterrows():
        p = _pooled(pred, r)
        if p.empty or p.y_true.nunique() < 2:
            continue
        fpr, tpr, _ = roc_curve(p.y_true, p.y_score)
        pr, rc, _ = precision_recall_curve(p.y_true, p.y_score)
        lab = f"{r.dataset_id} {MODEL_DISPLAY.get(r.best_model, r.best_model)}"
        a1.plot(fpr, tpr, label=f"{lab} (AUC {auc(fpr, tpr):.2f})")
        a2.plot(rc, pr, label=lab)
    a1.plot([0, 1], [0, 1], "k--", lw=0.8)
    a1.set(xlabel="false positive rate", ylabel="true positive rate", title="ROC (pooled test folds)")
    a2.set(xlabel="recall", ylabel="precision", title="Precision-recall (pooled test folds)")
    a1.legend(fontsize=7)
    fig.suptitle(title)
    fig.tight_layout()
    return fig


def time_bars(summary: pd.DataFrame, stage_list: List[str], title: str):
    d = summary[summary.stage.isin(stage_list) & (summary.fs_method == "none")]
    if d.empty:
        return None
    g = d.groupby("model")[["fit_time_s_mean", "predict_time_s_mean"]].mean()
    g.index = [MODEL_DISPLAY.get(m, m) for m in g.index]
    g = g.sort_values("fit_time_s_mean")
    fig, ax = plt.subplots(figsize=(8, max(3, 0.4 * len(g) + 1.5)))
    y = np.arange(len(g))
    ax.barh(y - 0.2, g.fit_time_s_mean, height=0.4, label="fit (train fold)")
    ax.barh(y + 0.2, g.predict_time_s_mean, height=0.4, label="predict (test fold)")
    ax.set_yticks(y)
    ax.set_yticklabels(g.index)
    ax.set_xscale("log")
    ax.set_xlabel("seconds (log scale, mean over datasets/views/folds)")
    ax.set_title(title)
    ax.legend()
    return fig


def fs_reduction(fs_rep: pd.DataFrame, title: str = "Feature reduction by selection method"):
    if fs_rep.empty:
        return None
    d = fs_rep.copy()
    d["ds_view"] = d.dataset_id + " / " + d.view.str.replace("leakage_controlled", "controlled").str.replace("as_provided", "as-provided")
    fig, ax = plt.subplots(figsize=(10, max(3.5, 0.45 * d.ds_view.nunique() + 1.5)))
    sns.barplot(data=d, y="ds_view", x="reduction_units_pct_mean", hue="method", ax=ax, orient="h")
    ax.set_xlabel("mean feature-unit reduction % (over outer folds)")
    ax.set_ylabel("")
    ax.set_title(title)
    return fig


def fs_frequency_grid(freq: pd.DataFrame, view: str):
    d = freq[freq.view == view]
    if d.empty:
        return None
    dsets = sorted(d.dataset_id.unique())
    cols = min(3, len(dsets))
    rows = int(np.ceil(len(dsets) / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(5 * cols, 4.6 * rows), squeeze=False)
    for ax, ds in zip(axes.ravel(), dsets):
        m = d[d.dataset_id == ds].pivot_table(index="unit", columns="method", values="selection_frequency", fill_value=0.0)
        for meth in ("mi", "ga"):
            if meth not in m.columns:
                m[meth] = 0.0
        m = m[["mi", "ga"]].sort_values(["ga", "mi"], ascending=False).head(18)
        sns.heatmap(m, annot=True, fmt=".1f", cmap="Greens", vmin=0, vmax=1, cbar=False, ax=ax)
        ax.set_title(ds)
        ax.set_ylabel("")
    for ax in axes.ravel()[len(dsets):]:
        ax.axis("off")
    fig.suptitle(f"Selection frequency across outer folds - view: {view}", y=1.01)
    fig.tight_layout()
    return fig


def ga_history(hist: pd.DataFrame, title: str = "GA fitness history (mean over folds)"):
    if hist.empty:
        return None
    d = hist.groupby(["dataset_id", "view", "generation"], as_index=False)[["best_fitness", "mean_fitness"]].mean()
    keys = d[["dataset_id", "view"]].drop_duplicates().itertuples(index=False)
    fig, ax = plt.subplots(figsize=(8, 4.8))
    for ds, view in keys:
        s = d[(d.dataset_id == ds) & (d.view == view)]
        ax.plot(s.generation, s.best_fitness, marker="o", ms=3, label=f"{ds}/{view[:6]} best")
    ax.set(xlabel="generation", ylabel="best fitness (F1 - lambda * size)", title=title)
    ax.legend(fontsize=7, ncol=2)
    return fig


def delta_f1(family: pd.DataFrame, title: str = "Reduced vs original: mean delta F1 over models"):
    if family.empty:
        return None
    d = family.copy()
    d["label"] = d.dataset_id + " / " + d.view.str.replace("leakage_controlled", "controlled").str.replace("as_provided", "as-provided") + " / " + d.stage.str.replace("stage4_", "")
    fig, ax = plt.subplots(figsize=(10, max(3.5, 0.32 * d.label.nunique() + 1.5)))
    sns.barplot(data=d, y="label", x="mean_delta_f1", hue="fs_method", ax=ax, orient="h")
    ax.axvline(0, color="k", lw=0.8)
    ax.set_xlabel("mean delta F1 (reduced - original), same folds")
    ax.set_ylabel("")
    ax.set_title(title)
    return fig


def advanced_bars(comp: pd.DataFrame, title: str = "GA-AWS vs baselines (mean F1)"):
    if comp.empty:
        return None
    d = comp.copy()
    d["lab"] = d.dataset_id + "/" + d.view.str[:6]
    fig, ax = plt.subplots(figsize=(11, 5))
    sns.barplot(data=d, x="lab", y="delta_f1_mean", hue="comparator", ax=ax)
    ax.axhline(0, color="k", lw=0.8)
    ax.set_ylabel("GA-AWS F1 minus comparator F1")
    ax.set_xlabel("")
    ax.set_title(title)
    ax.legend(fontsize=6, bbox_to_anchor=(1.01, 1), loc="upper left")
    return fig
