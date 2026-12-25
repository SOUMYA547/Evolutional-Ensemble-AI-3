"""EvoEnsemble-AI experiment dashboard.

RESEARCH SCREENING PROTOTYPE - not a clinical decision tool.  Start with:   python main.py dashboard
(optional extra: pip install streamlit).  Build only AFTER the batch pipeline works: it calls the very same fold runner.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import pandas as pd
import streamlit as st

from src.base_models.registry import BASE_SPECS
from src.data_collection.loader import apply_view, load_dataset
from src.ensemble.registry import ENSEMBLE_DISPLAY
from src.evaluation.aggregate import MODEL_DISPLAY, load_fold_results, summarize
from src.evaluation.runner import FoldTask, evaluate_fold, select_fold
from src.preprocessing.splits import outer_splits
from src.utils.config import load_datasets_config, load_experiment_config
from src.utils.io import ResultStore

st.set_page_config(page_title="EvoEnsemble-AI", layout="wide")
st.title("EvoEnsemble-AI - experiment dashboard")
st.error("RESEARCH SCREENING PROTOTYPE - not a clinical decision tool. Labels are questionnaire-derived screening outcomes, not diagnoses.")

dcfg = load_datasets_config()
store = ResultStore(ROOT / "results")
METRICS = ["f1", "accuracy", "precision", "recall", "roc_auc", "balanced_accuracy", "mcc"]


def leakage_note(ds: str, view: str) -> None:
    leak = store.load_latest_df("audit", "leakage_audit")
    if leak is None or ds not in set(leak.dataset_id):
        st.info("Run `python main.py audit` to see the label-leakage audit for this dataset.")
        return
    r = leak[leak.dataset_id == ds].iloc[0]
    if r["risk_level"] in ("CRITICAL", "HIGH") and view == "as_provided":
        st.warning(f"{ds}: leakage risk **{r['risk_level']}** - the label equals a threshold on the questionnaire items "
                   f"(agreement {r['threshold_rule_agreement']:.1%}). Scores on this view are circular, not diagnostic skill.")
    elif view == "leakage_controlled":
        st.success(f"{ds}: leakage-controlled view (items removed). Expect weak signal; compare F1 with the trivial all-positive F1 "
                   f"({r.get('trivial_all_positive_f1', float('nan')):.3f}) and read ROC-AUC / balanced accuracy.")


def run_experiment(ds, view, base_models, ensembles, fs, profile, folds, seed):
    cfg = load_experiment_config(profile, overrides={"outer_folds": int(folds), "seed": int(seed), "store_predictions": False,
                                                     "models": {"base": base_models, "ensemble": ensembles}})
    bundle = apply_view(load_dataset(ds, dcfg["datasets"][ds], dcfg), view, dcfg["views"][view])
    rows, sel_rows = [], []
    for r, f, tr, te in outer_splits(bundle.y, bundle.groups, cfg["outer_folds"], cfg["outer_repeats"], cfg["seed"]):
        task = FoldTask(dataset_id=ds, view=view, fs_method=fs, repeat=r, fold=f, train_idx=tr, test_idx=te, X=bundle.X, y=bundle.y,
                        groups=bundle.groups, schema=bundle.schema, units=bundle.units, cfg=cfg, components=("base", "ensemble"), run_id="dashboard")
        if fs != "none":
            sres = select_fold(task, (fs,))["results"][fs]
            task.selected_units = sres["units"]
            sel_rows.append({"repeat": r, "fold": f, "n_units_selected": len(sres["units"]), "n_units_total": bundle.n_units,
                             "selected_units": ", ".join(sres["units"]), "selection_time_s": sres["runtime_s"]})
        out = evaluate_fold(task)
        rows += out["rows"]
        for e in out["errors"]:
            st.warning(f"{e['model']} failed in fold {f}: {e['error']}")
    return pd.DataFrame(rows), pd.DataFrame(sel_rows)


tab_run, tab_res = st.tabs(["Run an experiment", "Compare stored results"])

with tab_run:
    c1, c2, c3 = st.columns(3)
    ds = c1.selectbox("Dataset", list(dcfg["datasets"]), format_func=lambda d: f"{d} - {dcfg['datasets'][d]['name']}")
    view = c2.selectbox("Feature view", list(dcfg["views"]))
    fs = c3.radio("Feature selection", ["none", "mi", "ga"], horizontal=True,
                  format_func=lambda x: {"none": "none (all features)", "mi": "Mutual Information", "ga": "Genetic Algorithm"}[x])
    leakage_note(ds, view)
    base_sel = st.multiselect("Base classifiers", list(BASE_SPECS), default=["LogReg", "DecisionTree", "NaiveBayes"],
                              format_func=lambda m: MODEL_DISPLAY.get(m, m))
    ens_sel = st.multiselect("Ensemble strategies (voting / averaging / stacking need >= 2 base classifiers)", list(ENSEMBLE_DISPLAY),
                             default=["soft_voting", "random_forest"], format_func=lambda m: MODEL_DISPLAY.get(m, m))
    c4, c5, c6 = st.columns(3)
    profile = c4.selectbox("Budget profile (tuning / GA size)", ["smoke", "quick"])
    folds = c5.slider("Outer CV folds", 3, 5, 3)
    seed = c6.number_input("Random seed", value=42, step=1)
    if st.button("Run experiment"):
        if not base_sel and not ens_sel:
            st.error("Select at least one model.")
        else:
            with st.spinner("Running leak-free cross-validation ..."):
                df, sel = run_experiment(ds, view, base_sel, ens_sel, fs, profile, folds, seed)
            if df.empty:
                st.error("No results were produced.")
            else:
                st.session_state["last_run"] = (df, sel)
    if "last_run" in st.session_state:
        df, sel = st.session_state["last_run"]
        summ = df.groupby(["stage", "model"])[METRICS].agg(["mean", "std"]).round(3)
        summ.columns = [f"{a}_{b}" for a, b in summ.columns]
        st.subheader("Mean / std over outer folds")
        st.dataframe(summ.reset_index())
        st.bar_chart(df.groupby("model")["f1"].mean())
        if len(sel):
            st.subheader("Features selected per fold (training data only)")
            st.dataframe(sel)
        st.download_button("Download fold-level results (CSV)", df.to_csv(index=False), "evoensemble_dashboard_results.csv", "text/csv")

with tab_res:
    prof = st.selectbox("Profile of stored results", ["smoke", "quick", "standard", "thorough"], index=1, key="res_profile")
    fold_df, _ = load_fold_results(store, prof)
    if fold_df.empty:
        st.info("No stored results for this profile yet. Run `python main.py all --profile " + prof + "` first.")
    else:
        summ = summarize(fold_df)
        a, b, c, d = st.columns(4)
        sd = a.multiselect("Dataset", sorted(summ.dataset_id.unique()), default=sorted(summ.dataset_id.unique()))
        sv = b.multiselect("View", sorted(summ.view.unique()), default=sorted(summ.view.unique()))
        ss = c.multiselect("Stage", sorted(summ.stage.unique()), default=[s for s in sorted(summ.stage.unique()) if s.startswith("stage")])
        sf = d.multiselect("Feature selection", sorted(summ.fs_method.unique()), default=sorted(summ.fs_method.unique()))
        view_df = summ[summ.dataset_id.isin(sd) & summ.view.isin(sv) & summ.stage.isin(ss) & summ.fs_method.isin(sf)]
        metric = st.selectbox("Metric", METRICS)
        cols = ["dataset_id", "view", "stage", "fs_method", "model", f"{metric}_mean", f"{metric}_std", "fit_time_s_mean", "predict_time_s_mean", "n_folds"]
        st.dataframe(view_df[cols].sort_values(f"{metric}_mean", ascending=False).round(4))
        st.download_button("Export table (CSV)", view_df[cols].to_csv(index=False), "evoensemble_summary.csv", "text/csv")
