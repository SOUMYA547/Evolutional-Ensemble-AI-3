#!/usr/bin/env python
"""EvoEnsemble-AI command line interface.

    python main.py doctor                       # environment + data check
    python main.py audit                        # data quality + leakage audit (run this first)
    python main.py all --profile quick          # audit -> prepare -> stage12 -> stage3 -> stage4 -> compare -> plots -> report
    python main.py stage12 --profile standard --n-jobs 8
    python main.py --help

Research screening prototype - NOT a clinical decision tool.
"""
import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v, "1")          # one BLAS thread per worker: parallelism is across CV folds

import argparse
import platform
import sys
import time
import warnings

warnings.filterwarnings("ignore")
os.environ.setdefault("PYTHONWARNINGS", "ignore")       # also silence warnings inside joblib worker processes

COMMANDS = ["doctor", "audit", "prepare", "stage1", "stage2", "stage12", "stage3", "stage4", "compare", "plots", "report",
            "advanced", "interpret", "all", "dashboard"]


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="EvoEnsemble-AI: multi-dataset ML benchmarking with evolutionary feature optimisation.")
    p.add_argument("command", choices=COMMANDS)
    p.add_argument("--profile", default=None, help="smoke | quick | standard | thorough (configs/experiment.yaml). Default: quick")
    p.add_argument("--datasets", default=None, help="comma list, e.g. D1,D3 (default: all in configs/datasets.yaml)")
    p.add_argument("--views", default=None, help="comma list: as_provided,leakage_controlled (default: both)")
    p.add_argument("--n-jobs", type=int, default=None, help="parallel outer folds (-1 = all cores)")
    p.add_argument("--seed", type=int, default=None)
    p.add_argument("--fs", default="none", choices=["none", "mi", "ga"], help="advanced: feature set (none | MI mask | GA mask)")
    p.add_argument("--results-dir", default="results")
    p.add_argument("--reports-dir", default="reports")
    p.add_argument("--overwrite", action="store_true", help="replace the newest result version instead of creating a new one")
    p.add_argument("--no-predictions", action="store_true", help="do not store per-row predictions (smaller results, no ROC/confusion plots)")
    p.add_argument("--log-level", default="INFO")
    return p


def build_context(args):
    from src.evaluation.context import Context, new_run_id
    from src.data_collection.loader import select_dataset_ids
    from src.utils.config import load_datasets_config, load_experiment_config, resolve_path
    from src.utils.io import ResultStore
    from src.utils.logging_utils import setup_logging
    from src.utils.seed import set_global_seed

    overrides = {}
    if args.n_jobs is not None:
        overrides["n_jobs"] = args.n_jobs
    if args.seed is not None:
        overrides["seed"] = args.seed
    if args.no_predictions:
        overrides["store_predictions"] = False
    cfg = load_experiment_config(args.profile, overrides)
    dcfg = load_datasets_config()
    ids = select_dataset_ids(dcfg, args.datasets.split(",") if args.datasets else None)
    views = [v.strip() for v in args.views.split(",")] if args.views else list(dcfg["views"])
    bad = [v for v in views if v not in dcfg["views"]]
    if bad:
        raise ValueError(f"unknown view(s) {bad}; available: {list(dcfg['views'])}")
    run_id = new_run_id(cfg["profile"])
    results_dir = resolve_path(args.results_dir)
    store = ResultStore(results_dir, overwrite=args.overwrite)
    logger = setup_logging(results_dir / "logs", args.log_level, run_id=run_id)
    set_global_seed(cfg["seed"])
    ctx = Context(cfg=cfg, dcfg=dcfg, store=store, logger=logger, run_id=run_id, dataset_ids=ids, views=views,
                  reports_dir=resolve_path(args.reports_dir))
    _write_manifest(ctx, args.command)
    return ctx


def _write_manifest(ctx, command: str) -> None:
    import numpy, pandas, sklearn, joblib
    versions = {"python": platform.python_version(), "platform": platform.platform(), "numpy": numpy.__version__,
                "pandas": pandas.__version__, "scikit-learn": sklearn.__version__, "joblib": joblib.__version__}
    for mod in ("xgboost", "deap", "scipy", "matplotlib", "seaborn"):
        try:
            versions[mod] = __import__(mod).__version__
        except Exception:
            versions[mod] = "not installed"
    from src.utils.config import resolve_path
    from src.utils.io import file_sha256
    files = {}
    for d in ctx.dataset_ids:
        f = resolve_path(ctx.dcfg["data_dir"]) / ctx.dcfg["datasets"][d]["file"]
        files[d] = {"file": f.name, "sha256": file_sha256(f) if f.exists() else "MISSING"}
    ctx.store.save_json({"run_id": ctx.run_id, "command": command, "argv": sys.argv[1:], "config": ctx.cfg, "datasets": files,
                         "views": ctx.views, "environment": versions}, "logs", f"run_manifest__{ctx.run_id}")


# ----------------------------------------------------------------------------- commands
def cmd_doctor(args) -> int:
    from src.utils.config import load_datasets_config, resolve_path
    ok = True

    def line(flag, msg):
        nonlocal ok
        ok = ok and flag
        print(("[ OK ] " if flag else "[FAIL] ") + msg)

    line(sys.version_info >= (3, 10), f"Python {platform.python_version()} (need >= 3.10)")
    for mod in ("numpy", "pandas", "scipy", "sklearn", "xgboost", "deap", "matplotlib", "seaborn", "joblib", "openpyxl", "yaml"):
        try:
            m = __import__(mod)
            line(True, f"{mod} {getattr(m, '__version__', '')}")
        except Exception as exc:
            line(False, f"{mod} NOT importable ({exc.__class__.__name__}) -> pip install -r requirements.txt")
    dcfg = load_datasets_config()
    for d, c in dcfg["datasets"].items():
        f = resolve_path(dcfg["data_dir"]) / c["file"]
        line(f.exists(), f"{d}: {f.name}" + ("" if f.exists() else "   <- copy the spreadsheet into datasets/raw/"))
    try:
        t = resolve_path("results") / ".write_test"
        t.write_text("x")
        t.unlink()
        line(True, "results/ is writable")
    except Exception as exc:
        line(False, f"results/ not writable: {exc}")
    print(f"CPU cores: {os.cpu_count()}  -> suggested: --n-jobs {max(1, (os.cpu_count() or 2) - 2)}")
    print("\nAll checks passed." if ok else "\nFix the [FAIL] items above, then re-run `python main.py doctor`.")
    return 0 if ok else 1


def cmd_audit(ctx) -> None:
    from src.data_collection.audit import run_audit
    bundles = {d: ctx.base_bundle(d) for d in ctx.dataset_ids}
    res = run_audit(bundles, ctx.store, ctx.cfg["seed"], ctx.reports_path, ctx.run_id)
    leak = res["leakage"]
    print("\nLeakage audit (label vs questionnaire-item sum):")
    for _, r in leak.iterrows():
        print(f"  {r['dataset_id']}: {r['risk_level']:8s} rule agreement {r['threshold_rule_agreement']:.1%} | "
              f"CV F1 items-only {r['probe_items_only_f1']:.3f} / without items {r['probe_non_item_features_f1']:.3f} (AUC {r['probe_non_item_features_auc']:.3f})")
    print(f"\nFull report: reports/dataset_audit_report__{ctx.run_id}.md")


def cmd_prepare(ctx) -> None:
    from src.preprocessing.cleaning import export_processed
    for d, v, b in ctx.iter_bundles():
        paths = export_processed(b, ctx.root / "datasets" / "processed")
        ctx.logger.info("processed %s/%s -> %s", d, v, paths["csv"].relative_to(ctx.root))


def run_command(cmd: str, ctx, args) -> None:
    from src.evaluation import reporting, stages
    if cmd == "audit":
        cmd_audit(ctx)
    elif cmd == "prepare":
        cmd_prepare(ctx)
    elif cmd == "stage1":
        stages.run_eval_stage(ctx, ("base",))
    elif cmd == "stage2":
        stages.run_eval_stage(ctx, ("ensemble",))
    elif cmd == "stage12":
        stages.run_eval_stage(ctx, ("base", "ensemble"))
    elif cmd == "stage3":
        stages.run_selection_stage(ctx)
    elif cmd == "stage4":
        stages.run_stage4(ctx)
    elif cmd == "compare":
        reporting.run_compare(ctx)
    elif cmd == "plots":
        reporting.run_plots(ctx)
    elif cmd == "report":
        reporting.run_report(ctx)
    elif cmd == "advanced":
        stages.run_advanced_stage(ctx, args.fs)
    elif cmd == "interpret":
        reporting.run_interpret(ctx)
    else:
        raise ValueError(cmd)


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    if args.command == "doctor":
        return cmd_doctor(args)
    if args.command == "dashboard":
        import subprocess
        try:
            import streamlit  # noqa: F401
        except ImportError:
            print("Streamlit is optional: pip install streamlit   (then re-run `python main.py dashboard`)")
            return 1
        return subprocess.call([sys.executable, "-m", "streamlit", "run", "dashboard/app.py"])
    try:
        ctx = build_context(args)
    except (ValueError, FileNotFoundError, KeyError) as exc:
        print(f"Configuration error: {exc}")
        return 2
    t0 = time.perf_counter()
    ctx.logger.info("EvoEnsemble-AI | command=%s | profile=%s | datasets=%s | views=%s | n_jobs=%s | run_id=%s", args.command,
                    ctx.cfg["profile"], ",".join(ctx.dataset_ids), ",".join(ctx.views), ctx.cfg["n_jobs"], ctx.run_id)
    try:
        if args.command == "all":
            for step in ("audit", "prepare", "stage12", "stage3", "stage4", "compare", "plots", "report"):
                ts = time.perf_counter()
                ctx.logger.info("======== %s ========", step)
                run_command(step, ctx, args)
                ctx.logger.info("======== %s finished in %.1fs ========", step, time.perf_counter() - ts)
        else:
            run_command(args.command, ctx, args)
    except FileNotFoundError as exc:
        ctx.logger.error("%s", exc)
        return 3
    ctx.logger.info("done in %.1f s. Results: %s", time.perf_counter() - t0, ctx.store.root)
    return 0


if __name__ == "__main__":
    sys.exit(main())
