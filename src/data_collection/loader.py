"""Dataset loading, label-free structural cleaning and feature *views*.

Cleaning done here uses NO label information and fits NO statistics:
  * id columns are removed, implausible values (valid_ranges) become NaN (imputed later inside CV folds)
  * constant columns are dropped (they carry no information)
  * identical feature rows are given the same ``group`` id so they can never straddle train/test
Scaling, imputation, encoding and feature selection are fitted inside each training fold only.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional

import numpy as np
import pandas as pd

from src.preprocessing.schema import (ITEM_PATTERN_DEFAULT, auto_unit_groups, build_units, detect_item_columns,
                                      infer_schema, normalise_columns)
from src.utils.config import resolve_path
from src.utils.io import file_sha256

log = logging.getLogger("evoensemble")


@dataclass
class DatasetBundle:
    dataset_id: str
    name: str
    view: str
    X: pd.DataFrame
    y: np.ndarray
    groups: np.ndarray
    schema: Dict[str, str]
    units: Dict[str, List[str]]
    item_cols: List[str] = field(default_factory=list)
    score_like_cols: List[str] = field(default_factory=list)
    meta: Dict[str, Any] = field(default_factory=dict)

    @property
    def n_rows(self) -> int:
        return int(len(self.y))

    @property
    def n_columns(self) -> int:
        return int(self.X.shape[1])

    @property
    def n_units(self) -> int:
        return len(self.units)

    def columns_for_units(self, unit_names: Iterable[str]) -> List[str]:
        wanted = {c for u in unit_names for c in self.units[u]}
        return [c for c in self.X.columns if c in wanted]


def _read_table(path: Path, sheet=0) -> pd.DataFrame:
    suffix = Path(path).suffix.lower()
    if suffix in (".xlsx", ".xlsm", ".xls"):
        return pd.read_excel(path, sheet_name=sheet)
    if suffix == ".csv":
        return pd.read_csv(path)
    raise ValueError(f"Unsupported file type: {path}")


def compute_duplicate_groups(X: pd.DataFrame) -> np.ndarray:
    """Integer group id per row; identical feature rows share an id."""
    hashed = pd.util.hash_pandas_object(X, index=False).to_numpy()
    codes, _ = pd.factorize(hashed)
    return codes.astype(int)


def load_dataset(dataset_id: str, ds_cfg: Dict[str, Any], global_cfg: Dict[str, Any],
                 data_dir: Optional[str] = None) -> DatasetBundle:
    data_dir_p = resolve_path(data_dir or global_cfg.get("data_dir", "datasets/raw"))
    path = data_dir_p / ds_cfg["file"]
    if not path.exists():
        raise FileNotFoundError(f"[{dataset_id}] file not found: {path}\n"
                                f"Copy the spreadsheet into {data_dir_p} (see README, step 3).")
    raw = _read_table(path, ds_cfg.get("sheet", 0))
    raw.columns = [str(c).strip() for c in raw.columns]
    rows_raw, cols_raw = raw.shape

    target = ds_cfg.get("target", global_cfg.get("target", "target"))
    if target not in raw.columns:
        raise KeyError(f"[{dataset_id}] target column '{target}' not found. Columns: {list(raw.columns)[:12]} ...")
    positive = ds_cfg.get("positive_label", global_cfg.get("positive_label", 1))

    raw = raw.loc[raw[target].notna()].reset_index(drop=True)
    y = (raw[target] == positive).astype(int).to_numpy()
    if y.sum() in (0, len(y)):
        raise ValueError(f"[{dataset_id}] positive_label={positive!r} not found or only one class present.")

    id_cols = [c for c in ds_cfg.get("id_columns", []) if c in raw.columns]
    X = raw.drop(columns=[target] + id_cols).copy()

    range_violations: Dict[str, int] = {}
    for col, bounds in (ds_cfg.get("valid_ranges") or {}).items():
        if col in X.columns:
            lo, hi = bounds
            v = X[col].astype(float)
            bad = (v < lo) | (v > hi)
            range_violations[col] = int(bad.sum())
            X[col] = v.mask(bad)

    dup_policy = global_cfg.get("duplicate_policy", "group")
    rows_before_dedupe = len(X)
    if dup_policy == "drop":
        keep = ~pd.concat([X, pd.Series(y, name="__y__")], axis=1).duplicated().to_numpy()
        X = X.loc[keep].reset_index(drop=True)
        y = y[keep]

    nun = X.nunique(dropna=False)
    const_cols = nun[nun <= 1].index.tolist()
    X = X.drop(columns=const_cols)

    schema0 = infer_schema(X)
    binary_flags = {c: t == "binary" for c, t in schema0.items()}
    groups0 = auto_unit_groups(list(X.columns), binary_flags)
    item_pat = ds_cfg.get("item_pattern") or global_cfg.get("item_pattern", ITEM_PATTERN_DEFAULT)
    items0 = detect_item_columns(list(X.columns), item_pat)
    score_like0 = [c for c in ds_cfg.get("score_like_columns", []) if c in X.columns]

    mapping = normalise_columns(list(X.columns))
    X = X.rename(columns=mapping)
    schema = {mapping[c]: t for c, t in schema0.items()}
    groups_n = {label: [mapping[c] for c in cols] for label, cols in groups0.items()}
    units = build_units(list(X.columns), groups_n)
    items = [mapping[c] for c in items0]
    score_like = [mapping[c] for c in score_like0]
    dup_groups = np.arange(len(X)) if dup_policy == "keep" else compute_duplicate_groups(X)

    meta = {
        "source_file": ds_cfg["file"], "sha256": file_sha256(path),
        "rows_raw": rows_raw, "cols_raw": cols_raw, "rows_used": int(len(X)), "rows_dropped_duplicates": int(rows_before_dedupe - len(X)),
        "id_columns_dropped": id_cols, "constant_columns_dropped": const_cols,
        "range_violations": range_violations, "duplicate_policy": dup_policy,
        "population": ds_cfg.get("population", ""), "instrument": ds_cfg.get("instrument", ""),
        "label_type": ds_cfg.get("label_type", ""), "target": target, "positive_label": positive,
        "age_column": mapping.get(ds_cfg.get("age_column"), None), "sex_column": mapping.get(ds_cfg.get("sex_column"), None),
        "age_unit": ds_cfg.get("age_unit", ""),
        "name_map": mapping, "original_names": {v: k for k, v in mapping.items()},
        "unit_groups": {k: v for k, v in units.items() if len(v) > 1},
    }
    log.info("[%s] loaded %d rows x %d feature columns (%d selection units), positives=%.1f%%",
             dataset_id, len(X), X.shape[1], len(units), 100 * y.mean())
    return DatasetBundle(dataset_id=dataset_id, name=ds_cfg.get("name", dataset_id), view="as_provided", X=X.reset_index(drop=True),
                         y=y, groups=dup_groups, schema=schema, units=units, item_cols=items, score_like_cols=score_like, meta=meta)


def apply_view(bundle: DatasetBundle, view_name: str, view_cfg: Dict[str, Any]) -> DatasetBundle:
    """Return a copy of ``bundle`` restricted to the columns of the requested feature view.
    Duplicate-groups are kept from the as-provided data so splits are identical across views."""
    drop = set()
    if view_cfg.get("drop_items"):
        drop |= set(bundle.item_cols)
    if view_cfg.get("drop_score_like"):
        drop |= set(bundle.score_like_cols)
    keep = [c for c in bundle.X.columns if c not in drop]
    if not keep:
        raise ValueError(f"[{bundle.dataset_id}] view '{view_name}' leaves no feature columns.")
    keep_set = set(keep)
    units = {u: [c for c in cols if c in keep_set] for u, cols in bundle.units.items()}
    units = {u: cols for u, cols in units.items() if cols}
    meta = dict(bundle.meta)
    meta["view_description"] = view_cfg.get("description", "")
    return DatasetBundle(dataset_id=bundle.dataset_id, name=bundle.name, view=view_name, X=bundle.X[keep].copy(), y=bundle.y,
                         groups=bundle.groups, schema={c: bundle.schema[c] for c in keep}, units=units,
                         item_cols=[c for c in bundle.item_cols if c in keep_set],
                         score_like_cols=[c for c in bundle.score_like_cols if c in keep_set], meta=meta)


def select_dataset_ids(dcfg: Dict[str, Any], wanted: Optional[Iterable[str]] = None) -> List[str]:
    all_ids = list(dcfg["datasets"].keys())
    if not wanted:
        return all_ids
    wanted = [w.strip() for w in wanted if w.strip()]
    missing = [w for w in wanted if w not in all_ids]
    if missing:
        raise ValueError(f"Unknown dataset id(s) {missing}. Available: {all_ids}")
    return wanted


def load_all(dcfg: Dict[str, Any], dataset_ids: Optional[Iterable[str]] = None) -> Dict[str, DatasetBundle]:
    return {d: load_dataset(d, dcfg["datasets"][d], dcfg) for d in select_dataset_ids(dcfg, dataset_ids)}
