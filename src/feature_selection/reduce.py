"""Reduced datasets (selected features only)."""
from __future__ import annotations

import json
from pathlib import Path
from typing import List

from src.data_collection.loader import DatasetBundle
from src.utils.io import ResultStore


def save_reduced_dataset(bundle: DatasetBundle, selected_units: List[str], method: str, out_dir, note: str,
                         profile: str = "run", overwrite: bool = False) -> Path:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    cols = bundle.columns_for_units(selected_units)
    df = bundle.X[cols].copy()
    df["target"] = bundle.y
    df["dup_group"] = bundle.groups
    stem = f"{bundle.dataset_id}__{bundle.view}__{method}__fulldata_selection__{profile}"
    path = ResultStore(out_dir, overwrite=overwrite).next_path("", stem, ".csv")          # versioned: ..__v001.csv
    df.to_csv(path, index=False)
    path.with_suffix(".json").write_text(json.dumps({
        "dataset_id": bundle.dataset_id, "view": bundle.view, "method": method, "selected_units": selected_units,
        "selected_columns": cols, "n_units_original": bundle.n_units, "n_units_selected": len(selected_units),
        "n_columns_original": bundle.n_columns, "n_columns_selected": len(cols), "note": note}, indent=2), encoding="utf-8")
    return path
