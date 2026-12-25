"""Export clean, training-ready datasets (no fitted statistics are applied here)."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Dict

from src.data_collection.loader import DatasetBundle


def export_processed(bundle: DatasetBundle, out_dir) -> Dict[str, Path]:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    df = bundle.X.copy()
    df["target"] = bundle.y
    df["dup_group"] = bundle.groups
    csv_path = out_dir / f"{bundle.dataset_id}__{bundle.view}.csv"
    df.to_csv(csv_path, index=False)
    schema_path = out_dir / f"{bundle.dataset_id}__{bundle.view}__schema.json"
    schema_path.write_text(json.dumps({
        "dataset_id": bundle.dataset_id, "name": bundle.name, "view": bundle.view,
        "n_rows": bundle.n_rows, "n_columns": bundle.n_columns, "n_units": bundle.n_units,
        "positive_rate": float(bundle.y.mean()), "column_types": bundle.schema, "selection_units": bundle.units,
        "item_columns": bundle.item_cols, "score_like_columns": bundle.score_like_cols,
        "source_file": bundle.meta.get("source_file"), "sha256": bundle.meta.get("sha256"),
        "note": "Cleaned only (ids/constants removed, implausible values -> NaN). Scaling/imputation/encoding/feature "
                "selection are fitted inside each CV training fold, never on this file as a whole.",
    }, indent=2), encoding="utf-8")
    return {"csv": csv_path, "schema": schema_path}
