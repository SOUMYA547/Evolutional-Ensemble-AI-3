from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.data_collection.loader import apply_view, load_dataset
from src.utils.config import ROOT


def _write(tmp_path):
    df = pd.DataFrame({"id": range(8), "A1_Score": [1, 0, 1, 0, 1, 1, 0, 0], "A2_Score": [1, 1, 0, 0, 1, 1, 0, 1],
                       "age": [5, 6, 7, 383, 9, 5, 6, 7], "const": [1] * 8, "eth_a": [1, 0, 1, 0, 1, 1, 0, 0], "eth_b": [0, 1, 0, 1, 0, 0, 1, 1],
                       "ASD_traits": [1, 0, 1, 0, 1, 1, 0, 0]})
    df.loc[7] = df.loc[6].copy()                     # exact duplicate of row 6 (id column differs, features identical)
    df.loc[7, "id"] = 7
    path = tmp_path / "toy.xlsx"
    df.to_excel(path, index=False)
    return path


def test_loader_cleaning_rules(tmp_path):
    path = _write(tmp_path)
    cfg = {"file": path.name, "id_columns": ["id"], "valid_ranges": {"age": [0, 120]}, "score_like_columns": []}
    g = {"data_dir": str(tmp_path), "target": "ASD_traits", "positive_label": 1, "duplicate_policy": "group"}
    b = load_dataset("T", cfg, g)
    assert "id" not in b.X.columns and "const" not in b.X.columns and "ASD_traits" not in b.X.columns
    assert b.X["age"].isna().sum() == 1 and b.meta["range_violations"] == {"age": 1}
    assert b.groups[6] == b.groups[7]                                   # duplicates share a group
    assert set(b.units) >= {"eth"} and b.item_cols == ["A1_Score", "A2_Score"]
    assert b.y.tolist() == [1, 0, 1, 0, 1, 1, 0, 0]


def test_duplicate_policy_drop(tmp_path):
    path = _write(tmp_path)
    cfg = {"file": path.name, "id_columns": ["id"]}
    b = load_dataset("T", cfg, {"data_dir": str(tmp_path), "target": "ASD_traits", "duplicate_policy": "drop"})
    assert b.n_rows == 6          # 8 rows - 2 exact duplicates (row 5 == row 0, row 7 == row 6)


def test_missing_file_message(tmp_path):
    with pytest.raises(FileNotFoundError, match="Copy the spreadsheet"):
        load_dataset("T", {"file": "nope.xlsx"}, {"data_dir": str(tmp_path), "target": "y"})


def test_view_drops_items_and_keeps_groups(tmp_path):
    path = _write(tmp_path)
    cfg = {"file": path.name, "id_columns": ["id"]}
    b = load_dataset("T", cfg, {"data_dir": str(tmp_path), "target": "ASD_traits"})
    v = apply_view(b, "leakage_controlled", {"drop_items": True, "drop_score_like": True})
    assert not any(c.startswith("A1") or c.startswith("A2") for c in v.X.columns)
    assert (v.groups == b.groups).all()


@pytest.mark.skipif(not (ROOT / "datasets/raw/Dataset_6_Stage0_No_Result_No_ScreeningScore.xlsx").exists(), reason="dataset not present")
def test_real_dataset_d6_loads():
    from src.utils.config import load_datasets_config
    d = load_datasets_config()
    b = load_dataset("D6", d["datasets"]["D6"], d)
    assert b.n_rows == 104 and len(b.item_cols) == 10 and set(np.unique(b.y)) == {0, 1}
