import pandas as pd

from src.utils.io import ResultStore


def test_versioning_never_overwrites(tmp_path):
    s = ResultStore(tmp_path)
    p1 = s.save_df(pd.DataFrame({"a": [1]}), "x", "res")
    p2 = s.save_df(pd.DataFrame({"a": [2]}), "x", "res")
    assert p1.name == "res__v001.csv" and p2.name == "res__v002.csv"
    assert pd.read_csv(p1).a.iloc[0] == 1 and s.latest_path("x", "res") == p2


def test_overwrite_flag_replaces_newest_only(tmp_path):
    s = ResultStore(tmp_path)
    s.save_df(pd.DataFrame({"a": [1]}), "x", "res")
    s2 = ResultStore(tmp_path, overwrite=True)
    p = s2.save_df(pd.DataFrame({"a": [9]}), "x", "res")
    assert p.name == "res__v001.csv" and pd.read_csv(p).a.iloc[0] == 9 and len(s.versions("x", "res")) == 1


def test_compressed_and_json(tmp_path):
    s = ResultStore(tmp_path)
    assert s.save_df(pd.DataFrame({"a": [1]}), "x", "pred", compress=True).name == "pred__v001.csv.gz"
    assert s.save_json({"k": 1}, "x", "m").name == "m__v001.json"
    assert s.load_latest_df("x", "pred").a.iloc[0] == 1
