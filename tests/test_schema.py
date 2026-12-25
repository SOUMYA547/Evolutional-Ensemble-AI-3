import pandas as pd

from src.preprocessing.schema import auto_unit_groups, build_units, detect_item_columns, infer_schema, normalise_columns


def test_normalise_columns_are_unique_and_safe():
    m = normalise_columns(["a b", "a_b", "Region_Ha'il Province", "Speech Delay/Language Disorder"])
    assert len(set(m.values())) == 4
    assert all(v.replace("_", "").isalnum() for v in m.values())


def test_detect_item_columns_orders_by_item_number():
    cols = ["A10_Autism_Spectrum_Quotient", "A2_Score", "A1", "Anxiety_disorder", "Age_Mons"]
    assert detect_item_columns(cols) == ["A1", "A2_Score", "A10_Autism_Spectrum_Quotient"]


def test_infer_schema_types():
    df = pd.DataFrame({"b": [0, 1, 1], "n": [3, 9, 4], "c": ["x", "y", "x"], "f": [0.0, 1.0, 0.0]})
    assert infer_schema(df) == {"b": "binary", "n": "numeric", "c": "categorical", "f": "binary"}


def test_auto_unit_groups_split_on_last_underscore_and_ignore_case():
    cols = ["Ethnicity_Native Indian", "Ethnicity_Black", "Ethnicity_black", "Who completed the test_Self",
            "Who completed the test_Parent", "Family_mem_with_ASD", "A1_Score"]
    groups = auto_unit_groups(cols, {c: True for c in cols})
    assert set(groups) == {"Ethnicity", "Who_completed_the_test"}
    assert len(groups["Ethnicity"]) == 3 and len(groups["Who_completed_the_test"]) == 2


def test_non_binary_columns_are_never_grouped():
    cols = ["score_a", "score_b"]
    assert auto_unit_groups(cols, {"score_a": False, "score_b": True}) == {}


def test_build_units_keeps_order_and_singletons():
    units = build_units(["x", "eth_a", "eth_b", "y"], {"eth": ["eth_a", "eth_b"]})
    assert list(units) == ["x", "eth", "y"] and units["eth"] == ["eth_a", "eth_b"]
