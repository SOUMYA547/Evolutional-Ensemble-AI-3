"""Column naming, type inference, questionnaire-item detection and selection-unit grouping.

Nothing in this module learns from labels or fits statistics: it only describes the schema.
"""
from __future__ import annotations

import re
from typing import Dict, List, Sequence

import numpy as np
import pandas as pd

ITEM_PATTERN_DEFAULT = r"^A(\d+)(?:_|$)"


def normalise_name(name) -> str:
    s = re.sub(r"[^0-9A-Za-z]+", "_", str(name)).strip("_")
    return s or "col"


def normalise_columns(columns: Sequence[str]) -> Dict[str, str]:
    """original -> unique, filesystem/XGBoost-safe name."""
    mapping: Dict[str, str] = {}
    seen: Dict[str, int] = {}
    for c in columns:
        n = normalise_name(c)
        if n in seen:
            seen[n] += 1
            n = f"{n}_{seen[n]}"
        else:
            seen[n] = 1
        mapping[c] = n
    return mapping


def detect_item_columns(columns: Sequence[str], pattern: str = ITEM_PATTERN_DEFAULT) -> List[str]:
    """Questionnaire item columns (A1..A10), ordered by item number."""
    rx = re.compile(pattern)
    found = []
    for c in columns:
        m = rx.match(str(c))
        if m:
            found.append((int(m.group(1)), c))
    found.sort(key=lambda t: t[0])
    return [c for _, c in found]


def infer_schema(X: pd.DataFrame) -> Dict[str, str]:
    """column -> 'binary' | 'numeric' | 'categorical' (from dtype / value set only)."""
    schema: Dict[str, str] = {}
    for c in X.columns:
        s = X[c]
        if pd.api.types.is_bool_dtype(s):
            schema[c] = "binary"
        elif pd.api.types.is_numeric_dtype(s):
            vals = set(np.asarray(pd.unique(s.dropna())).tolist())
            schema[c] = "binary" if vals <= {0, 1, 0.0, 1.0} else "numeric"
        else:
            schema[c] = "categorical"
    return schema


def auto_unit_groups(columns: Sequence[str], binary_flags: Dict[str, bool], min_size: int = 2) -> Dict[str, List[str]]:
    """Group one-hot style indicator columns that share a prefix (text before the LAST underscore).

    e.g. ``ethnicity_Black``, ``ethnicity_Others`` -> unit ``ethnicity``.  Only groups of >= min_size
    binary columns are formed; every other column is its own selection unit.
    """
    buckets: Dict[str, List[str]] = {}
    for c in columns:
        if "_" not in c:
            continue
        prefix = c.rsplit("_", 1)[0]
        key = re.sub(r"[^0-9a-z]+", "_", prefix.lower()).strip("_")
        buckets.setdefault(key, []).append(c)
    groups: Dict[str, List[str]] = {}
    for _, cols in buckets.items():
        if len(cols) >= min_size and all(binary_flags.get(c, False) for c in cols):
            label = normalise_name(cols[0].rsplit("_", 1)[0])
            groups[label] = list(cols)
    return groups


def build_units(columns: Sequence[str], groups: Dict[str, List[str]]) -> Dict[str, List[str]]:
    """Selection units = feature groups + remaining single columns (column order preserved)."""
    col_set = set(columns)
    member_of = {c: label for label, cols in groups.items() for c in cols}
    units: Dict[str, List[str]] = {}
    for c in columns:
        if c in member_of:
            label = member_of[c]
            if label in col_set and label not in groups.get(label, []) and label not in units:
                label = f"{label}__group"
            units.setdefault(label, []).append(c)
        else:
            units[c] = [c]
    return units
