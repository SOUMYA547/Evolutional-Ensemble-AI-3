"""Tiny DataFrame -> GitHub-markdown renderer (no tabulate dependency)."""
from __future__ import annotations

import numpy as np
import pandas as pd


def df_to_markdown(df: pd.DataFrame, float_fmt: str = "{:.3f}", index: bool = False) -> str:
    if df is None or len(df) == 0:
        return "_(no rows)_"
    d = df.reset_index() if index else df
    cols = [str(c) for c in d.columns]
    lines = ["| " + " | ".join(cols) + " |", "|" + "|".join("---" for _ in cols) + "|"]
    for row in d.itertuples(index=False):
        cells = []
        for v in row:
            if isinstance(v, (float, np.floating)):
                cells.append("" if np.isnan(v) else float_fmt.format(v))
            else:
                cells.append(str(v).replace("|", "\\|").replace("\n", " "))
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)
