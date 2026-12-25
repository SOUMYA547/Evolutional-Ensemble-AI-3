"""Versioned result storage. Results are never overwritten unless explicitly requested."""
from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path
from typing import List, Optional, Tuple

import pandas as pd


def file_sha256(path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(chunk), b""):
            h.update(block)
    return h.hexdigest()


class ResultStore:
    """Write ``<stem>__vNNN.<ext>`` files under ``root/<subdir>``.

    * default: every save creates the next version (v001, v002, ...) -> nothing is overwritten
    * ``overwrite=True`` (CLI ``--overwrite``): the newest existing version is replaced in place
    """

    def __init__(self, root, overwrite: bool = False):
        self.root = Path(root)
        self.overwrite = overwrite
        self.root.mkdir(parents=True, exist_ok=True)

    def dir(self, subdir: str) -> Path:
        d = self.root / subdir
        d.mkdir(parents=True, exist_ok=True)
        return d

    def versions(self, subdir: str, stem: str, ext: str = ".csv") -> List[Tuple[int, Path]]:
        rx = re.compile(rf"^{re.escape(stem)}__v(\d+){re.escape(ext)}$")
        out = []
        for p in self.dir(subdir).iterdir():
            m = rx.match(p.name)
            if m:
                out.append((int(m.group(1)), p))
        return sorted(out)

    def next_path(self, subdir: str, stem: str, ext: str = ".csv") -> Path:
        ex = self.versions(subdir, stem, ext)
        if self.overwrite and ex:
            return ex[-1][1]
        v = (ex[-1][0] + 1) if ex else 1
        return self.dir(subdir) / f"{stem}__v{v:03d}{ext}"

    def latest_path(self, subdir: str, stem: str, ext: str = ".csv") -> Optional[Path]:
        ex = self.versions(subdir, stem, ext)
        return ex[-1][1] if ex else None

    def save_df(self, df: pd.DataFrame, subdir: str, stem: str, compress: bool = False) -> Path:
        path = self.next_path(subdir, stem, ".csv.gz" if compress else ".csv")
        df.to_csv(path, index=False)
        return path

    def save_json(self, obj, subdir: str, stem: str) -> Path:
        path = self.next_path(subdir, stem, ".json")
        with open(path, "w", encoding="utf-8") as fh:
            json.dump(obj, fh, indent=2, default=str)
        return path

    def save_text(self, text: str, subdir: str, stem: str, ext: str = ".md") -> Path:
        path = self.next_path(subdir, stem, ext)
        path.write_text(text, encoding="utf-8")
        return path

    def save_fig(self, fig, subdir: str, stem: str, dpi: int = 140) -> Path:
        import matplotlib.pyplot as plt
        path = self.next_path(subdir, stem, ".png")
        fig.savefig(path, dpi=dpi, bbox_inches="tight")
        plt.close(fig)
        return path

    def load_latest_df(self, subdir: str, stem: str) -> Optional[pd.DataFrame]:
        for ext in (".csv", ".csv.gz"):
            p = self.latest_path(subdir, stem, ext)
            if p is not None:
                return pd.read_csv(p)
        return None
