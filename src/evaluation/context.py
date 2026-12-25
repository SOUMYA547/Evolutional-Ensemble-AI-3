"""Run context shared by all stages."""
from __future__ import annotations

import datetime as dt
import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from src.data_collection.loader import DatasetBundle, apply_view, load_dataset
from src.utils.config import project_root
from src.utils.io import ResultStore


def new_run_id(profile: str) -> str:
    return dt.datetime.now().strftime("%Y%m%d-%H%M%S") + f"-{profile}"


@dataclass
class Context:
    cfg: Dict[str, Any]
    dcfg: Dict[str, Any]
    store: ResultStore
    logger: logging.Logger
    run_id: str
    dataset_ids: List[str]
    views: List[str]
    root: Path = field(default_factory=project_root)
    reports_dir: Optional[Path] = None
    _cache: Dict[str, DatasetBundle] = field(default_factory=dict)

    @property
    def reports_path(self) -> Path:
        d = Path(self.reports_dir) if self.reports_dir else self.root / "reports"
        d.mkdir(parents=True, exist_ok=True)
        return d

    def base_bundle(self, dataset_id: str) -> DatasetBundle:
        if dataset_id not in self._cache:
            self._cache[dataset_id] = load_dataset(dataset_id, self.dcfg["datasets"][dataset_id], self.dcfg)
        return self._cache[dataset_id]

    def bundle(self, dataset_id: str, view: str) -> DatasetBundle:
        return apply_view(self.base_bundle(dataset_id), view, self.dcfg["views"][view])

    def iter_bundles(self) -> List[Tuple[str, str, DatasetBundle]]:
        return [(d, v, self.bundle(d, v)) for d in self.dataset_ids for v in self.views]
