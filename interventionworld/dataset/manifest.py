"""Manifest manager for the offline dataset.

Maintains a CSV manifest file with one row per episode, supporting
append, read, resume logic, and deduplication checks.
"""

from __future__ import annotations

import csv
import fcntl
from pathlib import Path
from typing import Dict, List, Any, Optional, Set

import pandas as pd

from interventionworld.utils.metadata import EpisodeMetadata


MANIFEST_COLUMNS = [
    "episode_id",
    "task",
    "policy",
    "intervention_type",
    "intervention_name",
    "level",
    "intervention_params_json",
    "seed",
    "episode_len",
    "return_sum",
    "success_flag",
    "obs_shape",
    "action_dim",
    "zarr_group",
    "file_path",
    "created_at",
]


class ManifestManager:
    """Thread-safe CSV manifest manager.

    Supports:
    - Append with file locking (safe for concurrent writers)
    - Read for resume logic
    - Deduplication check by episode_id
    """

    def __init__(self, manifest_path: str | Path) -> None:
        self._path = Path(manifest_path)
        self._path.parent.mkdir(parents=True, exist_ok=True)

        # Create manifest with header if it does not exist
        if not self._path.exists():
            self._write_header()

    def _write_header(self) -> None:
        """Write the CSV header."""
        with open(self._path, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=MANIFEST_COLUMNS)
            writer.writeheader()

    def append(self, metadata: EpisodeMetadata) -> None:
        """Append an episode row to the manifest with file locking.

        Args:
            metadata: Episode metadata to write.
        """
        row = metadata.to_manifest_row()
        with open(self._path, "a", newline="") as f:
            fcntl.flock(f, fcntl.LOCK_EX)
            try:
                writer = csv.DictWriter(f, fieldnames=MANIFEST_COLUMNS)
                writer.writerow(row)
            finally:
                fcntl.flock(f, fcntl.LOCK_UN)

    def read(self) -> pd.DataFrame:
        """Read the full manifest as a DataFrame."""
        if not self._path.exists():
            return pd.DataFrame(columns=MANIFEST_COLUMNS)
        return pd.read_csv(self._path)

    def get_completed_ids(self) -> Set[str]:
        """Return set of episode IDs already in the manifest."""
        df = self.read()
        if df.empty:
            return set()
        return set(df["episode_id"].astype(str))

    def count(self) -> int:
        """Return number of episodes in the manifest."""
        return len(self.get_completed_ids())

    @property
    def path(self) -> Path:
        return self._path
