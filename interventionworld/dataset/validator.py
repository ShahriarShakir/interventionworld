"""Validator for the NPZ-plus-manifest offline dataset.

The dataset generator writes one compressed NPZ file per (task, policy,
intervention, level) configuration plus a single ``manifest.csv`` with one
row per configuration. This validator confirms that the manifest is
well-formed, every referenced NPZ file exists and contains the expected
arrays, episode counts agree across the manifest and the NPZ contents,
and the recorded numerical fields are finite.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd


REQUIRED_MANIFEST_COLUMNS = [
    "config_key",
    "task",
    "policy",
    "intervention_name",
    "level",
    "n_episodes",
    "npz_file",
]

REQUIRED_NPZ_KEYS = [
    "obs",
    "actions",
    "rewards",
    "dones",
    "discounts",
    "lengths",
]


class DatasetValidator:
    """Validate an NPZ-plus-manifest dataset directory."""

    def __init__(self, data_dir: str | Path, manifest_path: str | Path) -> None:
        self.data_dir = Path(data_dir)
        self.manifest_path = Path(manifest_path)
        self.errors: List[str] = []
        self.warnings: List[str] = []

    def validate(self) -> Tuple[bool, Dict[str, Any]]:
        stats: Dict[str, Any] = {
            "n_configs": 0,
            "n_episodes": 0,
            "missing_npz": 0,
            "config_keys": [],
        }

        if not self.manifest_path.exists():
            self.errors.append(f"Manifest not found: {self.manifest_path}")
            return False, stats
        if not self.data_dir.exists():
            self.errors.append(f"Data directory not found: {self.data_dir}")
            return False, stats

        try:
            manifest = pd.read_csv(self.manifest_path)
        except Exception as exc:
            self.errors.append(f"Failed to read manifest: {exc}")
            return False, stats

        missing_cols = [c for c in REQUIRED_MANIFEST_COLUMNS if c not in manifest.columns]
        if missing_cols:
            self.errors.append(f"Manifest missing required columns: {missing_cols}")
            return False, stats

        stats["n_configs"] = int(len(manifest))
        total_episodes = 0

        for _, row in manifest.iterrows():
            key = str(row["config_key"])
            stats["config_keys"].append(key)
            npz_name = str(row["npz_file"])
            npz_path = self.data_dir / npz_name
            n_eps_manifest = int(row["n_episodes"])

            if not npz_path.exists():
                self.errors.append(f"NPZ file missing for {key}: {npz_path}")
                stats["missing_npz"] += 1
                continue

            try:
                with np.load(str(npz_path), allow_pickle=False) as data:
                    keys_present = set(data.files)
                    missing_keys = [k for k in REQUIRED_NPZ_KEYS if k not in keys_present]
                    if missing_keys:
                        self.errors.append(
                            f"{npz_name}: missing arrays {missing_keys}"
                        )
                        continue

                    n_eps_npz = int(data["obs"].shape[0])
                    obs_t = int(data["obs"].shape[1])

                    if n_eps_npz != n_eps_manifest:
                        self.errors.append(
                            f"{npz_name}: manifest n_episodes={n_eps_manifest} "
                            f"but NPZ has {n_eps_npz}"
                        )

                    expected_shapes = {
                        "actions": (n_eps_npz, obs_t),
                        "rewards": (n_eps_npz, obs_t),
                        "dones": (n_eps_npz, obs_t),
                        "discounts": (n_eps_npz, obs_t),
                        "lengths": (n_eps_npz,),
                    }
                    for k, expected_prefix in expected_shapes.items():
                        arr = data[k]
                        if arr.shape[: len(expected_prefix)] != expected_prefix:
                            self.errors.append(
                                f"{npz_name}: array {k!r} has shape {arr.shape}, "
                                f"expected leading dims {expected_prefix}"
                            )

                    rewards = data["rewards"]
                    actions = data["actions"]
                    if not np.isfinite(rewards).all():
                        self.errors.append(f"{npz_name}: rewards contain NaN or Inf")
                    if not np.isfinite(actions).all():
                        self.errors.append(f"{npz_name}: actions contain NaN or Inf")

                    lengths = np.asarray(data["lengths"]).astype(int)
                    if (lengths < 1).any() or (lengths > obs_t).any():
                        self.warnings.append(
                            f"{npz_name}: episode lengths outside [1, {obs_t}]"
                        )

                    total_episodes += n_eps_npz
            except Exception as exc:
                self.errors.append(f"{npz_name}: failed to read NPZ: {exc}")

        stats["n_episodes"] = total_episodes
        return len(self.errors) == 0, stats
