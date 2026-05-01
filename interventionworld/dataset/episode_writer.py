"""Episode writer for Zarr-based offline dataset.

Writes episode data (observations, actions, rewards, done flags) to
a Zarr store with episode-level metadata in group attributes.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, Optional

import numpy as np
import zarr
from numcodecs import Blosc

from interventionworld.utils.metadata import EpisodeMetadata


class EpisodeWriter:
    """Write episodes to a Zarr store.

    Each episode is stored as a Zarr group with arrays for obs, action,
    reward, done, and optional discount. Episode metadata is stored in
    group attributes.

    Storage layout:
        store_path/
            episode_000000/
                obs: [T, H, W, 3] uint8
                action: [T, A] float32
                reward: [T] float32
                done: [T] bool
                discount: [T] float32 (optional)
                .attrs: {task, policy, intervention_name, level, ...}
    """

    def __init__(
        self,
        store_path: str | Path,
        compressor: Optional[Any] = None,
    ) -> None:
        """Initialize the episode writer.

        Args:
            store_path: Path to the Zarr store directory.
            compressor: Numcodecs compressor (default: Blosc zstd).
        """
        self._store_path = Path(store_path)
        self._store_path.mkdir(parents=True, exist_ok=True)
        self._compressor = compressor or Blosc(cname="zstd", clevel=3)
        self._store = zarr.open(str(self._store_path), mode="a")

    def write_episode(
        self,
        episode_id: str,
        obs: np.ndarray,
        actions: np.ndarray,
        rewards: np.ndarray,
        dones: np.ndarray,
        discounts: Optional[np.ndarray] = None,
        metadata: Optional[EpisodeMetadata] = None,
    ) -> str:
        """Write a single episode to the Zarr store.

        Args:
            episode_id: Unique episode identifier.
            obs: Observations [T, H, W, 3] uint8.
            actions: Actions [T, A] float32.
            rewards: Rewards [T] float32.
            dones: Done flags [T] bool.
            discounts: Discounts [T] float32 (optional).
            metadata: Episode metadata.

        Returns:
            The Zarr group path (episode_id).

        Raises:
            ValueError: If array shapes are inconsistent.
        """
        T = obs.shape[0]
        # Validate shapes
        assert actions.shape[0] == T, (
            f"Actions length {actions.shape[0]} != obs length {T}"
        )
        assert rewards.shape[0] == T, (
            f"Rewards length {rewards.shape[0]} != obs length {T}"
        )
        assert dones.shape[0] == T, (
            f"Dones length {dones.shape[0]} != obs length {T}"
        )

        # Validate no NaN/inf
        assert not np.any(np.isnan(actions)), "NaN in actions"
        assert not np.any(np.isinf(actions)), "Inf in actions"
        assert not np.any(np.isnan(rewards)), "NaN in rewards"
        assert not np.any(np.isinf(rewards)), "Inf in rewards"

        # Create group
        group = self._store.require_group(episode_id)

        # Write arrays with chunking
        obs_chunks = (1,) + obs.shape[1:]  # Chunk by timestep
        group.array(
            "obs", obs, chunks=obs_chunks,
            compressor=self._compressor, overwrite=True,
        )
        group.array(
            "action", actions.astype(np.float32),
            compressor=self._compressor, overwrite=True,
        )
        group.array(
            "reward", rewards.astype(np.float32),
            compressor=self._compressor, overwrite=True,
        )
        group.array(
            "done", dones.astype(bool),
            compressor=self._compressor, overwrite=True,
        )
        if discounts is not None:
            group.array(
                "discount", discounts.astype(np.float32),
                compressor=self._compressor, overwrite=True,
            )

        # Write metadata as group attributes
        if metadata is not None:
            group.attrs.update(metadata.to_dict())

        return episode_id

    def episode_exists(self, episode_id: str) -> bool:
        """Check if an episode already exists in the store."""
        return episode_id in self._store

    @property
    def store(self) -> zarr.Group:
        return self._store

    def close(self) -> None:
        """Close the Zarr store."""
        if hasattr(self._store, "store") and hasattr(self._store.store, "close"):
            self._store.store.close()
