"""Inode-efficient batch writer for InterventionWorld.

Stores all episodes for one configuration (task + policy + intervention + level)
in a single compressed NPZ file. With ~50 configs, the entire dataset uses
~100 inodes (50 NPZ + 50 JSON metadata) instead of 260,000+ inodes.

Storage layout:
    output_dir/
        {task}_{policy}_{intv_name}_L{level}.npz
        {task}_{policy}_{intv_name}_L{level}.json
        manifest.csv
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
from loguru import logger


def config_key(
    task: str,
    policy: str,
    intervention_name: str = "clean",
    level: int = 0,
) -> str:
    """Build a unique key for a config: task_policy_intervention_Llevel."""
    return f"{task}_{policy}_{intervention_name}_L{level}"


class BatchWriter:
    """Write all episodes for one config into a single NPZ file.

    Usage:
        writer = BatchWriter(output_dir)
        writer.add_episode(obs, actions, rewards, dones, discounts, meta_dict)
        ...
        writer.flush("cheetah_run_random_clean_L0")  # writes .npz + .json
    """

    def __init__(self, output_dir: str | Path) -> None:
        self._output_dir = Path(output_dir)
        self._output_dir.mkdir(parents=True, exist_ok=True)

        # Buffers for current config batch
        self._obs_buf: List[np.ndarray] = []
        self._actions_buf: List[np.ndarray] = []
        self._rewards_buf: List[np.ndarray] = []
        self._dones_buf: List[np.ndarray] = []
        self._discounts_buf: List[np.ndarray] = []
        self._meta_buf: List[Dict[str, Any]] = []

    def add_episode(
        self,
        obs: np.ndarray,
        actions: np.ndarray,
        rewards: np.ndarray,
        dones: np.ndarray,
        discounts: np.ndarray,
        meta_dict: Dict[str, Any],
    ) -> None:
        """Buffer one episode for batch writing."""
        self._obs_buf.append(obs)
        self._actions_buf.append(actions)
        self._rewards_buf.append(rewards)
        self._dones_buf.append(dones)
        self._discounts_buf.append(discounts)
        self._meta_buf.append(meta_dict)

    def flush(self, key: str) -> Path:
        """Write buffered episodes to a single compressed NPZ file.

        Args:
            key: Config key, e.g. "cheetah_run_random_clean_L0".

        Returns:
            Path to the written NPZ file.
        """
        if not self._obs_buf:
            logger.warning(f"No episodes to flush for {key}")
            return self._output_dir / f"{key}.npz"

        # Pad episodes to same length if needed
        max_len = max(o.shape[0] for o in self._obs_buf)
        obs_list, act_list, rew_list, done_list, disc_list = [], [], [], [], []
        lengths = []

        for obs, act, rew, done, disc in zip(
            self._obs_buf, self._actions_buf, self._rewards_buf,
            self._dones_buf, self._discounts_buf,
        ):
            T = obs.shape[0]
            lengths.append(T)
            if T < max_len:
                pad_t = max_len - T
                obs = np.concatenate([obs, np.zeros((pad_t,) + obs.shape[1:], dtype=obs.dtype)])
                act = np.concatenate([act, np.zeros((pad_t,) + act.shape[1:], dtype=act.dtype)])
                rew = np.concatenate([rew, np.zeros(pad_t, dtype=rew.dtype)])
                done = np.concatenate([done, np.ones(pad_t, dtype=done.dtype)])
                disc = np.concatenate([disc, np.zeros(pad_t, dtype=disc.dtype)])
            obs_list.append(obs)
            act_list.append(act)
            rew_list.append(rew)
            done_list.append(done)
            disc_list.append(disc)

        # Stack: [N_episodes, T, ...]
        all_obs = np.stack(obs_list, axis=0)      # [N, T, H, W, 3] uint8
        all_actions = np.stack(act_list, axis=0)   # [N, T, A] float32
        all_rewards = np.stack(rew_list, axis=0)   # [N, T] float32
        all_dones = np.stack(done_list, axis=0)    # [N, T] bool
        all_discounts = np.stack(disc_list, axis=0)  # [N, T] float32
        all_lengths = np.array(lengths, dtype=np.int32)

        npz_path = self._output_dir / f"{key}.npz"
        np.savez_compressed(
            str(npz_path),
            obs=all_obs,
            actions=all_actions,
            rewards=all_rewards,
            dones=all_dones,
            discounts=all_discounts,
            lengths=all_lengths,
        )

        # Write metadata JSON alongside
        json_path = self._output_dir / f"{key}.json"
        meta_out = {
            "config_key": key,
            "n_episodes": len(self._meta_buf),
            "max_length": int(max_len),
            "obs_shape": list(all_obs.shape),
            "action_dim": int(all_actions.shape[-1]),
            "episodes": self._meta_buf,
        }
        with open(json_path, "w") as f:
            json.dump(meta_out, f, indent=2, default=str)

        n_eps = len(self._meta_buf)
        size_mb = npz_path.stat().st_size / (1024 * 1024)
        logger.info(f"Flushed {n_eps} episodes to {npz_path.name} ({size_mb:.1f} MB)")

        # Clear buffers
        self._obs_buf.clear()
        self._actions_buf.clear()
        self._rewards_buf.clear()
        self._dones_buf.clear()
        self._discounts_buf.clear()
        self._meta_buf.clear()

        return npz_path

    @property
    def buffer_size(self) -> int:
        """Number of episodes currently buffered."""
        return len(self._obs_buf)


class BatchReader:
    """Read episodes from batch NPZ files.

    Provides iteration over episodes and random access by index.
    """

    def __init__(self, npz_path: str | Path) -> None:
        self._path = Path(npz_path)
        self._data = np.load(str(self._path))
        self._lengths = self._data["lengths"]

        # Load metadata
        json_path = self._path.with_suffix(".json")
        if json_path.exists():
            with open(json_path) as f:
                self._meta = json.load(f)
        else:
            self._meta = {}

    @property
    def n_episodes(self) -> int:
        return len(self._lengths)

    @property
    def metadata(self) -> Dict[str, Any]:
        return self._meta

    def get_episode(self, idx: int):
        """Get a single episode by index.

        Returns:
            Dict with keys: obs, actions, rewards, dones, discounts (trimmed to actual length).
        """
        T = int(self._lengths[idx])
        return {
            "obs": self._data["obs"][idx, :T],
            "actions": self._data["actions"][idx, :T],
            "rewards": self._data["rewards"][idx, :T],
            "dones": self._data["dones"][idx, :T],
            "discounts": self._data["discounts"][idx, :T],
        }

    def get_all_rewards(self) -> np.ndarray:
        """Get reward sums for all episodes."""
        rewards = self._data["rewards"]  # [N, T]
        lengths = self._lengths
        sums = []
        for i in range(len(lengths)):
            sums.append(float(rewards[i, :lengths[i]].sum()))
        return np.array(sums, dtype=np.float32)

    def get_all_obs(self) -> np.ndarray:
        """Get full obs tensor [N, T, H, W, 3]."""
        return self._data["obs"]

    def close(self) -> None:
        self._data.close()


def list_configs(output_dir: str | Path) -> List[str]:
    """List all config keys in the dataset directory."""
    d = Path(output_dir)
    return sorted(
        p.stem for p in d.glob("*.npz")
    )
