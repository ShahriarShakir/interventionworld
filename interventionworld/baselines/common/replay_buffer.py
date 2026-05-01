"""Pixel replay buffer for offline and online RL baselines.

Stores (obs, action, reward, next_obs, done) tuples where obs are
pixel observations stored as uint8 to save memory.
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, Optional, Tuple

import numpy as np
import torch


class ReplayBuffer:
    """Fixed-size replay buffer for pixel-based RL.

    Memory layout:
        obs: [capacity, H, W, 3] uint8
        action: [capacity, A] float32
        reward: [capacity] float32
        next_obs: [capacity, H, W, 3] uint8
        done: [capacity] bool
    """

    def __init__(
        self,
        capacity: int,
        obs_shape: Tuple[int, ...],
        action_dim: int,
    ) -> None:
        self._capacity = capacity
        self._size = 0
        self._idx = 0

        H, W, C = obs_shape
        self._obs = np.empty((capacity, H, W, C), dtype=np.uint8)
        self._next_obs = np.empty((capacity, H, W, C), dtype=np.uint8)
        self._action = np.empty((capacity, action_dim), dtype=np.float32)
        self._reward = np.empty((capacity,), dtype=np.float32)
        self._done = np.empty((capacity,), dtype=bool)

    def add(
        self,
        obs: np.ndarray,
        action: np.ndarray,
        reward: float,
        next_obs: np.ndarray,
        done: bool,
    ) -> None:
        """Add a single transition."""
        self._obs[self._idx] = obs
        self._action[self._idx] = action
        self._reward[self._idx] = reward
        self._next_obs[self._idx] = next_obs
        self._done[self._idx] = done

        self._idx = (self._idx + 1) % self._capacity
        self._size = min(self._size + 1, self._capacity)

    def add_episode(
        self,
        obs: np.ndarray,
        actions: np.ndarray,
        rewards: np.ndarray,
        dones: np.ndarray,
    ) -> None:
        """Add a complete episode (T transitions).

        Args:
            obs: [T+1, H, W, 3] or [T, H, W, 3] observations.
            actions: [T, A] actions.
            rewards: [T] rewards.
            dones: [T] done flags.
        """
        T = actions.shape[0]
        if obs.shape[0] == T + 1:
            for t in range(T):
                self.add(obs[t], actions[t], rewards[t], obs[t + 1], dones[t])
        else:
            # obs and next_obs overlap
            for t in range(T - 1):
                self.add(obs[t], actions[t], rewards[t], obs[t + 1], dones[t])

    def sample(
        self,
        batch_size: int,
        device: str = "cuda",
    ) -> Dict[str, torch.Tensor]:
        """Sample a batch of transitions.

        Returns dict with keys: obs, action, reward, next_obs, done.
        Observations are normalized to [0, 1] float32.
        """
        indices = np.random.randint(0, self._size, size=batch_size)

        obs = torch.from_numpy(self._obs[indices]).float().div(255.0)
        next_obs = torch.from_numpy(self._next_obs[indices]).float().div(255.0)
        action = torch.from_numpy(self._action[indices])
        reward = torch.from_numpy(self._reward[indices]).unsqueeze(-1)
        done = torch.from_numpy(self._done[indices].astype(np.float32)).unsqueeze(-1)

        # Rearrange to NCHW
        obs = obs.permute(0, 3, 1, 2).to(device)
        next_obs = next_obs.permute(0, 3, 1, 2).to(device)

        return {
            "obs": obs,
            "action": action.to(device),
            "reward": reward.to(device),
            "next_obs": next_obs,
            "done": done.to(device),
        }

    def load_from_zarr(
        self,
        zarr_path: str | Path,
        max_episodes: Optional[int] = None,
    ) -> int:
        """Legacy Zarr loader (deprecated). Use load_from_npz instead."""
        logger.warning("load_from_zarr is deprecated. Use load_from_npz.")
        return 0

    def load_from_npz(
        self,
        dataset_dir: str | Path,
        task: str,
        policy: str = "random",
        max_episodes: Optional[int] = None,
    ) -> int:
        """Load clean episodes from NPZ batch files into the buffer.

        Args:
            dataset_dir: Directory containing NPZ batch files.
            task: Task name (e.g. 'cheetah_run').
            policy: Policy filter (e.g. 'random').
            max_episodes: Maximum number of episodes to load.

        Returns:
            Number of transitions loaded.
        """
        from interventionworld.dataset.batch_writer import BatchReader

        dataset_path = Path(dataset_dir)
        # Load clean data for this task/policy
        clean_key = f"{task}_{policy}_clean_L0"
        npz_path = dataset_path / f"{clean_key}.npz"
        if not npz_path.exists():
            logger.warning(f"No clean NPZ found: {npz_path}")
            return 0

        reader = BatchReader(npz_path)
        n_eps = reader.n_episodes
        if max_episodes is not None:
            n_eps = min(n_eps, max_episodes)

        count = 0
        for i in range(n_eps):
            ep = reader.get_episode(i)
            self.add_episode(
                ep["obs"], ep["actions"], ep["rewards"],
                ep["dones"].astype(np.float32),
            )
            count += 1

        reader.close()
        logger.info(f"Loaded {count} episodes from {npz_path.name}")
        return count

    @property
    def size(self) -> int:
        return self._size

    @property
    def capacity(self) -> int:
        return self._capacity
