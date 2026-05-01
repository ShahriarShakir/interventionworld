"""Deterministic seeding utilities for InterventionWorld.

All randomness in the benchmark must be traceable to a seed. This module
provides utilities to create reproducible RNG instances per episode, per
wrapper, and per training run.
"""

from __future__ import annotations

import hashlib
import random
from typing import Optional

import numpy as np


def make_episode_rng(
    episode_seed: int,
    intervention_name: str = "",
    salt: str = "",
) -> np.random.Generator:
    """Create a deterministic RNG for one episode of one wrapper.

    The RNG is seeded by hashing (episode_seed, intervention_name, salt) so
    that different wrappers on the same episode get independent but
    reproducible streams.

    Args:
        episode_seed: Base seed for the episode.
        intervention_name: Name of the intervention wrapper (for isolation).
        salt: Additional salt string (e.g. "obs", "location").

    Returns:
        A numpy Generator seeded deterministically.
    """
    key = f"{episode_seed}:{intervention_name}:{salt}"
    digest = hashlib.sha256(key.encode()).digest()
    seed_int = int.from_bytes(digest[:8], "little") % (2**63)
    return np.random.default_rng(seed_int)


def set_global_seeds(seed: int) -> None:
    """Set global seeds for reproducibility across libraries.

    Args:
        seed: The random seed to use.
    """
    random.seed(seed)
    np.random.seed(seed % (2**31))
    try:
        import torch
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
            torch.backends.cudnn.deterministic = True
            torch.backends.cudnn.benchmark = False
    except ImportError:
        pass


def episode_seed_from_config(
    base_seed: int,
    task_idx: int,
    intervention_idx: int,
    level: int,
    episode_idx: int,
) -> int:
    """Derive a deterministic episode seed from experiment configuration.

    Args:
        base_seed: The experiment-wide base seed.
        task_idx: Index of the task in the task registry.
        intervention_idx: Index of the intervention type.
        level: Severity level (0, 1, 2, 3).
        episode_idx: Index of the episode within this configuration.

    Returns:
        A deterministic integer seed.
    """
    key = f"{base_seed}:{task_idx}:{intervention_idx}:{level}:{episode_idx}"
    digest = hashlib.sha256(key.encode()).digest()
    return int.from_bytes(digest[:8], "little") % (2**63)
