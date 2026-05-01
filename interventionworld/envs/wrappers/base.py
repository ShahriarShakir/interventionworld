"""Base intervention wrapper for InterventionWorld.

All intervention wrappers inherit from InterventionWrapper and must
implement get_intervention_metadata(). Wrappers are composable in
arbitrary order.
"""

from __future__ import annotations

import abc
from typing import Any, Dict, Optional, Tuple

import numpy as np
from dm_control import suite
from dm_control.rl import control

from interventionworld.utils.metadata import InterventionMetadata
from interventionworld.utils.seeding import make_episode_rng


# Severity parameter lookup table
# Maps (intervention_name, level) -> parameter dict
SEVERITY_PARAMS: Dict[Tuple[str, int], Dict[str, Any]] = {
    # Dynamics interventions
    ("friction_scale", 0): {"scale": 1.0},
    ("friction_scale", 1): {"scale": 0.5},
    ("friction_scale", 2): {"scale": 0.25},
    ("friction_scale", 3): {"scale": 0.1},
    ("mass_scale", 0): {"scale": 1.0},
    ("mass_scale", 1): {"scale": 2.0},
    ("mass_scale", 2): {"scale": 3.0},
    ("mass_scale", 3): {"scale": 5.0},
    ("gravity_scale", 0): {"scale": 1.0},
    ("gravity_scale", 1): {"scale": 1.5},
    ("gravity_scale", 2): {"scale": 2.0},
    ("gravity_scale", 3): {"scale": 3.0},
    ("action_delay", 0): {"delay_steps": 0},
    ("action_delay", 1): {"delay_steps": 1},
    ("action_delay", 2): {"delay_steps": 3},
    ("action_delay", 3): {"delay_steps": 5},
    # Observation interventions
    ("image_shift", 0): {"max_shift": 0},
    ("image_shift", 1): {"max_shift": 4},
    ("image_shift", 2): {"max_shift": 8},
    ("image_shift", 3): {"max_shift": 16},
    ("pixel_noise", 0): {"sigma": 0.0},
    ("pixel_noise", 1): {"sigma": 10.0},
    ("pixel_noise", 2): {"sigma": 20.0},
    ("pixel_noise", 3): {"sigma": 40.0},
    ("occlusion_patch", 0): {"patch_size": 0},
    ("occlusion_patch", 1): {"patch_size": 16},
    ("occlusion_patch", 2): {"patch_size": 32},
    ("occlusion_patch", 3): {"patch_size": 48},
    ("frame_drop", 0): {"drop_prob": 0.0},
    ("frame_drop", 1): {"drop_prob": 0.1},
    ("frame_drop", 2): {"drop_prob": 0.3},
    ("frame_drop", 3): {"drop_prob": 0.5},
}

ALL_INTERVENTION_NAMES = [
    "friction_scale",
    "mass_scale",
    "gravity_scale",
    "action_delay",
    "image_shift",
    "pixel_noise",
    "occlusion_patch",
    "frame_drop",
]

DYNAMICS_INTERVENTIONS = [
    "friction_scale", "mass_scale", "gravity_scale", "action_delay"
]
OBSERVATION_INTERVENTIONS = [
    "image_shift", "pixel_noise", "occlusion_patch", "frame_drop"
]


def get_severity_params(name: str, level: int) -> Dict[str, Any]:
    """Look up intervention parameters for a given severity level.

    Args:
        name: Intervention name.
        level: Severity level (0, 1, 2, 3).

    Returns:
        Parameter dictionary for the intervention at that level.
    """
    key = (name, level)
    if key not in SEVERITY_PARAMS:
        raise ValueError(
            f"No severity params for intervention='{name}', level={level}"
        )
    return dict(SEVERITY_PARAMS[key])  # Return copy


class InterventionWrapper(abc.ABC):
    """Abstract base class for intervention wrappers.

    All wrappers wrap a dm_control environment and modify either the
    dynamics (at reset time) or the observations (at step time).

    Contract:
    - Wrappers must NOT silently modify action or observation shapes.
    - Wrappers must expose get_intervention_metadata().
    - Wrappers must use local RNG from episode seed for any randomness.
    - Wrappers must be composable (stackable in arbitrary order).
    """

    def __init__(
        self,
        env: Any,
        name: str,
        intervention_type: str,
        level: int,
        episode_seed: int = 0,
    ) -> None:
        """Initialize the wrapper.

        Args:
            env: The dm_control environment (or another wrapper) to wrap.
            name: Intervention name.
            intervention_type: 'dynamics' or 'observation'.
            level: Severity level (0, 1, 2, 3).
            episode_seed: Seed for deterministic episode-level randomness.
        """
        self._env = env
        self._name = name
        self._intervention_type = intervention_type
        self._level = level
        self._episode_seed = episode_seed
        self._params = get_severity_params(name, level)
        self._rng = make_episode_rng(episode_seed, name)

    @abc.abstractmethod
    def get_intervention_metadata(self) -> InterventionMetadata:
        """Return metadata describing this intervention."""
        ...

    def reset(self) -> Any:
        """Reset the environment. Override to apply reset-time interventions."""
        return self._env.reset()

    def step(self, action: np.ndarray) -> Any:
        """Step the environment. Override to apply step-time interventions."""
        return self._env.step(action)

    def set_episode_seed(self, seed: int) -> None:
        """Update the episode seed and reset the local RNG."""
        self._episode_seed = seed
        self._rng = make_episode_rng(seed, self._name)

    # Delegate all other attributes to the wrapped environment
    def __getattr__(self, name: str) -> Any:
        return getattr(self._env, name)

    @property
    def unwrapped(self) -> Any:
        """Return the innermost unwrapped env."""
        if hasattr(self._env, "unwrapped"):
            return self._env.unwrapped
        return self._env

    def observation_spec(self) -> Any:
        return self._env.observation_spec()

    def action_spec(self) -> Any:
        return self._env.action_spec()

    def physics(self) -> Any:
        if hasattr(self._env, "physics"):
            return self._env.physics
        return self._env._physics
