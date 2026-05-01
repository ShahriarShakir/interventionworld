"""Friction scaling intervention wrapper.

Applies at: RESET TIME
Modifies geom friction coefficients in MuJoCo physics model.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from interventionworld.envs.wrappers.base import InterventionWrapper
from interventionworld.utils.metadata import InterventionMetadata


class FrictionScaleWrapper(InterventionWrapper):
    """Scale all geom friction coefficients by a factor.

    Lower friction makes surfaces more slippery, challenging locomotion
    policies trained on default friction.

    Severity levels:
        L0: scale=1.0 (no change)
        L1: scale=0.5 (halved friction)
        L2: scale=0.25 (quarter friction)
        L3: scale=0.1 (very slippery)
    """

    def __init__(self, env: Any, level: int, episode_seed: int = 0) -> None:
        super().__init__(env, "friction_scale", "dynamics", level, episode_seed)
        self._scale = self._params["scale"]
        self._original_friction: np.ndarray | None = None

    def get_intervention_metadata(self) -> InterventionMetadata:
        return InterventionMetadata(
            name="friction_scale",
            type="dynamics",
            level=self._level,
            params={"scale": self._scale},
            apply_time="reset",
        )

    def reset(self) -> Any:
        time_step = self._env.reset()
        if self._level > 0:
            physics = self._get_physics()
            # Store original friction on first call
            if self._original_friction is None:
                self._original_friction = physics.model.geom_friction.copy()
            # Apply scaled friction
            physics.model.geom_friction[:] = self._original_friction * self._scale
        return time_step

    def _get_physics(self) -> Any:
        """Get the MuJoCo physics object."""
        env = self._env
        while hasattr(env, "_env"):
            if hasattr(env, "physics"):
                return env.physics
            env = env._env
        if hasattr(env, "physics"):
            return env.physics
        raise AttributeError("Cannot find physics object in env chain")
