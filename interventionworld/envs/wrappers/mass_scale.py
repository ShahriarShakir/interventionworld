"""Mass scaling intervention wrapper.

Applies at: RESET TIME
Modifies body masses in MuJoCo physics model.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from interventionworld.envs.wrappers.base import InterventionWrapper
from interventionworld.utils.metadata import InterventionMetadata


class MassScaleWrapper(InterventionWrapper):
    """Scale all body masses by a factor.

    Higher mass makes the agent heavier, altering dynamics and requiring
    more torque for the same movement.

    Severity levels:
        L0: scale=1.0 (no change)
        L1: scale=2.0 (double mass)
        L2: scale=3.0 (triple mass)
        L3: scale=5.0 (quintuple mass)
    """

    def __init__(self, env: Any, level: int, episode_seed: int = 0) -> None:
        super().__init__(env, "mass_scale", "dynamics", level, episode_seed)
        self._scale = self._params["scale"]
        self._original_mass: np.ndarray | None = None

    def get_intervention_metadata(self) -> InterventionMetadata:
        return InterventionMetadata(
            name="mass_scale",
            type="dynamics",
            level=self._level,
            params={"scale": self._scale},
            apply_time="reset",
        )

    def reset(self) -> Any:
        time_step = self._env.reset()
        if self._level > 0:
            physics = self._get_physics()
            if self._original_mass is None:
                self._original_mass = physics.model.body_mass.copy()
            physics.model.body_mass[:] = self._original_mass * self._scale
        return time_step

    def _get_physics(self) -> Any:
        env = self._env
        while hasattr(env, "_env"):
            if hasattr(env, "physics"):
                return env.physics
            env = env._env
        if hasattr(env, "physics"):
            return env.physics
        raise AttributeError("Cannot find physics object in env chain")
