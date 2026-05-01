"""Gravity scaling intervention wrapper.

Applies at: RESET TIME
Modifies the gravity vector magnitude in MuJoCo physics model.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from interventionworld.envs.wrappers.base import InterventionWrapper
from interventionworld.utils.metadata import InterventionMetadata


class GravityScaleWrapper(InterventionWrapper):
    """Scale the magnitude of gravity.

    Higher gravity makes locomotion more difficult as agents must
    counteract stronger downward force.

    Severity levels:
        L0: scale=1.0 (no change, default ~9.81 m/s^2)
        L1: scale=1.5
        L2: scale=2.0
        L3: scale=3.0
    """

    def __init__(self, env: Any, level: int, episode_seed: int = 0) -> None:
        super().__init__(env, "gravity_scale", "dynamics", level, episode_seed)
        self._scale = self._params["scale"]
        self._original_gravity: np.ndarray | None = None

    def get_intervention_metadata(self) -> InterventionMetadata:
        return InterventionMetadata(
            name="gravity_scale",
            type="dynamics",
            level=self._level,
            params={"scale": self._scale},
            apply_time="reset",
        )

    def reset(self) -> Any:
        time_step = self._env.reset()
        if self._level > 0:
            physics = self._get_physics()
            if self._original_gravity is None:
                self._original_gravity = physics.model.opt.gravity.copy()
            physics.model.opt.gravity[:] = self._original_gravity * self._scale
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
