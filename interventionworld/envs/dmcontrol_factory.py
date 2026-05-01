"""DMControl environment factory for InterventionWorld.

Creates base DMControl environments and applies intervention wrappers
from configuration. This is the main entry point for environment creation.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from dm_control import suite
from dm_control.rl import control

from interventionworld.envs.task_registry import TASK_REGISTRY, get_task_spec
from interventionworld.envs.wrappers import WRAPPER_REGISTRY
from interventionworld.envs.wrappers.base import InterventionWrapper
from interventionworld.utils.metadata import InterventionMetadata


class DMControlPixelEnv:
    """Wrapper around dm_control env that provides pixel observations.

    This is the base environment class that all intervention wrappers
    wrap. It handles rendering, action spec, and basic step/reset.
    """

    def __init__(
        self,
        domain: str,
        task: str,
        obs_size: int = 64,
        action_repeat: int = 2,
        seed: int = 0,
    ) -> None:
        self._env = suite.load(
            domain_name=domain,
            task_name=task,
            task_kwargs={"random": seed},
        )
        self._obs_size = obs_size
        self._action_repeat = action_repeat
        self._camera_id = 0

    @property
    def physics(self) -> Any:
        return self._env.physics

    def observation_spec(self) -> Dict[str, Any]:
        return {
            "pixels": {
                "shape": (self._obs_size, self._obs_size, 3),
                "dtype": np.uint8,
            }
        }

    def action_spec(self) -> Any:
        return self._env.action_spec()

    def reset(self) -> Any:
        return self._env.reset()

    def step(self, action: np.ndarray) -> Any:
        reward = 0.0
        for _ in range(self._action_repeat):
            time_step = self._env.step(action)
            reward += time_step.reward or 0.0
            if time_step.last():
                break
        # Return a time_step-like object with accumulated reward
        return time_step._replace(reward=reward)

    def render(
        self,
        height: Optional[int] = None,
        width: Optional[int] = None,
        camera_id: Optional[int] = None,
    ) -> np.ndarray:
        """Render pixel observation.

        Args:
            height: Image height (default: obs_size).
            width: Image width (default: obs_size).
            camera_id: Camera ID (default: 0).

        Returns:
            RGB image as uint8 array of shape (H, W, 3).
        """
        h = height or self._obs_size
        w = width or self._obs_size
        cam = camera_id if camera_id is not None else self._camera_id
        return self._env.physics.render(height=h, width=w, camera_id=cam)


def create_env(
    task_name: str,
    interventions: Optional[List[Dict[str, Any]]] = None,
    obs_size: int = 64,
    action_repeat: int = 2,
    seed: int = 0,
    episode_seed: int = 0,
) -> Tuple[Any, List[InterventionMetadata]]:
    """Create a DMControl environment with intervention wrappers.

    Args:
        task_name: Name of the task (e.g. 'cheetah_run').
        interventions: List of intervention configs, each dict with keys:
            - name: str (e.g. 'friction_scale')
            - level: int (0, 1, 2, 3)
        obs_size: Observation image size (default 64x64).
        action_repeat: Number of action repeats per step.
        seed: Environment seed (for task randomization).
        episode_seed: Seed for deterministic intervention randomness.

    Returns:
        Tuple of (env, list of InterventionMetadata).
    """
    spec = get_task_spec(task_name)

    # Create base pixel environment
    env = DMControlPixelEnv(
        domain=spec.domain,
        task=spec.task,
        obs_size=obs_size,
        action_repeat=action_repeat,
        seed=seed,
    )

    metadata_list: List[InterventionMetadata] = []

    if interventions is None or len(interventions) == 0:
        # Level 0: no interventions
        metadata_list.append(InterventionMetadata(
            name="none", type="none", level=0, params={}, apply_time="none",
        ))
        return env, metadata_list

    # Apply wrappers in order
    for intv_config in interventions:
        name = intv_config["name"]
        level = intv_config["level"]

        if name not in WRAPPER_REGISTRY:
            available = ", ".join(sorted(WRAPPER_REGISTRY.keys()))
            raise ValueError(
                f"Unknown intervention: '{name}'. Available: {available}"
            )

        if level == 0:
            continue  # Skip no-op wrappers

        wrapper_cls = WRAPPER_REGISTRY[name]
        env = wrapper_cls(env=env, level=level, episode_seed=episode_seed)
        metadata_list.append(env.get_intervention_metadata())

    if not metadata_list:
        metadata_list.append(InterventionMetadata(
            name="none", type="none", level=0, params={}, apply_time="none",
        ))

    return env, metadata_list


def create_env_from_config(config: Dict[str, Any]) -> Tuple[Any, List[InterventionMetadata]]:
    """Create environment from a full configuration dictionary.

    Args:
        config: Dictionary with keys: task, interventions, obs_size,
                action_repeat, seed, episode_seed.

    Returns:
        Tuple of (env, list of InterventionMetadata).
    """
    return create_env(
        task_name=config["task"],
        interventions=config.get("interventions", []),
        obs_size=config.get("obs_size", 64),
        action_repeat=config.get("action_repeat", 2),
        seed=config.get("seed", 0),
        episode_seed=config.get("episode_seed", 0),
    )
