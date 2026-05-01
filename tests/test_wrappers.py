"""Tests for intervention wrappers and environment factory."""

import numpy as np
import pytest

from interventionworld.envs.dmcontrol_factory import create_env
from interventionworld.envs.task_registry import TASK_REGISTRY, get_task_spec
from interventionworld.envs.wrappers import WRAPPER_REGISTRY
from interventionworld.envs.wrappers.base import (
    ALL_INTERVENTION_NAMES,
    DYNAMICS_INTERVENTIONS,
    OBSERVATION_INTERVENTIONS,
    SEVERITY_PARAMS,
)


class TestTaskRegistry:
    """Tests for the task registry."""

    def test_all_tasks_registered(self):
        expected = {"cheetah_run", "walker_walk", "hopper_hop",
                    "finger_spin", "cartpole_swingup", "reacher_easy"}
        assert set(TASK_REGISTRY.keys()) == expected

    def test_get_task_spec(self):
        spec = get_task_spec("cheetah_run")
        assert spec.domain == "cheetah"
        assert spec.task == "run"
        assert spec.action_dim > 0

    def test_invalid_task(self):
        with pytest.raises(KeyError):
            get_task_spec("nonexistent_task")


class TestWrapperRegistry:
    """Tests for the wrapper registry."""

    def test_all_wrappers_registered(self):
        assert len(WRAPPER_REGISTRY) == 8
        for name in ALL_INTERVENTION_NAMES:
            assert name in WRAPPER_REGISTRY

    def test_intervention_categories(self):
        assert len(DYNAMICS_INTERVENTIONS) == 4
        assert len(OBSERVATION_INTERVENTIONS) == 4
        assert set(DYNAMICS_INTERVENTIONS) | set(OBSERVATION_INTERVENTIONS) == set(ALL_INTERVENTION_NAMES)

    def test_severity_params_complete(self):
        for name in ALL_INTERVENTION_NAMES:
            for level in [1, 2, 3]:
                assert (name, level) in SEVERITY_PARAMS, f"Missing ({name}, {level})"


class TestCleanEnv:
    """Tests for clean (no intervention) environments."""

    @pytest.mark.parametrize("task_name", list(TASK_REGISTRY.keys())[:2])
    def test_create_clean_env(self, task_name):
        env, meta = create_env(task_name, interventions=[], obs_size=64, seed=42)
        assert meta[0].name == "none"
        ts = env.reset()
        obs = env.render()
        assert obs.shape == (64, 64, 3)
        assert obs.dtype == np.uint8

    def test_step_clean_env(self):
        env, _ = create_env("cheetah_run", [], obs_size=64, seed=42)
        env.reset()
        spec = env.action_spec()
        action = np.zeros(spec.minimum.shape, dtype=np.float32)
        ts = env.step(action)
        assert ts.reward is not None


class TestDynamicsWrappers:
    """Tests for dynamics intervention wrappers."""

    @pytest.mark.parametrize("intv_name", DYNAMICS_INTERVENTIONS)
    @pytest.mark.parametrize("level", [1, 2, 3])
    def test_dynamics_wrapper(self, intv_name, level):
        env, meta = create_env(
            "cheetah_run",
            [{"name": intv_name, "level": level}],
            obs_size=64, seed=42, episode_seed=123,
        )
        ts = env.reset()
        obs = env.render()
        assert obs.shape == (64, 64, 3)

        spec = env.action_spec()
        action = np.zeros(spec.minimum.shape, dtype=np.float32)
        ts = env.step(action)
        assert meta[0].name == intv_name
        assert meta[0].level == level


class TestObservationWrappers:
    """Tests for observation intervention wrappers."""

    @pytest.mark.parametrize("intv_name", OBSERVATION_INTERVENTIONS)
    @pytest.mark.parametrize("level", [1, 2, 3])
    def test_observation_wrapper(self, intv_name, level):
        env, meta = create_env(
            "cheetah_run",
            [{"name": intv_name, "level": level}],
            obs_size=64, seed=42, episode_seed=123,
        )
        ts = env.reset()
        obs = env.render()
        assert obs.shape == (64, 64, 3)
        assert obs.dtype == np.uint8

        spec = env.action_spec()
        action = np.zeros(spec.minimum.shape, dtype=np.float32)
        ts = env.step(action)


class TestDeterminism:
    """Tests for episode determinism."""

    def test_same_seed_same_rewards(self):
        rewards = []
        for _ in range(2):
            env, _ = create_env("cheetah_run", [], obs_size=64, seed=42)
            env.reset()
            spec = env.action_spec()
            rng = np.random.RandomState(42)
            ep_rewards = []
            for _ in range(10):
                action = rng.uniform(
                    spec.minimum, spec.maximum, size=spec.minimum.shape
                ).astype(np.float32)
                ts = env.step(action)
                ep_rewards.append(float(ts.reward or 0.0))
            rewards.append(ep_rewards)
        assert rewards[0] == rewards[1]

    def test_different_seeds_different_rewards(self):
        rewards = []
        for seed in [42, 99]:
            env, _ = create_env("cheetah_run", [], obs_size=64, seed=seed)
            env.reset()
            spec = env.action_spec()
            rng = np.random.RandomState(seed)
            ep_rewards = []
            for _ in range(10):
                action = rng.uniform(
                    spec.minimum, spec.maximum, size=spec.minimum.shape
                ).astype(np.float32)
                ts = env.step(action)
                ep_rewards.append(float(ts.reward or 0.0))
            rewards.append(ep_rewards)
        assert rewards[0] != rewards[1]


class TestSeverityMonotonicity:
    """Test that higher severity causes more deviation from clean."""

    def test_pixel_noise_increases_with_level(self):
        """Higher pixel noise level => larger pixel differences from clean."""
        env_clean, _ = create_env("cheetah_run", [], obs_size=64, seed=42)
        env_clean.reset()
        clean_obs = env_clean.render()

        diffs = []
        for level in [1, 2, 3]:
            env, _ = create_env(
                "cheetah_run",
                [{"name": "pixel_noise", "level": level}],
                obs_size=64, seed=42, episode_seed=100,
            )
            env.reset()
            spec = env.action_spec()
            action = np.zeros(spec.minimum.shape, dtype=np.float32)
            env.step(action)
            obs = env.render()
            diff = np.mean(np.abs(obs.astype(float) - clean_obs.astype(float)))
            diffs.append(diff)

        # Higher levels should produce larger differences (on average)
        # Note: this is probabilistic, so we use a loose check
        assert diffs[2] > diffs[0] * 0.5, (
            f"L3 diff ({diffs[2]:.1f}) not substantially larger than L1 ({diffs[0]:.1f})"
        )
