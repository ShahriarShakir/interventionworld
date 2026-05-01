#!/usr/bin/env python3
"""00 - Smoke test: verify environment creation and wrapper application.

Run this before full training to verify the environment setup:
1. DMControl tasks load correctly
2. All 8 wrappers apply without error
3. Observations have correct shape and dtype
4. Seeding is deterministic
"""

import sys
import numpy as np
from loguru import logger

# Add project root to path
sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parents[1]))

from interventionworld.envs.dmcontrol_factory import create_env
from interventionworld.envs.task_registry import TASK_REGISTRY
from interventionworld.envs.wrappers import WRAPPER_REGISTRY
from interventionworld.envs.wrappers.base import ALL_INTERVENTION_NAMES, SEVERITY_PARAMS
from interventionworld.utils.seeding import set_global_seeds


def test_clean_env(task_name: str) -> bool:
    """Test creating and stepping a clean environment."""
    try:
        env, meta = create_env(task_name, interventions=[], obs_size=64, seed=42)
        ts = env.reset()
        obs = env.render()
        assert obs.shape == (64, 64, 3), f"Bad obs shape: {obs.shape}"
        assert obs.dtype == np.uint8, f"Bad obs dtype: {obs.dtype}"

        spec = env.action_spec()
        action = np.random.uniform(spec.minimum, spec.maximum, size=spec.minimum.shape).astype(np.float32)
        ts = env.step(action)
        assert ts.reward is not None, "No reward"
        logger.success(f"  [PASS] Clean {task_name}")
        return True
    except Exception as e:
        logger.error(f"  [FAIL] Clean {task_name}: {e}")
        return False


def test_wrapper(task_name: str, intv_name: str, level: int) -> bool:
    """Test a single wrapper application."""
    try:
        intv_configs = [{"name": intv_name, "level": level}]
        env, meta = create_env(task_name, intv_configs, obs_size=64, seed=42, episode_seed=123)
        ts = env.reset()
        obs = env.render()
        assert obs.shape == (64, 64, 3), f"Bad obs shape: {obs.shape}"

        spec = env.action_spec()
        action = np.random.uniform(spec.minimum, spec.maximum, size=spec.minimum.shape).astype(np.float32)
        for _ in range(5):
            ts = env.step(action)

        assert meta[0].name == intv_name, f"Wrong meta name: {meta[0].name}"
        return True
    except Exception as e:
        logger.error(f"  [FAIL] {intv_name}_L{level} on {task_name}: {e}")
        return False


def test_determinism(task_name: str) -> bool:
    """Test that seeding produces deterministic episodes."""
    try:
        rewards_1 = []
        rewards_2 = []

        for trial, rewards_list in [(1, rewards_1), (2, rewards_2)]:
            set_global_seeds(42)
            env, _ = create_env(task_name, [], obs_size=64, seed=42)
            ts = env.reset()
            rng = np.random.RandomState(42)
            spec = env.action_spec()
            for _ in range(10):
                action = rng.uniform(spec.minimum, spec.maximum, size=spec.minimum.shape).astype(np.float32)
                ts = env.step(action)
                rewards_list.append(float(ts.reward or 0.0))

        assert rewards_1 == rewards_2, f"Determinism failed: {rewards_1} != {rewards_2}"
        logger.success(f"  [PASS] Determinism {task_name}")
        return True
    except Exception as e:
        logger.error(f"  [FAIL] Determinism {task_name}: {e}")
        return False


def main():
    logger.info("=" * 60)
    logger.info("InterventionWorld Smoke Test")
    logger.info("=" * 60)

    passed = 0
    failed = 0

    # Test 1: Clean environments
    logger.info("\n--- Test 1: Clean Environments ---")
    for task_name in TASK_REGISTRY:
        if test_clean_env(task_name):
            passed += 1
        else:
            failed += 1

    # Test 2: All wrappers at all levels on cheetah_run
    logger.info("\n--- Test 2: Wrappers (cheetah_run) ---")
    for intv_name in ALL_INTERVENTION_NAMES:
        for level in [1, 2, 3]:
            if test_wrapper("cheetah_run", intv_name, level):
                passed += 1
            else:
                failed += 1
            logger.info(f"  [PASS] {intv_name}_L{level}")

    # Test 3: Determinism
    logger.info("\n--- Test 3: Determinism ---")
    for task_name in ["cheetah_run", "walker_walk"]:
        if test_determinism(task_name):
            passed += 1
        else:
            failed += 1

    # Test 4: Severity params coverage
    logger.info("\n--- Test 4: Severity Params Coverage ---")
    for intv_name in ALL_INTERVENTION_NAMES:
        for level in [1, 2, 3]:
            key = (intv_name, level)
            if key in SEVERITY_PARAMS:
                passed += 1
            else:
                logger.error(f"  [FAIL] Missing SEVERITY_PARAMS for {intv_name}_L{level}")
                failed += 1

    logger.info("\n" + "=" * 60)
    logger.info(f"RESULTS: {passed} passed, {failed} failed")
    logger.info("=" * 60)

    return 0 if failed == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
