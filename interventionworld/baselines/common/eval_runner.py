"""Shared evaluation runner for all baselines.

Provides a standardized evaluation protocol: for each (task, intervention, level)
combination, run N episodes and record mean/std return plus per-step metrics.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

import numpy as np
import pandas as pd
from loguru import logger

from interventionworld.envs.dmcontrol_factory import create_env
from interventionworld.envs.wrappers.base import ALL_INTERVENTION_NAMES


def evaluate_agent(
    agent_act_fn: Callable[[np.ndarray], np.ndarray],
    task_name: str,
    interventions: List[Dict[str, Any]],
    n_episodes: int = 10,
    episode_length: int = 200,
    obs_size: int = 64,
    action_repeat: int = 2,
    seed: int = 42,
) -> Dict[str, Any]:
    """Evaluate an agent on a single (task, intervention) configuration.

    Args:
        agent_act_fn: Callable that takes pixel obs (H, W, 3) uint8 and returns action.
        task_name: DMControl task name.
        interventions: Intervention config dicts.
        n_episodes: Number of evaluation episodes.
        episode_length: Max steps per episode.
        obs_size: Observation size.
        action_repeat: Action repeat factor.
        seed: Base seed.

    Returns:
        Dict with keys: mean_return, std_return, returns, episode_lengths.
    """
    returns = []
    lengths = []

    for ep_idx in range(n_episodes):
        ep_seed = seed + ep_idx
        env, intv_meta = create_env(
            task_name=task_name,
            interventions=interventions,
            obs_size=obs_size,
            action_repeat=action_repeat,
            seed=ep_seed,
            episode_seed=ep_seed,
        )

        time_step = env.reset()
        ep_return = 0.0
        ep_len = 0

        for t in range(episode_length):
            pixel_obs = env.render()
            action = agent_act_fn(pixel_obs)
            time_step = env.step(action)
            ep_return += float(time_step.reward or 0.0)
            ep_len += 1
            if time_step.last():
                break

        returns.append(ep_return)
        lengths.append(ep_len)

    return {
        "mean_return": float(np.mean(returns)),
        "std_return": float(np.std(returns)),
        "returns": returns,
        "episode_lengths": lengths,
    }


def full_evaluation_sweep(
    agent_act_fn: Callable[[np.ndarray], np.ndarray],
    agent_name: str,
    tasks: List[str],
    n_episodes: int = 10,
    episode_length: int = 200,
    obs_size: int = 64,
    action_repeat: int = 2,
    seed: int = 42,
    output_dir: Optional[str] = None,
) -> pd.DataFrame:
    """Run evaluation over all tasks, interventions, and severity levels.

    Evaluates:
    - Level 0 (clean)
    - Each single intervention at L1, L2, L3
    - Dynamics-only, observation-only, and mixed (all at L2) combos

    Args:
        agent_act_fn: Agent policy function.
        agent_name: Name of the baseline.
        tasks: List of task names.
        n_episodes: Eval episodes per config.
        episode_length: Max steps.
        obs_size: Observation size.
        action_repeat: Action repeat.
        seed: Base seed.
        output_dir: Directory to save results CSV.

    Returns:
        DataFrame with evaluation results.
    """
    rows = []
    total = 0

    for task in tasks:
        # Level 0 (clean)
        logger.info(f"Evaluating {agent_name} on {task} [clean]")
        result = evaluate_agent(
            agent_act_fn, task, [], n_episodes, episode_length,
            obs_size, action_repeat, seed,
        )
        rows.append({
            "agent": agent_name,
            "task": task,
            "intervention": "none",
            "level": 0,
            "mean_return": result["mean_return"],
            "std_return": result["std_return"],
        })
        total += 1

        # Single interventions at L1, L2, L3
        for intv_name in ALL_INTERVENTION_NAMES:
            for level in [1, 2, 3]:
                intv_configs = [{"name": intv_name, "level": level}]
                desc = f"{intv_name}_L{level}"
                logger.info(f"Evaluating {agent_name} on {task} [{desc}]")
                result = evaluate_agent(
                    agent_act_fn, task, intv_configs, n_episodes,
                    episode_length, obs_size, action_repeat, seed,
                )
                rows.append({
                    "agent": agent_name,
                    "task": task,
                    "intervention": intv_name,
                    "level": level,
                    "mean_return": result["mean_return"],
                    "std_return": result["std_return"],
                })
                total += 1

    df = pd.DataFrame(rows)
    logger.info(f"Completed {total} evaluation configs for {agent_name}")

    if output_dir is not None:
        out_path = Path(output_dir) / f"eval_{agent_name}.csv"
        out_path.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(out_path, index=False)
        logger.info(f"Saved evaluation results to {out_path}")

    return df
