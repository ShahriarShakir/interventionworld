"""DrQ-v2 evaluation under interventions.

Loads a trained DrQ-v2 checkpoint and evaluates it across all
intervention types and severity levels.
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import pandas as pd
from loguru import logger

from interventionworld.baselines.common.eval_runner import full_evaluation_sweep
from interventionworld.baselines.drq.agent import DrQv2Agent
from interventionworld.envs.task_registry import get_task_spec


def evaluate_drq(
    checkpoint_path: str,
    tasks: List[str],
    n_episodes: int = 10,
    obs_size: int = 64,
    action_repeat: int = 2,
    seeds: Optional[List[int]] = None,
    output_dir: Optional[str] = None,
    device: str = "cuda",
) -> pd.DataFrame:
    """Evaluate a trained DrQ-v2 agent across tasks and interventions.

    Args:
        checkpoint_path: Path to DrQ-v2 checkpoint (.pt file).
        tasks: List of task names to evaluate.
        n_episodes: Number of episodes per config.
        obs_size: Observation size.
        action_repeat: Action repeat.
        seeds: List of seeds for multi-seed evaluation.
        output_dir: Output directory for results.
        device: Torch device.

    Returns:
        DataFrame with aggregated evaluation results.
    """
    seeds = seeds or [42, 43, 44]
    all_dfs = []

    for task in tasks:
        task_spec = get_task_spec(task)

        for seed in seeds:
            # Construct checkpoint path
            ckpt = Path(checkpoint_path) / task / f"seed_{seed}" / "checkpoints" / "best.pt"
            if not ckpt.exists():
                ckpt = Path(checkpoint_path) / task / f"seed_{seed}" / "checkpoints" / "latest.pt"
            if not ckpt.exists():
                logger.warning(f"No checkpoint for {task}/seed_{seed}, skipping")
                continue

            # Load agent
            agent = DrQv2Agent(
                action_dim=task_spec.action_dim,
                device=device,
            )
            agent.load(str(ckpt))
            logger.info(f"Loaded DrQ-v2 for {task}/seed_{seed} from {ckpt}")

            # Run evaluation sweep
            df = full_evaluation_sweep(
                agent_act_fn=lambda obs: agent.act(obs, explore=False),
                agent_name="drq_v2",
                tasks=[task],
                n_episodes=n_episodes,
                obs_size=obs_size,
                action_repeat=action_repeat,
                seed=seed,
                output_dir=output_dir,
            )
            df["seed"] = seed
            all_dfs.append(df)

    if not all_dfs:
        logger.warning("No evaluations completed")
        return pd.DataFrame()

    combined = pd.concat(all_dfs, ignore_index=True)

    # Aggregate across seeds
    agg = combined.groupby(["agent", "task", "intervention", "level"]).agg(
        mean_return=("mean_return", "mean"),
        std_return=("mean_return", "std"),
        n_seeds=("seed", "nunique"),
    ).reset_index()

    if output_dir is not None:
        out_path = Path(output_dir) / "eval_drq_v2_aggregated.csv"
        out_path.parent.mkdir(parents=True, exist_ok=True)
        agg.to_csv(out_path, index=False)
        logger.info(f"Saved aggregated results to {out_path}")

    return agg
