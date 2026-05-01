#!/usr/bin/env python3
"""04 - Evaluate all baselines under interventions.

Runs the full evaluation sweep: all tasks, all interventions, all severity levels.

Usage:
    python scripts/04_eval_sweep.py --config configs/eval_sweep.yaml --baseline drq_v2
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd
from loguru import logger

from interventionworld.baselines.common.eval_runner import full_evaluation_sweep
from interventionworld.baselines.drq.agent import DrQv2Agent
from interventionworld.baselines.latent_planner.cem_planner import CEMPlanner, evaluate_cem_planner
from interventionworld.baselines.world_model.model import WorldModel
from interventionworld.envs.task_registry import get_task_spec
from interventionworld.envs.wrappers.base import ALL_INTERVENTION_NAMES
from interventionworld.utils.config import load_config
from interventionworld.utils.logging_utils import setup_logging


def eval_drq(config, tasks, seeds, output_dir, device):
    """Evaluate DrQ-v2."""
    ckpt_dir = config["baselines"][0].get("checkpoint_dir", "")
    all_dfs = []

    for task in tasks:
        spec = get_task_spec(task)
        for seed in seeds:
            ckpt = Path(ckpt_dir) / task / f"seed_{seed}" / "checkpoints" / "best.pt"
            if not ckpt.exists():
                ckpt = Path(ckpt_dir) / task / f"seed_{seed}" / "checkpoints" / "latest.pt"
            if not ckpt.exists():
                logger.warning(f"No DrQ ckpt for {task}/seed_{seed}")
                continue

            agent = DrQv2Agent(action_dim=spec.action_dim, device=device)
            agent.load(str(ckpt))

            df = full_evaluation_sweep(
                agent_act_fn=lambda obs, a=agent: a.act(obs, explore=False),
                agent_name="drq_v2",
                tasks=[task],
                n_episodes=config["eval"].get("n_eval_episodes", 10),
                seed=seed,
                output_dir=output_dir,
            )
            df["seed"] = seed
            all_dfs.append(df)

    if all_dfs:
        combined = pd.concat(all_dfs, ignore_index=True)
        combined.to_csv(Path(output_dir) / "eval_drq_v2_all.csv", index=False)
        return combined
    return pd.DataFrame()


def eval_cem(config, tasks, seeds, output_dir, device):
    """Evaluate CEM planner with world model."""
    import torch
    ckpt_dir = None
    for b in config.get("baselines", []):
        if b["name"] == "world_model_cem":
            ckpt_dir = b["checkpoint_dir"]
    if not ckpt_dir:
        return pd.DataFrame()

    rows = []
    for task in tasks:
        spec = get_task_spec(task)
        for seed in seeds:
            ckpt = Path(ckpt_dir) / task / f"seed_{seed}" / "checkpoints" / "best.pt"
            if not ckpt.exists():
                continue

            wm = WorldModel(action_dim=spec.action_dim).to(device)
            state = torch.load(str(ckpt), map_location=device)
            wm.load_state_dict(state["model"])

            # Clean eval
            result = evaluate_cem_planner(
                wm, task, [], spec.action_dim,
                n_episodes=config["eval"].get("n_eval_episodes", 10),
                seed=seed, device=device,
            )
            rows.append({
                "agent": "cem_planner", "task": task,
                "intervention": "none", "level": 0,
                "mean_return": result["mean_return"],
                "std_return": result["std_return"],
                "seed": seed,
            })

            # Intervention evals
            for intv in ALL_INTERVENTION_NAMES:
                for level in [1, 2, 3]:
                    result = evaluate_cem_planner(
                        wm, task, [{"name": intv, "level": level}],
                        spec.action_dim,
                        n_episodes=config["eval"].get("n_eval_episodes", 10),
                        seed=seed, device=device,
                    )
                    rows.append({
                        "agent": "cem_planner", "task": task,
                        "intervention": intv, "level": level,
                        "mean_return": result["mean_return"],
                        "std_return": result["std_return"],
                        "seed": seed,
                    })

    df = pd.DataFrame(rows)
    if not df.empty:
        df.to_csv(Path(output_dir) / "eval_cem_planner_all.csv", index=False)
    return df


def main():
    parser = argparse.ArgumentParser(description="Evaluation Sweep")
    parser.add_argument("--config", type=str, default="configs/eval_sweep.yaml")
    parser.add_argument("--baseline", type=str, default="all", choices=["drq_v2", "cem", "all"])
    parser.add_argument("--device", type=str, default="cuda")
    args = parser.parse_args()

    config = load_config(args.config)
    output_dir = config["eval"]["output_dir"]
    Path(output_dir).mkdir(parents=True, exist_ok=True)

    setup_logging(str(Path(output_dir) / "eval_sweep.log"))

    tasks = config["tasks"]
    seeds = config.get("seeds", [42, 43, 44])

    if args.baseline in ("drq_v2", "all"):
        logger.info("=== Evaluating DrQ-v2 ===")
        eval_drq(config, tasks, seeds, output_dir, args.device)

    if args.baseline in ("cem", "all"):
        logger.info("=== Evaluating CEM Planner ===")
        eval_cem(config, tasks, seeds, output_dir, args.device)

    logger.success("Evaluation sweep complete")


if __name__ == "__main__":
    main()
