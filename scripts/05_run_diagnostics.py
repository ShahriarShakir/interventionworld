#!/usr/bin/env python3
"""05 - Run world model drift diagnostics.

Performs latent rollouts on clean and intervened episodes,
computes drift metrics, and correlation analysis.

Usage:
    python scripts/05_run_diagnostics.py --config configs/eval_sweep.yaml
"""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd
import torch
from loguru import logger

from interventionworld.baselines.world_model.latent_rollout import batch_latent_rollouts
from interventionworld.baselines.world_model.model import WorldModel
from interventionworld.diagnostics.correlation_analysis import (
    per_intervention_correlation,
    overall_correlation_summary,
)
from interventionworld.diagnostics.drift_metrics import (
    drift_analysis_summary,
    severity_monotonicity_check,
)
from interventionworld.diagnostics.robustness_metrics import compute_robustness_profile
from interventionworld.envs.task_registry import get_task_spec
from interventionworld.envs.wrappers.base import ALL_INTERVENTION_NAMES
from interventionworld.utils.config import load_config
from interventionworld.utils.logging_utils import setup_logging


def main():
    parser = argparse.ArgumentParser(description="World Model Diagnostics")
    parser.add_argument("--config", type=str, default="configs/eval_sweep.yaml")
    parser.add_argument("--task", type=str, default="cheetah_run")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", type=str, default="cuda")
    args = parser.parse_args()

    config = load_config(args.config)
    diag_cfg = config.get("diagnostics", {}).get("latent_rollout", {})
    output_dir = Path(config["eval"]["output_dir"]) / "diagnostics"
    output_dir.mkdir(parents=True, exist_ok=True)

    setup_logging(str(output_dir / "diagnostics.log"))

    task = args.task
    spec = get_task_spec(task)

    # Load world model
    wm_ckpt_dir = None
    for b in config.get("baselines", []):
        if b["name"] == "world_model_cem":
            wm_ckpt_dir = b["checkpoint_dir"]
    if not wm_ckpt_dir:
        logger.error("No world model checkpoint directory configured")
        return

    ckpt = Path(wm_ckpt_dir) / task / f"seed_{args.seed}" / "checkpoints" / "best.pt"
    if not ckpt.exists():
        logger.error(f"Checkpoint not found: {ckpt}")
        return

    device = args.device
    wm = WorldModel(action_dim=spec.action_dim).to(device)
    state = torch.load(str(ckpt), map_location=device)
    wm.load_state_dict(state["model"])
    wm.eval()
    logger.info(f"Loaded world model from {ckpt}")

    dataset_dir = config.get("dataset", {}).get(
        "dataset_dir", "data/interventionworld"
    )

    context_len = diag_cfg.get("context_len", 10)
    horizon = diag_cfg.get("horizon", 50)
    n_episodes = diag_cfg.get("n_episodes", 10)

    # Run rollouts for all interventions and levels
    all_rollout_results = {}

    # Clean baseline
    logger.info("Running clean rollouts...")
    clean_result = batch_latent_rollouts(
        wm, dataset_dir, task, "clean", 0, n_episodes, context_len, horizon, device,
    )
    if clean_result:
        all_rollout_results["clean_L0"] = clean_result

    for intv_name in ALL_INTERVENTION_NAMES:
        for level in [1, 2, 3]:
            key = f"{intv_name}_L{level}"
            logger.info(f"Running rollouts for {key}...")
            result = batch_latent_rollouts(
                wm, dataset_dir, task, intv_name, level,
                n_episodes, context_len, horizon, device,
            )
            if result:
                all_rollout_results[key] = result

    # Compute drift summaries
    logger.info("Computing drift summaries...")
    drift_summary = drift_analysis_summary(all_rollout_results)

    # Save drift summary
    with open(output_dir / f"drift_summary_{task}.json", "w") as f:
        json.dump(drift_summary, f, indent=2)

    # Monotonicity checks (Proposition 1)
    logger.info("Checking severity monotonicity (Proposition 1)...")
    mono_results = {}
    for intv_name in ALL_INTERVENTION_NAMES:
        mono = severity_monotonicity_check(drift_summary, intv_name)
        mono_results[intv_name] = mono
        status = "PASS" if mono.get("monotonic", False) else "FAIL"
        logger.info(f"  {intv_name}: {status} (slopes={mono.get('slopes', 'N/A')})")

    with open(output_dir / f"monotonicity_{task}.json", "w") as f:
        json.dump(mono_results, f, indent=2)

    # Correlation analysis (Proposition 2)
    eval_csv_path = Path(config["eval"]["output_dir"]) / "eval_drq_v2_all.csv"
    if eval_csv_path.exists():
        logger.info("Computing drift-robustness correlation (Proposition 2)...")
        eval_df = pd.read_csv(eval_csv_path)

        profile = compute_robustness_profile(eval_df, "drq_v2", task)
        if not profile.empty:
            corr_df = per_intervention_correlation(profile, drift_summary)
            corr_summary = overall_correlation_summary(corr_df)

            corr_df.to_csv(output_dir / f"correlation_{task}.csv", index=False)
            with open(output_dir / f"correlation_summary_{task}.json", "w") as f:
                json.dump(corr_summary, f, indent=2)

            logger.info(f"Correlation: r={corr_summary.get('mean_pearson_r', 'N/A'):.3f}")
    else:
        logger.warning(f"No evaluation CSV at {eval_csv_path} - skipping correlation")

    logger.success(f"Diagnostics complete for {task}. Output: {output_dir}")


if __name__ == "__main__":
    main()
