#!/usr/bin/env python3
"""02 - Train DrQ-v2 baseline on clean environments.

Usage:
    python scripts/02_train_drq.py --task cheetah_run --seed 42
    python scripts/02_train_drq.py --config configs/baseline_drq.yaml --task cheetah_run
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from loguru import logger

from interventionworld.baselines.drq.train import train_drq
from interventionworld.utils.config import TrainingConfig, load_config
from interventionworld.utils.logging_utils import setup_logging


def main():
    parser = argparse.ArgumentParser(description="Train DrQ-v2")
    parser.add_argument("--config", type=str, default="configs/baseline_drq.yaml")
    parser.add_argument("--task", type=str, required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--steps", type=int, default=None)
    parser.add_argument("--device", type=str, default="cuda")
    args = parser.parse_args()

    config = load_config(args.config)
    train_cfg = config.get("training", {})

    tc = TrainingConfig(
        task=args.task,
        seed=args.seed,
        total_steps=args.steps or train_cfg.get("total_steps", 500_000),
        eval_every=train_cfg.get("eval_every", 10_000),
        checkpoint_every=train_cfg.get("checkpoint_every", 50_000),
        obs_size=train_cfg.get("obs_size", 64),
        action_repeat=train_cfg.get("action_repeat", 2),
        batch_size=train_cfg.get("batch_size", 256),
        lr=train_cfg.get("lr", 1e-4),
        output_dir=train_cfg.get("output_dir", "outputs"),
        device=args.device,
        resume=train_cfg.get("resume", True),
    )

    setup_logging(str(Path(tc.output_dir) / "drq" / tc.task / f"seed_{tc.seed}" / "train.log"))
    logger.info(f"Training DrQ-v2: task={tc.task}, seed={tc.seed}, steps={tc.total_steps}")

    result = train_drq(tc)
    logger.success(f"Done: {result}")


if __name__ == "__main__":
    main()
