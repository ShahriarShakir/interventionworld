#!/usr/bin/env python3
"""03 - Train world model on offline clean data.

Usage:
    python scripts/03_train_world_model.py --task cheetah_run --seed 42
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from loguru import logger

from interventionworld.baselines.world_model.train import train_world_model
from interventionworld.utils.config import TrainingConfig, load_config
from interventionworld.utils.logging_utils import setup_logging


def main():
    parser = argparse.ArgumentParser(description="Train World Model")
    parser.add_argument("--config", type=str, default="configs/baseline_world_model.yaml")
    parser.add_argument("--task", type=str, required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--dataset_dir", type=str, default=None)
    parser.add_argument("--device", type=str, default="cpu")
    args = parser.parse_args()

    config = load_config(args.config)
    train_cfg = config.get("training", {})
    wm_cfg = config.get("world_model", {})

    dataset_dir = args.dataset_dir or config.get("dataset", {}).get(
        "dataset_dir", "data/interventionworld"
    )

    tc = TrainingConfig(
        task=args.task,
        seed=args.seed,
        total_steps=train_cfg.get("total_steps", 100_000),
        batch_size=train_cfg.get("batch_size", 32),
        lr=train_cfg.get("lr", 3e-4),
        output_dir=train_cfg.get("output_dir", "outputs"),
        device=args.device,
        resume=train_cfg.get("resume", True),
    )

    setup_logging(str(Path(tc.output_dir) / "world_model" / tc.task / f"seed_{tc.seed}" / "train.log"))
    logger.info(f"Training World Model: task={tc.task}, seed={tc.seed}")

    result = train_world_model(
        dataset_dir=dataset_dir,
        config=tc,
        seq_length=wm_cfg.get("seq_length", 50),
        kl_weight=wm_cfg.get("kl_weight", 1.0),
        max_epochs=wm_cfg.get("max_epochs", 100),
    )
    logger.success(f"Done: {result}")


if __name__ == "__main__":
    main()
