#!/usr/bin/env python3
"""01 - Generate offline dataset.

Collects episodes for all configured tasks, policies, interventions
and severity levels. Uses inode-efficient batch NPZ storage
(~100 inodes total instead of 260K+ with per-episode Zarr).

Usage:
    python scripts/01_generate_dataset.py --config configs/dataset_debug.yaml
    python scripts/01_generate_dataset.py --config configs/dataset_full.yaml
"""

import argparse
import csv
import datetime
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from loguru import logger

from interventionworld.dataset.batch_writer import BatchWriter, config_key
from interventionworld.dataset.collectors import collect_episode
from interventionworld.utils.config import load_config
from interventionworld.utils.logging_utils import setup_logging

MANIFEST_COLUMNS = [
    "config_key", "task", "policy", "intervention_name", "level",
    "n_episodes", "mean_return", "std_return", "min_return", "max_return",
    "episode_length", "obs_shape", "action_dim", "npz_file", "created_at",
]


def main():
    parser = argparse.ArgumentParser(description="Generate InterventionWorld dataset")
    parser.add_argument("--config", type=str, default="configs/dataset_debug.yaml")
    parser.add_argument("--task", type=str, default=None, help="Single task override")
    parser.add_argument("--policy", type=str, default=None, help="Single policy override")
    args = parser.parse_args()

    config = load_config(args.config)
    ds_cfg = config.get("dataset", config)

    output_dir = Path(ds_cfg["output_dir"])
    output_dir.mkdir(parents=True, exist_ok=True)

    setup_logging(str(output_dir / "dataset_generation.log"))

    writer = BatchWriter(output_dir)
    manifest_path = output_dir / "manifest.csv"

    # Write manifest header if new
    if not manifest_path.exists():
        with open(manifest_path, "w", newline="") as f:
            csv.DictWriter(f, fieldnames=MANIFEST_COLUMNS).writeheader()

    # Load existing config keys to support resume
    existing_keys = set()
    if manifest_path.exists():
        with open(manifest_path) as f:
            reader = csv.DictReader(f)
            for row in reader:
                existing_keys.add(row.get("config_key", ""))

    tasks = [args.task] if args.task else ds_cfg["tasks"]
    policies = [args.policy] if args.policy else ds_cfg.get("policies", ["random", "medium"])
    episodes_per_config = ds_cfg.get("episodes_per_config", 10)
    episode_length = ds_cfg.get("episode_length", 200)
    obs_size = ds_cfg.get("obs_size", 64)
    base_seed = ds_cfg.get("base_seed", 42)
    resume = ds_cfg.get("resume", True)

    # Build list of all configs to collect
    intv_configs_list = config.get("interventions", [])
    all_configs = []
    for task_name in tasks:
        for policy_name in policies:
            # Clean config
            all_configs.append((task_name, policy_name, "clean", 0, []))
            # Intervention configs
            for intv_spec in intv_configs_list:
                intv_name = intv_spec["name"]
                for level in intv_spec.get("levels", [1, 2, 3]):
                    all_configs.append((
                        task_name, policy_name, intv_name, level,
                        [{"name": intv_name, "level": level}],
                    ))

    total_configs = len(all_configs)
    total_collected = 0
    t0 = time.time()

    for cfg_idx, (task_name, policy_name, intv_name, level, intv_dicts) in enumerate(all_configs):
        key = config_key(task_name, policy_name, intv_name, level)

        if resume and key in existing_keys:
            logger.info(f"[{cfg_idx+1}/{total_configs}] SKIP {key} (exists)")
            continue

        logger.info(f"[{cfg_idx+1}/{total_configs}] Collecting {key} "
                     f"({episodes_per_config} episodes)...")

        returns = []
        for ep_idx in range(episodes_per_config):
            ep_seed = base_seed + ep_idx

            obs, actions, rewards, dones, discounts, intv_meta, ret_sum = collect_episode(
                task_name=task_name,
                policy_name=policy_name,
                intervention_configs=intv_dicts,
                seed=ep_seed,
                episode_length=episode_length,
                obs_size=obs_size,
            )

            meta_dict = {
                "episode_idx": ep_idx,
                "seed": ep_seed,
                "return_sum": float(ret_sum),
                "episode_length": int(len(rewards)),
                "intervention_name": intv_name,
                "level": int(level),
            }
            writer.add_episode(obs, actions, rewards, dones, discounts, meta_dict)
            returns.append(ret_sum)

        # Flush this config batch to a single NPZ file
        npz_path = writer.flush(key)
        total_collected += episodes_per_config

        # Append to manifest
        import numpy as _np
        returns_arr = _np.array(returns)
        row = {
            "config_key": key,
            "task": task_name,
            "policy": policy_name,
            "intervention_name": intv_name,
            "level": level,
            "n_episodes": episodes_per_config,
            "mean_return": f"{returns_arr.mean():.4f}",
            "std_return": f"{returns_arr.std():.4f}",
            "min_return": f"{returns_arr.min():.4f}",
            "max_return": f"{returns_arr.max():.4f}",
            "episode_length": episode_length,
            "obs_shape": f"({episodes_per_config},{episode_length},{obs_size},{obs_size},3)",
            "action_dim": int(actions.shape[1]),
            "npz_file": npz_path.name,
            "created_at": datetime.datetime.now().isoformat(),
        }
        with open(manifest_path, "a", newline="") as f:
            csv.DictWriter(f, fieldnames=MANIFEST_COLUMNS).writerow(row)

        elapsed = time.time() - t0
        rate = total_collected / elapsed if elapsed > 0 else 0
        logger.info(f"  Mean return: {returns_arr.mean():.2f} +/- {returns_arr.std():.2f} "
                     f"({rate:.1f} eps/sec)")

    elapsed = time.time() - t0
    logger.success(f"Dataset generation complete: {total_collected} episodes "
                   f"in {elapsed:.0f}s")
    logger.info(f"Output: {output_dir}")
    logger.info(f"Manifest: {manifest_path}")
    # Count inodes used
    import subprocess
    result = subprocess.run(
        ["find", str(output_dir), "-type", "f"],
        capture_output=True, text=True,
    )
    n_files = len(result.stdout.strip().split("\n")) if result.stdout.strip() else 0
    logger.info(f"Total files (inodes): {n_files}")


if __name__ == "__main__":
    main()
