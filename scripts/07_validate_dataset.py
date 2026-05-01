#!/usr/bin/env python3
"""Validate an NPZ-plus-manifest InterventionWorld dataset.

Usage:
    python scripts/07_validate_dataset.py \
        --data_dir data/interventionworld \
        --manifest_path data/interventionworld/manifest.csv

The script checks that the manifest is well-formed, every referenced NPZ
file exists, NPZ files contain the expected arrays with consistent shapes,
manifest ``n_episodes`` agrees with NPZ contents, and rewards/actions are
finite. For the full benchmark, it also verifies that the total number of
episodes is 3,000.
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from loguru import logger

from interventionworld.dataset.validator import DatasetValidator
from interventionworld.utils.logging_utils import setup_logging


def main() -> int:
    parser = argparse.ArgumentParser(description="Validate dataset")
    parser.add_argument(
        "--data_dir", type=str, default="data/interventionworld",
        help="Directory containing the per-config NPZ files.",
    )
    parser.add_argument(
        "--manifest_path", type=str, default="data/interventionworld/manifest.csv",
        help="Path to manifest.csv.",
    )
    parser.add_argument(
        "--expected_episodes", type=int, default=None,
        help="If given, fail when the total episode count does not match.",
    )
    args = parser.parse_args()

    Path("outputs").mkdir(parents=True, exist_ok=True)
    setup_logging("outputs/validation.log")

    validator = DatasetValidator(args.data_dir, args.manifest_path)
    is_valid, stats = validator.validate()

    logger.info(
        "Dataset stats: configs={n_configs}, episodes={n_episodes}, "
        "missing_npz={missing_npz}".format(**stats)
    )

    for warn in validator.warnings:
        logger.warning(warn)

    if args.expected_episodes is not None and stats["n_episodes"] != args.expected_episodes:
        logger.error(
            f"Episode count mismatch: expected {args.expected_episodes}, "
            f"found {stats['n_episodes']}"
        )
        is_valid = False

    if is_valid:
        logger.success("Dataset validation PASSED")
        return 0

    logger.error("Dataset validation FAILED")
    for err in validator.errors:
        logger.error(f"  - {err}")
    return 1


if __name__ == "__main__":
    sys.exit(main())
