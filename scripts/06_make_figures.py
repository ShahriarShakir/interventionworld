#!/usr/bin/env python3
"""06 - Generate figures and tables from evaluation outputs.

Usage:
    python scripts/06_make_figures.py --eval_dir results/eval --output_dir results/figures
"""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd
from loguru import logger

from interventionworld.diagnostics.plotting import (
    plot_correlation_scatter,
    plot_drift_curves,
    plot_robustness_heatmap,
    plot_severity_curve,
)
from interventionworld.diagnostics.robustness_metrics import (
    aggregate_robustness_summary,
    compute_robustness_profile,
)
from interventionworld.envs.task_registry import TASK_REGISTRY
from interventionworld.utils.logging_utils import setup_logging


def main():
    parser = argparse.ArgumentParser(description="Generate figures and tables")
    parser.add_argument("--eval_dir", type=str, default="results/eval")
    parser.add_argument("--output_dir", type=str, default="results/figures")
    args = parser.parse_args()

    eval_dir = Path(args.eval_dir)
    fig_dir = Path(args.output_dir)
    fig_dir.mkdir(parents=True, exist_ok=True)
    table_dir = fig_dir.parent / "tables"
    table_dir.mkdir(parents=True, exist_ok=True)

    setup_logging(str(fig_dir / "figure_generation.log"))

    # Load all evaluation results
    all_dfs = []
    for csv_path in eval_dir.glob("eval_*_all.csv"):
        df = pd.read_csv(csv_path)
        all_dfs.append(df)

    if not all_dfs:
        logger.error(f"No eval CSVs found in {eval_dir}")
        return

    eval_df = pd.concat(all_dfs, ignore_index=True)
    logger.info(f"Loaded {len(eval_df)} evaluation rows")

    # Aggregate across seeds
    agg = eval_df.groupby(["agent", "task", "intervention", "level"]).agg(
        mean_return=("mean_return", "mean"),
        std_return=("mean_return", "std"),
    ).reset_index()

    agents = agg["agent"].unique()
    tasks = agg["task"].unique()

    # Figure 1: Severity-performance curves per task
    logger.info("Generating severity-performance curves...")
    profiles = []
    for agent in agents:
        for task in tasks:
            profile = compute_robustness_profile(agg, agent, task)
            if not profile.empty:
                profiles.append(profile)
                plot_severity_curve(
                    profile, task, agent,
                    save_path=str(fig_dir / f"severity_curve_{agent}_{task}.pdf"),
                )

    # Figure 2: R-AUC heatmap
    if profiles:
        logger.info("Generating R-AUC heatmap...")
        summary = aggregate_robustness_summary(profiles)
        if not summary.empty:
            plot_robustness_heatmap(
                summary, metric="mean_rauc",
                save_path=str(fig_dir / "robustness_heatmap.pdf"),
            )

    # Figure 3: Drift curves
    diag_dir = eval_dir / "diagnostics"
    if diag_dir.exists():
        logger.info("Generating drift curves...")
        for task in tasks:
            drift_path = diag_dir / f"drift_summary_{task}.json"
            if drift_path.exists():
                with open(drift_path) as f:
                    drift_data = json.load(f)
                # Convert string values back to arrays if needed
                for intv_name in ["friction_scale", "mass_scale", "gravity_scale", "action_delay",
                                   "image_shift", "pixel_noise", "occlusion_patch", "frame_drop"]:
                    plot_drift_curves(
                        drift_data, intv_name,
                        save_path=str(fig_dir / f"drift_{intv_name}_{task}.pdf"),
                    )

    # Tables: Main results table (LaTeX)
    logger.info("Generating LaTeX tables...")
    if not agg.empty:
        # Pivot: rows = (task, intervention, level), cols = agents
        pivot = agg.pivot_table(
            index=["task", "intervention", "level"],
            columns="agent",
            values="mean_return",
        )
        latex = pivot.to_latex(float_format="%.1f", escape=True)
        with open(table_dir / "main_results.tex", "w") as f:
            f.write(latex)

    logger.success(f"Figures saved to {fig_dir}, tables to {table_dir}")


if __name__ == "__main__":
    main()
