"""Plotting utilities for InterventionWorld diagnostics.

Generates publication-quality figures:
- Severity-performance curves (spider/radar charts)
- Drift slope visualizations
- Correlation scatter plots
- Heatmaps of normalized returns
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

# Publication-style defaults.
plt.rcParams.update({
    "font.family": "serif",
    "font.size": 9,
    "axes.labelsize": 10,
    "axes.titlesize": 10,
    "legend.fontsize": 8,
    "xtick.labelsize": 8,
    "ytick.labelsize": 8,
    "figure.dpi": 300,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
})

INTERVENTION_COLORS = {
    "friction_scale": "#1f77b4",
    "mass_scale": "#ff7f0e",
    "gravity_scale": "#2ca02c",
    "action_delay": "#d62728",
    "image_shift": "#9467bd",
    "pixel_noise": "#8c564b",
    "occlusion_patch": "#e377c2",
    "frame_drop": "#7f7f7f",
}


def plot_severity_curve(
    profile_df: pd.DataFrame,
    task_name: str,
    agent_name: str,
    save_path: Optional[str] = None,
) -> plt.Figure:
    """Plot severity-performance curves for all interventions.

    X-axis: severity level (0, 1, 2, 3)
    Y-axis: normalized return

    Args:
        profile_df: Robustness profile DataFrame from robustness_metrics.
        task_name: Task name for title.
        agent_name: Agent name for title.
        save_path: Path to save figure (optional).

    Returns:
        Matplotlib Figure.
    """
    fig, ax = plt.subplots(figsize=(4.5, 3.5))

    for intv_name in profile_df["intervention"].unique():
        intv_df = profile_df[profile_df["intervention"] == intv_name].sort_values("level")
        color = INTERVENTION_COLORS.get(intv_name, "#333333")

        # Add level 0 point (normalized return = 1.0)
        levels = [0] + intv_df["level"].tolist()
        norms = [1.0] + intv_df["normalized_return"].tolist()

        ax.plot(levels, norms, "o-", color=color, label=intv_name.replace("_", " "),
                markersize=4, linewidth=1.5)

    ax.set_xlabel("Severity Level")
    ax.set_ylabel("Normalized Return")
    ax.set_title(f"{agent_name} on {task_name}")
    ax.set_xticks([0, 1, 2, 3])
    ax.set_ylim(0, 1.1)
    ax.axhline(y=1.0, color="gray", linestyle="--", linewidth=0.5, alpha=0.5)
    ax.legend(ncol=2, loc="lower left", framealpha=0.9)
    ax.grid(True, alpha=0.3)

    if save_path:
        fig.savefig(save_path)
        plt.close(fig)
    return fig


def plot_robustness_heatmap(
    summary_df: pd.DataFrame,
    metric: str = "robustness_auc",
    save_path: Optional[str] = None,
) -> plt.Figure:
    """Plot heatmap of R-AUC or relative drop across agents and interventions.

    Rows: interventions, Columns: agents.

    Args:
        summary_df: DataFrame with columns [agent, intervention, metric].
        metric: Column name for the metric to visualize.
        save_path: Save path (optional).

    Returns:
        Matplotlib Figure.
    """
    pivot = summary_df.pivot_table(
        index="intervention", columns="agent", values=metric,
    )

    fig, ax = plt.subplots(figsize=(5, 4))
    sns.heatmap(
        pivot, annot=True, fmt=".2f", cmap="RdYlGn",
        vmin=0, vmax=1, ax=ax, linewidths=0.5,
    )
    ax.set_title(f"Robustness AUC by Agent and Intervention")
    ax.set_ylabel("Intervention")
    ax.set_xlabel("Agent")

    if save_path:
        fig.savefig(save_path)
        plt.close(fig)
    return fig


def plot_drift_curves(
    drift_data: Dict[str, Dict[str, np.ndarray]],
    intervention_name: str,
    save_path: Optional[str] = None,
) -> plt.Figure:
    """Plot drift curves (latent distance over horizon) for different severity levels.

    Args:
        drift_data: Dict mapping keys like 'friction_scale_L1' to dicts
            containing 'mean_latent_dist' and optionally 'std_latent_dist'.
        intervention_name: Intervention type to plot.
        save_path: Save path (optional).

    Returns:
        Matplotlib Figure.
    """
    fig, ax = plt.subplots(figsize=(4.5, 3.5))
    level_colors = {1: "#4daf4a", 2: "#ff7f00", 3: "#e41a1c"}

    for level in [1, 2, 3]:
        key = f"{intervention_name}_L{level}"
        if key not in drift_data:
            continue
        data = drift_data[key]
        mean = data["mean_latent_dist"]

        # Handle both array (full trajectory) and scalar (summary) formats
        if isinstance(mean, (int, float)):
            # Summary format: plot as a single point / horizontal line
            ax.axhline(y=mean, color=level_colors[level],
                       label=f"L{level} (mean={mean:.2f})", linewidth=1.5,
                       linestyle="--")
        else:
            mean = np.asarray(mean)
            steps = np.arange(len(mean))
            ax.plot(steps, mean, color=level_colors[level],
                    label=f"L{level}", linewidth=1.5)

            if "std_latent_dist" in data:
                std = np.asarray(data["std_latent_dist"])
                ax.fill_between(steps, mean - std, mean + std,
                               color=level_colors[level], alpha=0.15)

    ax.set_xlabel("Imagination Step")
    ax.set_ylabel("Latent L2 Distance")
    ax.set_title(f"World Model Drift: {intervention_name.replace('_', ' ')}")
    ax.legend()
    ax.grid(True, alpha=0.3)

    if save_path:
        fig.savefig(save_path)
        plt.close(fig)
    return fig


def plot_correlation_scatter(
    drift_slopes: np.ndarray,
    normalized_returns: np.ndarray,
    labels: Optional[List[str]] = None,
    save_path: Optional[str] = None,
) -> plt.Figure:
    """Plot scatter of drift slope vs. normalized return (Proposition 2).

    Args:
        drift_slopes: [N] drift slopes.
        normalized_returns: [N] normalized returns.
        labels: Optional point labels.
        save_path: Save path (optional).

    Returns:
        Matplotlib Figure.
    """
    fig, ax = plt.subplots(figsize=(4, 4))

    ax.scatter(drift_slopes, normalized_returns, s=30, alpha=0.7, edgecolors="k", linewidth=0.5)

    # Fit regression line
    if len(drift_slopes) >= 2:
        from scipy import stats
        slope, intercept, r, p, _ = stats.linregress(drift_slopes, normalized_returns)
        x_range = np.linspace(drift_slopes.min(), drift_slopes.max(), 100)
        ax.plot(x_range, slope * x_range + intercept, "r--", linewidth=1,
                label=f"r={r:.2f}, p={p:.3f}")
        ax.legend()

    if labels is not None:
        for i, label in enumerate(labels):
            ax.annotate(label, (drift_slopes[i], normalized_returns[i]),
                       fontsize=6, alpha=0.7)

    ax.set_xlabel("Drift Slope")
    ax.set_ylabel("Normalized Return")
    ax.set_title("World Model Drift vs. Agent Robustness")
    ax.grid(True, alpha=0.3)

    if save_path:
        fig.savefig(save_path)
        plt.close(fig)
    return fig
