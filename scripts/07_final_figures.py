#!/usr/bin/env python3
"""Generate publication figures from eval CSVs (DrQ-v2 + CEM + Random baseline).

Generates:
  1. severity_curves.pdf  - 2×8 grid: tasks × interventions, all agents
  2. robustness_heatmap.pdf - RAUC heatmap across agents × interventions
  3. correlation_scatter.pdf - Drift slope vs RAUC (per agent)
"""

import argparse
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

_DEFAULT_FIG_DIR = Path("results/figures")
_DEFAULT_EVAL_DIR = Path("results/eval")
EVAL_DIR = _DEFAULT_EVAL_DIR
FIG_DIR = _DEFAULT_FIG_DIR
DIAG_DIR = EVAL_DIR / "diagnostics"

INTERVENTIONS = [
    "friction_scale", "mass_scale", "gravity_scale", "action_delay",
    "image_shift", "pixel_noise", "occlusion_patch", "frame_drop",
]
INTV_SHORT = {
    "friction_scale": "Friction", "mass_scale": "Mass", "gravity_scale": "Gravity",
    "action_delay": "Delay", "image_shift": "Shift", "pixel_noise": "Noise",
    "occlusion_patch": "Occlusion", "frame_drop": "Frame Drop",
}
TASKS = ["cheetah_run", "walker_walk"]

AGENT_STYLES = {
    "drq_v2": {"color": "#1f77b4", "marker": "o", "label": "DrQ-v2"},
    "cem_planner": {"color": "#ff7f0e", "marker": "s", "label": "CEM Planner"},
}


def load_eval_data():
    """Load all eval CSVs and add random baseline from dataset analysis."""
    dfs = []
    for csv in EVAL_DIR.glob("eval_*_all.csv"):
        dfs.append(pd.read_csv(csv))
    if not dfs:
        raise FileNotFoundError(f"No eval CSVs in {EVAL_DIR}")
    return pd.concat(dfs, ignore_index=True)


def compute_rauc(df, agent, task, intv):
    """Compute RAUC for a single agent/task/intervention."""
    baseline = df[(df.agent == agent) & (df.task == task) & (df.intervention == "none")]
    if baseline.empty:
        return np.nan
    r0 = baseline["mean_return"].values[0]
    if abs(r0) < 1e-8:
        return np.nan
    vals = []
    for lvl in [1, 2, 3]:
        row = df[(df.agent == agent) & (df.task == task) &
                 (df.intervention == intv) & (df.level == lvl)]
        if not row.empty:
            vals.append(row["mean_return"].values[0] / r0)
    return np.mean(vals) if vals else np.nan


def fig1_severity_curves(df):
    """2-row × 8-col grid: tasks × interventions, with all agents overlaid."""
    fig, axes = plt.subplots(2, 8, figsize=(14, 4.5), sharey=False)

    for row_idx, task in enumerate(TASKS):
        for col_idx, intv in enumerate(INTERVENTIONS):
            ax = axes[row_idx, col_idx]

            for agent, style in AGENT_STYLES.items():
                agent_df = df[df.agent == agent]
                baseline = agent_df[(agent_df.task == task) & (agent_df.intervention == "none")]
                if baseline.empty:
                    continue
                r0 = baseline["mean_return"].values[0]
                if abs(r0) < 1e-8:
                    continue

                levels = [0]
                norms = [1.0]
                for lvl in [1, 2, 3]:
                    row = agent_df[(agent_df.task == task) &
                                   (agent_df.intervention == intv) &
                                   (agent_df.level == lvl)]
                    if not row.empty:
                        levels.append(lvl)
                        norms.append(row["mean_return"].values[0] / r0)

                ax.plot(levels, norms, marker=style["marker"], color=style["color"],
                        label=style["label"], markersize=3, linewidth=1.2)

            ax.axhline(1.0, color="gray", linestyle="--", alpha=0.3, linewidth=0.5)
            ax.set_xticks([0, 1, 2, 3])
            ax.set_xlim(-0.2, 3.2)

            if row_idx == 0:
                ax.set_title(INTV_SHORT[intv], fontsize=8)
            if col_idx == 0:
                ax.set_ylabel(task.replace("_", " ").title(), fontsize=8)
            if row_idx == 1:
                ax.set_xlabel("Level", fontsize=7)

            ax.tick_params(labelsize=6)
            ax.grid(True, alpha=0.2)

            if row_idx == 0 and col_idx == 7:
                ax.legend(fontsize=5, loc="upper right")

    plt.tight_layout(pad=0.5)
    out = FIG_DIR / "severity_curves.pdf"
    fig.savefig(str(out), bbox_inches="tight", dpi=150)
    plt.close(fig)
    print(f"  -> {out}")


def fig2_robustness_heatmap(df):
    """RAUC heatmap: agents × interventions (task-averaged)."""
    agents = list(AGENT_STYLES.keys())
    labels = [AGENT_STYLES[a]["label"] for a in agents]

    data = np.zeros((len(agents), len(INTERVENTIONS)))
    for i, agent in enumerate(agents):
        for j, intv in enumerate(INTERVENTIONS):
            raucs = [compute_rauc(df, agent, t, intv) for t in TASKS]
            data[i, j] = np.nanmean(raucs)

    fig, ax = plt.subplots(figsize=(7, 2.2))
    im = ax.imshow(data, cmap="RdYlGn", aspect="auto", vmin=0.4, vmax=1.6)

    ax.set_xticks(range(len(INTERVENTIONS)))
    ax.set_xticklabels([INTV_SHORT[i] for i in INTERVENTIONS], fontsize=7, rotation=30, ha="right")
    ax.set_yticks(range(len(agents)))
    ax.set_yticklabels(labels, fontsize=8)

    # Annotate cells
    for i in range(len(agents)):
        for j in range(len(INTERVENTIONS)):
            val = data[i, j]
            color = "white" if val < 0.6 or val > 1.4 else "black"
            ax.text(j, i, f"{val:.2f}", ha="center", va="center", fontsize=7, color=color)

    plt.colorbar(im, ax=ax, label="RAUC", shrink=0.8)
    plt.tight_layout()
    out = FIG_DIR / "robustness_heatmap.pdf"
    fig.savefig(str(out), bbox_inches="tight", dpi=150)
    plt.close(fig)
    print(f"  -> {out}")


def fig3_correlation_scatter(df):
    """Drift slope vs normalized return, colored by agent."""
    fig, ax = plt.subplots(figsize=(4.5, 4))

    for agent, style in AGENT_STYLES.items():
        slopes = []
        norms = []
        for task in TASKS:
            drift_path = DIAG_DIR / f"drift_summary_{task}.json"
            if not drift_path.exists():
                continue
            with open(drift_path) as f:
                drift_data = json.load(f)

            agent_df = df[df.agent == agent]
            baseline = agent_df[(agent_df.task == task) & (agent_df.intervention == "none")]
            if baseline.empty:
                continue
            r0 = baseline["mean_return"].values[0]
            if abs(r0) < 1e-8:
                continue

            for intv in INTERVENTIONS:
                for lvl in [1, 2, 3]:
                    key = f"{intv}_L{lvl}"
                    if key not in drift_data:
                        continue
                    slope = drift_data[key]["drift_slope"]
                    row = agent_df[(agent_df.task == task) &
                                   (agent_df.intervention == intv) &
                                   (agent_df.level == lvl)]
                    if not row.empty:
                        slopes.append(slope)
                        norms.append(row["mean_return"].values[0] / r0)

        slopes = np.array(slopes)
        norms = np.array(norms)

        ax.scatter(slopes, norms, s=25, alpha=0.6, color=style["color"],
                   edgecolors="k", linewidth=0.3, label=style["label"],
                   marker=style["marker"])

        if len(slopes) >= 3:
            rho, p = stats.spearmanr(slopes, norms)
            print(f"  {style['label']}: Spearman rho={rho:.3f}, p={p:.4f}")

    ax.set_xlabel("Drift Slope", fontsize=10)
    ax.set_ylabel("Normalized Return (RAUC)", fontsize=10)
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.2)

    plt.tight_layout()
    out = FIG_DIR / "correlation_scatter.pdf"
    fig.savefig(str(out), bbox_inches="tight", dpi=150)
    plt.close(fig)
    print(f"  -> {out}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--eval_dir", type=Path, default=_DEFAULT_EVAL_DIR,
                        help="Directory containing eval_*_all.csv files (default: results/eval).")
    parser.add_argument("--fig_dir", type=Path, default=_DEFAULT_FIG_DIR,
                        help="Output directory for figures (default: results/figures).")
    args = parser.parse_args()
    globals()["EVAL_DIR"] = args.eval_dir
    globals()["FIG_DIR"] = args.fig_dir
    globals()["DIAG_DIR"] = args.eval_dir / "diagnostics"
    args.fig_dir.mkdir(parents=True, exist_ok=True)
    print("Loading eval data...")
    df = load_eval_data()
    print(f"  {len(df)} rows, agents: {df['agent'].unique()}")

    print("Figure 1: Severity curves...")
    fig1_severity_curves(df)

    print("Figure 2: Robustness heatmap...")
    fig2_robustness_heatmap(df)

    print("Figure 3: Correlation scatter...")
    fig3_correlation_scatter(df)

    print("Done!")
