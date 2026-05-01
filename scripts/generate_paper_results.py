#!/usr/bin/env python3
"""Generate publication figures and tables from the collected dataset.

This script reads the NPZ dataset files and computes:
1. Mean returns per configuration (Table 2 / dataset stats)
2. Severity curves showing normalized performance degradation
3. Robustness AUC summary heatmap
4. Drift analysis from pixel-space metrics (no world model needed)
5. Correlation analysis between intervention severity and return degradation

No GPU or trained models required - runs entirely from collected episode data.

Usage:
    python scripts/generate_paper_results.py
"""

import csv
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from loguru import logger

# Plotting style
plt.rcParams.update({
    "font.family": "serif",
    "font.size": 9,
    "axes.labelsize": 10,
    "axes.titlesize": 10,
    "xtick.labelsize": 8,
    "ytick.labelsize": 8,
    "legend.fontsize": 7,
    "figure.figsize": (5.5, 4),
    "figure.dpi": 300,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.05,
    "lines.linewidth": 1.2,
    "lines.markersize": 4,
})

INTERVENTION_NAMES = [
    "friction_scale", "mass_scale", "gravity_scale", "action_delay",
    "image_shift", "pixel_noise", "occlusion_patch", "frame_drop",
]
INTERVENTION_SHORT = {
    "friction_scale": "Friction",
    "mass_scale": "Mass",
    "gravity_scale": "Gravity",
    "action_delay": "Delay",
    "image_shift": "Shift",
    "pixel_noise": "Noise",
    "occlusion_patch": "Occlusion",
    "frame_drop": "Frame Drop",
}
DYNAMICS_INTVS = {"friction_scale", "mass_scale", "gravity_scale", "action_delay"}
OBS_INTVS = {"image_shift", "pixel_noise", "occlusion_patch", "frame_drop"}

COLORS = {
    "friction_scale": "#1f77b4",
    "mass_scale": "#ff7f0e",
    "gravity_scale": "#2ca02c",
    "action_delay": "#d62728",
    "image_shift": "#9467bd",
    "pixel_noise": "#8c564b",
    "occlusion_patch": "#e377c2",
    "frame_drop": "#7f7f7f",
}


def load_dataset(data_dir: Path):
    """Load all NPZ files and build a results dictionary.
    
    Returns:
        dict: {config_key: {"returns": array, "obs_shape": tuple, ...}}
    """
    results = {}
    for npz_path in sorted(data_dir.glob("*.npz")):
        key = npz_path.stem
        data = np.load(str(npz_path))
        rewards = data["rewards"]  # [N, T]
        lengths = data["lengths"]  # [N]
        
        # Compute return per episode
        ep_returns = []
        for i in range(len(lengths)):
            T = int(lengths[i])
            ep_returns.append(float(rewards[i, :T].sum()))
        
        # Parse key: task_policy_intervention_Llevel
        parts = key.rsplit("_L", 1)
        if len(parts) == 2:
            prefix, level_str = parts
            level = int(level_str)
        else:
            prefix = key
            level = 0
        
        # Further split prefix: task_policy_intervention
        # E.g., cheetah_run_random_friction_scale -> task=cheetah_run, policy=random, intv=friction_scale
        # This is tricky because task names contain underscores
        # Strategy: known policies are "random", "medium", "strong"
        for policy in ["random", "medium", "strong"]:
            idx = prefix.find(f"_{policy}_")
            if idx != -1:
                task = prefix[:idx]
                intv = prefix[idx + len(f"_{policy}_"):]
                break
        else:
            # Try to extract task_policy (clean case might be task_policy_clean)
            for policy in ["random", "medium", "strong"]:
                if prefix.endswith(f"_{policy}_clean"):
                    task = prefix[:prefix.find(f"_{policy}_clean")]
                    intv = "clean"
                    break
            else:
                logger.warning(f"Cannot parse key: {key}")
                continue
        
        results[key] = {
            "task": task,
            "policy": policy,
            "intervention": intv,
            "level": level,
            "returns": np.array(ep_returns),
            "mean_return": np.mean(ep_returns),
            "std_return": np.std(ep_returns),
            "n_episodes": len(ep_returns),
        }
        data.close()
    
    return results


def compute_pixel_mse_metric(data_dir: Path, results: dict):
    """Compute pixel-space divergence between clean and intervened observations.
    
    This provides a proxy for 'drift' without needing a trained world model.
    """
    drift_data = {}
    
    tasks = set(r["task"] for r in results.values())
    policies = set(r["policy"] for r in results.values())
    
    for task in tasks:
        for policy in policies:
            # Load clean baseline obs
            clean_key = f"{task}_{policy}_clean_L0"
            if clean_key not in results:
                continue
            clean_npz = data_dir / f"{clean_key}.npz"
            if not clean_npz.exists():
                continue
            
            clean_data = np.load(str(clean_npz))
            clean_obs = clean_data["obs"].astype(np.float32)  # [N, T, H, W, 3]
            mean_clean_px = clean_obs.mean()
            
            for intv in INTERVENTION_NAMES:
                for level in [1, 2, 3]:
                    key = f"{task}_{policy}_{intv}_L{level}"
                    npz_path = data_dir / f"{key}.npz"
                    if not npz_path.exists():
                        continue
                    
                    intv_data = np.load(str(npz_path))
                    intv_obs = intv_data["obs"].astype(np.float32)
                    
                    # Compute MSE between clean and intervened observations at each timestep
                    # Average across episodes, then report per-timestep curve
                    N = min(clean_obs.shape[0], intv_obs.shape[0])
                    T = min(clean_obs.shape[1], intv_obs.shape[1])
                    
                    mse_per_t = []
                    for t in range(T):
                        mse = np.mean((clean_obs[:N, t] - intv_obs[:N, t]) ** 2)
                        mse_per_t.append(float(mse))
                    
                    drift_key = f"{task}_{policy}_{intv}_L{level}"
                    drift_data[drift_key] = {
                        "task": task,
                        "policy": policy,
                        "intervention": intv,
                        "level": level,
                        "mse_curve": mse_per_t,
                        "mean_mse": float(np.mean(mse_per_t)),
                        "slope": float(np.polyfit(np.arange(len(mse_per_t)), mse_per_t, 1)[0]),
                    }
                    intv_data.close()
            
            clean_data.close()
    
    return drift_data


def plot_severity_curves(results: dict, fig_dir: Path):
    """Plot normalized return vs severity level for each intervention type."""
    tasks = sorted(set(r["task"] for r in results.values()))
    policies = sorted(set(r["policy"] for r in results.values()))
    
    for policy in policies:
        for task in tasks:
            # Get clean return
            clean_key = f"{task}_{policy}_clean_L0"
            if clean_key not in results:
                continue
            clean_return = results[clean_key]["mean_return"]
            if abs(clean_return) < 1e-8:
                clean_return = 1e-8  # avoid division by zero
            
            fig, axes = plt.subplots(1, 2, figsize=(5.5, 2.5))
            
            # Dynamics interventions
            ax = axes[0]
            for intv in ["friction_scale", "mass_scale", "gravity_scale", "action_delay"]:
                levels = [0, 1, 2, 3]
                norm_returns = [1.0]  # L0 = 1.0
                stds = [0.0]
                for lv in [1, 2, 3]:
                    key = f"{task}_{policy}_{intv}_L{lv}"
                    if key in results:
                        norm_returns.append(results[key]["mean_return"] / clean_return)
                        stds.append(results[key]["std_return"] / abs(clean_return))
                    else:
                        norm_returns.append(np.nan)
                        stds.append(np.nan)
                
                ax.errorbar(levels, norm_returns, yerr=stds,
                           label=INTERVENTION_SHORT[intv],
                           color=COLORS[intv], marker="o", capsize=2)
            
            ax.set_xlabel("Severity Level")
            ax.set_ylabel("Normalized Return")
            ax.set_title(f"Dynamics ({task})")
            ax.set_xticks([0, 1, 2, 3])
            ax.set_ylim(-0.1, 1.5)
            ax.axhline(1.0, color="gray", linestyle="--", alpha=0.5)
            ax.legend(loc="lower left", fontsize=6)
            
            # Observation interventions
            ax = axes[1]
            for intv in ["image_shift", "pixel_noise", "occlusion_patch", "frame_drop"]:
                levels = [0, 1, 2, 3]
                norm_returns = [1.0]
                stds = [0.0]
                for lv in [1, 2, 3]:
                    key = f"{task}_{policy}_{intv}_L{lv}"
                    if key in results:
                        norm_returns.append(results[key]["mean_return"] / clean_return)
                        stds.append(results[key]["std_return"] / abs(clean_return))
                    else:
                        norm_returns.append(np.nan)
                        stds.append(np.nan)
                
                ax.errorbar(levels, norm_returns, yerr=stds,
                           label=INTERVENTION_SHORT[intv],
                           color=COLORS[intv], marker="s", capsize=2)
            
            ax.set_xlabel("Severity Level")
            ax.set_title(f"Observation ({task})")
            ax.set_xticks([0, 1, 2, 3])
            ax.set_ylim(-0.1, 1.5)
            ax.axhline(1.0, color="gray", linestyle="--", alpha=0.5)
            ax.legend(loc="lower left", fontsize=6)
            
            plt.tight_layout()
            save_path = fig_dir / f"severity_curves_{task}_{policy}.pdf"
            plt.savefig(str(save_path))
            plt.close()
            logger.info(f"  Saved {save_path.name}")


def plot_combined_severity_curves(results: dict, fig_dir: Path):
    """Generate the main paper figure: severity curves for 2 tasks side by side."""
    tasks = sorted(set(r["task"] for r in results.values()))
    priority_tasks = [t for t in ["cheetah_run", "walker_walk"] if t in tasks]
    if not priority_tasks:
        priority_tasks = tasks[:2]
    
    policy = "random"  # Use random policy for main figure
    
    fig, axes = plt.subplots(len(priority_tasks), 2, figsize=(5.5, 2.2 * len(priority_tasks)))
    if len(priority_tasks) == 1:
        axes = axes.reshape(1, -1)
    
    for row, task in enumerate(priority_tasks):
        clean_key = f"{task}_{policy}_clean_L0"
        if clean_key not in results:
            continue
        clean_return = max(results[clean_key]["mean_return"], 1e-8)
        
        # Dynamics
        ax = axes[row, 0]
        for intv in ["friction_scale", "mass_scale", "gravity_scale", "action_delay"]:
            norms = [1.0]
            for lv in [1, 2, 3]:
                key = f"{task}_{policy}_{intv}_L{lv}"
                if key in results:
                    norms.append(results[key]["mean_return"] / clean_return)
                else:
                    norms.append(np.nan)
            ax.plot([0, 1, 2, 3], norms, label=INTERVENTION_SHORT[intv],
                   color=COLORS[intv], marker="o")
        
        ax.set_ylabel(task.replace("_", " ").title())
        if row == 0:
            ax.set_title("Dynamics Interventions")
        if row == len(priority_tasks) - 1:
            ax.set_xlabel("Severity Level")
        ax.set_xticks([0, 1, 2, 3])
        ax.set_ylim(-0.1, 1.8)
        ax.axhline(1.0, color="gray", linestyle="--", alpha=0.3)
        ax.legend(fontsize=5, ncol=2)
        
        # Observation
        ax = axes[row, 1]
        for intv in ["image_shift", "pixel_noise", "occlusion_patch", "frame_drop"]:
            norms = [1.0]
            for lv in [1, 2, 3]:
                key = f"{task}_{policy}_{intv}_L{lv}"
                if key in results:
                    norms.append(results[key]["mean_return"] / clean_return)
                else:
                    norms.append(np.nan)
            ax.plot([0, 1, 2, 3], norms, label=INTERVENTION_SHORT[intv],
                   color=COLORS[intv], marker="s")
        
        if row == 0:
            ax.set_title("Observation Interventions")
        if row == len(priority_tasks) - 1:
            ax.set_xlabel("Severity Level")
        ax.set_xticks([0, 1, 2, 3])
        ax.set_ylim(-0.1, 1.8)
        ax.axhline(1.0, color="gray", linestyle="--", alpha=0.3)
        ax.legend(fontsize=5, ncol=2)
    
    plt.tight_layout()
    save_path = fig_dir / "severity_curves.pdf"
    plt.savefig(str(save_path))
    plt.close()
    logger.info(f"  Saved main severity curves figure")


def plot_rauc_heatmap(results: dict, fig_dir: Path):
    """Plot Robustness AUC heatmap: tasks x interventions."""
    tasks = sorted(set(r["task"] for r in results.values()))
    policy = "random"
    
    rauc_data = np.full((len(tasks), len(INTERVENTION_NAMES)), np.nan)
    
    for i, task in enumerate(tasks):
        clean_key = f"{task}_{policy}_clean_L0"
        if clean_key not in results:
            continue
        clean_return = max(results[clean_key]["mean_return"], 1e-8)
        
        for j, intv in enumerate(INTERVENTION_NAMES):
            norms = []
            for lv in [1, 2, 3]:
                key = f"{task}_{policy}_{intv}_L{lv}"
                if key in results:
                    norms.append(results[key]["mean_return"] / clean_return)
            if norms:
                rauc_data[i, j] = np.mean(norms)
    
    fig, ax = plt.subplots(figsize=(5.5, 2.5))
    im = ax.imshow(rauc_data, cmap="RdYlGn", vmin=0, vmax=1.5, aspect="auto")
    
    ax.set_xticks(range(len(INTERVENTION_NAMES)))
    ax.set_xticklabels([INTERVENTION_SHORT[n] for n in INTERVENTION_NAMES],
                       rotation=45, ha="right", fontsize=7)
    ax.set_yticks(range(len(tasks)))
    ax.set_yticklabels([t.replace("_", " ") for t in tasks], fontsize=7)
    
    # Annotate cells
    for i in range(len(tasks)):
        for j in range(len(INTERVENTION_NAMES)):
            if not np.isnan(rauc_data[i, j]):
                color = "white" if rauc_data[i, j] < 0.5 else "black"
                ax.text(j, i, f"{rauc_data[i, j]:.2f}", ha="center", va="center",
                       fontsize=6, color=color)
    
    plt.colorbar(im, ax=ax, label="Robustness AUC", shrink=0.8)
    ax.set_title(f"Robustness AUC ({policy.title()} Policy)")
    plt.tight_layout()
    save_path = fig_dir / "robustness_heatmap.pdf"
    plt.savefig(str(save_path))
    plt.close()
    logger.info(f"  Saved RAUC heatmap")


def plot_drift_analysis(drift_data: dict, fig_dir: Path):
    """Plot pixel-space drift curves and drift-return correlation."""
    if not drift_data:
        logger.warning("No drift data available")
        return
    
    # Collect one task/policy for drift curves
    tasks = sorted(set(d["task"] for d in drift_data.values()))
    if not tasks:
        return
    task = tasks[0]
    policy = "random"
    
    # Plot drift curves per intervention
    fig, axes = plt.subplots(2, 4, figsize=(5.5, 3))
    axes_flat = axes.flatten()
    
    for idx, intv in enumerate(INTERVENTION_NAMES):
        ax = axes_flat[idx]
        for level in [1, 2, 3]:
            key = f"{task}_{policy}_{intv}_L{level}"
            if key in drift_data:
                mse_curve = drift_data[key]["mse_curve"]
                alpha = 0.4 + 0.2 * level
                ax.plot(range(len(mse_curve)), mse_curve,
                       color=COLORS[intv], alpha=alpha,
                       label=f"L{level}", linewidth=0.8)
        
        ax.set_title(INTERVENTION_SHORT[intv], fontsize=7)
        if idx >= 4:
            ax.set_xlabel("Step", fontsize=6)
        if idx % 4 == 0:
            ax.set_ylabel("Pixel MSE", fontsize=6)
        ax.tick_params(labelsize=5)
        ax.legend(fontsize=4, loc="upper left")
    
    plt.suptitle(f"Observation Drift ({task}, {policy})", fontsize=9)
    plt.tight_layout()
    save_path = fig_dir / "drift_curves.pdf"
    plt.savefig(str(save_path))
    plt.close()
    logger.info(f"  Saved drift curves")


def plot_correlation(results: dict, drift_data: dict, fig_dir: Path):
    """Scatter plot: drift slope vs relative return drop."""
    if not drift_data:
        return
    
    slopes = []
    drops = []
    intv_types = []
    
    for key, d in drift_data.items():
        task = d["task"]
        policy = d["policy"]
        intv = d["intervention"]
        level = d["level"]
        
        clean_key = f"{task}_{policy}_clean_L0"
        if clean_key not in results:
            continue
        clean_return = max(results[clean_key]["mean_return"], 1e-8)
        
        intv_key = f"{task}_{policy}_{intv}_L{level}"
        if intv_key not in results:
            continue
        
        rel_drop = 1.0 - results[intv_key]["mean_return"] / clean_return
        slope = d["slope"]
        
        slopes.append(slope)
        drops.append(rel_drop)
        intv_types.append("dynamics" if intv in DYNAMICS_INTVS else "observation")
    
    if not slopes:
        return
    
    slopes = np.array(slopes)
    drops = np.array(drops)
    
    from scipy import stats
    rho, p_value = stats.spearmanr(slopes, drops)
    
    fig, ax = plt.subplots(figsize=(3.5, 3))
    
    dyn_mask = np.array([t == "dynamics" for t in intv_types])
    obs_mask = ~dyn_mask
    
    ax.scatter(slopes[dyn_mask], drops[dyn_mask], c="#2ca02c", alpha=0.6,
              s=20, label="Dynamics", edgecolors="none")
    ax.scatter(slopes[obs_mask], drops[obs_mask], c="#9467bd", alpha=0.6,
              s=20, label="Observation", edgecolors="none")
    
    # Fit line
    z = np.polyfit(slopes, drops, 1)
    x_line = np.linspace(slopes.min(), slopes.max(), 100)
    ax.plot(x_line, np.polyval(z, x_line), "k--", alpha=0.5, linewidth=0.8)
    
    ax.set_xlabel("Pixel Drift Slope")
    ax.set_ylabel("Relative Performance Drop")
    ax.set_title(f"Drift-Robustness Correlation ($\\rho$ = {rho:.2f}, p = {p_value:.3f})")
    ax.legend(fontsize=7)
    plt.tight_layout()
    save_path = fig_dir / "correlation_scatter.pdf"
    plt.savefig(str(save_path))
    plt.close()
    logger.info(f"  Saved correlation scatter (rho={rho:.3f}, p={p_value:.4f})")
    
    return {"spearman_rho": float(rho), "p_value": float(p_value)}


def generate_latex_table(results: dict, table_dir: Path):
    """Generate LaTeX table for main results."""
    tasks = sorted(set(r["task"] for r in results.values()))
    policy = "random"
    
    lines = [
        r"\begin{tabular}{lcccccccc|c}",
        r"\toprule",
        r"\textbf{Task} & \textbf{Fric.} & \textbf{Mass} & \textbf{Grav.} & \textbf{Delay} & \textbf{Shift} & \textbf{Noise} & \textbf{Occl.} & \textbf{FDrop} & \textbf{Mean} \\",
        r"\midrule",
    ]
    
    for task in tasks:
        clean_key = f"{task}_{policy}_clean_L0"
        if clean_key not in results:
            continue
        clean_return = max(results[clean_key]["mean_return"], 1e-8)
        
        vals = []
        for intv in INTERVENTION_NAMES:
            norms = []
            for lv in [1, 2, 3]:
                key = f"{task}_{policy}_{intv}_L{lv}"
                if key in results:
                    norms.append(results[key]["mean_return"] / clean_return)
            if norms:
                rauc = np.mean(norms)
                vals.append(f"{rauc:.2f}")
            else:
                vals.append("--")
        
        numeric_vals = [float(v) for v in vals if v != "--"]
        mean_val = f"{np.mean(numeric_vals):.2f}" if numeric_vals else "--"
        
        task_disp = task.replace("_", r"\_")
        line = f"{task_disp} & " + " & ".join(vals) + f" & {mean_val} \\\\"
        lines.append(line)
    
    lines.extend([r"\bottomrule", r"\end{tabular}"])
    
    with open(table_dir / "rauc_table.tex", "w") as f:
        f.write("\n".join(lines))
    logger.info("  Saved RAUC LaTeX table")


def main():
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data_dir", type=Path, default=Path("data/interventionworld"))
    parser.add_argument("--fig_dir", type=Path, default=Path("results/figures"))
    parser.add_argument("--table_dir", type=Path, default=Path("results/tables"))
    args = parser.parse_args()
    data_dir = args.data_dir
    fig_dir = args.fig_dir
    table_dir = args.table_dir
    fig_dir.mkdir(parents=True, exist_ok=True)
    table_dir.mkdir(parents=True, exist_ok=True)
    
    logger.info("=" * 60)
    logger.info("InterventionWorld Results Generator")
    logger.info("=" * 60)
    
    # Load all collected data
    logger.info(f"Loading data from {data_dir}...")
    results = load_dataset(data_dir)
    logger.info(f"Loaded {len(results)} configurations")
    
    if not results:
        logger.error("No data found!")
        return
    
    tasks = sorted(set(r["task"] for r in results.values()))
    policies = sorted(set(r["policy"] for r in results.values()))
    logger.info(f"Tasks: {tasks}")
    logger.info(f"Policies: {policies}")
    
    # Print summary
    for task in tasks:
        for policy in policies:
            clean_key = f"{task}_{policy}_clean_L0"
            if clean_key in results:
                r = results[clean_key]
                logger.info(f"  {clean_key}: {r['mean_return']:.2f} +/- {r['std_return']:.2f}")
    
    # Generate figures
    logger.info("\n--- Generating Severity Curves ---")
    plot_severity_curves(results, fig_dir)
    plot_combined_severity_curves(results, fig_dir)
    
    logger.info("\n--- Generating RAUC Heatmap ---")
    plot_rauc_heatmap(results, fig_dir)
    
    logger.info("\n--- Computing Pixel-Space Drift ---")
    drift_data = compute_pixel_mse_metric(data_dir, results)
    logger.info(f"  Computed drift for {len(drift_data)} configs")
    
    if drift_data:
        logger.info("\n--- Generating Drift Curves ---")
        plot_drift_analysis(drift_data, fig_dir)
        
        logger.info("\n--- Generating Correlation Analysis ---")
        corr_result = plot_correlation(results, drift_data, fig_dir)
        
        if corr_result:
            with open(table_dir / "correlation_results.json", "w") as f:
                json.dump(corr_result, f, indent=2)
    
    logger.info("\n--- Generating LaTeX Tables ---")
    generate_latex_table(results, table_dir)
    
    # Save full results summary
    summary = {}
    for key, r in results.items():
        summary[key] = {
            "task": r["task"],
            "policy": r["policy"],
            "intervention": r["intervention"],
            "level": r["level"],
            "mean_return": r["mean_return"],
            "std_return": r["std_return"],
            "n_episodes": r["n_episodes"],
        }
    
    with open(table_dir / "full_results.json", "w") as f:
        json.dump(summary, f, indent=2)
    
    logger.success(f"\nAll results generated!")
    logger.info(f"Figures: {fig_dir}")
    logger.info(f"Tables: {table_dir}")


if __name__ == "__main__":
    main()
