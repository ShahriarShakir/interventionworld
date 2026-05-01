"""Correlation analysis between world model quality and agent robustness.

Tests the key hypothesis of InterventionWorld: world model prediction
quality under intervention is predictive of agent performance degradation.
"""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from loguru import logger
from scipy import stats


def compute_drift_robustness_correlation(
    drift_df: pd.DataFrame,
    robustness_df: pd.DataFrame,
) -> Dict[str, float]:
    """Compute correlation between drift slope and robustness degradation.

    This is the central diagnostic of InterventionWorld (Proposition 2):
    higher drift slope should correlate with lower normalized return.

    Args:
        drift_df: DataFrame with columns [intervention, level, drift_slope].
        robustness_df: DataFrame with columns [intervention, level, normalized_return].

    Returns:
        Dict with pearson_r, spearman_rho, p_value_pearson, p_value_spearman.
    """
    # Merge on intervention + level
    merged = pd.merge(
        drift_df, robustness_df,
        on=["intervention", "level"],
        how="inner",
        suffixes=("_drift", "_robust"),
    )

    if len(merged) < 3:
        logger.warning(f"Insufficient data for correlation: {len(merged)} points")
        return {
            "pearson_r": 0.0,
            "spearman_rho": 0.0,
            "p_value_pearson": 1.0,
            "p_value_spearman": 1.0,
            "n_points": len(merged),
        }

    x = merged["drift_slope"].values
    y = merged["normalized_return"].values

    pearson_r, p_pearson = stats.pearsonr(x, y)
    spearman_rho, p_spearman = stats.spearmanr(x, y)

    return {
        "pearson_r": float(pearson_r),
        "spearman_rho": float(spearman_rho),
        "p_value_pearson": float(p_pearson),
        "p_value_spearman": float(p_spearman),
        "n_points": len(merged),
    }


def per_intervention_correlation(
    eval_results: pd.DataFrame,
    drift_results: Dict[str, Dict[str, float]],
) -> pd.DataFrame:
    """Compute drift-robustness correlation per intervention type.

    Args:
        eval_results: Full evaluation DataFrame from eval_runner.
        drift_results: Dict from drift_analysis_summary.

    Returns:
        DataFrame with per-intervention correlation statistics.
    """
    # Build drift DataFrame
    drift_rows = []
    for key, metrics in drift_results.items():
        parts = key.rsplit("_L", 1)
        if len(parts) == 2:
            intv_name = parts[0]
            level = int(parts[1])
            drift_rows.append({
                "intervention": intv_name,
                "level": level,
                "drift_slope": metrics.get("drift_slope", 0.0),
                "mean_latent_dist": metrics.get("mean_latent_dist", 0.0),
            })
    drift_df = pd.DataFrame(drift_rows)

    if drift_df.empty:
        return pd.DataFrame()

    # Build robustness DataFrame
    robustness_rows = []
    for _, row in eval_results.iterrows():
        if row["intervention"] == "none":
            continue
        robustness_rows.append({
            "intervention": row["intervention"],
            "level": int(row["level"]),
            "normalized_return": float(row.get("normalized_return", row.get("mean_return", 0))),
        })
    robustness_df = pd.DataFrame(robustness_rows)

    if robustness_df.empty:
        return pd.DataFrame()

    # Compute per-intervention correlation
    rows = []
    for intv in drift_df["intervention"].unique():
        d = drift_df[drift_df["intervention"] == intv]
        r = robustness_df[robustness_df["intervention"] == intv]

        if len(d) < 2 or len(r) < 2:
            continue

        corr = compute_drift_robustness_correlation(d, r)
        corr["intervention"] = intv
        rows.append(corr)

    return pd.DataFrame(rows)


def overall_correlation_summary(
    per_intv_df: pd.DataFrame,
) -> Dict[str, float]:
    """Summarize correlation results across all interventions.

    Args:
        per_intv_df: Output of per_intervention_correlation.

    Returns:
        Dict with mean correlation, fraction significant, etc.
    """
    if per_intv_df.empty:
        return {}

    return {
        "mean_pearson_r": float(per_intv_df["pearson_r"].mean()),
        "mean_spearman_rho": float(per_intv_df["spearman_rho"].mean()),
        "frac_significant_005": float((per_intv_df["p_value_spearman"] < 0.05).mean()),
        "n_interventions": len(per_intv_df),
    }
