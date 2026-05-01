"""Robustness metrics for InterventionWorld.

Defines the core evaluation metrics from the paper:
- Normalized Return: R_norm(a, tau, s) = R(a, tau, s) / R(a, tau_0, 0)
- Robustness AUC: area under the severity-performance curve
- Relative Drop: fractional performance loss at each severity level
"""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from loguru import logger


def normalized_return(
    return_intervened: float,
    return_clean: float,
    epsilon: float = 1e-8,
) -> float:
    """Compute normalized return: R_intervened / R_clean.

    Clipped to [0, 2] to handle negative rewards gracefully.

    Args:
        return_intervened: Mean return under intervention.
        return_clean: Mean return under clean (L0) conditions.
        epsilon: Small constant to avoid division by zero.

    Returns:
        Normalized return in [0, 2].
    """
    if abs(return_clean) < epsilon:
        return 0.0
    ratio = return_intervened / (return_clean + epsilon)
    return float(np.clip(ratio, 0.0, 2.0))


def robustness_auc(
    returns_by_level: Dict[int, float],
    return_clean: float,
) -> float:
    """Compute Robustness AUC.

    Definition (from paper):
        R-AUC = (1/S) * sum_{s=1}^{S} normalized_return(level=s)

    where S = 3 (number of severity levels).

    Higher R-AUC indicates greater robustness.

    Args:
        returns_by_level: Dict mapping severity level -> mean return.
            Must contain keys 1, 2, 3.
        return_clean: Mean return at level 0 (clean).

    Returns:
        R-AUC score in [0, 2].
    """
    levels = sorted(returns_by_level.keys())
    if not levels:
        return 1.0

    norm_returns = []
    for level in levels:
        nr = normalized_return(returns_by_level[level], return_clean)
        norm_returns.append(nr)

    return float(np.mean(norm_returns))


def relative_drop(
    return_intervened: float,
    return_clean: float,
    epsilon: float = 1e-8,
) -> float:
    """Compute relative performance drop.

    drop = (R_clean - R_intervened) / R_clean

    Positive values indicate degradation, negative indicates improvement.

    Args:
        return_intervened: Mean return under intervention.
        return_clean: Mean return under clean conditions.
        epsilon: Small constant for numerical stability.

    Returns:
        Relative drop as a fraction.
    """
    if abs(return_clean) < epsilon:
        return 0.0
    return float((return_clean - return_intervened) / (abs(return_clean) + epsilon))


def compute_robustness_profile(
    eval_df: pd.DataFrame,
    agent_name: str,
    task_name: str,
) -> pd.DataFrame:
    """Compute full robustness profile for one (agent, task) pair.

    Takes evaluation results and computes normalized returns, R-AUC,
    and relative drops for every intervention type.

    Args:
        eval_df: DataFrame with columns [agent, task, intervention, level, mean_return].
        agent_name: Agent to analyze.
        task_name: Task to analyze.

    Returns:
        DataFrame with columns [intervention, level, mean_return,
        normalized_return, relative_drop, robustness_auc].
    """
    mask = (eval_df["agent"] == agent_name) & (eval_df["task"] == task_name)
    df = eval_df[mask].copy()

    # Get clean return
    clean_mask = (df["intervention"] == "none") & (df["level"] == 0)
    clean_rows = df[clean_mask]
    if clean_rows.empty:
        logger.warning(f"No clean baseline for {agent_name}/{task_name}")
        return pd.DataFrame()
    return_clean = clean_rows["mean_return"].values[0]

    rows = []
    interventions = df[df["intervention"] != "none"]["intervention"].unique()

    for intv in interventions:
        intv_df = df[df["intervention"] == intv]
        returns_by_level = {}

        for _, row in intv_df.iterrows():
            level = int(row["level"])
            mr = float(row["mean_return"])
            returns_by_level[level] = mr

            rows.append({
                "intervention": intv,
                "level": level,
                "mean_return": mr,
                "normalized_return": normalized_return(mr, return_clean),
                "relative_drop": relative_drop(mr, return_clean),
            })

        # Compute R-AUC for this intervention
        rauc = robustness_auc(returns_by_level, return_clean)
        for r in rows:
            if r["intervention"] == intv:
                r["robustness_auc"] = rauc

    result = pd.DataFrame(rows)
    result["agent"] = agent_name
    result["task"] = task_name
    result["return_clean"] = return_clean
    return result


def aggregate_robustness_summary(
    profiles: List[pd.DataFrame],
) -> pd.DataFrame:
    """Aggregate robustness profiles across tasks.

    Args:
        profiles: List of per-task robustness profile DataFrames.

    Returns:
        Summary DataFrame with mean R-AUC per (agent, intervention).
    """
    if not profiles:
        return pd.DataFrame()

    combined = pd.concat(profiles, ignore_index=True)

    summary = combined.groupby(["agent", "intervention"]).agg(
        mean_rauc=("robustness_auc", "mean"),
        std_rauc=("robustness_auc", "std"),
        mean_drop_L1=("relative_drop", lambda x: x[combined.loc[x.index, "level"] == 1].mean()),
        mean_drop_L2=("relative_drop", lambda x: x[combined.loc[x.index, "level"] == 2].mean()),
        mean_drop_L3=("relative_drop", lambda x: x[combined.loc[x.index, "level"] == 3].mean()),
    ).reset_index()

    return summary
