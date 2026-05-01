"""World model drift metrics for InterventionWorld.

Measures how world model predictions degrade under interventions:
- Drift Slope: rate of latent prediction error growth over imagination horizon
- Pixel MSE Curve: reconstruction error over imagination steps
- Feature Deviation: L2 distance between imagined and observed features
"""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import numpy as np
from loguru import logger
from scipy import stats


def compute_drift_slope(
    latent_distances: np.ndarray,
    horizon_steps: Optional[np.ndarray] = None,
) -> Dict[str, float]:
    """Compute drift slope via linear regression on latent distances.

    Drift Slope is defined as the slope of a linear fit to the
    latent L2 distance curve over the imagination horizon.

    Args:
        latent_distances: [H] array of latent L2 distances per step.
        horizon_steps: [H] array of step indices. Default: 0..H-1.

    Returns:
        Dict with slope, intercept, r_squared, p_value.
    """
    H = len(latent_distances)
    if H < 2:
        return {"slope": 0.0, "intercept": 0.0, "r_squared": 0.0, "p_value": 1.0}

    if horizon_steps is None:
        horizon_steps = np.arange(H, dtype=np.float64)

    result = stats.linregress(horizon_steps, latent_distances)
    return {
        "slope": float(result.slope),
        "intercept": float(result.intercept),
        "r_squared": float(result.rvalue ** 2),
        "p_value": float(result.pvalue),
    }


def compute_pixel_mse_curve(
    imagined_obs: np.ndarray,
    ground_truth_obs: np.ndarray,
) -> np.ndarray:
    """Compute per-step pixel MSE between imagined and ground truth.

    Args:
        imagined_obs: [H, h, w, 3] uint8.
        ground_truth_obs: [H, h, w, 3] uint8.

    Returns:
        [H] array of MSE values.
    """
    diff = imagined_obs.astype(np.float32) - ground_truth_obs.astype(np.float32)
    return np.mean(diff ** 2, axis=(1, 2, 3))


def compute_feature_deviation(
    imagined_features: np.ndarray,
    observed_features: np.ndarray,
) -> np.ndarray:
    """Compute per-step L2 distance between imagined and observed features.

    Args:
        imagined_features: [H, F] float32.
        observed_features: [H, F] float32.

    Returns:
        [H] array of L2 distances.
    """
    return np.linalg.norm(imagined_features - observed_features, axis=-1)


def drift_analysis_summary(
    rollout_results: Dict[str, Dict[str, np.ndarray]],
) -> Dict[str, Dict[str, float]]:
    """Summarize drift metrics across interventions.

    Args:
        rollout_results: Dict mapping intervention_key (e.g. 'friction_scale_L2')
            to rollout result dicts containing 'mean_latent_dist' arrays.

    Returns:
        Dict mapping intervention_key to drift summary metrics.
    """
    summary = {}
    for key, data in rollout_results.items():
        if "mean_latent_dist" not in data:
            continue
        latent_dist = data["mean_latent_dist"]
        drift = compute_drift_slope(latent_dist)
        summary[key] = {
            "drift_slope": drift["slope"],
            "drift_r_squared": drift["r_squared"],
            "mean_latent_dist": float(np.mean(latent_dist)),
            "max_latent_dist": float(np.max(latent_dist)),
            "final_latent_dist": float(latent_dist[-1]),
        }
        if "mean_pixel_mse" in data:
            mse = data["mean_pixel_mse"]
            summary[key]["mean_pixel_mse"] = float(np.mean(mse))
            summary[key]["final_pixel_mse"] = float(mse[-1])
            mse_drift = compute_drift_slope(mse)
            summary[key]["pixel_mse_slope"] = mse_drift["slope"]

    return summary


def severity_monotonicity_check(
    drift_summaries: Dict[str, Dict[str, float]],
    intervention_name: str,
) -> Dict[str, bool]:
    """Check if drift metrics increase monotonically with severity.

    Validates Proposition 1 from the paper: for a given intervention type,
    drift slope at L(s) >= drift slope at L(s-1).

    Args:
        drift_summaries: Output of drift_analysis_summary.
        intervention_name: Intervention type to check.

    Returns:
        Dict with monotonicity flags for each metric.
    """
    slopes = []
    for level in [1, 2, 3]:
        key = f"{intervention_name}_L{level}"
        if key in drift_summaries:
            slopes.append(drift_summaries[key].get("drift_slope", 0.0))
        else:
            slopes.append(None)

    if any(s is None for s in slopes):
        return {"monotonic": False, "note": "missing_levels"}

    is_monotonic = all(slopes[i] <= slopes[i + 1] for i in range(len(slopes) - 1))
    return {
        "monotonic": is_monotonic,
        "slopes": slopes,
        "note": "strict" if is_monotonic else "violation_detected",
    }
