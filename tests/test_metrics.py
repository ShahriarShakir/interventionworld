"""Tests for robustness and drift metrics."""

import numpy as np
import pytest

from interventionworld.diagnostics.robustness_metrics import (
    normalized_return,
    relative_drop,
    robustness_auc,
)
from interventionworld.diagnostics.drift_metrics import (
    compute_drift_slope,
    compute_pixel_mse_curve,
    severity_monotonicity_check,
)


class TestNormalizedReturn:
    def test_perfect_robustness(self):
        assert normalized_return(100.0, 100.0) == pytest.approx(1.0, abs=0.01)

    def test_half_performance(self):
        assert normalized_return(50.0, 100.0) == pytest.approx(0.5, abs=0.01)

    def test_zero_clean(self):
        assert normalized_return(50.0, 0.0) == 0.0

    def test_clipping(self):
        result = normalized_return(300.0, 100.0)
        assert result <= 2.0


class TestRelativeDrop:
    def test_no_degradation(self):
        assert relative_drop(100.0, 100.0) == pytest.approx(0.0, abs=0.01)

    def test_half_drop(self):
        assert relative_drop(50.0, 100.0) == pytest.approx(0.5, abs=0.01)

    def test_full_drop(self):
        assert relative_drop(0.0, 100.0) == pytest.approx(1.0, abs=0.01)


class TestRobustnessAUC:
    def test_perfect_robustness(self):
        returns = {1: 100.0, 2: 100.0, 3: 100.0}
        assert robustness_auc(returns, 100.0) == pytest.approx(1.0, abs=0.01)

    def test_linear_degradation(self):
        returns = {1: 75.0, 2: 50.0, 3: 25.0}
        expected = np.mean([0.75, 0.50, 0.25])
        assert robustness_auc(returns, 100.0) == pytest.approx(expected, abs=0.01)


class TestDriftSlope:
    def test_flat_trajectory(self):
        distances = np.ones(50)
        result = compute_drift_slope(distances)
        assert abs(result["slope"]) < 0.01

    def test_increasing_trajectory(self):
        distances = np.linspace(0, 10, 50)
        result = compute_drift_slope(distances)
        assert result["slope"] > 0
        assert result["r_squared"] > 0.99

    def test_short_sequence(self):
        distances = np.array([1.0])
        result = compute_drift_slope(distances)
        assert result["slope"] == 0.0


class TestPixelMSE:
    def test_identical_images(self):
        obs = np.ones((10, 64, 64, 3), dtype=np.uint8) * 128
        mse = compute_pixel_mse_curve(obs, obs)
        assert np.all(mse == 0)

    def test_different_images(self):
        obs1 = np.zeros((10, 64, 64, 3), dtype=np.uint8)
        obs2 = np.ones((10, 64, 64, 3), dtype=np.uint8) * 255
        mse = compute_pixel_mse_curve(obs1, obs2)
        assert np.all(mse > 0)
        assert mse.shape == (10,)


class TestMonotonicity:
    def test_monotonic(self):
        summaries = {
            "test_L1": {"drift_slope": 0.1},
            "test_L2": {"drift_slope": 0.3},
            "test_L3": {"drift_slope": 0.5},
        }
        result = severity_monotonicity_check(summaries, "test")
        assert result["monotonic"] is True

    def test_non_monotonic(self):
        summaries = {
            "test_L1": {"drift_slope": 0.5},
            "test_L2": {"drift_slope": 0.1},
            "test_L3": {"drift_slope": 0.3},
        }
        result = severity_monotonicity_check(summaries, "test")
        assert result["monotonic"] is False
