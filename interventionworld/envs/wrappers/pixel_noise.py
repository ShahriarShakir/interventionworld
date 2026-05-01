"""Pixel noise intervention wrapper.

Applies at: STEP TIME
Adds Gaussian noise to pixel observations.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from interventionworld.envs.wrappers.base import InterventionWrapper
from interventionworld.utils.metadata import InterventionMetadata
from interventionworld.utils.seeding import make_episode_rng


class PixelNoiseWrapper(InterventionWrapper):
    """Add Gaussian noise to pixel observations.

    At each step, i.i.d. Gaussian noise with mean 0 and standard
    deviation sigma is added to each pixel channel. The result is
    clipped to [0, 255] and cast to uint8.

    Severity levels:
        L0: sigma=0.0 (no noise)
        L1: sigma=10.0
        L2: sigma=20.0
        L3: sigma=40.0
    """

    def __init__(self, env: Any, level: int, episode_seed: int = 0) -> None:
        super().__init__(env, "pixel_noise", "observation", level, episode_seed)
        self._sigma = self._params["sigma"]

    def get_intervention_metadata(self) -> InterventionMetadata:
        return InterventionMetadata(
            name="pixel_noise",
            type="observation",
            level=self._level,
            params={"sigma": self._sigma},
            apply_time="step",
        )

    def reset(self) -> Any:
        self._rng = make_episode_rng(self._episode_seed, "pixel_noise")
        return self._env.reset()

    def render(self, *args: Any, **kwargs: Any) -> np.ndarray:
        """Render and apply pixel noise."""
        pixels = self._env.render(*args, **kwargs)
        if self._sigma <= 0.0:
            return pixels
        return self._apply_noise(pixels)

    def _apply_noise(self, pixels: np.ndarray) -> np.ndarray:
        """Add Gaussian noise to image.

        Args:
            pixels: Image array of shape (H, W, C), uint8.

        Returns:
            Noisy image, clipped to [0, 255], uint8.
        """
        noise = self._rng.normal(0.0, self._sigma, size=pixels.shape)
        noisy = pixels.astype(np.float32) + noise
        return np.clip(noisy, 0, 255).astype(np.uint8)
