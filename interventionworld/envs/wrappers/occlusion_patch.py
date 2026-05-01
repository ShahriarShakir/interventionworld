"""Occlusion patch intervention wrapper.

Applies at: RESET (location sampling) + STEP (patch application)
Overlays a random black rectangular patch on pixel observations.
"""

from __future__ import annotations

from typing import Any, Tuple

import numpy as np

from interventionworld.envs.wrappers.base import InterventionWrapper
from interventionworld.utils.metadata import InterventionMetadata
from interventionworld.utils.seeding import make_episode_rng


class OcclusionPatchWrapper(InterventionWrapper):
    """Overlay a random black patch on pixel observations.

    At reset, a random patch location is sampled (deterministic given
    episode seed). At each step, the patch is applied at the same
    location. The patch is a square of side length patch_size, filled
    with zeros (black).

    Severity levels:
        L0: patch_size=0 (no occlusion)
        L1: patch_size=16 (16x16 pixels)
        L2: patch_size=32 (32x32 pixels)
        L3: patch_size=48 (48x48 pixels)
    """

    def __init__(self, env: Any, level: int, episode_seed: int = 0) -> None:
        super().__init__(env, "occlusion_patch", "observation", level, episode_seed)
        self._patch_size = self._params["patch_size"]
        self._patch_y: int = 0
        self._patch_x: int = 0

    def get_intervention_metadata(self) -> InterventionMetadata:
        return InterventionMetadata(
            name="occlusion_patch",
            type="observation",
            level=self._level,
            params={
                "patch_size": self._patch_size,
                "patch_y": self._patch_y,
                "patch_x": self._patch_x,
            },
            apply_time="reset+step",
        )

    def reset(self) -> Any:
        self._rng = make_episode_rng(self._episode_seed, "occlusion_patch")
        time_step = self._env.reset()
        # Sample patch location. Will be refined once we know image size.
        self._location_sampled = False
        return time_step

    def _sample_location(self, h: int, w: int) -> None:
        """Sample patch location given image dimensions."""
        if self._patch_size <= 0:
            return
        max_y = max(0, h - self._patch_size)
        max_x = max(0, w - self._patch_size)
        self._patch_y = int(self._rng.integers(0, max_y + 1))
        self._patch_x = int(self._rng.integers(0, max_x + 1))
        self._location_sampled = True

    def render(self, *args: Any, **kwargs: Any) -> np.ndarray:
        """Render and apply occlusion patch."""
        pixels = self._env.render(*args, **kwargs)
        if self._patch_size <= 0:
            return pixels
        if not self._location_sampled:
            self._sample_location(pixels.shape[0], pixels.shape[1])
        return self._apply_patch(pixels)

    def _apply_patch(self, pixels: np.ndarray) -> np.ndarray:
        """Apply black patch to image.

        Args:
            pixels: Image array of shape (H, W, C), uint8.

        Returns:
            Occluded image of same shape and dtype.
        """
        result = pixels.copy()
        y1 = self._patch_y
        y2 = min(y1 + self._patch_size, pixels.shape[0])
        x1 = self._patch_x
        x2 = min(x1 + self._patch_size, pixels.shape[1])
        result[y1:y2, x1:x2] = 0
        return result
