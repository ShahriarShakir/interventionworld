"""Image shift intervention wrapper.

Applies at: STEP TIME
Translates pixel observations by a random offset with zero-padding.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from dm_control.rl import control

from interventionworld.envs.wrappers.base import InterventionWrapper
from interventionworld.utils.metadata import InterventionMetadata
from interventionworld.utils.seeding import make_episode_rng


class ImageShiftWrapper(InterventionWrapper):
    """Apply random spatial translation to pixel observations.

    At each step, the rendered image is shifted by (dx, dy) pixels
    sampled uniformly from [-max_shift, max_shift]. Empty regions
    are zero-filled (black).

    The shift values are deterministic given the episode seed.

    Severity levels:
        L0: max_shift=0 (no shift)
        L1: max_shift=4 pixels
        L2: max_shift=8 pixels
        L3: max_shift=16 pixels
    """

    def __init__(self, env: Any, level: int, episode_seed: int = 0) -> None:
        super().__init__(env, "image_shift", "observation", level, episode_seed)
        self._max_shift = self._params["max_shift"]
        self._step_count = 0

    def get_intervention_metadata(self) -> InterventionMetadata:
        return InterventionMetadata(
            name="image_shift",
            type="observation",
            level=self._level,
            params={"max_shift": self._max_shift},
            apply_time="step",
        )

    def reset(self) -> Any:
        self._step_count = 0
        self._rng = make_episode_rng(self._episode_seed, "image_shift")
        return self._env.reset()

    def render(self, *args: Any, **kwargs: Any) -> np.ndarray:
        """Render and apply image shift."""
        pixels = self._env.render(*args, **kwargs)
        if self._max_shift == 0:
            return pixels
        return self._apply_shift(pixels)

    def _apply_shift(self, pixels: np.ndarray) -> np.ndarray:
        """Shift the image by random (dx, dy) with zero padding.

        Args:
            pixels: Image array of shape (H, W, C), uint8.

        Returns:
            Shifted image of same shape and dtype.
        """
        h, w = pixels.shape[:2]
        dx = self._rng.integers(-self._max_shift, self._max_shift + 1)
        dy = self._rng.integers(-self._max_shift, self._max_shift + 1)

        shifted = np.zeros_like(pixels)

        # Source and destination slices
        src_y_start = max(0, -dy)
        src_y_end = min(h, h - dy)
        src_x_start = max(0, -dx)
        src_x_end = min(w, w - dx)

        dst_y_start = max(0, dy)
        dst_y_end = min(h, h + dy)
        dst_x_start = max(0, dx)
        dst_x_end = min(w, w + dx)

        shifted[dst_y_start:dst_y_end, dst_x_start:dst_x_end] = (
            pixels[src_y_start:src_y_end, src_x_start:src_x_end]
        )
        return shifted
