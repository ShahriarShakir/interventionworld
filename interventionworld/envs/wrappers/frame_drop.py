"""Frame drop intervention wrapper.

Applies at: STEP TIME
With probability p, repeats the previous frame instead of showing
the current observation.
"""

from __future__ import annotations

from typing import Any, Optional

import numpy as np

from interventionworld.envs.wrappers.base import InterventionWrapper
from interventionworld.utils.metadata import InterventionMetadata
from interventionworld.utils.seeding import make_episode_rng


class FrameDropWrapper(InterventionWrapper):
    """Drop frames with probability p, repeating the previous frame.

    At each step, with probability drop_prob, the observation returned
    is the previous frame instead of the current one. This simulates
    frame drops in a visual pipeline.

    Severity levels:
        L0: drop_prob=0.0 (no drops)
        L1: drop_prob=0.1 (10% frames dropped)
        L2: drop_prob=0.3 (30% frames dropped)
        L3: drop_prob=0.5 (50% frames dropped)
    """

    def __init__(self, env: Any, level: int, episode_seed: int = 0) -> None:
        super().__init__(env, "frame_drop", "observation", level, episode_seed)
        self._drop_prob = self._params["drop_prob"]
        self._last_frame: Optional[np.ndarray] = None

    def get_intervention_metadata(self) -> InterventionMetadata:
        return InterventionMetadata(
            name="frame_drop",
            type="observation",
            level=self._level,
            params={"drop_prob": self._drop_prob},
            apply_time="step",
        )

    def reset(self) -> Any:
        self._rng = make_episode_rng(self._episode_seed, "frame_drop")
        self._last_frame = None
        return self._env.reset()

    def render(self, *args: Any, **kwargs: Any) -> np.ndarray:
        """Render and potentially drop frame."""
        current_frame = self._env.render(*args, **kwargs)

        if self._drop_prob <= 0.0 or self._last_frame is None:
            self._last_frame = current_frame.copy()
            return current_frame

        if self._rng.random() < self._drop_prob:
            # Drop: return previous frame
            return self._last_frame.copy()
        else:
            # Keep: return current frame and store it
            self._last_frame = current_frame.copy()
            return current_frame
