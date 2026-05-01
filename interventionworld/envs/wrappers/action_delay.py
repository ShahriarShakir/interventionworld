"""Action delay intervention wrapper.

Applies at: STEP TIME
Inserts a FIFO queue between agent actions and environment, introducing
temporal lag in action execution.
"""

from __future__ import annotations

from collections import deque
from typing import Any

import numpy as np

from interventionworld.envs.wrappers.base import InterventionWrapper
from interventionworld.utils.metadata import InterventionMetadata


class ActionDelayWrapper(InterventionWrapper):
    """Delay actions by inserting a FIFO queue.

    The action queue is initialized with zeros at reset. At each step,
    the agent's action is enqueued and the oldest action in the queue
    is dequeued and applied to the environment.

    Queue semantics:
        - Queue length = delay_steps + 1 (including current action slot)
        - Initial fill: zeros of action shape
        - At step t: enqueue a_t, dequeue a_{t-delay_steps}, apply dequeued

    Severity levels:
        L0: delay_steps=0 (no delay)
        L1: delay_steps=1
        L2: delay_steps=3
        L3: delay_steps=5
    """

    def __init__(self, env: Any, level: int, episode_seed: int = 0) -> None:
        super().__init__(env, "action_delay", "dynamics", level, episode_seed)
        self._delay_steps = self._params["delay_steps"]
        self._action_queue: deque[np.ndarray] = deque()

    def get_intervention_metadata(self) -> InterventionMetadata:
        return InterventionMetadata(
            name="action_delay",
            type="dynamics",
            level=self._level,
            params={"delay_steps": self._delay_steps},
            apply_time="step",
        )

    def reset(self) -> Any:
        time_step = self._env.reset()
        if self._delay_steps > 0:
            # Initialize queue with zero actions
            action_spec = self._env.action_spec()
            zero_action = np.zeros(action_spec.shape, dtype=np.float64)
            self._action_queue = deque(
                [zero_action.copy() for _ in range(self._delay_steps)],
                maxlen=self._delay_steps + 1,
            )
        return time_step

    def step(self, action: np.ndarray) -> Any:
        if self._delay_steps == 0:
            return self._env.step(action)

        # Enqueue current action, dequeue delayed action
        self._action_queue.append(action.copy())
        delayed_action = self._action_queue.popleft()
        return self._env.step(delayed_action)
