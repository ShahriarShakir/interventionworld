"""Task registry for InterventionWorld DMControl tasks.

Defines the 6 canonical tasks with their domain, task name, observation
specifications, and action dimensions.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict


@dataclass(frozen=True)
class TaskSpec:
    """Specification of a DMControl task."""
    domain: str
    task: str
    action_dim: int
    episode_length: int = 200  # env steps before action repeat
    description: str = ""

    @property
    def full_name(self) -> str:
        return f"{self.domain}_{self.task}"


# Canonical task suite: 6 tasks spanning locomotion and control
TASK_REGISTRY: Dict[str, TaskSpec] = {
    "cheetah_run": TaskSpec(
        domain="cheetah",
        task="run",
        action_dim=6,
        description="Half-cheetah running at maximum speed.",
    ),
    "walker_walk": TaskSpec(
        domain="walker",
        task="walk",
        action_dim=6,
        description="Planar walker locomotion at target speed.",
    ),
    "hopper_hop": TaskSpec(
        domain="hopper",
        task="hop",
        action_dim=4,
        description="One-legged hopper forward hopping.",
    ),
    "finger_spin": TaskSpec(
        domain="finger",
        task="spin",
        action_dim=2,
        description="Finger spinning a hinged body continuously.",
    ),
    "cartpole_swingup": TaskSpec(
        domain="cartpole",
        task="swingup",
        action_dim=1,
        description="Cart-pole swing-up from hanging position.",
    ),
    "reacher_easy": TaskSpec(
        domain="reacher",
        task="easy",
        action_dim=2,
        description="2D reacher reaching a random target.",
    ),
}


def get_task_spec(task_name: str) -> TaskSpec:
    """Retrieve a task specification by name.

    Args:
        task_name: Full task name (e.g. 'cheetah_run').

    Returns:
        The corresponding TaskSpec.

    Raises:
        KeyError: If task_name is not in the registry.
    """
    if task_name not in TASK_REGISTRY:
        available = ", ".join(sorted(TASK_REGISTRY.keys()))
        raise KeyError(
            f"Unknown task: '{task_name}'. Available: {available}"
        )
    return TASK_REGISTRY[task_name]


def list_tasks() -> list[str]:
    """Return sorted list of all registered task names."""
    return sorted(TASK_REGISTRY.keys())
