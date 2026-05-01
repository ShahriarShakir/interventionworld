"""InterventionWorld: A benchmark for embodied planning under interventions."""

__version__ = "0.1.0"
__author__ = "Anonymous"

from interventionworld.envs.dmcontrol_factory import create_env
from interventionworld.envs.task_registry import TASK_REGISTRY

__all__ = ["create_env", "TASK_REGISTRY", "__version__"]
