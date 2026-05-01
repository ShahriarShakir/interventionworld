"""Configuration loading and validation for InterventionWorld.

Provides typed dataclasses for all experiment configurations and YAML
loading with validation.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

import yaml


@dataclass
class InterventionConfig:
    """Configuration for a single intervention."""
    name: str
    type: str  # "dynamics" or "observation"
    level: int  # 0, 1, 2, 3
    params: Dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        assert self.type in ("dynamics", "observation", "none"), (
            f"Invalid intervention type: {self.type}"
        )
        assert self.level in (0, 1, 2, 3), (
            f"Invalid severity level: {self.level}"
        )


@dataclass
class TaskConfig:
    """Configuration for a single DMControl task."""
    domain: str
    task: str
    obs_size: int = 64
    action_repeat: int = 2
    episode_length: int = 200  # environment steps (before action repeat)

    @property
    def full_name(self) -> str:
        return f"{self.domain}_{self.task}"


@dataclass
class DatasetConfig:
    """Configuration for dataset generation."""
    output_dir: str
    tasks: List[str]
    policies: List[str] = field(default_factory=lambda: ["random", "medium", "strong"])
    interventions: List[InterventionConfig] = field(default_factory=list)
    episodes_per_config: int = 100
    obs_size: int = 64
    episode_length: int = 200
    base_seed: int = 42
    resume: bool = True
    overwrite: bool = False
    debug_subset: bool = False
    n_workers: int = 1


@dataclass
class TrainingConfig:
    """Configuration for baseline training."""
    task: str
    seed: int = 42
    total_steps: int = 500_000
    eval_every: int = 10_000
    checkpoint_every: int = 50_000
    obs_size: int = 64
    action_repeat: int = 2
    batch_size: int = 256
    lr: float = 1e-4
    output_dir: str = "outputs"
    device: str = "cuda"
    resume: bool = True


@dataclass
class EvalConfig:
    """Configuration for baseline evaluation."""
    tasks: List[str]
    baselines: List[str]
    checkpoint_dir: str
    output_dir: str
    n_eval_episodes: int = 10
    obs_size: int = 64
    seeds: List[int] = field(default_factory=lambda: [42, 43, 44])


@dataclass
class ExperimentMetadata:
    """Metadata for an experiment run."""
    config_hash: str = ""
    git_hash: str = ""
    timestamp: str = ""
    hostname: str = ""

    def compute_config_hash(self, config: Dict[str, Any]) -> str:
        """Compute a deterministic hash of the configuration."""
        config_str = json.dumps(config, sort_keys=True)
        self.config_hash = hashlib.sha256(config_str.encode()).hexdigest()[:12]
        return self.config_hash


def load_config(path: str | Path) -> Dict[str, Any]:
    """Load and validate a YAML configuration file.

    Args:
        path: Path to the YAML config file.

    Returns:
        Parsed configuration dictionary.

    Raises:
        FileNotFoundError: If the config file does not exist.
        ValueError: If the config is invalid.
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Config not found: {path}")

    with open(path, "r") as f:
        config = yaml.safe_load(f)

    if config is None:
        raise ValueError(f"Empty config file: {path}")

    return config


def config_to_dict(config: Any) -> Dict[str, Any]:
    """Convert a dataclass config to a dictionary."""
    if hasattr(config, "__dataclass_fields__"):
        return asdict(config)
    return dict(config)
