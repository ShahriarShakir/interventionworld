"""Episode metadata dataclass for InterventionWorld.

Every episode recorded in the dataset or during evaluation must carry
complete metadata for reproducibility.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Optional, Tuple


@dataclass
class InterventionMetadata:
    """Metadata for a single intervention applied to an episode."""
    name: str
    type: str  # "dynamics" or "observation"
    level: int  # 0, 1, 2, 3
    params: Dict[str, Any] = field(default_factory=dict)
    apply_time: str = ""  # "reset" or "step"

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    def params_json(self) -> str:
        return json.dumps(self.params, sort_keys=True)


@dataclass
class EpisodeMetadata:
    """Complete metadata for one episode.

    This should be sufficient to reproduce the episode exactly.
    """
    episode_id: str
    task: str
    policy: str
    seed: int
    episode_length: int
    return_sum: float = 0.0
    success_flag: bool = False
    obs_shape: Tuple[int, ...] = (200, 64, 64, 3)
    action_dim: int = 0
    interventions: List[InterventionMetadata] = field(default_factory=list)
    zarr_group: str = ""
    file_path: str = ""
    created_at: str = ""

    @property
    def intervention_name(self) -> str:
        """Primary intervention name (first intervention or 'none')."""
        if not self.interventions:
            return "none"
        return self.interventions[0].name

    @property
    def intervention_type(self) -> str:
        """Primary intervention type."""
        if not self.interventions:
            return "none"
        return self.interventions[0].type

    @property
    def intervention_level(self) -> int:
        """Primary intervention level."""
        if not self.interventions:
            return 0
        return self.interventions[0].level

    @property
    def intervention_params_json(self) -> str:
        """JSON string of primary intervention parameters."""
        if not self.interventions:
            return "{}"
        return self.interventions[0].params_json()

    def to_manifest_row(self) -> Dict[str, Any]:
        """Convert to a flat dictionary suitable for CSV manifest."""
        return {
            "episode_id": self.episode_id,
            "task": self.task,
            "policy": self.policy,
            "intervention_type": self.intervention_type,
            "intervention_name": self.intervention_name,
            "level": self.intervention_level,
            "intervention_params_json": self.intervention_params_json,
            "seed": self.seed,
            "episode_len": self.episode_length,
            "return_sum": self.return_sum,
            "success_flag": self.success_flag,
            "obs_shape": str(self.obs_shape),
            "action_dim": self.action_dim,
            "zarr_group": self.zarr_group,
            "file_path": self.file_path,
            "created_at": self.created_at,
        }

    def to_dict(self) -> Dict[str, Any]:
        d = asdict(self)
        d["interventions"] = [i.to_dict() for i in self.interventions]
        return d
