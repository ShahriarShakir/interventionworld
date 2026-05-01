"""Tests for configuration loading and metadata."""

import tempfile
from pathlib import Path

import pytest
import yaml

from interventionworld.utils.config import (
    DatasetConfig,
    InterventionConfig,
    TaskConfig,
    TrainingConfig,
    load_config,
)
from interventionworld.utils.metadata import EpisodeMetadata, InterventionMetadata
from interventionworld.utils.seeding import episode_seed_from_config, make_episode_rng


class TestInterventionConfig:
    def test_valid_config(self):
        ic = InterventionConfig(name="friction_scale", type="dynamics", level=2)
        assert ic.name == "friction_scale"
        assert ic.level == 2

    def test_invalid_type(self):
        with pytest.raises(AssertionError):
            InterventionConfig(name="test", type="invalid", level=1)

    def test_invalid_level(self):
        with pytest.raises(AssertionError):
            InterventionConfig(name="test", type="dynamics", level=5)


class TestTaskConfig:
    def test_full_name(self):
        tc = TaskConfig(domain="cheetah", task="run")
        assert tc.full_name == "cheetah_run"


class TestLoadConfig:
    def test_load_yaml(self, tmp_path):
        config = {"task": "cheetah_run", "seed": 42}
        path = tmp_path / "test.yaml"
        with open(path, "w") as f:
            yaml.dump(config, f)

        loaded = load_config(str(path))
        assert loaded["task"] == "cheetah_run"
        assert loaded["seed"] == 42

    def test_missing_file(self):
        with pytest.raises(FileNotFoundError):
            load_config("/nonexistent/path.yaml")


class TestEpisodeMetadata:
    def test_to_manifest_row(self):
        meta = EpisodeMetadata(
            episode_id="test_ep_001",
            task="cheetah_run",
            policy="random",
            seed=42,
            episode_length=200,
            return_sum=150.5,
            interventions=[
                InterventionMetadata(name="friction_scale", type="dynamics", level=2)
            ],
        )
        row = meta.to_manifest_row()
        assert row["episode_id"] == "test_ep_001"
        assert row["intervention_name"] == "friction_scale"
        assert row["level"] == 2

    def test_no_intervention(self):
        meta = EpisodeMetadata(
            episode_id="clean_001",
            task="walker_walk",
            policy="medium",
            seed=42,
            episode_length=200,
        )
        assert meta.intervention_name == "none"
        assert meta.intervention_level == 0


class TestSeeding:
    def test_deterministic_seed(self):
        s1 = episode_seed_from_config(42, 0, 1, 2, 0)
        s2 = episode_seed_from_config(42, 0, 1, 2, 0)
        assert s1 == s2

    def test_different_configs_different_seeds(self):
        s1 = episode_seed_from_config(42, 0, 1, 1, 0)
        s2 = episode_seed_from_config(42, 0, 1, 2, 0)
        assert s1 != s2

    def test_make_episode_rng(self):
        rng = make_episode_rng("cheetah_run", 42)
        val1 = rng.random()
        rng2 = make_episode_rng("cheetah_run", 42)
        val2 = rng2.random()
        assert val1 == val2
