"""Data collection policies for InterventionWorld.

Three policy levels for diverse offline datasets:
- RandomPolicy: uniform random actions (low quality)
- MediumPolicy: smoothed random actions (medium quality)
- StrongPolicy: pre-trained DrQ-v2 checkpoint (high quality)
"""

from __future__ import annotations

import datetime
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from loguru import logger

from interventionworld.dataset.episode_writer import EpisodeWriter
from interventionworld.dataset.manifest import ManifestManager
from interventionworld.envs.dmcontrol_factory import create_env
from interventionworld.envs.task_registry import get_task_spec
from interventionworld.utils.metadata import EpisodeMetadata, InterventionMetadata
from interventionworld.utils.seeding import make_episode_rng


class RandomPolicy:
    """Uniform random policy."""

    def __init__(self, action_spec: Any, rng: np.random.RandomState) -> None:
        self._action_spec = action_spec
        self._rng = rng

    def act(self, obs: np.ndarray) -> np.ndarray:
        lo = self._action_spec.minimum
        hi = self._action_spec.maximum
        return self._rng.uniform(lo, hi, size=lo.shape).astype(np.float32)


class MediumPolicy:
    """Smoothed random policy (exponential moving average of random actions).

    Produces temporally correlated actions that are more realistic than
    uniform random but do not require a trained agent.
    """

    def __init__(
        self,
        action_spec: Any,
        rng: np.random.RandomState,
        smoothing: float = 0.8,
    ) -> None:
        self._action_spec = action_spec
        self._rng = rng
        self._smoothing = smoothing
        self._prev_action: Optional[np.ndarray] = None

    def act(self, obs: np.ndarray) -> np.ndarray:
        lo = self._action_spec.minimum
        hi = self._action_spec.maximum
        noise = self._rng.uniform(lo, hi, size=lo.shape).astype(np.float32)
        if self._prev_action is None:
            action = noise
        else:
            action = self._smoothing * self._prev_action + (1.0 - self._smoothing) * noise
        action = np.clip(action, lo, hi)
        self._prev_action = action.copy()
        return action

    def reset(self) -> None:
        self._prev_action = None


class StrongPolicy:
    """Policy loaded from a trained DrQ-v2 checkpoint.

    Falls back to MediumPolicy if no checkpoint is available.
    """

    def __init__(
        self,
        action_spec: Any,
        rng: np.random.RandomState,
        checkpoint_path: Optional[str] = None,
    ) -> None:
        self._action_spec = action_spec
        self._rng = rng
        self._agent = None
        self._fallback = MediumPolicy(action_spec, rng, smoothing=0.9)

        if checkpoint_path is not None and Path(checkpoint_path).exists():
            try:
                import torch
                self._agent = torch.load(checkpoint_path, map_location="cpu")
                logger.info(f"Loaded strong policy from {checkpoint_path}")
            except Exception as e:
                logger.warning(f"Failed to load checkpoint: {e}. Using fallback.")
        else:
            logger.info("No strong policy checkpoint. Using smoothed random fallback.")

    def act(self, obs: np.ndarray) -> np.ndarray:
        if self._agent is not None:
            import torch
            with torch.no_grad():
                obs_t = torch.from_numpy(np.ascontiguousarray(obs)).float().unsqueeze(0)
                if hasattr(self._agent, "act"):
                    action = self._agent.act(obs_t).cpu().numpy().flatten()
                else:
                    action = self._agent(obs_t).cpu().numpy().flatten()
            lo = self._action_spec.minimum
            hi = self._action_spec.maximum
            return np.clip(action, lo, hi).astype(np.float32)
        return self._fallback.act(obs)

    def reset(self) -> None:
        self._fallback.reset()


POLICY_REGISTRY = {
    "random": RandomPolicy,
    "medium": MediumPolicy,
    "strong": StrongPolicy,
}


def collect_episode(
    task_name: str,
    policy_name: str,
    intervention_configs: List[Dict[str, Any]],
    seed: int,
    episode_length: int = 200,
    obs_size: int = 64,
    action_repeat: int = 2,
    strong_ckpt_path: Optional[str] = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, List[InterventionMetadata], float]:
    """Collect a single episode.

    Args:
        task_name: DMControl task name.
        policy_name: One of 'random', 'medium', 'strong'.
        intervention_configs: List of intervention dicts.
        seed: Episode seed.
        episode_length: Max episode length.
        obs_size: Observation image size.
        action_repeat: Action repeat factor.
        strong_ckpt_path: Path to strong policy checkpoint.

    Returns:
        Tuple of (obs, actions, rewards, dones, discounts, intervention_metadata, return_sum).
    """
    ep_seed = seed  # Use the provided seed directly for simplicity

    env, intv_meta = create_env(
        task_name=task_name,
        interventions=intervention_configs,
        obs_size=obs_size,
        action_repeat=action_repeat,
        seed=seed,
        episode_seed=ep_seed,
    )

    rng = np.random.RandomState(seed)

    if policy_name == "strong":
        policy = StrongPolicy(env.action_spec(), rng, strong_ckpt_path)
    elif policy_name == "medium":
        policy = MediumPolicy(env.action_spec(), rng)
    else:
        policy = RandomPolicy(env.action_spec(), rng)

    obs_list = []
    action_list = []
    reward_list = []
    done_list = []
    discount_list = []

    time_step = env.reset()
    for t in range(episode_length):
        pixel_obs = env.render()
        obs_list.append(pixel_obs)

        action = policy.act(pixel_obs)
        time_step = env.step(action)

        action_list.append(action)
        reward_list.append(float(time_step.reward or 0.0))
        done_list.append(time_step.last())
        discount_list.append(float(time_step.discount or 1.0))

        if time_step.last():
            break

    obs = np.stack(obs_list, axis=0).astype(np.uint8)
    actions = np.stack(action_list, axis=0).astype(np.float32)
    rewards = np.array(reward_list, dtype=np.float32)
    dones = np.array(done_list, dtype=bool)
    discounts = np.array(discount_list, dtype=np.float32)
    return_sum = float(rewards.sum())

    return obs, actions, rewards, dones, discounts, intv_meta, return_sum


def collect_dataset(
    writer: EpisodeWriter,
    manifest: ManifestManager,
    task_name: str,
    policy_name: str,
    intervention_configs: List[Dict[str, Any]],
    n_episodes: int,
    base_seed: int = 42,
    episode_length: int = 200,
    obs_size: int = 64,
    action_repeat: int = 2,
    strong_ckpt_path: Optional[str] = None,
    resume: bool = True,
) -> int:
    """Collect multiple episodes and write to Zarr + manifest.

    Supports resume: skips episodes already in manifest.

    Args:
        writer: EpisodeWriter instance.
        manifest: ManifestManager instance.
        task_name: DMControl task name.
        policy_name: Policy name.
        intervention_configs: Intervention config dicts.
        n_episodes: Number of episodes to collect.
        base_seed: Base seed for reproducibility.
        episode_length: Max steps per episode.
        obs_size: Observation size.
        action_repeat: Action repeat.
        strong_ckpt_path: Strong policy checkpoint path.
        resume: If True, skip existing episodes.

    Returns:
        Number of new episodes collected.
    """
    completed_ids = manifest.get_completed_ids() if resume else set()
    spec = get_task_spec(task_name)

    # Build intervention description for episode ID
    if not intervention_configs:
        intv_desc = "none_L0"
    else:
        parts = [f"{c['name']}_L{c['level']}" for c in intervention_configs]
        intv_desc = "+".join(parts)

    new_count = 0
    for i in range(n_episodes):
        ep_seed = base_seed + i
        episode_id = f"{task_name}_{policy_name}_{intv_desc}_s{ep_seed}"

        if episode_id in completed_ids:
            continue

        logger.info(f"Collecting {episode_id} ({i + 1}/{n_episodes})")
        obs, actions, rewards, dones, discounts, intv_meta, ret_sum = collect_episode(
            task_name=task_name,
            policy_name=policy_name,
            intervention_configs=intervention_configs,
            seed=ep_seed,
            episode_length=episode_length,
            obs_size=obs_size,
            action_repeat=action_repeat,
            strong_ckpt_path=strong_ckpt_path,
        )

        meta = EpisodeMetadata(
            episode_id=episode_id,
            task=task_name,
            policy=policy_name,
            seed=ep_seed,
            episode_length=len(rewards),
            return_sum=ret_sum,
            obs_shape=obs.shape,
            action_dim=actions.shape[1],
            interventions=intv_meta,
            zarr_group=episode_id,
            created_at=datetime.datetime.now().isoformat(),
        )

        writer.write_episode(
            episode_id=episode_id,
            obs=obs,
            actions=actions,
            rewards=rewards,
            dones=dones,
            discounts=discounts,
            metadata=meta,
        )
        manifest.append(meta)
        new_count += 1

    logger.info(f"Collected {new_count} new episodes for {task_name}/{policy_name}/{intv_desc}")
    return new_count
