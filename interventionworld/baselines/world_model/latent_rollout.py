"""Latent rollout evaluation for world model diagnostics.

Encodes a real episode into the world model's latent space, then
imagines forward from a given timestep. Compares imagined vs actual
observations and rewards to measure prediction quality and drift.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
from loguru import logger

from interventionworld.baselines.world_model.model import WorldModel
from interventionworld.envs.task_registry import get_task_spec


def latent_rollout(
    model: WorldModel,
    obs_seq: np.ndarray,
    action_seq: np.ndarray,
    context_len: int = 10,
    horizon: int = 50,
    device: str = "cuda",
) -> Dict[str, np.ndarray]:
    """Perform a latent rollout and compare with ground truth.

    1. Encode the first `context_len` steps using posterior (teacher forced).
    2. Imagine forward for `horizon` steps using prior only.
    3. Decode imagined observations and compare with ground truth.

    Args:
        model: Trained WorldModel.
        obs_seq: [T, H, W, 3] uint8 observations.
        action_seq: [T, A] float32 actions.
        context_len: Number of context steps for teacher forcing.
        horizon: Number of imagination steps.
        device: Torch device.

    Returns:
        Dict with:
            - imagined_obs: [horizon, H, W, 3] uint8
            - gt_obs: [horizon, H, W, 3] uint8
            - imagined_rewards: [horizon] float32
            - gt_rewards: [horizon] float32 (if available)
            - pixel_mse: [horizon] float32 per-step MSE
            - latent_dist: [horizon] float32 latent L2 distances
    """
    model.eval()
    T_total = context_len + horizon

    # Prepare inputs
    obs_t = torch.from_numpy(obs_seq[:T_total]).float().div(255.0)
    obs_t = obs_t.permute(0, 3, 1, 2).unsqueeze(0).to(device)  # [1, T, C, H, W]
    act_t = torch.from_numpy(action_seq[:T_total]).float().unsqueeze(0).to(device)

    with torch.no_grad():
        # Teacher-forced context encoding
        state = model.rssm.initial_state(1, torch.device(device))
        context_features = []

        for t in range(context_len):
            embed = model.encoder(obs_t[:, t])
            state, _ = model.rssm.observe_step(state, act_t[:, t], embed)
            context_features.append(model.rssm.get_features(state))

        # Imagination from context endpoint
        imagine_state = {k: v.clone() for k, v in state.items()}
        imagined_features = []
        imagined_obs_list = []

        for t in range(horizon):
            gt_t = context_len + t
            imagine_state, _ = model.rssm.imagine_step(
                imagine_state, act_t[:, gt_t],
            )
            feat = model.rssm.get_features(imagine_state)
            imagined_features.append(feat)

            decoded = model.decoder(feat)  # [1, C, H, W]
            img = decoded.squeeze(0).permute(1, 2, 0).clamp(0, 1).mul(255).byte()
            imagined_obs_list.append(img.cpu().numpy())

        # Ground truth comparison with posterior encoding
        gt_features = []
        gt_state = {k: v.clone() for k, v in state.items()}
        for t in range(horizon):
            gt_t = context_len + t
            embed = model.encoder(obs_t[:, gt_t])
            gt_state, _ = model.rssm.observe_step(gt_state, act_t[:, gt_t], embed)
            gt_features.append(model.rssm.get_features(gt_state))

    # Compute metrics
    imagined_obs = np.stack(imagined_obs_list, axis=0)  # [H, horizon, H, W, 3]
    gt_obs = obs_seq[context_len:context_len + horizon]

    pixel_mse = np.mean(
        (imagined_obs.astype(np.float32) - gt_obs.astype(np.float32)) ** 2,
        axis=(1, 2, 3),
    )

    # Latent distance
    imag_feats = torch.stack(imagined_features, dim=1).squeeze(0)  # [H, F]
    gt_feats = torch.stack(gt_features, dim=1).squeeze(0)  # [H, F]
    latent_dist = (imag_feats - gt_feats).norm(dim=-1).cpu().numpy()

    return {
        "imagined_obs": imagined_obs,
        "gt_obs": gt_obs,
        "pixel_mse": pixel_mse,
        "latent_dist": latent_dist,
    }


def batch_latent_rollouts(
    model: WorldModel,
    dataset_dir: str,
    task: str,
    intervention_name: str = "clean",
    level: int = 0,
    n_episodes: int = 10,
    context_len: int = 10,
    horizon: int = 50,
    device: str = "cpu",
) -> Dict[str, np.ndarray]:
    """Run latent rollouts on multiple episodes and aggregate.

    Args:
        model: Trained WorldModel.
        dataset_dir: Path to directory with NPZ batch files.
        task: Task name (e.g. 'cheetah_run').
        intervention_name: Intervention name (e.g. 'clean', 'gravity_scale').
        level: Severity level (0-3).
        n_episodes: Number of episodes to evaluate.
        context_len: Context steps.
        horizon: Imagination horizon.
        device: Torch device.

    Returns:
        Dict with aggregated metrics: mean_pixel_mse, mean_latent_dist,
        both shape [horizon].
    """
    from pathlib import Path
    from interventionworld.dataset.batch_writer import BatchReader

    # Find matching NPZ files for this task/intervention/level
    dataset_path = Path(dataset_dir)
    pattern = f"{task}_*_{intervention_name}_L{level}.npz"
    npz_files = sorted(dataset_path.glob(pattern))

    if not npz_files:
        logger.warning(
            f"No matching NPZ files for {pattern} in {dataset_dir}"
        )
        return {}

    all_pixel_mse = []
    all_latent_dist = []
    total_loaded = 0

    for npz_path in npz_files:
        if total_loaded >= n_episodes:
            break
        reader = BatchReader(npz_path)
        for ep_idx in range(reader.n_episodes):
            if total_loaded >= n_episodes:
                break
            ep = reader.get_episode(ep_idx)
            obs = ep["obs"]
            actions = ep["actions"]
            if obs.shape[0] < context_len + horizon:
                continue

            result = latent_rollout(
                model, obs, actions, context_len, horizon, device,
            )
            all_pixel_mse.append(result["pixel_mse"])
            all_latent_dist.append(result["latent_dist"])
            total_loaded += 1
        reader.close()

    if not all_pixel_mse:
        logger.warning(f"No valid episodes for {intervention_name}_L{level}")
        return {}

    return {
        "mean_pixel_mse": np.mean(all_pixel_mse, axis=0),
        "std_pixel_mse": np.std(all_pixel_mse, axis=0),
        "mean_latent_dist": np.mean(all_latent_dist, axis=0),
        "std_latent_dist": np.std(all_latent_dist, axis=0),
        "n_episodes": total_loaded,
    }
