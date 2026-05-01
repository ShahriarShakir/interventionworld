"""World model training from offline NPZ dataset.

Trains the RSSM world model on clean episodes and saves checkpoints
for downstream evaluation (latent rollout diagnostics).
"""

from __future__ import annotations

import glob
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import torch
import torch.nn.functional as F
from loguru import logger
from torch.utils.data import DataLoader, Dataset

from interventionworld.baselines.world_model.model import WorldModel
from interventionworld.utils.config import TrainingConfig
from interventionworld.utils.logging_utils import save_run_metadata


class NPZEpisodeDataset(Dataset):
    """Dataset that loads episodes from batch NPZ files.

    Each item is a sub-sequence of (obs_seq, action_seq, reward_seq, done_seq)
    suitable for world model training.  Replaces the old ZarrEpisodeDataset.

    NPZ layout per file: obs[N,T,H,W,3], actions[N,T,A], rewards[N,T],
    dones[N,T], discounts[N,T], lengths[N].
    """

    def __init__(
        self,
        dataset_dir: str,
        task: str,
        seq_length: int = 50,
        filter_policy: Optional[str] = None,
        filter_intervention: str = "clean",
    ) -> None:
        self._seq_length = seq_length
        dataset_path = Path(dataset_dir)

        # Find matching NPZ files
        pattern = f"{task}_*"
        npz_files = sorted(dataset_path.glob(f"{pattern}.npz"))

        # Apply filters
        self._index: List[tuple] = []  # (npz_path_str, episode_idx, start_step)
        self._cache: Dict[str, dict] = {}  # path -> loaded arrays

        for npz_path in npz_files:
            key = npz_path.stem  # e.g. cheetah_run_random_clean_L0

            # Parse intervention from key: task_policy_intv_Llevel
            parts = key.split("_")
            # intervention is between policy and L{level}
            # task = first N parts, policy next, then intv, then L{level}
            # Use a simpler approach: check if key contains the filter strings
            if filter_intervention != "any":
                if f"_{filter_intervention}_" not in key:
                    continue

            if filter_policy is not None:
                if f"_{filter_policy}_" not in key:
                    continue

            # Load and index
            data = np.load(str(npz_path))
            self._cache[str(npz_path)] = data
            lengths = data["lengths"]

            for ep_idx in range(len(lengths)):
                ep_len = int(lengths[ep_idx])
                if ep_len >= seq_length:
                    for start in range(0, ep_len - seq_length + 1, seq_length // 2):
                        self._index.append((str(npz_path), ep_idx, start))

        logger.info(
            f"NPZEpisodeDataset: {len(self._index)} subsequences from "
            f"{len(self._cache)} NPZ files (task={task}, intv={filter_intervention})"
        )

    def __len__(self) -> int:
        return len(self._index)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        npz_path, ep_idx, start = self._index[idx]
        data = self._cache[npz_path]
        sl = slice(start, start + self._seq_length)

        obs = data["obs"][ep_idx, sl]         # [T, H, W, 3] uint8
        actions = data["actions"][ep_idx, sl]  # [T, A]
        rewards = data["rewards"][ep_idx, sl]  # [T]
        dones = data["dones"][ep_idx, sl]      # [T]

        # Normalize obs to [0, 1] and convert to TCHW
        obs_t = torch.from_numpy(obs.copy()).float().div(255.0).permute(0, 3, 1, 2)
        actions_t = torch.from_numpy(actions.copy()).float()
        rewards_t = torch.from_numpy(rewards.copy()).float()
        dones_t = torch.from_numpy(dones.astype(np.float32).copy())

        return {
            "obs": obs_t,
            "action": actions_t,
            "reward": rewards_t,
            "done": dones_t,
        }


def train_world_model(
    dataset_dir: str,
    config: TrainingConfig,
    seq_length: int = 50,
    kl_weight: float = 1.0,
    max_epochs: int = 100,
) -> Dict[str, Any]:
    """Train the world model on offline data.

    Args:
        dataset_dir: Path to directory containing NPZ batch files.
        config: Training configuration.
        seq_length: Sequence length for sub-episode training.
        kl_weight: Weight for KL divergence loss.
        max_epochs: Maximum number of training epochs.

    Returns:
        Dict with training metrics.
    """
    output_dir = Path(config.output_dir) / "world_model" / config.task / f"seed_{config.seed}"
    output_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir = output_dir / "checkpoints"
    ckpt_dir.mkdir(exist_ok=True)

    from interventionworld.envs.task_registry import get_task_spec
    task_spec = get_task_spec(config.task)

    # Create dataset and loader
    dataset = NPZEpisodeDataset(
        dataset_dir=dataset_dir,
        task=config.task,
        seq_length=seq_length,
        filter_intervention="clean",
    )

    if len(dataset) == 0:
        logger.error(f"No clean episodes found in {dataset_dir} for {config.task}")
        return {"error": "no data"}

    loader = DataLoader(
        dataset,
        batch_size=config.batch_size,
        shuffle=True,
        num_workers=0,
        drop_last=True,
    )

    # Create model
    device = torch.device(config.device)
    model = WorldModel(
        action_dim=task_spec.action_dim,
        stoch_dim=32,
        deter_dim=256,
        embed_dim=256,
    ).to(device)

    optimizer = torch.optim.Adam(model.parameters(), lr=config.lr)

    # Check for resume
    latest_ckpt = ckpt_dir / "latest.pt"
    start_epoch = 0
    if config.resume and latest_ckpt.exists():
        ckpt = torch.load(str(latest_ckpt), map_location=device)
        model.load_state_dict(ckpt["model"])
        optimizer.load_state_dict(ckpt["optimizer"])
        start_epoch = ckpt.get("epoch", 0) + 1
        logger.info(f"Resumed world model from epoch {start_epoch}")

    # TensorBoard
    try:
        from torch.utils.tensorboard import SummaryWriter
        tb_writer = SummaryWriter(str(output_dir / "tb"))
    except ImportError:
        tb_writer = None

    best_loss = float("inf")

    logger.info(
        f"Training world model on {config.task} | "
        f"epochs: {start_epoch}->{max_epochs} | "
        f"dataset: {len(dataset)} subsequences"
    )

    for epoch in range(start_epoch, max_epochs):
        model.train()
        epoch_recon = 0.0
        epoch_reward = 0.0
        epoch_kl = 0.0
        n_batches = 0

        for batch in loader:
            obs = batch["obs"].to(device)
            actions = batch["action"].to(device)
            rewards = batch["reward"].to(device)

            outputs = model(obs, actions)

            # Reconstruction loss
            recon_loss = F.mse_loss(outputs["recon_obs"], obs)

            # Reward prediction loss
            reward_loss = F.mse_loss(outputs["pred_reward"], rewards)

            # KL loss
            kl_loss = outputs["kl_loss"]

            # Total loss
            loss = recon_loss + reward_loss + kl_weight * kl_loss

            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 100.0)
            optimizer.step()

            epoch_recon += recon_loss.item()
            epoch_reward += reward_loss.item()
            epoch_kl += kl_loss.item()
            n_batches += 1

        avg_recon = epoch_recon / max(n_batches, 1)
        avg_reward = epoch_reward / max(n_batches, 1)
        avg_kl = epoch_kl / max(n_batches, 1)
        total_loss = avg_recon + avg_reward + kl_weight * avg_kl

        if tb_writer is not None:
            tb_writer.add_scalar("train/recon_loss", avg_recon, epoch)
            tb_writer.add_scalar("train/reward_loss", avg_reward, epoch)
            tb_writer.add_scalar("train/kl_loss", avg_kl, epoch)
            tb_writer.add_scalar("train/total_loss", total_loss, epoch)

        if epoch % 5 == 0:
            logger.info(
                f"Epoch {epoch}/{max_epochs} | "
                f"recon={avg_recon:.4f} reward={avg_reward:.4f} kl={avg_kl:.4f}"
            )

        # Save checkpoint
        if epoch % 10 == 0 or epoch == max_epochs - 1:
            torch.save({
                "model": model.state_dict(),
                "optimizer": optimizer.state_dict(),
                "epoch": epoch,
                "loss": total_loss,
            }, str(latest_ckpt))

        if total_loss < best_loss:
            best_loss = total_loss
            torch.save({
                "model": model.state_dict(),
                "epoch": epoch,
                "loss": best_loss,
            }, str(ckpt_dir / "best.pt"))

    if tb_writer is not None:
        tb_writer.close()

    save_run_metadata(
        output_dir=str(output_dir),
        metadata={
            "task": config.task,
            "seed": config.seed,
            "epochs": max_epochs,
            "best_loss": best_loss,
        },
    )

    logger.success(f"World model training complete: best_loss={best_loss:.4f}")
    return {"best_loss": best_loss, "epochs": max_epochs}
