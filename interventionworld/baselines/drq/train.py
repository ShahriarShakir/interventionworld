"""DrQ-v2 training loop for InterventionWorld.

Supports:
- Online training with environment interaction
- Offline pre-training from Zarr dataset
- Checkpoint resume
- TensorBoard logging
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any, Dict, Optional

import numpy as np
import torch
from loguru import logger

from interventionworld.baselines.common.replay_buffer import ReplayBuffer
from interventionworld.baselines.drq.agent import DrQv2Agent
from interventionworld.envs.dmcontrol_factory import create_env
from interventionworld.envs.task_registry import get_task_spec
from interventionworld.utils.config import TrainingConfig
from interventionworld.utils.logging_utils import save_run_metadata


def train_drq(config: TrainingConfig) -> Dict[str, Any]:
    """Train DrQ-v2 on a single task (clean environment, no interventions).

    The agent is trained on clean environments and later evaluated under
    interventions to measure robustness degradation.

    Args:
        config: Training configuration.

    Returns:
        Dict with final metrics.
    """
    task_spec = get_task_spec(config.task)
    output_dir = Path(config.output_dir) / "drq" / config.task / f"seed_{config.seed}"
    output_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir = output_dir / "checkpoints"
    ckpt_dir.mkdir(exist_ok=True)

    # Initialize agent
    agent = DrQv2Agent(
        action_dim=task_spec.action_dim,
        obs_channels=3,
        feature_dim=50,
        hidden_dim=1024,
        lr=config.lr,
        device=config.device,
    )

    # Check for resume
    latest_ckpt = ckpt_dir / "latest.pt"
    start_step = 0
    if config.resume and latest_ckpt.exists():
        logger.info(f"Resuming from {latest_ckpt}")
        agent.load(str(latest_ckpt))
        start_step = agent._step
        logger.info(f"Resumed at step {start_step}")

    # Initialize replay buffer
    buffer = ReplayBuffer(
        capacity=500_000,
        obs_shape=(config.obs_size, config.obs_size, 3),
        action_dim=task_spec.action_dim,
    )

    # Create clean training environment
    env, _ = create_env(
        task_name=config.task,
        interventions=[],
        obs_size=config.obs_size,
        action_repeat=config.action_repeat,
        seed=config.seed,
    )

    # TensorBoard
    try:
        from torch.utils.tensorboard import SummaryWriter
        tb_writer = SummaryWriter(str(output_dir / "tb"))
    except ImportError:
        tb_writer = None
        logger.warning("TensorBoard not available; logging to console only.")

    # Training loop
    episode_return = 0.0
    episode_step = 0
    episode_count = 0
    time_step = env.reset()
    obs = env.render()

    best_eval_return = -float("inf")
    metrics_history = []

    logger.info(
        f"Training DrQ-v2 on {config.task} | "
        f"steps: {start_step}->{config.total_steps} | seed: {config.seed}"
    )

    for global_step in range(start_step, config.total_steps):
        # Collect one step
        if global_step < 2000:
            # Random exploration for initial steps
            spec = env.action_spec()
            action = np.random.uniform(
                spec.minimum, spec.maximum, size=spec.minimum.shape,
            ).astype(np.float32)
        else:
            action = agent.act(obs, explore=True)

        time_step = env.step(action)
        next_obs = env.render()
        reward = float(time_step.reward or 0.0)
        done = time_step.last()

        buffer.add(obs, action, reward, next_obs, done)
        episode_return += reward
        episode_step += 1

        if done or episode_step >= 200:
            if tb_writer is not None:
                tb_writer.add_scalar("train/episode_return", episode_return, global_step)
                tb_writer.add_scalar("train/episode_length", episode_step, global_step)

            episode_count += 1
            if episode_count % 10 == 0:
                logger.info(
                    f"Step {global_step} | Episode {episode_count} | "
                    f"Return: {episode_return:.1f} | Length: {episode_step}"
                )

            episode_return = 0.0
            episode_step = 0
            time_step = env.reset()
            next_obs = env.render()

        obs = next_obs

        # Update agent
        if global_step >= 2000 and buffer.size >= config.batch_size:
            batch = buffer.sample(config.batch_size, device=config.device)
            update_info = agent.update(batch)

            if global_step % 1000 == 0 and tb_writer is not None:
                for k, v in update_info.items():
                    tb_writer.add_scalar(f"train/{k}", v, global_step)

        # Checkpoint
        if global_step > 0 and global_step % config.checkpoint_every == 0:
            agent.save(str(latest_ckpt))
            agent.save(str(ckpt_dir / f"step_{global_step}.pt"))
            logger.info(f"Checkpoint saved at step {global_step}")

        # Evaluation
        if global_step > 0 and global_step % config.eval_every == 0:
            eval_return = _evaluate(agent, config, n_episodes=5)
            if tb_writer is not None:
                tb_writer.add_scalar("eval/mean_return", eval_return, global_step)
            logger.info(f"Eval at step {global_step}: mean_return={eval_return:.1f}")

            if eval_return > best_eval_return:
                best_eval_return = eval_return
                agent.save(str(ckpt_dir / "best.pt"))

            metrics_history.append({
                "step": global_step,
                "eval_return": eval_return,
            })

    # Final save
    agent.save(str(latest_ckpt))
    agent.save(str(ckpt_dir / f"step_{config.total_steps}.pt"))

    save_run_metadata(
        output_dir=str(output_dir),
        metadata={
            "task": config.task,
            "seed": config.seed,
            "total_steps": config.total_steps,
            "best_eval_return": best_eval_return,
            "episodes": episode_count,
        },
    )

    if tb_writer is not None:
        tb_writer.close()

    logger.success(
        f"DrQ-v2 training complete: {config.task} | "
        f"best_eval_return={best_eval_return:.1f}"
    )

    return {"best_eval_return": best_eval_return, "episodes": episode_count}


def _evaluate(
    agent: DrQv2Agent,
    config: TrainingConfig,
    n_episodes: int = 5,
) -> float:
    """Quick evaluation on clean environment."""
    returns = []
    for ep in range(n_episodes):
        env, _ = create_env(
            task_name=config.task,
            interventions=[],
            obs_size=config.obs_size,
            action_repeat=config.action_repeat,
            seed=config.seed + 1000 + ep,
        )
        time_step = env.reset()
        ep_return = 0.0
        for t in range(200):
            obs = env.render()
            action = agent.act(obs, explore=False)
            time_step = env.step(action)
            ep_return += float(time_step.reward or 0.0)
            if time_step.last():
                break
        returns.append(ep_return)
    return float(np.mean(returns))
