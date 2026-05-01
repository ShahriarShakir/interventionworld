"""CEM (Cross-Entropy Method) planner using a trained world model.

Plans actions by sampling candidate action sequences, imagining
their outcomes through the world model, and iteratively refining
towards high-reward trajectories.

This represents the model-based planning baseline for InterventionWorld.
"""

from __future__ import annotations

from typing import Any, Dict, Optional, Tuple

import numpy as np
import torch
from loguru import logger

from interventionworld.baselines.world_model.model import WorldModel


class CEMPlanner:
    """Cross-Entropy Method planner using a world model.

    At each decision step:
    1. Sample N candidate action sequences from a Gaussian.
    2. Imagine outcomes for each candidate using the world model.
    3. Rank by predicted cumulative return.
    4. Refit Gaussian to top-K elites.
    5. Repeat for a fixed number of iterations.
    6. Execute the mean of the final Gaussian.
    """

    def __init__(
        self,
        world_model: WorldModel,
        action_dim: int,
        horizon: int = 12,
        n_candidates: int = 512,
        n_elites: int = 64,
        n_iterations: int = 6,
        gamma: float = 0.99,
        device: str = "cuda",
    ) -> None:
        self._model = world_model
        self._action_dim = action_dim
        self._horizon = horizon
        self._n_candidates = n_candidates
        self._n_elites = n_elites
        self._n_iterations = n_iterations
        self._gamma = gamma
        self._device = torch.device(device)

        # Running state for warm-starting
        self._prev_mean: Optional[torch.Tensor] = None
        self._prev_std: Optional[torch.Tensor] = None

    def plan(
        self,
        state: Dict[str, torch.Tensor],
    ) -> np.ndarray:
        """Plan using CEM from the given RSSM state.

        Args:
            state: Current RSSM state dict (h, z) each [1, D].

        Returns:
            First action of the planned sequence, shape [action_dim].
        """
        self._model.eval()
        H = self._horizon
        N = self._n_candidates
        K = self._n_elites

        # Initialize distribution
        if self._prev_mean is not None:
            # Warm start: shift forward, append zeros
            mean = torch.cat([
                self._prev_mean[1:],
                torch.zeros(1, self._action_dim, device=self._device),
            ], dim=0)
            std = torch.cat([
                self._prev_std[1:],
                torch.ones(1, self._action_dim, device=self._device),
            ], dim=0)
        else:
            mean = torch.zeros(H, self._action_dim, device=self._device)
            std = torch.ones(H, self._action_dim, device=self._device)

        # Expand state for N candidates
        expanded_state = {
            k: v.expand(N, -1).clone() for k, v in state.items()
        }

        with torch.no_grad():
            for iteration in range(self._n_iterations):
                # Sample candidates: [N, H, A]
                noise = torch.randn(N, H, self._action_dim, device=self._device)
                actions = mean.unsqueeze(0) + std.unsqueeze(0) * noise
                actions = actions.clamp(-1.0, 1.0)

                # Imagine trajectories
                returns = self._evaluate_actions(expanded_state, actions)

                # Select elites
                _, elite_idx = returns.topk(K, dim=0)
                elite_actions = actions[elite_idx]  # [K, H, A]

                # Refit distribution
                mean = elite_actions.mean(dim=0)
                std = elite_actions.std(dim=0).clamp(min=0.1)

        self._prev_mean = mean.clone()
        self._prev_std = std.clone()

        return mean[0].cpu().numpy().astype(np.float32)

    def _evaluate_actions(
        self,
        state: Dict[str, torch.Tensor],
        actions: torch.Tensor,
    ) -> torch.Tensor:
        """Evaluate N action sequences by imagining through world model.

        Args:
            state: RSSM state, each tensor [N, D].
            actions: [N, H, A] action sequences.

        Returns:
            [N] discounted returns.
        """
        N, H, _ = actions.shape
        returns = torch.zeros(N, device=self._device)
        current_state = {k: v.clone() for k, v in state.items()}
        discount = 1.0

        for t in range(H):
            current_state, _ = self._model.rssm.imagine_step(
                current_state, actions[:, t],
            )
            features = self._model.rssm.get_features(current_state)
            pred_reward = self._model.reward_pred(features).squeeze(-1)
            pred_continue = self._model.continue_pred(features).squeeze(-1)

            returns += discount * pred_reward
            discount *= self._gamma * pred_continue

        return returns

    def reset(self) -> None:
        """Reset warm-starting state (at episode boundaries)."""
        self._prev_mean = None
        self._prev_std = None


def evaluate_cem_planner(
    world_model: WorldModel,
    task_name: str,
    interventions: list,
    action_dim: int,
    n_episodes: int = 10,
    episode_length: int = 200,
    obs_size: int = 64,
    action_repeat: int = 2,
    seed: int = 42,
    device: str = "cuda",
) -> Dict[str, Any]:
    """Evaluate CEM planner on a task with given interventions.

    Args:
        world_model: Trained WorldModel.
        task_name: DMControl task name.
        interventions: Intervention config list.
        action_dim: Action dimensionality.
        n_episodes: Number of eval episodes.
        episode_length: Max steps.
        obs_size: Observation size.
        action_repeat: Action repeat.
        seed: Base seed.
        device: Torch device.

    Returns:
        Dict with mean_return, std_return, returns.
    """
    from interventionworld.envs.dmcontrol_factory import create_env

    planner = CEMPlanner(
        world_model=world_model,
        action_dim=action_dim,
        device=device,
    )

    returns = []
    for ep in range(n_episodes):
        ep_seed = seed + ep
        env, _ = create_env(
            task_name=task_name,
            interventions=interventions,
            obs_size=obs_size,
            action_repeat=action_repeat,
            seed=ep_seed,
            episode_seed=ep_seed,
        )

        planner.reset()
        time_step = env.reset()

        # Encode initial observation into RSSM state
        world_model.eval()
        dev = torch.device(device)
        state = world_model.rssm.initial_state(1, dev)
        obs = env.render()
        obs_t = torch.from_numpy(np.ascontiguousarray(obs)).float().div(255.0).permute(2, 0, 1).unsqueeze(0).to(dev)
        embed = world_model.encoder(obs_t)
        dummy_action = torch.zeros(1, action_dim, device=dev)
        state, _ = world_model.rssm.observe_step(state, dummy_action, embed)

        ep_return = 0.0
        for t in range(episode_length):
            action = planner.plan(state)
            time_step = env.step(action)
            ep_return += float(time_step.reward or 0.0)

            if time_step.last():
                break

            # Update RSSM state with new observation
            obs = env.render()
            obs_t = torch.from_numpy(np.ascontiguousarray(obs)).float().div(255.0).permute(2, 0, 1).unsqueeze(0).to(dev)
            embed = world_model.encoder(obs_t)
            act_t = torch.from_numpy(np.ascontiguousarray(action)).float().unsqueeze(0).to(dev)
            state, _ = world_model.rssm.observe_step(state, act_t, embed)

        returns.append(ep_return)

    return {
        "mean_return": float(np.mean(returns)),
        "std_return": float(np.std(returns)),
        "returns": returns,
    }
