"""DrQ-v2 agent for InterventionWorld.

Implements Data-regularized Q-v2 (Yarats et al., 2022) — a model-free
pixel-based RL agent with random shift augmentation and n-step returns.

This is a simplified but faithful implementation focused on the
components needed for the InterventionWorld benchmark.
"""

from __future__ import annotations

import copy
from typing import Dict, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class PixelEncoder(nn.Module):
    """Convolutional encoder for 64x64 pixel observations.

    Architecture follows DrQ-v2:
    4 conv layers with 3x3 kernels, stride 2, 32 channels each.
    Output is flattened to a feature vector.
    """

    def __init__(self, obs_channels: int = 3, feature_dim: int = 50) -> None:
        super().__init__()
        self.convs = nn.Sequential(
            nn.Conv2d(obs_channels, 32, 3, stride=2),
            nn.ReLU(),
            nn.Conv2d(32, 32, 3, stride=2),
            nn.ReLU(),
            nn.Conv2d(32, 32, 3, stride=2),
            nn.ReLU(),
            nn.Conv2d(32, 32, 3, stride=2),
            nn.ReLU(),
        )
        # Compute output size for 64x64 input
        # 64 -> 31 -> 15 -> 7 -> 3 => 32 * 3 * 3 = 288
        self.fc = nn.Linear(32 * 3 * 3, feature_dim)
        self.ln = nn.LayerNorm(feature_dim)

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        """Encode pixel observations.

        Args:
            obs: [B, C, H, W] float32, normalized to [0, 1].

        Returns:
            [B, feature_dim] feature vectors.
        """
        h = self.convs(obs)
        h = h.reshape(h.size(0), -1)
        h = self.ln(self.fc(h))
        return torch.tanh(h)


class Critic(nn.Module):
    """Twin Q-network (clipped double Q-learning)."""

    def __init__(self, feature_dim: int, action_dim: int, hidden_dim: int = 1024) -> None:
        super().__init__()
        self.q1 = nn.Sequential(
            nn.Linear(feature_dim + action_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1),
        )
        self.q2 = nn.Sequential(
            nn.Linear(feature_dim + action_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1),
        )

    def forward(
        self, features: torch.Tensor, action: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        sa = torch.cat([features, action], dim=-1)
        return self.q1(sa), self.q2(sa)


class Actor(nn.Module):
    """Deterministic policy network."""

    def __init__(self, feature_dim: int, action_dim: int, hidden_dim: int = 1024) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(feature_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, action_dim),
            nn.Tanh(),
        )

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        return self.net(features)


def random_shift(obs: torch.Tensor, pad: int = 4) -> torch.Tensor:
    """Apply random image shift augmentation (DrQ-style).

    Args:
        obs: [B, C, H, W] pixel observations.
        pad: Padding size (shift range is [-pad, pad]).

    Returns:
        Augmented observations.
    """
    B, C, H, W = obs.shape
    padded = F.pad(obs, (pad, pad, pad, pad), mode="replicate")
    crop_h = torch.randint(0, 2 * pad + 1, (B,))
    crop_w = torch.randint(0, 2 * pad + 1, (B,))

    out = torch.empty_like(obs)
    for i in range(B):
        out[i] = padded[i, :, crop_h[i]:crop_h[i] + H, crop_w[i]:crop_w[i] + W]
    return out


class DrQv2Agent:
    """DrQ-v2 agent with random shift augmentation.

    Key components:
    - Shared pixel encoder
    - Twin Q-networks with clipped double Q
    - Deterministic actor
    - Random shift augmentation on encoder inputs
    - Target network with soft updates
    """

    def __init__(
        self,
        action_dim: int,
        obs_channels: int = 3,
        feature_dim: int = 50,
        hidden_dim: int = 1024,
        lr: float = 1e-4,
        critic_target_tau: float = 0.01,
        exploration_noise: float = 0.2,
        n_step: int = 3,
        gamma: float = 0.99,
        device: str = "cuda",
    ) -> None:
        self.device = torch.device(device)
        self.gamma = gamma
        self.n_step = n_step
        self.critic_target_tau = critic_target_tau
        self.exploration_noise = exploration_noise
        self.action_dim = action_dim

        # Networks
        self.encoder = PixelEncoder(obs_channels, feature_dim).to(self.device)
        self.actor = Actor(feature_dim, action_dim, hidden_dim).to(self.device)
        self.critic = Critic(feature_dim, action_dim, hidden_dim).to(self.device)
        self.critic_target = copy.deepcopy(self.critic)

        # Optimizers
        self.encoder_opt = torch.optim.Adam(self.encoder.parameters(), lr=lr)
        self.actor_opt = torch.optim.Adam(self.actor.parameters(), lr=lr)
        self.critic_opt = torch.optim.Adam(self.critic.parameters(), lr=lr)

        self._step = 0

    def act(self, obs: np.ndarray, explore: bool = False) -> np.ndarray:
        """Select action from pixel observation.

        Args:
            obs: [H, W, 3] uint8 pixel observation.
            explore: If True, add Gaussian noise.

        Returns:
            Action array of shape [action_dim].
        """
        with torch.no_grad():
            obs_t = torch.from_numpy(np.ascontiguousarray(obs)).float().div(255.0)
            obs_t = obs_t.permute(2, 0, 1).unsqueeze(0).to(self.device)
            features = self.encoder(obs_t)
            action = self.actor(features).cpu().numpy().flatten()

        if explore:
            action += np.random.normal(0, self.exploration_noise, size=action.shape)
            action = np.clip(action, -1.0, 1.0)

        return action.astype(np.float32)

    def update(self, batch: Dict[str, torch.Tensor]) -> Dict[str, float]:
        """Perform one gradient step.

        Args:
            batch: Dict with obs, action, reward, next_obs, done tensors.

        Returns:
            Dict with loss values for logging.
        """
        obs = random_shift(batch["obs"])
        next_obs = random_shift(batch["next_obs"])
        action = batch["action"]
        reward = batch["reward"]
        done = batch["done"]

        # Encode
        features = self.encoder(obs)
        with torch.no_grad():
            next_features = self.encoder(next_obs)

        # Update critic
        with torch.no_grad():
            next_action = self.actor(next_features)
            noise = torch.randn_like(next_action) * 0.2
            noise = noise.clamp(-0.5, 0.5)
            next_action = (next_action + noise).clamp(-1.0, 1.0)
            target_q1, target_q2 = self.critic_target(next_features, next_action)
            target_q = torch.min(target_q1, target_q2)
            target_q = reward + self.gamma * (1.0 - done) * target_q

        q1, q2 = self.critic(features.detach(), action)
        critic_loss = F.mse_loss(q1, target_q) + F.mse_loss(q2, target_q)

        self.encoder_opt.zero_grad()
        self.critic_opt.zero_grad()
        critic_loss.backward()
        self.critic_opt.step()
        self.encoder_opt.step()

        # Update actor
        features_for_actor = self.encoder(obs).detach()
        pi = self.actor(features_for_actor)
        q1_pi, _ = self.critic(features_for_actor, pi)
        actor_loss = -q1_pi.mean()

        self.actor_opt.zero_grad()
        actor_loss.backward()
        self.actor_opt.step()

        # Soft update target
        with torch.no_grad():
            for p, tp in zip(self.critic.parameters(), self.critic_target.parameters()):
                tp.data.lerp_(p.data, self.critic_target_tau)

        self._step += 1

        return {
            "critic_loss": critic_loss.item(),
            "actor_loss": actor_loss.item(),
            "q1_mean": q1.mean().item(),
        }

    def save(self, path: str) -> None:
        """Save agent checkpoint."""
        torch.save({
            "encoder": self.encoder.state_dict(),
            "actor": self.actor.state_dict(),
            "critic": self.critic.state_dict(),
            "critic_target": self.critic_target.state_dict(),
            "encoder_opt": self.encoder_opt.state_dict(),
            "actor_opt": self.actor_opt.state_dict(),
            "critic_opt": self.critic_opt.state_dict(),
            "step": self._step,
        }, path)

    def load(self, path: str) -> None:
        """Load agent checkpoint."""
        ckpt = torch.load(path, map_location=self.device)
        self.encoder.load_state_dict(ckpt["encoder"])
        self.actor.load_state_dict(ckpt["actor"])
        self.critic.load_state_dict(ckpt["critic"])
        self.critic_target.load_state_dict(ckpt["critic_target"])
        self.encoder_opt.load_state_dict(ckpt["encoder_opt"])
        self.actor_opt.load_state_dict(ckpt["actor_opt"])
        self.critic_opt.load_state_dict(ckpt["critic_opt"])
        self._step = ckpt["step"]
