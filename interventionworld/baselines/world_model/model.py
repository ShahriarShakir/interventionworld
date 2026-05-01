"""World model (Dreamer-style RSSM) for InterventionWorld.

Implements a Recurrent State-Space Model (RSSM) world model that
learns to predict future observations, rewards, and terminations
from pixel observations and actions.

This is a simplified RSSM inspired by DreamerV2/V3 with:
- CNN image encoder/decoder
- GRU-based recurrent state
- Stochastic and deterministic latent components
- Reward and continuation predictors

The model is trained from offline data (Zarr episodes) and then used
for latent rollout diagnostics (drift analysis).
"""

from __future__ import annotations

from typing import Dict, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import Normal


class ImageEncoder(nn.Module):
    """CNN encoder mapping 64x64 pixels to a feature vector."""

    def __init__(self, channels: int = 3, feature_dim: int = 256) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(channels, 48, 4, stride=2),  # 31
            nn.ReLU(),
            nn.Conv2d(48, 96, 4, stride=2),  # 14
            nn.ReLU(),
            nn.Conv2d(96, 192, 4, stride=2),  # 6
            nn.ReLU(),
            nn.Conv2d(192, 384, 4, stride=2),  # 2
            nn.ReLU(),
        )
        self.fc = nn.Linear(384 * 2 * 2, feature_dim)

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        """Encode observation. obs: [B, C, H, W] float in [0, 1]."""
        h = self.net(obs)
        return self.fc(h.reshape(h.size(0), -1))


class ImageDecoder(nn.Module):
    """CNN decoder mapping features back to 64x64 pixels."""

    def __init__(self, feature_dim: int = 256, channels: int = 3) -> None:
        super().__init__()
        self.fc = nn.Linear(feature_dim, 384 * 2 * 2)
        self.net = nn.Sequential(
            nn.ConvTranspose2d(384, 192, 4, stride=2),  # 2 -> 6
            nn.ReLU(),
            nn.ConvTranspose2d(192, 96, 4, stride=2),   # 6 -> 14
            nn.ReLU(),
            nn.ConvTranspose2d(96, 48, 5, stride=2),    # 14 -> 31
            nn.ReLU(),
            nn.ConvTranspose2d(48, channels, 4, stride=2),  # 31 -> 64
        )

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        """Decode features to pixel obs. Returns [B, C, 64, 64]."""
        h = self.fc(features).view(-1, 384, 2, 2)
        return self.net(h)


class RSSM(nn.Module):
    """Recurrent State-Space Model.

    State = (deterministic h, stochastic z)
    - h_t = GRU(h_{t-1}, z_{t-1}, a_{t-1})
    - Prior: p(z_t | h_t) = Normal(mu_prior, sigma_prior)
    - Posterior: q(z_t | h_t, o_t) = Normal(mu_post, sigma_post)
    """

    def __init__(
        self,
        stoch_dim: int = 32,
        deter_dim: int = 256,
        action_dim: int = 6,
        embed_dim: int = 256,
        hidden_dim: int = 256,
    ) -> None:
        super().__init__()
        self.stoch_dim = stoch_dim
        self.deter_dim = deter_dim

        # Deterministic transition
        self.gru_input = nn.Linear(stoch_dim + action_dim, hidden_dim)
        self.gru = nn.GRUCell(hidden_dim, deter_dim)

        # Prior: p(z_t | h_t)
        self.prior_net = nn.Sequential(
            nn.Linear(deter_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 2 * stoch_dim),
        )

        # Posterior: q(z_t | h_t, embed_t)
        self.posterior_net = nn.Sequential(
            nn.Linear(deter_dim + embed_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 2 * stoch_dim),
        )

    def initial_state(self, batch_size: int, device: torch.device) -> Dict[str, torch.Tensor]:
        return {
            "h": torch.zeros(batch_size, self.deter_dim, device=device),
            "z": torch.zeros(batch_size, self.stoch_dim, device=device),
        }

    def observe_step(
        self,
        prev_state: Dict[str, torch.Tensor],
        action: torch.Tensor,
        embed: torch.Tensor,
    ) -> Tuple[Dict[str, torch.Tensor], Dict[str, torch.Tensor]]:
        """One step of observation: prior + posterior.

        Returns:
            (posterior_state, distributions) where distributions is a dict
            with keys prior_mean, prior_std, post_mean, post_std.
        """
        h = prev_state["h"]
        z = prev_state["z"]

        # Deterministic step
        gru_in = F.relu(self.gru_input(torch.cat([z, action], dim=-1)))
        h_new = self.gru(gru_in, h)

        # Prior
        prior_params = self.prior_net(h_new)
        prior_mean, prior_logstd = prior_params.chunk(2, dim=-1)
        prior_std = F.softplus(prior_logstd) + 0.1

        # Posterior
        post_params = self.posterior_net(torch.cat([h_new, embed], dim=-1))
        post_mean, post_logstd = post_params.chunk(2, dim=-1)
        post_std = F.softplus(post_logstd) + 0.1

        # Sample from posterior
        post_dist = Normal(post_mean, post_std)
        z_new = post_dist.rsample()

        return (
            {"h": h_new, "z": z_new},
            {
                "prior_mean": prior_mean,
                "prior_std": prior_std,
                "post_mean": post_mean,
                "post_std": post_std,
            },
        )

    def imagine_step(
        self,
        prev_state: Dict[str, torch.Tensor],
        action: torch.Tensor,
    ) -> Tuple[Dict[str, torch.Tensor], Dict[str, torch.Tensor]]:
        """Imagination step (no observation). Uses prior only."""
        h = prev_state["h"]
        z = prev_state["z"]

        gru_in = F.relu(self.gru_input(torch.cat([z, action], dim=-1)))
        h_new = self.gru(gru_in, h)

        prior_params = self.prior_net(h_new)
        prior_mean, prior_logstd = prior_params.chunk(2, dim=-1)
        prior_std = F.softplus(prior_logstd) + 0.1

        prior_dist = Normal(prior_mean, prior_std)
        z_new = prior_dist.rsample()

        return (
            {"h": h_new, "z": z_new},
            {"prior_mean": prior_mean, "prior_std": prior_std},
        )

    def get_features(self, state: Dict[str, torch.Tensor]) -> torch.Tensor:
        """Concatenate h and z for downstream prediction."""
        return torch.cat([state["h"], state["z"]], dim=-1)


class RewardPredictor(nn.Module):
    """Predict reward from RSSM features."""

    def __init__(self, feature_dim: int, hidden_dim: int = 256) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(feature_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        return self.net(features)


class ContinuePredictor(nn.Module):
    """Predict continuation (1 - done) from RSSM features."""

    def __init__(self, feature_dim: int, hidden_dim: int = 256) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(feature_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        return torch.sigmoid(self.net(features))


class WorldModel(nn.Module):
    """Complete world model: encoder + RSSM + decoder + reward + continue."""

    def __init__(
        self,
        action_dim: int,
        stoch_dim: int = 32,
        deter_dim: int = 256,
        embed_dim: int = 256,
        hidden_dim: int = 256,
    ) -> None:
        super().__init__()
        self.encoder = ImageEncoder(3, embed_dim)
        self.rssm = RSSM(stoch_dim, deter_dim, action_dim, embed_dim, hidden_dim)
        feature_dim = deter_dim + stoch_dim
        self.decoder = ImageDecoder(feature_dim, 3)
        self.reward_pred = RewardPredictor(feature_dim, hidden_dim)
        self.continue_pred = ContinuePredictor(feature_dim, hidden_dim)

    def forward(
        self,
        obs_seq: torch.Tensor,
        action_seq: torch.Tensor,
    ) -> Dict[str, torch.Tensor]:
        """Process an observation-action sequence.

        Args:
            obs_seq: [B, T, C, H, W] pixel obs in [0, 1].
            action_seq: [B, T, A] actions.

        Returns:
            Dict with recon_obs, pred_reward, pred_continue,
            kl_loss, states.
        """
        B, T, C, H, W = obs_seq.shape

        state = self.rssm.initial_state(B, obs_seq.device)
        all_features = []
        kl_sum = torch.tensor(0.0, device=obs_seq.device)

        for t in range(T):
            embed = self.encoder(obs_seq[:, t])
            state, dists = self.rssm.observe_step(state, action_seq[:, t], embed)
            features = self.rssm.get_features(state)
            all_features.append(features)

            # KL divergence (free nats = 1.0)
            prior = Normal(dists["prior_mean"], dists["prior_std"])
            post = Normal(dists["post_mean"], dists["post_std"])
            kl = torch.distributions.kl_divergence(post, prior).sum(-1).mean()
            kl_sum += torch.max(kl, torch.tensor(1.0, device=kl.device))

        features_seq = torch.stack(all_features, dim=1)  # [B, T, F]

        # Decode
        recon = self.decoder(features_seq.view(B * T, -1)).view(B, T, C, H, W)
        pred_reward = self.reward_pred(features_seq.view(B * T, -1)).view(B, T, 1)
        pred_continue = self.continue_pred(features_seq.view(B * T, -1)).view(B, T, 1)

        return {
            "recon_obs": recon,
            "pred_reward": pred_reward.squeeze(-1),
            "pred_continue": pred_continue.squeeze(-1),
            "kl_loss": kl_sum / T,
        }

    def imagine(
        self,
        initial_state: Dict[str, torch.Tensor],
        action_seq: torch.Tensor,
    ) -> Dict[str, torch.Tensor]:
        """Imagine a trajectory from initial state using prior only.

        Args:
            initial_state: RSSM state dict.
            action_seq: [B, T, A] actions for imagination.

        Returns:
            Dict with imagined obs, rewards, continues.
        """
        B, T, _ = action_seq.shape
        state = initial_state
        features_list = []

        for t in range(T):
            state, _ = self.rssm.imagine_step(state, action_seq[:, t])
            features_list.append(self.rssm.get_features(state))

        features = torch.stack(features_list, dim=1)
        imagined_obs = self.decoder(features.view(B * T, -1)).view(B, T, 3, 64, 64)
        pred_reward = self.reward_pred(features.view(B * T, -1)).view(B, T)
        pred_continue = self.continue_pred(features.view(B * T, -1)).view(B, T)

        return {
            "imagined_obs": imagined_obs,
            "pred_reward": pred_reward,
            "pred_continue": pred_continue,
            "features": features,
        }
