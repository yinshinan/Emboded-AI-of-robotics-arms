from __future__ import annotations

from typing import Dict

import torch
import torch.nn as nn
import torch.nn.functional as F

from reactive_diffusion_policy.common.pytorch_util import dict_apply
from reactive_diffusion_policy.model.common.normalizer import LinearNormalizer
from reactive_diffusion_policy.policy.base_image_policy import BaseImagePolicy


class ACTImagePolicy(BaseImagePolicy):
    """Action Chunking Transformer policy for image + low-dimensional observations."""

    def __init__(
        self,
        shape_meta: dict,
        obs_encoder: nn.Module,
        horizon: int,
        n_action_steps: int,
        n_obs_steps: int,
        hidden_dim: int = 512,
        nhead: int = 8,
        num_encoder_layers: int = 4,
        num_decoder_layers: int = 4,
        dim_feedforward: int = 2048,
        dropout: float = 0.1,
    ):
        super().__init__()

        action_shape = shape_meta["action"]["shape"]
        assert len(action_shape) == 1
        self.action_dim = int(action_shape[0])
        self.horizon = int(horizon)
        self.n_action_steps = int(n_action_steps)
        self.n_obs_steps = int(n_obs_steps)
        self.obs_encoder = obs_encoder
        self.normalizer = LinearNormalizer()

        obs_feature_dim = int(obs_encoder.output_shape()[0])
        self.obs_projection = nn.Linear(obs_feature_dim, hidden_dim)
        self.obs_pos_embed = nn.Parameter(torch.zeros(1, self.n_obs_steps, hidden_dim))
        self.action_query_embed = nn.Parameter(torch.zeros(1, self.horizon, hidden_dim))

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=hidden_dim,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            batch_first=True,
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_encoder_layers)

        decoder_layer = nn.TransformerDecoderLayer(
            d_model=hidden_dim,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            batch_first=True,
        )
        self.decoder = nn.TransformerDecoder(decoder_layer, num_layers=num_decoder_layers)
        self.action_head = nn.Linear(hidden_dim, self.action_dim)
        self._reset_parameters()

    def _reset_parameters(self) -> None:
        nn.init.normal_(self.obs_pos_embed, std=0.02)
        nn.init.normal_(self.action_query_embed, std=0.02)

    def _encode_obs(self, obs_dict: Dict[str, torch.Tensor]) -> torch.Tensor:
        nobs = self.normalizer.normalize(obs_dict)
        value = next(iter(nobs.values()))
        batch_size = value.shape[0]
        this_nobs = dict_apply(
            nobs,
            lambda x: x[:, : self.n_obs_steps, ...].reshape(-1, *x.shape[2:]),
        )
        features = self.obs_encoder(this_nobs)
        obs_tokens = features.reshape(batch_size, self.n_obs_steps, -1)
        obs_tokens = self.obs_projection(obs_tokens) + self.obs_pos_embed
        return self.encoder(obs_tokens)

    def _predict_normalized_action(self, obs_dict: Dict[str, torch.Tensor]) -> torch.Tensor:
        memory = self._encode_obs(obs_dict)
        batch_size = memory.shape[0]
        queries = self.action_query_embed.expand(batch_size, -1, -1)
        action_tokens = self.decoder(queries, memory)
        return self.action_head(action_tokens)

    def predict_action(self, obs_dict: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        action_pred = self._predict_normalized_action(obs_dict)
        action_pred = self.normalizer["action"].unnormalize(action_pred)

        start = self.n_obs_steps - 1
        end = start + self.n_action_steps
        return {
            "action": action_pred[:, start:end],
            "action_pred": action_pred,
        }

    def set_normalizer(self, normalizer: LinearNormalizer):
        self.normalizer.load_state_dict(normalizer.state_dict())

    def compute_loss(self, batch):
        pred = self._predict_normalized_action(batch["obs"])
        target = self.normalizer["action"].normalize(batch["action"])
        return F.mse_loss(pred, target)

    def forward(self, batch):
        return self.compute_loss(batch)
