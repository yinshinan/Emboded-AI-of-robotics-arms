from __future__ import annotations

from typing import Dict, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

from reactive_diffusion_policy.common.pytorch_util import dict_apply
from reactive_diffusion_policy.model.common.normalizer import LinearNormalizer
from reactive_diffusion_policy.policy.base_image_policy import BaseImagePolicy


class BCImagePolicy(BaseImagePolicy):
    """Simple behavior cloning policy for image + low-dimensional observations."""

    def __init__(
        self,
        shape_meta: dict,
        obs_encoder: nn.Module,
        horizon: int,
        n_action_steps: int,
        n_obs_steps: int,
        hidden_dims: Sequence[int] = (512, 512),
        dropout: float = 0.0,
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
        input_dim = obs_feature_dim * self.n_obs_steps
        output_dim = self.horizon * self.action_dim
        if len(hidden_dims) == 0:
            self.model = nn.Linear(input_dim, output_dim)
        else:
            layers: list[nn.Module] = []
            prev_dim = input_dim
            for hidden_dim in hidden_dims:
                layers.append(nn.Linear(prev_dim, int(hidden_dim)))
                layers.append(nn.ReLU(inplace=True))
                if dropout > 0:
                    layers.append(nn.Dropout(float(dropout)))
                prev_dim = int(hidden_dim)
            layers.append(nn.Linear(prev_dim, output_dim))
            self.model = nn.Sequential(*layers)

    def _encode_obs(self, obs_dict: Dict[str, torch.Tensor]) -> torch.Tensor:
        nobs = self.normalizer.normalize(obs_dict)
        value = next(iter(nobs.values()))
        batch_size = value.shape[0]
        this_nobs = dict_apply(
            nobs,
            lambda x: x[:, : self.n_obs_steps, ...].reshape(-1, *x.shape[2:]),
        )
        features = self.obs_encoder(this_nobs)
        return features.reshape(batch_size, self.n_obs_steps, -1).reshape(batch_size, -1)

    def predict_action(self, obs_dict: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        features = self._encode_obs(obs_dict)
        action_pred = self.model(features).reshape(features.shape[0], self.horizon, self.action_dim)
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
        features = self._encode_obs(batch["obs"])
        pred = self.model(features).reshape(features.shape[0], self.horizon, self.action_dim)
        target = self.normalizer["action"].normalize(batch["action"])
        return F.mse_loss(pred, target)

    def forward(self, batch):
        return self.compute_loss(batch)
