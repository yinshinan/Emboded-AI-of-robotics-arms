import torch
import torch.nn as nn

from reactive_diffusion_policy.model.common.normalizer import LinearNormalizer, SingleFieldLinearNormalizer
from reactive_diffusion_policy.policy.act_image_policy import ACTImagePolicy


class ToyObsEncoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.linear = nn.Linear(4, 5)

    @torch.no_grad()
    def output_shape(self):
        return (5,)

    def forward(self, obs_dict):
        return self.linear(obs_dict["state"])


def set_identity_normalizer(policy, obs_keys):
    normalizer = LinearNormalizer()
    for key in obs_keys:
        normalizer[key] = SingleFieldLinearNormalizer.create_identity()
    normalizer["action"] = SingleFieldLinearNormalizer.create_identity()
    policy.set_normalizer(normalizer)


def test_act_policy_predicts_action_chunk_shape():
    policy = ACTImagePolicy(
        shape_meta={"action": {"shape": [7]}},
        obs_encoder=ToyObsEncoder(),
        horizon=6,
        n_action_steps=4,
        n_obs_steps=2,
        hidden_dim=16,
        nhead=4,
        num_encoder_layers=1,
        num_decoder_layers=1,
        dim_feedforward=32,
        dropout=0.0,
    )
    set_identity_normalizer(policy, ["state"])

    result = policy.predict_action({"state": torch.zeros(3, 2, 4)})

    assert result["action"].shape == (3, 4, 7)
    assert result["action_pred"].shape == (3, 6, 7)


def test_act_policy_loss_is_action_mse():
    policy = ACTImagePolicy(
        shape_meta={"action": {"shape": [2]}},
        obs_encoder=ToyObsEncoder(),
        horizon=3,
        n_action_steps=2,
        n_obs_steps=2,
        hidden_dim=16,
        nhead=4,
        num_encoder_layers=1,
        num_decoder_layers=1,
        dim_feedforward=32,
        dropout=0.0,
    )
    set_identity_normalizer(policy, ["state"])
    with torch.no_grad():
        for name, param in policy.named_parameters():
            if not name.startswith("normalizer."):
                param.zero_()

    batch = {
        "obs": {"state": torch.zeros(2, 2, 4)},
        "action": torch.ones(2, 3, 2),
    }

    loss = policy.compute_loss(batch)

    assert torch.isclose(loss, torch.tensor(1.0))
