"""Inference-only actor definition. Deliberately contains no optimizer or training API."""
from __future__ import annotations

import math
import torch
import torch.nn as nn


def _mlp(input_dim, hidden):
    layers, last = [], input_dim
    for width in hidden:
        layers.extend([nn.Linear(last, width), nn.ReLU()])
        last = width
    return nn.Sequential(*layers), last


class FrozenActor(nn.Module):
    def __init__(self, obs_dim=60, sleeves=13, hidden=(128, 128)):
        super().__init__()
        self.sleeves = sleeves
        self.trunk, last = _mlp(obs_dim, hidden)
        self.mu, self.log_std = nn.Linear(last, sleeves), nn.Linear(last, sleeves)
        corr = torch.full((sleeves - 1, sleeves - 1), .5)
        corr.fill_diagonal_(1.)
        self.register_buffer("alr_chol", torch.linalg.cholesky(corr), persistent=False)
        self.register_buffer("alr_logdet", torch.log(torch.diagonal(self.alr_chol)).sum(), persistent=False)

    def deterministic_action(self, obs):
        h = self.trunk(obs)
        z = self.mu(h)
        logits = torch.cat([z[..., :self.sleeves - 1], torch.zeros_like(z[..., :1])], -1)
        weights = torch.softmax(logits, -1)
        exposure = torch.sigmoid(z[..., -1:])
        return torch.cat([weights, exposure], -1)

