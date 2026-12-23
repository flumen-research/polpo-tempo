"""The synthetic-only 6,064-parameter transition estimator."""

import math
from typing import NamedTuple

import torch
from torch import Tensor, nn

from .statistics import Statistics


class Transition(NamedTuple):
    rate: Tensor
    center: Tensor
    scale: Tensor
    transient: Tensor
    correlation: Tensor
    tail: Tensor


class Nano(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.enc = nn.Sequential(nn.Linear(30, 40), nn.SiLU(), nn.Linear(40, 32), nn.SiLU())
        self.read = nn.Sequential(nn.Linear(64, 48), nn.SiLU(), nn.Linear(48, 8))

    def forward(self, stats: Statistics) -> Transition:
        data, corr, rank, center, var, evidence, _ = stats
        h = self.enc(data)
        pool = h.mean(1, True).expand_as(h)
        g, rev, loc, base, burst, cor, pc, tail = self.read(torch.cat([h, pool], -1)).unbind(-1)
        gate = torch.sigmoid(evidence - 1.5 + g)
        k = (0.5 / var * gate * torch.exp(2 * torch.tanh(rev))).clamp_max(1.5)
        target = center + 0.6 * var.sqrt() * torch.tanh(loc)
        scale = torch.exp(0.7 * torch.tanh(base)) * ((1 + torch.exp(-k)) * 0.5).sqrt()
        surge = torch.expm1(1.1 * torch.tanh(burst))
        eye = torch.eye(data.size(1), device=data.device, dtype=data.dtype)
        a = (torch.sigmoid(cor.mean(-1) + math.log(3)) * 0.999)[:, None, None]
        p = (torch.sigmoid(pc.mean(-1) - 3) * 0.8)[:, None, None]
        cov = (1 - a) * eye + a * ((1 - p) * corr + p * rank)
        amplitude = 1 + 1.85 * torch.sigmoid(tail.mean(-1) - 1)
        return Transition(k, target, scale, surge, cov, amplitude)
