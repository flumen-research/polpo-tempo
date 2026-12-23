"""Sample complete paths with one radial multiplier per scenario."""

from typing import NamedTuple

import torch
from torch import Tensor

from .model import Transition


class Plan(NamedTuple):
    root: Tensor
    decay: Tensor
    drift: Tensor
    amplitude: Tensor
    light: Tensor
    heavy: Tensor


def plan(theta: Transition, horizon: int) -> Plan:
    rate, center, scale, burst, cov, tail = theta
    j = torch.arange(horizon, device=rate.device, dtype=rate.dtype)
    amp = scale[..., None] * (1 + burst[..., None] * (-0.05 * j).exp())
    return Plan(
        torch.linalg.cholesky(cov),
        (-rate).exp(),
        -torch.expm1(-rate) * center,
        amp,
        torch.sqrt((1 - 0.1 * tail.square()) / 0.9),
        tail,
    )


def stepwise(decay: Tensor, shock: Tensor) -> Tensor:
    """Reference recurrence without division by a power of the transition."""
    state = shock[..., 0]
    states = [state]
    for t in range(1, shock.shape[-1]):
        state = state * decay[:, None] + shock[..., t]
        states.append(state)
    return torch.stack(states, -1)


def prefix(decay: Tensor, shock: Tensor) -> Tensor:
    """Inclusive parallel linear recurrence by composing adjacent blocks."""
    result = shock
    step = 1
    a = decay[:, None, :, None]
    while step < shock.shape[-1]:
        tail = result[..., step:] + a * result[..., :-step]
        result = torch.cat((result[..., :step], tail), -1)
        step *= 2
        a = a.square()
    return result


def simulate(p: Plan, noise: Tensor, uniform: Tensor, parallel: bool) -> Tensor:
    shocks = (p.root[:, None] @ noise) * p.amplitude[:, None]
    radius = torch.where(uniform < 0.1, p.heavy[:, None], p.light[:, None])
    pulses = shocks * radius[..., None, None] + p.drift[:, None, :, None]
    return (prefix if parallel else stepwise)(p.decay, pulses)


def reconstruct(latent: Tensor, history: Tensor, sd: Tensor, origin: Tensor, mode: str) -> Tensor:
    levels = history[:, None, :, -1:] + sd[:, None] * latent
    if mode == "price":
        delta = levels - history[:, None, :, -1:]
        levels = origin[:, None, :, None] * torch.exp(4 * torch.tanh(delta / 4))
    values = levels.transpose(-1, -2)
    if not values.isfinite().all() or (mode == "price" and not (values > 0).all()):
        raise FloatingPointError(
            "Unrepresentable forecast. Rescale the input and check observations."
        )
    return values
