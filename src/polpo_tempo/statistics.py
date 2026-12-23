"""Historical sufficient statistics for the fixed Nano feature contract."""

import math
from typing import NamedTuple

import torch
from torch import Tensor
from torch.nn import functional as F


class Statistics(NamedTuple):
    inputs: Tensor
    correlation: Tensor
    factor: Tensor
    center: Tensor
    variance: Tensor
    evidence: Tensor
    scale: Tensor


def summarize(x: Tensor) -> Statistics:
    """Compute thirty features per asset on [batch,asset,time] histories."""
    n = x.size(-1)
    scale = x.diff().std(-1, keepdim=True).clamp_min(1e-6)
    u = (x - x[..., -1:]) / scale
    d = u.diff()
    z = d - d.mean(-1, True)
    c = u.mean(-1)
    r = (u - c[..., None]).square().mean(-1).clamp(0.5, 1e6)
    e = (n / (6 * r)).log()
    rows = F.normalize(z, dim=-1)
    eye = torch.eye(x.size(1), device=x.device, dtype=x.dtype)
    corr = (rows @ rows.mT) * (1 - eye) + eye
    values, vectors = torch.linalg.eigh(corr)
    loading = (vectors[..., -1] * values[..., -1:].clamp_min(0).sqrt()).clamp(-1, 1)
    rank = loading[:, :, None] * loading[:, None, :] * (1 - eye) + eye

    def lag(a: Tensor, i: int) -> Tensor:
        return (a[..., i:] * a[..., :-i]).mean(-1)

    def moment(k: int) -> Tensor:
        return d[..., -k:].square().mean(-1).clamp_min(1e-4).log()

    def ratio(k: int) -> Tensor:
        return ((u[..., k:] - u[..., :-k]).square().mean(-1) / k).clamp_min(1e-5).log()

    b = z.square() - 1
    j = (corr - eye).abs()
    weights = 0.94 ** torch.arange(n - 2, -1, -1, device=x.device, dtype=x.dtype)
    ew = ((d.square() * weights).sum(-1) / weights.sum()).sqrt()
    data = [
        e,
        r.log() / 4,
        *(lag(z, i) * 4 for i in (1, 2, 4, 8)),
        *(lag(b, i) / b.square().mean(-1).clamp_min(0.1) * 3 for i in (1, 4)),
        z.pow(4).mean(-1).log(),
        z.abs().mean(-1),
        z.abs().amax(-1) / 4,
        *(ratio(k) for k in (2, 4, 12, 24, 48)),
        *(moment(k) for k in (1, 4, 12, 32, 64)),
        c / r.sqrt(),
        d.mean(-1) * math.sqrt(n),
        j.mean(-1),
        j.amax(-1),
        j.square().mean(-1),
        (corr - eye).mean(-1),
        c * 0 + math.log(n / 128),
        ew - 1,
        (d.abs() > 2).float().mean(-1),
    ]
    return Statistics(torch.stack(data, -1).clamp(-6, 6), corr, rank, c, r, e, scale)
