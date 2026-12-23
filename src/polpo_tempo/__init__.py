"""Offline Finance 08 research inference."""
import hashlib
import json
from pathlib import Path

import torch
from safetensors.torch import load
from torch import nn

from .core import collect, law08, Scale, descriptors, statistics, path, observe
from .model import Nano
from .identity import ARM, DIGEST


class PolpoNano(nn.Module):
    """Use from_pretrained with the local snapshot. No Hub calls are made."""

    def __init__(self):
        super().__init__()
        self.base = Nano()
        self.head = Scale(ARM)

    @classmethod
    def from_pretrained(cls, local_model_path, device="cpu"):
        """Load only the audited tensor file and matching local manifest."""
        folder = Path(local_model_path)
        cfg = json.loads((folder / "config.json").read_text())
        raw = (folder / "model.safetensors").read_bytes()
        if (cfg.get("arm") != ARM or cfg.get("sha256") != DIGEST or
                cfg.get("format") != "polpo-finance08-v1" or
                hashlib.sha256(raw).hexdigest() != DIGEST):
            raise ValueError("Unexpected model identity or digest")
        with torch.random.fork_rng(devices=[]):
            model = cls()
        model.load_state_dict(load(raw), strict=True)
        if sum(p.numel() for p in model.parameters()) != cfg.get("parameters"):
            raise ValueError("Parameter count mismatch")
        return model.to(device).eval().requires_grad_(False)

    @torch.inference_mode()
    def sample(self, history, *, horizon=21, num_samples=1000, seed=42,
               mode="signed", noise=None):
        """Return levels [batch,scenario,asset,lead] from [batch,asset,time]."""
        dev = next(self.parameters()).device
        x = torch.as_tensor(history, device=dev, dtype=torch.float32)
        if x.ndim == 2:
            x = x[None]
        if x.ndim != 3 or min(x.shape) < 1 or x.size(2) < 49 or not x.isfinite().all():
            raise ValueError("Expected finite levels [batch,asset,time], time >= 49")
        if not 2 <= x.size(1) <= 100:
            raise ValueError("Supply between 2 and 100 assets")
        if mode not in ("signed", "price") or (mode == "price" and (x <= 0).any()):
            raise ValueError("Supply signed levels or strictly positive prices")
        if (type(horizon) is not int or not 1 <= horizon <= 260 or
                type(num_samples) is not int or num_samples < 1):
            raise ValueError("Use horizon 1..260 and a positive scenario count")
        origin = x[:, None, :, -1:]
        if mode == "price":
            x = torch.log(100 * x / x[..., :1])
        if not x.isfinite().all() or x.abs().max() > 1e15:
            raise ValueError("Rescale to numerically representable levels")
        shape = (len(x), num_samples, x.size(1), horizon)
        if noise is None:
            rng = torch.Generator(device=dev).manual_seed(seed)
            e = torch.randn(shape, generator=rng, device=dev)
            u = torch.rand(shape[:2], generator=rng, device=dev)
        else:
            e, u = (torch.as_tensor(a, device=dev, dtype=x.dtype) for a in noise)
            if (e.shape != shape or u.shape != shape[:2] or
                    not e.isfinite().all() or not ((u >= 0) & (u < 1)).all()):
                raise ValueError("Invalid normal array or radial uniforms")
        s = observe(x)
        inputs = collect(x, s, self.base(s))
        params = law08(self.head, inputs, statistics(x, s), descriptors(x,s), horizon)
        p = path(params, torch.linalg.cholesky(params[0])[:, None] @ e, u)
        y = origin + p if mode == "signed" else origin * torch.exp(4 * torch.tanh(p / 4))
        if not y.isfinite().all() or (mode == "price" and not (y > 0).all()):
            raise FloatingPointError("Unrepresentable levels")
        return y
