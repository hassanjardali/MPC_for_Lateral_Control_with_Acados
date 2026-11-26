"""wmpc_retrain/policy.py -- the weight policy g(o) and the anchored map to MPC weights theta.

One architecture for every arm: the same MLP (6 -> 128 -> 128 -> 7, softplus, zero-initialised output layer, the
network policy.bin carries), the same initialisation for a given seed. An arm differs only by its input mask: masked
inputs enter the network as 0, so the static arm (all masked) learns a constant g, the speed arm a function of speed
alone, the full arm a function of speed and the curvature preview. The exporter bakes the mask into the first layer.

theta = clip(theta_base * exp(lambda * g)), g = c * tanh(raw / c) (anchored) or clamp(raw, -c, c) (hard box, an
ablation). The clip to [lo, hi] is applied in torch, so an entry pinned at a bound gets zero gradient -- the solver
saw the clipped value, and the sensitivity at the clipped value says nothing about the unclipped one. The weighted
MPC clips every weight to [0.1, 40] (THETA_LO / THETA_HI); the stable controller's trust factor clips to
theta_base * exp(+-c), which the anchored map never reaches, so callers pass their own bounds.
"""
from __future__ import annotations

from typing import Dict

import numpy as np
import torch
import torch.nn as nn

ARM_MASKS: Dict[str, np.ndarray] = {
    "static": np.zeros(6),
    "speed": np.array([1.0, 0, 0, 0, 0, 0]),
    "full": np.ones(6),
}
THETA_LO = np.array([0.1] * 7)
THETA_HI = np.array([40.0] * 7)


class PolicyNet(nn.Module):
    """The MLP of policy.bin, with a fixed input mask."""

    def __init__(self, mask: np.ndarray, hidden: int = 128):
        """Args:
            mask: (6,) 0/1 input mask.
            hidden: hidden width (policy.bin: 128).
        """
        super().__init__()
        self.fc1 = nn.Linear(6, hidden)
        self.fc2 = nn.Linear(hidden, hidden)
        self.fc3 = nn.Linear(hidden, 7)
        nn.init.zeros_(self.fc3.weight)
        nn.init.zeros_(self.fc3.bias)
        self.register_buffer("mask", torch.tensor(mask, dtype=torch.float32))

    def forward_raw(self, x_norm: torch.Tensor) -> torch.Tensor:
        """Returns: the pre-squash output raw (..., 7) for normalized inputs x_norm (..., 6)."""
        x = x_norm * self.mask
        x = nn.functional.softplus(self.fc1(x))
        x = nn.functional.softplus(self.fc2(x))
        return self.fc3(x)


def squash(raw: torch.Tensor, c: float, form: str) -> torch.Tensor:
    """Log-offset g from the raw output.

    Args:
        raw: (..., 7) network output.
        c: box half width (log units).
        form: "tanh" (anchored, smooth) or "clip" (hard box).
    Returns:
        g (..., 7), |g| <= c.
    """
    if form == "tanh":
        return c * torch.tanh(raw / c)
    if form == "clip":
        return torch.clamp(raw, -c, c)
    raise ValueError(form)


def theta_of(g: torch.Tensor, theta_base: torch.Tensor, lam: float, lo=None, hi=None) -> torch.Tensor:
    """Anchored weights, clipped.

    Args:
        g: (..., 7) log-offset.
        theta_base: (7,) anchor weights.
        lam: lambda.
        lo, hi: (7,) clip bounds; None = THETA_LO / THETA_HI (the weighted MPC's).
    Returns:
        clip(theta_base * exp(lam * g), lo, hi), differentiable (zero gradient where clipped).
    """
    lo = torch.tensor(THETA_LO if lo is None else lo, dtype=g.dtype)
    hi = torch.tensor(THETA_HI if hi is None else hi, dtype=g.dtype)
    return torch.clamp(theta_base * torch.exp(lam * g), lo, hi)


def clip_mask(theta_unclipped: np.ndarray, lo=None, hi=None) -> int:
    """Clip flags of one weight vector.

    Args:
        theta_unclipped: (7,) weights before the clip.
        lo, hi: (7,) clip bounds; None = THETA_LO / THETA_HI.
    Returns:
        bit i set where theta_unclipped[i] lies outside [lo_i, hi_i] (the controller's clip_mask).
    """
    lo = THETA_LO if lo is None else lo
    hi = THETA_HI if hi is None else hi
    out = 0
    for i, t in enumerate(theta_unclipped):
        if not (lo[i] <= t <= hi[i]):
            out |= 1 << i
    return out
