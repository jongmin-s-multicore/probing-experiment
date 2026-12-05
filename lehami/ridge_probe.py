"""Ridge probe: simulator state read from latents (spec 4.5, main metric of ``rollout_long``). Torch only.

``fit_ridge`` standardises the features, picks the ridge strength on a held-out part of the fit frames (all strengths
from one eigendecomposition of the smaller Gram matrix), refits on all fit frames and returns a ``RidgeProbe``.
``pool_patches`` reduces ``(..., P, D)`` patch tokens to ``(..., g * g * D)`` by average pooling the patch grid.
``push_t_targets`` / ``push_t_errors`` turn the Push-T state into probe targets and probe outputs into physical errors.
"""
from __future__ import annotations

import math
from typing import Dict, Sequence

import torch
import torch.nn.functional as F


def pool_patches(z: torch.Tensor, grid: int) -> torch.Tensor:
    """``(..., P, D)`` patch tokens on a square grid -> ``(..., grid * grid * D)`` (grid <= side)."""
    *lead, p, d = z.shape
    side = int(round(math.sqrt(p)))
    if side * side != p:
        raise ValueError(f"{p} patches are not a square grid")
    x = z.reshape(-1, side, side, d).permute(0, 3, 1, 2).float()
    if grid != side:
        x = F.adaptive_avg_pool2d(x, grid)
    return x.permute(0, 2, 3, 1).reshape(*lead, grid * grid * d)


class RidgeProbe:
    def __init__(self, mean, std, y_mean, weight, alpha, holdout_mse):
        self.mean, self.std, self.y_mean, self.weight = mean, std, y_mean, weight
        self.alpha, self.holdout_mse = alpha, holdout_mse

    @torch.no_grad()
    def predict(self, x: torch.Tensor) -> torch.Tensor:
        x = (x.to(self.mean.device, self.mean.dtype) - self.mean) / self.std
        return (x @ self.weight + self.y_mean).cpu()


def _solve_all(x: torch.Tensor, y: torch.Tensor, alphas: Sequence[float]):
    """Weights for every alpha: list of ``(d, k)``. Primal when d <= n, dual otherwise."""
    n, d = x.shape
    if d <= n:
        s, v = torch.linalg.eigh(x.T @ x)
        xty = v.T @ (x.T @ y)
        return [v @ (xty / (s.clamp(min=0)[:, None] + a)) for a in alphas]
    s, u = torch.linalg.eigh(x @ x.T)
    uty = u.T @ y
    return [x.T @ (u @ (uty / (s.clamp(min=0)[:, None] + a))) for a in alphas]


@torch.no_grad()
def fit_ridge(x: torch.Tensor, y: torch.Tensor, alphas: Sequence[float], holdout_frac: float = 0.1, seed: int = 0,
              device="cpu", dtype=torch.float32) -> RidgeProbe:
    """``x`` ``(n, d)``, ``y`` ``(n, k)``. The strength is chosen by the mean standardised-target MSE on a held-out
    ``holdout_frac`` of the rows (none held out when n < 20: the first alpha of the sorted list is used)."""
    device = torch.device(device)
    n = x.shape[0]
    if y.shape[0] != n:
        raise ValueError("x and y differ in length")
    x, y = x.to(device, dtype), y.to(device, dtype)
    gen = torch.Generator().manual_seed(seed)
    perm = torch.randperm(n, generator=gen)
    n_hold = int(round(n * holdout_frac)) if n >= 20 else 0
    hold, fit = perm[:n_hold].to(device), perm[n_hold:].to(device)
    alphas = sorted(float(a) for a in alphas)

    def prep(rows):
        xr = x[rows]
        mu, sd = xr.mean(0), xr.std(0).clamp(min=1e-6)
        return mu, sd, (xr - mu) / sd

    holdout = {}
    best = alphas[0]
    if n_hold:
        mu, sd, xf = prep(fit)
        ym, ys = y[fit].mean(0), y[fit].std(0).clamp(min=1e-6)
        yf = (y[fit] - ym) / ys
        xh, yh = (x[hold] - mu) / sd, (y[hold] - ym) / ys
        for a, w in zip(alphas, _solve_all(xf, yf, alphas)):
            holdout[a] = float(((xh @ w - yh) ** 2).mean())
        best = min(holdout, key=lambda a: (holdout[a], a))
    rows = torch.arange(n, device=device)
    mu, sd, xa = prep(rows)
    ym = y.mean(0)
    w = _solve_all(xa, y - ym, [best])[0]
    return RidgeProbe(mu, sd, ym, w, best, holdout)


def push_t_targets(state: torch.Tensor) -> torch.Tensor:
    """Raw Push-T state ``(..., >=5)`` = agent xy, block xy, block angle (, velocities) -> ``(..., 6)``:
    agent_xy, block_xy, sin, cos of the block angle."""
    if state.shape[-1] < 5:
        raise ValueError("Push-T state needs at least 5 entries")
    a = state[..., 4]
    return torch.cat([state[..., :4], torch.sin(a)[..., None], torch.cos(a)[..., None]], dim=-1).float()


def push_t_errors(pred: torch.Tensor, state: torch.Tensor) -> Dict[str, float]:
    """Mean physical errors of probe outputs ``(n, 6)`` against raw states ``(n, >=5)``: agent / block distance (state
    units, pixels) and the block angle error in radians (wrapped to [0, pi])."""
    pred, state = pred.float(), state.float()
    agent = (pred[:, :2] - state[:, :2]).norm(dim=-1)
    block = (pred[:, 2:4] - state[:, 2:4]).norm(dim=-1)
    ang = torch.atan2(pred[:, 4], pred[:, 5]) - state[:, 4]
    ang = torch.atan2(torch.sin(ang), torch.cos(ang)).abs()
    return {"agent_xy_dist": float(agent.mean()), "block_xy_dist": float(block.mean()), "block_angle_abs_rad": float(ang.mean())}
