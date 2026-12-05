"""Pieces for training / evaluating DINO-WM without proprio and with a step budget (experiments 028-030).

Torch-only (no thread0 import), so ``experiments/028_b1_dinowm_pusht/selftest.py`` can test it on a CPU.

* ``ZeroProprioEncoder``: a proprio encoder that drops the proprio. thread0 has no built-in way: its
  ``conf/proprio_encoder/dummy.yaml`` is ``DummyRepeatActionEncoder``, which REPEATS the proprio values into the
  embedding (the information stays). This encoder returns zeros of the same width (``proprio_emb_dim``), so the
  predictor input width and the loss definition stay those of the released checkpoint.
* ``BudgetedLoader``: wraps the (accelerate-prepared) train loader: caps the batches per epoch, caps the optimizer
  steps over the run, and calls ``on_step_done(step)`` after each finished step (checkpoint fractions).
* ``fraction_steps``: the steps at which fraction checkpoints are saved.
"""
from __future__ import annotations

import math
from typing import Callable, Dict, List, Optional, Sequence

import torch
import torch.nn as nn


class ZeroProprioEncoder(nn.Module):
    """``(b, t, d_proprio)`` -> zeros ``(b, t, emb_dim)``. Same constructor as thread0's ``DummyRepeatActionEncoder``."""

    def __init__(self, in_chans, emb_dim, **kwargs):
        super().__init__()
        self.name = "zero_proprio"
        self.latent_ndim = 1
        self.in_chans = in_chans
        self.emb_dim = emb_dim
        self.fc = nn.Linear(in_chans, 1)  # not used; keeps parameters() non-empty like thread0's dummy encoder
        self.fc.requires_grad_(False)

    def forward(self, proprio):
        b, t = proprio.shape[:2]
        return torch.zeros(b, t, self.emb_dim, device=proprio.device, dtype=torch.float32)


def fraction_steps(total_steps: int, fractions: Sequence[float]) -> Dict[int, float]:
    """``{step: fraction}`` for the checkpoint fractions of a budget (``round``, at least 1, at most the budget)."""
    out: Dict[int, float] = {}
    for f in fractions:
        if not 0 < float(f) <= 1:
            raise ValueError(f"checkpoint fraction {f} is not in (0, 1]")
        step = min(total_steps, max(1, int(round(total_steps * float(f)))))
        out.setdefault(step, float(f))
    return out


def steps_per_epoch(loader_len: int, max_train_batches: Optional[int]) -> int:
    return loader_len if not max_train_batches else min(loader_len, int(max_train_batches))


def plan_budget(loader_len: int, epochs: int, max_train_batches: Optional[int], max_optimizer_steps: Optional[int]):
    """``(steps_per_epoch, epochs_to_run, total_steps)``. Without a budget: the released behaviour (``epochs`` full
    epochs). With a budget: ``min(budget, epochs * steps_per_epoch)`` steps (a cap, never an extension)."""
    spe = steps_per_epoch(loader_len, max_train_batches)
    full = spe * int(epochs)
    if not max_optimizer_steps:
        return spe, int(epochs), full
    total = min(int(max_optimizer_steps), full)
    return spe, int(math.ceil(total / spe)), total


class BudgetedLoader:
    """Iterates ``inner`` for at most ``max_batches`` batches per epoch and at most ``total_steps`` over all epochs.

    A step counts as done when the consumer asks for the next batch (the training loop finished the body), and for
    the last batch when the iterator ends. ``on_step_done(step)`` is called then, with the 1-based global step."""

    def __init__(self, inner, max_batches: Optional[int], total_steps: int,
                 on_step_done: Optional[Callable[[int], None]] = None):
        self.inner, self.max_batches, self.total_steps, self.on_step_done = inner, max_batches, total_steps, on_step_done
        self.steps_done = 0

    def __len__(self):
        n = len(self.inner)
        if self.max_batches:
            n = min(n, self.max_batches)
        return max(0, min(n, self.total_steps - self.steps_done))

    def __getattr__(self, name):
        if name == "inner":
            raise AttributeError(name)
        return getattr(self.inner, name)

    def __iter__(self):
        taken = 0
        for batch in self.inner:
            if (self.max_batches and taken >= self.max_batches) or self.steps_done >= self.total_steps:
                break
            yield batch
            taken += 1
            self.steps_done += 1
            if self.on_step_done is not None:
                self.on_step_done(self.steps_done)


def estimate_cache_bytes(unique_frames: int, patches: int = 196, dim: int = 384, bytes_per_value: int = 4) -> int:
    return int(unique_frames) * patches * dim * bytes_per_value


def encoder_has_stochastic_modules(encoder: nn.Module) -> List[str]:
    """Names of modules whose train / eval behaviour can differ (dropout, batch norm, drop path with p > 0)."""
    bad = []
    for name, m in encoder.named_modules():
        cls = type(m).__name__
        if isinstance(m, (nn.Dropout, nn.Dropout1d, nn.Dropout2d, nn.Dropout3d, nn.AlphaDropout)) and m.p > 0:
            bad.append(f"{name}:{cls}(p={m.p})")
        elif isinstance(m, nn.modules.batchnorm._BatchNorm):
            bad.append(f"{name}:{cls}")
        elif "droppath" in cls.lower() or "stochasticdepth" in cls.lower():
            p = getattr(m, "drop_prob", getattr(m, "p", 0))
            if p:
                bad.append(f"{name}:{cls}(p={p})")
    return bad
