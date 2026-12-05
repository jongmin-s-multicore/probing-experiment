"""LeHami-inspired symplectic cross-attention world model.

The latent state is split into two token sets, in analogy to phase space:

* ``Z_V`` (position / potential tokens) is pooled from the current frame's spatial
  encoder features.
* ``Z_K`` (momentum / kinetic tokens) is pooled from temporal differences of the
  encoder features over the input window.

The predictor advances ``(Z_K, Z_V)`` with a kick-drift-kick (leapfrog) update whose
force and velocity fields are cross-attention blocks. The update has leapfrog
structure but is not exactly symplectic: the force block is queried by ``Z_K`` and the
velocity block by ``Z_V``, so the fields are not gradients of a separable Hamiltonian.

Proprioception is optional (``proprio_dim > 0``; off by default, and then no module, buffer or
random number of this file changes). It follows the same asymmetric rule as the frames: ``Z_V``
gets one extra token made from the proprioception of the current frame, ``Z_K`` one extra token
made from its differences between consecutive frames. The proprio token is always the last
token of its stream, and a head reads the proprioception back from the predicted ``Z_V`` token.

Two more options are off by default (and then no module, buffer or random number of this file changes):

* ``action_injection="adaln_zero"``: the action is not appended to the context of the force block as tokens;
  its embedding conditions the LayerNorms of the force block and gates its attention and MLP outputs
  (:meth:`CrossAttentionBlock.enable_conditioning`). The gates start at zero, so the initial force is zero.
* ``v_self_attention_layers > 0``: after the drift of every sub-step, ``Z_V`` goes through that many pre-norm
  self-attention blocks (:class:`SelfAttentionBlock`).

``num_k_tokens`` and ``num_v_tokens`` may differ.

Shape symbols: B batch, T time, P patches, D_enc encoder width, D token width,
N_K / N_V / N_U number of momentum / position / action tokens, A action dim, D_p proprio dim.
"""

from __future__ import annotations

import math
from typing import Any, Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

Tensor = torch.Tensor
ACTION_INJECTIONS = ("tokens", "adaln_zero")


def _mlp(in_dim: int, hidden_dim: int, out_dim: int, dropout: float = 0.0) -> nn.Sequential:
    return nn.Sequential(
        nn.Linear(in_dim, hidden_dim),
        nn.GELU(),
        nn.Dropout(dropout),
        nn.Linear(hidden_dim, out_dim),
    )


class _QueryPool(nn.Module):
    """Pools a token memory ``(B, M, D)`` into ``N`` tokens with learned queries."""

    def __init__(self, dim: int, num_queries: int, num_heads: int, mlp_ratio: float, dropout: float):
        super().__init__()
        self.queries = nn.Parameter(torch.randn(1, num_queries, dim))
        self.attn = nn.MultiheadAttention(dim, num_heads, dropout=dropout, batch_first=True)
        self.norm = nn.LayerNorm(dim)
        self.mlp = _mlp(dim, int(dim * mlp_ratio), dim, dropout)
        # Non-affine so the token scale is pinned and cannot shrink to cut the prediction loss.
        self.out_norm = nn.LayerNorm(dim, elementwise_affine=False)

    def forward(self, keys: Tensor, values: Optional[Tensor] = None) -> Tensor:
        """``keys`` decide where each query looks; ``values`` (default: ``keys``) are what it reads."""
        queries = self.queries.expand(keys.shape[0], -1, -1)
        x, _ = self.attn(queries, keys, keys if values is None else values, need_weights=False)
        x = x + self.mlp(self.norm(x))
        return self.out_norm(x)


class TokenExtractor(nn.Module):
    """Splits encoder features ``(B, T_in, P, D_enc)`` into ``Z_K`` and ``Z_V``.

    ``Z_V`` uses only the last frame. ``Z_K`` uses only the ``T_in - 1`` consecutive frame
    differences of the window (zeros when ``T_in == 1``), so a static scene always maps to
    the same momentum tokens.

    Frame differences are usually much smaller than the features themselves, so they are
    divided by ``diff_scale``, a running estimate of their RMS that is updated in training
    mode only. It is one scalar, so relative speeds between samples are preserved.

    With ``proprio_dim > 0`` the extractor also needs ``proprio`` ``(B, T_in, D_p)`` and appends one
    token to each stream (the last token; shapes ``(B, N_K + 1, D)`` and ``(B, N_V + 1, D)``). The
    ``Z_V`` token is made from the proprioception of the last frame alone. The ``Z_K`` token is made
    from the ``T_in - 1`` consecutive proprio differences (most recent first, zero-padded to
    ``max_history - 1``, zeros when ``T_in == 1``), divided by ``prop_diff_scale``, which is kept like
    ``diff_scale``.
    """

    def __init__(
        self,
        enc_dim: int,
        num_patches: int,
        dim: int = 128,
        num_k_tokens: int = 8,
        num_v_tokens: int = 8,
        num_heads: int = 4,
        mlp_ratio: float = 2.0,
        max_history: int = 8,
        dropout: float = 0.0,
        pos_init_std: float = 0.5,
        diff_scale_momentum: float = 0.99,
        proprio_dim: int = 0,
    ):
        super().__init__()
        if proprio_dim < 0:
            raise ValueError("proprio_dim must be >= 0")
        self.enc_dim = enc_dim
        self.num_patches = num_patches
        self.dim = dim
        self.num_k_tokens = num_k_tokens
        self.num_v_tokens = num_v_tokens
        self.max_history = max_history
        self.diff_scale_momentum = diff_scale_momentum
        self.proprio_dim = proprio_dim

        self.in_norm = nn.LayerNorm(enc_dim)
        self.v_proj = nn.Linear(enc_dim, dim)
        self.k_proj = nn.Linear(enc_dim, dim, bias=False)
        # Comparable in scale to the projected features, so tokens carry location from the start.
        self.v_patch_pos = nn.Parameter(torch.randn(1, num_patches, dim) * pos_init_std)
        self.k_patch_pos = nn.Parameter(torch.randn(1, num_patches, dim) * pos_init_std)
        # Index 0 is the most recent frame difference.
        self.k_time_emb = nn.Parameter(torch.randn(max(max_history - 1, 1), dim) * pos_init_std)
        self.v_pool = _QueryPool(dim, num_v_tokens, num_heads, mlp_ratio, dropout)
        self.k_pool = _QueryPool(dim, num_k_tokens, num_heads, mlp_ratio, dropout)
        self.register_buffer("diff_scale", torch.ones(()))
        self.register_buffer("diff_scale_ready", torch.zeros((), dtype=torch.bool))
        # Created last and only when used, so a model without proprio keeps its parameters and initialisation.
        if proprio_dim > 0:
            self.v_prop = _mlp(proprio_dim, dim, dim)
            self.k_prop = _mlp(proprio_dim * max(max_history - 1, 1), dim, dim)
            self.prop_norm = nn.LayerNorm(dim, elementwise_affine=False)
            self.register_buffer("prop_diff_scale", torch.ones(()))
            self.register_buffer("prop_diff_scale_ready", torch.zeros((), dtype=torch.bool))

    @torch.no_grad()
    def _update_diff_scale(self, diff: Tensor) -> None:
        rms = diff.float().pow(2).mean().sqrt()
        if not torch.isfinite(rms) or rms <= 0:
            return
        if self.diff_scale_ready:
            self.diff_scale.lerp_(rms, 1.0 - self.diff_scale_momentum)
        else:
            self.diff_scale.copy_(rms)
            self.diff_scale_ready.fill_(True)

    @torch.no_grad()
    def _update_prop_diff_scale(self, diff: Tensor) -> None:
        rms = diff.float().pow(2).mean().sqrt()
        if not torch.isfinite(rms) or rms <= 0:
            return
        if self.prop_diff_scale_ready:
            self.prop_diff_scale.lerp_(rms, 1.0 - self.diff_scale_momentum)
        else:
            self.prop_diff_scale.copy_(rms)
            self.prop_diff_scale_ready.fill_(True)

    def _proprio_tokens(self, proprio: Tensor) -> Tuple[Tensor, Tensor]:
        """``proprio`` ``(B, T_in, D_p)`` -> the proprio tokens of ``Z_K`` and ``Z_V``, each ``(B, 1, D)``."""
        batch, t_in = proprio.shape[:2]
        proprio = proprio.to(self.v_prop[0].weight.dtype)
        v_token = self.prop_norm(self.v_prop(proprio[:, -1]))
        slots = max(self.max_history - 1, 1)
        if t_in > 1:
            diff = proprio[:, 1:] - proprio[:, :-1]
            if self.training:
                self._update_prop_diff_scale(diff)
            diff = (diff / self.prop_diff_scale.clamp_min(1e-6)).flip(1)  # index 0: the most recent difference
            if diff.shape[1] < slots:
                diff = torch.cat([diff, diff.new_zeros(batch, slots - diff.shape[1], self.proprio_dim)], dim=1)
        else:
            diff = proprio.new_zeros(batch, slots, self.proprio_dim)
        k_token = self.prop_norm(self.k_prop(diff.flatten(1)))
        return k_token[:, None], v_token[:, None]

    def forward(self, feats: Tensor, proprio: Optional[Tensor] = None) -> Tuple[Tensor, Tensor]:
        if feats.dim() != 4:
            raise ValueError(f"expected features (B, T_in, P, D_enc), got {tuple(feats.shape)}")
        _, t_in, num_patches, enc_dim = feats.shape
        if num_patches != self.num_patches or enc_dim != self.enc_dim:
            raise ValueError(
                f"expected P={self.num_patches}, D_enc={self.enc_dim}, got P={num_patches}, D_enc={enc_dim}"
            )
        if t_in > self.max_history:
            raise ValueError(f"T_in={t_in} exceeds max_history={self.max_history}")
        if self.proprio_dim > 0:
            expected = (feats.shape[0], t_in, self.proprio_dim)
            if proprio is None:
                raise ValueError(f"this extractor uses proprio: pass proprio of shape (B, T_in, D_p) = {expected}")
            if tuple(proprio.shape) != expected:
                raise ValueError(f"expected proprio (B, T_in, D_p) = {expected}, got {tuple(proprio.shape)}")
        elif proprio is not None:
            raise ValueError("proprio was passed to an extractor built without proprio (proprio_dim=0)")

        x = self.in_norm(feats)
        z_v = self.v_pool(self.v_proj(x[:, -1]) + self.v_patch_pos)

        if t_in > 1:
            diff = x[:, 1:] - x[:, :-1]
            if self.training:
                self._update_diff_scale(diff)
            diff = diff / self.diff_scale.clamp_min(1e-6)
        else:
            diff = torch.zeros_like(x)
        time_emb = self.k_time_emb[: diff.shape[1]].flip(0)
        # Location and time only steer the attention; the tokens read pure motion content, so
        # the constant embeddings cannot drown the (small) differences.
        motion = self.k_proj(diff)
        keys = motion + self.k_patch_pos.unsqueeze(1) + time_emb[None, :, None, :]
        z_k = self.k_pool(keys.flatten(1, 2), motion.flatten(1, 2))
        if self.proprio_dim > 0:
            k_token, v_token = self._proprio_tokens(proprio)
            z_k = torch.cat([z_k, k_token.to(z_k.dtype)], dim=1)
            z_v = torch.cat([z_v, v_token.to(z_v.dtype)], dim=1)
        return z_k, z_v

    def extract_from_pair(
        self,
        feat_prev: Tensor,
        feat_curr: Tensor,
        proprio_prev: Optional[Tensor] = None,
        proprio_curr: Optional[Tensor] = None,
    ) -> Tuple[Tensor, Tensor]:
        """Tokens from two consecutive frames, each ``(B, P, D_enc)`` (and their proprio, each ``(B, D_p)``)."""
        if (proprio_prev is None) != (proprio_curr is None):
            raise ValueError("pass the proprio of both frames or of neither")
        proprio = None if proprio_prev is None else torch.stack([proprio_prev, proprio_curr], dim=1)
        return self.forward(torch.stack([feat_prev, feat_curr], dim=1), proprio)


class CrossAttentionBlock(nn.Module):
    """Pre-LN cross-attention followed by an MLP, without any skip connection.

    The output is an update direction; the surrounding leapfrog step applies it to the
    state. The last linear layer starts near zero so the initial step is close to identity.
    """

    def __init__(
        self,
        dim: int,
        num_heads: int = 4,
        mlp_ratio: float = 4.0,
        dropout: float = 0.0,
        out_init_std: float = 1e-3,
    ):
        super().__init__()
        self.norm_query = nn.LayerNorm(dim)
        self.norm_context = nn.LayerNorm(dim)
        self.attn = nn.MultiheadAttention(dim, num_heads, dropout=dropout, batch_first=True)
        self.norm_mlp = nn.LayerNorm(dim)
        self.mlp = _mlp(dim, int(dim * mlp_ratio), dim, dropout)
        nn.init.normal_(self.mlp[-1].weight, std=out_init_std)
        nn.init.zeros_(self.mlp[-1].bias)
        self.dim = dim
        self.cond_dim = 0

    def enable_conditioning(self, cond_dim: int) -> None:
        """AdaLN-Zero: a conditioning vector ``c`` ``(B, cond_dim)`` modulates the three LayerNorms
        (``(1 + dgamma(c)) * norm(x) + dbeta(c)``) and gates the attention output and the MLP output with
        ``alpha(c)`` (per channel). The linear layer that produces all of them starts at zero, so the block's
        output is zero until training moves the gates. Called after the other modules exist, so they keep their
        initialisation."""
        if cond_dim < 1:
            raise ValueError("cond_dim must be >= 1")
        self.cond_dim = cond_dim
        self.cond_proj = nn.Sequential(nn.SiLU(), nn.Linear(cond_dim, 8 * self.dim))
        nn.init.zeros_(self.cond_proj[-1].weight)
        nn.init.zeros_(self.cond_proj[-1].bias)

    def forward(self, query: Tensor, context: Tensor, cond: Optional[Tensor] = None) -> Tensor:
        if self.cond_dim == 0:
            if cond is not None:
                raise ValueError("a conditioning vector was passed to a block built without conditioning")
            ctx = self.norm_context(context)
            attended, _ = self.attn(self.norm_query(query), ctx, ctx, need_weights=False)
            return self.mlp(self.norm_mlp(attended))
        if cond is None:
            raise ValueError("this block is conditioned (AdaLN-Zero): pass cond of shape (B, cond_dim)")
        g_q, b_q, g_c, b_c, g_m, b_m, a_attn, a_mlp = self.cond_proj(cond).unsqueeze(1).chunk(8, dim=-1)
        ctx = (1.0 + g_c) * self.norm_context(context) + b_c
        attended, _ = self.attn((1.0 + g_q) * self.norm_query(query) + b_q, ctx, ctx, need_weights=False)
        attended = a_attn * attended
        return a_mlp * self.mlp((1.0 + g_m) * self.norm_mlp(attended) + b_m)


class SelfAttentionBlock(nn.Module):
    """Pre-norm self-attention block with residual connections: ``x + attn(norm(x))``, then ``x + mlp(norm(x))``.

    The output projection of the attention and the last linear layer of the MLP start near zero, so the block is
    close to the identity at initialisation (as the leapfrog step it is inserted into)."""

    def __init__(self, dim: int, num_heads: int = 4, mlp_ratio: float = 4.0, dropout: float = 0.0,
                 out_init_std: float = 1e-3):
        super().__init__()
        self.norm_attn = nn.LayerNorm(dim)
        self.attn = nn.MultiheadAttention(dim, num_heads, dropout=dropout, batch_first=True)
        self.norm_mlp = nn.LayerNorm(dim)
        self.mlp = _mlp(dim, int(dim * mlp_ratio), dim, dropout)
        nn.init.normal_(self.attn.out_proj.weight, std=out_init_std)
        nn.init.zeros_(self.attn.out_proj.bias)
        nn.init.normal_(self.mlp[-1].weight, std=out_init_std)
        nn.init.zeros_(self.mlp[-1].bias)

    def forward(self, x: Tensor) -> Tensor:
        y = self.norm_attn(x)
        attended, _ = self.attn(y, y, y, need_weights=False)
        x = x + attended
        return x + self.mlp(self.norm_mlp(x))


class LeapfrogCrossAttentionStep(nn.Module):
    """One ``dt`` step made of ``num_substeps`` kick-drift-kick sub-steps.

    With ``delta = dt / num_substeps``, each sub-step is::

        Z_K_mid  = Z_K - 0.5 * delta * force(Z_K attends [Z_V, U])
        Z_V_next = Z_V + delta * velocity(Z_V attends Z_K_mid)
        Z_K_next = (1 - gamma) * Z_K_mid - 0.5 * delta * force(Z_K_mid attends [Z_V_next, U])

    Both kicks share ``force_block``. The action tokens ``U`` reach ``Z_V`` only through
    ``Z_K_mid``. ``gamma`` is applied once per sub-step.

    With ``cond_dim > 0`` the force block is conditioned on a vector ``cond`` (AdaLN-Zero) instead of reading
    action tokens; the velocity block is never conditioned. With ``v_self_attention_layers > 0`` the drift is
    followed by ``Z_V_next = self_attn(Z_V_next)`` (before the second kick reads it).
    """

    def __init__(
        self,
        dim: int,
        num_heads: int = 4,
        mlp_ratio: float = 4.0,
        dropout: float = 0.0,
        dt: float = 1.0,
        num_substeps: int = 1,
        damping: bool = False,
        gamma_init: float = 0.01,
        cond_dim: int = 0,
        v_self_attention_layers: int = 0,
    ):
        super().__init__()
        if num_substeps < 1:
            raise ValueError("num_substeps must be >= 1")
        if v_self_attention_layers < 0:
            raise ValueError("v_self_attention_layers must be >= 0")
        self.dt = dt
        self.num_substeps = num_substeps
        self.damping = damping
        self.force_block = CrossAttentionBlock(dim, num_heads, mlp_ratio, dropout)
        self.velocity_block = CrossAttentionBlock(dim, num_heads, mlp_ratio, dropout)
        if damping:
            self.raw_gamma = nn.Parameter(torch.tensor(math.log(gamma_init / (1.0 - gamma_init))))
        # Created last and only when used, so the default model keeps its modules and initialisation.
        self.v_self_attention_layers = v_self_attention_layers
        if cond_dim > 0:
            self.force_block.enable_conditioning(cond_dim)
        if v_self_attention_layers > 0:
            self.v_self_attn = nn.ModuleList(
                [SelfAttentionBlock(dim, num_heads, mlp_ratio, dropout) for _ in range(v_self_attention_layers)]
            )

    @property
    def gamma(self):
        return torch.sigmoid(self.raw_gamma) if self.damping else 0.0

    @staticmethod
    def _force_context(z_v: Tensor, u: Optional[Tensor]) -> Tensor:
        return z_v if u is None else torch.cat([z_v, u], dim=1)

    def forward(
        self, z_k: Tensor, z_v: Tensor, u: Optional[Tensor] = None, cond: Optional[Tensor] = None
    ) -> Tuple[Tensor, Tensor]:
        delta = self.dt / self.num_substeps
        gamma = self.gamma
        for _ in range(self.num_substeps):
            z_k_mid = z_k - 0.5 * delta * self.force_block(z_k, self._force_context(z_v, u), cond)
            z_v = z_v + delta * self.velocity_block(z_v, z_k_mid)
            if self.v_self_attention_layers > 0:
                for block in self.v_self_attn:
                    z_v = block(z_v)
            z_k = (1.0 - gamma) * z_k_mid - 0.5 * delta * self.force_block(
                z_k_mid, self._force_context(z_v, u), cond
            )
        return z_k, z_v


class SymplecticCrossAttentionPredictor(nn.Module):
    """Action-conditioned latent dynamics built on :class:`LeapfrogCrossAttentionStep`."""

    def __init__(
        self,
        dim: int,
        action_dim: int,
        num_heads: int = 4,
        mlp_ratio: float = 4.0,
        dropout: float = 0.0,
        dt: float = 1.0,
        num_substeps: int = 1,
        damping: bool = False,
        num_action_tokens: int = 1,
        action_injection: str = "tokens",
        v_self_attention_layers: int = 0,
    ):
        super().__init__()
        if action_injection not in ACTION_INJECTIONS:
            raise ValueError(f"action_injection must be one of {ACTION_INJECTIONS}, got {action_injection!r}")
        self.dim = dim
        self.action_dim = action_dim
        self.num_action_tokens = num_action_tokens
        self.action_injection = action_injection
        self.action_encoder = _mlp(action_dim, dim, dim * num_action_tokens)
        if action_injection == "tokens" and v_self_attention_layers == 0:
            # The call of experiments 024-027, kept as it was.
            self.step = LeapfrogCrossAttentionStep(
                dim, num_heads, mlp_ratio, dropout, dt=dt, num_substeps=num_substeps, damping=damping
            )
        else:
            self.step = LeapfrogCrossAttentionStep(
                dim, num_heads, mlp_ratio, dropout, dt=dt, num_substeps=num_substeps, damping=damping,
                cond_dim=dim * num_action_tokens if action_injection == "adaln_zero" else 0,
                v_self_attention_layers=v_self_attention_layers,
            )

    def encode_action(self, action: Tensor) -> Tensor:
        """``(B, A)`` -> action tokens ``U`` of shape ``(B, N_U, D)``."""
        return self.action_encoder(action).unflatten(-1, (self.num_action_tokens, self.dim))

    def forward(self, z_k: Tensor, z_v: Tensor, action: Tensor) -> Tuple[Tensor, Tensor]:
        if self.action_injection == "adaln_zero":
            # The action embedding (B, D * N_U) conditions the force block; no action tokens in its context.
            return self.step(z_k, z_v, None, self.action_encoder(action))
        return self.step(z_k, z_v, self.encode_action(action))

    def rollout(self, z_k_init: Tensor, z_v_init: Tensor, actions: Tensor) -> Tuple[Tensor, Tensor]:
        """Applies ``actions`` ``(B, T, A)`` in order.

        Returns the states after each step, ``(B, T, N_K, D)`` and ``(B, T, N_V, D)``; the
        initial state is not included.
        """
        if actions.dim() != 3:
            raise ValueError(f"expected actions (B, T, A), got {tuple(actions.shape)}")
        z_k, z_v = z_k_init, z_v_init
        k_seq, v_seq = [], []
        for t in range(actions.shape[1]):
            z_k, z_v = self.forward(z_k, z_v, actions[:, t])
            k_seq.append(z_k)
            v_seq.append(z_v)
        return torch.stack(k_seq, dim=1), torch.stack(v_seq, dim=1)


class LeHamiCrossLoss(nn.Module):
    """Training objective over a rollout of ``(Z_K, Z_V)`` against extracted target tokens.

    * ``loss_pred``: horizon-weighted MSE of predicted vs. target tokens for both streams.
    * ``loss_nce``: symmetric InfoNCE per rollout step; the positives are the same
      trajectory's target tokens and the negatives are the other batch elements. Gradients
      flow into the targets here, which is what keeps the extractor from collapsing.
    * ``loss_cross``: consistency between the two streams' dynamics. The momentum summary
      must be predictable from the predicted position change ``Z_V[t] - Z_V[t-1]``, and the
      target position change must be predictable from the predicted momentum (token-mean
      summaries, two small heads).
    * ``loss_orth``: mean squared cross-correlation between token-mean ``Z_K`` and ``Z_V``.
    * ``loss_proprio`` (only when ``proprio_pred`` and ``proprio_tgt`` are passed): horizon-weighted MSE
      of the proprioception read from the predicted state against the real one, at every rollout step;
      added with ``proprio_weight``.

    With ``detach_targets`` the regression targets of ``loss_pred`` and ``loss_cross`` are
    stop-gradient. ``loss_pred`` still reaches the extractor through the initial tokens and,
    on its own, pulls it towards tokens that do not change over time; ``nce_weight`` has to
    be large enough to counter that.
    """

    def __init__(
        self,
        dim: int,
        pred_weight: float = 1.0,
        nce_weight: float = 1.0,
        cross_weight: float = 0.1,
        orth_weight: float = 0.01,
        k_weight: float = 1.0,
        v_weight: float = 1.0,
        temperature: float = 0.1,
        horizon_discount: float = 1.0,
        detach_targets: bool = True,
        proprio_weight: float = 1.0,
    ):
        super().__init__()
        self.proprio_weight = proprio_weight
        self.pred_weight = pred_weight
        self.nce_weight = nce_weight
        self.cross_weight = cross_weight
        self.orth_weight = orth_weight
        self.k_weight = k_weight
        self.v_weight = v_weight
        self.temperature = temperature
        self.horizon_discount = horizon_discount
        self.detach_targets = detach_targets
        self.k_from_dv = _mlp(dim, dim, dim)
        self.dv_from_k = _mlp(dim, dim, dim)

    def _horizon_mse(self, pred: Tensor, target: Tensor) -> Tensor:
        per_step = (pred - target).pow(2).mean(dim=(0, 2, 3))
        weights = self.horizon_discount ** torch.arange(
            per_step.shape[0], device=pred.device, dtype=pred.dtype
        )
        return (per_step * weights).sum() / weights.sum()

    def _info_nce(self, pred: Tensor, target: Tensor) -> Tensor:
        batch, steps = pred.shape[:2]
        if batch < 2:
            return pred.new_zeros(())
        p = F.normalize(pred.flatten(2), dim=-1).transpose(0, 1)
        g = F.normalize(target.flatten(2), dim=-1).transpose(0, 1)
        logits = torch.bmm(p, g.transpose(1, 2)) / self.temperature
        labels = torch.arange(batch, device=pred.device).repeat(steps)
        forward = F.cross_entropy(logits.reshape(steps * batch, batch), labels)
        backward = F.cross_entropy(logits.transpose(1, 2).reshape(steps * batch, batch), labels)
        return 0.5 * (forward + backward)

    def _cross_consistency(
        self, z_k_pred: Tensor, z_v_pred: Tensor, z_k_tgt: Tensor, z_v_tgt: Tensor, z_v_init: Optional[Tensor]
    ) -> Tensor:
        if z_v_init is None:
            if z_v_pred.shape[1] < 2:
                return z_v_pred.new_zeros(())
            dv_pred = z_v_pred[:, 1:] - z_v_pred[:, :-1]
            dv_tgt = z_v_tgt[:, 1:] - z_v_tgt[:, :-1]
            z_k_pred, z_k_tgt = z_k_pred[:, 1:], z_k_tgt[:, 1:]
        else:
            init = z_v_init.unsqueeze(1)
            init_tgt = init.detach() if self.detach_targets else init
            dv_pred = z_v_pred - torch.cat([init, z_v_pred[:, :-1]], dim=1)
            dv_tgt = z_v_tgt - torch.cat([init_tgt, z_v_tgt[:, :-1]], dim=1)
        k_from_dv = F.mse_loss(self.k_from_dv(dv_pred.mean(dim=2)), z_k_tgt.mean(dim=2))
        dv_from_k = F.mse_loss(self.dv_from_k(z_k_pred.mean(dim=2)), dv_tgt.mean(dim=2))
        return 0.5 * (k_from_dv + dv_from_k)

    @staticmethod
    def _decorrelation(z_k: Tensor, z_v: Tensor, eps: float = 1e-4) -> Tensor:
        k = z_k.mean(dim=2).flatten(0, 1)
        v = z_v.mean(dim=2).flatten(0, 1)
        n = k.shape[0]
        if n < 2:
            return z_k.new_zeros(())
        k = (k - k.mean(dim=0)) / (k.std(dim=0) + eps)
        v = (v - v.mean(dim=0)) / (v.std(dim=0) + eps)
        return (k.T @ v / (n - 1)).pow(2).mean()

    def forward(
        self,
        z_k_pred: Tensor,
        z_v_pred: Tensor,
        z_k_tgt: Tensor,
        z_v_tgt: Tensor,
        z_v_init: Optional[Tensor] = None,
        proprio_pred: Optional[Tensor] = None,
        proprio_tgt: Optional[Tensor] = None,
    ) -> Dict[str, Tensor]:
        """Predictions and targets are ``(B, T, N, D)``; ``z_v_init`` is ``(B, N_V, D)``; ``proprio_pred`` and
        ``proprio_tgt`` (both or neither) are ``(B, T, D_p)``."""
        if (proprio_pred is None) != (proprio_tgt is None):
            raise ValueError("pass both proprio_pred and proprio_tgt, or neither")
        z_k_pred, z_v_pred = z_k_pred.float(), z_v_pred.float()
        z_k_tgt, z_v_tgt = z_k_tgt.float(), z_v_tgt.float()
        if z_v_init is not None:
            z_v_init = z_v_init.float()
        reg_k = z_k_tgt.detach() if self.detach_targets else z_k_tgt
        reg_v = z_v_tgt.detach() if self.detach_targets else z_v_tgt

        loss_pred_k = self._horizon_mse(z_k_pred, reg_k)
        loss_pred_v = self._horizon_mse(z_v_pred, reg_v)
        loss_pred = self.k_weight * loss_pred_k + self.v_weight * loss_pred_v
        loss_nce = 0.5 * (self._info_nce(z_k_pred, z_k_tgt) + self._info_nce(z_v_pred, z_v_tgt))
        loss_cross = self._cross_consistency(z_k_pred, z_v_pred, reg_k, reg_v, z_v_init)
        loss_orth = self._decorrelation(z_k_pred, z_v_pred)

        loss = (
            self.pred_weight * loss_pred
            + self.nce_weight * loss_nce
            + self.cross_weight * loss_cross
            + self.orth_weight * loss_orth
        )
        out = {
            "loss": loss,
            "loss_pred": loss_pred,
            "loss_pred_k": loss_pred_k,
            "loss_pred_v": loss_pred_v,
            "loss_nce": loss_nce,
            "loss_cross": loss_cross,
            "loss_orth": loss_orth,
        }
        if proprio_pred is not None:
            per_step = (proprio_pred.float() - proprio_tgt.float()).pow(2).mean(dim=(0, 2))
            weights = self.horizon_discount ** torch.arange(
                per_step.shape[0], device=per_step.device, dtype=per_step.dtype
            )
            loss_proprio = (per_step * weights).sum() / weights.sum()
            out["loss"] = loss + self.proprio_weight * loss_proprio
            out["loss_proprio"] = loss_proprio
        return out


class LeHamiWorldModel(nn.Module):
    """Encoder (optional) + :class:`TokenExtractor` + predictor + loss.

    Without an ``encoder`` the observations are pre-extracted features
    ``(B, T, P, D_enc)``. With one, observations are ``(B, T, *frame_shape)`` and the
    encoder must map ``(B * T, *frame_shape)`` to ``(B * T, P, D_enc)``.

    ``history`` is ``T_in``, the number of frames used to extract one state. In a batch,
    ``actions[:, t]`` is the action applied between frames ``t`` and ``t + 1``.
    ``static_init_prob`` trains part of each batch from a single-frame start (see
    :meth:`rollout_with_targets`).

    ``proprio_dim > 0`` switches proprioception on: every method that extracts tokens then needs
    ``proprio`` ``(B, T, D_p)`` aligned with the frames (a missing one is an error), each stream carries
    one more token (the last one), and ``proprio_head`` reads the proprioception from the proprio token
    of ``Z_V`` (:meth:`read_proprio`), which the loss compares with the real one at every rollout step.
    With ``proprio_dim == 0`` (default) a ``proprio`` that is passed in is dropped, so batches that
    always carry one work with either kind of model.
    """

    def __init__(
        self,
        enc_dim: int,
        num_patches: int,
        action_dim: int,
        dim: int = 128,
        num_k_tokens: int = 8,
        num_v_tokens: int = 8,
        num_heads: int = 4,
        mlp_ratio: float = 4.0,
        dropout: float = 0.0,
        history: int = 2,
        rollout_horizon: int = 4,
        dt: float = 1.0,
        num_substeps: int = 1,
        damping: bool = False,
        num_action_tokens: int = 1,
        static_init_prob: float = 0.0,
        loss_kwargs: Optional[Dict[str, Any]] = None,
        encoder: Optional[nn.Module] = None,
        freeze_encoder: bool = True,
        proprio_dim: int = 0,
        action_injection: str = "tokens",
        v_self_attention_layers: int = 0,
    ):
        super().__init__()
        if history < 1:
            raise ValueError("history must be >= 1")
        if action_injection not in ACTION_INJECTIONS:
            raise ValueError(f"action_injection must be one of {ACTION_INJECTIONS}, got {action_injection!r}")
        if int(v_self_attention_layers) != v_self_attention_layers or v_self_attention_layers < 0:
            raise ValueError("v_self_attention_layers must be an integer >= 0")
        if not 0.0 <= static_init_prob <= 1.0:
            raise ValueError("static_init_prob must be in [0, 1]")
        if proprio_dim < 0:
            raise ValueError("proprio_dim must be >= 0")
        # Everything needed to rebuild the model from a checkpoint, except the encoder.
        self.config: Dict[str, Any] = dict(
            enc_dim=enc_dim,
            num_patches=num_patches,
            action_dim=action_dim,
            dim=dim,
            num_k_tokens=num_k_tokens,
            num_v_tokens=num_v_tokens,
            num_heads=num_heads,
            mlp_ratio=mlp_ratio,
            dropout=dropout,
            history=history,
            rollout_horizon=rollout_horizon,
            dt=dt,
            num_substeps=num_substeps,
            damping=damping,
            num_action_tokens=num_action_tokens,
            static_init_prob=static_init_prob,
            loss_kwargs=dict(loss_kwargs or {}),
            proprio_dim=proprio_dim,
            action_injection=action_injection,
            v_self_attention_layers=int(v_self_attention_layers),
        )
        self.history = history
        self.rollout_horizon = rollout_horizon
        self.action_dim = action_dim
        self.static_init_prob = static_init_prob
        self.proprio_dim = proprio_dim

        self.encoder = encoder
        self.freeze_encoder = freeze_encoder
        if encoder is not None and freeze_encoder:
            encoder.requires_grad_(False)
            encoder.eval()

        self.token_extractor = TokenExtractor(
            enc_dim,
            num_patches,
            dim=dim,
            num_k_tokens=num_k_tokens,
            num_v_tokens=num_v_tokens,
            num_heads=num_heads,
            max_history=max(history, 2),
            dropout=dropout,
            proprio_dim=proprio_dim,
        )
        self.predictor = SymplecticCrossAttentionPredictor(
            dim,
            action_dim,
            num_heads=num_heads,
            mlp_ratio=mlp_ratio,
            dropout=dropout,
            dt=dt,
            num_substeps=num_substeps,
            damping=damping,
            num_action_tokens=num_action_tokens,
            action_injection=action_injection,
            v_self_attention_layers=int(v_self_attention_layers),
        )
        self.loss_fn = LeHamiCrossLoss(dim, **(loss_kwargs or {}))
        if proprio_dim > 0:  # after every other module, see TokenExtractor
            self.proprio_head = _mlp(dim, dim, proprio_dim)

    def train(self, mode: bool = True) -> "LeHamiWorldModel":
        super().train(mode)
        if self.encoder is not None and self.freeze_encoder:
            self.encoder.eval()
        return self

    def encode_features(self, obs: Tensor) -> Tensor:
        """Observations ``(B, T, ...)`` -> encoder features ``(B, T, P, D_enc)``."""
        if self.encoder is None:
            return obs
        batch, steps = obs.shape[:2]
        with torch.set_grad_enabled(not self.freeze_encoder and torch.is_grad_enabled()):
            feats = self.encoder(obs.flatten(0, 1))
        if feats.dim() != 3:
            raise ValueError(f"encoder must return (B * T, P, D_enc), got {tuple(feats.shape)}")
        return feats.unflatten(0, (batch, steps))

    def _used_proprio(self, proprio: Optional[Tensor]) -> Optional[Tensor]:
        """``proprio`` for a model with proprio (required), None for one without (whatever was passed)."""
        if self.proprio_dim == 0:
            return None
        if proprio is None:
            raise ValueError(f"this model uses proprio (proprio_dim={self.proprio_dim}) but none was passed")
        return proprio

    def encode_tokens(self, obs: Tensor, proprio: Optional[Tensor] = None) -> Tuple[Tensor, Tensor]:
        """A window of ``T_in`` observations (and their proprio) -> ``(Z_K, Z_V)`` for its last frame."""
        return self.token_extractor(self.encode_features(obs), self._used_proprio(proprio))

    def visual_tokens(self, z: Tensor) -> Tensor:
        """``Z_K`` or ``Z_V`` ``(..., N, D)`` without the proprio token (unchanged for a model without proprio)."""
        return z[..., :-1, :] if self.proprio_dim > 0 else z

    def read_proprio(self, z_v: Tensor) -> Tensor:
        """The proprioception ``(..., D_p)`` read from the proprio token of ``Z_V`` ``(..., N_V + 1, D)``."""
        if self.proprio_dim == 0:
            raise ValueError("this model was built without proprio (proprio_dim=0)")
        return self.proprio_head(z_v[..., -1, :])

    def predict_step(self, z_k: Tensor, z_v: Tensor, action: Tensor) -> Tuple[Tensor, Tensor]:
        return self.predictor(z_k, z_v, action)

    def rollout(self, z_k_init: Tensor, z_v_init: Tensor, actions: Tensor) -> Tuple[Tensor, Tensor]:
        return self.predictor.rollout(z_k_init, z_v_init, actions)

    def checkpoint_state(self) -> Dict[str, Tensor]:
        """The state dict without the weights of a frozen encoder, which the checkpoint does not need."""
        skip = self.encoder is not None and self.freeze_encoder
        return {k: v for k, v in self.state_dict().items() if not (skip and k.startswith("encoder."))}

    def load_checkpoint_state(self, state: Dict[str, Tensor]) -> None:
        """Loads :meth:`checkpoint_state`; only the weights of a frozen encoder may be absent."""
        missing, unexpected = self.load_state_dict(state, strict=False)
        frozen = self.encoder is not None and self.freeze_encoder
        missing = [k for k in missing if not (frozen and k.startswith("encoder."))]
        if missing or unexpected:
            raise RuntimeError(f"checkpoint does not match the model: missing {missing}, unexpected {unexpected}")

    def rollout_with_targets(
        self,
        obs: Tensor,
        actions: Tensor,
        horizon: Optional[int] = None,
        static_init: Optional[bool] = None,
        proprio: Optional[Tensor] = None,
    ) -> Dict[str, Tensor]:
        """Rolls out from the first ``T_in`` frames and extracts the matching target tokens.

        Step ``h`` (1-based) of the rollout is compared with the tokens of the window that
        ends at frame ``T_in - 1 + h``. The horizon is clipped to what the sequence allows.

        With ``static_init`` the rollout starts from the ``Z_K`` of a single frame (frame
        ``T_in - 1`` alone, no motion information), which is all a planner has when it is given
        one start image. The targets are unchanged. If ``static_init`` is None, a model in
        training mode does this for a random ``static_init_prob`` share of the batch.

        A model with proprio needs ``proprio`` ``(B, T_total, D_p)`` (one row per frame of ``obs``); every
        window is extracted with the proprio of its frames. The result then also has ``proprio_pred``
        ``(B, H, D_p)`` (read from the predicted ``Z_V``), ``proprio_tgt`` (the proprio of frames
        ``T_in .. T_in + H - 1``) and ``proprio_init`` (the proprio of frame ``T_in - 1``).
        """
        feats = self.encode_features(obs)
        proprio = self._used_proprio(proprio)
        if proprio is not None and tuple(proprio.shape[:2]) != tuple(feats.shape[:2]):
            raise ValueError(
                f"proprio {tuple(proprio.shape)} does not match the {feats.shape[0]} x {feats.shape[1]} frames"
            )
        t_in = self.history
        requested = self.rollout_horizon if horizon is None else horizon
        horizon = min(requested, feats.shape[1] - t_in, actions.shape[1] - (t_in - 1))
        if horizon < 1:
            raise ValueError(
                f"sequence too short: {feats.shape[1]} frames and {actions.shape[1]} actions "
                f"for history={t_in}"
            )
        windows = torch.stack([feats[:, h : h + t_in] for h in range(horizon + 1)], dim=1)
        proprio_windows = None
        if proprio is not None:
            proprio_windows = torch.stack([proprio[:, h : h + t_in] for h in range(horizon + 1)], dim=1).flatten(0, 1)
        z_k_all, z_v_all = self.token_extractor(windows.flatten(0, 1), proprio_windows)
        z_k_all = z_k_all.unflatten(0, (feats.shape[0], horizon + 1))
        z_v_all = z_v_all.unflatten(0, (feats.shape[0], horizon + 1))
        z_k_init, z_v_init = z_k_all[:, 0], z_v_all[:, 0]
        if static_init is None:
            prob = self.static_init_prob if self.training else 0.0
        else:
            prob = float(static_init)
        if t_in > 1 and prob > 0:
            static = torch.rand(feats.shape[0], device=feats.device) < prob
            z_k_static, _ = self.token_extractor(
                feats[:, t_in - 1 : t_in], None if proprio is None else proprio[:, t_in - 1 : t_in]
            )
            z_k_init = torch.where(static[:, None, None], z_k_static.to(z_k_init.dtype), z_k_init)
        z_k_pred, z_v_pred = self.rollout(z_k_init, z_v_init, actions[:, t_in - 1 : t_in - 1 + horizon])
        out = {
            "z_k_init": z_k_init,
            "z_v_init": z_v_init,
            "z_k_pred": z_k_pred,
            "z_v_pred": z_v_pred,
            "z_k_tgt": z_k_all[:, 1:],
            "z_v_tgt": z_v_all[:, 1:],
        }
        if proprio is not None:
            out["proprio_pred"] = self.read_proprio(z_v_pred)
            out["proprio_tgt"] = proprio[:, t_in : t_in + horizon]
            out["proprio_init"] = proprio[:, t_in - 1]
        return out

    def compute_loss(self, batch: Dict[str, Tensor], horizon: Optional[int] = None) -> Dict[str, Tensor]:
        """``batch`` needs ``"obs"`` ``(B, T_total, ...)`` and ``"actions"`` ``(B, >= T_total - 1, A)``; a model
        with proprio also needs ``"proprio"`` ``(B, T_total, D_p)`` (ignored by a model without)."""
        out = self.rollout_with_targets(batch["obs"], batch["actions"], horizon, proprio=batch.get("proprio"))
        return self.loss_fn(
            out["z_k_pred"], out["z_v_pred"], out["z_k_tgt"], out["z_v_tgt"], z_v_init=out["z_v_init"],
            proprio_pred=out.get("proprio_pred"), proprio_tgt=out.get("proprio_tgt"),
        )

    def forward(self, batch: Dict[str, Tensor]) -> Dict[str, Tensor]:
        return self.compute_loss(batch)
