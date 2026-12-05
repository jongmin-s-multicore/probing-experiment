"""Anchor tokens on top of the (unmodified) DINO-WM ViTPredictor, plus the 017 losses. torch only.

FINDING (verified from the branch source ~/acwm_phys_src/models/vit.py, 2026-11-18): the branch predictor does NOT accept a variable token count.
  - ViTPredictor.forward adds self.pos_embedding[:, :n] (shape (1, num_frames*num_patches, dim)): n > 196*num_hist -> shape mismatch.
  - Attention.__init__ builds self.bias = generate_mask_matrix(NUM_PATCHES, NUM_FRAMES).to('cuda') (module-level globals) and forward slices bias[:, :, :T, :T]:
    T > 196*num_hist breaks masked_fill. (It also hard-codes .to('cuda'), so the branch predictor cannot even be constructed on a CPU-only machine.)
So anchor variants run the SAME layers (same weights, same ordering as Transformer.forward) through `attn_forward` below, which takes an explicit key padding mask
instead of the global bias. With num_hist = 1 the branch mask is all ones, so with K = 0 anchors and no padding the output equals the branch predictor
(selftest compares them when the branch checkout is importable)."""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

P_TOK = 196
D_VIS = 384


def fourier_encode(xy, n_freq):
    """xy (...,2) in [0,1] -> (..., 4*n_freq + 2): [x, y, sin(pi 2^k x), cos(..), sin(pi 2^k y), cos(..)]."""
    freqs = (2.0 ** torch.arange(n_freq, device=xy.device, dtype=xy.dtype)) * math.pi
    ang = xy[..., None] * freqs                      # (...,2,F)
    return torch.cat([xy, torch.sin(ang).flatten(-2), torch.cos(ang).flatten(-2)], -1)


def sample_features(z_vis, pos, grid=14):
    """Bilinear interpolation of the DINO patch grid. z_vis (B,196,384), pos (B,K,2) in [0,1] (x,y) -> (B,K,384). Cell centers at (i+0.5)/grid (align_corners=False)."""
    B = z_vis.shape[0]
    g = z_vis.transpose(1, 2).reshape(B, z_vis.shape[-1], grid, grid)
    gr = (pos * 2.0 - 1.0).unsqueeze(2)              # (B,K,1,2)  x first
    out = F.grid_sample(g, gr, mode="bilinear", padding_mode="border", align_corners=False)   # (B,C,K,1)
    return out.squeeze(-1).transpose(1, 2)


def attn_forward(attn, x, key_pad=None):
    """Same computation as the branch Attention.forward (norm -> qkv -> softmax(q k^T * scale) v -> to_out) with an explicit key padding mask
    instead of the global block-causal bias. key_pad (B,N) bool, True = this key must not be attended."""
    B, N, _ = x.shape
    x = attn.norm(x)
    q, k, v = attn.to_qkv(x).chunk(3, dim=-1)
    h = attn.heads
    sp = lambda t: t.reshape(B, N, h, -1).transpose(1, 2)
    q, k, v = sp(q), sp(k), sp(v)
    dots = torch.matmul(q, k.transpose(-1, -2)) * attn.scale
    if key_pad is not None:
        dots = dots.masked_fill(key_pad[:, None, None, :], float("-inf"))
    a = attn.dropout(attn.attend(dots))
    out = torch.matmul(a, v).transpose(1, 2).reshape(B, N, -1)
    return attn.to_out(out)


class AnchorModule(nn.Module):
    """Anchor token embedding and coordinate head (the only new parameters).
    token_i = [ Linear([feat_i (384); fourier(pos_i)]) (384) ; tail (action+proprio part of the frame's tokens, 20) ] + type embedding.
    head: anchor output token (404) -> Delta xy (zero-initialized last layer, so an untrained head leaves anchors where they are)."""

    def __init__(self, dim=404, d_vis=D_VIS, n_freq=6, hidden=128, type_embedding=True):
        super().__init__()
        self.dim, self.d_vis, self.n_freq = dim, d_vis, n_freq
        self.embed = nn.Linear(d_vis + 4 * n_freq + 2, d_vis)
        self.type_emb = nn.Parameter(torch.randn(1, 1, dim) * 0.02) if type_embedding else None
        self.head = nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, hidden), nn.GELU(), nn.Linear(hidden, 2))
        nn.init.zeros_(self.head[-1].weight)
        nn.init.zeros_(self.head[-1].bias)

    def tokens(self, feat, pos, tail):
        """feat (B,K,384), pos (B,K,2), tail (B,1,dim-384) -> (B,K,dim)."""
        v = self.embed(torch.cat([feat, fourier_encode(pos, self.n_freq)], -1))
        t = torch.cat([v, tail.expand(-1, feat.shape[1], -1)], -1)
        return t + self.type_emb if self.type_emb is not None else t


class AnchorPredictor(nn.Module):
    """Wraps the branch ViTPredictor (shared weights, NOT copied) + AnchorModule. forward(z, pos, key_pad) with z (B,196,404) one frame (num_hist = 1)
    returns (z_out (B,196,404), delta (B,K,2)). K = pos.shape[1] may be 0 -> equals the branch predictor for num_hist 1."""

    def __init__(self, predictor, module, grid=14):
        super().__init__()
        self.predictor, self.module, self.grid = predictor, module, grid

    def forward(self, z, pos, vis_pad=None):
        pr = self.predictor
        B, P, D = z.shape
        assert P == P_TOK, "anchor predictor is implemented for num_hist = 1 (one frame of %d patches)" % P_TOK
        x = z + pr.pos_embedding[:, :P]
        K = pos.shape[1]
        if K:
            feat = sample_features(z[..., :D_VIS], pos, self.grid)
            tok = self.module.tokens(feat, pos, z[:, :1, D_VIS:])
            x = torch.cat([x, tok], 1)
        x = pr.dropout(x)
        key_pad = None
        if K and vis_pad is not None:
            key_pad = torch.cat([torch.zeros(B, P, dtype=torch.bool, device=z.device), vis_pad.bool()], 1)
        for attn, ff in pr.transformer.layers:
            x = attn_forward(attn, x, key_pad) + x
            x = ff(x) + x
        x = pr.transformer.norm(x)
        delta = self.module.head(x[:, P:]) if K else z.new_zeros(B, 0, 2)
        return x[:, :P], delta


# ----------------------------------------------------------------------------------------------------------------------- losses
def z_loss_per_sample(z_pred, z_tgt, action_dim, w=None):
    """Branch z_loss: MSE over all dims except the action dims (concat_dim == 1: visual + proprio). z_pred/z_tgt (B,1,196,D). w None -> plain mean
    (== torch MSELoss on the whole tensor when averaged over the batch). w (B,196) patch weights -> sum(w*err)/sum(w) per sample (M1). Returns (B,)."""
    err = ((z_pred[..., :-action_dim] - z_tgt[..., :-action_dim]) ** 2).mean(-1)        # (B,1,196)
    err = err.mean(1)                                                                   # (B,196)
    if w is None:
        return err.mean(-1)
    return (w * err).sum(-1) / w.sum(-1)


def _dist(a, b):
    return torch.sqrt(((a - b) ** 2).sum(-1) + 1e-12)


def coord_loss(p_hat, p_gt, scale):
    """mean L2 anchor coordinate error in cloth-size units. p (B,K,2), scale (B,) -> scalar."""
    return (_dist(p_hat, p_gt) / scale[:, None]).mean()


def spring_loss(p_hat, edges, rest, scale, sym):
    """2D spring loss in cloth-size units. p_hat (B,K,2), edges (B,E,2) long, rest (B,E) or (B,1) (same units as p), scale (B,), sym (B,) float {0,1}.
    non-flat target frame: hinge max(0, d - l)^2 ; initial flat target frame (sym = 1): (d - l)^2 (symmetric). Mean over edges, then over the batch."""
    pi = torch.gather(p_hat, 1, edges[..., 0:1].expand(-1, -1, 2))
    pj = torch.gather(p_hat, 1, edges[..., 1:2].expand(-1, -1, 2))
    d = _dist(pi, pj) / scale[:, None]
    l = rest / scale[:, None]
    hinge = torch.clamp(d - l, min=0.0) ** 2
    sq = (d - l) ** 2
    per = torch.where(sym[:, None] > 0.5, sq, hinge).mean(-1)
    return per.mean()


def hull_ratio_np(p_seq, p0):
    from .anchor import hull_area
    a0 = max(hull_area(p0), 1e-12)
    return [hull_area(p) / a0 for p in p_seq]


# ----------------------------------------------------------------------------------------------------------------------- cost accounting
def predictor_flops(n_tok, dim=404, depth=6, heads=16, dim_head=64, mlp=2048):
    """Analytic multiply-add x2 FLOPs of the transformer stack for one forward pass of n_tok tokens (per sample): qkv + attention (qk^T, av) + out + ff. LayerNorm/softmax ignored."""
    inner = heads * dim_head
    per = 2 * n_tok * dim * 3 * inner + 2 * 2 * n_tok * n_tok * inner + 2 * n_tok * inner * dim + 2 * 2 * n_tok * dim * mlp
    return depth * per


def predictor_params(dim=404, depth=6, heads=16, dim_head=64, mlp=2048, n_pos=196):
    """Analytic parameter count of the branch ViTPredictor (qkv no bias, to_out with bias, 3 LayerNorms-with-affine per block counted: attn norm, ff norm; final norm; pos embedding)."""
    inner = heads * dim_head
    attn = dim * 3 * inner + (inner * dim + dim) + 2 * dim
    ff = 2 * dim + (dim * mlp + mlp) + (mlp * dim + dim)
    return depth * (attn + ff) + 2 * dim + n_pos * dim


def module_flops(K, d_vis=D_VIS, n_freq=6, dim=404, hidden=128):
    """embed linear + head MLP (per sample) + bilinear sampling (4 taps x 384 x K x 2 flops)."""
    return K * (2 * (d_vis + 4 * n_freq + 2) * d_vis + 2 * dim * hidden + 2 * hidden * 2 + 8 * d_vis)


def anchor_cost(K, **kw):
    base = predictor_flops(P_TOK)
    with_a = predictor_flops(P_TOK + K) + module_flops(K)
    return {"K": K, "predictor_flops_per_sample_196": base, "flops_per_sample_with_anchors": with_a, "added_flops_per_sample": with_a - base, "added_rel": (with_a - base) / base,
            "note": "analytic forward FLOPs of transformer + anchor module (LayerNorm, softmax, activation ignored), not measured; encoder DINO cost (unchanged) not included"}


def n_params(m):
    return int(sum(p.numel() for p in m.parameters()))
