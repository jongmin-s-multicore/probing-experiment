"""PhysQuery module (frame-0 learned-query conditioning) and the cloth-mask patch coverage. torch part imported lazily where cheap to keep `check` light."""
from __future__ import annotations

import numpy as np


def mask_to_coverage(mask_bool, grid=14):
    """bool (H,W) cloth mask (224x224) -> (grid*grid,) float32 fraction of mask pixels per patch (avg pool of the mask, 16x16 blocks for 224 -> 14)."""
    m = np.asarray(mask_bool, dtype=np.float32)
    H, W = m.shape
    assert H % grid == 0 and W % grid == 0, "mask size %s is not a multiple of grid %d" % (m.shape, grid)
    return m.reshape(grid, H // grid, grid, W // grid).mean((1, 3)).reshape(-1).astype(np.float32)


def frame0_coverage(u8_frame, mask_fn, mcfg, grid=14):
    """u8_frame (224,224,3) uint8 RGB -> (196,) coverage. mask_fn(rgb, mcfg) -> bool mask (default: exp002.masks.cloth_mask, HSV)."""
    return mask_to_coverage(mask_fn(u8_frame, mcfg), grid)


def patch_mask_from_coverage(cov, coverage_min=0.25):
    """cov (N,196) -> (keep (N,196) bool, n_empty). Rows without any patch >= coverage_min keep ALL patches (counted in n_empty)."""
    cov = np.asarray(cov, dtype=np.float32)
    keep = cov >= float(coverage_min)
    empty = ~keep.any(1)
    keep[empty] = True
    return keep, int(empty.sum())


def make_query_module(cfg_query, seed):
    import torch
    import torch.nn as nn

    class PhysQuery(nn.Module):
        """tokens (B,P,384) -> z_phys (B,16) -> delta (B,out_dim). K learnable queries cross-attend to LN(tokens) (+ learned 2D pos emb on the keys); mean over queries; MLP."""

        def __init__(self, d=384, K=4, heads=4, grid=14, z_dim=16, hidden=128, out_dim=10):
            super().__init__()
            self.queries = nn.Parameter(torch.randn(K, d) * 0.02)
            self.pos = nn.Parameter(torch.randn(grid * grid, d) * 0.02)
            self.ln = nn.LayerNorm(d)
            self.attn = nn.MultiheadAttention(d, heads, batch_first=True)
            self.mlp = nn.Sequential(nn.Linear(d, hidden), nn.GELU(), nn.Linear(hidden, z_dim))
            self.out = nn.Linear(z_dim, out_dim)
            nn.init.zeros_(self.out.weight)
            nn.init.zeros_(self.out.bias)

        def z_phys(self, tokens, keep=None):
            """keep (B,P) bool: True = patch may be attended (None: all)."""
            B = tokens.shape[0]
            kv = self.ln(tokens)
            key = kv + self.pos.unsqueeze(0)
            kpm = None if keep is None else (~keep)
            q = self.queries.unsqueeze(0).expand(B, -1, -1)
            h, _ = self.attn(q, key, kv, key_padding_mask=kpm, need_weights=False)
            return self.mlp(h.mean(1))

        def forward(self, tokens, keep=None):
            return self.out(self.z_phys(tokens, keep))

    torch.manual_seed(int(seed))
    return PhysQuery(cfg_query["d_model"], cfg_query["n_queries"], cfg_query["n_heads"], cfg_query["grid"], cfg_query["z_dim"], cfg_query["mlp_hidden"], cfg_query["out_dim_expected"])
