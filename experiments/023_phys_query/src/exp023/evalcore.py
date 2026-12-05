"""Evaluation core of 023: z construction with the additive z_phys embedding, open-loop with a fixed proprio-slot embedding, swap maps, ridge readout.
E curve / E12 definition is exp018.evalcore.e_curve (visual 384 only)."""
from __future__ import annotations

import numpy as np
import torch

from exp018.evalcore import e_curve, D_VIS  # noqa: F401  (018 definition, reused unmodified)


def zero_proprio_emb(model, B, T, device):
    return model.encode_proprio(torch.zeros(B, T, 1, device=device))                      # (B,T,pd)


def build_z(model, vis_tok, acts, add=None):
    """vis_tok (B,T,P,384), acts (B,T,A), add (B,pd) or None -> (B,T,P,384+proprio_dim+action_dim). Same concat as VWorldModel.encode (concat_dim 1) with the proprio
    input = 0 for every frame (dataset proprio is the zero vector), plus `add` (z_phys projection) added to the proprio embedding of EVERY frame."""
    B, T, P = vis_tok.shape[:3]
    pe = zero_proprio_emb(model, B, T, vis_tok.device)
    if add is not None:
        pe = pe + add[:, None, :].to(pe.dtype)
    ae = model.encode_act(acts)
    pt = pe.unsqueeze(2).expand(-1, -1, P, -1).repeat(1, 1, 1, model.num_proprio_repeat)
    at = ae.unsqueeze(2).expand(-1, -1, P, -1).repeat(1, 1, 1, model.num_action_repeat)
    return torch.cat([vis_tok, pt, at], dim=3)


def slot_bounds(model):
    return -(model.proprio_dim + model.action_dim), -model.action_dim


def slot_embedding(model, add, B, device):
    """(B,pd) embedding written into the proprio slot every step: proprio_encoder(0) (+ add)."""
    e = zero_proprio_emb(model, B, 1, device)[:, 0]
    return e if add is None else e + add.to(e.dtype)


def set_slot(model, z, emb):
    """Overwrite ONLY the proprio channels of z (B,1,P,D) in place with the tiled embedding emb (B,pd)."""
    P = z.shape[2]
    pt = emb[:, None, None, :].expand(-1, 1, P, -1).repeat(1, 1, 1, model.num_proprio_repeat)
    lo, hi = slot_bounds(model)
    z[..., lo:hi] = pt
    return z


@torch.no_grad()
def open_loop(model, z0, acts, emb, horizon=12, predict=None, n_act_frames=12):
    """Autoregressive open loop from frame 0 (num_hist 1). z0 (B,1,P,D) built with `emb` already in the slot; acts (B,13,A); after every step the proprio slot is re-set to `emb`
    (z_phys is NOT recomputed from predicted latents). Returns visual predictions (B,horizon,P,384)."""
    predict = predict or model.predict
    z = z0.clone()
    preds = []
    for k in range(1, horizon + 1):
        new = predict(z[:, -1:])[:, -1:].clone()
        preds.append(new[..., :D_VIS].clone())
        if k < n_act_frames:
            new = model.replace_actions_from_z(new, acts[:, k:k + 1])
        z = set_slot(model, new, emb)
    return torch.cat(preds, 1)


# ------------------------------------------------------------------------------------------------ per-episode z_phys / modes
@torch.no_grad()
def compute_z_phys(query, tokens0, keep, batch=64, device=None):
    """tokens0 (E,196,384) numpy/torch frame-0 tokens, keep (E,196) bool or None -> z_phys (E,16) float32 numpy. Called once per episode from the REAL frame 0."""
    dev = device or next(query.parameters()).device
    out = []
    for s in range(0, len(tokens0), batch):
        t = torch.as_tensor(np.array(tokens0[s:s + batch], dtype=np.float32, copy=True), device=dev)
        k = None if keep is None else torch.as_tensor(np.array(keep[s:s + batch], copy=True), device=dev)
        out.append(query.z_phys(t, k).float().cpu())
    return torch.cat(out).numpy()


def swap_index_cross(levels_of_rows, rank_in_level, levels, level_map):
    """For every eval row: row index of the SOURCE episode whose z_phys it receives = episode with the same rank_in_level of level_map[its level]."""
    lv, rk = np.asarray(levels_of_rows), np.asarray(rank_in_level)
    pos = {(l, int(r)): i for i, (l, r) in enumerate(zip(lv, rk))}
    return np.array([pos[(level_map[l], int(r))] for l, r in zip(lv, rk)])


def swap_index_within(levels_of_rows, rank_in_level, shift=1):
    """Row index of the source: same level, rank (r + shift) mod n_level."""
    lv, rk = np.asarray(levels_of_rows), np.asarray(rank_in_level)
    pos = {(l, int(r)): i for i, (l, r) in enumerate(zip(lv, rk))}
    n = {}
    for l in lv:
        n[l] = n.get(l, 0) + 1
    return np.array([pos[(l, (int(r) + shift) % n[l])] for l, r in zip(lv, rk)])


def mode_z(z_phys, mode, cross_idx=None, within_idx=None, train_mean=None):
    """(E,16) z_phys used by the mode."""
    if mode == "main":
        return z_phys
    if mode == "swap_cross_level":
        return z_phys[cross_idx]
    if mode == "swap_within_level":
        return z_phys[within_idx]
    if mode == "fixed_train_mean":
        return np.broadcast_to(np.asarray(train_mean, dtype=z_phys.dtype)[None], z_phys.shape).copy()
    raise ValueError(mode)


@torch.no_grad()
def evaluate_mode(model, query, vis_tok, acts, z_mode, batch=8, horizon=12, device=None, predict=None):
    """vis_tok (E,13,P,384), acts (E,13,A) normalized grouped, z_mode (E,16) numpy or None (N-ft: no addition). Returns Ek (E,horizon) float64.
    z0 is built with the arm's embedding in every frame; the slot is re-set to the same embedding every step."""
    dev = device or next(model.proprio_encoder.parameters()).device
    E = vis_tok.shape[0]
    out = np.zeros((E, horizon))
    for s in range(0, E, batch):
        sl = slice(s, min(E, s + batch))
        vt = torch.as_tensor(np.array(vis_tok[sl], dtype=np.float32, copy=True), device=dev)
        ac = torch.as_tensor(np.array(acts[sl], dtype=np.float32, copy=True), device=dev)
        add = None if z_mode is None else query.out(torch.as_tensor(np.array(z_mode[sl], dtype=np.float32, copy=True), device=dev))
        z_all = build_z(model, vt, ac, add)
        emb = slot_embedding(model, add, vt.shape[0], dev)
        pred = open_loop(model, z_all[:, :1], ac, emb, horizon=horizon, predict=predict)
        ec, _ = e_curve(pred, vt[:, :horizon + 1])
        out[sl] = ec.cpu().numpy()
    return out


# ------------------------------------------------------------------------------------------------ aggregation helpers
def level_means(values, levels_of_rows, levels):
    v = np.asarray(values, dtype=np.float64)
    lv = np.asarray(levels_of_rows)
    out = {}
    for l in levels:
        m = lv == l
        assert m.any(), "no episodes for level %s" % l
        out[l] = v[m].mean(0)
    return out


def weighted9(level_mean, levels):
    return float(np.mean([level_mean[l] for l in levels]))


def summarize_ek(Ek, levels_of_rows, levels, strata):
    lm = level_means(Ek, levels_of_rows, levels)                            # level -> (12,)
    e12 = {l: float(v[-1]) for l, v in lm.items()}
    e1 = {l: float(v[0]) for l, v in lm.items()}
    return {"E12_9": weighted9(e12, levels), "E1_9": weighted9(e1, levels), "E12_by_level": e12, "E1_by_level": e1,
            "E12_by_stratum": {k: float(np.mean([e12[l] for l in ls])) for k, ls in strata.items()},
            "Ek_9": [float(x) for x in np.mean([lm[l] for l in levels], 0)], "n_episodes": int(len(levels_of_rows))}


# ------------------------------------------------------------------------------------------------ ridge readout (descriptive)
def ridge_fit_predict(Xtr, ytr, Xte, alpha):
    mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-8
    A, B = (Xtr - mu) / sd, (Xte - mu) / sd
    ym = ytr.mean()
    w = np.linalg.solve(A.T @ A + alpha * np.eye(A.shape[1]), A.T @ (ytr - ym))
    return B @ w + ym


def lolo_readout(X, y, levels_of_rows, levels, alpha=1.0):
    """leave-one-level-out ridge. Returns pooled R2 of the out-of-fold predictions (y variance over all rows), MAE per held-out level, and pooled MAE."""
    X, y = np.asarray(X, dtype=np.float64), np.asarray(y, dtype=np.float64)
    lv = np.asarray(levels_of_rows)
    pred = np.zeros_like(y)
    for l in levels:
        te = lv == l
        pred[te] = ridge_fit_predict(X[~te], y[~te], X[te], alpha)
    ss_res, ss_tot = float(((y - pred) ** 2).sum()), float(((y - y.mean()) ** 2).sum())
    return {"r2_pooled": 1.0 - ss_res / ss_tot, "mae_pooled": float(np.abs(y - pred).mean()),
            "mae_by_level": {l: float(np.abs(y[lv == l] - pred[lv == l]).mean()) for l in levels},
            "pred_mean_by_level": {l: float(pred[lv == l].mean()) for l in levels}}
