"""Evaluation core (torch): E12 open-loop, condition re-setting, modes, level aggregation, proprio diagnostics.
`model` = branch VWorldModel (or a stand-in with the same methods/attributes: proprio_encoder, encode_proprio, encode_act, replace_actions_from_z, predict,
proprio_dim, action_dim, num_proprio_repeat, num_action_repeat). Everything error-related uses ONLY the first D_VIS = 384 channels (0-stage check (c))."""
from __future__ import annotations

import numpy as np
import torch

D_VIS = 384


# ------------------------------------------------------------------------------------------------ z construction / condition slot
def build_z(model, vis_tok, acts, cond):
    """Same concatenation as VWorldModel.encode (concat_dim == 1) but from precomputed frozen-encoder visual tokens.
    vis_tok (B,T,P,384), acts (B,T,A), cond (B,T) -> (B,T,P,384 + proprio_dim + action_dim). The selftest/smoke compares it with model.encode."""
    P = vis_tok.shape[2]
    pe = model.encode_proprio(cond.unsqueeze(-1).to(vis_tok.dtype))          # (B,T,pd)
    ae = model.encode_act(acts)                                              # (B,T,ad)
    pt = pe.unsqueeze(2).expand(-1, -1, P, -1).repeat(1, 1, 1, model.num_proprio_repeat)
    at = ae.unsqueeze(2).expand(-1, -1, P, -1).repeat(1, 1, 1, model.num_action_repeat)
    return torch.cat([vis_tok, pt, at], dim=3)


def slot_bounds(model):
    """(lo, hi) of the proprio channels in the last dimension (negative indices, as in VWorldModel.separate_emb)."""
    return -(model.proprio_dim + model.action_dim), -model.action_dim


def set_cond_slot(model, z, cond_new):
    """Overwrite ONLY the proprio channels of z (B,1,P,D) in place with proprio_encoder(cond_new) (cond_new (B,)). Returns z. (0-stage check (b))"""
    P = z.shape[2]
    pe = model.encode_proprio(cond_new.view(-1, 1, 1).to(z.dtype))           # (B,1,pd)
    pt = pe.unsqueeze(2).expand(-1, -1, P, -1).repeat(1, 1, 1, model.num_proprio_repeat)
    lo, hi = slot_bounds(model)
    z[..., lo:hi] = pt
    return z


# ------------------------------------------------------------------------------------------------ rollout
@torch.no_grad()
def open_loop(model, z_all, acts, cond, horizon=12, reset=True, predict=None, n_act_frames=12):
    """Autoregressive open-loop prediction from frame 0 (num_hist 1), mirroring exp002.model_io.rollout / branch _rollout.
    z_all (B,13,P,D) built with the condition under test (only frame 0 is used as input). cond (B,) constant condition over time.
    reset=True : after every step the proprio channels are re-set to proprio_encoder(cond)  (main);  False: predicted proprio is fed back (code default, aux).
    Returns visual predictions (B,horizon,P,384) for frames 1..horizon."""
    predict = predict or model.predict
    z = z_all[:, :1].clone()
    preds = []
    for k in range(1, horizon + 1):
        new = predict(z[:, -1:])[:, -1:].clone()
        preds.append(new[..., :D_VIS].clone())
        if k < n_act_frames:
            new = model.replace_actions_from_z(new, acts[:, k:k + 1])
        if reset:
            new = set_cond_slot(model, new, cond)
        z = new
    return torch.cat(preds, 1)


def e_curve(pred, z_vis):
    """pred (B,K,P,384) predictions of frames 1..K; z_vis (B,K+1,P,384) true visual tokens of frames 0..K.
    -> E_k (B,K) = ||pred_k - z_k||^2 / ||z_0 - z_k||^2 (float64 sums over patches and the 384 channels)."""
    assert pred.shape[-1] == D_VIS and z_vis.shape[-1] == D_VIS, "errors must use the visual 384 dims only"
    p, z = pred.double(), z_vis.double()
    num = ((p - z[:, 1:]) ** 2).sum((2, 3))
    den = ((z[:, :1] - z[:, 1:]) ** 2).sum((2, 3))
    assert bool((den > 0).all()), "copy-predictor error is zero for some episode/step"
    return (num / den), den


def e12(pred, z_vis):
    ec, _ = e_curve(pred, z_vis)
    return ec[:, -1]


@torch.no_grad()
def teacher_forced(model, z_all, predict=None, steps=12):
    """1-step teacher-forced visual error with GT latents (incl. the true condition) as input: mean over start frames. Returns (mse (B,), normalized (B,))."""
    predict = predict or model.predict
    mses, norms = [], []
    for f in range(steps):
        zn = predict(z_all[:, f:f + 1])[:, 0, :, :D_VIS].double()
        t = z_all[:, f + 1, :, :D_VIS].double()
        s = z_all[:, f, :, :D_VIS].double()
        mses.append(((zn - t) ** 2).mean((1, 2)))
        norms.append(((zn - t) ** 2).sum((1, 2)) / ((s - t) ** 2).sum((1, 2)).clamp_min(1e-12))
    return torch.stack(mses, 1).mean(1), torch.stack(norms, 1).mean(1)


@torch.no_grad()
def evaluate_modes(model, vis_tok, acts, modes, predict=None, batch=8, horizon=12, device=None, progress=None):
    """vis_tok (E,13,P,384) np/torch, acts (E,13,A) normalized grouped actions, modes: {name: {"cond": (E,) array, "reset": bool}}.
    Returns {name: {"E12": (E,), "Ek": (E,horizon), "tf_mse": (E,), "tf_norm": (E,)}} as float64 numpy."""
    dev = device if device is not None else next(model.proprio_encoder.parameters()).device
    E = vis_tok.shape[0]
    out = {n: {"E12": np.zeros(E), "Ek": np.zeros((E, horizon)), "tf_mse": np.zeros(E), "tf_norm": np.zeros(E)} for n in modes}
    for s in range(0, E, batch):
        sl = slice(s, min(E, s + batch))
        vt = torch.as_tensor(np.array(vis_tok[sl], dtype=np.float32, copy=True), device=dev)
        ac = torch.as_tensor(np.array(acts[sl], dtype=np.float32, copy=True), device=dev)
        for n, m in modes.items():
            c1 = torch.as_tensor(np.array(m["cond"][sl], dtype=np.float32, copy=True), device=dev)
            cT = c1[:, None].expand(-1, vt.shape[1])
            z_all = build_z(model, vt, ac, cT)
            pred = open_loop(model, z_all, ac, c1, horizon=horizon, reset=bool(m["reset"]), predict=predict)
            ec, _ = e_curve(pred, vt[:, :horizon + 1])
            mse, nrm = teacher_forced(model, z_all, predict=predict, steps=horizon)
            out[n]["Ek"][sl] = ec.cpu().numpy()
            out[n]["E12"][sl] = ec[:, -1].cpu().numpy()
            out[n]["tf_mse"][sl] = mse.cpu().numpy()
            out[n]["tf_norm"][sl] = nrm.cpu().numpy()
        if progress:
            progress(min(E, s + batch), E)
    return out


# ------------------------------------------------------------------------------------------------ conditions per episode, aggregation
def episode_conds(levels_of_rows, table, mode, mixed_map=None, fixed_value=None, zero=False):
    """per-episode condition value array for a mode. zero: the N arm (always 0)."""
    n = len(levels_of_rows)
    if zero:
        return np.zeros(n)
    if mode in ("main", "feedback"):
        return np.array([table[l] for l in levels_of_rows], dtype=np.float64)
    if mode == "mixed":
        return np.array([table[mixed_map[l]] for l in levels_of_rows], dtype=np.float64)
    if mode == "fixed":
        return np.full(n, float(fixed_value))
    raise ValueError(mode)


def level_means(values, levels_of_rows, levels):
    """values (E,) or (E,K) -> {level: mean over its episodes}. Every level must be present."""
    v = np.asarray(values, dtype=np.float64)
    lv = np.asarray(levels_of_rows)
    out = {}
    for l in levels:
        m = lv == l
        assert m.any(), "no episodes for level %s" % l
        out[l] = v[m].mean(0)
    return out


def weighted9(level_mean, levels):
    """Equal weight over the levels (9 sizes)."""
    return float(np.mean([level_mean[l] for l in levels]))


def stratum_means(level_mean, strata):
    return {k: float(np.mean([level_mean[l] for l in ls])) for k, ls in strata.items()}


def summarize_mode(res, levels_of_rows, levels, strata):
    lm = level_means(res["E12"], levels_of_rows, levels)
    return {"E12_9": weighted9(lm, levels), "E12_by_level": {l: float(v) for l, v in lm.items()}, "E12_by_stratum": stratum_means(lm, strata),
            "Ek_9": [float(x) for x in np.mean([level_means(res["Ek"], levels_of_rows, levels)[l] for l in levels], 0)],
            "tf_mse_9": weighted9(level_means(res["tf_mse"], levels_of_rows, levels), levels),
            "tf_norm_9": weighted9(level_means(res["tf_norm"], levels_of_rows, levels), levels),
            "n_episodes": int(len(levels_of_rows))}


# ------------------------------------------------------------------------------------------------ (e) proprio diagnostics
@torch.no_grad()
def proprio_diagnostics(model, table, levels):
    """Weight norms of the proprio encoder (Conv1d(1 -> 10)) and the pairwise distances between the proprio embeddings of the 9 level condition values."""
    enc = model.proprio_encoder
    sd = {k: v.detach().float() for k, v in enc.state_dict().items()}
    w = [v for k, v in sd.items() if k.endswith("weight")]
    b = [v for k, v in sd.items() if k.endswith("bias")]
    dev = next(enc.parameters()).device
    c = torch.tensor([table[l] for l in levels], dtype=torch.float32, device=dev)
    emb = enc(c.view(-1, 1, 1)).reshape(len(levels), -1).float()
    d = torch.cdist(emb, emb).cpu().numpy()
    iu = np.triu_indices(len(levels), 1)
    return {"weight_norm": float(sum(float(x.norm()) for x in w)), "bias_norm": float(sum(float(x.norm()) for x in b)),
            "emb_pairwise_min": float(d[iu].min()), "emb_pairwise_max": float(d[iu].max()),
            "emb_pairwise_by_level_pair": {"%s|%s" % (levels[i], levels[j]): float(d[i, j]) for i, j in zip(*iu)},
            "emb_norm_by_level": {l: float(emb[i].norm()) for i, l in enumerate(levels)}}
