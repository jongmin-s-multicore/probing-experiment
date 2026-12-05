"""Training step, rollout and teacher-forced evaluation of the 017 variants (torch). `model` = branch VWorldModel (or a stand-in with the same methods:
encode, encode_act, predict, replace_actions_from_z, decode, decoder, action_dim); `ap` = AnchorPredictor or None (M0, M1).
LEAKAGE RULE (spec 0 rule 3): rollout() receives only the first context latent, the actions and the first-frame anchor positions (computed from the frame-0 IMAGE
by anchor.fps_from_mask / random_anchors). It has no argument through which tracker trajectories could enter; selftest checks the signature and a poisoned-tracks run."""
from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F

from . import amodel as M
from . import anchor as A
from .base import VARIANT_SPEC

D_VIS = 384


def u8_from_float(x):
    """(N,3,H,W) in [-1,1] -> (N,H,W,3) uint8 (same convention as exp002.model_io.to_u8)."""
    return ((x.clamp(-1, 1) + 1) * 127.5).round().byte().permute(0, 2, 3, 1).cpu().numpy()


def masks_from_float(x, mcfg):
    from exp002.masks import cloth_mask
    return [cloth_mask(f, mcfg) for f in u8_from_float(x)]


def remask_positions(masks, K, prev=None):
    """list of bool masks -> (N,K,2) FPS anchors per mask; an empty mask keeps prev[i] (or raises if no prev). Returns (pos, n_empty)."""
    out, n_empty = [], 0
    for i, m in enumerate(masks):
        if m.sum() == 0:
            if prev is None:
                raise ValueError("empty cloth mask and no previous anchors")
            out.append(prev[i])
            n_empty += 1
        else:
            out.append(A.fps_from_mask(m, K))
    return np.stack(out), n_empty


class Net:
    """model + optional anchor predictor for one variant."""

    def __init__(self, model, ap, variant, cfg):
        self.model, self.ap, self.variant, self.cfg = model, ap, variant, cfg
        self.spec = VARIANT_SPEC[variant]
        assert (ap is None) == (self.spec["anchor"] is None), "anchor predictor presence must match the variant"

    def step(self, z_last, pos=None, vis_pad=None):
        """z_last (B,1,196,D) -> (z_new (B,1,196,D), delta (B,K,2) or None)."""
        if self.ap is None:
            return self.model.predict(z_last), None
        out, delta = self.ap(z_last[:, 0], pos, vis_pad)
        return out[:, None], delta


# ----------------------------------------------------------------------------------------------------------------------- training
def train_losses(net, obs, act, anc, lam_c, lam_s, cfg, device, mcfg=None):
    """One optimizer-step worth of losses (before backward). Mirrors branch VWorldModel.forward for num_hist = num_pred = 1 (z_loss excluding action dims,
    decoder loss on z.detach()), plus the variant-specific terms. Returns (total, dict of detached scalars)."""
    m, spec = net.model, net.spec
    z = m.encode(obs, act)                                        # (B,2,196,D)
    z_src, z_tgt = z[:, :1], z[:, 1:]
    comps = {}
    pos_in = vis_pad = None
    n_empty = 0
    if spec["anchor"] is not None:
        pos_in = anc["pos_in"]
        if spec["pos_in"] == "tracked" and cfg["tracks"].get("use_visibility_for_padding", False):
            vis_pad = anc["vis_in"] < float(cfg["tracks"]["visibility_threshold"])
        elif spec["pos_in"] == "per_frame":
            ms = masks_from_float(obs["visual"][:, 0], mcfg)
            pn, n_empty = remask_positions(ms, int(cfg["anchor"]["K"]), prev=anc["p0"].cpu().numpy())
            pos_in = torch.as_tensor(pn, dtype=torch.float32, device=device)
    z_pred, delta = net.step(z_src, pos_in, vis_pad)
    w = None
    if spec["weighted"]:
        wc = cfg["loss"]["m1_weights"]
        ms = masks_from_float(obs["visual"][:, 1], mcfg)
        w = torch.as_tensor(np.stack([A.patch_weights(mm, wc["cloth"], wc["boundary"], wc["background"]) for mm in ms]), dtype=torch.float32, device=device)
    lz = M.z_loss_per_sample(z_pred, z_tgt.detach(), m.action_dim, w).mean()
    total = lz
    comps["z_loss"] = lz.detach()
    if spec["anchor"] is not None:
        p_hat = pos_in + delta
        scale = anc["scale"][:, 0]
        if spec["coord"]:
            lc = M.coord_loss(p_hat, anc["p_tgt"], scale)
            total = total + lam_c * lc
            comps["coord_loss"] = lc.detach()
        if spec["spring"]:
            if spec["rest"] == "per_edge":
                ls = M.spring_loss(p_hat, anc["edges"], anc["rest"], scale, anc["sym"][:, 0])
            else:       # scalar rest length, per-frame kNN graph of the input anchors
                e = torch.as_tensor(np.stack([A.knn_edges(p, int(cfg["anchor"]["n_spring"])) for p in pos_in.detach().cpu().numpy()]), device=device)
                ls = M.spring_loss(p_hat, e, anc["rest_scalar"].expand(-1, e.shape[1]), scale, anc["sym"][:, 0])
            total = total + lam_s * ls
            comps["spring_loss"] = ls.detach()
    # decoder (trained on detached GT latents, as in the branch)
    obs_rec, diff = m.decode(z.detach())
    dec = (F.mse_loss(obs_rec["visual"], obs["visual"]) + 0.25 * diff).mean()
    comps["decoder_loss"] = dec.detach()
    comps["remask_empty"] = torch.tensor(float(n_empty))
    return total, dec, comps


# ----------------------------------------------------------------------------------------------------------------------- rollout (test time)
@torch.no_grad()
def rollout(net, z0, acts, pos0, horizon, mcfg=None, n_act_frames=12):
    """Autoregressive rollout from the first context frame (num_hist = 1), same loop as exp002.model_io.rollout.
    z0 (B,1,196,D) encoded frame 0 (with its action embedding), acts (B,13,30) normalized grouped actions (frame f row = actions of frame f -> f+1),
    pos0 (B,K,2) anchors from the frame-0 IMAGE (None for M0/M1). Returns dict preds (B,H,196,384), pos (B,H+1,K,2) numpy or None, n_empty."""
    m, spec = net.model, net.spec
    z = z0
    pos = pos0
    preds, poss = [], ([pos0.cpu().numpy()] if pos0 is not None else None)
    n_empty = 0
    for k in range(1, horizon + 1):
        zn, delta = net.step(z, pos, None)
        new = zn[:, -1:].clone()
        if spec["anchor"] is not None:
            if spec["pos_in"] == "tracked":
                pos = pos + delta
            elif spec["pos_in"] == "per_frame":
                img, _ = m.decoder(new[..., :D_VIS])          # (B,1,196,384) -> (B,3,224,224), branch VQVAE input layout
                ms = masks_from_float(img, mcfg)
                pn, ne = remask_positions(ms, pos.shape[1], prev=pos.cpu().numpy())
                n_empty += ne
                pos = torch.as_tensor(pn, dtype=pos.dtype, device=pos.device)
            poss.append(pos.cpu().numpy())
        preds.append(new[..., :D_VIS].clone())
        if k < n_act_frames:
            new = m.replace_actions_from_z(new, acts[:, k:k + 1])
        z = new
    return {"preds": torch.cat(preds, 1), "pos": (np.stack(poss, 1) if poss is not None else None), "n_empty": n_empty}


@torch.no_grad()
def teacher_forced_next(net, z_all, pos0, mcfg=None, frames_u8=None, steps=12):
    """Next-z MSE with ground-truth LATENT inputs at every start frame f = 0..steps-1 but the model's OWN anchor positions (advected along the chain; no tracker data).
    z_all (B,13,196,D) encoder latents (+ action embeddings). Returns mse (B,steps) over the 384 visual dims, pos chain (B,steps+1,K,2) or None.
    frames_u8 (B,13,224,224,3) is only used by M3-remask (anchors from the mask of the GT context image at frame f, an input the model legitimately sees)."""
    spec = net.spec
    mses = []
    pos = pos0
    poss = [pos0.cpu().numpy()] if pos0 is not None else None
    for f in range(steps):
        zf = z_all[:, f:f + 1]
        if spec["anchor"] is not None and spec["pos_in"] == "per_frame" and f > 0:
            ms = [__import__("exp002.masks", fromlist=["cloth_mask"]).cloth_mask(x, mcfg) for x in frames_u8[:, f]]
            pn, _ = remask_positions(ms, pos.shape[1], prev=pos.cpu().numpy())
            pos = torch.as_tensor(pn, dtype=pos.dtype, device=pos.device)
        zn, delta = net.step(zf, pos, None)
        mses.append(((zn[:, 0, :, :D_VIS] - z_all[:, f + 1, :, :D_VIS]) ** 2).mean((1, 2)))
        if spec["anchor"] is not None:
            if spec["pos_in"] == "tracked":
                pos = pos + delta
            poss.append(pos.cpu().numpy())
    return torch.stack(mses, 1).cpu().numpy(), (np.stack(poss, 1) if poss is not None else None)
