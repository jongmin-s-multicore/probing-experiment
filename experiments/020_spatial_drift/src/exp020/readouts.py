"""Readouts: predicted visual tokens z (N,196,384) -> area in pixels of the 224x224 frame (+ per-patch score for the patch readouts).
  RD  decoder -> uint8 frame -> the 002/001 HSV cloth mask (cv2, imported lazily)                    area = mask pixels
  RP  per-patch s = cos(z, mu_fg) - cos(z, mu_bg); coverage c_hat = f(s) (monotone map fitted on the SOURCE episodes); area = 256 * sum c_hat
  RK  per-patch kNN (cosine, k) to a bank of real patches of the SOURCE episodes; c_hat = mean mask coverage of the k neighbours; area = 256 * sum c_hat
Source episodes are never the evaluated episode (fold cross-fit for the all9 prototype version and the bank, train-split ind episodes for the ind prototype version).
Fitting is streaming numpy; applying is torch (CPU or GPU)."""
from __future__ import annotations

import numpy as np

from .base import P_TOK, D_VIS, PATCH_AREA_PX


# ------------------------------------------------------------------------------------------------ fitting (numpy)
def pav_increasing(y, w):
    """Pool-adjacent-violators: weighted isotonic (non-decreasing) regression."""
    y = np.asarray(y, float).copy()
    w = np.asarray(w, float).copy()
    vals, wts, cnts = [], [], []
    for yi, wi in zip(y, w):
        vals.append(yi)
        wts.append(wi)
        cnts.append(1)
        while len(vals) > 1 and vals[-2] > vals[-1]:
            tw = wts[-2] + wts[-1]
            v = (vals[-2] * wts[-2] + vals[-1] * wts[-1]) / tw
            c = cnts[-2] + cnts[-1]
            vals[-2:], wts[-2:], cnts[-2:] = [v], [tw], [c]
    return np.concatenate([np.full(c, v) for v, c in zip(vals, cnts)])


def _unit(v):
    v = np.asarray(v, np.float64)
    return v / max(np.linalg.norm(v), 1e-12)


def score_np(tok, mu_fg, mu_bg):
    """tok (n,196,D) -> s (n,196) = cos(z, mu_fg) - cos(z, mu_bg), mu already unit."""
    nrm = np.maximum(np.linalg.norm(tok, axis=-1, keepdims=True), 1e-12)
    t = tok / nrm
    return t @ mu_fg - t @ mu_bg


def fit_rp(make_iter, rp_cfg):
    """make_iter() -> iterator of (tok (n,196,D) float32, cov (n,196) float32) over the SOURCE episodes (called twice).
    Returns dict mu_fg, mu_bg (unit, D), tau, ky (n_bins,) coverage map on the uniform grid of bin centres over [-2,2], counts."""
    nb = int(rp_cfg["n_bins"])
    fg_s = bg_s = None
    n_fg = n_bg = 0
    for tok, cov in make_iter():
        fg, bg = cov >= rp_cfg["fg_cov_min"], cov <= rp_cfg["bg_cov_max"]
        a, b = tok[fg].sum(0, dtype=np.float64), tok[bg].sum(0, dtype=np.float64)
        fg_s = a if fg_s is None else fg_s + a
        bg_s = b if bg_s is None else bg_s + b
        n_fg += int(fg.sum())
        n_bg += int(bg.sum())
    if n_fg == 0 or n_bg == 0:
        raise ValueError("prototype fit needs foreground (cov>=%s) and background patches in the source episodes (n_fg=%d n_bg=%d)" % (rp_cfg["fg_cov_min"], n_fg, n_bg))
    mu_fg, mu_bg = _unit(fg_s / n_fg), _unit(bg_s / n_bg)
    cnt = np.zeros(nb)
    scov = np.zeros(nb)
    pos = np.zeros(nb)
    for tok, cov in make_iter():
        s = score_np(tok, mu_fg, mu_bg).reshape(-1)
        c = cov.reshape(-1)
        b = np.clip(np.floor((s + 2.0) / 4.0 * nb).astype(np.int64), 0, nb - 1)
        np.add.at(cnt, b, 1.0)
        np.add.at(scov, b, c)
        np.add.at(pos, b, (c >= rp_cfg["label_cov"]).astype(float))
    xc = -2.0 + (np.arange(nb) + 0.5) * 4.0 / nb
    ne = cnt > 0
    y = pav_increasing(scov[ne] / cnt[ne], cnt[ne])
    ky = np.interp(xc, xc[ne], y)
    # Youden J threshold on the hard label (cov >= label_cov): predict positive when s >= bin lower edge
    P_, N_ = pos.sum(), (cnt - pos).sum()
    tp = P_ - np.concatenate([[0.0], np.cumsum(pos)[:-1]])          # positives with bin >= b
    fp = N_ - np.concatenate([[0.0], np.cumsum(cnt - pos)[:-1]])
    J = tp / max(P_, 1) - fp / max(N_, 1)
    jb = int(np.argmax(J))
    tau = -2.0 + jb * 4.0 / nb
    return {"mu_fg": mu_fg, "mu_bg": mu_bg, "tau": float(tau), "ky": ky, "n_fg_patches": n_fg, "n_bg_patches": n_bg, "youden_j": float(J[jb]), "n_patches": int(cnt.sum())}


def sample_bank(tok_getter, cov_getter, ep_ids, n_frames, bank_patches, seed):
    """Uniform random sample (without replacement) of (episode, frame, patch) triples from the source episodes.
    tok_getter(ep) -> (n_frames,196,D) array (any dtype), cov_getter(ep) -> (n_frames,196). Returns unit-normalised bank (M,D) float16 and coverage (M,) float16."""
    rng = np.random.RandomState(seed)
    n_pool = len(ep_ids) * n_frames * P_TOK
    M = min(int(bank_patches), n_pool)
    pick = np.sort(rng.choice(n_pool, size=M, replace=False))
    per = n_frames * P_TOK
    bank, cvs = [], []
    for j, ep in enumerate(ep_ids):
        sel = pick[(pick >= j * per) & (pick < (j + 1) * per)] - j * per
        if len(sel) == 0:
            continue
        t = np.asarray(tok_getter(ep), np.float32).reshape(per, -1)[sel]
        t = t / np.maximum(np.linalg.norm(t, axis=-1, keepdims=True), 1e-12)
        bank.append(t.astype(np.float16))
        cvs.append(np.asarray(cov_getter(ep), np.float32).reshape(per)[sel].astype(np.float16))
    return np.concatenate(bank), np.concatenate(cvs)


# ------------------------------------------------------------------------------------------------ applying (torch)
def _interp_uniform(s, ky):
    """coverage map f on the uniform grid of bin centres over [-2,2]. s, ky torch."""
    import torch
    nb = ky.shape[0]
    u = ((s + 2.0) / 4.0 * nb - 0.5).clamp(0, nb - 1)
    i0 = u.floor().long()
    i1 = (i0 + 1).clamp(max=nb - 1)
    fr = u - i0.to(u.dtype)
    return ky[i0] * (1 - fr) + ky[i1] * fr


class RPSet:
    """Prototype readout parameters for S source sets (S=2 fold cross-fit: episodes of fold g use set 1-g; S=1: one set for everyone)."""

    def __init__(self, mu_fg, mu_bg, ky, tau, device):
        import torch
        self.mu_fg = torch.as_tensor(np.asarray(mu_fg), dtype=torch.float32, device=device)       # (S,D)
        self.mu_bg = torch.as_tensor(np.asarray(mu_bg), dtype=torch.float32, device=device)
        self.ky = torch.as_tensor(np.asarray(ky), dtype=torch.float32, device=device)             # (S,nb)
        self.tau = np.asarray(tau, float)
        self.S = self.mu_fg.shape[0]

    def read(self, z, sf):
        """z (N,196,D) float tensor, sf (N,) long tensor (source fold of every item). -> area (N,) px, area_hard (N,), score (N,196), cov_hat (N,196)"""
        import torch
        N = z.shape[0]
        s = torch.zeros(N, z.shape[1], device=z.device)
        c = torch.zeros_like(s)
        zn = z.float() / z.float().norm(dim=-1, keepdim=True).clamp_min(1e-12)
        for k in range(self.S):
            m = (sf == k) if self.S > 1 else torch.ones(N, dtype=torch.bool, device=z.device)
            if m.any():
                sk = zn[m] @ self.mu_fg[k] - zn[m] @ self.mu_bg[k]
                s[m] = sk
                c[m] = _interp_uniform(sk, self.ky[k])
        tau = torch.as_tensor(self.tau, dtype=torch.float32, device=z.device)
        tk = tau[sf] if self.S > 1 else tau[0].expand(N)
        hard = (s >= tk[:, None]).float().sum(1) * PATCH_AREA_PX
        return {"area": c.sum(1) * PATCH_AREA_PX, "area_hard": hard, "score": s, "cov_hat": c}


class RKBank:
    def __init__(self, banks, covs, k, chunk, device):
        import torch
        self.dev = device
        half = (torch.device(device).type == "cuda")
        dt = torch.float16 if half else torch.float32
        self.bank = [torch.as_tensor(np.asarray(b), dtype=dt, device=device) for b in banks]
        self.cov = [torch.as_tensor(np.asarray(c), dtype=torch.float32, device=device) for c in covs]
        self.k, self.chunk, self.dt, self.S = int(k), int(chunk), dt, len(banks)

    def read(self, z, sf):
        import torch
        N, Pn, D = z.shape
        out = torch.zeros(N, Pn, device=z.device)
        zn = (z.float() / z.float().norm(dim=-1, keepdim=True).clamp_min(1e-12))
        for k in range(self.S):
            m = (sf == k) if self.S > 1 else torch.ones(N, dtype=torch.bool, device=z.device)
            if not m.any():
                continue
            q = zn[m].reshape(-1, D).to(self.dt)
            res = torch.zeros(q.shape[0], device=z.device)
            for a in range(0, q.shape[0], self.chunk):
                sim = q[a:a + self.chunk] @ self.bank[k].T
                idx = sim.topk(self.k, dim=1).indices
                res[a:a + self.chunk] = self.cov[k][idx].mean(1)
            out[m] = res.reshape(-1, Pn)
        return {"area": out.sum(1) * PATCH_AREA_PX, "score": out, "cov_hat": out}


class RDReadout:
    """Decoder + HSV. `decoder_fn(z (n,196,D) tensor) -> uint8 frames (n,224,224,3) numpy` and `mask_fn(rgb uint8 (224,224,3)) -> bool mask` are injectable."""

    def __init__(self, decoder_fn, mask_fn, batch=64):
        self.decoder_fn, self.mask_fn, self.batch = decoder_fn, mask_fn, int(batch)

    def read(self, z, sf=None):
        import torch
        areas = []
        for a in range(0, z.shape[0], self.batch):
            fr = self.decoder_fn(z[a:a + self.batch])
            areas.extend(float(self.mask_fn(f).sum()) for f in fr)
        return {"area": torch.as_tensor(areas, dtype=torch.float32, device=z.device), "score": None}


def make_decoder_fn(model):
    """uint8 frames from the checkpoint's decoder, interface as in 001 extract.run_batch: img, _ = decoder(lat (B,n,196,D))."""
    import torch
    from exp002 import model_io as M

    def fn(z):
        n = z.shape[0]
        with torch.no_grad():
            img, _ = model.decoder(z.reshape(n, 1, z.shape[1], z.shape[2]))
        img = img.reshape(n, *img.shape[-3:])
        assert img.shape[-3:] == (3, 224, 224), "unexpected decoder output shape %s" % (tuple(img.shape),)
        return M.to_u8(img)
    return fn


def make_mask_fn(mcfg):
    from exp002.masks import cloth_mask
    return lambda rgb: cloth_mask(rgb, mcfg)


class ReadoutSet:
    """Holds the readouts and a uniform call: read_all(z, sf) -> {name: {"area": np (N,), "score": np (N,196) or None}} for the names in `names`."""

    def __init__(self, rd=None, rp=None, rk=None):
        self.rd, self.rp, self.rk = rd, (rp or {}), rk

    def names(self):
        return (["rd"] if self.rd is not None else []) + sorted(self.rp) + (["rk"] if self.rk is not None else [])

    def read_all(self, z, sf, names=None, with_score=True):
        names = names or self.names()
        out = {}
        for n in names:
            if n == "rd":
                r = self.rd.read(z)
            elif n in self.rp:
                r = self.rp[n].read(z, sf)
            elif n == "rk":
                r = self.rk.read(z, sf)
            else:
                raise KeyError(n)
            out[n] = {"area": r["area"].double().cpu().numpy(), "score": (r["score"].float().cpu().numpy() if (with_score and r.get("score") is not None) else None)}
        return out


def load_params_npz(path, cfg, device):
    """Load readout_params.npz (+ bank arrays inside it) written by prep.fit."""
    d = np.load(path)
    rp = {}
    for v in ("all9", "ind"):
        if "rp_%s_mu_fg" % v in d.files:
            rp["rp_" + v] = RPSet(d["rp_%s_mu_fg" % v], d["rp_%s_mu_bg" % v], d["rp_%s_ky" % v], d["rp_%s_tau" % v], device)
    banks = [d["rk_bank_%d" % s] for s in (0, 1) if "rk_bank_%d" % s in d.files]
    covs = [d["rk_cov_%d" % s] for s in (0, 1) if "rk_cov_%d" % s in d.files]
    rk = RKBank(banks, covs, cfg["readout_impl"]["rk"]["k"], cfg["readout_impl"]["rk"]["query_chunk"], device) if banks else None
    return rp, rk
