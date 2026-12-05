"""Open-loop evaluation of DMControl world models (spec 4.5): ``rollout_long`` for DINO-WM and LeHami, the variance ratio
``r`` (spec 5.4) and the LeHami ``evaluate`` stage. Imports ``lehami.ridge_probe`` (probe), ``lehami.alpha_sweep``
(``measure_ratio``), ``lehami.evaluate`` / ``lehami.eval_metrics`` (rollout error); none of them is changed.

``rollout_long``: validation episodes, a start position per episode (a seeded random frame, the same for every model and
horizon), real actions, open loop for ``h`` in 10 / 20 / 40 steps, from one frame (the planner's condition) and from the
model's history frames. Step ``h`` is the frame ``start + h`` for both start kinds. Main metric: ridge-probe state error of
the predicted latent against the simulator state (physical units), with the probe fitted on real train-split frames, next to
the probe error of the REAL latent at step ``h`` and at step 0. Secondary: ``MSE(pred_h, real_h) / MSE(real_0, real_h)``
(ratio of means; ``real_0`` = the latent of the start frame alone).
"""
from __future__ import annotations

import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch

from .dmc_data import DmcEpisodes, normalize_frames
from .dmc_env import state_errors, state_targets, target_names
from .ridge_probe import fit_ridge, pool_patches


def rollout_starts(episodes: DmcEpisodes, max_h: int, seed: int, max_episodes: Optional[int]) -> List[Tuple[int, int]]:
    """``[(episode id, start frame)]``: the first ``max_episodes`` episodes of the split, each with a start drawn from
    ``RandomState(seed)`` uniformly in ``[0, T - max_h]`` (frames ``start .. start + max_h`` exist). Depends on the dataset
    and the seed only, so every model gets the same starts."""
    rng = np.random.RandomState(int(seed))
    ids = episodes.ids[: int(max_episodes)] if max_episodes else episodes.ids
    last = episodes.num_frames - 1 - int(max_h)
    if last < 0:
        raise ValueError(f"episodes of {episodes.num_frames} frames are too short for horizon {max_h}")
    return [(i, int(rng.randint(0, last + 1))) for i in ids]


class _RolloutBase:
    kind = ""

    def probe_features(self, raw: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError

    def real_frame_latents(self, frames_u8: np.ndarray) -> torch.Tensor:
        """Raw latents of single frames ``(n, H, W, 3)`` (for probe fitting)."""
        raise NotImplementedError

    def rollout(self, frames_u8: np.ndarray, actions: np.ndarray, start: str, h: int) -> Dict[str, torch.Tensor]:
        """``frames_u8 (B, h + 1, H, W, 3)`` real frames from the start, ``actions (B, h, A)`` real (env units).
        Returns raw latents ``pred_h``, ``real_h``, ``real_0`` (and ``*_k`` for LeHami)."""
        raise NotImplementedError

    def start_frames_needed(self, start: str) -> int:
        raise NotImplementedError


class DinoWmRollout(_RolloutBase):
    kind = "dinowm"

    def __init__(self, wm, device, action_mean, action_std, transform=None, pool_grid: int = 7):
        wm.eval()  # thread0's VWorldModel.eval() returns None (do not chain it)
        self.wm, self.device, self.grid = wm, device, int(pool_grid)
        self.mean, self.std = action_mean.to(device).float(), action_std.to(device).float()
        self.transform = transform

    def _x(self, frames_u8: np.ndarray) -> torch.Tensor:
        x = torch.from_numpy(np.ascontiguousarray(frames_u8)).permute(0, 3, 1, 2).float() / 255.0
        return self.transform(x) if self.transform is not None else (x - 0.5) / 0.5

    def _obs(self, frames_u8: np.ndarray) -> Dict[str, torch.Tensor]:  # (B, n, H, W, 3)
        b, n = frames_u8.shape[:2]
        x = self._x(frames_u8.reshape(b * n, *frames_u8.shape[2:])).reshape(b, n, 3, *frames_u8.shape[2:4]).to(self.device)
        return {"visual": x, "proprio": torch.zeros(b, n, 1, device=self.device)}

    def probe_features(self, raw: torch.Tensor) -> torch.Tensor:
        return pool_patches(raw, self.grid)

    def start_frames_needed(self, start: str) -> int:
        return 1 if start == "one_frame" else int(self.wm.num_hist)

    @torch.no_grad()
    def real_frame_latents(self, frames_u8: np.ndarray) -> torch.Tensor:
        return self.wm.encode_obs(self._obs(frames_u8[:, None]))["visual"][:, 0].cpu()

    @torch.no_grad()
    def rollout(self, frames_u8, actions, start, h):
        n = self.start_frames_needed(start)
        obs0 = self._obs(frames_u8[:, :n])
        act = (torch.as_tensor(actions).float().to(self.device) - self.mean) / self.std
        z_obses, _ = self.wm.rollout(obs0, act)
        visual = z_obses["visual"]  # (B, h + 1, P, D)
        b = frames_u8.shape[0]
        real_h = self.wm.encode_obs(self._obs(frames_u8[:, h:h + 1]))["visual"][:, 0]
        real_0 = self.wm.encode_obs(self._obs(frames_u8[:, :1]))["visual"][:, 0]
        if visual.shape[1] != h + 1:
            raise RuntimeError(f"rollout returned {visual.shape[1]} frames, expected {h + 1}")
        return {"pred_h": visual[:, -1].cpu(), "real_h": real_h.cpu(), "real_0": real_0.cpu()}


class LeHamiRollout(_RolloutBase):
    kind = "lehami"

    def __init__(self, model, device):
        model.eval()
        self.model, self.device = model, device
        self.history = int(model.history)

    def probe_features(self, raw: torch.Tensor) -> torch.Tensor:
        return raw.flatten(1)

    def start_frames_needed(self, start: str) -> int:
        return 1 if start == "one_frame" else self.history

    def _feats(self, frames_u8: np.ndarray) -> torch.Tensor:  # (B, n, H, W, 3) -> (B, n, P, D)
        b, n = frames_u8.shape[:2]
        x = normalize_frames(frames_u8.reshape(b * n, *frames_u8.shape[2:])).reshape(b, n, 3, *frames_u8.shape[2:4])
        return self.model.encode_features(x.to(self.device))

    @torch.no_grad()
    def real_frame_latents(self, frames_u8: np.ndarray) -> torch.Tensor:
        z_k, z_v = self.model.token_extractor(self._feats(frames_u8[:, None]))
        return z_v.cpu()

    @torch.no_grad()
    def rollout(self, frames_u8, actions, start, h):
        m, hist = self.model, self.history
        feats = self._feats(frames_u8)  # (B, h + 1, P, D)
        act = torch.as_tensor(actions).float().to(self.device)
        n = self.start_frames_needed(start)
        z_k, z_v = m.token_extractor(feats[:, :n])
        # the state is that of frame n - 1; the remaining h - (n - 1) actions lead to frame h
        z_k_seq, z_v_seq = m.rollout(z_k, z_v, act[:, n - 1:])
        if z_v_seq.shape[1] != h - (n - 1):
            raise RuntimeError("rollout length mismatch")
        z_k_real = m.token_extractor(feats[:, max(0, h - hist + 1): h + 1])[0]
        z_v_real = m.token_extractor(feats[:, h:h + 1])[1]
        z_k_0, z_v_0 = m.token_extractor(feats[:, :1])
        return {"pred_h": z_v_seq[:, -1].cpu(), "real_h": z_v_real.cpu(), "real_0": z_v_0.cpu(),
                "pred_h_k": z_k_seq[:, -1].cpu(), "real_h_k": z_k_real.cpu(), "real_0_k": z_k_0.cpu()}


def fit_state_probe(rm: _RolloutBase, train: DmcEpisodes, domain: str, probe_cfg: Dict[str, Any], device,
                    batch: int = 64) -> Tuple[Any, Dict[str, Any]]:
    """Ridge probe from latents of real train-split frames to the simulator state (spec 4.5)."""
    rng = np.random.RandomState(int(probe_cfg["seed"]))
    max_fit, per_ep = int(probe_cfg["max_fit_frames"]), 20
    feats, targets, total = [], [], 0
    t0 = time.time()
    for ep in rng.permutation(train.ids):
        frames = np.sort(rng.choice(train.num_frames, size=min(per_ep, train.num_frames), replace=False))
        imgs = train.frames(int(ep), frames)
        q = train.qpos(int(ep))[frames]
        for b0 in range(0, len(frames), batch):
            feats.append(rm.probe_features(rm.real_frame_latents(imgs[b0:b0 + batch])).cpu())
        targets.append(torch.from_numpy(state_targets(domain, q)))
        total += len(frames)
        if total >= max_fit:
            break
    x, y = torch.cat(feats)[:max_fit], torch.cat(targets)[:max_fit]
    probe = fit_ridge(x, y, probe_cfg["ridge_alphas"], seed=int(probe_cfg["seed"]), device=device)
    info = {"n_fit_frames": int(x.shape[0]), "feature_dim": int(x.shape[1]), "alpha": probe.alpha,
            "holdout_mse_by_alpha": {str(a): v for a, v in probe.holdout_mse.items()}, "targets": target_names(domain),
            "fit_split": "train", "fit_seconds": time.time() - t0}
    return probe, info


@torch.no_grad()
def run_rollout_long(rm: _RolloutBase, train: DmcEpisodes, val: DmcEpisodes, domain: str, rl_cfg: Dict[str, Any], device,
                     batch_size: int = 8) -> Dict[str, Any]:
    probe_cfg = rl_cfg["probe"]
    horizons = [int(h) for h in rl_cfg["horizons"]]
    probe, info = fit_state_probe(rm, train, domain, probe_cfg, device)
    starts = rollout_starts(val, max(horizons), int(probe_cfg["seed"]), rl_cfg.get("max_episodes"))
    out: Dict[str, Any] = {"probe": info, "model": rm.kind, "results": {},
                           "starts": {"seed": int(probe_cfg["seed"]), "n_episodes": len(starts),
                                      "first": [list(s) for s in starts[:5]],
                                      "note": "one random start frame per validation episode (same for all models and horizons)"}}
    for start in rl_cfg["starts"]:
        n_start = rm.start_frames_needed(start)
        for h in horizons:
            key = f"{start}/h{h}"
            if h < n_start:
                out["results"][key] = {"skipped": f"horizon {h} < {n_start} start frames"}
                continue
            acc: Dict[str, List[torch.Tensor]] = {}
            qpos_h, qpos_0 = [], []
            for b0 in range(0, len(starts), batch_size):
                chunk = starts[b0:b0 + batch_size]
                imgs = np.stack([val.frames(ep, range(s, s + h + 1)) for ep, s in chunk])
                acts = np.stack([val.actions(ep)[s:s + h] for ep, s in chunk])
                res = rm.rollout(imgs, acts, start, h)
                for k, v in res.items():
                    acc.setdefault(k, []).append(v)
                qpos_h.append(np.stack([val.qpos(ep)[s + h] for ep, s in chunk]))
                qpos_0.append(np.stack([val.qpos(ep)[s] for ep, s in chunk]))
            lat = {k: torch.cat(v) for k, v in acc.items()}
            qh, q0 = np.concatenate(qpos_h), np.concatenate(qpos_0)
            err = {}
            for name, key_ in (("pred_h", "pred_h"), ("real_h", "real_h")):
                err[name] = state_errors(domain, probe.predict(rm.probe_features(lat[key_])).numpy(), qh)
            err["real_0"] = state_errors(domain, probe.predict(rm.probe_features(lat["real_0"])).numpy(), q0)
            cell: Dict[str, Any] = {"n_episodes": len(starts), "probe_error": err}
            mse = lambda a, b: float((a.double() - b.double()).pow(2).mean())  # noqa: E731
            denominator = mse(lat["real_0"], lat["real_h"])
            cell["relative_latent_error"] = {"mse_pred": mse(lat["pred_h"], lat["real_h"]), "mse_copy_start": denominator,
                                             "ratio": mse(lat["pred_h"], lat["real_h"]) / denominator if denominator > 0 else None}
            if "pred_h_k" in lat:
                dk = mse(lat["real_0_k"], lat["real_h_k"])
                cell["relative_latent_error_k"] = {"mse_pred": mse(lat["pred_h_k"], lat["real_h_k"]), "mse_copy_start": dk,
                                                   "ratio": mse(lat["pred_h_k"], lat["real_h_k"]) / dk if dk > 0 else None}
            out["results"][key] = cell
    return out


# ---------------------------------------------------------------------------------------------- LeHami stages


def variance_ratio(model, dataset_dir, horizon: int, split: str, max_batches: int, batch_size: int, device,
                   limit: Optional[int] = None) -> Dict[str, Any]:
    """``r`` of spec 5.4 with ``lehami.alpha_sweep.measure_ratio`` (025's definition, windows of ``history + horizon``
    frames of the split, ``max_batches`` x ``batch_size`` windows spread evenly over the split)."""
    from torch.utils.data import DataLoader

    from .alpha_sweep import measure_ratio, strided_subset_loader
    from .dmc_data import lehami_eval_loader

    from .dmc_data import DmcEpisodes

    requested = horizon
    horizon = min(int(horizon), DmcEpisodes(dataset_dir, split, limit).num_frames - int(model.history))  # only tiny smoke data clips
    loader = lehami_eval_loader(dataset_dir, model.history + horizon, batch_size, 0, split, limit)
    loader = strided_subset_loader(loader, int(max_batches) * int(batch_size), batch_size, 0)
    result = measure_ratio(model, loader, horizon, device)
    r = float(result["extracted"]["r"])
    if not np.isfinite(r) or r <= 0:
        raise ValueError(f"r is {r}; cannot set lambda_K")
    return dict(result, r=r, primary="extracted", split=split, horizon=horizon, horizon_requested=int(requested))


def evaluate_lehami(model, dataset_dir, horizons: Sequence[int], batch_size: int, num_workers: int, max_batches: Optional[int],
                    device, limit: Optional[int] = None) -> Dict[str, Any]:
    """Teacher-forced open-loop rollout error on the validation split (as ``lehami.experiment.stage_evaluate``, which is
    written for the Push-T benchmark objects): history start and single-frame (static) start."""
    from .dmc_data import lehami_eval_loader
    from .eval_metrics import compute_collapse_metrics, compute_rollout_metrics
    from .evaluate import collect_rollouts

    horizons = [int(h) for h in horizons]
    loader = lehami_eval_loader(dataset_dir, model.history + max(horizons), batch_size, num_workers, "val", limit)
    result: Dict[str, Any] = {"split": "val", "horizons": horizons}
    for label, static in (("history_init", False), ("static_init", True)):
        roll = collect_rollouts(model, loader, max(horizons), device, static, max_batches)
        result[label] = {"rollout": compute_rollout_metrics(
            roll["z_k_pred"], roll["z_v_pred"], roll["z_k_tgt"], roll["z_v_tgt"], horizons=horizons,
            z_k_init=roll["z_k_init"], z_v_init=roll["z_v_init"])}
        if not static:
            result[label]["collapse"] = compute_collapse_metrics(
                roll["z_k_init"], roll["z_v_init"], z_k_rollout=roll["z_k_pred"], z_v_rollout=roll["z_v_pred"])
    result["num_sequences"] = int(roll["z_k_init"].shape[0])
    return result
