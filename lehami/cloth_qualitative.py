"""Qualitative outputs of experiment 026 (user request 2026-12-06). Not part of the verdict; no number here is judged.

Stage ``qualitative`` of ``lehami.cloth_experiment`` (per training seed, after ``probe``). Everything is written under
``<output_dir>/qualitative/``:

* ``episodes/<level>_<number>_real.png``       real frames at rollout steps 0..12 (video frame 5 * step), seed independent;
* ``s<seed>/area_ratio_per_episode.png``       predicted vs true area ratio at every rollout step, one panel per subset episode;
* ``s<seed>/area_ratio_by_level.png``          mean predicted area ratio per size level vs the true one, at steps 0, 4, 8, 12;
* ``s<seed>/loss_curves.png``                  LeHami train / validation loss per epoch (``train/metrics.jsonl``);
* ``s<seed>/rollout_latents.npz``              LeHami (Z_K, Z_V) and DINO-WM visual latents of the subset episodes;
* ``s<seed>/dinowm_decoded/<level>_<number>.png``  DINO-WM decoded frames (row 1 real, row 2 decoded), only if the checkpoint has a decoder;
* ``s<seed>/predictions.json``                 the plotted numbers.

The subset rule is in the config (``qualitative``). Predicted area ratios come from ridge fits refitted here with the
probe stage's code (``cloth_probe.fit_predict``), the same rows, the same features files and the same probe seed
convention (a fit per (model, step, probe seed), CV folds seeded by the probe seed); the probe stage does not store its fits.
Each refit is checked against ``probe.json`` (``r2_unseen_probe_seeds``) and the difference is recorded.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch

from . import cloth_data as cd
from . import cloth_probe as cp

PLOT_STEPS = (0, 4, 8, 12)


def qcfg(cfg: Dict[str, Any]) -> Dict[str, Any]:
    q = dict(cfg.get("qualitative") or {})
    q.setdefault("per_level", 2)
    q.setdefault("probe_seeds", [0])
    q.setdefault("save_latents", True)
    q.setdefault("dinowm_decode", True)
    return q


def select_subset(rows: Sequence[Dict[str, Any]], n_train: int, levels: Sequence[str], per_level: int) -> List[int]:
    """Row indices (into ``rows``) of the subset: the first ``per_level`` test episodes of each level, levels in the
    config's order (the test rows of a level are already in episode order)."""
    out: List[int] = []
    for level in levels:
        idx = [i for i in range(n_train, len(rows)) if rows[i]["level"] == level]
        if len(idx) < per_level:
            raise ValueError(f"qualitative.per_level {per_level} but level {level} has {len(idx)} test rows")
        out += idx[:per_level]
    return out


def _matplotlib():
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        return plt
    except ImportError:
        return None


def to_u8(x: torch.Tensor) -> np.ndarray:
    """``(..., 3, H, W)`` in [-1, 1] -> uint8 ``(..., H, W, 3)``."""
    x = ((x.float().clamp(-1, 1) + 1) * 127.5).round().to(torch.uint8)
    return x.movedim(-3, -1).cpu().numpy()


def save_strip(path: Path, rows_u8: Sequence[np.ndarray]) -> None:
    """Each entry ``(T, H, W, 3)`` uint8 is one row of the PNG (frames side by side)."""
    from PIL import Image

    img = np.concatenate([np.concatenate(list(r), axis=1) for r in rows_u8], axis=0)
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(img).save(path)


# ------------------------------------------------------------------------------------------------ probe refit


def refit_predictions(feats: np.ndarray, rows: Sequence[Dict[str, Any]], n_train: int, pcfg: Dict[str, Any],
                      seeds: Sequence[int], steps: Sequence[int], probe_json: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    """Ridge predictions (log area) of every test row at every step, mean over ``seeds``; plus the check against the
    probe stage's ``r2_unseen_probe_seeds`` (max abs difference over steps, for the seeds that are in both)."""
    ytr = np.array([r["nominal_log_area"] for r in rows[:n_train]])
    yte = np.array([r["nominal_log_area"] for r in rows[n_train:]])
    unseen = cp.role_masks(rows[n_train:])["unseen"]
    probe_seeds = [int(s) for s in pcfg["seeds"]]
    pred = np.zeros((len(steps), len(rows) - n_train), np.float64)
    diffs: List[float] = []
    alpha_equal: List[bool] = []
    for si, k in enumerate(steps):
        per_seed = []
        for s in seeds:
            h, alpha = cp.fit_predict(feats[:n_train, k], ytr, feats[n_train:, k], pcfg, int(s))
            per_seed.append(h)
            if probe_json is not None and int(s) in probe_seeds:
                cell = probe_json["steps"][str(k)]
                diffs.append(abs(cp.r2_of(yte[unseen], h[unseen]) - cell["r2_unseen_probe_seeds"][probe_seeds.index(int(s))]))
                alpha_equal.append(alpha == cell["alpha_probe_seeds"][probe_seeds.index(int(s))])
        pred[si] = np.mean(per_seed, axis=0)
    return {"log_pred": pred, "max_abs_r2_unseen_diff_vs_probe_json": max(diffs) if diffs else None,
            "alpha_equal_to_probe_json": all(alpha_equal) if alpha_equal else None, "n_checked_fits": len(diffs)}


# ------------------------------------------------------------------------------------------------ latents


@torch.no_grad()
def lehami_latents(model, obs0: torch.Tensor, acts: torch.Tensor) -> Dict[str, torch.Tensor]:
    """The tokens of ``cloth_experiment.lehami_features`` before pooling: step 0 = the extracted state, steps 1..K the
    rollout. ``z_k`` ``(B, K + 1, N_K, D)``, ``z_v`` ``(B, K + 1, N_V, D)`` (the proprio token, if any, included)."""
    z_k, z_v = model.encode_tokens(obs0, None)
    k_seq, v_seq = model.rollout(z_k, z_v, acts)
    return {"z_k": torch.cat([z_k[:, None], k_seq], 1).float(), "z_v": torch.cat([z_v[:, None], v_seq], 1).float()}


@torch.no_grad()
def dinowm_visual_latents(model, obs0: torch.Tensor, acts: torch.Tensor, visual_dims: int) -> torch.Tensor:
    """The loop of ``cloth_experiment.dinowm_features`` (same calls), returning the visual part of every step's latent
    ``(B, K + 1, P, visual_dims)`` instead of its patch mean."""
    b, steps = obs0.shape[0], acts.shape[1]
    z = model.encode({"visual": obs0, "proprio": torch.zeros(b, 1, 1, device=obs0.device)}, acts[:, 0:1])
    out = [z[:, -1:, :, :visual_dims]]
    for k in range(1, steps + 1):
        zp = model.predict(z[:, -1:])
        new = zp[:, -1:].clone()
        out.append(new[..., :visual_dims].clone())
        if k < steps:
            new = model.replace_actions_from_z(new, acts[:, k : k + 1])
        z = torch.cat([z, new], 1)
    return torch.cat(out, dim=1)


@torch.no_grad()
def decode_visual(model, z_vis: torch.Tensor, chunk: int = 64) -> torch.Tensor:
    """DINO-WM decoder on visual latents ``(B, T, P, V)`` -> frames ``(B, T, 3, H, W)`` in about [-1, 1]
    (``VWorldModel.decode_obs`` passes exactly this tensor to ``decoder``)."""
    b, t = z_vis.shape[:2]
    flat = z_vis.flatten(0, 1)
    outs = []
    for i in range(0, flat.shape[0], chunk):
        o = model.decoder(flat[i : i + chunk].unsqueeze(1))
        outs.append((o[0] if isinstance(o, (tuple, list)) else o).float())
    return torch.cat(outs).unflatten(0, (b, t))


def decoder_status(model) -> Tuple[bool, str]:
    dec = getattr(model, "decoder", None)
    if dec is None:
        return False, "the checkpoint has no decoder (model.decoder is None or missing)"
    if not any(True for _ in dec.parameters()):
        return False, "the checkpoint's decoder has no parameters"
    return True, "model.decoder present"


# ------------------------------------------------------------------------------------------------ plots


def plot_per_episode(path: Path, sub: Sequence[Dict[str, Any]], true_ratio: Sequence[float], pred: Dict[str, np.ndarray],
                     seed: int) -> None:
    plt = _matplotlib()
    n = len(sub)
    ncol = min(6, n)
    nrow = int(np.ceil(n / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(3.0 * ncol, 2.5 * nrow), squeeze=False, sharex=True)
    steps = np.arange(next(iter(pred.values())).shape[1])
    for j, ax in enumerate(axes.ravel()):
        if j >= n:
            ax.axis("off")
            continue
        ax.axhline(true_ratio[j], color="k", ls="--", lw=1, label="true")
        for name, color in (("lehami", "tab:blue"), ("dinowm", "tab:orange")):
            if name in pred:
                ax.plot(steps, pred[name][j], color=color, marker="o", ms=2.5, lw=1, label=name)
        ax.set_title(f"{sub[j]['level']} #{sub[j]['number']}", fontsize=8)
        ax.set_yscale("log")
        ax.tick_params(labelsize=7)
    axes[0][0].legend(fontsize=6)
    fig.supxlabel("rollout step", fontsize=9)
    fig.supylabel("predicted area ratio (log axis)", fontsize=9)
    fig.suptitle(f"seed {seed}: ridge read-out of the area ratio along the open-loop rollout (qualitative, not judged)", fontsize=9)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=110)
    plt.close(fig)


def plot_by_level(path: Path, by_level: Dict[str, Any], levels: Sequence[str], ratio: Dict[str, float], seed: int,
                  steps: Sequence[int] = PLOT_STEPS) -> None:
    plt = _matplotlib()
    fig, axes = plt.subplots(1, len(steps), figsize=(3.6 * len(steps), 3.6), squeeze=False, sharey=True)
    x = np.array([ratio[l] for l in levels])
    lo, hi = float(x.min()) * 0.8, float(x.max()) * 1.25
    for ax, k in zip(axes[0], steps):
        ax.plot([lo, hi], [lo, hi], color="k", ls="--", lw=1, label="y = x")
        for name, color in (("lehami", "tab:blue"), ("dinowm", "tab:orange")):
            if name in by_level:
                m = np.array([by_level[name][str(k)][l]["mean"] for l in levels])
                s = np.array([by_level[name][str(k)][l]["sd"] for l in levels])
                ax.errorbar(x, m, yerr=s, color=color, marker="o", ms=3, lw=1, capsize=2, label=name)
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_title(f"step {k}", fontsize=9)
        ax.set_xlabel("true area ratio", fontsize=8)
        ax.tick_params(labelsize=7)
    axes[0][0].set_ylabel("predicted area ratio (mean, +-1 SD over test episodes)", fontsize=8)
    axes[0][0].legend(fontsize=7)
    fig.suptitle(f"seed {seed}: predicted vs true area ratio by size level (qualitative, not judged)", fontsize=9)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=110)
    plt.close(fig)


def plot_loss_curves(path: Path, records: Sequence[Dict[str, Any]], seed: int) -> List[str]:
    """One panel per metric that exists as both ``train_<m>`` and ``val_<m>``; returns the metric names."""
    plt = _matplotlib()
    keys = [k[len("train_"):] for k in records[0] if k.startswith("train_") and f"val_{k[len('train_'):]}" in records[0]
            and isinstance(records[0][k], (int, float))]
    fig, axes = plt.subplots(1, max(1, len(keys)), figsize=(4.2 * max(1, len(keys)), 3.4), squeeze=False)
    epochs = [r["epoch"] for r in records]
    for ax, key in zip(axes[0], keys):
        ax.plot(epochs, [r[f"train_{key}"] for r in records], marker="o", ms=3, label="train")
        ax.plot(epochs, [r[f"val_{key}"] for r in records], marker="o", ms=3, label="validation")
        ax.set_title(key, fontsize=9)
        ax.set_xlabel("epoch", fontsize=8)
        ax.tick_params(labelsize=7)
    axes[0][0].legend(fontsize=7)
    fig.suptitle(f"seed {seed}: LeHami loss per epoch (train/metrics.jsonl)", fontsize=9)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return keys


# ------------------------------------------------------------------------------------------------ the stage


def stage_qualitative(cfg: Dict[str, Any], seed: int, device: torch.device, helpers: Any) -> Dict[str, Any]:
    """``helpers`` is ``lehami.cloth_experiment`` (passed in to avoid a circular import)."""
    ce = helpers
    q = qcfg(cfg)
    out_root = Path(cfg["output_dir"]) / "qualitative"
    sdir = out_root / f"s{seed}"
    sdir.mkdir(parents=True, exist_ok=True)
    plan = ce.make_plan(cfg)
    rows, n_train = plan.rows()
    sub_idx = select_subset(rows, n_train, plan.levels, int(q["per_level"]))
    sub = [rows[i] for i in sub_idx]
    fs, steps = int(cfg["data"]["frameskip"]), int(cfg["rollout"]["steps"])
    ratio = cfg["data"]["area_ratio"]
    true_ratio = [float(ratio[r["level"]]) for r in sub]
    frames = cd.Frames(ce.expand_env(cfg["data"]["frame_cache"])["dir"])
    result: Dict[str, Any] = {
        "note": "qualitative only; not part of the verdict",
        "subset_rule": f"first {q['per_level']} test episodes of each of the {len(plan.levels)} levels (config qualitative.per_level)",
        "subset": [{"level": r["level"], "split": r["split"], "number": r["number"], "row": i} for r, i in zip(sub, sub_idx)],
        "out_dir": str(sdir), "files": {}, "skipped": {}}
    plt_ok = _matplotlib() is not None
    if not plt_ok:
        result["skipped"]["plots"] = "matplotlib is not importable; PNG plots skipped, numbers are in predictions.json"

    # real strips (seed independent): video frame 5 * step is the real counterpart of rollout step `step`
    real = {}
    for r in sub:
        real[(r["split"], r["number"])] = frames.read(r["split"], r["number"], [fs * k for k in range(steps + 1)])
        save_strip(out_root / "episodes" / f"{r['level']}_{r['number']}_real.png", [real[(r["split"], r["number"])]])
    result["files"]["real_strips"] = str(out_root / "episodes")
    result["real_frame_indices"] = [fs * k for k in range(steps + 1)]

    # predicted area ratio from refitted probes (same code / rows / features / probe-seed convention as the probe stage)
    probe_json = json.loads((ce.seed_dir(cfg, seed) / "probe.json").read_text())
    models = ce.probe_models(cfg)
    test_levels = np.array([r["level"] for r in rows[n_train:]])
    by_level: Dict[str, Any] = {}
    per_episode: Dict[str, np.ndarray] = {}
    fit_info: Dict[str, Any] = {}
    all_steps = list(range(steps + 1))
    for name in models:
        data = np.load(ce.seed_dir(cfg, seed) / f"features_{name}.npz")
        if str(data["digest"]) != ce.rows_digest(rows):
            raise ValueError(f"{name} features were extracted for other rows than the current plan")
        info = refit_predictions(data["feats"], rows, n_train, cfg["probe"], q["probe_seeds"], all_steps, probe_json.get(name))
        pred = np.exp(info.pop("log_pred"))  # (steps + 1, n_test): predicted area ratio
        fit_info[name] = info
        per_episode[name] = np.stack([pred[:, i - n_train] for i in sub_idx])  # (n_sub, steps + 1)
        by_level[name] = {str(k): {l: {"mean": float(pred[k][test_levels == l].mean()), "sd": float(pred[k][test_levels == l].std()),
                                       "n": int((test_levels == l).sum())} for l in plan.levels} for k in all_steps}
    result["probe_refit"] = {"seeds": [int(s) for s in q["probe_seeds"]], "probe_stage_seeds": cfg["probe"]["seeds"],
                             "what": "ridge refitted per (model, step, probe seed) with cloth_probe.fit_predict on the probe stage's rows "
                                     "and features; predicted area ratio = exp(prediction), mean over the listed probe seeds",
                             "check_vs_probe_json": fit_info}
    preds_json = {"true_area_ratio_per_episode": true_ratio, "episodes": result["subset"],
                  "predicted_area_ratio_per_episode": {m: per_episode[m].tolist() for m in models},
                  "by_level": by_level, "levels": list(plan.levels), "true_area_ratio_by_level": {l: ratio[l] for l in plan.levels}}
    (sdir / "predictions.json").write_text(json.dumps(preds_json))
    result["files"]["predictions"] = str(sdir / "predictions.json")
    if plt_ok:
        plot_per_episode(sdir / "area_ratio_per_episode.png", sub, true_ratio, per_episode, seed)
        plot_by_level(sdir / "area_ratio_by_level.png", by_level, plan.levels, ratio, seed, [k for k in PLOT_STEPS if k <= steps])
        result["files"]["area_ratio_per_episode"] = str(sdir / "area_ratio_per_episode.png")
        result["files"]["area_ratio_by_level"] = str(sdir / "area_ratio_by_level.png")

    # loss curves
    metrics_file = ce.seed_dir(cfg, seed) / "train" / "metrics.jsonl"
    if plt_ok and metrics_file.is_file():
        recs = [json.loads(l) for l in metrics_file.read_text().splitlines() if l.strip()]
        if recs:
            result["loss_curve_metrics"] = plot_loss_curves(sdir / "loss_curves.png", recs, seed)
            result["files"]["loss_curves"] = str(sdir / "loss_curves.png")
    elif not metrics_file.is_file():
        result["skipped"]["loss_curves"] = f"{metrics_file} not found"

    # rollout latents (and DINO-WM decoded frames) of the subset: one GPU pass per model, same inputs as the extract stages
    bs = int(cfg["rollout"]["batch_episodes"])
    obs, acts, _ = ce.row_inputs(plan, frames, sub, cfg, False)
    ce.set_seed(seed)
    arrays: Dict[str, np.ndarray] = {"episode_split": np.array([r["split"] for r in sub]),
                                     "episode_number": np.array([r["number"] for r in sub]),
                                     "episode_level": np.array([r["level"] for r in sub])}
    if "lehami" in models:
        ckpt = ce.seed_dir(cfg, seed) / "train" / f"{cfg['rollout']['checkpoint']}.pt"
        model = ce.load_model(ckpt, device, encoder=ce.make_encoder(cfg))[0]
        zs = [lehami_latents(model, obs[i : i + bs].to(device), acts[i : i + bs].to(device)) for i in range(0, len(sub), bs)]
        arrays["lehami_z_k"] = torch.cat([z["z_k"] for z in zs]).cpu().numpy().astype(np.float32)
        arrays["lehami_z_v"] = torch.cat([z["z_v"] for z in zs]).cpu().numpy().astype(np.float32)
        result["lehami_latents"] = {"z_k": list(arrays["lehami_z_k"].shape), "z_v": list(arrays["lehami_z_v"].shape),
                                    "layout": "(episode, rollout step 0..K, token, dim); step 0 = extracted state of frame 0",
                                    "checkpoint": str(ckpt)}
        del model
    if "dinowm" in models:
        dmodel, epoch = ce.load_dinowm(cfg, seed, device)
        dims = int(cfg["dinowm"]["visual_dims"])
        vis = torch.cat([dinowm_visual_latents(dmodel, obs[i : i + bs].to(device), acts[i : i + bs].to(device), dims)
                         for i in range(0, len(sub), bs)])
        arrays["dinowm_visual_z"] = vis.cpu().numpy().astype(np.float16)
        result["dinowm_latents"] = {"visual_z": list(arrays["dinowm_visual_z"].shape), "dtype": "float16",
                                    "layout": f"(episode, rollout step 0..K, patch, {dims}); step 0 = encoded frame 0", "epoch": epoch}
        ok, why = decoder_status(dmodel)
        if not q["dinowm_decode"]:
            result["skipped"]["dinowm_decoded"] = "qualitative.dinowm_decode is false"
        elif not ok:
            result["skipped"]["dinowm_decoded"] = why
        else:
            dec_dir = sdir / "dinowm_decoded"
            mse = []
            for i, r in enumerate(sub):
                dec = decode_visual(dmodel, vis[i : i + 1].float())[0]
                dec_u8 = to_u8(dec)
                real_u8 = real[(r["split"], r["number"])]
                if dec_u8.shape != real_u8.shape:
                    raise ValueError(f"decoded frames {dec_u8.shape} differ from real frames {real_u8.shape}")
                mse.append(((dec_u8.astype(np.float32) - real_u8.astype(np.float32)) ** 2).mean(axis=(1, 2, 3)) / 255.0 ** 2)
                save_strip(dec_dir / f"{r['level']}_{r['number']}.png", [real_u8, dec_u8])
            result["dinowm_decoded"] = {
                "dir": str(dec_dir), "rows": "row 1 real frames (video frame 5 * step), row 2 DINO-WM decoder output of the predicted latent",
                "decoder_status": why,
                "mse_to_real_by_step_0_1_scale": np.mean(mse, axis=0).tolist(),
                "note": "mean over the subset of the pixel MSE (values in [0, 1]) between the decoded and the real frame of the same step; "
                        "step 0 is the decoder applied to the encoded real frame (reconstruction)"}
            result["files"]["dinowm_decoded"] = str(dec_dir)
        del dmodel
    if q["save_latents"]:
        np.savez(sdir / "rollout_latents.npz", **arrays)
        result["files"]["rollout_latents"] = str(sdir / "rollout_latents.npz")
    return result
