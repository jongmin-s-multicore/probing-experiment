"""Experiment 026 runner: LeHami vs DINO-WM size read-out along an open-loop rollout on cloth-sim (mid4).

    source thread0/repro/env.sh
    python -m lehami.cloth_experiment --config experiments/026_lehami_cloth_size/config.yaml --check
    python -m lehami.cloth_experiment --config ... --smoke
    python -m lehami.cloth_experiment --config ...            # needs ``approved: true``

Per training seed ``s`` (stages in this order, each in its own subprocess, ``<output_dir>/s<seed>/<stage>.json`` marks it done):

* ``train``           LeHami on the DINO-WM mid4 episodes (frame cache), resumes from ``train/last.pt``;
* ``extract_lehami``  rollout from frame 0 (single frame, real actions), pooled [mean Z_V | mean Z_K] at steps 0..12;
* ``extract_dinowm``  the same for the DINO-WM mid4 checkpoint of the same seed number (epoch 15), patch-mean z[:384];
* ``probe``           the 002 / 022 ridge read-out per step (+ label permutation control), both models;
* ``qualitative``     (optional, only when listed in the config's ``stages``; 026 since 2026-12-06) plots / frames / latents of a
                      fixed subset of test episodes, ``lehami.cloth_qualitative``; not part of the verdict.

Optional top-level config key ``precision: tf32 | fp32`` (``lehami.planning_precision.apply_stage``): set in every unit
process before any model is built and recorded in each unit json and in the provenance; a missing key leaves the torch
defaults (027 and older configs run as before). Optional env ``CLOTH_NUM_WORKERS`` overrides ``train.num_workers`` (recorded).
Per-seed GPU parallelism: ``--unit SEED STAGE`` runs one unit in this process (e.g. ``CUDA_VISIBLE_DEVICES=1 ... --unit 1 train``);
a later call without ``--unit`` skips every unit whose json exists.

``results.json`` collects every stage result found on disk and the verdict of ``lehami.verdict.judge_paired``; at the
end the output directory is copied to ``drive.remote/<name>`` with rclone. Same stage / retry / resume conventions as
``lehami.experiment`` (whose helpers are reused).

Used by experiment 027 as well (``--section``, see ``experiment.load_config``), with three optional settings; a config
without them (026) runs as before:

* ``model.proprio: true`` with ``data.proprio``: the model gets the plan's proprio (``cloth_data.cumulative_action``).
  The read-out feature stays the mean of the visual tokens; the proprio tokens are left out.
* ``probe.models``: the models probed in this run (default ``[lehami, dinowm]``).
* ``reference`` (``dir``, ``models: {name here: model there}``): probe results of an earlier run, copied per seed from
  ``<dir>/s<seed>/probe.json`` into this run's probe result after checking that they were made on the same rows with
  the same probe seeds.
"""

from __future__ import annotations

import argparse
import datetime
import hashlib
import importlib.util
import json
import shutil
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple
import os

# Before numpy/torch load: their BLAS/OpenMP pools size themselves from the host's CPU count (128 on the RunPod
# pod) although the container's cgroup allows 13.6 cores; the probe's tiny SVDs then ran 20+ min with ~190
# spinning threads (smoke, 2026-12-05). Speed only. An explicit value in the environment wins.
for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_var, "8")

import numpy as np
import torch
import torch.nn as nn
import yaml
from torch.utils.data import DataLoader

from . import cloth_data as cd
from . import cloth_probe as cp
from . import experiment as exp
from .benchmarks import expand_env, use_thread0
from .evaluate import find_non_finite, load_model
from .models.lehami_world_model import LeHamiWorldModel
from .train import fit, resolve_device, set_seed
from .verdict import judge

DATASET = "cloth_size"
STAGES = ("train", "extract_lehami", "extract_dinowm", "probe", "qualitative")
MODEL_STAGE = {"lehami": "extract_lehami", "dinowm": "extract_dinowm"}
log = exp.log


# ------------------------------------------------------------------------------------------------ config helpers


def data_cfg(cfg: Dict[str, Any]) -> Dict[str, Any]:
    return expand_env(cfg["data"])


def make_plan(cfg: Dict[str, Any]) -> cd.Plan:
    return cd.Plan(data_cfg(cfg))


def rows_digest(rows: Sequence[Dict[str, Any]]) -> str:
    return hashlib.sha1(";".join(f"{r['split']}:{r['number']}" for r in rows).encode()).hexdigest()


def seed_dir(cfg: Dict[str, Any], seed: int) -> Path:
    return Path(cfg["output_dir"]) / f"s{seed}"


def total_steps_and_epochs(tcfg: Dict[str, Any]) -> Tuple[int, int, int]:
    total, per = int(tcfg["total_steps"]), int(tcfg["steps_per_epoch"])
    if per < 1 or total % per != 0:
        raise ValueError(f"train.total_steps {total} must be a multiple of train.steps_per_epoch {per}")
    return total, per, total // per


def probe_models(cfg: Dict[str, Any]) -> List[str]:
    """The models whose features this run probes (``probe.models``; default: both)."""
    return list((cfg.get("probe") or {}).get("models") or MODEL_STAGE)


def reference_probe_file(cfg: Dict[str, Any], seed: int) -> Optional[Path]:
    """``<reference.dir>/s<seed>/probe.json`` of the run this one is compared with, or None without ``reference``."""
    spec = cfg.get("reference")
    return exp.REPO_ROOT / spec["dir"] / f"s{seed}" / "probe.json" if spec else None


# ------------------------------------------------------------------------------------------------ encoders and the DINO-WM side


class StubEncoder(nn.Module):
    """Selftest only: fixed random strided conv, frames ``(N, 3, H, W)`` -> ``(N, (H/4)^2, emb_dim)``."""

    def __init__(self, emb_dim: int = 16, image_size: int = 16, seed: int = 1234):
        super().__init__()
        gen = torch.Generator().manual_seed(seed)
        self.conv = nn.Conv2d(3, emb_dim, 4, stride=4, bias=False)
        with torch.no_grad():
            self.conv.weight.copy_(torch.randn(self.conv.weight.shape, generator=gen))
        self.emb_dim = emb_dim
        self.num_patches = (image_size // 4) ** 2

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.conv(x).flatten(2).transpose(1, 2)


def make_encoder(cfg: Dict[str, Any]) -> nn.Module:
    spec = cfg["encoder"]
    if spec["kind"] == "stub":
        return StubEncoder(image_size=cfg["data"]["image_size"], **spec.get("kwargs", {}))
    if spec["kind"] == "dinov2":
        from .benchmarks import FrozenDinoEncoder

        use_thread0(Path(cfg["thread0_dir"]))
        return FrozenDinoEncoder(spec.get("name", "dinov2_vits14"), cfg["data"]["image_size"])
    raise ValueError(f"unknown encoder kind {spec['kind']!r}")


class StubDinoWM(nn.Module):
    """Selftest only: the interface of thread0's VWorldModel that the rollout code uses (``encode``, ``predict``,
    ``replace_actions_from_z``); z = [visual (V) | proprio-like filler (2) | action (A)] per patch."""

    def __init__(self, encoder: nn.Module, action_dim: int, seed: int):
        super().__init__()
        gen = torch.Generator().manual_seed(100 + seed)
        self.encoder = encoder
        v = encoder.emb_dim
        self.v, self.a = v, action_dim
        self.act = nn.Linear(action_dim, action_dim, bias=False)
        self.mix = nn.Linear(v + action_dim, v)
        with torch.no_grad():
            for p in list(self.act.parameters()) + list(self.mix.parameters()):
                p.copy_(torch.randn(p.shape, generator=gen) * 0.3)

    def encode(self, obs: Dict[str, torch.Tensor], act: torch.Tensor) -> torch.Tensor:
        vis = obs["visual"]
        b, t = vis.shape[:2]
        e = self.encoder(vis.flatten(0, 1)).unflatten(0, (b, t))
        ae = self.act(act)[:, :, None, :].expand(-1, -1, e.shape[2], -1)
        return torch.cat([e, torch.zeros(b, t, e.shape[2], 2), ae], dim=-1)

    def predict(self, z: torch.Tensor) -> torch.Tensor:
        vis, act = z[..., : self.v], z[..., -self.a:]
        new = torch.tanh(self.mix(torch.cat([vis, act], -1))) + vis
        return torch.cat([new, z[..., self.v : -self.a], act], -1)

    def replace_actions_from_z(self, z: torch.Tensor, act: torch.Tensor) -> torch.Tensor:
        ae = self.act(act)[:, :, None, :].expand(-1, -1, z.shape[2], -1)
        z[..., -self.a:] = ae
        return z


def load_dinowm(cfg: Dict[str, Any], seed: int, device: torch.device):
    """The DINO-WM mid4 checkpoint of this seed number, like experiments/002 ``model_io.load_world_model`` (trusted
    pickles of our own Drive folder). Returns ``(model, epoch)``."""
    spec = cfg["dinowm"]
    if spec["kind"] == "stub":
        enc = make_encoder(cfg)
        return StubDinoWM(enc, len(cfg["data"]["action_dims"]) * cfg["data"]["frameskip"], seed).to(device).eval(), int(spec["epoch"])
    src = expand_env(spec["src"])
    if src not in sys.path:
        sys.path.insert(0, src)
    import hydra
    from omegaconf import OmegaConf

    run = Path(expand_env(spec["ckpt_base"])) / "outputs" / spec["run"].format(seed=seed)
    ocfg = OmegaConf.load(run / "hydra.yaml")
    payload = torch.load(run / "checkpoints" / f"model_{spec['epoch']}.pth", map_location=device, weights_only=False)
    parts = {k: payload[k].to(device) for k in ("predictor", "decoder", "proprio_encoder", "action_encoder")}
    encoder = (payload["encoder"] if "encoder" in payload else hydra.utils.instantiate(ocfg.encoder)).to(device)
    model = hydra.utils.instantiate(
        ocfg.model, encoder=encoder, proprio_encoder=parts["proprio_encoder"], action_encoder=parts["action_encoder"],
        predictor=parts["predictor"], decoder=parts["decoder"], proprio_dim=ocfg.proprio_emb_dim, action_dim=ocfg.action_emb_dim,
        concat_dim=ocfg.concat_dim, num_action_repeat=ocfg.num_action_repeat, num_proprio_repeat=ocfg.num_proprio_repeat)
    model.to(device).eval()
    for p in model.parameters():
        p.requires_grad_(False)
    return model, int(payload["epoch"])


# ------------------------------------------------------------------------------------------------ feature extraction


def row_inputs(plan: cd.Plan, frames: cd.Frames, rows: Sequence[Dict[str, Any]], cfg: Dict[str, Any],
               with_proprio: bool = False):
    """Frame 0 ``(E, 1, 3, H, W)`` in [-1, 1], the 12 action chunks ``(E, 12, frameskip * n_dims)`` of each row and,
    with ``with_proprio``, the proprio of frame 0 ``(E, 1, n_dims)`` (None otherwise)."""
    fs, steps = cfg["data"]["frameskip"], cfg["rollout"]["steps"]
    obs = torch.stack([cd.to_model_input(frames.read(r["split"], r["number"], [0])) for r in rows])
    acts = torch.stack([cd.chunk_actions(plan.actions_of(r["split"], r["number"]), fs, 0, steps) for r in rows])
    proprio = torch.stack([plan.proprio_of(r["split"], r["number"])[:1] for r in rows]) if with_proprio else None
    return obs, acts, proprio


@torch.no_grad()
def lehami_features(model: LeHamiWorldModel, obs0: torch.Tensor, acts: torch.Tensor,
                    proprio0: Optional[torch.Tensor] = None) -> torch.Tensor:
    """Open loop from one frame: state of frame 0 from the frame alone (no motion information, as the planner and
    ``static_init`` start), then ``acts.shape[1]`` predicted steps. Feature = [mean over Z_V tokens | mean over Z_K tokens];
    ``(B, steps + 1, 2 * dim)`` with step 0 = the extracted state.

    A model with proprio also needs ``proprio0`` ``(B, 1, D_p)``. The means are over the visual tokens only (the proprio
    token of each stream is left out), so the feature has the same definition and size with and without proprio."""
    z_k, z_v = model.encode_tokens(obs0, proprio0)
    k_seq, v_seq = model.rollout(z_k, z_v, acts)
    visual = model.visual_tokens
    first = torch.cat([visual(z_v).mean(1), visual(z_k).mean(1)], dim=-1)[:, None]
    rest = torch.cat([visual(v_seq).mean(2), visual(k_seq).mean(2)], dim=-1)
    return torch.cat([first, rest], dim=1).float()


@torch.no_grad()
def dinowm_features(model, obs0: torch.Tensor, acts: torch.Tensor, visual_dims: int) -> torch.Tensor:
    """experiments/002 ``model_io.rollout`` from frame 0 with ``num_hist`` 1: step 0 = the encoded frame, step k = the k-th
    predicted latent (the action part of each new latent replaced by the real action embedding). Feature = first
    ``visual_dims`` dims, fp16 cast then float32 patch mean (006 pooling); ``(B, steps + 1, visual_dims)``."""
    b = obs0.shape[0]
    steps = acts.shape[1]
    z = model.encode({"visual": obs0, "proprio": torch.zeros(b, 1, 1, device=obs0.device)}, acts[:, 0:1])
    pooled = [z[:, -1:, :, :visual_dims]]
    for k in range(1, steps + 1):
        zp = model.predict(z[:, -1:])
        new = zp[:, -1:].clone()
        pooled.append(new[..., :visual_dims].clone())
        if k < steps:
            new = model.replace_actions_from_z(new, acts[:, k : k + 1])
        z = torch.cat([z, new], 1)
    vis = torch.cat(pooled, dim=1)  # (B, steps + 1, P, V)
    return vis.to(torch.float16).float().mean(dim=2)


def extract(cfg: Dict[str, Any], seed: int, device: torch.device, which: str) -> Dict[str, Any]:
    plan = make_plan(cfg)
    rows, n_train = plan.rows()
    frames = cd.Frames(expand_env(cfg["data"]["frame_cache"])["dir"])
    bs = int(cfg["rollout"]["batch_episodes"])
    out_file = seed_dir(cfg, seed) / f"features_{which}.npz"
    set_seed(seed)
    with_proprio = False
    if which == "lehami":
        ckpt = seed_dir(cfg, seed) / "train" / f"{cfg['rollout']['checkpoint']}.pt"
        model = load_model(ckpt, device, encoder=make_encoder(cfg))[0]
        with_proprio = model.proprio_dim > 0
        info = {"checkpoint": str(ckpt), "feature": "[mean Z_V tokens | mean Z_K tokens]"}
        if with_proprio:
            if plan.proprio_dim != model.proprio_dim:
                raise ValueError(f"the model has proprio_dim {model.proprio_dim}, the data section gives {plan.proprio_dim}")
            info["feature"] = "[mean Z_V visual tokens | mean Z_K visual tokens] (the proprio tokens are left out)"
        fn = lambda o, a, p: lehami_features(model, o, a, p)  # noqa: E731
    else:
        model, epoch = load_dinowm(cfg, seed, device)
        if epoch != int(cfg["dinowm"]["epoch"]):
            raise ValueError(f"DINO-WM checkpoint has epoch {epoch}, config says {cfg['dinowm']['epoch']}")
        dims = int(cfg["dinowm"]["visual_dims"])
        info = {"run": cfg["dinowm"].get("run", "stub").format(seed=seed), "epoch": epoch, "feature": f"patch-mean of z[..., :{dims}] (fp16 then fp32)"}
        fn = lambda o, a, p: dinowm_features(model, o, a, dims)  # noqa: E731
    chunks = []
    for i in range(0, len(rows), bs):
        obs, acts, proprio = row_inputs(plan, frames, rows[i : i + bs], cfg, with_proprio)
        chunks.append(fn(obs.to(device), acts.to(device), None if proprio is None else proprio.to(device)).cpu().numpy())
    feats = np.concatenate(chunks).astype(np.float32)
    out_file.parent.mkdir(parents=True, exist_ok=True)
    np.savez(out_file, feats=feats, digest=rows_digest(rows), n_train=n_train)
    return dict(info, features_file=str(out_file), shape=list(feats.shape), n_train_rows=n_train, rows_digest=rows_digest(rows),
                finite=bool(np.isfinite(feats).all()))


# ------------------------------------------------------------------------------------------------ stages


def stage_train(cfg: Dict[str, Any], seed: int, device: torch.device) -> Dict[str, Any]:
    plan = make_plan(cfg)
    dcfg, tcfg, mcfg = cfg["data"], cfg["train"], dict(cfg["model"])
    use_proprio = bool(mcfg.pop("proprio", False))  # a switch of the runner, not a model argument
    if use_proprio and not plan.proprio_dim:
        raise ValueError("model.proprio is true but the data section has no 'proprio'")
    total, per, epochs = total_steps_and_epochs(tcfg)
    cache_dir = expand_env(dcfg["frame_cache"])["dir"]
    seq_len = mcfg.get("history", 2) + tcfg["rollout_horizon"]
    set_seed(seed)
    train_ds = cd.ClothClips(plan, cache_dir, cd.train_entries(plan, "train"), seq_len, dcfg["frameskip"],
                             with_proprio=use_proprio)
    val_ds = cd.ClothClips(plan, cache_dir, cd.train_entries(plan, "val"), seq_len, dcfg["frameskip"],
                           start_stride=tcfg.get("val_start_stride", 8), with_proprio=use_proprio)
    num_workers = int(os.environ.get("CLOTH_NUM_WORKERS") or tcfg.get("num_workers", 0))
    kw = dict(batch_size=tcfg["batch_size"], num_workers=num_workers, collate_fn=cd.collate_clips,
              pin_memory=torch.cuda.is_available())
    train_loader = DataLoader(train_ds, shuffle=True, drop_last=len(train_ds) > tcfg["batch_size"], **kw)
    val_loader = DataLoader(val_ds, shuffle=False, **kw)
    if len(train_loader) < per:  # fit would silently run fewer steps per epoch than planned
        raise ValueError(f"train.steps_per_epoch {per} exceeds the {len(train_loader)} batches of one pass over the "
                         f"{len(train_ds)} training clips")
    encoder = make_encoder(cfg)
    model = LeHamiWorldModel(enc_dim=encoder.emb_dim, num_patches=encoder.num_patches,
                             action_dim=len(dcfg["action_dims"]) * dcfg["frameskip"], encoder=encoder,
                             proprio_dim=plan.proprio_dim if use_proprio else 0,
                             **mcfg, rollout_horizon=tcfg["rollout_horizon"]).to(device)
    use_amp = bool(tcfg.get("amp")) and device.type == "cuda"
    out = seed_dir(cfg, seed) / "train"
    summary = fit(model, train_loader, val_loader, out, epochs=epochs, lr=tcfg["lr"], weight_decay=tcfg["weight_decay"],
                  device=device, use_amp=use_amp, seed=seed, max_train_batches=per,
                  max_val_batches=tcfg.get("max_val_batches"), resume=True)
    records = [json.loads(l) for l in (out / "metrics.jsonl").read_text().splitlines()]
    steps_done = summary["epochs"] * summary["steps_per_epoch"]
    last = records[-1]["time_s"] / max(1, summary["steps_per_epoch"]) if records else None
    ref = int(tcfg.get("reference_total_steps", total))
    summary.update(
        planned_total_steps=total, optimizer_steps=steps_done, steps_per_epoch_planned=per,
        full_run_reference_steps=ref, seconds_per_step_last_epoch=last,
        projected_full_train_seconds=None if last is None else last * ref,
        num_train_clips=len(train_ds), num_val_clips=len(val_ds), num_train_episodes=len(train_ds.entries),
        num_val_episodes=len(val_ds.entries), amp=use_amp, num_workers=num_workers, batch_size=tcfg["batch_size"],
        trainable_parameters=sum(p.numel() for p in model.parameters() if p.requires_grad), model_config=model.config)
    return summary


def stage_probe(cfg: Dict[str, Any], seed: int, device: torch.device) -> Dict[str, Any]:
    plan = make_plan(cfg)
    rows, n_train = plan.rows()
    pcfg = cfg["probe"]
    steps = list(range(int(cfg["rollout"]["steps"]) + 1))
    result: Dict[str, Any] = {"definition": {
        "label": "log nominal area ratio of the episode's size (002 primary target), one sample per episode",
        "train_rows": f"{n_train} probe-training rows = first {cfg['data']['probe_train_per_level']} mid4-selected episodes of each of {plan.train_levels}",
        "test_rows": f"{len(rows) - n_train} rows = first {cfg['data']['test_per_level']} episodes of each of 9 test splits",
        "roles": cp.ROLES, "probe": "exp002.directions.ridge_fit, GroupKFold inner CV, refitted per (model, step); mean over probe seeds",
        "permutation_control": "training labels permuted across training rows, same probe, same test rows"},
        "probe_seeds": pcfg["seeds"], "rows_digest": rows_digest(rows)}
    reference = None
    reference_file = reference_probe_file(cfg, seed)
    if reference_file is not None:  # checked before the probes: it has to be the same rows and the same probe seeds
        if not reference_file.is_file():
            raise FileNotFoundError(f"reference probe result not found: {reference_file}")
        reference = json.loads(reference_file.read_text())
        for key in ("rows_digest", "probe_seeds"):
            if reference.get(key) != result[key]:
                raise ValueError(f"{reference_file}: {key} {reference.get(key)!r} differs from this run's {result[key]!r}")
    for model in probe_models(cfg):
        data = np.load(seed_dir(cfg, seed) / f"features_{model}.npz")
        if str(data["digest"]) != rows_digest(rows):
            raise ValueError(f"{model} features were extracted for other rows than the current plan")
        result[model] = cp.probe_model(data["feats"], rows, n_train, pcfg, plan.levels, steps)
        result[model]["feature_dim"] = int(data["feats"].shape[-1])
    if reference is not None:
        for name, source in cfg["reference"]["models"].items():
            if name in result:
                raise ValueError(f"reference.models: {name!r} is already a key of this run's probe result")
            if not isinstance(reference.get(source), dict) or "steps" not in reference[source]:
                raise KeyError(f"{reference_file} has no probe result for the model {source!r}")
            result[name] = dict(reference[source], source=str(reference_file))
    return result


def stage_extract_lehami(cfg, seed, device):
    return extract(cfg, seed, device, "lehami")


def stage_extract_dinowm(cfg, seed, device):
    return extract(cfg, seed, device, "dinowm")


def stage_qualitative(cfg, seed, device):
    from . import cloth_qualitative

    return cloth_qualitative.stage_qualitative(cfg, seed, device, sys.modules[__name__])


STAGE_FUNCTIONS = {"train": stage_train, "extract_lehami": stage_extract_lehami, "extract_dinowm": stage_extract_dinowm,
                   "probe": stage_probe, "qualitative": stage_qualitative}


def run_unit(cfg: Dict[str, Any], seed: int, stage: str) -> int:
    from . import planning_precision

    precision = planning_precision.apply_stage(cfg)  # every stage, before any model is built (missing key: torch defaults)
    device = resolve_device(cfg.get("device", "auto"))
    start = time.time()
    result = STAGE_FUNCTIONS[stage](cfg, seed, device)
    result.update(precision)
    result.update(stage_seconds=time.time() - start, device=str(device),
                  gpu=torch.cuda.get_device_name(device) if device.type == "cuda" else None)
    result["non_finite_keys"] = find_non_finite(result)
    exp.write_json(seed_dir(cfg, seed) / f"{stage}.json", result)
    return 0


# ------------------------------------------------------------------------------------------------ check, collect, main


def missing_prerequisite(cfg: Dict[str, Any], seed: int, stage: str) -> Optional[str]:
    sd = seed_dir(cfg, seed)
    if stage == "extract_lehami" and not (sd / "train.json").is_file():
        return "train is not done"
    if stage == "qualitative":
        for needed in ("train", "probe") + tuple(MODEL_STAGE[m] for m in probe_models(cfg)):
            if not (sd / f"{needed}.json").is_file():
                return f"{needed} is not done"
    if stage == "probe":
        for model in probe_models(cfg):
            st = MODEL_STAGE[model]
            if not (sd / f"{st}.json").is_file():
                return f"{st} is not done"
        reference_file = reference_probe_file(cfg, seed)
        if reference_file is not None and not reference_file.is_file():
            return f"reference probe result {reference_file} is missing"
    return None


def check_problems(cfg: Dict[str, Any], stages: Sequence[str]) -> List[str]:
    problems: List[str] = []
    mods = ["torch"]
    if cfg["encoder"]["kind"] == "dinov2":
        mods += ["torchvision", "einops"]
        if not (Path(cfg["thread0_dir"]) / "plan.py").is_file():
            problems.append(f"thread0 repository not found at {cfg['thread0_dir']}")
    if "extract_dinowm" in stages and cfg["dinowm"]["kind"] != "stub":
        mods += ["hydra", "omegaconf", "einops"]
    missing = [m for m in mods if importlib.util.find_spec(m) is None]
    if missing:
        problems.append(f"packages not importable: {', '.join(missing)}")
    try:
        data = data_cfg(cfg)
    except KeyError as error:
        return problems + [str(error.args[0])]
    root = Path(data["root"])
    if not root.is_dir():
        return problems + [f"data not found: {root}"]
    try:
        plan = cd.Plan(data)
    except Exception as error:  # noqa: BLE001
        return problems + [f"episode plan failed: {type(error).__name__}: {error}"]
    problems += cd.cache_problems(plan, data["frame_cache"]["dir"], data["image_size"], deep=True)
    problems += [f"probe settings: {p}" for p in cp.check_against_002(cfg["probe"], cfg["data"])]
    try:
        total_steps_and_epochs(cfg["train"])
    except ValueError as error:
        problems.append(str(error))
    if cfg.get("precision") not in (None, "tf32", "fp32"):
        problems.append(f"precision must be tf32 or fp32, got {cfg.get('precision')!r}")
    if "qualitative" in stages:
        q = cfg.get("qualitative") or {}
        if int(q.get("per_level", 2)) > int(cfg["data"]["test_per_level"]):
            problems.append("qualitative.per_level exceeds data.test_per_level")
        missing_q = [m for m in ("matplotlib", "PIL") if importlib.util.find_spec(m) is None]
        if missing_q:
            problems.append(f"qualitative stage: packages not importable: {', '.join(missing_q)}")
    unknown = [m for m in probe_models(cfg) if m not in MODEL_STAGE]
    if unknown:
        problems.append(f"probe.models: unknown models {unknown}; known are {list(MODEL_STAGE)}")
    if (cfg.get("model") or {}).get("proprio") and not plan.proprio_dim:
        problems.append("model.proprio is true but the data section has no 'proprio'")
    if "probe" in stages and cfg.get("reference"):
        for seed in cfg["seeds"]:
            if not reference_probe_file(cfg, seed).is_file():
                problems.append(f"reference probe result not found: {reference_probe_file(cfg, seed)}")
    if "extract_dinowm" in stages and cfg["dinowm"]["kind"] != "stub":
        try:
            src = Path(expand_env(cfg["dinowm"]["src"]))
            if not (src / "models" / "visual_world_model.py").is_file():
                problems.append(f"DINO-WM code not found: {src}/models/visual_world_model.py")
            for seed in cfg["seeds"]:
                run = Path(expand_env(cfg["dinowm"]["ckpt_base"])) / "outputs" / cfg["dinowm"]["run"].format(seed=seed)
                for f in (run / "hydra.yaml", run / "checkpoints" / f"model_{cfg['dinowm']['epoch']}.pth"):
                    if not f.is_file():
                        problems.append(f"DINO-WM file not found: {f}")
        except KeyError as error:
            problems.append(str(error.args[0]))
    return problems


def collect(cfg: Dict[str, Any], errors: Dict[Tuple[int, str], Dict[str, Any]]) -> Dict[str, Any]:
    node: Dict[str, Any] = {"seeds": {}}
    for seed in cfg["seeds"]:
        target = node["seeds"].setdefault(str(seed), {})
        for stage in STAGES:
            f = seed_dir(cfg, seed) / f"{stage}.json"
            if (seed, stage) in errors:
                target[stage] = errors[(seed, stage)]
            elif f.is_file():
                target[stage] = json.loads(f.read_text())
    return {DATASET: node}


def curves(datasets: Dict[str, Any], seeds: Sequence[int], metric: str) -> Dict[str, Any]:
    """Not judged: ``metric`` of every step (0..K) per model and seed, and the mean over seeds. The models are
    ``lehami`` and ``dinowm`` and then every other model found in the probe results (copied reference models)."""
    names = list(MODEL_STAGE)
    for s in seeds:
        probe = (datasets[DATASET]["seeds"].get(str(s)) or {}).get("probe") or {}
        names += [k for k, v in probe.items() if isinstance(v, dict) and "steps" in v and k not in names]
    out: Dict[str, Any] = {}
    for model in names:
        per = {}
        for s in seeds:
            try:
                steps = datasets[DATASET]["seeds"][str(s)]["probe"][model]["steps"]
                per[str(s)] = [steps[str(k)][metric] for k in range(len(steps))]
            except (KeyError, TypeError):
                continue
        if per:
            arr = np.array(list(per.values()), float)
            out[model] = {"seeds": per, "mean": np.nanmean(arr, 0).tolist(), "sd_ddof1": (np.nanstd(arr, 0, ddof=1).tolist() if len(arr) > 1 else None)}
    return out


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", required=True)
    parser.add_argument("--section", default=None, help="section of the config's 'benchmarks' (required when it has them)")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--stages", nargs="+", default=None, choices=STAGES)
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--no_upload", action="store_true")
    parser.add_argument("--unit", nargs=2, default=None, metavar=("SEED", "STAGE"))
    args = parser.parse_args(argv)
    config_path = Path(args.config).resolve()
    cfg, _ = exp.load_config(config_path, args.smoke, args.section)
    if cfg.get("runner") not in (None, "cloth"):
        raise SystemExit(f"section {args.section!r} is for the runner {cfg['runner']!r}, not for lehami.cloth_experiment")
    if args.unit:
        return run_unit(cfg, int(args.unit[0]), args.unit[1])
    section_args = ["--section", args.section] if args.section else []

    stages = [s for s in STAGES if s in (args.stages or cfg["stages"])]
    drive = {} if args.no_upload else (cfg.get("drive") or {})
    seeds = cfg["seeds"]
    problems = check_problems(cfg, stages) + exp.check_upload(drive)
    for p in problems:
        log(f"PROBLEM {p}")
    if problems:
        return 2
    if args.check:
        log(f"check passed: seeds {seeds}, stages {stages}, upload to {drive.get('remote')}")
        return 0
    if not args.smoke and not cfg.get("approved"):
        log("not started: set 'approved: true' in the config once the full run is approved, or use --smoke")
        return 2

    out_dir = Path(cfg["output_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "config.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False, allow_unicode=True))
    plan = make_plan(cfg)
    rows, n_train = plan.rows()
    plan_record = {
        "rule": cfg["data"]["select"], "n_probe_train_rows": n_train, "n_test_rows": len(rows) - n_train, "rows_digest": rows_digest(rows),
        "per_level": {l: {"n_train_selected": len(plan.train[l]), "n_val": len(plan.val[l]), "n_probe": len(plan.probe[l]),
                          "train_first_last": [plan.train[l][0], plan.train[l][-1]],
                          "train_sha1": hashlib.sha1(",".join(map(str, plan.train[l])).encode()).hexdigest()} for l in plan.train_levels},
        "n_test_per_level": {l: len(plan.test[l]) for l in plan.levels}, "action_mean": plan.action_mean.tolist(), "action_std": plan.action_std.tolist()}
    exp.write_json(out_dir / "plan.json", plan_record)
    results: Dict[str, Any] = {"name": cfg["name"], "seeds": seeds, "provenance": exp.provenance(cfg, config_path, args.smoke),
                               "plan": plan_record}
    results["provenance"]["precision"] = cfg.get("precision") or "not set (torch defaults)"
    errors: Dict[Tuple[int, str], Dict[str, Any]] = {}

    def save() -> None:
        results["datasets"] = collect(cfg, errors)
        results["failed_stages"] = [f"{DATASET}/{seed}/{stage}" for seed, stage in errors]
        crit = cfg.get("criteria") or {}
        if crit:
            results["verdict"] = judge(crit, results["datasets"], seeds, args.smoke)
            metric = next(iter(crit.values()))["metric"]
            results["curves"] = {metric: curves(results["datasets"], seeds, metric)}
        exp.write_json(out_dir / "results.json", results)

    log(f"{cfg['name']}: seeds {seeds}, stages {stages}, output {out_dir}")
    for seed in seeds:
        for stage in STAGES:
            if stage not in stages:
                continue
            label = f"{DATASET}/{seed}/{stage}"
            sd = seed_dir(cfg, seed)
            stage_file = sd / f"{stage}.json"
            if args.force:
                stage_file.unlink(missing_ok=True)
                if stage == "train":
                    shutil.rmtree(sd / "train", ignore_errors=True)
                    for dep in ("extract_lehami", "probe", "qualitative"):
                        (sd / f"{dep}.json").unlink(missing_ok=True)
                if stage in ("extract_lehami", "extract_dinowm"):
                    (sd / "probe.json").unlink(missing_ok=True)
                    (sd / "qualitative.json").unlink(missing_ok=True)
                if stage == "probe":
                    (sd / "qualitative.json").unlink(missing_ok=True)
            if stage_file.is_file():
                log(f"{label}: already done, skipped")
                continue
            missing = missing_prerequisite(cfg, seed, stage)
            if missing:
                errors[(seed, stage)] = {"error": f"not run: {missing}"}
                log(f"{label}: NOT RUN ({missing})")
            else:
                log(f"{label}: started")
                command = [sys.executable, "-u", "-m", "lehami.cloth_experiment", "--config", str(config_path),
                           *section_args, "--unit", str(seed), stage] + (["--smoke"] if args.smoke else [])
                log_path = out_dir / "logs" / f"{DATASET}_s{seed}_{stage}.log"
                start = time.time()
                code, tail = exp.run_in_subprocess(command, log_path)
                if code == 0 and stage_file.is_file():
                    log(f"{label}: done in {time.time() - start:.0f} s")
                else:
                    errors[(seed, stage)] = {"error": f"exit code {code}", "log": str(log_path), "log_tail": tail}
                    log(f"{label}: FAILED (exit code {code}, log {log_path})")
            save()

    results["provenance"]["finished_at"] = datetime.datetime.now().isoformat(timespec="seconds")
    save()
    log(f"results: {out_dir / 'results.json'}")
    for name, verdict in (results.get("verdict") or {}).items():
        log(f"verdict {name}: {verdict['status']}" + (f" ({verdict['reason']})" if "reason" in verdict else ""))
    failed = list(results["failed_stages"])
    if drive.get("remote"):
        status = exp.upload(out_dir, drive, cfg["name"])
        exp.write_json(out_dir / "upload.json", status)
        log(f"upload to {status['target']}: {'ok' if status['ok'] else 'FAILED ' + status['error']}")
        if not status["ok"]:
            failed.append("upload")
    if failed:
        log(f"FAILED: {failed}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
