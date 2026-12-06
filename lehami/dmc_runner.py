"""Runner of the DMControl model experiments: DINO-WM baselines (029 / 030) and LeHami upgrades (033 / 034 / 038 / 039).

    python experiments/029_b2_dinowm_cartpole/run.py --selftest | --check | --smoke | (full: needs approved: true)

The mode follows the config: a ``dinowm`` section = DINO-WM (``lehami/dinowm_train.py`` of the Push-T baseline trains it with
a DMControl dataset adapter), a ``model`` section = LeHami (``lehami.train.fit``). Every unit runs in its own process and
writes a json under ``<output_dir>/s<seed>/`` (``<output_dir>/`` for the control); a finished unit is skipped on the next run,
a unit whose input file is missing is ``waiting`` (exit code 2), a failed one is retried by the next run (exit code 1).

Units (stage: unit):

* ``train``          s<seed>               DINO-WM: thread0 ``Trainer``; LeHami: ``lehami.train.fit`` (resumes from ``last.pt``)
* ``evaluate``       s<seed>               LeHami only: teacher-forced rollout error on the val split
* ``rollout_long``   s<seed>               10 / 20 / 40 step open loop, ridge-probe state error (spec 4.5)
* ``plan``           s<seed>/ratio         LeHami: r = Var(Z_V differences) / Var(Z_K differences) on the val split
                     s<seed>/search/<l>    CEM on the tuning init states (2000-2009) with lambda_K = multiple x r
                     s<seed>/eval/<l>      CEM on the evaluation init states (1000-1019); DINO-WM: label ``dinowm``
                     s<seed>/wallclock     LeHami: the num_samples of the ``wallclock`` arm chosen by timing, then run
                     random                the control (uniform random actions, same init states)
* ``efficiency``     s<seed>/default      spec 4.4 (no simulator)

``selected_lambda.json`` (033: pooled over the seeds; 034 / 039: per seed) is written after the search units are done.
"""
from __future__ import annotations

import argparse
import datetime
import json
import os
import shutil
import subprocess
import sys
import time
import traceback
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
STAGES = ("train", "evaluate", "rollout_long", "plan", "efficiency")
Unit = Tuple[str, Optional[int], str]  # stage, seed (None: once), sub ("-" when none)


def log(message: str) -> None:
    print(f"[{datetime.datetime.now():%H:%M:%S}] {message}", flush=True)


def mode(cfg: Dict[str, Any]) -> str:
    return "dinowm" if "dinowm" in cfg else "lehami"


def is_smoke(cfg: Dict[str, Any]) -> bool:
    return str(cfg.get("name", "")).endswith("_smoke")


def dep(cfg: Dict[str, Any], rel: Any) -> Path:
    """A path of the config relative to the repository root. A smoke run reads the smoke outputs of the other experiments
    (``outputs`` -> ``outputs_smoke``, ``results.json`` -> ``results_smoke.json``)."""
    rel = str(rel)
    if is_smoke(cfg):
        rel = rel.replace("/outputs/", "/outputs_smoke/")
        if rel.endswith("/outputs"):
            rel += "_smoke"
        if rel.endswith("/results.json"):
            rel = rel[: -len("results.json")] + "results_smoke.json"
    return REPO_ROOT / rel


# ---------------------------------------------------------------------------------------------- config helpers


def label_of(multiple: float) -> str:
    from .dmc_verdict import label_for

    return label_for(multiple)


def parse_multiple(token: Any) -> Optional[float]:
    """``0`` -> 0, ``0.3r`` -> 0.3, ``r`` -> 1, ``3r`` -> 3; None for the words (``selected``, ``from_033``)."""
    text = str(token).strip()
    if text in ("selected", "from_033"):
        return None
    if text.endswith("r"):
        head = text[:-1]
        return 1.0 if head == "" else float(head)
    return float(text)


def lambda_spec(cfg: Dict[str, Any]) -> Dict[str, Any]:
    return (cfg.get("plan") or {}).get("lambda_k") or {}


def search_labels(cfg: Dict[str, Any]) -> List[str]:
    return [label_of(parse_multiple(t)) for t in lambda_spec(cfg).get("search", [])]


def fixed_eval_labels(cfg: Dict[str, Any]) -> List[str]:
    """The evaluation arms that do not depend on a selection: ``judged`` / ``report`` entries that are multiples of r."""
    spec = lambda_spec(cfg)
    out: List[str] = []
    for key in ("judged", "report"):
        for t in spec.get(key, []):
            m = parse_multiple(t)
            if m is not None and label_of(m) not in out:
                out.append(label_of(m))
    return out


def selection_mode(cfg: Dict[str, Any]) -> Optional[str]:
    """``pooled`` (033: one multiple over all seeds -> selected_lambda.json), ``per_seed`` (034 / 039), None."""
    spec = lambda_spec(cfg)
    if not spec.get("search"):
        return None
    return "per_seed" if "selected" in spec.get("judged", []) else "pooled"


def paths(cfg: Dict[str, Any]) -> Dict[str, Path]:
    out = Path(cfg["output_dir"])
    p = {"out": out, "logs": out / "logs", "selected": out / "selected_lambda.json", "random": out / "random.json",
         "dataset": dep(cfg, cfg["data"]["from"]), "manifest": dep(cfg, cfg["data"]["manifest"]),
         "goal": dep(cfg, cfg["data"]["goal_image"])}
    deps = cfg.get("depends_on") or {}
    p["lambda_033"] = dep(cfg, deps["lambda"]) if deps.get("lambda") else None
    return p


def seed_dir(cfg, seed: int) -> Path:
    return Path(cfg["output_dir"]) / f"s{seed}"


def unit_file(cfg: Dict[str, Any], unit: Unit) -> Path:
    stage, seed, sub = unit
    if seed is None:
        return paths(cfg)["random"]
    d = seed_dir(cfg, seed)
    if stage == "plan":
        return d / ("plan_" + sub.replace("/", "_") + ".json")
    if stage == "efficiency":
        return d / f"efficiency_{sub}.json"
    return d / f"{stage}.json"


def selected_labels(cfg: Dict[str, Any], seed: int) -> Dict[str, Optional[str]]:
    """Labels of the arms that are chosen by a file: ``selected`` (033 pooled / 034, 039 per seed) and ``from_033``."""
    out: Dict[str, Optional[str]] = {}
    p = paths(cfg)
    spec = lambda_spec(cfg)
    words = set(spec.get("judged", [])) | set(spec.get("report", []))
    if "selected" in words or selection_mode(cfg) == "pooled":
        out["selected"] = None
        if p["selected"].is_file():
            data = json.loads(p["selected"].read_text())
            if data.get("mode") == "pooled" and data.get("selected_multiple") is not None:
                out["selected"] = label_of(data["selected_multiple"])
            elif data.get("mode") == "per_seed" and str(seed) in data.get("per_seed", {}):
                out["selected"] = label_of(data["per_seed"][str(seed)]["selected_multiple"])
    if "from_033" in words:
        out["from_033"] = None
        if p["lambda_033"] is not None and p["lambda_033"].is_file():
            data = json.loads(p["lambda_033"].read_text())
            out["from_033"] = label_of(data["selected_multiple"])
    return out


def primary_label(cfg: Dict[str, Any], seed: int) -> Optional[str]:
    """The lambda_K arm that the criteria read (and the ``wallclock`` arm uses): 033: r; 034 / 039: the seed's selection;
    038: the multiple of 033 times r."""
    judged = lambda_spec(cfg).get("judged", [])
    sel = selected_labels(cfg, seed)
    if "from_033" in judged:
        return sel.get("from_033")
    if "selected" in judged:
        return sel.get("selected")
    return label_of(1.0) if "r" in judged else None


def eval_labels(cfg: Dict[str, Any], seed: int) -> List[Tuple[str, Optional[str]]]:
    """``[(unit sub, label or None if it waits for a file)]`` of the evaluation arms of a LeHami experiment. A selected
    multiple that is already a fixed arm is not run twice (no unit)."""
    fixed = fixed_eval_labels(cfg)
    out: List[Tuple[str, Optional[str]]] = [(f"eval/{l}", l) for l in fixed]
    for word, label in selected_labels(cfg, seed).items():
        if word == "selected" and selection_mode(cfg) == "per_seed":
            continue  # 034 / 039: the selection is among the fixed arms
        if label is None:
            out.append((f"eval/{word}", None))
        elif label not in fixed:
            out.append((f"eval/{label}", label))
    return out


def all_units(cfg: Dict[str, Any], stages: List[str]) -> List[Unit]:
    units: List[Unit] = []
    lehami = mode(cfg) == "lehami"
    for seed in cfg["seeds"]:
        if "train" in stages:
            units.append(("train", seed, "-"))
        if "evaluate" in stages and lehami:
            units.append(("evaluate", seed, "-"))
        if "rollout_long" in stages:
            units.append(("rollout_long", seed, "-"))
    if "plan" in stages:
        for seed in cfg["seeds"]:
            if lehami:
                units.append(("plan", seed, "ratio"))
                units += [("plan", seed, f"search/{l}") for l in search_labels(cfg)]
        for seed in cfg["seeds"]:
            if lehami:
                units += [("plan", seed, sub) for sub, _ in eval_labels(cfg, seed)]
                if "wallclock" not in skipped_arms(cfg):
                    units.append(("plan", seed, "wallclock"))
            else:
                units.append(("plan", seed, "eval/dinowm"))
        units.append(("plan", None, "random"))
    if "efficiency" in stages:
        units += [("efficiency", seed, "default") for seed in cfg["seeds"]]
    return units


def skipped_arms(cfg: Dict[str, Any]) -> Dict[str, str]:
    """Plan arms switched off by ``skip_arms: {arm: reason}`` in the config (user decision 2026-12-06: ``wallclock``)."""
    return dict(cfg.get("skip_arms") or {})


def unit_key(unit: Unit) -> str:
    stage, seed, sub = unit
    return "/".join(x for x in (stage, None if seed is None else f"s{seed}", None if sub == "-" else sub) if x)


# ---------------------------------------------------------------------------------------------- waiting


def reference_efficiency_file(cfg: Dict[str, Any]) -> Optional[Path]:
    ref = ((cfg.get("plan") or {}).get("arms") or {}).get("wallclock", {}).get("time_reference")
    if not ref:
        return None
    return dep(cfg, f"experiments/{ref['experiment']}/outputs/results.json")


def missing_for(cfg: Dict[str, Any], unit: Unit) -> List[str]:
    """Files a unit waits for (``waiting``, exit code 2). Dependencies on units of this run are not listed."""
    p = paths(cfg)
    stage, seed, sub = unit
    miss: List[str] = []
    for label, path in (("dataset manifest (040 / 041)", p["manifest"]), ("goal image (040 / 041)", p["goal"])):
        if not path.is_file():
            miss.append(f"{label}: {path}")
    if stage == "plan" and seed is not None and sub.startswith("eval/"):
        token = sub.split("/", 1)[1]
        if token == "from_033" or (token == "selected" and mode(cfg) == "lehami"):
            if selected_labels(cfg, seed).get(token) is None:
                miss.append(f"selected multiple ({'033 selected_lambda.json: ' + str(p['lambda_033']) if token == 'from_033' else p['selected']})")
    if stage == "plan" and seed is not None and sub == "wallclock":
        ref = reference_efficiency_file(cfg)
        if ref is not None and not ref.is_file():
            miss.append(f"results of the time reference: {ref}")
        if primary_label(cfg, seed) is None:
            miss.append("the lambda_K arm of the wallclock arm (selected_lambda.json)")
    return miss


# ---------------------------------------------------------------------------------------------- environment pieces


class StubEncoder(__import__("torch").nn.Module):
    """A tiny frozen stand-in for the DINOv2 patch encoder (selftests and CPU smokes without network): the same shapes
    ``(B, 3, H, W) -> (B, (H // 16) ** 2, 384)``. ``DMC_STUB_ENCODER=1`` selects it. Never used in a real run."""

    def __init__(self, image_size: int = 224, emb_dim: int = 384):
        super().__init__()
        import torch

        g = torch.Generator().manual_seed(1234)
        self.conv = torch.nn.Conv2d(3, emb_dim, 16, 16)
        with torch.no_grad():
            self.conv.weight.copy_(torch.randn(self.conv.weight.shape, generator=g) * 0.05)
            self.conv.bias.zero_()
        self.emb_dim = emb_dim
        self.num_patches = (image_size // 16) ** 2

    def forward(self, frames):
        return self.conv(frames).flatten(2).transpose(1, 2)


def make_encoder(cfg: Dict[str, Any]):
    if os.environ.get("DMC_STUB_ENCODER") == "1":
        return StubEncoder(int(cfg["data"]["image_size"]))
    from .benchmarks import FrozenDinoEncoder, use_thread0

    use_thread0(cfg["thread0_dir"])
    return FrozenDinoEncoder(cfg["data"]["encoder"], int(cfg["data"]["image_size"]))


def limits(cfg: Dict[str, Any]) -> Dict[str, Optional[int]]:
    lim = (cfg["data"].get("limit") or {})
    return {"train_episodes": lim.get("train_episodes"), "val_episodes": lim.get("val_episodes")}


def make_env(cfg: Dict[str, Any], manifest: Dict[str, Any]):
    from .dmc_env import DmcEnv, ensure_backend

    ensure_backend((cfg.get("render") or {}).get("backend"))
    e = manifest["env"]
    env = DmcEnv(e["domain"], e["task"], int(e["action_repeat"]), int(e["episode_env_steps"]), int(e["image_size"]),
                 int(e["camera_id"]))
    env.reward_min = float(cfg["metrics"]["reach"]["reward_min"])
    return env


def load_goal(path: Path) -> np.ndarray:
    from PIL import Image

    return np.asarray(Image.open(path).convert("RGB"), dtype=np.uint8)


def read_manifest(cfg: Dict[str, Any]) -> Dict[str, Any]:
    return json.loads(paths(cfg)["manifest"].read_text())


def data_info(cfg: Dict[str, Any]) -> Dict[str, Any]:
    from .dmc_data import manifest_info

    info = manifest_info(paths(cfg)["manifest"])
    from .dmc_data import sha256_file

    info["goal_sha256"] = sha256_file(paths(cfg)["goal"])
    return info


def cem_of(cfg: Dict[str, Any], arm: str = "default", num_samples: Optional[int] = None):
    from .dmc_mpc import CemConfig

    d = dict(cfg["plan"]["arms"][arm if arm in cfg["plan"]["arms"] and "cem" in cfg["plan"]["arms"][arm] else "default"]["cem"])
    if num_samples is not None:
        d["num_samples"] = int(num_samples)
        d["topk"] = min(int(d["topk"]), int(num_samples))
    return CemConfig.from_dict(d)


def plan_protocol(cfg: Dict[str, Any], cem) -> Dict[str, Any]:
    plan = cfg["plan"]
    return {"cem": dict(cem.__dict__), "obs_history": int(plan["obs_history"]), "record_steps": int(plan["episode_record_steps"]),
            "plan_seed": int(plan["seed"]), "cost": plan.get("cost")}


# ---------------------------------------------------------------------------------------------- model loading


def device_of(cfg):
    from .train import resolve_device

    return resolve_device(cfg.get("device", "auto"))


def dinowm_run_dir(cfg: Dict[str, Any], seed: int) -> Path:
    return seed_dir(cfg, seed) / "dinowm" / "outputs" / "vision_only"


def load_dinowm(cfg: Dict[str, Any], seed: int, device):
    """``(wm, adapter pieces)`` of the trained vision-only DINO-WM of this seed (thread0's own loader, via the Push-T runner)."""
    from . import dinowm_eval as de
    from .benchmarks import use_thread0
    from .dmc_data import action_stats

    use_thread0(cfg["thread0_dir"])
    run = dinowm_run_dir(cfg, seed)
    train_json = json.loads(unit_file(cfg, ("train", seed, "-")).read_text())
    epoch = cfg["dinowm"]["train"].get("checkpoint", "latest")
    wm, model_cfg = de.load_wm(train_json["ckpt_base_path"], train_json["model_name"], str(epoch), device)
    mean, std = action_stats(paths(cfg)["dataset"])
    return wm, mean, std


def load_lehami(cfg: Dict[str, Any], seed: int, device):
    from .evaluate import load_model

    ckpt = seed_dir(cfg, seed) / "train" / "best.pt"
    model, checkpoint = load_model(ckpt, device, encoder=make_encoder(cfg))
    return model


# ---------------------------------------------------------------------------------------------- DINO-WM training config


def build_dinowm_base(cfg: Dict[str, Any], smoke: bool, out_file: Path) -> Path:
    """The resolved thread0 training config for a DMControl dataset (written to ``out_file``): ``conf/train.yaml`` with the
    groups ``encoder: dino``, ``action_encoder: proprio``, ``proprio_encoder: proprio`` (replaced by the zero encoder at train
    time), ``decoder: vqvae``, ``predictor: vit`` and an ``env`` of our own (dataset loader ``lehami.dmc_data``)."""
    from omegaconf import OmegaConf

    conf = Path(cfg["thread0_dir"]) / "conf"
    base = OmegaConf.load(conf / "train.yaml")
    for key in ("defaults", "hydra"):
        base.pop(key, None)
    for group, name in (("encoder", "dino"), ("action_encoder", "proprio"), ("proprio_encoder", "proprio"),
                        ("decoder", "vqvae"), ("predictor", "vit")):
        base[group] = OmegaConf.load(conf / group / f"{name}.yaml")
    t = cfg["dinowm"]["train"]
    lim = limits(cfg)
    base.env = {
        "name": f"dmc_{read_manifest(cfg)['env']['domain']}_{read_manifest(cfg)['env']['task']}", "args": [], "kwargs": {},
        "dataset": {"_target_": "lehami.dmc_data.load_dmc_slice_train_val", "n_rollout": None,
                    "normalize_action": "${normalize_action}", "data_path": str(paths(cfg)["dataset"]),
                    "split_ratio": None, "limit_train": lim["train_episodes"], "limit_val": lim["val_episodes"],
                    "transform": {"_target_": "datasets.img_transforms.default_transform", "img_size": "${img_size}"}},
        "decoder_path": None, "num_workers": int(t.get("num_workers") or 8)}
    base.img_size = int(t.get("image_size", 224))
    base.frameskip = int(t["frameskip"])
    base.num_hist = int(t["num_hist"])
    base.num_pred = int(t["num_pred"])
    base.training.epochs = int(t["epochs"])
    base.training.batch_size = int(t["batch_size"])
    resolved = OmegaConf.to_container(base, resolve=True)
    out_file.parent.mkdir(parents=True, exist_ok=True)
    out_file.write_text(yaml.safe_dump(resolved, sort_keys=False, allow_unicode=True))
    return out_file


# ---------------------------------------------------------------------------------------------- units


def gpu_info() -> Dict[str, Any]:
    from .dinowm_eval import gpu_info as info

    return info()


def unit_train(cfg, smoke: bool, seed: int) -> Dict[str, Any]:
    if mode(cfg) == "dinowm":
        from . import dinowm_train

        base = build_dinowm_base(cfg, smoke, Path(cfg["output_dir"]) / "dinowm_base.yaml")
        shim = dict(cfg, datasets={"pusht": {"loader_kwargs": {}}})  # the Push-T wrapper reads these keys; no frame cache
        result = dinowm_train.stage_train(shim, smoke, dinowm_run_dir(cfg, seed), base, str(paths(cfg)["dataset"]), seed)
        result["base_config"] = str(base)
        return result
    from .dmc_data import lehami_loaders
    from .models.lehami_world_model import LeHamiWorldModel
    from .train import fit, resolve_device, set_seed

    t, m = cfg["train"], dict(cfg["model"])
    set_seed(seed)
    device = resolve_device(cfg.get("device", "auto"))
    seq_len = int(m.get("history", 2)) + int(t["rollout_horizon"])
    train_loader, val_loader = lehami_loaders(paths(cfg)["dataset"], seq_len, int(t["batch_size"]), int(t.get("num_workers", 0)),
                                              limits(cfg))
    encoder = make_encoder(cfg)
    manifest = read_manifest(cfg)
    model = LeHamiWorldModel(enc_dim=encoder.emb_dim, num_patches=encoder.num_patches,
                             action_dim=int(manifest["layout"]["action_dim"]), encoder=encoder,
                             rollout_horizon=int(t["rollout_horizon"]), **m).to(device)
    use_amp = bool(t.get("amp")) and device.type == "cuda"
    ema = t.get("ema") or {}
    kwargs = {}
    if float(ema.get("decay") or 0.0) > 0:
        kwargs = dict(ema_decay=float(ema["decay"]), ema_use_for_eval=bool(ema.get("use_for_eval", False)))
    summary = fit(model, train_loader, val_loader, seed_dir(cfg, seed) / "train", epochs=int(t["epochs"]), lr=float(t["lr"]),
                  weight_decay=float(t["weight_decay"]), device=device, use_amp=use_amp, seed=seed,
                  max_train_batches=t.get("max_train_batches"), max_val_batches=t.get("max_val_batches"), resume=True, **kwargs)
    steps = summary["epochs"] * summary["steps_per_epoch"]
    summary.update(optimizer_steps=steps, batch_size=int(t["batch_size"]), frames_per_sample=seq_len,
                   frames_per_step=seq_len * int(t["batch_size"]), num_train_windows=len(train_loader.dataset),
                   num_val_windows=len(val_loader.dataset), amp=use_amp, model_config=model.config,
                   trainable_parameters=sum(p.numel() for p in model.parameters() if p.requires_grad),
                   seconds_per_step=summary["train_seconds"] / max(steps, 1))
    return summary


def unit_evaluate(cfg, smoke: bool, seed: int) -> Dict[str, Any]:
    from .dmc_eval import evaluate_lehami
    from .train import set_seed

    set_seed(seed)
    device = device_of(cfg)
    model = load_lehami(cfg, seed, device)
    e = cfg["evaluate"]
    result = evaluate_lehami(model, paths(cfg)["dataset"], e["horizons"], int(e["batch_size"]), int(e.get("num_workers", 0)),
                             e.get("max_batches"), device, limits(cfg)["val_episodes"])
    result["weights_used"] = getattr(model, "weights_used", None)
    return result


def unit_rollout_long(cfg, smoke: bool, seed: int) -> Dict[str, Any]:
    from .dmc_data import DmcEpisodes
    from .dmc_eval import DinoWmRollout, LeHamiRollout, run_rollout_long

    device = device_of(cfg)
    lim = limits(cfg)
    ds = paths(cfg)["dataset"]
    train, val = DmcEpisodes(ds, "train", lim["train_episodes"]), DmcEpisodes(ds, "val", lim["val_episodes"])
    if mode(cfg) == "dinowm":
        wm, mean, std = load_dinowm(cfg, seed, device)
        rm = DinoWmRollout(wm, device, mean, std)
        extra = {"num_hist": int(wm.num_hist)}
    else:
        model = load_lehami(cfg, seed, device)
        rm = LeHamiRollout(model, device)
        extra = {"history": int(model.history), "weights_used": getattr(model, "weights_used", None)}
    domain = read_manifest(cfg)["env"]["domain"]
    result = run_rollout_long(rm, train, val, domain, cfg["rollout_long"], device)
    result.update(extra, pool_grid=getattr(rm, "grid", None))
    return result


def make_adapter(cfg: Dict[str, Any], seed: int, device, lam: float = 0.0):
    """A fresh adapter of the trained model of ``seed``. ``lam`` is the absolute lambda_K (LeHami)."""
    from .dmc_mpc import DinoWmAdapter, LeHamiAdapter

    if mode(cfg) == "dinowm":
        wm, mean, std = load_dinowm(cfg, seed, device)
        return DinoWmAdapter(wm, device, mean, std)
    return LeHamiAdapter(load_lehami(cfg, seed, device), device, lam)


def ratio_of(cfg: Dict[str, Any], seed: int) -> float:
    f = seed_dir(cfg, seed) / "plan_ratio.json"
    if not f.is_file():
        raise FileNotFoundError(f"{f}: the ratio unit of seed {seed} is not done")
    return float(json.loads(f.read_text())["r"])


def episode_ids(cfg: Dict[str, Any], which: str, smoke: bool) -> List[int]:
    from .dmc_mpc import init_seed_list

    return init_seed_list(cfg["plan"]["eval_init_seeds" if which == "eval" else "tune_init_seeds"])


def unit_plan(cfg, smoke: bool, seed: Optional[int], sub: str) -> Dict[str, Any]:
    from .dmc_mpc import CemConfig, aggregate, run_episodes, run_random_episode, choose_wallclock_samples

    manifest = read_manifest(cfg)
    env = make_env(cfg, manifest)
    plan = cfg["plan"]
    last_env = int(cfg["metrics"]["hold"]["last_env_steps"])
    record = int(plan["episode_record_steps"])
    base = {"data": data_info(cfg)}
    if sub == "random":
        init = episode_ids(cfg, "eval", smoke)
        eps = [run_random_episode(env, s, int(plan["seed"]), record, last_env) for s in init]
        out = aggregate(eps)
        out.update(episodes=eps, init_seeds=init, returns=[e["return"] for e in eps], reach_list=[e["reach"] for e in eps],
                   hold_list=[e["hold"] for e in eps], plan_seed=int(plan["seed"]), record_steps=record,
                   policy="uniform_random in [-1, 1], no planner")
        return dict(base, **out)
    device = device_of(cfg)
    from .train import set_seed

    set_seed(seed)
    goal_frame = load_goal(paths(cfg)["goal"])
    if sub == "ratio":
        from .dmc_eval import variance_ratio

        model = load_lehami(cfg, seed, device)
        v = lambda_spec(cfg)["variance_ratio"]
        cem = cem_of(cfg)
        res = variance_ratio(model, paths(cfg)["dataset"], cem.horizon, v.get("split", "val"), int(v.get("max_batches", 50)),
                             int(cfg["train"]["batch_size"]), device, limits(cfg)["val_episodes"])
        return dict(base, **res)
    phase, _, token = sub.partition("/")
    r = ratio_of(cfg, seed) if mode(cfg) == "lehami" else None
    cem = cem_of(cfg)
    lam = 0.0
    multiple = None
    label = token
    if mode(cfg) == "lehami":
        if phase in ("search", "eval") and token in ("selected", "from_033"):
            label = selected_labels(cfg, seed)[token]
        if phase == "wallclock":
            label = primary_label(cfg, seed)
        multiple = float(label[1:])
        lam = multiple * r
    adapter = make_adapter(cfg, seed, device, lam)
    goal = adapter.goal(goal_frame)
    extra: Dict[str, Any] = {}
    if phase == "wallclock":
        ref_ms = wallclock_reference_ms(cfg)
        spec = plan["arms"]["wallclock"]
        eff = cfg["efficiency"]
        choice = choose_wallclock_samples(
            lambda: make_adapter(cfg, seed, device, lam), env, goal, cem, device, spec["num_samples_grid"], ref_ms["ms"],
            spec["timing_episodes"]["init_seeds"], int(eff["plans"]), int(eff["discard_first"]), int(plan["obs_history"]))
        choice["reference"] = ref_ms
        cem = cem_of(cfg, "default", choice["chosen_num_samples"])
        extra["wallclock_choice"] = choice
        init = episode_ids(cfg, "eval", smoke)
        adapter = make_adapter(cfg, seed, device, lam)
    else:
        init = episode_ids(cfg, "eval" if phase == "eval" else "search", smoke)
    res = run_episodes(env, adapter, goal, cem, init, int(plan["seed"]), device, int(plan["obs_history"]), record, last_env, log)
    res.update(base)
    res.update(extra)
    res.update(protocol=plan_protocol(cfg, cem), label=label, multiple=multiple, lambda_k=lam, r=r,
               phase=phase, cem=dict(cem.__dict__), obs_history=int(plan["obs_history"]), record_steps=record,
               plan_seed=int(plan["seed"]), gpu=gpu_info(), model_weights=getattr(getattr(adapter, "model", None), "weights_used", None))
    return res


def wallclock_reference_ms(cfg: Dict[str, Any]) -> Dict[str, Any]:
    """DINO-WM's planning time of the ``default`` arm (``efficiency`` stage of the reference experiment): the mean over its
    seeds of ``total_ms_per_action_median``. The GPU names are recorded; times from different GPU models are not comparable."""
    f = reference_efficiency_file(cfg)
    data = json.loads(f.read_text())
    eff = ((data.get("summary") or {}).get("efficiency") or {}).get("default") or {}
    if not eff:
        raise KeyError(f"{f}: no summary.efficiency.default (the efficiency stage of the reference is not done)")
    ms = float(np.mean([v["total_ms_per_action_median"] for v in eff.values()]))
    gpus = sorted({str((v.get("gpu") or {}).get("name")) for v in eff.values()})
    return {"ms": ms, "source": str(f), "seeds": sorted(eff), "gpu_names": gpus,
            "own_gpu": gpu_info().get("name")}


def unit_efficiency(cfg, smoke: bool, seed: int) -> Dict[str, Any]:
    from .dmc_mpc import measure_efficiency

    device = device_of(cfg)
    manifest = read_manifest(cfg)
    env = make_env(cfg, manifest)
    adapter = make_adapter(cfg, seed, device, 0.0)
    goal = adapter.goal(load_goal(paths(cfg)["goal"]))
    eff, plan = cfg["efficiency"], cfg["plan"]
    cem = cem_of(cfg)
    init = int(plan["eval_init_seeds"]["base"])
    res = measure_efficiency(env, adapter, goal, cem, device, init, int(eff["plans"]), int(eff["discard_first"]),
                             int(plan["obs_history"]))
    res.update(arm="default", gpu=gpu_info(), data=data_info(cfg),
               allocated_average_time_note="not measured here: episodes are planned one at a time (batch size 1), "
                                           "so 'plan_ms_per_executed_action' of the plan units is the per-episode figure")
    return res


def run_unit(cfg, smoke: bool, unit: List[str]) -> int:
    from .benchmarks import jsonable
    from .evaluate import find_non_finite, null_non_finite

    from . import planning_precision

    stage = unit[0]
    precision = planning_precision.apply(cfg, stage in ("plan", "efficiency"))  # before any model is built or loaded
    from . import action_record

    action_record.begin(cfg)  # off unless config record_actions / LEHAMI_RECORD_ACTIONS=1
    seed = None if unit[1] == "-" else int(unit[1])
    sub = unit[2]
    start = time.time()
    if stage == "train":
        result = unit_train(cfg, smoke, seed)
    elif stage == "evaluate":
        result = unit_evaluate(cfg, smoke, seed)
    elif stage == "rollout_long":
        result = unit_rollout_long(cfg, smoke, seed)
    elif stage == "plan":
        result = unit_plan(cfg, smoke, seed, sub)
    elif stage == "efficiency":
        result = unit_efficiency(cfg, smoke, seed)
    else:
        raise ValueError(stage)
    result.update(stage_seconds=time.time() - start, smoke=smoke, unit=[stage, seed, sub],
                  finished_at=datetime.datetime.now().isoformat(timespec="seconds"))
    if "data" not in result:
        result["data"] = data_info(cfg)
    if precision:
        result.update(precision)
    result["non_finite_keys"] = find_non_finite(result)
    out = unit_file(cfg, (stage, seed, sub))
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(".tmp")
    tmp.write_text(json.dumps(null_non_finite(jsonable(result)), indent=2, allow_nan=False))
    tmp.replace(out)
    action_record.flush(out)
    return 0


# ---------------------------------------------------------------------------------------------- selection


def write_selection(cfg: Dict[str, Any]) -> Optional[str]:
    """Writes ``selected_lambda.json`` once every search unit is done: the multiple with the highest mean return on the tuning
    init states (ties: the smaller multiple). ``pooled`` (033): mean over the seeds; ``per_seed`` (034 / 039): per seed.
    Returns a reason when it cannot be written yet."""
    smode = selection_mode(cfg)
    if smode is None:
        return None
    labels = search_labels(cfg)
    table: Dict[int, Dict[str, float]] = {}
    for seed in cfg["seeds"]:
        row = {}
        for l in labels:
            f = unit_file(cfg, ("plan", seed, f"search/{l}"))
            if not f.is_file():
                return f"search unit missing: {f}"
            row[l] = float(json.loads(f.read_text())["return"])
        table[seed] = row

    def best(scores: Dict[str, float]) -> str:
        top = max(scores.values())
        return min((l for l, v in scores.items() if v == top), key=lambda l: float(l[1:]))

    out: Dict[str, Any] = {"mode": smode, "search_labels": labels, "tune_init_seeds": episode_ids(cfg, "search", False),
                           "rule": "highest mean return on the tuning init states; ties: the smaller multiple",
                           "mean_return_by_seed": {str(s): table[s] for s in table}}
    if smode == "pooled":
        pooled = {l: float(np.mean([table[s][l] for s in table])) for l in labels}
        chosen = best(pooled)
        out.update(mean_return_pooled=pooled, selected_label=chosen, selected_multiple=float(chosen[1:]))
    else:
        per = {}
        for s in table:
            chosen = best(table[s])
            per[str(s)] = {"selected_label": chosen, "selected_multiple": float(chosen[1:])}
        out["per_seed"] = per
    paths(cfg)["selected"].write_text(json.dumps(out, indent=2))
    return None


# ---------------------------------------------------------------------------------------------- results


def build_summary(cfg: Dict[str, Any]) -> Dict[str, Any]:
    s: Dict[str, Any] = {"plan": {}, "efficiency": {"default": {}}, "r": {}, "rollout_long": {}, "train": {}}
    keep = ("return", "reach", "hold", "returns", "reach_list", "hold_list", "init_seeds", "cem", "obs_history", "record_steps",
            "plan_seed", "lambda_k", "multiple", "r", "label", "plan_ms_per_executed_action_mean", "wm_rollout_share")
    for seed in cfg["seeds"]:
        for f in sorted(seed_dir(cfg, seed).glob("plan_*.json")):
            d = json.loads(f.read_text())
            if d.get("phase") not in ("eval", "search", "wallclock"):
                continue
            arm = "wallclock" if d["phase"] == "wallclock" else ("default" if d["phase"] == "eval" else "search")
            label = d["label"]
            s["plan"].setdefault(arm, {}).setdefault(label, {})[str(seed)] = {k: d.get(k) for k in keep}
        for name, store in (("plan_ratio.json", s["r"]),):
            f = seed_dir(cfg, seed) / name
            if f.is_file():
                store[str(seed)] = json.loads(f.read_text())["r"]
        f = seed_dir(cfg, seed) / "efficiency_default.json"
        if f.is_file():
            d = json.loads(f.read_text())
            s["efficiency"]["default"][str(seed)] = {k: d.get(k) for k in (
                "total_ms_per_action_median", "wm_rollout_ms_per_action_median", "peak_gpu_memory_allocated_bytes", "gpu", "tokens")}
        f = seed_dir(cfg, seed) / "train.json"
        if f.is_file():
            d = json.loads(f.read_text())
            s["train"][str(seed)] = {k: d.get(k) for k in ("optimizer_steps", "train_seconds", "batch_size", "frames_per_sample",
                                                           "frames_per_step", "epochs", "epochs_run")}
    if paths(cfg)["random"].is_file():
        d = json.loads(paths(cfg)["random"].read_text())
        s["random"] = {k: d.get(k) for k in ("return", "reach", "hold", "returns", "init_seeds", "plan_seed")}
    if paths(cfg)["selected"].is_file():
        sel = json.loads(paths(cfg)["selected"].read_text())
        s["selected_lambda"] = {"mode": sel["mode"], "pooled_multiple": sel.get("selected_multiple"),
                                "per_seed": {k: v["selected_label"] for k, v in (sel.get("per_seed") or {}).items()}}
    return s


def read_reference(cfg: Dict[str, Any], spec: Dict[str, Any]) -> Tuple[Optional[Dict[str, Any]], Optional[str]]:
    """``(results.json of the reference experiment, reason)``."""
    path = dep(cfg, spec["dir"] + "/results.json")
    if not path.is_file():
        return None, f"reference results missing: {path}"
    data = json.loads(path.read_text())
    if data.get("provenance", {}).get("smoke") and not is_smoke(cfg):
        return None, f"reference results are from a smoke run: {path}"
    return data, None


def judge(cfg: Dict[str, Any], summary: Dict[str, Any], data: Dict[str, Any], smoke: bool, waiting: List[str]) -> Dict[str, Any]:
    """The criteria of the config (``mean_gain``, ``gate``). A criterion whose result is missing is ``not_evaluable`` and its
    missing file goes to ``waiting``."""
    from . import dmc_verdict as V

    seeds = [int(s) for s in cfg["seeds"]]
    out: Dict[str, Any] = {}
    report = cfg.get("report") or {}
    gate_status: Dict[str, Any] = {}
    for name, crit in (cfg.get("criteria") or {}).items():
        rule = crit.get("rule")
        if rule == "gate" and "from" in crit:  # a reference experiment's gate (G029 / G030)
            ref_path = dep(cfg, crit["from"])
            if not ref_path.is_file():
                gate_status[name] = {"status": V.NOT_EVALUABLE, "reason": f"gate results missing: {ref_path}"}
                waiting.append(str(ref_path))
            else:
                ref = json.loads(ref_path.read_text())
                v = (ref.get("verdict") or {}).get(crit["criterion"]) or {}
                gate_status[name] = {"status": v.get("status", V.NOT_EVALUABLE), "criterion": crit["criterion"],
                                     "source": str(ref_path), "reference_smoke": bool(ref.get("provenance", {}).get("smoke"))}
            out[name] = gate_status[name]
    for name, crit in (cfg.get("criteria") or {}).items():
        rule = crit.get("rule")
        if rule == "gate" and "from" in crit:
            continue
        if rule == "gate":  # G029 / G030: own DINO-WM against the random control
            out[name] = V.gate_dinowm_vs_random(summary, crit["arm"], "dinowm", seeds, float(crit["margin"]), smoke)
            continue
        res: Dict[str, Any] = {"rule": rule, "metric": crit["metric"], "margin": float(crit["margin"]), "status": V.NOT_EVALUABLE}
        out[name] = res
        try:
            if rule != "mean_gain":
                raise ValueError(f"unknown rule {rule!r}")
            arm = crit["arms"][0]
            if len(crit["arms"]) != 1:
                raise ValueError("only one arm per criterion is implemented")

            def own_label(s: int) -> str:
                sel = summary.get("selected_lambda") or {}
                k = crit["lambda_k"]
                if k == "r":
                    return V.label_for(1.0)
                if k == "selected":
                    if sel.get("mode") == "pooled":
                        return V.label_for(sel["pooled_multiple"])
                    return sel["per_seed"][str(s)]
                if k == "from_033":
                    return selected_labels(cfg, s)["from_033"]
                raise KeyError(k)

            if mode(cfg) == "dinowm":
                own = V.seed_values(summary, arm, lambda s: "dinowm", crit["metric"], seeds)
            else:
                own = V.seed_values(summary, arm, own_label, crit["metric"], seeds)
            refspec = (cfg.get("reference") or {})[crit["reference"]]
            gated = crit["reference"] == "dinowm" and any(g["status"] != V.MET for g in gate_status.values())
            if refspec.get("this_experiment"):
                ref = V.seed_values(summary, arm, lambda s: V.label_for(refspec["lambda_k"]), crit["metric"], seeds)
                ref_sha, ref_label = data.get("dataset_sha256"), "self"
            else:
                ref_data, why = read_reference(cfg, refspec)
                if ref_data is None:
                    res["reason"] = why
                    waiting.append(str(dep(cfg, refspec["dir"] + "/results.json")))
                    continue
                rs = ref_data["summary"]
                if "model" in refspec and refspec["model"] == "dinowm":
                    ref = V.seed_values(rs, arm, lambda s: "dinowm", crit["metric"], seeds)
                else:  # u1 at the same multiple (033 pooled / 034 per seed)
                    rsel = rs.get("selected_lambda") or {}
                    ref = V.seed_values(rs, arm, lambda s: (V.label_for(rsel["pooled_multiple"]) if rsel.get("mode") == "pooled"
                                                            else rsel["per_seed"][str(s)]), crit["metric"], seeds)
                ref_sha = (ref_data.get("data") or {}).get("dataset_sha256")
            if ref_sha != data.get("dataset_sha256"):
                res["reason"] = f"dataset sha256 differs: own {data.get('dataset_sha256')}, reference {ref_sha}"
                continue
            reasons = [w for s in seeds for w in V.same_protocol(own[s], ref[s])]
            if reasons:
                res["reason"] = "protocol differs: " + "; ".join(sorted(set(reasons)))
                continue
            res.update(V.mean_gain(own, ref, crit["metric"], float(crit["margin"]), report))
            res["gate_applied"] = bool(gated)
            if gated:
                res["reason"] = "the DINO-WM gate is not met (or not evaluable)"
                continue
            if smoke:
                res["reason"] = "smoke run"
                continue
            res["status"] = V.MET if res["passed"] else V.NOT_MET
        except (KeyError, TypeError, ValueError) as error:
            res["reason"] = f"missing result: {error!r}"
    return out


def collect(cfg: Dict[str, Any], smoke: bool, errors: Dict[str, Any], waiting: Dict[str, List[str]], stages: List[str]):
    units: Dict[str, Any] = {}
    for unit in all_units(cfg, list(STAGES)):
        key = unit_key(unit)
        f = unit_file(cfg, unit)
        if key in errors:
            units[key] = errors[key]
        elif f.is_file():
            units[key] = json.loads(f.read_text())
        elif key in waiting:
            units[key] = {"status": "waiting", "missing": waiting[key]}
    summary = build_summary(cfg)
    try:
        info = data_info(cfg)
    except (OSError, KeyError):
        info = {}
    summary["data"] = info
    extra_waiting: List[str] = []
    verdict = judge(cfg, summary, info, smoke, extra_waiting) if (cfg.get("criteria") and summary.get("plan")) else {}
    return {"units": units, "summary": summary, "data": info, "verdict": verdict, "verdict_waiting_for": sorted(set(extra_waiting)),
            "skipped_arms": {a: {"status": "skipped by user decision", "reason": r} for a, r in skipped_arms(cfg).items()}}


def wait_reasons(cfg: Dict[str, Any], unit: Unit) -> List[str]:
    """Everything a unit waits for: input files (``missing_for``), the training of its seed, the ratio unit."""
    reasons = missing_for(cfg, unit)
    stage, seed, sub = unit
    if stage != "train" and seed is not None and not unit_file(cfg, ("train", seed, "-")).is_file():
        reasons.append(f"train of seed {seed} is not done")
    if stage == "plan" and mode(cfg) == "lehami" and seed is not None and sub != "ratio" \
            and not unit_file(cfg, ("plan", seed, "ratio")).is_file():
        reasons.append(f"plan/s{seed}/ratio is not done")
    return reasons


# ---------------------------------------------------------------------------------------------- check / fetch


def check(cfg: Dict[str, Any], args) -> int:
    import importlib.util

    from .experiment import check_upload

    problems: List[str] = []
    need = ["torch", "yaml", "PIL", "dm_control", "mujoco"]
    if mode(cfg) == "dinowm":
        need += ["hydra", "omegaconf", "einops", "torchvision", "accelerate", "wandb", "submitit", "gym"]
    missing = [m for m in need if importlib.util.find_spec(m) is None]
    if missing:
        problems.append(f"packages not importable: {', '.join(missing)} (source thread0/repro/env.sh; pip install dm_control)")
    from .dmc_env import ensure_backend, probe_backend

    backend = ensure_backend((cfg.get("render") or {}).get("backend"))
    if "dm_control" not in missing:
        pr = probe_backend(backend)
        log(f"render backend {backend}: {'ok' if pr['ok'] else 'FAILED ' + str(pr['error'])}")
        if not pr["ok"]:
            problems.append(f"rendering with MUJOCO_GL={backend} does not work here (egl: libEGL + a Mesa / NVIDIA ICD; osmesa: libosmesa6)")
    stages = args.stages or cfg["stages"]
    if "wallclock" in ((cfg.get("plan") or {}).get("arms") or {}) and "wallclock" not in skipped_arms(cfg):
        ref = reference_efficiency_file(cfg)
        if ref is not None:
            log(f"wallclock time reference: {ref}")
    drive = {} if args.no_upload else (cfg.get("drive") or {})
    problems += check_upload(drive)
    waiting: Dict[str, List[str]] = {}
    for unit in all_units(cfg, [s for s in STAGES if s in stages]):
        miss = missing_for(cfg, unit)
        if miss:
            waiting[unit_key(unit)] = miss
    for pr in problems:
        log(f"PROBLEM {pr}")
    shown = {}
    for k, v in waiting.items():
        for item in v:
            shown.setdefault(item, []).append(k)
    for item, units in shown.items():
        log(f"WAITING ({len(units)} units, e.g. {units[0]}): {item}")
    if problems:
        return 1
    log(f"check: {'dependency files missing for ' + str(len(waiting)) + ' units' if waiting else 'all dependency files present'}; "
        f"approved={cfg.get('approved')}; MUJOCO_GL={os.environ.get('MUJOCO_GL')}; upload to {drive.get('remote')}")
    return 2 if waiting else 0


def fetch_deps(cfg: Dict[str, Any]) -> int:
    """rclone copy of the missing dependency files from Drive (``<drive.remote>/<experiment name>/<path after outputs/>``;
    the layout is the one ``lehami.experiment.upload`` writes; not verified against a real Drive). Reads Drive, writes local."""
    remote = (cfg.get("drive") or {}).get("remote")
    if not remote:
        log("no drive.remote: nothing to fetch")
        return 1
    code = 0
    for key, rel in (cfg.get("depends_on") or {}).items():
        local = REPO_ROOT / rel
        parts = Path(rel).parts
        exp = parts[1]
        sub = "/".join(parts[parts.index("outputs") + 1:])
        if key == "dataset":  # the whole dataset directory (frames, meta, goal image)
            local_dir, remote_dir = local.parent, f"{remote.rstrip('/')}/{exp}/{'/'.join(sub.split('/')[:-1])}"
            if local.is_file():
                continue
            local_dir.mkdir(parents=True, exist_ok=True)
            done = subprocess.run(["rclone", "copy", remote_dir, str(local_dir)], capture_output=True, text=True)
        else:
            if local.is_file():
                continue
            local.parent.mkdir(parents=True, exist_ok=True)
            done = subprocess.run(["rclone", "copyto", f"{remote.rstrip('/')}/{exp}/{sub}", str(local)], capture_output=True, text=True)
        log(f"fetch {key}: {'ok' if done.returncode == 0 else 'FAILED ' + done.stderr[-300:]}")
        code |= done.returncode != 0
    return int(code)


# ---------------------------------------------------------------------------------------------- main


def parse_args(argv=None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", required=True)
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--check", action="store_true")
    p.add_argument("--gpu", type=int, default=None)
    p.add_argument("--stages", nargs="+", choices=STAGES, default=None)
    p.add_argument("--force", action="store_true")
    p.add_argument("--no_upload", action="store_true")
    p.add_argument("--fetch-deps", action="store_true")
    p.add_argument("--unit", nargs=3, default=None, metavar=("STAGE", "SEED", "SUB"), help="internal: '-' for none")
    return p.parse_args(argv)


def main(argv=None) -> int:
    args = parse_args(argv)
    if args.gpu is not None:
        os.environ["CUDA_VISIBLE_DEVICES"] = str(args.gpu)
    from .experiment import load_config, provenance, upload, write_json

    config_path = Path(args.config).resolve()
    cfg, _ = load_config(config_path, args.smoke)
    if args.unit:
        return run_unit(cfg, args.smoke, args.unit)
    if args.fetch_deps:
        return fetch_deps(cfg)
    if args.check:
        return check(cfg, args)
    code = check(cfg, args)
    if code == 1:
        return 1
    if not args.smoke and not cfg.get("approved"):
        log("not started: set 'approved: true' in the config once the full run is approved, or use --smoke")
        return 2
    out_dir = paths(cfg)["out"]
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "config.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False, allow_unicode=True))
    stages = [s for s in STAGES if s in (args.stages or cfg["stages"])]
    errors: Dict[str, Any] = {}
    waiting: Dict[str, List[str]] = {}
    timings: Dict[str, float] = {}
    ran = 0
    t_start = time.time()
    prov = provenance(cfg, config_path, args.smoke)
    results_name = "results_smoke.json" if args.smoke else "results.json"

    def save(final: bool = False) -> None:
        body = collect(cfg, args.smoke, errors, waiting, stages)
        if not [k for k, v in body["units"].items() if v.get("status") != "waiting"]:
            return  # waiting statuses alone are not a result
        data = {"name": cfg["name"], "seeds": cfg["seeds"], "provenance": prov, "approved": cfg.get("approved"),
                "timings_seconds": timings, **body, "failed_units": list(errors), "waiting_units": list(waiting)}
        if final:
            prov["finished_at"] = datetime.datetime.now().isoformat(timespec="seconds")
            data["wall_seconds"] = time.time() - t_start
        write_json(out_dir / results_name, data)

    def run_one(unit: Unit) -> None:
        nonlocal ran
        stage, seed, sub = unit
        key = unit_key(unit)
        f = unit_file(cfg, unit)
        cmd = [sys.executable, "-u", "-m", "lehami.dmc_runner", "--config", str(config_path), "--unit", stage,
               "-" if seed is None else str(seed), sub] + (["--smoke"] if args.smoke else [])
        log(f"{key}: started")
        t0 = time.time()
        log_path = out_dir / "logs" / f"{key.replace('/', '_')}.log"
        log_path.parent.mkdir(parents=True, exist_ok=True)
        tail: List[str] = []
        with log_path.open("w") as handle:
            proc = subprocess.Popen(cmd, cwd=REPO_ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                                    errors="replace")
            for line in proc.stdout:
                sys.stdout.write(line)
                handle.write(line)
                tail = (tail + [line])[-40:]
            rc = proc.wait()
        timings[key] = time.time() - t0
        if rc == 0 and f.is_file():
            ran += 1
            log(f"{key}: done in {timings[key]:.0f} s")
        else:
            errors[key] = {"error": f"exit code {rc}", "log": str(log_path), "log_tail": "".join(tail)}
            log(f"{key}: FAILED (exit code {rc}, log {log_path})")
        save()

    if args.force:
        for unit in all_units(cfg, stages):
            f = unit_file(cfg, unit)
            if f.is_file():
                f.unlink()
        if selection_mode(cfg) and paths(cfg)["selected"].is_file() and "plan" in stages:
            paths(cfg)["selected"].unlink()
    progress = True
    while progress:  # a pass runs every unit that can run now; a selection file written meanwhile enables more units
        progress = False
        waiting.clear()
        if selection_mode(cfg) and not paths(cfg)["selected"].is_file() and "plan" in stages:
            write_selection(cfg)
        for unit in all_units(cfg, stages):
            key = unit_key(unit)
            if unit_file(cfg, unit).is_file() or key in errors:
                continue
            stage, seed, sub = unit
            if stage != "train" and seed is not None and f"train/s{seed}" in errors:
                errors[key] = {"error": "not run: train failed"}
                continue
            reasons = wait_reasons(cfg, unit)
            if reasons:
                waiting[key] = reasons
                continue
            run_one(unit)
            progress = True
            if selection_mode(cfg) and not paths(cfg)["selected"].is_file() and "plan" in stages:
                write_selection(cfg)
    save(final=True)
    failed = list(errors)
    drive = {} if args.no_upload else (cfg.get("drive") or {})
    if drive.get("remote") and (ran or failed):
        status = upload(out_dir, drive, cfg["name"])
        write_json(out_dir / "upload.json", status)
        log(f"upload to {status['target']}: {'ok' if status['ok'] else 'FAILED ' + status['error']}")
        if not status["ok"]:
            failed.append("upload")
    if failed:
        log(f"FAILED: {failed}")
        return 1
    if waiting:
        log(f"WAITING: {list(waiting)} (exit code 2; run the same command again when the files exist)")
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
