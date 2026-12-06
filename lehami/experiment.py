"""Run LeHami on several benchmarks and training seeds in one go: train, evaluate, plan, judge, upload.

From the repository root (for thread0 benchmarks: after ``source thread0/repro/env.sh``):

    python -m lehami.experiment --config lehami/configs/synthetic.yaml --check   # paths and packages only
    python -m lehami.experiment --config lehami/configs/synthetic.yaml --smoke   # every stage, tiny settings
    python -m lehami.experiment --config lehami/configs/synthetic.yaml           # needs ``approved: true``

Stages, per benchmark:

* per training seed: ``train`` -> ``evaluate`` (open-loop rollout error) -> ``plan`` (in the simulator);
* once: ``untrained`` (the same planner with an untrained model) and ``baseline`` (DINO-WM, thread0 benchmarks
  with ``baseline.enabled``).

All planning runs of a benchmark use the same start/goal pairs: the first one samples them into
``<output_dir>/<benchmark>/plan_pairs.pkl`` and the later ones read that file.

Every stage runs in its own process and writes ``<stage>.json`` into ``<output_dir>/<benchmark>/s<seed>/``
(or ``<output_dir>/<benchmark>/`` for ``untrained`` and ``baseline``); its output is also kept in
``<output_dir>/logs/``. A stage with that file is skipped on the next run, a failed one is retried, and an
interrupted training continues from its last finished epoch, so after a crash the same command resumes.
``--force`` redoes the selected stages. ``<output_dir>/results.json`` collects every stage result found on
disk plus, when the config has ``criteria``, the verdict (see ``verdict.py``). At the end the output
directory is copied to ``<drive.remote>/<name>`` with rclone.

``--smoke`` applies the config's ``smoke`` section on top of it and appends ``_smoke`` to the name and the
output directory. Relative ``output_dir`` and ``thread0_dir`` are relative to the repository root.

A config with ``benchmarks`` holds several runs in one file; ``--section NAME`` picks one (see ``load_config``).
With ``reference`` in the config the plan results of an earlier experiment are read (``load_reference``), stored
in ``results.json`` and handed to the verdict (rule ``gain_over_reference``).
"""

from __future__ import annotations

import argparse
import datetime
import json
import platform
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import torch
import yaml

from .benchmarks import deep_merge, file_sha256, fixed_pairs_file, jsonable, make_benchmark
from .eval_metrics import compute_collapse_metrics, compute_rollout_metrics
from .evaluate import collect_rollouts, find_non_finite, null_non_finite, proprio_rollout_metrics
from .train import fit, resolve_device, set_seed
from .verdict import judge

SEED_STAGES = ("train", "evaluate", "plan")
STAGES = SEED_STAGES + ("untrained", "baseline")
REPO_ROOT = Path(__file__).resolve().parents[1]
Unit = Tuple[str, Optional[int], str]  # benchmark, training seed (None: once per benchmark), stage


def log(message: str) -> None:
    print(f"[{datetime.datetime.now():%H:%M:%S}] {message}", flush=True)


def parse_args(argv=None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", type=str, required=True)
    parser.add_argument("--section", type=str, default=None,
                        help="section of the config's 'benchmarks' (required when the config has them)")
    parser.add_argument("--smoke", action="store_true", help="tiny settings from the config's smoke section")
    parser.add_argument("--check", action="store_true", help="only check paths, packages and the upload target")
    parser.add_argument("--datasets", type=str, nargs="+", default=None, help="subset of the config's datasets")
    parser.add_argument("--stages", type=str, nargs="+", default=None, choices=STAGES)
    parser.add_argument("--force", action="store_true", help="redo the selected stages even if they are done")
    parser.add_argument("--no_upload", action="store_true")
    parser.add_argument("--unit", type=str, nargs=3, default=None, metavar=("DATASET", "SEED", "STAGE"),
                        help="run one stage in this process; used by the runner itself (SEED '-': once per dataset)")
    return parser.parse_args(argv)


def select_section(raw: Dict[str, Any], section: Optional[str]) -> Dict[str, Any]:
    """The config of one section of ``raw["benchmarks"]``.

    A section may name another one as ``base``; the base's settings are taken first (recursively) and the
    section's own keys are merged over them. The result is merged over the top level of the file (without
    ``benchmarks``), nested dicts key by key, and ``section`` records the name.
    """
    sections = raw["benchmarks"]
    if not section:
        raise ValueError(f"this config has 'benchmarks' sections: pass --section, one of {list(sections)}")
    chain: List[str] = []
    name: Optional[str] = section
    while name is not None:
        if name not in sections:
            raise KeyError(f"no section {name!r} in 'benchmarks'; there are {list(sections)}")
        if name in chain:
            raise ValueError(f"circular 'base' in the sections {chain + [name]}")
        chain.append(name)
        name = (sections[name] or {}).get("base")
    merged: Dict[str, Any] = {}
    for name in reversed(chain):
        merged = deep_merge(merged, sections[name] or {})
    cfg = deep_merge({key: value for key, value in raw.items() if key != "benchmarks"}, merged)
    cfg["section"] = section
    return cfg


def load_config(path, smoke: bool, section: Optional[str] = None):
    """The config and the smoke overrides that were applied (empty without ``--smoke``).

    ``section`` selects one entry of the file's ``benchmarks`` (``select_section``); it is required when the file
    has ``benchmarks`` and an error when it has none."""
    cfg = yaml.safe_load(Path(path).read_text())
    if "benchmarks" in cfg:
        cfg = select_section(cfg, section)
    elif section:
        raise ValueError(f"--section {section!r} was given but {path} has no 'benchmarks'")
    overrides = cfg.pop("smoke", None) or {}
    if smoke:
        cfg = deep_merge(cfg, overrides)
        cfg["name"] += "_smoke"
        cfg["output_dir"] += "_smoke"
    else:
        overrides = {}
    cfg["seeds"] = list(cfg.get("seeds") or [cfg["seed"]])
    cfg["output_dir"] = str(REPO_ROOT / cfg["output_dir"])
    cfg["thread0_dir"] = str(REPO_ROOT / cfg.get("thread0_dir", "thread0"))
    return cfg, overrides


def settings_for(cfg: Dict[str, Any], name: str, overrides: Dict[str, Any]) -> Dict[str, Dict[str, Any]]:
    """The ``model`` / ``train`` / ``evaluate`` sections for one benchmark.

    Later wins: common section, the benchmark's own section, then the smoke overrides (common, benchmark).
    """
    layers = (cfg, cfg["datasets"][name], overrides, (overrides.get("datasets") or {}).get(name) or {})
    settings = {}
    for key in ("model", "train", "evaluate"):
        settings[key] = {}
        for layer in layers:
            settings[key] = deep_merge(settings[key], layer.get(key) or {})
    return settings


def unit_dir(dataset_dir: Path, seed: Optional[int]) -> Path:
    return dataset_dir if seed is None else dataset_dir / f"s{seed}"


def model_settings(settings) -> Dict[str, Any]:
    return dict(settings["model"], rollout_horizon=settings["train"]["rollout_horizon"])


def stage_train(bench, settings, dataset_dir: Path, seed: int, device: torch.device) -> Dict[str, Any]:
    train_cfg, model_cfg = settings["train"], model_settings(settings)
    set_seed(seed)
    seq_len = model_cfg.get("history", 2) + train_cfg["rollout_horizon"]
    train_loader, val_loader = bench.train_loaders(seq_len, train_cfg["batch_size"], train_cfg.get("num_workers", 0))
    model = bench.build_model(model_cfg).to(device)
    use_amp = bool(train_cfg.get("amp")) and device.type == "cuda"
    ema_cfg = train_cfg.get("ema") or {}
    ema_kwargs = {}
    if float(ema_cfg.get("decay") or 0.0) > 0:  # train.ema (experiments 032-039); absent or decay 0: the call of 024-027
        ema_kwargs = dict(ema_decay=float(ema_cfg["decay"]), ema_use_for_eval=bool(ema_cfg.get("use_for_eval", False)))
    summary = fit(
        model, train_loader, val_loader, unit_dir(dataset_dir, seed) / "train", epochs=train_cfg["epochs"],
        lr=train_cfg["lr"], weight_decay=train_cfg["weight_decay"], device=device, use_amp=use_amp, seed=seed,
        max_train_batches=train_cfg.get("max_train_batches"), max_val_batches=train_cfg.get("max_val_batches"),
        resume=True, **ema_kwargs,
    )
    summary.update(
        num_train_sequences=len(train_loader.dataset),
        num_val_sequences=len(val_loader.dataset),
        trainable_parameters=sum(p.numel() for p in model.parameters() if p.requires_grad),
        amp=use_amp,
        model_config=model.config,
    )
    return summary


def stage_evaluate(bench, settings, dataset_dir: Path, seed: int, device: torch.device) -> Dict[str, Any]:
    """Open-loop rollout error on held-out sequences, started with and without motion information."""
    cfg = settings["evaluate"]
    horizons = cfg["horizons"]
    set_seed(seed)
    model = bench.load_model(unit_dir(dataset_dir, seed) / "train" / "best.pt", device)
    loader = bench.eval_loader(model.history + max(horizons), cfg["batch_size"], cfg.get("num_workers", 0))
    result: Dict[str, Any] = {"split": bench.eval_split, "horizons": horizons}
    for label, static in (("history_init", False), ("static_init", True)):
        rollouts = collect_rollouts(model, loader, max(horizons), device, static, cfg.get("max_batches"))
        result[label] = {
            "rollout": compute_rollout_metrics(
                rollouts["z_k_pred"], rollouts["z_v_pred"], rollouts["z_k_tgt"], rollouts["z_v_tgt"],
                horizons=horizons, z_k_init=rollouts["z_k_init"], z_v_init=rollouts["z_v_init"],
            )
        }
        if not static:
            result[label]["collapse"] = compute_collapse_metrics(
                rollouts["z_k_init"], rollouts["z_v_init"],
                z_k_rollout=rollouts["z_k_pred"], z_v_rollout=rollouts["z_v_pred"],
            )
        if "proprio_pred" in rollouts:  # a model with proprio only
            result[label]["proprio"] = proprio_rollout_metrics(
                rollouts["proprio_pred"], rollouts["proprio_tgt"], rollouts["proprio_init"], horizons
            )
    result["num_sequences"] = int(rollouts["z_k_init"].shape[0])
    return result


def _fresh_dir(path: Path) -> Path:
    if path.exists():
        shutil.rmtree(path)  # thread0 appends to its logs.json
    return path


def stage_plan(bench, settings, dataset_dir: Path, seed: int, device: torch.device) -> Dict[str, Any]:
    set_seed(seed)
    model = bench.load_model(unit_dir(dataset_dir, seed) / "train" / "best.pt", device)
    return bench.plan(model, _fresh_dir(unit_dir(dataset_dir, seed) / "plan"), device, dataset_dir / "plan_pairs.pkl")


def stage_untrained(bench, settings, dataset_dir: Path, seed: int, device: torch.device) -> Dict[str, Any]:
    """The planning stage with a model that was never trained (the encoder, if any, is the pretrained one)."""
    set_seed(seed)
    model = bench.build_model(model_settings(settings)).to(device).eval()
    result = bench.plan(model, _fresh_dir(dataset_dir / "untrained"), device, dataset_dir / "plan_pairs.pkl")
    return dict(result, model_seed=seed)


def stage_baseline(bench, settings, dataset_dir: Path, seed: int, device: torch.device) -> Dict[str, Any]:
    return bench.baseline(_fresh_dir(dataset_dir / "baseline"), dataset_dir / "plan_pairs.pkl")


STAGE_FUNCTIONS = {
    "train": stage_train, "evaluate": stage_evaluate, "plan": stage_plan, "untrained": stage_untrained,
    "baseline": stage_baseline,
}


def write_json(path: Path, data: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(null_non_finite(jsonable(data)), indent=2, allow_nan=False))


def run_unit(cfg: Dict[str, Any], overrides: Dict[str, Any], unit: List[str]) -> int:
    """Runs one stage in this process and writes its result file. Errors propagate to the exit code."""
    name, seed_text, stage = unit
    from . import planning_precision

    precision = planning_precision.apply(cfg, stage in ("plan", "untrained", "baseline"))  # before any model is built
    from . import action_record

    action_record.begin(cfg)  # off unless config record_actions / LEHAMI_RECORD_ACTIONS=1
    seed = None if seed_text == "-" else int(seed_text)
    model_seed = cfg["seeds"][0] if seed is None else seed
    bench = make_benchmark(cfg["datasets"][name], model_seed, cfg["thread0_dir"])
    device = resolve_device(cfg.get("device", "auto"))
    dataset_dir = Path(cfg["output_dir"]) / name
    start = time.time()
    result = STAGE_FUNCTIONS[stage](bench, settings_for(cfg, name, overrides), dataset_dir, model_seed, device)
    result.update(
        stage_seconds=time.time() - start,
        device=str(device),
        gpu=torch.cuda.get_device_name(device) if device.type == "cuda" else None,
    )
    if precision:
        result.update(precision)
    result["non_finite_keys"] = find_non_finite(result)
    write_json(unit_dir(dataset_dir, seed) / f"{stage}.json", result)
    action_record.flush(unit_dir(dataset_dir, seed) / f"{stage}.json")
    return 0


def plan_units(cfg: Dict[str, Any], names: List[str], stages: List[str], benchmarks) -> List[Unit]:
    units: List[Unit] = []
    for name in names:
        for seed in cfg["seeds"]:
            units += [(name, seed, stage) for stage in SEED_STAGES if stage in stages]
        if "untrained" in stages:
            units.append((name, None, "untrained"))
        if "baseline" in stages and benchmarks[name].has_baseline:
            units.append((name, None, "baseline"))
    return units


def missing_prerequisite(dataset_dir: Path, seed: Optional[int], stage: str, fixed_pairs: bool = False) -> Optional[str]:
    if stage in ("evaluate", "plan") and not (unit_dir(dataset_dir, seed) / "train.json").is_file():
        return "train is not done"
    if stage == "baseline" and not fixed_pairs and not (dataset_dir / "plan_pairs.pkl").is_file():
        return "no start/goal pairs yet: a plan or untrained stage has to run first"
    return None


def run_in_subprocess(command: List[str], log_path: Path) -> Tuple[int, str]:
    """Runs ``command`` from the repository root, echoing its output into ``log_path``; returns code and tail."""
    log_path.parent.mkdir(parents=True, exist_ok=True)
    tail: List[str] = []
    with log_path.open("w") as handle:
        process = subprocess.Popen(
            command, cwd=REPO_ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, errors="replace"
        )
        for line in process.stdout:
            sys.stdout.write(line)
            sys.stdout.flush()
            handle.write(line)
            tail = (tail + [line])[-40:]
        return process.wait(), "".join(tail)


def collect(cfg: Dict[str, Any], out_dir: Path, errors: Dict[Unit, Dict[str, Any]]) -> Dict[str, Any]:
    """Every stage result on disk for the config's benchmarks and seeds, overlaid with this run's errors."""
    datasets: Dict[str, Any] = {}
    for name in cfg["datasets"]:
        node: Dict[str, Any] = {"seeds": {}}
        for seed in list(cfg["seeds"]) + [None]:
            target = node if seed is None else node["seeds"].setdefault(str(seed), {})
            for stage in ("untrained", "baseline") if seed is None else SEED_STAGES:
                stage_file = unit_dir(out_dir / name, seed) / f"{stage}.json"
                if (name, seed, stage) in errors:
                    target[stage] = errors[(name, seed, stage)]
                elif stage_file.is_file():
                    target[stage] = json.loads(stage_file.read_text())
        datasets[name] = node
    return datasets


def _git(path: Path, *scope: Path) -> Optional[Dict[str, Any]]:
    def run(*args):
        return subprocess.run(["git", "-C", str(path), *args], capture_output=True, text=True, check=True).stdout

    try:
        info = {"commit": run("rev-parse", "HEAD").strip(), "dirty": bool(run("status", "--porcelain").strip())}
        inside = [str(p) for p in scope if path in p.parents]
        if inside:
            info["code_dirty"] = bool(run("status", "--porcelain", "--", *inside).strip())
        return info
    except (OSError, subprocess.CalledProcessError):
        return None


def provenance(cfg: Dict[str, Any], config_path: Path, smoke: bool) -> Dict[str, Any]:
    out = {
        "smoke": smoke,
        "started_at": datetime.datetime.now().isoformat(timespec="seconds"),
        "command": " ".join(sys.argv),
        "host": platform.node(),
        "python": platform.python_version(),
        "torch": torch.__version__,
        # code_dirty: uncommitted changes in this package or in the folder of the config
        "git": _git(REPO_ROOT, REPO_ROOT / "lehami", config_path.parent),
        "thread0_git": _git(Path(cfg["thread0_dir"])),
    }
    if cfg.get("section"):
        out["section"] = cfg["section"]
    out["planning_precision"] = cfg.get("planning_precision", "fp32")  # planning-type units only; missing key = fp32
    return out


def _read_json(path: Path) -> Optional[Dict[str, Any]]:
    try:
        data = json.loads(path.read_text())
    except (OSError, ValueError):
        return None
    return data if isinstance(data, dict) else None


def load_reference(cfg: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """The plan results of an earlier experiment that this one is judged against, or None without ``reference``.

    ``cfg["reference"]``: ``dir`` (the earlier experiment's output directory, relative to the repository root) and
    ``datasets`` (``{dataset of this config: dataset folder there}``). Per dataset: ``pairs_sha256`` of
    ``<dir>/<ds>/plan_pairs.pkl``; per training seed ``episodes``, ``start``, ``protocol`` and ``pairs`` of
    ``<dir>/<ds>/s<seed>/plan.json``; and, when present, the ``episodes`` of ``baseline.json`` and
    ``untrained.json``. Nothing is raised for a missing or unreadable pair file or plan result: its path goes
    to ``missing`` (per dataset and for all of them), which makes the verdict ``not_evaluable``.
    """
    spec = cfg.get("reference")
    if not spec:
        return None
    root = REPO_ROOT / spec["dir"]
    out: Dict[str, Any] = {"dir": str(root), "datasets": {}, "missing": []}
    for name, folder_name in (spec.get("datasets") or {}).items():
        folder = root / folder_name
        node: Dict[str, Any] = {"dataset": folder_name, "seeds": {}, "missing": []}
        pairs = folder / "plan_pairs.pkl"
        if pairs.is_file():
            node["pairs_file"], node["pairs_sha256"] = str(pairs), file_sha256(pairs)
        else:
            node["missing"].append(str(pairs))
        for seed in cfg["seeds"]:
            path = folder / f"s{seed}" / "plan.json"
            data = _read_json(path)
            if data is None:
                node["missing"].append(str(path))
                continue
            node["seeds"][str(seed)] = dict(
                {key: data.get(key) for key in ("episodes", "start", "protocol", "pairs")}, source=str(path)
            )
        for stage in ("baseline", "untrained"):
            data = _read_json(folder / f"{stage}.json")
            if data is not None and isinstance(data.get("episodes"), dict):
                node[stage] = {"episodes": data["episodes"], "source": str(folder / f"{stage}.json")}
        out["datasets"][name] = node
        out["missing"] += node["missing"]
    return out


def _is_rclone_remote(target: str) -> bool:
    return re.match(r"^[\w.-]+:", target) is not None


def check_upload(drive: Dict[str, Any]) -> List[str]:
    target = drive.get("remote")
    if not target:
        return []
    if shutil.which("rclone") is None:
        return ["drive.remote is set but rclone is not installed"]
    if _is_rclone_remote(target):
        remotes = subprocess.run(["rclone", "listremotes"], capture_output=True, text=True).stdout.split()
        if target.split(":", 1)[0] + ":" not in remotes:
            return [f"rclone remote {target.split(':', 1)[0]!r} is not configured (rclone config)"]
    return []


def upload(out_dir: Path, drive: Dict[str, Any], name: str) -> Dict[str, Any]:
    """Copies the output directory to ``<drive.remote>/<name>`` and verifies the copy."""
    target = drive["remote"].rstrip("/") + "/" + name
    commands = (
        ["rclone", "copy", str(out_dir), target, *(drive.get("flags") or [])],
        ["rclone", "check", str(out_dir), target, "--one-way"],
    )
    for command in commands:
        done = subprocess.run(command, capture_output=True, text=True)
        if done.returncode != 0:
            return {"target": target, "ok": False, "command": " ".join(command), "error": done.stderr[-2000:]}
    return {"target": target, "ok": True}


def main(argv=None) -> int:
    args = parse_args(argv)
    config_path = Path(args.config).resolve()
    cfg, smoke_overrides = load_config(config_path, args.smoke, args.section)
    if cfg.get("runner") not in (None, "planning"):
        raise SystemExit(f"section {args.section!r} is for the runner {cfg['runner']!r}, not for lehami.experiment")
    if args.unit:
        return run_unit(cfg, smoke_overrides, args.unit)
    section_args = ["--section", args.section] if args.section else []

    names = args.datasets or list(cfg["datasets"])
    requested = args.stages or cfg["stages"]
    unknown = [name for name in names if name not in cfg["datasets"]] + [s for s in requested if s not in STAGES]
    if unknown:
        raise SystemExit(f"not a dataset / stage of this config: {unknown}; stages are {list(STAGES)}")
    stages = [stage for stage in STAGES if stage in requested]
    drive = {} if args.no_upload else (cfg.get("drive") or {})
    seeds = cfg["seeds"]
    benchmarks = {name: make_benchmark(cfg["datasets"][name], seeds[0], cfg["thread0_dir"]) for name in names}

    problems = [f"{name}: {problem}" for name, bench in benchmarks.items() for problem in bench.check(stages)]
    reference = load_reference(cfg)
    if reference is not None and "plan" in stages:
        problems += [f"reference result not found: {path}" for path in reference["missing"]]
    problems += check_upload(drive)
    for problem in problems:
        log(f"PROBLEM {problem}")
    # "WAITING ..." problems (plan.pairs_file of another experiment does not exist yet) do not stop the stages that do not
    # need the file: train and evaluate run, the planning stages are recorded as waiting (exit code 2 at the end).
    hard = [problem for problem in problems if "WAITING: start/goal pair file" not in problem]
    if hard or (args.check and problems):
        return 2
    if args.check:
        log(f"check passed: datasets {names}, seeds {seeds}, stages {stages}, upload to {drive.get('remote')}")
        return 0
    if not args.smoke and not cfg.get("approved"):
        log("not started: set 'approved: true' in the config once the full run is approved, or use --smoke")
        return 2

    out_dir = Path(cfg["output_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "config.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False, allow_unicode=True))
    results: Dict[str, Any] = {"name": cfg["name"], "seeds": seeds, "provenance": provenance(cfg, config_path, args.smoke)}
    if reference is not None:
        results["reference"] = reference
    errors: Dict[Unit, Dict[str, Any]] = {}
    waiting: List[str] = []

    def save() -> None:
        results["datasets"] = collect(cfg, out_dir, errors)
        results["failed_stages"] = [f"{name}/{'-' if seed is None else seed}/{stage}" for name, seed, stage in errors]
        if waiting:
            results["waiting_stages"] = list(waiting)
        if cfg.get("criteria"):
            results["verdict"] = judge(cfg["criteria"], results["datasets"], seeds, args.smoke, reference=reference)
        write_json(out_dir / "results.json", results)

    log(f"{cfg['name']}: datasets {names}, seeds {seeds}, stages {stages}, output {out_dir}")
    for unit in plan_units(cfg, names, stages, benchmarks):
        name, seed, stage = unit
        seed_text, tag = ("-", "all") if seed is None else (str(seed), f"s{seed}")
        label = f"{name}/{seed_text}/{stage}"
        run_dir = unit_dir(out_dir / name, seed)
        stage_file = run_dir / f"{stage}.json"
        if args.force:
            stage_file.unlink(missing_ok=True)
            if stage == "train":  # a new model: its old evaluation and plan no longer describe it
                shutil.rmtree(run_dir / "train", ignore_errors=True)
                for dependent in ("evaluate", "plan"):
                    (run_dir / f"{dependent}.json").unlink(missing_ok=True)
        if stage_file.is_file():
            log(f"{label}: already done, skipped")
            continue
        fixed = fixed_pairs_file(cfg["datasets"][name].get("plan"))
        if fixed is not None and stage in ("plan", "untrained", "baseline") and not fixed.is_file():
            waiting.append(label)  # never sampled here; the same command resumes once the file exists
            log(f"{label}: WAITING for the start/goal pair file {fixed}")
            continue
        if fixed is not None and fixed.is_file():
            results["provenance"].setdefault("pairs_files", {})[name] = {
                "file": str(cfg["datasets"][name]["plan"]["pairs_file"]), "sha256": file_sha256(fixed)}
        missing = missing_prerequisite(out_dir / name, seed, stage,
                                       fixed_pairs=fixed_pairs_file(cfg["datasets"][name].get("plan")) is not None)
        if missing:
            errors[unit] = {"error": f"not run: {missing}"}
            log(f"{label}: NOT RUN ({missing})")
        else:
            log(f"{label}: started")
            command = [sys.executable, "-u", "-m", "lehami.experiment", "--config", str(config_path), *section_args,
                       "--unit", name, seed_text, stage] + (["--smoke"] if args.smoke else [])
            log_path = out_dir / "logs" / f"{name}_{tag}_{stage}.log"
            start = time.time()
            code, tail = run_in_subprocess(command, log_path)
            if code == 0 and stage_file.is_file():
                log(f"{label}: done in {time.time() - start:.0f} s")
            else:
                errors[unit] = {"error": f"exit code {code}", "log": str(log_path), "log_tail": tail}
                log(f"{label}: FAILED (exit code {code}, log {log_path})")
        save()

    results["provenance"]["finished_at"] = datetime.datetime.now().isoformat(timespec="seconds")
    save()
    log(f"results: {out_dir / 'results.json'}")
    for name, verdict in (results.get("verdict") or {}).items():
        log(f"verdict {name}: {verdict['status']}" + (f" ({verdict['reason']})" if "reason" in verdict else ""))

    failed = list(results["failed_stages"])
    if drive.get("remote"):
        status = upload(out_dir, drive, cfg["name"])
        write_json(out_dir / "upload.json", status)
        log(f"upload to {status['target']}: {'ok' if status['ok'] else 'FAILED ' + status['error']}")
        if not status["ok"]:
            failed.append("upload")
    if failed:
        log(f"FAILED: {failed}")
    if not failed and waiting:
        log(f"WAITING: {waiting} (exit code 2; run the same command again when the pair file exists)")
        return 2
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
