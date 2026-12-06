"""Experiment 044: token-count sweep (N_V, N_K) on DMC cartpole, U1 settings of 033, m0 (lambda_K = 0) evaluation only.

    source thread0/repro/env.sh                                         # pod environment
    python experiments/044_token_sweep_cartpole/run.py --selftest       # CPU, no data
    python experiments/044_token_sweep_cartpole/run.py --check          # dependency files, packages (exit 2: files missing)
    python experiments/044_token_sweep_cartpole/run.py --smoke --gpu 0  # every unit, tiny settings -> results_smoke.json
    python experiments/044_token_sweep_cartpole/run.py --unit train v16k8 0 --gpu 1      # one unit as one process
    python experiments/044_token_sweep_cartpole/run.py --unit plan v16k8 0 eval/m0 --gpu 1
    python experiments/044_token_sweep_cartpole/run.py --gpu 0          # all remaining units, then results.json (needs approved: true)

Units (stage, setting, seed[, sub]): train; evaluate; plan ratio; plan eval/m0. A unit whose json exists is skipped (--force reruns).
The model / training / planning code is lehami.dmc_runner (033's path); this file only builds one config per setting
(model.num_v_tokens / num_k_tokens replaced, output_dir = <output_dir>/<setting>) and writes the results with the verdict.
Exit code 0 done, 1 failed, 2 waiting for files / not approved.
"""
from __future__ import annotations

import copy
import datetime
import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(REPO))

CONFIG = HERE / "config.yaml"
UNITS = [("train", "-"), ("evaluate", "-"), ("plan", "ratio"), ("plan", "eval/m0")]


def log(message: str) -> None:
    print(f"[{datetime.datetime.now():%H:%M:%S}] {message}", flush=True)


# ---------------------------------------------------------------------------------------------- config


def load(smoke: bool) -> Dict[str, Any]:
    from lehami.experiment import load_config

    cfg, _ = load_config(CONFIG, smoke)
    return cfg


def setting_cfg(cfg: Dict[str, Any], setting: str) -> Dict[str, Any]:
    """033's config with the two token counts of ``setting`` and its own output directory (smoke name suffix kept last)."""
    if setting not in cfg["settings"]:
        raise KeyError(f"unknown setting {setting!r}; known: {list(cfg['settings'])}")
    c = copy.deepcopy(cfg)
    smoke = c["name"].endswith("_smoke")
    base = c["name"][: -len("_smoke")] if smoke else c["name"]
    c["name"] = f"{base}__{setting}" + ("_smoke" if smoke else "")  # dmc_runner.is_smoke reads the suffix
    c["output_dir"] = str(Path(cfg["output_dir"]) / setting)
    c["model"].update(c["settings"][setting])
    return c


def unit_list(cfg: Dict[str, Any], settings: Optional[List[str]] = None) -> List[tuple]:
    """``(setting, seed, stage, sub)``: all trainings first, then evaluate / ratio / plan."""
    names = settings or list(cfg["settings"])
    return [(setting, int(seed), stage, sub) for stage, sub in UNITS for setting in names for seed in cfg["seeds"]]


def unit_path(cfg: Dict[str, Any], unit: tuple) -> Path:
    from lehami import dmc_runner

    setting, seed, stage, sub = unit
    return dmc_runner.unit_file(setting_cfg(cfg, setting), (stage, seed, sub))


def unit_key(unit: tuple) -> str:
    setting, seed, stage, sub = unit
    return "/".join(x for x in (setting, f"s{seed}", stage, None if sub == "-" else sub) if x)


def reference_path(cfg: Dict[str, Any], seed: int) -> Path:
    from lehami import dmc_runner

    r = cfg["reference"]
    return dmc_runner.dep(cfg, r["dir"]) / f"s{seed}" / r["file"]


def rel(path: Path) -> str:
    try:
        return str(Path(path).relative_to(REPO))
    except ValueError:
        return str(path)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


# ---------------------------------------------------------------------------------------------- verdict (pure functions)

KEEP = ("return", "reach", "hold", "returns", "reach_list", "hold_list", "init_seeds", "cem", "obs_history", "record_steps",
        "plan_seed", "lambda_k", "multiple", "r", "label")


def plan_node(d: Dict[str, Any]) -> Dict[str, Any]:
    return {k: d.get(k) for k in KEEP}


def judge(own: Dict[str, Dict[int, Dict[str, Any]]], own_sha: Dict[str, Dict[int, Optional[str]]],
          ref: Dict[int, Dict[str, Any]], ref_sha: Dict[int, Optional[str]], seeds: List[int], margin: float,
          report: Dict[str, Any], smoke: bool) -> Dict[str, Any]:
    """``own[setting][seed]`` / ``ref[seed]``: plan nodes (return, returns, init_seeds, cem, ...). Per setting: mean over seeds of
    return minus the (8, 8) mean >= margin (``lehami.dmc_verdict.mean_gain``). H044: met if any setting improved; not_met if all
    settings are evaluable and none improved; otherwise (and for a smoke run) not_evaluable."""
    from lehami import dmc_verdict as V

    per: Dict[str, Any] = {}
    for setting, nodes in own.items():
        res: Dict[str, Any] = {"status": V.NOT_EVALUABLE, "improved": None}
        per[setting] = res
        missing = [s for s in seeds if s not in nodes or s not in ref]
        if missing:
            res["reason"] = f"missing plan result (own or reference) for seeds {missing}"
            continue
        shas = {own_sha[setting].get(s) for s in seeds} | {ref_sha.get(s) for s in seeds}
        if len(shas) != 1 or None in shas:
            res["reason"] = f"dataset sha256 differs or is missing: {sorted(map(str, shas))}"
            continue
        why = sorted({w for s in seeds for w in V.same_protocol(nodes[s], ref[s])})
        if why:
            res["reason"] = "protocol differs: " + "; ".join(why)
            continue
        res.update(V.mean_gain({s: nodes[s] for s in seeds}, {s: ref[s] for s in seeds}, "return", margin, report))
        res["improved"] = bool(res["passed"])
        res["status"] = "improved" if res["passed"] else "not_improved"
    flags = [r["improved"] for r in per.values()]
    out: Dict[str, Any] = {"rule": "any_setting_mean_gain", "metric": "return", "margin": float(margin), "per_setting": per,
                           "status": V.NOT_EVALUABLE}
    if smoke:
        out["reason"] = "smoke run"
    elif any(f is True for f in flags):
        out["status"] = V.MET
    elif flags and all(f is False for f in flags):
        out["status"] = V.NOT_MET
    else:
        out["reason"] = "a setting is not evaluable and none improved"
    return out


# ---------------------------------------------------------------------------------------------- collect


def collect(cfg: Dict[str, Any], smoke: bool, errors: Dict[str, Any]) -> Dict[str, Any]:
    seeds = [int(s) for s in cfg["seeds"]]
    own: Dict[str, Dict[int, Any]] = {}
    own_sha: Dict[str, Dict[int, Any]] = {}
    per_setting: Dict[str, Any] = {}
    units: Dict[str, Any] = {}
    for setting in cfg["settings"]:
        own[setting], own_sha[setting] = {}, {}
        per_setting[setting] = {"tokens": cfg["settings"][setting], "per_seed": {}}
        for seed in seeds:
            row: Dict[str, Any] = {}
            for stage, sub in UNITS:
                unit = (setting, seed, stage, sub)
                key = unit_key(unit)
                f = unit_path(cfg, unit)
                if key in errors:
                    units[key] = errors[key]
                    continue
                if not f.is_file():
                    units[key] = {"status": "missing"}
                    continue
                d = json.loads(f.read_text())
                units[key] = {"status": "done", "file": rel(f), "stage_seconds": d.get("stage_seconds"),
                              "finished_at": d.get("finished_at")}
                if stage == "train":
                    row["train"] = {k: d.get(k) for k in ("optimizer_steps", "train_seconds", "epochs", "epochs_run", "batch_size",
                                                          "trainable_parameters", "seconds_per_step", "model_config")}
                elif stage == "evaluate":
                    row["evaluate"] = d
                elif sub == "ratio":
                    row["r"] = d.get("r")
                else:
                    row["plan_eval_m0"] = dict(plan_node(d), model_weights=d.get("model_weights"), gpu=d.get("gpu"),
                                               plan_ms_per_executed_action_mean=d.get("plan_ms_per_executed_action_mean"),
                                               planning_precision=d.get("planning_precision"), stage_seconds=d.get("stage_seconds"))
                    own[setting][seed] = plan_node(d)
                    own_sha[setting][seed] = (d.get("data") or {}).get("dataset_sha256")
            per_setting[setting]["per_seed"][str(seed)] = row
    ref: Dict[int, Any] = {}
    ref_sha: Dict[int, Any] = {}
    ref_prov: Dict[str, Any] = {}
    for seed in seeds:
        f = reference_path(cfg, seed)
        if f.is_file():
            d = json.loads(f.read_text())
            ref[seed], ref_sha[seed] = plan_node(d), (d.get("data") or {}).get("dataset_sha256")
            ref_prov[str(seed)] = {"file": rel(f), "sha256": sha256_file(f), "finished_at": d.get("finished_at"),
                                   "smoke": d.get("smoke"), "unit": d.get("unit"), "stage_seconds": d.get("stage_seconds"),
                                   "model_weights": d.get("model_weights"), "gpu": d.get("gpu"), "return": d.get("return"),
                                   "label": d.get("label"), "lambda_k": d.get("lambda_k"), "r": d.get("r")}
        else:
            ref_prov[str(seed)] = {"file": str(f), "missing": True}
    crit = cfg["criteria"]["H044"]
    if not smoke and any(p.get("smoke") for p in ref_prov.values()):
        ref, ref_sha = {}, {}  # a smoke file is not a reference for a full run
    verdict = judge(own, own_sha, ref, ref_sha, seeds, float(crit["margin"]), cfg.get("report") or {}, smoke)
    return {"units": units, "per_setting": per_setting,
            "reference": {**cfg["reference"], "role": "(8, 8) m0 plan result of experiment 033, read as a dependency, not retrained",
                          "per_seed": ref_prov, "return_per_seed": {str(s): ref[s]["return"] for s in sorted(ref)}},
            "verdict": {"H044": verdict}, "reference_missing_seeds": [s for s in seeds if s not in ref]}


def git_commit() -> Optional[str]:
    try:
        return subprocess.run(["git", "rev-parse", "HEAD"], cwd=REPO, capture_output=True, text=True, timeout=10).stdout.strip() or None
    except Exception:  # noqa: BLE001
        return None


def write_results(cfg: Dict[str, Any], smoke: bool, errors: Dict[str, Any], t_start: float, final: bool) -> Path:
    from lehami.benchmarks import jsonable
    from lehami.evaluate import null_non_finite

    body = collect(cfg, smoke, errors)
    data = {"name": cfg["name"], "hypothesis": cfg["hypothesis"], "seeds": cfg["seeds"], "approved": cfg.get("approved"),
            "smoke": smoke, "settings": cfg["settings"], "git_commit": git_commit(), "config_sha256": sha256_file(CONFIG),
            "failed_units": list(errors), "wall_seconds": time.time() - t_start if final else None,
            "written_at": datetime.datetime.now().isoformat(timespec="seconds"), **body}
    out = Path(cfg["output_dir"]) / ("results_smoke.json" if smoke else "results.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(".tmp")
    tmp.write_text(json.dumps(null_non_finite(jsonable(data)), indent=2, allow_nan=False))
    tmp.replace(out)
    return out


# ---------------------------------------------------------------------------------------------- units


def check(cfg: Dict[str, Any]) -> int:
    import importlib.util

    from lehami import dmc_runner

    p = dmc_runner.paths(setting_cfg(cfg, next(iter(cfg["settings"]))))
    miss = [f"{n}: {p[k]}" for n, k in (("dataset manifest (040)", "manifest"), ("goal image (040)", "goal")) if not p[k].is_file()]
    miss += [f"reference 033 s{s}: {reference_path(cfg, s)}" for s in cfg["seeds"] if not reference_path(cfg, s).is_file()]
    for m in miss:
        log(f"WAITING {m}")
    need = [m for m in ["torch", "yaml", "PIL", "dm_control", "mujoco"] if importlib.util.find_spec(m) is None]
    if need:
        log(f"PROBLEM packages not importable: {need}")
        return 1
    log(f"check: {len(miss)} files missing; approved={cfg.get('approved')}; units={len(unit_list(cfg))}")
    return 2 if miss else 0


def run_unit_here(cfg: Dict[str, Any], smoke: bool, unit: tuple, force: bool = False) -> int:
    from lehami import dmc_runner

    setting, seed, stage, sub = unit
    if unit_path(cfg, unit).is_file() and not force:
        log(f"{unit_key(unit)}: done already, skipped")
        return 0
    c = setting_cfg(cfg, setting)
    if stage != "train" and not unit_path(cfg, (setting, seed, "train", "-")).is_file():
        log(f"{unit_key(unit)}: waiting, train unit is not done")
        return 2
    if stage == "plan" and sub != "ratio" and not unit_path(cfg, (setting, seed, "plan", "ratio")).is_file():
        log(f"{unit_key(unit)}: waiting, plan/ratio unit is not done")
        return 2
    miss = dmc_runner.missing_for(c, (stage, seed, sub))
    if miss:
        log(f"{unit_key(unit)}: waiting for {miss}")
        return 2
    return dmc_runner.run_unit(c, smoke, [stage, str(seed), sub])


def main(argv: Optional[List[str]] = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    if "--selftest" in argv:
        sys.path.insert(0, str(HERE))
        import selftest

        return selftest.main([a for a in argv if a != "--selftest"])
    if "--gpu" in argv:  # before torch is imported
        os.environ["CUDA_VISIBLE_DEVICES"] = argv[argv.index("--gpu") + 1]
    smoke, force = "--smoke" in argv, "--force" in argv
    cfg = load(smoke)
    if "--check" in argv:
        return check(cfg)
    if not smoke and not cfg.get("approved"):
        log("not started: 'approved: true' is required in config.yaml for a full run ; use --smoke")
        return 2
    if "--unit" in argv:
        i = argv.index("--unit")
        stage, setting, seed = argv[i + 1], argv[i + 2], int(argv[i + 3])
        rest = [a for a in argv[i + 4:i + 5] if not a.startswith("--")]
        sub = rest[0] if rest else {"train": "-", "evaluate": "-"}.get(stage, "")
        if (stage, sub) not in UNITS:
            raise SystemExit(f"unknown unit {stage!r} {sub!r}; known: {UNITS} (plan needs 'ratio' or 'eval/m0')")
        return run_unit_here(cfg, smoke, (setting, seed, stage, sub), force)
    chosen = argv[argv.index("--settings") + 1].split(",") if "--settings" in argv else None
    out_dir = Path(cfg["output_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    import yaml

    (out_dir / "config.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False, allow_unicode=True))
    errors: Dict[str, Any] = {}
    t_start = time.time()
    ran = 0
    for unit in unit_list(cfg, chosen):
        key = unit_key(unit)
        setting, seed, stage, sub = unit
        if force and unit_path(cfg, unit).is_file():
            unit_path(cfg, unit).unlink()
        if unit_path(cfg, unit).is_file():
            continue
        if stage != "train" and f"{setting}/s{seed}/train" in errors:
            errors[key] = {"error": "not run: train failed"}
            continue
        cmd = [sys.executable, "-u", str(Path(__file__).resolve()), "--unit", stage, setting, str(seed), sub] + (["--smoke"] if smoke else [])
        log_path = out_dir / "logs" / f"{key.replace('/', '_')}.log"
        log_path.parent.mkdir(parents=True, exist_ok=True)
        log(f"{key}: started")
        t0 = time.time()
        tail: List[str] = []
        with log_path.open("w") as handle:
            proc = subprocess.Popen(cmd, cwd=REPO, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, errors="replace")
            for line in proc.stdout:
                sys.stdout.write(line)
                handle.write(line)
                tail = (tail + [line])[-40:]
            rc = proc.wait()
        if rc == 0 and unit_path(cfg, unit).is_file():
            ran += 1
            log(f"{key}: done in {time.time() - t0:.0f} s")
        else:
            errors[key] = {"error": f"exit code {rc}", "log": str(log_path), "log_tail": "".join(tail)}
            log(f"{key}: FAILED (exit code {rc}, log {log_path})")
        write_results(cfg, smoke, errors, t_start, False)
    out = write_results(cfg, smoke, errors, t_start, True)
    import shutil

    shutil.copyfile(out, HERE / out.name)
    res = json.loads(out.read_text())
    log(f"{out.name}: verdict H044 = {res['verdict']['H044']['status']}")
    drive = {} if "--no_upload" in argv else (cfg.get("drive") or {})
    if drive.get("remote") and (ran or errors):
        from lehami.experiment import upload, write_json

        status = upload(out_dir, drive, cfg["name"])
        write_json(out_dir / "upload.json", status)
        log(f"upload to {status['target']}: {'ok' if status['ok'] else 'FAILED ' + status['error']}")
    if errors:
        log(f"FAILED: {list(errors)}")
        return 1
    if res["reference_missing_seeds"]:
        log(f"WAITING for the 033 reference of seeds {res['reference_missing_seeds']} (exit code 2)")
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
