"""Experiment 025: alpha (weight of Z_K in the planning cost) search on 024's trained LeHami checkpoints.

No training. Per training seed of experiment 024 (PushT):

1. ``ratio``: r = mean squared state-to-state difference of Z_V / that of Z_K on the validation split
   (definition in ``measure_ratio`` and in the experiment README).
2. ``search``: for alpha in ``alpha_multipliers`` x r, plan on the SEARCH pairs (own pair file, own planning
   seed) and record the success rate. One process per (seed, alpha).
3. selection (in the runner): the alpha > 0 with the highest search success, ties to the smaller alpha.
4. ``test``: plan with the selected alpha on 024's evaluation pairs (read from 024's ``plan_pairs.pkl``, never
   sampled here) and compare with 024's alpha = 0 plan of the same seed (read from its ``plan.json``).

The runner mirrors ``lehami.experiment`` (stage processes, stage JSON files, skip / resume, logs, upload) and
reuses its helpers. From the repository root, after ``source thread0/repro/env.sh``:

    python experiments/025_lehami_alpha_sweep/run.py --check | --smoke | (main run, needs ``approved: true``)
"""

from __future__ import annotations

import argparse
import json
import pickle
import shutil
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import yaml
from torch.utils.data import DataLoader, Subset

from . import experiment as exp
from .benchmarks import SyntheticBenchmark, deep_merge, make_benchmark
from .evaluate import find_non_finite
from .train import resolve_device, set_seed
from .verdict import MET, NOT_EVALUABLE, NOT_MET, TOLERANCE

Unit = Tuple[str, int, Optional[int]]  # stage ("ratio" / "search" / "test"), training seed, alpha index (search)
STAGES = ("ratio", "search", "test")
REPO_ROOT = exp.REPO_ROOT
log = exp.log


# ---------------------------------------------------------------------------------------------- measurement


def _second_and_centered(diff: torch.Tensor) -> Tuple[float, float]:
    """``diff`` (N, tokens, dim): mean of squares, and variance around the per-(token, dim) mean over N."""
    diff = diff.double()
    return float(diff.pow(2).mean()), float(diff.var(dim=0, unbiased=False).mean())


def difference_stats(z_k_a, z_v_a, z_k_b, z_v_b) -> Dict[str, float]:
    """Statistics of the state-to-state differences ``b - a`` (each ``(N, tokens, dim)``) of Z_K and Z_V.

    ``second_moment_*`` is the mean over samples, tokens and dims of the squared difference: the MSE the
    planning cost takes between two states. ``centered_var_*`` is the variance of the difference around its
    per-(token, dim) mean over the samples. ``r`` (second moment) is the primary ratio, ``r_centered`` is
    reported next to it.
    """
    out: Dict[str, float] = {}
    for name, a, b in (("k", z_k_a, z_k_b), ("v", z_v_a, z_v_b)):
        out[f"second_moment_{name}"], out[f"centered_var_{name}"] = _second_and_centered(b - a)
    out["r"] = out["second_moment_v"] / out["second_moment_k"] if out["second_moment_k"] > 0 else float("nan")
    out["r_centered"] = out["centered_var_v"] / out["centered_var_k"] if out["centered_var_k"] > 0 else float("nan")
    return out


def strided_subset_loader(loader: DataLoader, n_samples: int, batch_size: int, num_workers: int) -> DataLoader:
    """``n_samples`` windows spread evenly over the loader's dataset (deterministic; windows of one episode
    are neighbours in the dataset, so a prefix would cover few episodes)."""
    size = len(loader.dataset)
    indices = sorted({int(i) for i in np.linspace(0, size - 1, min(n_samples, size))})
    return DataLoader(
        Subset(loader.dataset, indices), batch_size=batch_size, shuffle=False, num_workers=num_workers,
        collate_fn=loader.collate_fn,
    )


@torch.no_grad()
def measure_ratio(model, loader: DataLoader, horizon: int, device: torch.device) -> Dict[str, Any]:
    """r = Var(Z_V differences) / Var(Z_K differences) over the windows of ``loader`` (windows of
    ``model.history + horizon`` frames).

    Pairs (per window; the start state is the one extracted from the first ``history`` frames, the end is
    ``horizon`` model steps later, the gap between start and goal of the planner):

    * ``extracted`` (primary, sets the alpha grid): start tokens vs the tokens extracted from the frames
      ending ``horizon`` steps later. Z_K of both comes from real frame differences.
    * ``predicted`` (reported only): start tokens, with the Z_K a single start frame gives (as the planner
      has it), vs the tokens predicted by rolling out the true actions ``horizon`` steps.
    """
    model.eval()
    chunks: Dict[str, List[torch.Tensor]] = {k: [] for k in ("k0", "v0", "k_ext", "v_ext", "k0s", "k_pred", "v_pred")}
    for batch in loader:
        obs, actions = batch["obs"].to(device), batch["actions"].to(device)
        proprio = batch.get("proprio")  # dropped by a model without proprio
        proprio = None if proprio is None else proprio.to(device)
        real = model.rollout_with_targets(obs, actions, horizon, static_init=False, proprio=proprio)
        static = model.rollout_with_targets(obs, actions, horizon, static_init=True, proprio=proprio)
        if real["z_k_tgt"].shape[1] != horizon or static["z_k_pred"].shape[1] != horizon:
            raise ValueError(f"windows too short for horizon {horizon}: {tuple(real['z_k_tgt'].shape)}")
        for key, tensor in (
            ("k0", real["z_k_init"]), ("v0", real["z_v_init"]), ("k_ext", real["z_k_tgt"][:, horizon - 1]),
            ("v_ext", real["z_v_tgt"][:, horizon - 1]), ("k0s", static["z_k_init"]),
            ("k_pred", static["z_k_pred"][:, horizon - 1]), ("v_pred", static["z_v_pred"][:, horizon - 1]),
        ):
            chunks[key].append(tensor.float().cpu())
    c = {key: torch.cat(value, dim=0) for key, value in chunks.items()}
    return {
        "num_windows": int(c["k0"].shape[0]),
        "horizon": horizon,
        "extracted": difference_stats(c["k0"], c["v0"], c["k_ext"], c["v_ext"]),
        "predicted": difference_stats(c["k0s"], c["v0"], c["k_pred"], c["v_pred"]),
    }


# ---------------------------------------------------------------------------------------------- selection, verdict


def select_alpha(table: Sequence[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
    """The row with alpha > 0 and the highest ``success``; ties go to the smaller alpha."""
    candidates = [row for row in table if row["alpha"] > 0]
    if not candidates:
        return None
    return min(candidates, key=lambda row: (-row["success"], row["alpha"]))


def judge_sweep(criterion: Dict[str, Any], seeds: List[int], per_seed: Dict[int, Dict[str, Any]], smoke: bool) -> Dict[str, Any]:
    """H025-P. ``per_seed[seed]`` has ``test`` (episodes success list, ``alpha``) and ``reference`` (list)."""
    margin = float(criterion["margin"])
    out: Dict[str, Any] = {
        "hypothesis": "H025-P", "metric": criterion["metric"], "rule": criterion["rule"], "margin": margin,
        "status": NOT_EVALUABLE, "seeds": {},
    }
    if criterion["rule"] != "gain":
        raise ValueError("only the 'gain' rule is implemented")
    for seed in seeds:
        info = per_seed.get(seed) or {}
        test, ref = info.get("test_success"), info.get("reference_success")
        if test is None or ref is None:
            out["reason"] = f"seed {seed}: " + (info.get("missing") or "missing test or reference result")
            return out
        if len(test) != len(ref) or len(test) == 0:
            out["reason"] = f"seed {seed}: pair count mismatch (test {len(test)}, alpha 0 reference {len(ref)})"
            return out
        value, reference = float(np.mean(test)), float(np.mean(ref))
        out["seeds"][str(seed)] = {
            "selected_alpha": info.get("selected_alpha"), "test_success": value, "alpha0_success": reference,
            "gain": value - reference, "passed": value - reference >= margin - TOLERANCE, "num_pairs": len(test),
        }
    if smoke:
        out["reason"] = "smoke run"
        return out
    out["status"] = MET if all(e["passed"] for e in out["seeds"].values()) else NOT_MET
    return out


def pairs_overlap(search_file: Path, test_file: Path) -> Dict[str, Any]:
    """How many search pairs coincide with test pairs (identical start state / goal state rows)."""
    def load(path):
        with open(path, "rb") as handle:
            data = pickle.load(handle)
        return np.asarray(data["state_0"]), np.asarray(data["state_g"])

    s0, sg = load(search_file)
    t0, tg = load(test_file)
    same_start = [[bool(np.array_equal(a, b)) for b in t0] for a in s0]
    same_goal = [[bool(np.array_equal(a, b)) for b in tg] for a in sg]
    both = sum(any(s and g for s, g in zip(sr, gr)) for sr, gr in zip(same_start, same_goal))
    return {
        "num_search_pairs": int(len(s0)), "num_test_pairs": int(len(t0)),
        "search_pairs_identical_to_a_test_pair": int(both),
        "search_pairs_with_a_test_start_state": int(sum(any(r) for r in same_start)),
        "search_pairs_with_a_test_goal_state": int(sum(any(r) for r in same_goal)),
    }


# ---------------------------------------------------------------------------------------------- paths, config


def sweep_cfg(cfg: Dict[str, Any]) -> Dict[str, Any]:
    return cfg["sweep"]


def dataset_name(cfg: Dict[str, Any]) -> str:
    return sweep_cfg(cfg)["reference"]["dataset"]


def reference_dir(cfg: Dict[str, Any]) -> Path:
    return REPO_ROOT / sweep_cfg(cfg)["reference"]["dir"] / dataset_name(cfg)


def seed_dir(cfg: Dict[str, Any], seed: int) -> Path:
    return Path(cfg["output_dir"]) / dataset_name(cfg) / f"s{seed}"


def search_pairs_file(cfg: Dict[str, Any]) -> Path:
    return Path(cfg["output_dir"]) / dataset_name(cfg) / "search_pairs.pkl"


def test_pairs_file(cfg: Dict[str, Any]) -> Path:
    return reference_dir(cfg) / "plan_pairs.pkl"


def stage_file(cfg: Dict[str, Any], unit: Unit) -> Path:
    stage, seed, k = unit
    name = {"ratio": "ratio.json", "search": f"search_a{k}.json", "test": "test.json"}[stage]
    return seed_dir(cfg, seed) / name


def select_file(cfg: Dict[str, Any], seed: int) -> Path:
    return seed_dir(cfg, seed) / "select.json"


def checkpoint_file(cfg: Dict[str, Any], seed: int) -> Path:
    return reference_dir(cfg) / f"s{seed}" / "train" / "best.pt"


def spec_with(cfg: Dict[str, Any], alpha: float, seed: int, n_evals: int) -> Dict[str, Any]:
    """The dataset spec of the config with the planning seed, pair count and alpha of this run."""
    override = {"plan": {
        "overrides": {"seed": seed, "n_evals": n_evals},
        "lehami_overrides": {"objective": {"alpha": float(alpha)}},
    }}
    return deep_merge(cfg["datasets"][dataset_name(cfg)], override)


def make_bench(spec: Dict[str, Any], seed: int, thread0_dir: str):
    if spec.get("type") == "synthetic_stub":
        return StubSweepBenchmark(spec, seed)
    return make_benchmark(spec, seed, thread0_dir)


def alphas(cfg: Dict[str, Any], r: float) -> List[float]:
    return [float(m) * r for m in sweep_cfg(cfg)["alpha_multipliers"]]


def read_pair_count(path: Path) -> int:
    with open(path, "rb") as handle:
        return len(np.asarray(pickle.load(handle)["state_0"]))


# ---------------------------------------------------------------------------------------------- stages (one process each)


def _plan(cfg, seed: int, spec: Dict[str, Any], out_dir: Path, pairs_file: Path, device) -> Dict[str, Any]:
    bench = make_bench(spec, seed, cfg["thread0_dir"])
    set_seed(seed)
    model = bench.load_model(checkpoint_file(cfg, seed), device)
    exp._fresh_dir(out_dir)
    return bench.plan(model, out_dir, device, pairs_file)


def stage_ratio(cfg, seed: int, k: Optional[int], device) -> Dict[str, Any]:
    ratio_cfg = sweep_cfg(cfg)["ratio"]
    bench = make_bench(cfg["datasets"][dataset_name(cfg)], seed, cfg["thread0_dir"])
    set_seed(seed)
    model = bench.load_model(checkpoint_file(cfg, seed), device)
    loader = bench.eval_loader(model.history + ratio_cfg["horizon"], ratio_cfg["batch_size"], ratio_cfg.get("num_workers", 0))
    loader = strided_subset_loader(loader, ratio_cfg["n_samples"], ratio_cfg["batch_size"], ratio_cfg.get("num_workers", 0))
    result = measure_ratio(model, loader, ratio_cfg["horizon"], device)
    r = result["extracted"]["r"]
    if not np.isfinite(r) or r <= 0:
        raise ValueError(f"r is {r}; cannot build the alpha grid")
    return dict(result, r=r, primary="extracted", split=bench.eval_split, checkpoint=str(checkpoint_file(cfg, seed)))


def stage_search(cfg, seed: int, k: int, device) -> Dict[str, Any]:
    r = json.loads(stage_file(cfg, ("ratio", seed, None)).read_text())["r"]
    multiplier = float(sweep_cfg(cfg)["alpha_multipliers"][k])
    alpha = multiplier * r
    search = sweep_cfg(cfg)["search"]
    pairs = search_pairs_file(cfg)
    spec = spec_with(cfg, alpha, search["seed"], search["n_evals"])
    result = _plan(cfg, seed, spec, seed_dir(cfg, seed) / f"search_a{k}", pairs, device)
    success = [float(x) for x in result["episodes"]["success"]]
    return dict(result, k=k, alpha=alpha, alpha_multiplier=multiplier, r=r, success=float(np.mean(success)),
                num_pairs=len(success), pairs_file=str(pairs))


def stage_test(cfg, seed: int, k: Optional[int], device) -> Dict[str, Any]:
    chosen = json.loads(select_file(cfg, seed).read_text())["selected"]
    pairs = test_pairs_file(cfg)
    if not pairs.is_file():
        raise FileNotFoundError(f"024's evaluation pairs not found: {pairs} (they are never sampled here)")
    n_evals = int(cfg["datasets"][dataset_name(cfg)]["plan"]["overrides"]["n_evals"])
    n_file = read_pair_count(pairs)
    if n_file != n_evals:
        raise ValueError(f"{pairs} has {n_file} pairs but the config plans {n_evals}")
    spec = spec_with(cfg, chosen["alpha"], cfg["datasets"][dataset_name(cfg)]["plan"]["overrides"]["seed"], n_evals)
    result = _plan(cfg, seed, spec, seed_dir(cfg, seed) / "test", pairs, device)
    success = [float(x) for x in result["episodes"]["success"]]
    return dict(result, alpha=chosen["alpha"], alpha_multiplier=chosen["alpha_multiplier"], selected_k=chosen["k"],
                success=float(np.mean(success)), num_pairs=len(success), pairs_file=str(pairs))


STAGE_FUNCTIONS = {"ratio": stage_ratio, "search": stage_search, "test": stage_test}


def run_unit(cfg: Dict[str, Any], unit_args: List[str]) -> int:
    stage, seed_text, k_text = unit_args
    seed = int(seed_text)
    k = None if k_text == "-" else int(k_text)
    device = resolve_device(cfg.get("device", "auto"))
    start = time.time()
    result = STAGE_FUNCTIONS[stage](cfg, seed, k, device)
    result.update(stage_seconds=time.time() - start, device=str(device),
                  gpu=torch.cuda.get_device_name(device) if device.type == "cuda" else None)
    result["non_finite_keys"] = find_non_finite(result)
    exp.write_json(stage_file(cfg, (stage, seed, k)), result)
    return 0


# ---------------------------------------------------------------------------------------------- runner


def unit_list(cfg: Dict[str, Any], stages: Sequence[str]) -> List[Unit]:
    n = len(sweep_cfg(cfg)["alpha_multipliers"])
    units: List[Unit] = []
    for seed in cfg["seeds"]:
        if "ratio" in stages:
            units.append(("ratio", seed, None))
        if "search" in stages:
            units += [("search", seed, k) for k in range(n)]
    if "test" in stages:
        units += [("test", seed, None) for seed in cfg["seeds"]]
    return units


def missing_prerequisite(cfg: Dict[str, Any], unit: Unit) -> Optional[str]:
    stage, seed, k = unit
    if stage in ("ratio", "search") and not checkpoint_file(cfg, seed).is_file():
        return f"checkpoint {checkpoint_file(cfg, seed)} is missing"
    if stage == "search":
        if not stage_file(cfg, ("ratio", seed, None)).is_file():
            return "ratio is not done"
        first = unit[1] == cfg["seeds"][0] and k == 0
        if not first and not search_pairs_file(cfg).is_file():
            return "no search pairs yet: the first search unit (first seed, first alpha) has to sample them"
    if stage == "test":
        if not checkpoint_file(cfg, seed).is_file():
            return f"checkpoint {checkpoint_file(cfg, seed)} is missing"
        if not select_file(cfg, seed).is_file():
            return "no selected alpha (search incomplete)"
        if not test_pairs_file(cfg).is_file():
            return f"evaluation pairs {test_pairs_file(cfg)} are missing"
    return None


def write_selection(cfg: Dict[str, Any], seed: int) -> Optional[str]:
    """Reads the search results of ``seed`` and writes ``select.json``; returns an error text or None."""
    n = len(sweep_cfg(cfg)["alpha_multipliers"])
    rows = []
    for k in range(n):
        path = stage_file(cfg, ("search", seed, k))
        if not path.is_file():
            return f"search unit {k} of seed {seed} is missing"
        data = json.loads(path.read_text())
        rows.append({"k": k, "alpha_multiplier": data["alpha_multiplier"], "alpha": data["alpha"],
                     "success": data["success"], "num_pairs": data["num_pairs"]})
    chosen = select_alpha(rows)
    if chosen is None:
        return "no alpha > 0 in the grid"
    exp.write_json(select_file(cfg, seed), {"table": rows, "selected": chosen,
                                           "rule": "highest search success among alpha > 0; ties to the smaller alpha"})
    return None


def reference_plan(cfg: Dict[str, Any], seed: int) -> Tuple[Optional[List[float]], Optional[str]]:
    path = reference_dir(cfg) / f"s{seed}" / "plan.json"
    if not path.is_file():
        return None, f"024 plan.json of seed {seed} is missing ({path})"
    try:
        data = json.loads(path.read_text())
        return [float(x) for x in data["episodes"]["success"]], None
    except (KeyError, TypeError, ValueError) as error:
        return None, f"024 plan.json of seed {seed} is unusable: {error!r}"


def collect(cfg: Dict[str, Any], out_dir: Path, errors: Dict[Unit, Dict[str, Any]], smoke: bool) -> Dict[str, Any]:
    """Everything found on disk, per seed, plus the verdict."""
    multipliers = sweep_cfg(cfg)["alpha_multipliers"]
    per_seed_results: Dict[str, Any] = {}
    judge_input: Dict[int, Dict[str, Any]] = {}
    for seed in cfg["seeds"]:
        node: Dict[str, Any] = {}
        ratio_path = stage_file(cfg, ("ratio", seed, None))
        if ("ratio", seed, None) in errors:
            node["ratio"] = errors[("ratio", seed, None)]
        elif ratio_path.is_file():
            node["ratio"] = json.loads(ratio_path.read_text())
        table = []
        for k in range(len(multipliers)):
            unit = ("search", seed, k)
            path = stage_file(cfg, unit)
            if unit in errors:
                table.append({"k": k, "alpha_multiplier": multipliers[k], **errors[unit]})
            elif path.is_file():
                data = json.loads(path.read_text())
                entry = {key: data[key] for key in ("k", "alpha_multiplier", "alpha", "success", "num_pairs", "stage_seconds")}
                entry.update(_planning_timing_summary(data))
                table.append(entry)
        node["search"] = table
        if select_file(cfg, seed).is_file():
            node["selected"] = json.loads(select_file(cfg, seed).read_text())["selected"]
        test_path = stage_file(cfg, ("test", seed, None))
        test_data = None
        if ("test", seed, None) in errors:
            node["test"] = errors[("test", seed, None)]
        elif test_path.is_file():
            test_data = json.loads(test_path.read_text())
            node["test"] = {key: test_data[key] for key in ("alpha", "alpha_multiplier", "success", "num_pairs", "stage_seconds")}
            node["test"].update(_planning_timing_summary(test_data))
        ref, ref_error = reference_plan(cfg, seed)
        node["alpha0_reference"] = (
            {"success": float(np.mean(ref)), "num_pairs": len(ref), "source": str(reference_dir(cfg) / f"s{seed}" / "plan.json")}
            if ref is not None else {"error": ref_error})
        per_seed_results[str(seed)] = node
        info: Dict[str, Any] = {"reference_success": ref, "selected_alpha": (node.get("selected") or {}).get("alpha")}
        if test_data is not None:
            info["test_success"] = [float(x) for x in test_data["episodes"]["success"]]
        info["missing"] = ref_error if ref is None else (None if test_data is not None else "test stage has no result")
        judge_input[seed] = info
    out: Dict[str, Any] = {"seeds": per_seed_results}
    if search_pairs_file(cfg).is_file() and test_pairs_file(cfg).is_file():
        out["pairs_overlap"] = pairs_overlap(search_pairs_file(cfg), test_pairs_file(cfg))
    out["verdict"] = {dataset_name(cfg): judge_sweep(cfg["criteria"][dataset_name(cfg)], cfg["seeds"], judge_input, smoke)}
    return out


def _planning_timing_summary(data: Dict[str, Any]) -> Dict[str, Any]:
    """Keep new timing in results.json, while accepting older stage files without it."""
    episodes = data.get("episodes") or {}
    keys = ("planning_amortized_ms", "planning_call_count", "planning_completed_slot_call_count")
    timing_episodes = {key: episodes[key] for key in keys if key in episodes}
    out: Dict[str, Any] = {}
    if timing_episodes:
        out["episodes"] = timing_episodes
    if "planning_timing" in data:
        out["planning_timing"] = data["planning_timing"]
    if "mean_planning_amortized_ms" in (data.get("metrics") or {}):
        out["mean_planning_amortized_ms"] = data["metrics"]["mean_planning_amortized_ms"]
    return out


def reference_provenance(cfg: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    path = REPO_ROOT / sweep_cfg(cfg)["reference"]["dir"] / "results.json"
    try:
        data = json.loads(path.read_text())
        prov = data.get("provenance") or {}
        return {"results_json": str(path), "git": prov.get("git"), "thread0_git": prov.get("thread0_git"),
                "smoke": prov.get("smoke"), "failed_stages": data.get("failed_stages")}
    except (OSError, ValueError):
        return None


def check_problems(cfg: Dict[str, Any]) -> List[str]:
    name = dataset_name(cfg)
    bench = make_bench(cfg["datasets"][name], cfg["seeds"][0], cfg["thread0_dir"])
    problems = [f"{name}: {p}" for p in bench.check(["plan", "evaluate"])]
    for seed in cfg["seeds"]:
        if not checkpoint_file(cfg, seed).is_file():
            problems.append(f"024 checkpoint missing: {checkpoint_file(cfg, seed)}")
    if not test_pairs_file(cfg).is_file():
        problems.append(f"024 evaluation pairs missing: {test_pairs_file(cfg)}")
    goal_h = cfg["datasets"][name].get("plan", {}).get("overrides", {}).get("goal_H")
    if goal_h is not None and goal_h != sweep_cfg(cfg)["ratio"]["horizon"]:
        problems.append(f"ratio.horizon {sweep_cfg(cfg)['ratio']['horizon']} differs from goal_H {goal_h}")
    return problems


def parse_args(argv=None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", type=str, required=True)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--stages", type=str, nargs="+", default=None, choices=STAGES)
    parser.add_argument("--force", action="store_true", help="redo the selected stages (and what depends on them)")
    parser.add_argument("--no_upload", action="store_true")
    parser.add_argument("--unit", type=str, nargs=3, default=None, metavar=("STAGE", "SEED", "ALPHA_INDEX_OR_-"))
    return parser.parse_args(argv)


def _force(cfg: Dict[str, Any], stages: Sequence[str]) -> None:
    n = len(sweep_cfg(cfg)["alpha_multipliers"])
    for seed in cfg["seeds"]:
        doomed: List[Path] = []
        if "ratio" in stages:
            doomed += [stage_file(cfg, ("ratio", seed, None))]
        if "ratio" in stages or "search" in stages:
            doomed += [stage_file(cfg, ("search", seed, k)) for k in range(n)] + [select_file(cfg, seed)]
        if "ratio" in stages or "search" in stages or "test" in stages:
            doomed += [stage_file(cfg, ("test", seed, None))]
        for path in doomed:
            path.unlink(missing_ok=True)


def main(argv=None) -> int:
    args = parse_args(argv)
    config_path = Path(args.config).resolve()
    cfg, _ = exp.load_config(config_path, args.smoke)
    if args.unit:
        return run_unit(cfg, args.unit)

    stages = [s for s in STAGES if s in (args.stages or STAGES)]
    drive = {} if args.no_upload else (cfg.get("drive") or {})
    problems = check_problems(cfg) + exp.check_upload(drive)
    for problem in problems:
        log(f"PROBLEM {problem}")
    if problems:
        return 2
    if args.check:
        log(f"check passed: seeds {cfg['seeds']}, stages {stages}, 024 outputs {reference_dir(cfg)}, upload to {drive.get('remote')}")
        return 0
    if not args.smoke and not cfg.get("approved"):
        log("not started: set 'approved: true' in the config once the full run is approved, or use --smoke")
        return 2

    out_dir = Path(cfg["output_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "config.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False, allow_unicode=True))
    if args.force:
        _force(cfg, stages)
    results: Dict[str, Any] = {
        "name": cfg["name"], "seeds": cfg["seeds"], "provenance": exp.provenance(cfg, config_path, args.smoke),
        "reference_024": reference_provenance(cfg), "alpha_multipliers": sweep_cfg(cfg)["alpha_multipliers"],
        "ratio_definition": sweep_cfg(cfg)["ratio"], "search": sweep_cfg(cfg)["search"],
    }
    errors: Dict[Unit, Dict[str, Any]] = {}

    def save() -> None:
        results.update(collect(cfg, out_dir, errors, args.smoke))
        results["failed_stages"] = [f"{s}/{seed}/{'-' if k is None else k}" for s, seed, k in errors]
        exp.write_json(out_dir / "results.json", results)
        if "pairs_overlap" in results:
            exp.write_json(out_dir / dataset_name(cfg) / "pairs_overlap.json", results["pairs_overlap"])

    log(f"{cfg['name']}: seeds {cfg['seeds']}, stages {stages}, output {out_dir}")
    phases: List[List[Unit]] = [
        [u for u in unit_list(cfg, stages) if u[0] != "test"],
        [u for u in unit_list(cfg, stages) if u[0] == "test"],
    ]
    for phase, units in enumerate(phases):
        if phase == 1:  # selection happens between the searches and the tests
            for seed in cfg["seeds"]:
                if "test" in stages and not select_file(cfg, seed).is_file():
                    error = write_selection(cfg, seed)
                    if error:
                        errors[("test", seed, None)] = {"error": f"not run: {error}"}
                        log(f"select/{seed}: NOT DONE ({error})")
        for unit in units:
            stage, seed, k = unit
            label = f"{stage}/{seed}/{'-' if k is None else k}"
            if stage_file(cfg, unit).is_file():
                log(f"{label}: already done, skipped")
                continue
            if unit in errors:
                continue
            missing = missing_prerequisite(cfg, unit)
            if missing:
                errors[unit] = {"error": f"not run: {missing}"}
                log(f"{label}: NOT RUN ({missing})")
            else:
                log(f"{label}: started")
                command = [sys.executable, "-u", "-m", "lehami.alpha_sweep", "--config", str(config_path), "--unit",
                           stage, str(seed), "-" if k is None else str(k)] + (["--smoke"] if args.smoke else [])
                log_path = out_dir / "logs" / f"{dataset_name(cfg)}_s{seed}_{stage}{'' if k is None else f'_a{k}'}.log"
                start = time.time()
                code, tail = exp.run_in_subprocess(command, log_path)
                if code == 0 and stage_file(cfg, unit).is_file():
                    log(f"{label}: done in {time.time() - start:.0f} s")
                else:
                    errors[unit] = {"error": f"exit code {code}", "log": str(log_path), "log_tail": tail}
                    log(f"{label}: FAILED (exit code {code}, log {log_path})")
            save()

    results["provenance"]["finished_at"] = exp.datetime.datetime.now().isoformat(timespec="seconds")
    save()
    log(f"results: {out_dir / 'results.json'}")
    for name, verdict in results["verdict"].items():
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


# ---------------------------------------------------------------------------------------------- selftest stub


class StubSweepBenchmark(SyntheticBenchmark):
    """Selftest only (``type: synthetic_stub``): synthetic features for training / ratio, and a fake ``plan``
    that samples / reads a pair file like ``Thread0Benchmark.plan`` and returns a success list that depends
    on alpha. It never touches thread0."""

    def check(self, stages) -> List[str]:
        return []

    def plan(self, model, out_dir: Path, device, pairs_file: Path) -> Dict[str, Any]:
        spec = self.spec["plan"]
        n, seed = int(spec["overrides"]["n_evals"]), int(spec["overrides"]["seed"])
        alpha = float(spec["lehami_overrides"]["objective"]["alpha"])
        out_dir.mkdir(parents=True, exist_ok=True)
        if pairs_file.is_file():
            if read_pair_count(pairs_file) != n:
                raise ValueError("pair count differs from n_evals")
            how = "reused"
        else:
            rng = np.random.RandomState(seed)
            pairs_file.parent.mkdir(parents=True, exist_ok=True)
            with open(pairs_file, "wb") as handle:
                pickle.dump({"state_0": rng.randint(0, 6, size=(n, 2)).astype(float),
                             "state_g": rng.randint(0, 6, size=(n, 2)).astype(float)}, handle)
            how = "sampled"
        rng = np.random.RandomState(int(1000 * alpha) % 997 + self.seed)
        p = min(0.9, 0.15 + 0.08 * np.log10(1.0 + alpha) + 0.02 * self.seed)
        success = (rng.random_sample(n) < p).astype(float).tolist()
        return {"metrics": {"success_rate": float(np.mean(success))}, "episodes": {"success": success},
                "start": {"episodes": {"success": [0.0] * n}}, "protocol": {"alpha": alpha}, "pairs": how}


if __name__ == "__main__":
    sys.exit(main())
