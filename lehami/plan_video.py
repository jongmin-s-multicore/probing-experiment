"""Qualitative replay of a finished 024 / 025 PushT planning run, with simulator videos.

Re-runs one stored planning configuration exactly as its stage did (same config, model, planning seed, all
pairs of the pair file, so the CEM random stream is the same) and records the simulator frames of the last
MPC evaluation (the whole executed trajectory from the start state). Writes one mp4 per pair for the first
``--n_video`` pairs: executed frames on the left, the goal image on the right. Nothing of 024 / 025 is
changed: output goes to a separate directory, and ``replay.json`` compares every pair's success with the
stored result of the original stage (``match``) so a non-reproducing replay is visible.

    python -m lehami.plan_video --mode trained   --seed 0     # 024, LeHami alpha 0, training seed 0
    python -m lehami.plan_video --mode untrained              # 024, untrained LeHami
    python -m lehami.plan_video --mode alpha     --seed 0     # 025, the alpha selected for seed 0

Modes and their stored references:
  trained   experiments/024_lehami_pusht_rope/config.yaml, s<seed>/train/best.pt, reference s<seed>/plan.json
  untrained the same config, stage_untrained's model (seed cfg.seeds[0]), reference untrained.json
  alpha     experiments/025_lehami_alpha_sweep/config.yaml, select.json's alpha, reference s<seed>/test.json
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict

import numpy as np

from . import experiment as exp
from .benchmarks import make_benchmark

REPO_ROOT = Path(__file__).resolve().parent.parent
CFG024 = REPO_ROOT / "experiments/024_lehami_pusht_rope/config.yaml"
CFG025 = REPO_ROOT / "experiments/025_lehami_alpha_sweep/config.yaml"


class Capture:
    """Wraps thread0's PlanEvaluator.eval_actions and keeps what its last call saw."""

    def __init__(self):
        self.last: Dict[str, Any] = {}

    def __enter__(self):
        from planning.evaluator import PlanEvaluator

        self.cls = PlanEvaluator
        self.original = PlanEvaluator.eval_actions
        capture = self

        def eval_actions(evaluator, actions, action_len=None, *args, **kwargs):
            out = capture.original(evaluator, actions, action_len, *args, **kwargs)
            logs, successes, e_obses, e_states = out
            capture.last = {
                "visual": np.asarray(e_obses["visual"]),
                "goal": np.asarray(evaluator.obs_g["visual"]),
                "success": np.asarray(successes).astype(bool),
                "action_len": None if action_len is None else np.asarray(action_len, dtype=float),
                "frameskip": int(evaluator.frameskip),
            }
            return out

        PlanEvaluator.eval_actions = eval_actions
        return self

    def __exit__(self, *exc):
        self.cls.eval_actions = self.original
        return False


def _to_uint8(frame: np.ndarray) -> np.ndarray:
    frame = np.asarray(frame)
    if frame.ndim == 3 and frame.shape[0] in (1, 3) and frame.shape[-1] not in (1, 3):
        frame = np.transpose(frame, (1, 2, 0))
    if frame.dtype != np.uint8:
        scale = 255.0 if frame.max() <= 1.0 + 1e-6 else 1.0
        frame = np.clip(frame * scale, 0, 255).astype(np.uint8)
    return frame


def write_videos(cap: Dict[str, Any], out_dir: Path, tag: str, n_video: int, fps: int) -> list:
    import imageio

    files = []
    visual, goal, success = cap["visual"], cap["goal"], cap["success"]
    for i in range(min(n_video, visual.shape[0])):
        frames = visual[i]
        length = frames.shape[0]
        if cap["action_len"] is not None and np.isfinite(cap["action_len"][i]):
            length = min(length, int(cap["action_len"][i]) * cap["frameskip"] + 1)
        g = _to_uint8(goal[i][-1] if goal[i].ndim == 4 else goal[i])
        name = out_dir / f"{tag}_pair{i:02d}_{'success' if success[i] else 'fail'}.mp4"
        with imageio.get_writer(name, fps=fps, macro_block_size=1) as writer:
            for t in range(length):
                f = _to_uint8(frames[t])
                if f.shape[:2] != g.shape[:2]:
                    import cv2

                    f = cv2.resize(f, (g.shape[1], g.shape[0]))
                sep = np.full((g.shape[0], 4, 3), 255, np.uint8)
                writer.append_data(np.concatenate([f, sep, g], axis=1))
        files.append(str(name))
    return files


def run(mode: str, seed: int, n_video: int, fps: int, out_root: Path) -> Dict[str, Any]:
    import torch

    if mode in ("trained", "untrained"):
        cfg, _ = exp.load_config(CFG024, smoke=False)
        name = "pusht"
        dataset_dir = Path(cfg["output_dir"]) / name
        pairs = dataset_dir / "plan_pairs.pkl"
        if mode == "trained":
            model_seed = seed
            bench = make_benchmark(cfg["datasets"][name], model_seed, cfg["thread0_dir"])
            device = exp.resolve_device(cfg.get("device", "auto"))
            exp.set_seed(model_seed)
            model = bench.load_model(dataset_dir / f"s{seed}" / "train" / "best.pt", device)
            reference = dataset_dir / f"s{seed}" / "plan.json"
            tag = f"024_lehami_s{seed}_alpha0"
        else:
            model_seed = cfg["seeds"][0]
            bench = make_benchmark(cfg["datasets"][name], model_seed, cfg["thread0_dir"])
            device = exp.resolve_device(cfg.get("device", "auto"))
            exp.set_seed(model_seed)
            settings = exp.settings_for(cfg, name, {})
            model = bench.build_model(exp.model_settings(settings)).to(device).eval()
            reference = dataset_dir / "untrained.json"
            tag = "024_untrained"
        extra: Dict[str, Any] = {}
    elif mode == "alpha":
        from . import alpha_sweep as sw

        cfg, _ = exp.load_config(CFG025, smoke=False)
        chosen = json.loads(sw.select_file(cfg, seed).read_text())["selected"]
        plan_over = cfg["datasets"][sw.dataset_name(cfg)]["plan"]["overrides"]
        spec = sw.spec_with(cfg, chosen["alpha"], plan_over["seed"], int(plan_over["n_evals"]))
        bench = sw.make_bench(spec, seed, cfg["thread0_dir"])
        device = exp.resolve_device(cfg.get("device", "auto"))
        exp.set_seed(seed)
        model = bench.load_model(sw.checkpoint_file(cfg, seed), device)
        pairs = sw.test_pairs_file(cfg)
        reference = sw.stage_file(cfg, ("test", seed, None))
        tag = f"025_lehami_s{seed}_alpha{chosen['alpha_multiplier']}r"
        extra = {"alpha": chosen["alpha"], "alpha_multiplier": chosen["alpha_multiplier"]}
    else:
        raise ValueError(mode)

    out_dir = out_root / tag
    exp._fresh_dir(out_dir)
    out_dir.mkdir(parents=True)
    from .benchmarks import use_thread0

    use_thread0(Path(cfg["thread0_dir"]))  # planning.evaluator is thread0's
    start = time.time()
    with Capture() as cap:
        result = bench.plan(model, out_dir / "plan", device, pairs)
    videos = write_videos(cap.last, out_dir, tag, n_video, fps)
    replay = [bool(x) for x in result["episodes"]["success"]]
    stored = [bool(x) for x in json.loads(Path(reference).read_text())["episodes"]["success"]]
    summary = dict(
        tag=tag, mode=mode, seed=seed, reference=str(reference), pairs=str(pairs), **extra,
        replay_success_rate=float(np.mean(replay)), stored_success_rate=float(np.mean(stored)),
        match=[a == b for a, b in zip(replay, stored)], all_match=replay == stored,
        replay_success=replay, stored_success=stored, videos=[Path(v).name for v in videos],
        seconds=time.time() - start, gpu=torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
    )
    (out_dir / "replay.json").write_text(json.dumps(summary, indent=1))
    print(f"[plan_video] {tag}: replay {summary['replay_success_rate']:.2f} stored {summary['stored_success_rate']:.2f} "
          f"all_match {summary['all_match']} videos {len(videos)} ({summary['seconds']:.0f} s)", flush=True)
    return summary


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--mode", choices=["trained", "untrained", "alpha"], required=True)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--n_video", type=int, default=10)
    p.add_argument("--fps", type=int, default=10)
    p.add_argument("--out", default=str(REPO_ROOT / "experiments/024_lehami_pusht_rope/outputs_qualitative"))
    a = p.parse_args(argv)
    run(a.mode, a.seed, a.n_video, a.fps, Path(a.out))
    return 0


if __name__ == "__main__":
    sys.exit(main())
