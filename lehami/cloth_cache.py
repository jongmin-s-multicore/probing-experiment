"""Build / check / verify the cloth-sim frame cache of experiment 026.

    python -m lehami.cloth_cache --config experiments/026_lehami_cloth_size/config.yaml [--workers N]
    python -m lehami.cloth_cache --config ... --dry-run     # the episode lists and counts only
    python -m lehami.cloth_cache --config ... --verify 20   # re-decode 20 cached episodes, compare with torchvision's path

Needs decord (pod environment). The cache is resumable: finished episode files are skipped.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import torch

from . import cloth_data as cd
from . import frame_cache as fc
from .benchmarks import expand_env
from .experiment import load_config


def plan_from_config(cfg) -> cd.Plan:
    data = expand_env(cfg["data"])
    return cd.Plan(data)


def verify(plan: cd.Plan, cache_dir: str, image_size: int, k: int, seed: int) -> int:
    """Max |cache - reference| over k random cached episodes; the reference is thread0's transform pipeline
    (torchvision Resize on the float frame) when torchvision is importable, else the same F.interpolate path (then only
    the container round trip is checked)."""
    rng = np.random.RandomState(seed)
    frames = cd.Frames(cache_dir)
    pairs = [(s, n) for s, ns in plan.needed().items() for n in ns]
    worst, bad = 0, 0
    for i in rng.choice(len(pairs), size=min(k, len(pairs)), replace=False):
        split, number = pairs[i]
        video = plan.root / split / f"episode_{number:05d}.mp4"
        cached = frames.read(split, number, range(cd.SEQ_FRAMES))
        try:
            from decord import VideoReader
            from torchvision import transforms

            arr = VideoReader(str(video), num_threads=1).get_batch(range(cd.SEQ_FRAMES)).asnumpy()
            x = torch.from_numpy(arr).permute(0, 3, 1, 2).float() / 255.0
            ref = (transforms.Resize(image_size)(x).clamp(0, 1) * 255.0).round().to(torch.uint8).permute(0, 2, 3, 1).numpy()
        except ImportError:
            ref = cd.decode_resize(str(video), image_size)
        diff = int(np.abs(cached.astype(int) - ref.astype(int)).max())
        worst = max(worst, diff)
        bad += diff > 0
        cd.log(f"verify {split} episode {number}: max |cache - reference| = {diff} (uint8 levels)")
    cd.log(f"VERIFY worst {worst}, episodes with a difference {bad}")
    return 0 if worst <= 1 else 1


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", required=True)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--verify", type=int, default=None)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args(argv)
    cfg, _ = load_config(args.config, args.smoke)
    plan = plan_from_config(cfg)
    fcfg = expand_env(cfg["data"]["frame_cache"])
    image_size = cfg["data"]["image_size"]
    need = plan.needed()
    cd.log("needed episodes: " + ", ".join(f"{s} {len(n)}" for s, n in need.items()))
    if args.dry_run:
        return 0
    if args.verify is not None:
        problems = cd.cache_problems(plan, fcfg["dir"], image_size)
        if problems:
            for p in problems:
                cd.log("PROBLEM " + p)
            return 2
        return verify(plan, fcfg["dir"], image_size, args.verify, args.seed)
    report = cd.build_cache(plan, fcfg["dir"], image_size, args.workers or min(fc.cpu_quota(), 8))
    return 0 if all(r["complete"] for r in report.values()) else 1


if __name__ == "__main__":
    sys.exit(main())
