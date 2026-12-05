"""Evaluate a LeHami world model checkpoint: rollout error, collapse and latent MPC.

    python -m lehami.evaluate --checkpoint outputs/lehami_synth/best.pt --synthetic
    python -m lehami.evaluate --checkpoint outputs/lehami/best.pt --data_path features.pt --horizons 1 2 4 8
    python -m lehami.evaluate --smoke_test

Without ``--synthetic`` / ``--data_path`` the data source stored in the checkpoint is used.
The report is written to ``eval_report.json`` next to the checkpoint unless
``--save_report PATH`` says otherwise.
"""

from __future__ import annotations

import argparse
import json
import math
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any, Dict, List, Optional

import torch
from torch.utils.data import DataLoader

from .datasets import SyntheticPhysicsDataset, build_dataset, collate_trajectories
from .eval_metrics import compute_collapse_metrics, compute_rollout_metrics, evaluate_mpc_suite
from .models.lehami_world_model import LeHamiWorldModel

ROLLOUT_KEYS = ("z_k_init", "z_v_init", "z_k_pred", "z_v_pred", "z_k_tgt", "z_v_tgt")
PROPRIO_KEYS = ("proprio_pred", "proprio_tgt", "proprio_init")  # present only for a model with proprio


def parse_args(argv=None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--checkpoint", type=str, default=None)
    parser.add_argument("--data_path", type=str, default=None, help="feature file (.pt / .pth / .npz)")
    parser.add_argument("--synthetic", action="store_true", help="evaluate on SyntheticPhysicsDataset")
    parser.add_argument("--horizons", type=str, nargs="+", default=["1", "2", "4", "8"],
                        help="rollout horizons, space or comma separated")
    parser.add_argument("--mpc_horizon", type=int, default=4)
    parser.add_argument("--mpc_samples", type=int, default=64)
    parser.add_argument("--mpc_planner", type=str, default="cem", choices=["cem", "shooting", "none"])
    parser.add_argument("--save_report", type=str, nargs="?", default=None, const=None,
                        help="report path (default: eval_report.json next to the checkpoint)")
    parser.add_argument("--smoke_test", action="store_true",
                        help="run a short synthetic train + evaluate cycle in a temp dir and check the outputs")

    parser.add_argument("--split", type=str, default="test", choices=["train", "val", "test"])
    parser.add_argument("--num_trajectories", type=int, default=None, help="synthetic only")
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--mpc_iters", type=int, default=3)
    parser.add_argument("--mpc_batches", type=int, default=4, help="number of batches used for MPC")
    parser.add_argument("--seed", type=int, default=None, help="default: the training seed")
    parser.add_argument("--device", type=str, default="auto")
    args = parser.parse_args(argv)
    if not args.smoke_test and not args.checkpoint:
        parser.error("--checkpoint is required unless --smoke_test is given")
    try:
        args.horizons = sorted({int(h) for item in args.horizons for h in item.split(",") if h})
    except ValueError:
        parser.error("--horizons must be integers")
    if not args.horizons or args.horizons[0] < 1:
        parser.error("--horizons must be positive integers")
    return args


def load_model(checkpoint_path, device: torch.device, encoder: Optional[torch.nn.Module] = None,
               weights: str = "auto"):
    """Rebuilds the model of a checkpoint; a model trained on raw frames needs its frozen ``encoder``.

    ``weights``: ``"raw"`` (the trained weights), ``"ema"`` (the EMA weights; an error when the checkpoint has
    none) or ``"auto"`` (default): the EMA weights when the checkpoint was written with
    ``train.ema.use_for_eval``, the trained weights otherwise, so a checkpoint without EMA is read as before.
    The choice is recorded as ``model.weights_used`` (``"raw"`` / ``"ema"``).
    """
    if weights not in ("auto", "raw", "ema"):
        raise ValueError(f"weights must be 'auto', 'raw' or 'ema', got {weights!r}")
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=True)
    model = LeHamiWorldModel(**checkpoint["model_config"], encoder=encoder).to(device)
    use_ema = weights == "ema" or (weights == "auto" and bool((checkpoint.get("ema") or {}).get("use_for_eval")))
    if use_ema and "ema_state" not in checkpoint:
        raise KeyError(f"{checkpoint_path} has no EMA weights (train.ema.decay was 0)")
    model.load_checkpoint_state(checkpoint["ema_state"] if use_ema else checkpoint["model_state"])
    model.weights_used = "ema" if use_ema else "raw"
    model.eval()
    return model, checkpoint


@torch.no_grad()
def collect_rollouts(
    model: LeHamiWorldModel,
    loader: DataLoader,
    horizon: int,
    device: torch.device,
    static_init: bool = False,
    max_batches: Optional[int] = None,
):
    """Open-loop rollouts and target tokens for the sequences of the loader, on CPU.

    A batch's ``"proprio"`` is passed on; for a model with proprio the result also has ``PROPRIO_KEYS``."""
    chunks: Dict[str, List[torch.Tensor]] = {key: [] for key in ROLLOUT_KEYS}
    for index, batch in enumerate(loader):
        if max_batches is not None and index >= max_batches:
            break
        proprio = batch.get("proprio")
        out = model.rollout_with_targets(
            batch["obs"].to(device), batch["actions"].to(device), horizon, static_init=static_init,
            proprio=None if proprio is None else proprio.to(device),
        )
        for key in ROLLOUT_KEYS:
            chunks[key].append(out[key].float().cpu())
        for key in PROPRIO_KEYS:
            if key in out:
                chunks.setdefault(key, []).append(out[key].float().cpu())
    return {key: torch.cat(value, dim=0) for key, value in chunks.items()}


def proprio_rollout_metrics(pred: torch.Tensor, target: torch.Tensor, init: torch.Tensor, horizons) -> Dict[str, float]:
    """Proprio error of an open-loop rollout, in units of the normalised proprio, mean over samples and dims.

    ``pred`` / ``target`` ``(N, H, D_p)``, ``init`` ``(N, D_p)`` (the proprio of the start frame). Per horizon ``h``:
    ``mse_h{h}`` = predicted vs actual proprio at step ``h``; ``copy_mse_h{h}`` = the start proprio vs the actual one
    (the error of assuming nothing moves; a reference, not a model output). Horizons beyond ``H`` are left out.
    """
    out: Dict[str, float] = {}
    for h in horizons:
        if 1 <= h <= pred.shape[1]:
            out[f"mse_h{h}"] = float((pred[:, h - 1] - target[:, h - 1]).pow(2).mean())
            out[f"copy_mse_h{h}"] = float((init - target[:, h - 1]).pow(2).mean())
    return out


def find_non_finite(obj: Any, prefix: str = "") -> List[str]:
    """Paths of float values in a nested report that are NaN or infinite."""
    if isinstance(obj, dict):
        return [p for key, value in obj.items() for p in find_non_finite(value, f"{prefix}{key}.")]
    if isinstance(obj, (list, tuple)):
        return [p for i, value in enumerate(obj) for p in find_non_finite(value, f"{prefix}{i}.")]
    if isinstance(obj, float) and not math.isfinite(obj):
        return [prefix.rstrip(".")]
    return []


def null_non_finite(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {key: null_non_finite(value) for key, value in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [null_non_finite(value) for value in obj]
    if isinstance(obj, float) and not math.isfinite(obj):
        return None
    return obj


def evaluate(args: argparse.Namespace) -> Dict[str, Any]:
    device = torch.device(
        ("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device
    )
    model, checkpoint = load_model(args.checkpoint, device)
    data_config = checkpoint.get("data_config", {})
    seed = data_config.get("seed", 0) if args.seed is None else args.seed
    torch.manual_seed(seed)

    data_path, synthetic = args.data_path, args.synthetic
    if not data_path and not synthetic:
        data_path, synthetic = data_config.get("data_path"), data_config.get("synthetic", False)
    use_mpc = args.mpc_planner != "none"
    max_horizon = max(args.horizons + ([args.mpc_horizon] if use_mpc else []))
    dataset = build_dataset(
        args.split,
        seq_len=model.history + max_horizon,
        data_path=data_path,
        synthetic=synthetic,
        seed=seed,
        num_trajectories=args.num_trajectories,
        synthetic_kwargs=data_config.get("synthetic_kwargs") if data_config.get("synthetic") else None,
    )
    expected = (model.config["enc_dim"], model.config["num_patches"], model.config["action_dim"])
    found = (dataset.enc_dim, dataset.num_patches, dataset.action_dim)
    if expected != found:
        raise ValueError(f"data (D_enc, P, A)={found} does not match the checkpoint {expected}")
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False, collate_fn=collate_trajectories)

    rollouts = collect_rollouts(model, loader, max(args.horizons), device)
    report: Dict[str, Any] = {
        "checkpoint": str(args.checkpoint),
        "checkpoint_epoch": checkpoint.get("epoch"),
        "data": {
            "source": "data_path" if data_path else "synthetic",
            "data_path": data_path,
            "split": args.split,
            "seed": seed,
            "num_sequences": len(dataset),
            "seq_len": model.history + max_horizon,
        },
        "rollout": compute_rollout_metrics(
            rollouts["z_k_pred"], rollouts["z_v_pred"], rollouts["z_k_tgt"], rollouts["z_v_tgt"],
            horizons=args.horizons, z_k_init=rollouts["z_k_init"], z_v_init=rollouts["z_v_init"],
        ),
        "collapse": compute_collapse_metrics(
            rollouts["z_k_init"], rollouts["z_v_init"],
            z_k_rollout=rollouts["z_k_pred"], z_v_rollout=rollouts["z_v_pred"],
        ),
    }
    if use_mpc:
        def simulate(batch, t0, actions):
            return dataset.simulate(batch["pos"][:, t0], batch["vel"][:, t0], batch["anchors"], actions)

        report["mpc"] = evaluate_mpc_suite(
            model, loader, horizon=args.mpc_horizon, planner=args.mpc_planner,
            num_samples=args.mpc_samples, num_iters=args.mpc_iters, max_batches=args.mpc_batches,
            env_fn=simulate if isinstance(dataset, SyntheticPhysicsDataset) else None,
            generator=torch.Generator().manual_seed(seed), device=device,
        )
        report["mpc"]["mpc_planner"] = args.mpc_planner
        report["mpc"]["mpc_samples"] = args.mpc_samples

    report["non_finite_keys"] = find_non_finite(report)
    report_path = Path(args.save_report) if args.save_report else Path(args.checkpoint).parent / "eval_report.json"
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(null_non_finite(report), indent=2, allow_nan=False))
    print(f"wrote {report_path}")
    return report


def _run_cli(command: List[str]) -> None:
    """Runs a module of this package in a subprocess, from the directory that contains the package."""
    result = subprocess.run(command, capture_output=True, text=True, cwd=Path(__file__).resolve().parents[1])
    if result.returncode != 0:
        raise AssertionError(
            f"command failed ({result.returncode}): {' '.join(command)}\n"
            f"--- stdout ---\n{result.stdout[-2000:]}\n--- stderr ---\n{result.stderr[-4000:]}"
        )


def run_smoke_test() -> None:
    """Trains for two tiny epochs and evaluates, both through the CLIs, then checks the artifacts."""
    with tempfile.TemporaryDirectory(prefix="lehami_smoke_") as tmp:
        run_dir = Path(tmp) / "run"
        _run_cli([
            sys.executable, "-m", "lehami.train", "--synthetic", "--output_dir", str(run_dir),
            "--epochs", "2", "--batch_size", "16", "--rollout_horizon", "3", "--lr", "1e-3",
            "--weight_decay", "0.01", "--seed", "0", "--device", "cpu", "--dim", "32",
            "--num_k_tokens", "4", "--num_v_tokens", "4", "--train_trajectories", "64",
            "--val_trajectories", "32",
        ])
        for name in ("best.pt", "last.pt", "metrics.jsonl", "config.json"):
            assert (run_dir / name).is_file(), f"train.py did not create {name}"
        records = [json.loads(line) for line in (run_dir / "metrics.jsonl").read_text().splitlines()]
        assert len(records) == 2, f"expected 2 epochs in metrics.jsonl, found {len(records)}"
        for record in records:
            for key in ("train_loss", "val_loss", "val_loss_pred", "val_loss_nce", "val_loss_cross", "val_loss_orth"):
                assert math.isfinite(record[key]), f"non-finite {key} in epoch {record['epoch']}"

        report_path = run_dir / "eval_report.json"
        _run_cli([
            sys.executable, "-m", "lehami.evaluate", "--checkpoint", str(run_dir / "best.pt"),
            "--synthetic", "--horizons", "1", "2", "3", "--mpc_horizon", "3", "--mpc_samples", "16",
            "--mpc_planner", "cem", "--save_report", str(report_path), "--num_trajectories", "32",
            "--batch_size", "16", "--mpc_batches", "1", "--device", "cpu",
        ])
        assert report_path.is_file(), "evaluate.py did not create eval_report.json"
        report = json.loads(report_path.read_text())
        assert not report["non_finite_keys"], f"non-finite metrics: {report['non_finite_keys']}"
        required = {
            "rollout": ["zv_mse_h1", "zk_mse_h3", "state_cos_dist_h3", "state_error_growth_ratio"],
            "collapse": ["state_eff_rank", "zv_dead_dim_ratio", "zk_mean_pairwise_cos", "state_uniformity",
                         "zv_rollout_norm_ratio", "zk_rollout_pairdist_ratio"],
            "mpc": ["mpc_cem_goal_mse", "mpc_zero_action_goal_mse", "mpc_random_action_goal_mse",
                    "mpc_cem_success_rate", "mpc_planning_ms_per_batch"],
        }
        for section, keys in required.items():
            for key in keys:
                value = report[section].get(key)
                assert isinstance(value, (int, float)) and math.isfinite(value), f"{section}.{key} = {value!r}"
    print("SMOKE TEST PASSED")


def main(argv=None) -> None:
    args = parse_args(argv)
    if args.smoke_test:
        run_smoke_test()
        return
    report = evaluate(args)
    for section in ("rollout", "collapse", "mpc"):
        for key, value in report.get(section, {}).items():
            print(f"{section}.{key} = {value:.6g}" if isinstance(value, float) else f"{section}.{key} = {value}")
    if report["non_finite_keys"]:
        print(f"WARNING: non-finite metrics: {report['non_finite_keys']}")


if __name__ == "__main__":
    main()
