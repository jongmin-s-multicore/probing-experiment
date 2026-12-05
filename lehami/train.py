"""Train the LeHami symplectic cross-attention world model.

    python -m lehami.train --synthetic --output_dir outputs/lehami_synth --epochs 20
    python -m lehami.train --data_path features.pt --output_dir outputs/lehami --amp

``--data_path`` points to pre-extracted encoder features (see
``datasets.TrajectoryFeatureDataset``); ``--synthetic`` uses ``SyntheticPhysicsDataset``.
The output directory receives ``config.json``, ``metrics.jsonl`` (one line per epoch),
``last.pt`` and ``best.pt`` (lowest validation loss).
"""

from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path
from typing import Any, Dict, Optional

import numpy as np
import torch
from torch.utils.data import DataLoader

from .datasets import build_dataset, collate_trajectories
from .models.lehami_world_model import LeHamiWorldModel

GRAD_CLIP_MAX_NORM = 1.0


class ModelEma:
    """Exponential moving average of the trainable parameters, updated after every optimizer step.

    ``state`` has the keys of ``model.checkpoint_state()``. Parameters are averaged
    (``ema = decay * ema + (1 - decay) * weight``, started from the weights at construction, no warm-up or bias
    correction); buffers (the running scales of the token extractor and their flags) are copied, not averaged.
    """

    def __init__(self, model: LeHamiWorldModel, decay: float, use_for_eval: bool = False):
        if not 0.0 < decay < 1.0:
            raise ValueError(f"the EMA decay must be in (0, 1), got {decay}")
        self.decay = float(decay)
        self.use_for_eval = bool(use_for_eval)
        self.num_updates = 0
        self.parameter_names = {name for name, _ in model.named_parameters()}
        self.state: Dict[str, torch.Tensor] = {k: v.detach().clone() for k, v in model.checkpoint_state().items()}

    @torch.no_grad()
    def update(self, model: LeHamiWorldModel) -> None:
        self.num_updates += 1
        for key, value in model.checkpoint_state().items():
            target = self.state[key]
            if key in self.parameter_names and target.dtype.is_floating_point:
                target.lerp_(value.detach().to(target.dtype), 1.0 - self.decay)
            else:
                target.copy_(value)

    def info(self) -> Dict[str, Any]:
        return {"decay": self.decay, "use_for_eval": self.use_for_eval, "num_updates": self.num_updates}

    def load(self, checkpoint: Dict[str, Any], device: torch.device) -> None:
        """Continues from the EMA state of a checkpoint written by ``fit`` with the same decay."""
        info = checkpoint.get("ema")
        if "ema_state" not in checkpoint or not info:
            raise ValueError("cannot resume with train.ema: the checkpoint has no EMA weights")
        if abs(float(info["decay"]) - self.decay) > 1e-12:
            raise ValueError(f"cannot resume: the checkpoint's EMA decay is {info['decay']}, this run's {self.decay}")
        if set(checkpoint["ema_state"]) != set(self.state):
            raise ValueError("cannot resume: the checkpoint's EMA weights do not match the model")
        self.state = {k: v.detach().clone().to(device) for k, v in checkpoint["ema_state"].items()}
        self.num_updates = int(info["num_updates"])


def parse_args(argv=None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data_path", type=str, default=None, help="feature file (.pt / .pth / .npz)")
    parser.add_argument("--synthetic", action="store_true", help="train on SyntheticPhysicsDataset")
    parser.add_argument("--output_dir", type=str, default="outputs/lehami")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--rollout_horizon", type=int, default=4)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--weight_decay", type=float, default=0.01)
    parser.add_argument("--amp", action="store_true", help="mixed precision (CUDA only)")
    parser.add_argument("--seed", type=int, default=0)

    parser.add_argument("--device", type=str, default="auto", help="auto, cpu, cuda, cuda:0, ...")
    parser.add_argument("--num_workers", type=int, default=0)
    parser.add_argument("--resume", action="store_true", help="continue from last.pt in --output_dir")
    parser.add_argument("--history", type=int, default=2, help="frames per extracted state (T_in)")
    parser.add_argument("--dim", type=int, default=128)
    parser.add_argument("--num_heads", type=int, default=4)
    parser.add_argument("--num_k_tokens", type=int, default=8)
    parser.add_argument("--num_v_tokens", type=int, default=8)
    parser.add_argument("--num_substeps", type=int, default=1)
    parser.add_argument("--damping", action="store_true", help="learn the leapfrog damping gamma")
    parser.add_argument("--action_injection", type=str, default="tokens", choices=["tokens", "adaln_zero"])
    parser.add_argument("--v_self_attention_layers", type=int, default=0)
    parser.add_argument("--ema_decay", type=float, default=0.0, help="0: no EMA weights")
    parser.add_argument("--ema_use_for_eval", action="store_true", help="mark the EMA weights as the ones to evaluate")
    parser.add_argument("--train_trajectories", type=int, default=None, help="synthetic only")
    parser.add_argument("--val_trajectories", type=int, default=None, help="synthetic only")
    args = parser.parse_args(argv)
    if not args.synthetic and not args.data_path:
        parser.error("pass --data_path or --synthetic")
    return args


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def resolve_device(name: str) -> torch.device:
    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(name)


def _grad_scaler(device: torch.device, enabled: bool):
    if hasattr(torch.amp, "GradScaler"):
        return torch.amp.GradScaler(device.type, enabled=enabled)
    return torch.cuda.amp.GradScaler(enabled=enabled)


def run_epoch(
    model: LeHamiWorldModel,
    loader: DataLoader,
    device: torch.device,
    optimizer: Optional[torch.optim.Optimizer] = None,
    scheduler=None,
    scaler=None,
    use_amp: bool = False,
    max_batches: Optional[int] = None,
    on_step=None,
) -> Dict[str, float]:
    """One pass over ``loader`` (at most ``max_batches``); trains when an optimizer is given.

    ``on_step`` (optional) is called after every optimizer step. Returns sample-weighted means of the loss
    components.
    """
    training = optimizer is not None
    model.train(training)
    totals: Dict[str, float] = {}
    count = 0
    for index, batch in enumerate(loader):
        if max_batches is not None and index >= max_batches:
            break
        batch = {key: value.to(device, non_blocking=True) for key, value in batch.items()}
        with torch.set_grad_enabled(training), torch.autocast(device_type=device.type, enabled=use_amp):
            losses = model.compute_loss(batch)
        loss = losses["loss"]
        if not torch.isfinite(loss):
            raise FloatingPointError(f"non-finite loss: { {k: float(v.detach()) for k, v in losses.items()} }")
        if training:
            optimizer.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP_MAX_NORM)
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()
            if on_step is not None:
                on_step()
        size = batch["obs"].shape[0]
        for key, value in losses.items():
            totals[key] = totals.get(key, 0.0) + float(value.detach()) * size
        count += size
    if count == 0:
        raise ValueError("the loader produced no batches")
    return {key: value / count for key, value in totals.items()}


def fit(
    model: LeHamiWorldModel,
    train_loader: DataLoader,
    val_loader: DataLoader,
    output_dir,
    epochs: int,
    lr: float,
    weight_decay: float,
    device: torch.device,
    use_amp: bool = False,
    seed: int = 0,
    extra: Optional[Dict[str, Any]] = None,
    max_train_batches: Optional[int] = None,
    max_val_batches: Optional[int] = None,
    resume: bool = False,
    ema_decay: float = 0.0,
    ema_use_for_eval: bool = False,
) -> Dict[str, Any]:
    """Trains with AdamW, a per-step cosine schedule and gradient clipping.

    Writes ``last.pt`` every epoch, ``best.pt`` at the lowest validation loss and one line per
    epoch to ``metrics.jsonl``. ``extra`` is stored in both checkpoints.

    The torch seed is reset from ``seed`` and the epoch number at the start of every epoch, so
    with ``resume`` (continue after the last finished epoch in ``last.pt``) the remaining
    epochs see the same batches as an uninterrupted run. This holds for loaders that shuffle
    with the global torch generator, i.e. are built without ``generator=``.

    With ``ema_decay > 0`` a :class:`ModelEma` follows the weights. Both checkpoints then also hold
    ``ema_state`` (same keys as ``model_state``) and ``ema`` (``decay``, ``use_for_eval``, ``num_updates``);
    ``evaluate.load_model`` picks the EMA weights when ``use_for_eval`` is set. Every epoch the validation pass
    is repeated with the EMA weights (``val_ema_*`` in ``metrics.jsonl``), and with ``ema_use_for_eval`` the
    best epoch is the one with the lowest ``val_ema_loss`` (the weights that will be evaluated) instead of the
    lowest ``val_loss``. A resumed run continues the EMA state. With ``ema_decay == 0`` (default) nothing of
    this happens and the checkpoints have no EMA keys.
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    steps_per_epoch = min(len(train_loader), max_train_batches or len(train_loader))
    total_steps = max(1, epochs * steps_per_epoch)
    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad], lr=lr, weight_decay=weight_decay
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=total_steps)
    scaler = _grad_scaler(device, use_amp)
    ema = ModelEma(model, ema_decay, ema_use_for_eval) if ema_decay and ema_decay > 0 else None

    metrics_path = output_dir / "metrics.jsonl"
    records = []
    state = {"epoch": 0, "best_val_loss": float("inf"), "best_epoch": 0}
    if resume and (output_dir / "last.pt").is_file():
        checkpoint = torch.load(output_dir / "last.pt", map_location=device, weights_only=True)
        if checkpoint["scheduler_state"]["T_max"] != total_steps:
            raise ValueError(
                f"cannot resume: the checkpoint was scheduled for {checkpoint['scheduler_state']['T_max']} "
                f"steps, this run for {total_steps}"
            )
        model.load_checkpoint_state(checkpoint["model_state"])
        optimizer.load_state_dict(checkpoint["optimizer_state"])
        scheduler.load_state_dict(checkpoint["scheduler_state"])
        if use_amp:
            scaler.load_state_dict(checkpoint["scaler_state"])
        if ema is not None:
            ema.load(checkpoint, device)
        elif "ema_state" in checkpoint:
            raise ValueError("cannot resume: the checkpoint has EMA weights but this run has train.ema off")
        state = {key: checkpoint[key] for key in state}
        records = [json.loads(line) for line in metrics_path.read_text().splitlines()][: state["epoch"]]
        print(f"resuming after epoch {state['epoch']}")
    metrics_path.write_text("".join(json.dumps(record) + "\n" for record in records))

    def save(name: str) -> None:
        payload = {
            "model_state": model.checkpoint_state(),
            "model_config": model.config,
            "optimizer_state": optimizer.state_dict(),
            "scheduler_state": scheduler.state_dict(),
            "scaler_state": scaler.state_dict(),
            **state,
            **(extra or {}),
        }
        if ema is not None:
            payload.update(ema_state=ema.state, ema=ema.info())
        torch.save(payload, output_dir / name)

    def validate_ema() -> Dict[str, float]:
        """The validation pass with the EMA weights; the trained weights are put back afterwards."""
        raw = {k: v.detach().clone() for k, v in model.checkpoint_state().items()}
        model.load_checkpoint_state(ema.state)
        try:
            return run_epoch(model, val_loader, device, use_amp=use_amp, max_batches=max_val_batches)
        finally:
            model.load_checkpoint_state(raw)

    on_step = (lambda: ema.update(model)) if ema is not None else None
    for epoch in range(state["epoch"] + 1, epochs + 1):
        torch.manual_seed(seed * 1_000_003 + epoch)
        start = time.time()
        if ema is None:
            train_metrics = run_epoch(
                model, train_loader, device, optimizer, scheduler, scaler, use_amp, max_train_batches
            )
        else:
            train_metrics = run_epoch(
                model, train_loader, device, optimizer, scheduler, scaler, use_amp, max_train_batches, on_step
            )
        val_metrics = run_epoch(model, val_loader, device, use_amp=use_amp, max_batches=max_val_batches)
        ema_metrics = validate_ema() if ema is not None else None

        selection = ema_metrics["loss"] if ema is not None and ema.use_for_eval else val_metrics["loss"]
        is_best = selection < state["best_val_loss"]
        state["epoch"] = epoch
        if is_best:
            state.update(best_val_loss=selection, best_epoch=epoch)
        save("last.pt")
        if is_best:
            save("best.pt")

        record = {"epoch": epoch, "lr": scheduler.get_last_lr()[0], "time_s": time.time() - start, "is_best": is_best}
        record.update({f"train_{key}": value for key, value in train_metrics.items()})
        record.update({f"val_{key}": value for key, value in val_metrics.items()})
        if ema_metrics is not None:
            record.update({f"val_ema_{key}": value for key, value in ema_metrics.items()})
        records.append(record)
        with metrics_path.open("a") as handle:
            handle.write(json.dumps(record) + "\n")
        print(
            f"epoch {epoch:3d}/{epochs} train_loss={train_metrics['loss']:.5f} "
            f"val_loss={val_metrics['loss']:.5f} val_pred={val_metrics['loss_pred']:.5f} "
            f"lr={record['lr']:.2e}{' *' if is_best else ''}"
        )
    return {
        "epochs": state["epoch"],
        "steps_per_epoch": steps_per_epoch,
        "best_epoch": state["best_epoch"],
        "best_val_loss": state["best_val_loss"],
        "train_seconds": sum(record["time_s"] for record in records),
        "last_epoch": {k: v for k, v in records[-1].items() if k.startswith(("train_", "val_"))} if records else {},
        **({"ema": dict(ema.info(), best_selected_by="val_ema_loss" if ema.use_for_eval else "val_loss")}
           if ema is not None else {}),
    }


def main(argv=None) -> None:
    args = parse_args(argv)
    set_seed(args.seed)
    device = resolve_device(args.device)
    use_amp = args.amp and device.type == "cuda"
    if args.amp and not use_amp:
        print("--amp ignored: mixed precision is only enabled on CUDA")

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    seq_len = args.history + args.rollout_horizon
    data_kwargs = dict(seq_len=seq_len, data_path=args.data_path, synthetic=args.synthetic, seed=args.seed)
    train_set = build_dataset("train", num_trajectories=args.train_trajectories, **data_kwargs)
    val_set = build_dataset("val", num_trajectories=args.val_trajectories, **data_kwargs)
    loader_kwargs = dict(
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        collate_fn=collate_trajectories,
        pin_memory=device.type == "cuda",
    )
    train_loader = DataLoader(train_set, shuffle=True, drop_last=len(train_set) > args.batch_size, **loader_kwargs)
    val_loader = DataLoader(val_set, shuffle=False, **loader_kwargs)

    model = LeHamiWorldModel(
        enc_dim=train_set.enc_dim,
        num_patches=train_set.num_patches,
        action_dim=train_set.action_dim,
        dim=args.dim,
        num_heads=args.num_heads,
        num_k_tokens=args.num_k_tokens,
        num_v_tokens=args.num_v_tokens,
        history=args.history,
        rollout_horizon=args.rollout_horizon,
        num_substeps=args.num_substeps,
        damping=args.damping,
        action_injection=args.action_injection,
        v_self_attention_layers=args.v_self_attention_layers,
    ).to(device)

    config = dict(vars(args))
    config.update(
        device=str(device),
        amp_enabled=use_amp,
        seq_len=seq_len,
        num_train=len(train_set),
        num_val=len(val_set),
        num_parameters=sum(p.numel() for p in model.parameters()),
        model_config=model.config,
    )
    (output_dir / "config.json").write_text(json.dumps(config, indent=2))
    extra = {
        "args": vars(args),
        "data_config": {
            "synthetic": bool(args.synthetic and not args.data_path),
            "data_path": args.data_path,
            "seed": args.seed,
            "synthetic_kwargs": getattr(train_set, "config", None),
        },
    }
    print(f"device={device} train={len(train_set)} val={len(val_set)} params={config['num_parameters']:,}")
    summary = fit(
        model, train_loader, val_loader, output_dir, epochs=args.epochs, lr=args.lr,
        weight_decay=args.weight_decay, device=device, use_amp=use_amp, seed=args.seed, extra=extra,
        resume=args.resume, ema_decay=args.ema_decay, ema_use_for_eval=args.ema_use_for_eval,
    )
    print(
        f"done: best val loss {summary['best_val_loss']:.5f} (epoch {summary['best_epoch']}); "
        f"artifacts in {output_dir}"
    )


if __name__ == "__main__":
    main()
