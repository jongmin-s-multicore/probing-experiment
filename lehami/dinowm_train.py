"""The ``train`` stage of experiments 028-030: thread0's ``train.Trainer`` (unchanged) with the released
checkpoint's ``hydra.yaml`` as the configuration, proprio removed, and optional cost switches (all off = released).

thread0 is not modified. Everything that differs from running ``python thread0/train.py`` is done from here and
returned in ``modifications`` (and ``options``) so that it ends up in ``train.json``:

* config: the released ``hydra.yaml`` is the base (it holds the resolved values); changed only: ``proprio_encoder``
  (-> ``lehami.dinowm_vision.ZeroProprioEncoder``), ``env.dataset.data_path`` (local data), ``ckpt_base_path``,
  ``training.seed``, ``plan_settings.plan_cfg_path`` (null: no planning jobs from inside training) and what the
  cost switches / smoke ask for.
* ``HydraConfig.get`` is replaced by a stub (``Trainer.__init__`` only reads ``.mode``) so no hydra launcher plugin
  is needed.
* switches (config ``dinowm.train``): ``has_decoder`` (false: ``has_decoder`` and ``model.train_decoder`` false),
  ``mixed_precision`` (``ACCELERATE_MIXED_PRECISION``), ``feature_cache`` (``lehami/dino_feature_cache.py``),
  ``max_optimizer_steps`` and ``checkpoint_fractions`` (``lehami/dinowm_vision.py``), ``num_gpus``.

Data parallel (``num_gpus`` N > 1, ``run.py --gpus 1,2``): the unit process only launches
``accelerate launch --num_processes N -m lehami.dinowm_runner --unit train ...`` (``launch_command``); the N processes
each run ``stage_train``. thread0's Trainer treats ``training.batch_size`` as the GLOBAL batch and gives every process
``batch_size / N`` samples (it asserts divisibility; ``check_batch_split`` refuses earlier, with the numbers, and never
changes the batch). One optimizer step = one batch per process, so ``optimizer_steps`` and ``max_optimizer_steps`` count
optimizer steps, not per-process batches. DDP-safety of each custom piece:

* ``BudgetedLoader`` wraps the already prepared (sharded) loader: it sees the per-process batches, and every process has
  the same number of them (accelerate pads with ``even_batches``), so all processes stop at the same step.
* ``model_step<N>.pth``: all processes reach the same step, ``wait_for_everyone()``, the main process saves, then a
  second barrier. The file is the same content as ``Trainer.save_ckpt`` (``unwrap_model``).
* ``feature_cache``: built on the main process only while the others wait at a barrier; every process then installs it
  and runs the ``torch.equal`` certification of its own fixed batches (``dino_feature_cache.install_trainer_cache(...,
  allow_multiprocess=True)``). The window cut uses the GLOBAL batch.
* ``ZeroProprioEncoder`` has no parameters and no state, so DDP has nothing to synchronise for it.
* step timing is measured in every process after ``cuda.synchronize``; ``train.json`` keeps the main process's.
* ``train.json`` is written by the main process only (``stage_train`` returns None elsewhere); the runner's
  waiting / exit-code logic lives in the parent runner and only sees the launcher's exit code (accelerate returns
  non-zero if any process fails).
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import time
import types
from pathlib import Path
from typing import Any, Dict, List, Optional

import torch

from .benchmarks import deep_merge, expand_env, jsonable, use_thread0
from .dinowm_vision import BudgetedLoader, estimate_cache_bytes, fraction_steps, plan_budget

DROP_KEYS = ("saved_folder", "wandb_run_id", "effective_batch_size", "gpu_batch_size")
SWITCH_DEFAULTS = {
    "has_decoder": True,            # released behaviour
    "mixed_precision": "no",        # "no" | "bf16" | "fp16"
    "max_optimizer_steps": None,    # null: epochs x steps per epoch, as released
    "checkpoint_fractions": [],     # []: only thread0's epoch checkpoints
    "feature_cache": {"enabled": False, "dir": None, "max_gib": 200.0},
    "step_timing_first_n": 20,
    "num_workers": None,            # null: the released value (PER PROCESS: N processes start N x this many workers)
    "num_gpus": 1,                  # 1: the single-process path; N > 1: accelerate launch with N processes (data parallel)
    "nccl_p2p_disable": True,       # N > 1: set NCCL_P2P_DISABLE=1 unless already set (a 2-GPU launch hung with P2P on 4x RTX 6000 Ada)
    "watchdog_start_seconds": 1800,   # N > 1: kill the launch if no optimizer step finished this long after the start (setup, cache build)
    "watchdog_step_seconds": 3600,    # N > 1: kill it if no step finished for this long later (includes validation between epochs)
}


def train_options(train_cfg: Dict[str, Any]) -> Dict[str, Any]:
    opts = deep_merge(SWITCH_DEFAULTS, {k: v for k, v in train_cfg.items() if k in SWITCH_DEFAULTS})
    if int(opts["num_gpus"]) < 1:
        raise ValueError(f"num_gpus must be >= 1, got {opts['num_gpus']!r}")
    opts["num_gpus"] = int(opts["num_gpus"])
    if opts["mixed_precision"] not in ("no", "bf16", "fp16"):
        raise ValueError(f"mixed_precision must be no / bf16 / fp16, got {opts['mixed_precision']!r}")
    if opts["feature_cache"].get("enabled") and opts["mixed_precision"] != "no":
        raise ValueError("feature_cache and mixed_precision cannot be combined: the cache holds float32 features, "
                         "the original path would run the encoder under autocast")
    return opts


def check_batch_split(batch_size: int, num_processes: int) -> int:
    """Per-process batch size. thread0 splits ``training.batch_size`` over the processes and asserts divisibility; this
    refuses before anything starts, and the batch size is never changed."""
    if int(batch_size) % int(num_processes):
        raise ValueError(
            f"training.batch_size {batch_size} is not divisible by num_gpus {num_processes}: thread0 treats it as the "
            f"global batch (gpu_batch_size = batch_size / num_processes). Use a num_gpus that divides it "
            f"({[n for n in range(1, int(batch_size) + 1) if int(batch_size) % n == 0 and n <= 8]}) or change the batch "
            f"size on purpose in the config; it is not adjusted silently.")
    return int(batch_size) // int(num_processes)


def launch_command(num_gpus: int, module_args: List[str], mixed_precision: str, cpu: bool = False) -> List[str]:
    """Local multi-process launch of ``python -m lehami.dinowm_runner <module_args>`` on ``num_gpus`` processes.
    GPUs: ``accelerate launch --multi_gpu`` (torchrun underneath). No CUDA (CPU check only): ``torch.distributed.run``
    with ``ACCELERATE_USE_CPU=true`` (what ``accelerate launch --cpu`` does not do for N > 1: it starts one process)."""
    if cpu:
        return [sys.executable, "-m", "torch.distributed.run", "--standalone", "--nproc_per_node", str(num_gpus),
                "-m", "lehami.dinowm_runner"] + list(module_args)
    return [sys.executable, "-m", "accelerate.commands.launch", "--num_processes", str(num_gpus), "--num_machines", "1",
            "--mixed_precision", mixed_precision, "--dynamo_backend", "no", "--multi_gpu",
            "-m", "lehami.dinowm_runner"] + list(module_args)


def run_with_watchdog(cmd: List[str], env: Dict[str, str], heartbeat: Path, start_seconds: float, step_seconds: float,
                      poll: float = 2.0) -> int:
    """Runs ``cmd`` in its own process group and kills the whole group when the heartbeat file does not progress: no
    first heartbeat within ``start_seconds`` of the start, or none for ``step_seconds`` since the last one. Returns the
    exit code, or 124 when the watchdog killed it (the reason is printed). The training touches the file at its start
    and after every optimizer step (``on_step`` in ``stage_train``, main process)."""
    import signal

    heartbeat = Path(heartbeat)
    heartbeat.unlink(missing_ok=True)
    proc = subprocess.Popen(cmd, env=env, start_new_session=True)
    t0 = last = time.time()
    seen_step = False
    mtime = None
    while True:
        code = proc.poll()
        if code is not None:
            return code
        now = time.time()
        if heartbeat.is_file():
            m = heartbeat.stat().st_mtime
            if m != mtime:
                mtime, last = m, now
                seen_step = seen_step or heartbeat.read_text().strip().startswith("step")
        limit = step_seconds if seen_step else start_seconds
        if now - last > limit:
            print(f"WATCHDOG: no training progress for {now - last:.0f} s (limit {limit:.0f} s, "
                  f"{'after the first step' if seen_step else 'before the first step'}); killing the launch group "
                  f"(NCCL_P2P_DISABLE={env.get('NCCL_P2P_DISABLE')})", flush=True)
            for sig in (signal.SIGTERM, signal.SIGKILL):
                try:
                    os.killpg(proc.pid, sig)
                except ProcessLookupError:
                    break
                try:
                    proc.wait(timeout=15)
                    break
                except subprocess.TimeoutExpired:
                    pass
            return 124
        time.sleep(poll)


def touch_heartbeat(text: str) -> None:
    path = os.environ.get("LEHAMI_HEARTBEAT")
    if path:
        Path(path).write_text(f"{text} {time.time():.0f}\n")


def launch_train(cfg: Dict[str, Any], module_args: List[str], num_gpus: int) -> int:
    """Runs the multi-process training as a child and returns its exit code (0 only if every process succeeded;
    124 when the watchdog killed a hung launch)."""
    opts = train_options(cfg["dinowm"]["train"])
    cpu = not torch.cuda.is_available()
    if not cpu and torch.cuda.device_count() < num_gpus:
        raise RuntimeError(f"num_gpus {num_gpus} but only {torch.cuda.device_count()} visible CUDA devices "
                           f"(CUDA_VISIBLE_DEVICES={os.environ.get('CUDA_VISIBLE_DEVICES')!r})")
    cmd = launch_command(num_gpus, module_args, opts["mixed_precision"], cpu)
    print("launching:", " ".join(cmd), flush=True)
    env = dict(os.environ, LEHAMI_DDP_CHILD="1")
    if cpu:
        env["ACCELERATE_USE_CPU"] = "true"
    if opts["nccl_p2p_disable"] and "NCCL_P2P_DISABLE" not in env:
        env["NCCL_P2P_DISABLE"] = "1"
    heartbeat = Path(os.environ.get("TMPDIR", "/tmp")) / f"lehami_train_heartbeat_{os.getpid()}"
    env["LEHAMI_HEARTBEAT"] = str(heartbeat)
    try:
        return run_with_watchdog(cmd, env, heartbeat, float(opts["watchdog_start_seconds"]), float(opts["watchdog_step_seconds"]))
    finally:
        heartbeat.unlink(missing_ok=True)


def build_train_cfg(released, train_cfg: Dict[str, Any], opts: Dict[str, Any], data_path: str, run_base: str,
                    seed: int, smoke_train: Optional[Dict[str, Any]] = None):
    """``(OmegaConf cfg, modifications)``: the released config with the documented changes. Every change is listed
    as ``{key, old, new}``."""
    from omegaconf import OmegaConf

    cfg = OmegaConf.create(OmegaConf.to_container(released, resolve=True))
    mods: List[Dict[str, Any]] = []

    def setv(key: str, new: Any) -> None:
        node, parts = cfg, key.split(".")
        for p in parts[:-1]:
            node = node[p]
        old = node.get(parts[-1], "<absent>")
        old = OmegaConf.to_container(old) if OmegaConf.is_config(old) else old
        node[parts[-1]] = new
        if old != new:
            mods.append({"key": key, "old": old, "new": new})

    for k in DROP_KEYS:
        cfg.pop(k, None)
    setv("proprio_encoder", {"_target_": "lehami.dinowm_vision.ZeroProprioEncoder"})
    setv("env.dataset.data_path", data_path)
    setv("ckpt_base_path", run_base)
    setv("training.seed", int(seed))
    setv("plan_settings.plan_cfg_path", None)
    if not opts["has_decoder"]:
        setv("has_decoder", False)
        setv("model.train_decoder", False)
    if opts["num_workers"] is not None:
        setv("env.num_workers", int(opts["num_workers"]))
    for key, value in (smoke_train or {}).items():
        if key == "epochs":
            setv("training.epochs", int(value))
        elif key == "batch_size":
            setv("training.batch_size", int(value))
        elif key == "n_rollout":
            setv("env.dataset.n_rollout", int(value))
    return cfg, mods


def _save_step_checkpoint(trainer, step: int) -> str:
    """The content of ``Trainer.save_ckpt`` under ``checkpoints/model_step<step>.pth`` (the file ``plan.py`` reads
    with ``model_epoch=step<step>``). ``model_latest.pth`` is left alone so a resume is not affected."""
    os.makedirs("checkpoints", exist_ok=True)
    ckpt = {}
    for k in trainer._keys_to_save:
        if k.endswith("_optimizer"):
            ckpt[k] = trainer.__dict__[k].state_dict()
        elif hasattr(trainer.__dict__[k], "module"):
            ckpt[k] = trainer.accelerator.unwrap_model(trainer.__dict__[k])
        else:
            ckpt[k] = trainer.__dict__[k]
    path = f"checkpoints/model_step{step}.pth"
    torch.save(ckpt, path)
    return str(Path(path).resolve())


def stage_train(cfg: Dict[str, Any], smoke: bool, run_dir: Path, released_yaml: Path, data_path: str,
                seed: int, dataset: str = "pusht") -> Dict[str, Any]:
    """Runs the training in this process (cwd becomes ``run_dir``).

    ``dataset``: key of ``cfg["datasets"]`` whose ``loader_kwargs.n_rollout`` and ``frame_cache`` are used (default
    ``pusht``, the unchanged behaviour). The section may be absent (then ``{}``: no n_rollout, no frame cache); the
    data itself comes from ``data_path`` and the released ``hydra.yaml`` (``env.dataset``), so other environments
    (e.g. DMControl) only need those. NOTE: ``thread0/models/vit.py`` calls ``.to('cuda')``, so a CPU smoke needs a shim."""
    use_thread0(cfg["thread0_dir"])
    from omegaconf import OmegaConf

    train_cfg = cfg["dinowm"]["train"]
    opts = train_options(train_cfg)
    smoke_train = {k: train_cfg[k] for k in ("epochs", "batch_size", "max_train_batches", "n_rollout") if k in train_cfg} if smoke else {}
    run_dir.mkdir(parents=True, exist_ok=True)
    run_base = run_dir.parent.parent  # <base>/outputs/<name> -> <base>, as plan.py expects
    tcfg, mods = build_train_cfg(OmegaConf.load(released_yaml), train_cfg, opts, data_path, str(run_base), seed, smoke_train)
    n_rollout = (cfg.get("datasets", {}).get(dataset) or {}).get("loader_kwargs", {}).get("n_rollout")
    if n_rollout:
        smoke_train["n_rollout"] = n_rollout
    max_train_batches = smoke_train.get("max_train_batches")
    world = int(os.environ.get("WORLD_SIZE", "1"))
    if world != opts["num_gpus"]:
        raise RuntimeError(f"num_gpus is {opts['num_gpus']} but this process group has WORLD_SIZE {world}")
    effective = int(tcfg.training.batch_size)
    check_batch_split(effective, world)

    os.environ.setdefault("WANDB_MODE", "disabled")
    os.environ["ACCELERATE_MIXED_PRECISION"] = opts["mixed_precision"]
    fc = opts["feature_cache"]
    if fc.get("enabled"):
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
        torch.use_deterministic_algorithms(True)
        torch.backends.cudnn.benchmark = False

    from hydra.core.hydra_config import HydraConfig

    HydraConfig.get = classmethod(lambda cls: types.SimpleNamespace(mode=None))
    spec = (cfg.get("datasets", {}).get(dataset) or {})
    from . import frame_cache

    previous = os.getcwd()
    os.chdir(run_dir)
    try:
        frame_cache.activate(spec, need=("train", "valid"))  # no-op when frame_cache is null (smoke)
        import train as thread0_train  # thread0/train.py

        start = time.time()
        trainer = thread0_train.Trainer(tcfg)
        setup_seconds = time.time() - start
        loader_len = len(trainer.dataloaders["train"])
        batch = int(trainer.cfg.gpu_batch_size)  # per process
        acc = trainer.accelerator
        main = acc.is_main_process
        if int(acc.num_processes) != world or batch * world != effective:
            raise RuntimeError(f"processes {acc.num_processes} / gpu batch {batch} do not match world {world} / batch {effective}")
        spe, epochs_to_run, total_steps = plan_budget(
            loader_len, int(trainer.cfg.training.epochs), max_train_batches, opts["max_optimizer_steps"])
        cache_info: Dict[str, Any] = {"enabled": False}
        if fc.get("enabled"):
            cache_info = _install_feature_cache(trainer, fc, total_steps, effective)
        fractions = fraction_steps(total_steps, opts["checkpoint_fractions"]) if opts["checkpoint_fractions"] else {}
        saved: List[Dict[str, Any]] = []
        marks: List[float] = [time.perf_counter()]
        first_n = int(opts["step_timing_first_n"])

        touch_heartbeat("start")

        def on_step(step: int) -> None:
            touch_heartbeat(f"step {step}")
            if step <= first_n:
                if torch.cuda.is_available():
                    torch.cuda.synchronize()
                marks.append(time.perf_counter())
            if step in fractions:  # every process is at this step: barrier, main process writes, barrier
                acc.wait_for_everyone()
                path = _save_step_checkpoint(trainer, step) if main else None
                acc.wait_for_everyone()
                saved.append({"fraction": fractions[step], "step": step, "model_epoch": f"step{step}",
                              "file": path or str(Path(f"checkpoints/model_step{step}.pth").resolve())})

        done_steps = trainer.epoch * spe  # resume: finished epochs
        wrapped = BudgetedLoader(trainer.dataloaders["train"], max_train_batches, total_steps,
                                 lambda s: on_step(s))
        wrapped.steps_done = done_steps
        trainer.dataloaders["train"] = wrapped
        remaining_epochs = epochs_to_run - trainer.epoch
        trainer.total_epochs = max(0, remaining_epochs)
        start = time.time()
        if remaining_epochs > 0:
            trainer.run()
            if trainer.epoch % int(trainer.cfg.training.save_every_x_epoch) != 0:
                trainer.save_ckpt()
        train_seconds = time.time() - start
        n_params = {name: sum(p.numel() for p in getattr(trainer, name).parameters())
                    for name in ("predictor", "action_encoder") if getattr(trainer, name, None) is not None}
        logs = []
        log_path = Path("epoch_logs.jsonl")
        if log_path.is_file():
            logs = [json.loads(line) for line in log_path.read_text().splitlines() if line.strip()]
        result = {
            "config_source": str(released_yaml),
            "modifications": mods,
            "options": {k: opts[k] for k in ("has_decoder", "mixed_precision", "max_optimizer_steps",
                                             "checkpoint_fractions", "num_workers", "num_gpus",
                                             "nccl_p2p_disable", "watchdog_start_seconds", "watchdog_step_seconds")},
            "nccl_p2p_disable_env": os.environ.get("NCCL_P2P_DISABLE"),  # the value the processes ran with
            "feature_cache": cache_info,
            "optimizer_steps": int(wrapped.steps_done),
            "optimizer_steps_budget": total_steps,
            "steps_per_epoch": spe,
            "epochs_run": int(trainer.epoch),
            "epochs_config": int(trainer.cfg.training.epochs),
            "batch_size": effective,          # global batch (= effective_batch_size)
            "num_processes": world,
            "gpu_batch_size": batch,          # per process
            "effective_batch_size": effective,
            "frames_per_sample": int(trainer.cfg.num_hist + trainer.cfg.num_pred),
            "frames_per_step": effective * int(trainer.cfg.num_hist + trainer.cfg.num_pred),
            "num_train_windows": int(len(trainer.datasets["train"])),
            "setup_seconds": setup_seconds,
            "train_seconds": train_seconds,
            "step_seconds_first_n": [b - a for a, b in zip(marks[:-1], marks[1:])],
            "trainable_parameters": n_params,
            "fraction_checkpoints": saved,
            "checkpoint_dir": str(Path("checkpoints").resolve()),
            "model_name": run_dir.name,
            "ckpt_base_path": str(run_base),
            "epoch_logs": logs[-3:],
            "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        }
        acc.wait_for_everyone()
        return jsonable(result) if main else None  # train.json is written by the main process only
    finally:
        os.chdir(previous)


def _install_feature_cache(trainer, fc: Dict[str, Any], total_steps: int, batch: int) -> Dict[str, Any]:
    """Opt-in cached DINO features through ``lehami/dino_feature_cache.py``. ``batch`` is the GLOBAL batch. The train
    windows are cut to the ones the budget can reach (the loader order is fixed: ``shuffle=False``). With several
    processes the main process builds the cache while the others wait, then every process installs and certifies."""
    from . import dino_feature_cache as dfc

    if not fc.get("dir"):
        raise ValueError("feature_cache.enabled needs feature_cache.dir")
    cache_dir = Path(expand_env(fc["dir"]))
    train_ds = trainer.datasets["train"]
    reachable = min(len(train_ds), total_steps * batch)
    if reachable < len(train_ds):
        train_ds.slices = train_ds.slices[:reachable]
    frames = set()
    for i in range(len(train_ds)):
        ep, s, e = (int(v) for v in train_ds.slices[i])
        frames.update((ep, t) for t in range(s, e, int(train_ds.frameskip)))
    est = estimate_cache_bytes(len(frames))
    if est > float(fc.get("max_gib", 200.0)) * 2 ** 30:
        raise RuntimeError(f"feature cache would need about {est / 2 ** 30:.0f} GiB (float32, {len(frames)} frames) "
                           f"> feature_cache.max_gib {fc.get('max_gib')}")
    trainer.model.encoder.eval()
    built = False
    acc = trainer.accelerator
    acc.wait_for_everyone()
    if acc.is_main_process and not (cache_dir / "manifest.pt").is_file():
        dfc.build_cache(cache_dir, trainer.model, trainer.datasets)
        built = True
    acc.wait_for_everyone()  # a failure on the main process ends the launch (accelerate stops the other processes)
    dfc.install_trainer_cache(trainer, cache_dir, allow_multiprocess=acc.num_processes > 1)
    return {"enabled": True, "dir": str(cache_dir), "built_now": built, "windows": int(len(train_ds)),
            "unique_train_frames": len(frames), "estimated_gib_float32": est / 2 ** 30,
            "note": "encoder in eval mode (the original path runs it in train mode; DINOv2 has no dropout/batch norm "
                    "- checked by the selftest on the module types, not on the real checkpoint here)"}
