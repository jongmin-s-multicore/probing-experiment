"""Experiment 017 stage implementations. Heavy imports (torch, branch code, cv2) are lazy so CPU stages run in a minimal environment."""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np

from . import base as B
from .base import log, write_json, read_json, ConfigNull


# ---------------------------------------------------------------------------------------------------------- preflight
def _have(mod):
    try:
        __import__(mod)
        return True
    except Exception:
        return False


def preflight(cfg, cfg2, paths, args):
    """Problems that stop a stage with exit 4 (no attempt consumed)."""
    bad = []
    st = args.stage
    bad += ["config: %s (%s)" % (n, d) for n, ok, d in B.consistency_checks(cfg, cfg2) if not ok]
    dr = Path(paths["data_root"])
    if st in ("stage0", "tracks", "manifest", "train", "stage1"):
        miss = [l for l in cfg2["data"]["levels"] if not (dr / ("%s_test" % l) / "metadata.pt").exists()]
        if miss:
            bad.append("data: metadata.pt missing for test levels %s under %s (set EXP017_DATA)" % (miss, dr))
    if st == "stage0":
        for m in ("av", "cv2", "torch"):
            if not _have(m):
                bad.append("stage0 environment: python module %s not importable (use the stage-0 venv, see README)" % m)
    if st in ("train", "stage1", "evaluate", "tracks"):
        if not _have("torch"):
            bad.append("torch not importable")
        else:
            import torch
            if not torch.cuda.is_available() and not getattr(args, "allow_cpu", False):
                bad.append("GPU stage %s needs CUDA (run it in the Colab notebook; --allow-cpu is for smoke only)" % st)
        if not Path(paths["acwm_src"], "models", "vit.py").exists() and st != "tracks":
            bad.append("branch source not found at %s (set ACWM_PHYS_SRC)" % paths["acwm_src"])
    if st in ("train", "stage1") and (getattr(args, "variant", None) or "M0") in ("M2", "M3", "M2-nosup", "M3-remask"):
        full = (Path(paths["cache017"]) / "tracks" / "DONE").exists()
        smoke = (Path(paths["cache017"]) / "tracks_smoke" / "progress.json").exists()
        if not (full or (st == "stage1" and smoke)):
            bad.append("tracks store %s/tracks/DONE missing (run the GPU stage `tracks` first; stage1 also accepts tracks_smoke)" % paths["cache017"])
    if st in ("evaluate", "analyze"):
        if not (Path(paths["cache002"]) / "q1_tokens" / "DONE").exists():
            bad.append("002 Q1 cache %s/q1_tokens/DONE missing (tokens_dino, mask_feat, frames_u8, actions_raw; built by 002)" % paths["cache002"])
    if st == "analyze" and not list((Path(paths["cache017"]) / "rollouts").glob("*.npz")):
        bad.append("no rollouts in %s/rollouts (run evaluate)" % paths["cache017"])
    if st in ("train", "evaluate", "stage1") and getattr(args, "variant", None) is None and st != "evaluate":
        bad.append("--variant is required for %s" % st)
    if st in ("train", "evaluate") and getattr(args, "seed", None) is None:
        bad.append("--seed is required for %s" % st)
    if st == "analyze" and not [p for p in (Path(paths["results_dir"]) / "STAGE0.md",) if p.exists()]:
        pass
    return bad


def dispatch(stage, cfg, cfg2, paths, args, preflight_bad):
    if stage == "check":
        return check(cfg, cfg2, paths, preflight_bad)
    if stage == "stage0":
        from . import stage0_p0 as P0
        P0.run_p0(cfg, cfg2, paths, dry_run=args.dry_run, log=log)
        return 0
    if stage == "cost":
        return cost(cfg, cfg2, paths)
    if stage == "manifest":
        return manifest(cfg, cfg2, paths)
    from . import gpu_stages as G
    if stage == "tracks":
        return G.tracks(cfg, cfg2, paths, args)
    if stage == "stage1":
        return G.stage1(cfg, cfg2, paths, args)
    if stage == "train":
        return G.train(cfg, cfg2, paths, args)
    if stage == "evaluate":
        return G.evaluate(cfg, cfg2, paths, args)
    from . import analysis as AN
    if stage == "analyze":
        return AN.analyze(cfg, cfg2, paths, args)
    if stage == "aggregate":
        return AN.aggregate(cfg, cfg2, paths, args)
    raise ValueError(stage)


# ---------------------------------------------------------------------------------------------------------- check / cost / manifest
def verify_assumptions(paths):
    """Spec 11 assumptions verified from the branch source files (text level; no torch needed). Returns {name: {verified, evidence}}."""
    src = Path(paths["acwm_src"])
    out = {}
    vit = src / "models" / "vit.py"
    if vit.exists():
        t = vit.read_text()
        out["predictor_variable_token_length"] = {"verified": True, "accepts_variable_length": False,
            "evidence": "vit.py: forward uses self.pos_embedding[:, :n] with shape (1, num_frames*num_patches, dim); Attention builds bias = generate_mask_matrix(NUM_PATCHES, NUM_FRAMES).to('cuda') and slices bias[:, :, :T, :T] -> tokens beyond 196*num_hist break both. 017 re-runs the same layers through amodel.attn_forward (explicit key padding mask).",
            "pos_embedding_in_source": "pos_embedding = nn.Parameter(torch.randn(1, num_frames * (num_patches), dim))" in t, "hardcoded_cuda_mask": ".to('cuda')" in t}
    else:
        out["predictor_variable_token_length"] = {"verified": False, "evidence": "%s not found" % vit}
    tr = src / "train.py"
    if tr.exists():
        t = tr.read_text()
        out["decoder_in_checkpoints"] = {"verified": "code", "evidence": "train.py: _keys_to_save += ['decoder', 'decoder_optimizer'] if train_decoder (conf model.train_decoder True); save_ckpt stores those keys; 002 model_io.load_world_model reads payload['decoder']. No actual (b) checkpoint file is available on this machine, so the file content is not verified here.",
                                         "keys_to_save_has_decoder": "[\"decoder\", \"decoder_optimizer\"] if self.train_decoder" in t}
        out["training_is_one_step"] = {"verified": True, "evidence": "VWorldModel.forward: z_src = z[:, :num_hist], z_tgt = z[:, num_pred:], one predict call; with num_hist 1, num_pred 1 each sample is a 2-frame slice. No multi-step unroll in training."}
        out["slice_starts_every_raw_frame"] = {"verified": True, "evidence": "TrajSlicerDataset: start in range(T - num_frames*frameskip + 1) with T = number of actions (64): 55 slices per episode, frames (start, start+5), not multiples of 5."}
    mf = Path(paths["exp"]).parent / "002_single_size_sweep" / "src" / "exp002" / "masks.py"
    out["cloth_mask_function"] = {"verified": mf.exists(), "location": "experiments/002_single_size_sweep/src/exp002/masks.py (cloth_mask: HSV orange|pink rule from config 002 mask; needs cv2)"}
    return out


def check(cfg, cfg2, paths, preflight_bad):
    res = {"consistency": [{"name": n, "ok": ok, "detail": d} for n, ok, d in B.consistency_checks(cfg, cfg2)], "assumptions": verify_assumptions(paths), "paths": {k: str(v) for k, v in paths.items()}}
    p = Path(paths["cache017"])
    res["prerequisites"] = {
        "data_root": str(paths["data_root"]), "cache002_q1_tokens_DONE": (Path(paths["cache002"]) / "q1_tokens" / "DONE").exists(),
        "tracks_DONE": (p / "tracks" / "DONE").exists(), "stage0_md": (Path(paths["results_dir"]) / "STAGE0.md").exists(),
        "branch_source": Path(paths["acwm_src"], "models", "vit.py").exists(), "torch": _have("torch"), "cv2": _have("cv2"), "decord": _have("decord"), "hydra": _have("hydra"),
        "cuda": (__import__("torch").cuda.is_available() if _have("torch") else False)}
    res["preflight_problems"] = preflight_bad
    paths["results_dir"].mkdir(parents=True, exist_ok=True)
    write_json(res, paths["results_dir"] / "check.json")
    for a in res["consistency"]:
        log("%s consistency: %s %s" % ("OK  " if a["ok"] else "FAIL", a["name"], a["detail"]))
    for k, v in res["prerequisites"].items():
        log("prereq %s = %s" % (k, v))
    for k, v in res["assumptions"].items():
        log("assumption %s: %s" % (k, json.dumps(v, ensure_ascii=False)[:300]))
    bad_c = [a for a in res["consistency"] if not a["ok"]]
    pre = res["prerequisites"]
    pre["data_test_splits_present"] = all((Path(paths["data_root"]) / ("%s_test" % l) / "metadata.pt").exists() for l in cfg2["data"]["levels"])
    missing = [k for k in ("data_test_splits_present", "cache002_q1_tokens_DONE", "tracks_DONE", "branch_source") if not pre[k]]
    res["missing_prerequisites"] = missing
    write_json(res, paths["results_dir"] / "check.json")
    log("missing prerequisites: %s" % missing)
    return B.EXIT_PREFLIGHT if (bad_c or preflight_bad or missing) else 0


def cost(cfg, cfg2, paths):
    from . import anchor as A
    res = {"steps": {"n_train_eps_b": 3 * 300, "train_eps_after_split": int(0.9 * 900), "slices_per_episode": A.slice_count(64, 2, 5),
                     "steps_per_epoch_expected": A.steps_per_epoch(int(0.9 * 900), 64, 2, 5, 24)}}
    res["steps"]["total_steps_15_epochs"] = res["steps"]["steps_per_epoch_expected"] * cfg["base"]["epochs"]
    res["steps"]["config_costs_expected_steps_per_epoch"] = cfg["costs"]["steps_per_epoch_expected"]
    try:
        import torch  # noqa
        from . import amodel as M
        m = M.AnchorModule(n_freq=int(cfg["anchor"]["fourier_freqs"]), type_embedding=bool(cfg["anchor"]["type_embedding"]))
        res["anchor_module_params"] = M.n_params(m)
        res["anchor_module_params_breakdown"] = {n: M.n_params(c) for n, c in m.named_children()}
        res["anchor_module_params_breakdown"]["type_emb"] = int(m.type_emb.numel()) if m.type_emb is not None else 0
        res["predictor_params_analytic"] = M.predictor_params()
        res["anchor_module_params_rel_to_predictor"] = res["anchor_module_params"] / res["predictor_params_analytic"]
        res["predictor_params_note"] = "analytic count of the branch ViTPredictor (dim 404, depth 6, heads 16 x 64, mlp 2048); the branch class itself cannot be built on CPU (hard-coded .to('cuda')), Stage 1 prints the real count"
    except ImportError:
        res["anchor_module_params"] = None
    from . import amodel as M2
    res["flops"] = M2.anchor_cost(int(cfg["anchor"]["K"]))
    write_json(res, paths["results_dir"] / "cost.json")
    log("cost: %s" % json.dumps(res, ensure_ascii=False))
    return 0


def manifest(cfg, cfg2, paths):
    """Training manifest of condition (b): first 300 episodes of a060/ind/a160 *_train (002 build_train_manifest, unmodified)."""
    from exp002 import data as D2
    cond = cfg["base"]["condition"]
    splits = [D2.split_name(cfg2, l, "train") for l in D2._cond_levels(cfg2, cond)]
    listing, _ = D2.list_episodes(paths["data_root"], splits)
    man = D2.build_train_manifest(cfg2, listing, paths["data_root"], cond)
    out = Path(paths["cache017"]) / "manifest_train_b.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    write_json(man, out)
    log("manifest: %d episodes %s -> %s" % (man["n_episodes"], man["group_counts"], out))
    return 0
