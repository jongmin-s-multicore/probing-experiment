"""Stage implementations of 021 (see run.py). prep/mkmini are 020 code run against the 021 cache dir; extract is the 021 arm extraction; analyze is analyze.py."""
from __future__ import annotations

import copy
import json
import time
from pathlib import Path

import numpy as np

from . import base as B
from .base import log, read_json, write_json
from exp020 import stages as S20


def run_list(cfg, args):
    return S20.run_list(cfg, args)


def preflight(cfg, cfg2, paths, args):
    """Missing prerequisites (exit 4, no attempt consumed). Reuses the 020 preflight on a config view whose approved.gpu_main_extract is this config's approved.gpu."""
    st = args.stage
    if st in ("check", "selftest", "mkref", "mkmini_local"):
        return []
    if st == "analyze":                      # analysis needs only the extraction files (and the reference); no token cache, so it can be re-run locally from a downloaded pack
        bad = []
        if not list((B.out_dir(paths, args.smoke) / "extract").glob("*.npz")):
            bad.append("no extraction files in %s" % (B.out_dir(paths, args.smoke) / "extract"))
        if not args.smoke and not (Path(paths["data021"]) / "ref020_c3.json").exists():
            bad.append("data/ref020_c3.json missing (python run.py mkref)")
        return bad
    c = copy.deepcopy(cfg)
    c["approved"] = dict(cfg["approved"], gpu_main_extract=bool(cfg["approved"]["gpu"]) or bool(args.smoke))
    bad = S20.preflight(c, cfg2, paths, args)
    bad = [b.replace("config approved.gpu_main_extract is false: the main extraction needs a separate human approval (smoke: use --smoke)", "x") for b in bad]
    bad = [b for b in bad if b != "x"]
    if st == "extract" and not args.smoke:
        bad += B.flag_problems(cfg, B.load_cfg020(cfg))
    if st == "extract" and not args.smoke and not (Path(paths["data021"]) / "ref020_c3.json").exists():
        bad.append("data/ref020_c3.json missing (run: python run.py mkref); the reproduction check needs it")
    return bad


def run_check(cfg, cfg2, paths, args):
    cfg20 = B.load_cfg020(cfg)
    ok_all = True
    for name, ok, detail in B.config_checks(cfg, cfg2, cfg20):
        log("%s %s %s" % ("OK  " if ok else "FAIL", name, detail))
        ok_all &= ok
    log("main-run flag problems (informational): %s" % B.flag_problems(cfg, cfg20))
    ca = S20.code_assumptions(paths)
    log("code assumptions (read from %s): %s" % (paths["acwm_src"], json.dumps(ca)))
    ok_all &= ("error" not in ca)
    td = B.tokens_dir(paths) if hasattr(B, "tokens_dir") else B.B20.tokens_dir(paths)
    if (td / "episodes.json").exists():
        from exp020 import prep as PR
        try:
            log("cache facts: %s" % PR.check_cache(td))
        except Exception as e:
            log("FAIL cache assertions: %r" % (e,))
            ok_all = False
    else:
        log("INFO cache not present locally (%s)" % td)
    log("data/ref020_c3.json present: %s" % (Path(paths["data021"]) / "ref020_c3.json").exists())
    return 0 if ok_all else 1


def run_mkref(cfg, args):
    from . import reference as RF
    src = Path(args.res020) if args.res020 else B.EXP020 / "results.json"
    ref = RF.build_ref(src, args.cov020)
    out = B.EXP_DIR / "data" / "ref020_c3.json"
    write_json(ref, out)
    log("reference written: %s (source %s sha256 %s)" % (out, src, ref["source_sha256"]))
    return 0


def run_prep(cfg, cfg2, paths, smoke):
    """020 prep unchanged (cache checks, coverage of the real masks, readout parameters), written to the 021 cache dir. Then compares with 020's prep summary (recorded only)."""
    from exp020 import prep as PR
    rc = PR.run_prep(cfg, cfg2, paths, smoke)
    cd = B.cache_dir(paths, smoke)
    meta = read_json(cd / "prep_meta.json")
    ref_p = Path(paths["data021"]) / "ref020_c3.json"
    cmp = {"note": "recorded only; the reproduction check on the C3 values is what gates the verdict"}
    meta["cov_sha256"] = B.sha256_file(cd / "cov.npy")
    meta["readout_params_sha256"] = B.sha256_file(cd / "readout_params.npz")
    if ref_p.exists() and not smoke:
        ref = read_json(ref_p)
        p0 = ref["prep020"]
        cmp["cov_sha256_020"] = ref.get("cov020_sha256")
        cmp["cov_equal"] = (ref.get("cov020_sha256") == meta["cov_sha256"]) if ref.get("cov020_sha256") else None
        cmp["tau_all9_021"], cmp["tau_all9_020"] = [d["tau"] for d in meta["rp"]["all9"]], [d["tau"] for d in p0["rp"]["all9"]]
        cmp["tau_ind_021"], cmp["tau_ind_020"] = [d["tau"] for d in meta["rp"].get("ind", [])], [d["tau"] for d in p0["rp"].get("ind", [])]
        cmp["rk_bank_mean_cov_021"] = {k: v["mean_cov"] for k, v in meta["rk"].items()}
        cmp["rk_bank_mean_cov_020"] = {k: v["mean_cov"] for k, v in p0["rk"].items()}
    meta["comparison_with_020_prep"] = cmp
    write_json(meta, cd / "prep_meta.json")
    log("prep comparison with 020: %s" % json.dumps(cmp)[:700])
    return rc


def run_extract(cfg, cfg2, paths, args):
    import torch
    from exp020 import extract as EX20, readouts as RO
    from . import extract as EX
    dev = torch.device("cuda")
    ctx = EX20.Context(cfg, cfg2, paths, args.smoke)
    log("evaluation episodes available for items: %d (%s)" % (len(ctx.eval_idx), "smoke" if args.smoke else "main"))
    prov = B.provenance()
    for cond, seed in run_list(cfg, args):
        rn = B.run_name_21(cfg, cond, seed)
        out_f = B.out_dir(paths, args.smoke) / "extract" / (rn + ".npz")
        if out_f.exists() and not args.force:
            log("%s exists, skip (use --force)" % out_f)
            continue
        t0 = time.time()
        model, tcfg, ep, fp = EX20.load_model(cfg, cfg2, paths, cond, seed, dev, ctx)
        t_load = time.time() - t0
        st = EX20.load_actions_stats(paths, cfg, cond, seed)
        rp, rk = RO.load_params_npz(ctx.params_path, cfg, dev)
        from exp002.masks import cloth_mask  # noqa: F401
        ro = RO.ReadoutSet(rd=RO.RDReadout(RO.make_decoder_fn(model), RO.make_mask_fn(cfg2["mask"]), cfg["extract"]["decode_batch"]), rp=rp, rk=rk)
        arrs, meta = EX.extract_model(model, ctx, st, ro, cfg, dev, args.smoke, tag=rn)
        extra = {"run": rn, "condition": cond, "seed": int(seed), "epoch_loaded": int(ep), "encoder_fingerprint": fp, "seconds_load_model": t_load, "smoke": bool(args.smoke),
                 "seconds_total": time.time() - t0, "config_sha256": B.config_sha256(cfg), "torch": torch.__version__, "gpu": torch.cuda.get_device_name(0), "provenance": prov,
                 "code_version": B.B20.code_version(B.EXP_DIR), "readout_params_sha256": B.sha256_file(ctx.params_path)}
        p = EX20.save_extract(paths, cfg, args.smoke, cond, seed, arrs, meta, extra)
        log("%s saved %s (%.2f MB), %d items, %.1fs total, peak VRAM %s GB" % (rn, p, p.stat().st_size / 1e6, meta["n_items"], extra["seconds_total"], meta.get("peak_vram_gb")))
        del model, ro
        torch.cuda.empty_cache()
    return 0


def dispatch(stage, cfg, cfg2, paths, args):
    if stage == "check":
        return run_check(cfg, cfg2, paths, args)
    if stage == "mkref":
        return run_mkref(cfg, args)
    if stage == "mkmini_local":
        from exp020 import prep as PR
        sel = PR.build_mini_local(cfg, args.out, args.remote)
        log("mini cache with %d rows written to %s/q1_tokens" % (len(sel), args.out))
        return 0
    if stage == "prep":
        return run_prep(cfg, cfg2, paths, args.smoke)
    if stage == "extract":
        return run_extract(cfg, cfg2, paths, args)
    if stage == "analyze":
        from . import analyze as AN
        return AN.run_analyze(cfg, cfg2, paths, args.smoke)
    raise ValueError(stage)
