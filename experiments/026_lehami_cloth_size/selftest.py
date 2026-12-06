"""CPU selftest of experiment 026 (no GPU, no decord, no real data needed; the real local cloth_sim metadata is used when present).

Covers: the mid4 episode rule (against a verbatim copy of thread0's ``pick``), roles, action statistics, clips, the probe
(against an independent computation with exp002's own statistics), both rollout feature extractors (DINO-WM against
exp002's ``model_io.rollout``), the verdict rules (met / not_met / boundary / not_evaluable / precondition fail) and the
whole runner on a tiny synthetic cloth dataset with a stub DINO-WM: --check, approval refusal, stages, results.json,
resume, failure paths, smoke.
Run: python experiments/026_lehami_cloth_size/run.py --selftest
"""
from __future__ import annotations

import json
import math
import re
import shutil
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch
import yaml

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))

from lehami import cloth_data as cd  # noqa: E402
from lehami import cloth_qualitative as cq  # noqa: E402
from lehami import planning_precision as pp  # noqa: E402
from lehami import cloth_experiment as ce  # noqa: E402
from lehami import cloth_probe as cp  # noqa: E402
from lehami import experiment as exp  # noqa: E402
from lehami import frame_cache as fc  # noqa: E402
from lehami import verdict as vd  # noqa: E402

PASS, FAIL = [], []
REAL_CFG = yaml.safe_load((HERE / "config.yaml").read_text())
LOCAL_CLOTH = Path.home() / "cloth_sim"


def check(name: str, ok: bool, detail: str = "") -> None:
    (PASS if ok else FAIL).append(name)
    print(f"[{'PASS' if ok else 'FAIL'}] {name} {detail}", flush=True)


def reference_pick(names, rules):
    """Verbatim logic of ``pick`` in thread0 branch hanbin5/ood-pull repro/colab/predictor_long.py (train indices only)."""
    train = []
    for i, n in enumerate(names):
        num = int(re.search(r"(\d+)", n.split("episode")[-1]).group(1))
        g = n.split("_episode")[0] if "_episode" in n and not n.startswith("episode") else "all"
        rule = rules.get(g, "none")
        use = rule == "all" or (rule == "even" and num % 2 == 0) or (rule == "odd" and num % 2 == 1)
        if rule.startswith("mod"):
            m, rs = rule[3:].split("=")
            use = num % int(m) in {int(r) for r in rs.split(".")}
        if use:
            train.append(i)
    return train


# ------------------------------------------------------------------------------------------------ unit tests


def test_selection() -> None:
    names = [f"episode_{i:05d}.mp4" for i in range(2000)]
    rule = "mod40=" + ".".join(str(i) for i in range(19))
    ref = reference_pick(names, {"all": rule})
    mine = cd.select_episodes([cd.episode_number(n) for n in names], REAL_CFG["data"]["select"]["residues"], 40)
    check("mid4 rule == thread0 pick on 2000 synthetic names", ref == mine and len(mine) == 950, f"({len(mine)})")
    check("config residues are 0..18", REAL_CFG["data"]["select"]["residues"] == list(range(19)))
    check("episode_number reads 'episode_00123.mp4' as 123", cd.episode_number("episode_00123.mp4") == 123)
    if (LOCAL_CLOTH / "a060_train" / "metadata.pt").is_file():
        for level in ("a060", "a160"):
            meta = cd.load_metadata(LOCAL_CLOTH / f"{level}_train")
            nums = cd.meta_numbers(meta)
            pos = cd.select_episodes(nums, REAL_CFG["data"]["select"]["residues"], 40)
            refp = reference_pick([Path(e["video_path"]).name for e in meta], {"all": rule})
            check(f"real {level}_train metadata: 950 selected, equal to pick", len(pos) == 950 and pos == refp and len(meta) == 2000)
        meta = cd.load_metadata(LOCAL_CLOTH / "ind_train")
        mean, std = cd.action_stats(meta, REAL_CFG["data"]["action_dims"])
        allv = torch.cat([e["actions"][:, [0, 1, 2, 4, 5, 6]].float() for e in meta])
        check("action stats of real ind_train: 6 dims, std > 0", mean.shape == (6,) and bool((std > 0).all())
              and torch.allclose(mean, allv.mean(0)) and torch.allclose(std, allv.std(0) + 1e-6), f"mean {mean.tolist()}")
    else:
        print("[SKIP] real local cloth_sim metadata not present")
    roles = cd.level_roles(REAL_CFG["data"])
    check("roles: trained = mid4, interp = ind, extrap = 4 end sizes",
          [l for l, r in roles.items() if r == "trained"] == ["a060", "a080", "a125", "a160"]
          and [l for l, r in roles.items() if r == "interp"] == ["ind"]
          and sorted(l for l, r in roles.items() if r == "extrap") == ["a026", "a040", "a200", "a248"])
    check("probe settings equal 002's config (alphas, folds, area ratios, levels)", cp.check_against_002(REAL_CFG["probe"], REAL_CFG["data"]) == [],
          str(cp.check_against_002(REAL_CFG["probe"], REAL_CFG["data"])))
    t = REAL_CFG["train"]
    check("default length = 61,875 steps = 15 x 4,125, batch 24", t["total_steps"] == 61875 and t["steps_per_epoch"] == 4125 and t["batch_size"] == 24
          and ce.total_steps_and_epochs(t) == (61875, 4125, 15))
    try:
        ce.total_steps_and_epochs({"total_steps": 10, "steps_per_epoch": 4})
        check("total_steps not a multiple of steps_per_epoch is refused", False)
    except ValueError:
        check("total_steps not a multiple of steps_per_epoch is refused", True)
    # resize: float -> uint8 round trip and shape
    x = torch.rand(2, 3, 32, 32)
    r = cd.resize_float(x, 16)
    ref = (torch.nn.functional.interpolate(x, size=(16, 16), mode="bilinear", antialias=True, align_corners=False).clamp(0, 1) * 255).round().byte().permute(0, 2, 3, 1).numpy()
    check("resize_float shape / equals F.interpolate", r.shape == (2, 16, 16, 3) and r.dtype == np.uint8 and (r == ref).all())
    u = np.random.RandomState(0).randint(0, 256, (2, 4, 4, 3)).astype(np.uint8)
    m = cd.to_model_input(u)
    check("to_model_input maps 0..255 to [-1, 1] channel first", m.shape == (2, 3, 4, 4) and abs(float(m.min()) + 1) < 1.0 and torch.allclose(m[0, 0], torch.from_numpy(u[0, :, :, 0]).float() / 127.5 - 1))
    a = torch.arange(64 * 2).float().reshape(64, 2)
    ch = cd.chunk_actions(a, 5, 5, 2)
    check("chunk_actions (n f) d -> n (f d)", ch.shape == (2, 10) and torch.equal(ch[1], a[10:15].reshape(-1)) and torch.equal(ch[0], a[5:10].reshape(-1)))


def test_probe() -> None:
    rng = np.random.RandomState(3)
    levels = ["a026", "a060", "ind", "a160", "a248"]
    data = dict(REAL_CFG["data"])
    roles = {"a026": "extrap", "a060": "trained", "ind": "interp", "a160": "trained", "a248": "extrap"}
    ratio = data["area_ratio"]
    rows = [{"part": "train", "level": l, "nominal_log_area": float(np.log(ratio[l])), "role": roles[l]} for l in ["a060", "a160"] for _ in range(30)]
    n_train = len(rows)
    rows += [{"part": "test", "level": l, "nominal_log_area": float(np.log(ratio[l])), "role": roles[l]} for l in levels for _ in range(12)]
    y = np.array([r["nominal_log_area"] for r in rows])
    feats = np.stack([np.stack([y * (1 - 0.05 * k) + rng.normal(0, 0.3, len(y)), rng.normal(size=len(y)), rng.normal(size=len(y))], -1) for k in range(3)], 1).astype(np.float32)
    pcfg = dict(REAL_CFG["probe"], seeds=[0, 1])
    res = cp.probe_model(feats, rows, n_train, pcfg, levels, [0, 1, 2])
    # independent: exp002 ridge + exp002 stats
    from exp002 import directions as D
    from exp002 import stats as ST
    ytr, yte = y[:n_train], y[n_train:]
    unseen = np.array([roles[r["level"]] in ("interp", "extrap") for r in rows[n_train:]])
    ok = True
    for k in (0, 2):
        per = []
        for s in (0, 1):
            m = D.ridge_fit(feats[:n_train, k].astype(np.float64), ytr, np.arange(n_train), pcfg["ridge_alphas"], 3, s)
            h = D.ridge_predict(m, feats[n_train:, k])
            S = ST.episode_stats(yte[unseen], h[unseen], np.arange(unseen.sum()), int(unseen.sum()))
            per.append(float(ST.metric_from_sums(S.sum(0), "r2")))
        ok &= abs(np.mean(per) - res["steps"][str(k)]["r2_unseen"]) < 1e-9
    check("probe r2_unseen equals independent exp002 ridge + exp002 r2 (steps 0 and 2)", bool(ok))
    c = res["steps"]["0"]
    check("probe on informative feature: real r2 high, permutation r2 not", c["r2_unseen"] > 0.5 and c["perm_r2_unseen"] < c["r2_unseen"] - 0.3,
          f"(real {c['r2_unseen']:.3f}, perm {c['perm_r2_unseen']:.3f})")
    check("probe cell keys", all(k in c for k in ("r2_unseen", "r2_trained", "r2_all", "perm_r2_unseen", "mae_unseen", "r2c_unseen", "alpha_probe_seeds", "level_mean_pred")))
    check("level means of the prediction increase with size", c["level_mean_pred"]["a026"] < c["level_mean_pred"]["ind"] < c["level_mean_pred"]["a248"])
    again = cp.probe_model(feats, rows, n_train, pcfg, levels, [0])
    check("probe is deterministic", again["steps"]["0"]["r2_unseen"] == c["r2_unseen"] and again["steps"]["0"]["perm_r2_unseen"] == c["perm_r2_unseen"])


def paired(l12, d12, l0=0.8, d0=0.8, p0=0.0):
    def cell(v, pre):
        return {"r2_unseen": v, "perm_r2_unseen": pre}
    return {"probe": {"lehami": {"steps": {"0": cell(l0, p0), "12": cell(l12, 0.0)}}, "dinowm": {"steps": {"0": cell(d0, p0), "12": cell(d12, 0.0)}}}}


def test_verdict() -> None:
    crit = REAL_CFG["criteria"]["cloth_size"]

    def judge(per_seed, smoke=False, seeds=(0, 1, 2)):
        res = {"seeds": {str(s): per_seed[s] for s in per_seed}}
        return vd.judge({"cloth_size": crit}, {"cloth_size": res}, list(seeds), smoke)["cloth_size"]

    good = {s: paired(0.7, 0.55) for s in range(3)}
    check("verdict: 3/3 differences 0.15 -> criterion_met", judge(good)["status"] == "criterion_met")
    one_bad = dict(good)
    one_bad[1] = paired(0.60, 0.55)
    j = judge(one_bad)
    check("verdict: one seed 0.05 -> criterion_not_met, seed 1 not passed", j["status"] == "criterion_not_met" and not j["seeds"]["1"]["passed"] and j["seeds"]["0"]["passed"])
    boundary = {s: paired(0.3, 0.2) for s in range(3)}  # 0.3 - 0.2 = 0.09999999999999998
    check("verdict: boundary 0.10 passes (1e-9 tolerance)", judge(boundary)["status"] == "criterion_met")
    just_below = {s: paired(0.7, 0.6 + 1e-6) for s in range(3)}
    check("verdict: 0.10 - 1e-6 does not pass", judge(just_below)["status"] == "criterion_not_met")
    neg = {s: paired(0.4, 0.7) for s in range(3)}
    check("verdict: DINO-WM better -> criterion_not_met", judge(neg)["status"] == "criterion_not_met")
    pre_fail = {s: paired(0.7, 0.5) for s in range(3)}
    pre_fail[2] = paired(0.7, 0.5, l0=0.05, p0=0.0)
    j = judge(pre_fail)
    check("verdict: precondition fails for one seed/model -> not_evaluable (even if the differences pass)",
          j["status"] == "not_evaluable" and "precondition" in j["reason"] and not j["precondition"]["seeds"]["2"]["lehami"]["passed"]
          and j["precondition"]["seeds"]["2"]["dinowm"]["passed"], j.get("reason", ""))
    pre_edge = {s: paired(0.7, 0.5, l0=0.10, d0=0.10, p0=0.0) for s in range(3)}
    check("verdict: precondition gap exactly 0.10 passes", judge(pre_edge)["status"] == "criterion_met")
    pre_fail2 = {s: paired(0.7, 0.5, l0=0.9, d0=0.9, p0=0.85) for s in range(3)}  # r2 high but not above the permutation control
    check("verdict: step-0 r2 above 0.10 but not above its permutation control -> not_evaluable", judge(pre_fail2)["status"] == "not_evaluable")
    check("verdict: smoke -> not_evaluable with numbers", judge(good, smoke=True)["status"] == "not_evaluable" and judge(good, smoke=True)["reason"] == "smoke run"
          and abs(judge(good, smoke=True)["seeds"]["0"]["difference"] - 0.15) < 1e-12)
    missing = {0: good[0], 1: good[1]}
    check("verdict: seed 2 missing -> not_evaluable", judge(missing)["status"] == "not_evaluable" and "missing" in judge(missing)["reason"])
    nan = dict(good)
    nan[0] = paired(float("nan"), 0.5)
    check("verdict: NaN -> not_evaluable", judge(nan)["status"] == "not_evaluable")
    err = {s: {"probe": {"error": "exit code 1"}} for s in range(3)}
    check("verdict: failed probe stage (error record) -> not_evaluable", judge(err)["status"] == "not_evaluable")
    check("verdict: old rules still dispatched", vd.judge({"x": {"metric": "success", "rule": "gain", "margin": 0.1}}, {}, [0], False)["x"]["status"] == "not_evaluable")


def test_extractors() -> None:
    from lehami.models.lehami_world_model import LeHamiWorldModel

    torch.manual_seed(0)
    enc = ce.StubEncoder(16, 16)
    model = LeHamiWorldModel(enc.emb_dim, enc.num_patches, 30, dim=32, num_k_tokens=4, num_v_tokens=4, num_heads=4, history=2, encoder=enc).eval()
    obs0 = torch.randn(3, 1, 3, 16, 16)
    acts = torch.randn(3, 12, 30)
    f = ce.lehami_features(model, obs0, acts)
    check("lehami features shape (B, 13, 2 dim)", tuple(f.shape) == (3, 13, 64))
    # manual
    with torch.no_grad():
        feats = model.encode_features(obs0)
        zk, zv = model.token_extractor(feats)
        rows = [torch.cat([zv.mean(1), zk.mean(1)], -1)]
        for t in range(12):
            zk, zv = model.predict_step(zk, zv, acts[:, t])
            rows.append(torch.cat([zv.mean(1), zk.mean(1)], -1))
    check("lehami features = manual step-by-step rollout, [V | K] order", torch.allclose(f, torch.stack(rows, 1), atol=1e-6))
    # K at step 0 from a single frame does not depend on the frame
    f2 = ce.lehami_features(model, torch.randn(3, 1, 3, 16, 16), acts)
    check("single-frame Z_K at step 0 carries no frame information", torch.allclose(f[:, 0, 32:], f2[:, 0, 32:], atol=1e-6) and not torch.allclose(f[:, 0, :32], f2[:, 0, :32]))
    check("rollout does not change the model's training flag", not model.training)
    # DINO-WM vs exp002 rollout
    sys.path.insert(0, str(HERE.parents[1] / "experiments" / "002_single_size_sweep" / "src"))
    from exp002 import model_io as MIO

    wm = ce.StubDinoWM(ce.StubEncoder(16, 16), 30, 0).eval()
    vis13 = torch.randn(3, 13, 3, 16, 16)
    vis13[:, 0] = obs0[:, 0]
    acts13 = torch.cat([acts, torch.zeros(3, 1, 30)], 1)
    with torch.no_grad():
        z_all = MIO.encode_batch(wm, vis13, acts13)
        ref = MIO.rollout(wm, z_all, acts13, t=0, horizon=12, H=1)  # (B, 12, P, V)
        g = ce.dinowm_features(wm, obs0, acts, 16)
    ref_pooled = ref[..., :16].half().float().mean(2)  # 002 slices the first 384 dims; the stub has 16 visual dims
    step0 = z_all[:, 0, :, :16].half().float().mean(1)
    check("dinowm features steps 1..12 equal experiments/002 model_io.rollout (fp16 -> fp32 patch mean)", torch.allclose(g[:, 1:], ref_pooled, atol=1e-6))
    check("dinowm features step 0 = encoded frame 0", torch.allclose(g[:, 0], step0, atol=1e-6) and tuple(g.shape) == (3, 13, 16))
    obs_other = torch.randn(3, 1, 3, 16, 16)
    check("dinowm features depend on the actions", not torch.allclose(g, ce.dinowm_features(wm, obs0, torch.randn(3, 12, 30), 16)))
    _ = obs_other


def test_precision_and_qualitative_units() -> None:
    """Precision key (026, user request 2026-12-06) and the pieces of the qualitative stage, without the pipeline."""
    check("config: precision tf32, qualitative stage listed, qualitative block with the subset rule",
          REAL_CFG["precision"] == "tf32" and REAL_CFG["stages"][-1] == "qualitative" and REAL_CFG["qualitative"]["per_level"] == 2
          and "qualitative" in REAL_CFG["smoke"] and REAL_CFG["train"]["amp"] is True)
    check("config: train length, seeds, thresholds untouched by the request",
          REAL_CFG["train"]["total_steps"] == 61875 and REAL_CFG["seeds"] == [0, 1, 2] and REAL_CFG["criteria"]["cloth_size"]["margin"] == 0.10)
    saved = (torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32)
    try:
        torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32 = False, True
        r = pp.apply_stage({})
        check("apply_stage: missing key touches nothing and says so",
              (torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32) == (False, True)
              and r["precision"].startswith("not set") and r["allow_tf32"] is False and r["allow_tf32_cudnn"] is True)
        r = pp.apply_stage({"precision": "tf32"})
        check("apply_stage: tf32 sets both flags", torch.backends.cuda.matmul.allow_tf32 and torch.backends.cudnn.allow_tf32
              and r == {"precision": "tf32", "allow_tf32": True, "allow_tf32_cudnn": True})
        r = pp.apply_stage({"precision": "fp32"})
        check("apply_stage: fp32 clears both flags", not torch.backends.cuda.matmul.allow_tf32 and not torch.backends.cudnn.allow_tf32
              and r["precision"] == "fp32")
        try:
            pp.apply_stage({"precision": "bf16"})
            check("apply_stage: bad value raises", False)
        except ValueError:
            check("apply_stage: bad value raises", True)
        torch.backends.cuda.matmul.allow_tf32 = False
        pp.apply({"planning_precision": "tf32"}, planning=False)
        check("existing planning_precision.apply unchanged (non-planning unit touches nothing)", torch.backends.cuda.matmul.allow_tf32 is False)
    finally:
        torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32 = saved
    # subset rule
    levels = REAL_CFG["data"]["levels"]
    rows = [{"part": "train", "level": "a060"}] * 5 + [{"part": "test", "level": l, "number": n} for l in levels for n in range(6)]
    idx = cq.select_subset(rows, 5, levels, 2)
    check("subset: 2 per level x 9 levels, the first two test episodes of each level, levels in config order",
          len(idx) == 18 and [rows[i]["level"] for i in idx] == [l for l in levels for _ in range(2)]
          and [rows[i]["number"] for i in idx] == [0, 1] * 9)
    try:
        cq.select_subset(rows, 5, levels, 7)
        check("subset: per_level above the available test rows is refused", False)
    except ValueError:
        check("subset: per_level above the available test rows is refused", True)
    # latents helpers vs the feature functions
    from lehami.models.lehami_world_model import LeHamiWorldModel

    torch.manual_seed(1)
    enc = ce.StubEncoder(16, 16)
    model = LeHamiWorldModel(enc.emb_dim, enc.num_patches, 30, dim=32, num_k_tokens=4, num_v_tokens=4, num_heads=4, history=2, encoder=enc).eval()
    obs0, acts = torch.randn(3, 1, 3, 16, 16), torch.randn(3, 12, 30)
    lat = cq.lehami_latents(model, obs0, acts)
    pooled = torch.cat([lat["z_v"].mean(2), lat["z_k"].mean(2)], -1)
    check("lehami latents (13 steps, step 0 = extracted state) pool to ce.lehami_features",
          tuple(lat["z_k"].shape) == (3, 13, 4, 32) and torch.allclose(pooled, ce.lehami_features(model, obs0, acts), atol=1e-6))
    wm = ce.StubDinoWM(ce.StubEncoder(16, 16), 30, 0).eval()
    vis = cq.dinowm_visual_latents(wm, obs0, acts, 16)
    check("dinowm visual latents (B, 13, P, 16) patch-mean (fp16) = ce.dinowm_features",
          tuple(vis.shape) == (3, 13, 16, 16) and torch.allclose(vis.half().float().mean(2), ce.dinowm_features(wm, obs0, acts, 16), atol=1e-6))
    ok, why = cq.decoder_status(wm)
    check("decoder_status: stub without decoder -> not available, reason given", not ok and "no decoder" in why, why)

    class Dec(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.lin = torch.nn.Linear(16, 3 * 4 * 4)

        def forward(self, z):  # (n, 1, P, V) -> ((n, 3, 16, 16), diff), as thread0's decoder (P = 16 patches of 4 x 4 pixels)
            n = z.shape[0]
            x = self.lin(z.flatten(0, 1)).reshape(n, 4, 4, 3, 4, 4)  # (n, gy, gx, c, y, x)
            return x.permute(0, 3, 1, 4, 2, 5).reshape(n, 3, 16, 16), torch.zeros(())

    wm.decoder = Dec()
    ok, why = cq.decoder_status(wm)
    dec = cq.decode_visual(wm, vis[:2], chunk=5)
    check("decoder_status with a decoder, decode_visual (B, T, 3, H, W), chunked == unchunked",
          ok and tuple(dec.shape) == (2, 13, 3, 16, 16) and torch.allclose(dec, cq.decode_visual(wm, vis[:2], chunk=100), atol=1e-6))
    u8 = cq.to_u8(torch.tensor([-2.0, 0.0, 2.0]).reshape(1, 3, 1, 1).expand(1, 3, 2, 2))
    check("to_u8 clips to [-1, 1] and maps to 0..255 channel last", u8.shape == (1, 2, 2, 3) and u8[0, 0, 0].tolist() == [0, 128, 255])


# ------------------------------------------------------------------------------------------------ pipeline fixture


def synth_frames(ratio: float, number: int, rng: np.random.RandomState) -> np.ndarray:
    size, t = 16, 65
    yy, xx = np.mgrid[:size, :size]
    radius = 2.2 * math.sqrt(ratio)
    out = np.empty((t, size, size, 3), np.uint8)
    for i in range(t):
        cx, cy = 8 + 2 * math.sin(0.3 * number), 8 + 0.03 * i
        disc = ((xx - cx) ** 2 + (yy - cy) ** 2) < radius**2
        img = np.full((size, size, 3), 90, np.float32)
        img[disc] = (230, 120, 40)
        out[i] = np.clip(img + rng.normal(0, 3, img.shape), 0, 255).astype(np.uint8)
    return out


def make_fixture(root: Path, n_train_eps: int = 80, n_test: int = 12):
    """cloth_sim-like folder (metadata.pt only; no videos) and a complete frame cache. Returns (data_root, cache_dir)."""
    data_root, cache_dir = root / "cloth_sim", root / "cache"
    rng = np.random.RandomState(0)
    ratio = REAL_CFG["data"]["area_ratio"]
    for level in REAL_CFG["data"]["levels"]:
        for part, n in (("train", n_train_eps), ("test", n_test)):
            if part == "train" and level not in REAL_CFG["data"]["train_levels"] + ["ind"]:
                continue
            split = f"{level}_{part}"
            (data_root / split).mkdir(parents=True, exist_ok=True)
            meta = [{"video_path": f"episode_{i:05d}.mp4", "actions": torch.from_numpy(rng.normal(size=(64, 8)).astype(np.float32)), "length": 65} for i in range(n)]
            torch.save(meta, data_root / split / "metadata.pt")
    return data_root, cache_dir, ratio


def fixture_config(root: Path, data_root: Path, cache_dir: Path, approved: bool = True) -> Path:
    cfg = yaml.safe_load((HERE / "config.yaml").read_text())
    cfg.update(name="fake026", approved=approved, output_dir=str(root / "out"), device="cpu", seeds=[0, 1], drive={"remote": None})
    cfg["data"].update(root=str(data_root), frame_cache={"dir": str(cache_dir)}, image_size=16, probe_train_per_level=10, test_per_level=12)
    cfg["data"]["select"]["expected_per_level"] = 38
    cfg["encoder"] = {"kind": "stub"}
    cfg["model"].update(dim=32, num_k_tokens=4, num_v_tokens=4)
    cfg["train"].update(total_steps=8, steps_per_epoch=4, reference_total_steps=100, batch_size=8, num_workers=0, amp=False, max_val_batches=3)
    cfg["rollout"].update(batch_episodes=16)
    cfg["dinowm"] = {"kind": "stub", "epoch": 15, "visual_dims": 16}
    cfg["probe"]["seeds"] = [0, 1]
    cfg["smoke"] = {"seeds": [0], "data": {"limit": {"train_per_level": 6, "val_per_level": 2, "probe_train_per_level": 4, "test_per_level": 3}},
                    "train": {"total_steps": 4, "steps_per_epoch": 2, "batch_size": 4}, "rollout": {"batch_episodes": 4}}
    path = root / "fake026.yaml"
    path.write_text(yaml.safe_dump(cfg))
    return path


def build_fixture_cache(data_root: Path, cache_dir: Path, ratio) -> None:
    plan = cd.Plan(dict(REAL_CFG["data"], root=str(data_root), probe_train_per_level=10, test_per_level=12,
                        select=dict(REAL_CFG["data"]["select"], expected_per_level=38)))
    orig = cd.decode_resize

    def fake_decode(video, image_size, frames=None):  # the mp4 does not exist: draw the frames from the path
        m = re.search(r"([a-z0-9]+)_(train|test)/episode_(\d+)", str(video))
        level, number = m.group(1), int(m.group(3))
        return synth_frames(ratio[level], number, np.random.RandomState(number))

    cd.decode_resize = fake_decode
    try:
        report = cd.build_cache(plan, str(cache_dir), 16, workers=1)
    finally:
        cd.decode_resize = orig
    check("fixture frame cache built, every split complete", all(r["complete"] for r in report.values()) and len(report) == 13)
    again = cd.build_cache(plan, str(cache_dir), 16, workers=1) if False else None  # decode is faked only above
    _ = again
    return plan


class Dec16(torch.nn.Module):
    """Stub decoder with thread0's call convention: (n, 1, P, V) -> ((n, 3, 16, 16), diff)."""

    def __init__(self):
        super().__init__()
        self.lin = torch.nn.Linear(16, 3 * 4 * 4)

    def forward(self, z):
        n = z.shape[0]
        x = self.lin(z.flatten(0, 1)).reshape(n, 4, 4, 3, 4, 4)
        return torch.tanh(x.permute(0, 3, 1, 4, 2, 5).reshape(n, 3, 16, 16)), torch.zeros(())


def run_cli(config: Path, *extra: str) -> int:
    return ce.main(["--config", str(config), "--no_upload", *extra])


def test_pipeline() -> None:
    root = Path(tempfile.mkdtemp(prefix="sel026_"))
    try:
        data_root, cache_dir, ratio = make_fixture(root)
        plan = build_fixture_cache(data_root, cache_dir, ratio)
        check("plan: 38 selected / 2 val per training size, 12 test per size",
              all(len(plan.train[l]) == 38 and len(plan.val[l]) == 2 for l in plan.train_levels) and all(len(plan.test[l]) == 12 for l in plan.levels))
        check("plan: val episodes are not in the selection (residue 19)", all(not set(plan.train[l]) & set(plan.val[l]) and all(n % 40 == 19 for n in plan.val[l]) for l in plan.train_levels))
        rows, n_train = plan.rows()
        check("rows: probe-training first (4 x 10), then test (9 x 12)", n_train == 40 and len(rows) == 40 + 108 and all(r["part"] == "train" for r in rows[:40]))
        check("cache problems empty", cd.cache_problems(plan, str(cache_dir), 16, deep=True) == [])
        # clips
        ds = cd.ClothClips(plan, str(cache_dir), cd.train_entries(plan, "train"), 6, 5)
        item = ds[0]
        e, s = ds.index[0]
        split, number = ds.entries[e]
        check("clip item shapes and starts 0..39", tuple(item["obs"].shape) == (6, 3, 16, 16) and tuple(item["actions"].shape) == (5, 30) and len(ds) == 38 * 4 * 40)
        last = ds[len(ds) - 1]
        e2, s2 = ds.index[-1]
        manual = plan.actions_of(ds.entries[e2][0], ds.entries[e2][1])[s2 : s2 + 25].reshape(5, 30)
        check("last clip starts at 39 and its action chunks are the 5 x 5 actions after it", s2 == 39 and torch.equal(last["actions"], manual))
        raw = cd.Frames(str(cache_dir)).read(ds.entries[e2][0], ds.entries[e2][1], [39 + 5 * j for j in range(6)])
        check("clip frames are the cached frames at stride 5", torch.allclose(last["obs"], cd.to_model_input(raw)))

        config = fixture_config(root, data_root, cache_dir, approved=False)
        check("check passes", run_cli(config, "--check") == 0)
        check("main run refused without approval (exit 2)", run_cli(config) == 2)
        config = fixture_config(root, data_root, cache_dir)
        check("main run exit 0", run_cli(config) == 0)
        out = root / "out"
        res = json.loads((out / "results.json").read_text())
        check("no failed stages", res["failed_stages"] == [], str(res["failed_stages"]))
        for s in (0, 1):
            check(f"seed {s}: four stage files + checkpoints + features", all((out / f"s{s}" / f"{st}.json").is_file() for st in ce.STAGES)
                  and (out / f"s{s}" / "train" / "last.pt").is_file() and (out / f"s{s}" / "features_lehami.npz").is_file())
        tr = res["datasets"]["cloth_size"]["seeds"]["0"]["train"]
        check("train: 8 steps = 2 epochs x 4, projected cost recorded", tr["optimizer_steps"] == 8 and tr["epochs"] == 2 and tr["projected_full_train_seconds"] is not None
              and tr["full_run_reference_steps"] == 100 and tr["num_train_episodes"] == 152 and tr["num_val_episodes"] == 8)
        fl = np.load(out / "s0" / "features_lehami.npz")["feats"]
        fd = np.load(out / "s0" / "features_dinowm.npz")["feats"]
        check("feature shapes (148 rows, 13 steps)", fl.shape == (148, 13, 64) and fd.shape == (148, 13, 16))
        pr = res["datasets"]["cloth_size"]["seeds"]["0"]["probe"]
        # independent recompute of the verdict number from the saved features
        from exp002 import directions as D
        from exp002 import stats as ST
        y = np.array([r["nominal_log_area"] for r in rows])
        unseen = np.array([r["role"] in ("interp", "extrap") for r in rows[n_train:]])
        for model, feats in (("lehami", fl), ("dinowm", fd)):
            per = []
            for ps in (0, 1):
                m = D.ridge_fit(feats[:n_train, 12].astype(np.float64), y[:n_train], np.arange(n_train), REAL_CFG["probe"]["ridge_alphas"], 3, ps)
                h = D.ridge_predict(m, feats[n_train:, 12])
                S = ST.episode_stats(y[n_train:][unseen], h[unseen], np.arange(unseen.sum()), int(unseen.sum()))
                per.append(float(ST.metric_from_sums(S.sum(0), "r2")))
            check(f"{model} step-12 r2_unseen in results.json equals independent recompute", abs(np.mean(per) - pr[model]["steps"]["12"]["r2_unseen"]) < 1e-9)
        check("step-0 read-out works on the synthetic size signal (both models above their permutation control)",
              all(pr[m]["steps"]["0"]["r2_unseen"] - pr[m]["steps"]["0"]["perm_r2_unseen"] > 0.1 for m in ("lehami", "dinowm")),
              str({m: (round(pr[m]["steps"]["0"]["r2_unseen"], 3), round(pr[m]["steps"]["0"]["perm_r2_unseen"], 3)) for m in ("lehami", "dinowm")}))
        v = res["verdict"]["cloth_size"]
        diffs = [e["difference"] for e in v["seeds"].values()]
        want = ("not_evaluable" if not v["precondition"]["passed"] else ("criterion_met" if all(d >= 0.1 - 1e-9 for d in diffs) else "criterion_not_met"))
        check("verdict status consistent with the differences and precondition", v["status"] == want, f"({v['status']}, diffs {diffs})")
        check("curves recorded for both models (13 steps)", all(len(res["curves"]["r2_unseen"][m]["mean"]) == 13 for m in ("lehami", "dinowm")))
        check("plan.json recorded", (out / "plan.json").is_file() and res["plan"]["n_probe_train_rows"] == 40)
        # resume
        stamp = {p: p.stat().st_mtime_ns for p in out.glob("s*/*.json")}
        check("rerun exit 0 and skips finished stages", run_cli(config) == 0 and stamp == {p: p.stat().st_mtime_ns for p in out.glob("s*/*.json")})
        (out / "s1" / "probe.json").unlink()
        (out / "s1" / "extract_dinowm.json").unlink()
        check("resume after deleted stages", run_cli(config) == 0 and (out / "s1" / "probe.json").is_file())
        same = json.loads((out / "results.json").read_text())["datasets"]["cloth_size"]["seeds"]["1"]["probe"]["dinowm"]["steps"]["12"]["r2_unseen"]
        check("redone probe reproduces the number", abs(same - res["datasets"]["cloth_size"]["seeds"]["1"]["probe"]["dinowm"]["steps"]["12"]["r2_unseen"]) < 1e-12)
        # train resume with nothing left to do
        (out / "s0" / "train.json").unlink()
        (out / "s0" / "extract_lehami.json").unlink()
        (out / "s0" / "probe.json").unlink()
        check("train stage re-entered resumes from last.pt (no extra epoch)", run_cli(config) == 0 and json.loads((out / "s0" / "train.json").read_text())["epochs"] == 2)
        # failure: a lost checkpoint of seed 1
        (out / "s1" / "extract_lehami.json").unlink()
        (out / "s1" / "probe.json").unlink()
        (out / "s1" / "train" / "last.pt").rename(root / "last1.pt")
        # train.json still exists, so only extraction runs and fails
        check("missing checkpoint: exit 1, extract failed, probe not run", run_cli(config) == 1)
        r2 = json.loads((out / "results.json").read_text())
        check("failed stages recorded", "cloth_size/1/extract_lehami" in r2["failed_stages"] and "cloth_size/1/probe" in r2["failed_stages"], str(r2["failed_stages"]))
        check("failed stage -> verdict not_evaluable", r2["verdict"]["cloth_size"]["status"] == "not_evaluable")
        (root / "last1.pt").rename(out / "s1" / "train" / "last.pt")
        check("retry after restoring the checkpoint exit 0", run_cli(config) == 0 and (out / "s1" / "probe.json").is_file())

        # ---- precision key and qualitative stage (user request 2026-12-06)
        tr0 = json.loads((out / "s0" / "train.json").read_text())
        check("every stage json records the precision (tf32, flags True)", all(
            json.loads((out / f"s{s}" / f"{st}.json").read_text()).get("precision") == "tf32"
            and json.loads((out / f"s{s}" / f"{st}.json").read_text()).get("allow_tf32") is True
            and json.loads((out / f"s{s}" / f"{st}.json").read_text()).get("allow_tf32_cudnn") is True for s in (0, 1) for st in ce.STAGES))
        check("provenance records precision tf32", res["provenance"]["precision"] == "tf32" and tr0["amp"] is False)
        qd = out / "qualitative"
        q0 = json.loads((out / "s0" / "qualitative.json").read_text())
        check("qualitative: 18 subset episodes (2 x 9 levels), rule recorded, 'not part of the verdict'",
              len(q0["subset"]) == 18 and [e["level"] for e in q0["subset"]] == [l for l in REAL_CFG["data"]["levels"] for _ in range(2)]
              and "not part of the verdict" in q0["note"] and q0["subset_rule"].startswith("first 2 test episodes"))
        strips = sorted((qd / "episodes").glob("*_real.png"))
        from PIL import Image
        im = Image.open(strips[0])
        check("qualitative: 18 real strips, 13 frames wide (16 px each)", len(strips) == 18 and im.size == (13 * 16, 16), str(im.size))
        for s in (0, 1):
            fs_ = [qd / f"s{s}" / n for n in ("area_ratio_per_episode.png", "area_ratio_by_level.png", "loss_curves.png", "predictions.json", "rollout_latents.npz")]
            check(f"qualitative seed {s}: plots, predictions.json and latents written", all(f.is_file() and f.stat().st_size > 0 for f in fs_))
        pj = json.loads((qd / "s0" / "predictions.json").read_text())
        pr0 = res["datasets"]["cloth_size"]["seeds"]["0"]["probe"]
        ref_levels = pr0["lehami"]["steps"]["12"]["level_mean_pred"]
        check("qualitative predictions.json: 9 levels x 12 episodes at step 12, finite, 13 steps per episode",
              set(pj["by_level"]["lehami"]["12"]) == set(REAL_CFG["data"]["levels"]) and len(pj["predicted_area_ratio_per_episode"]["dinowm"][0]) == 13
              and all(math.isfinite(v["mean"]) and v["n"] == 12 for v in pj["by_level"]["lehami"]["12"].values()) and len(ref_levels) == 9)
        chk = q0["probe_refit"]["check_vs_probe_json"]
        check("qualitative: refit r2_unseen of probe seed 0 equals probe.json's (diff < 1e-9), alphas equal, both models",
              all(chk[m]["max_abs_r2_unseen_diff_vs_probe_json"] is not None and chk[m]["max_abs_r2_unseen_diff_vs_probe_json"] < 1e-9
                  and chk[m]["alpha_equal_to_probe_json"] is True and chk[m]["n_checked_fits"] == 13 for m in ("lehami", "dinowm")), str(chk))
        # independent: per-episode prediction of the first subset episode at step 12 from a fresh ridge fit
        from exp002 import directions as D
        feats = np.load(out / "s0" / "features_lehami.npz")["feats"]
        yy = np.array([r["nominal_log_area"] for r in rows])
        m_ = D.ridge_fit(feats[:n_train, 12].astype(np.float64), yy[:n_train], np.arange(n_train), REAL_CFG["probe"]["ridge_alphas"], 3, 0)
        h_ = D.ridge_predict(m_, feats[n_train:, 12])
        first = q0["subset"][0]["row"] - n_train
        check("qualitative: per-episode predicted area ratio = exp of an independent ridge fit (probe seed 0)",
              abs(pj["predicted_area_ratio_per_episode"]["lehami"][0][12] - math.exp(h_[first])) < 1e-4 * math.exp(h_[first]))
        lz = np.load(qd / "s0" / "rollout_latents.npz")
        check("qualitative latents: LeHami (18, 13, 4, 32) x2, DINO-WM (18, 13, 16, 16) float16, episode ids",
              lz["lehami_z_k"].shape == (18, 13, 4, 32) and lz["lehami_z_v"].shape == (18, 13, 4, 32)
              and lz["dinowm_visual_z"].shape == (18, 13, 16, 16) and lz["dinowm_visual_z"].dtype == np.float16 and len(lz["episode_number"]) == 18)
        # the features file and the latents of the same episode agree (same checkpoint, same inputs)
        i0 = q0["subset"][0]["row"]
        pooled = np.concatenate([lz["lehami_z_v"][0].mean(1), lz["lehami_z_k"][0].mean(1)], -1)
        check("qualitative latents pool to the features file of the extract stage", np.allclose(pooled, feats[i0], atol=1e-4))
        check("qualitative: stub DINO-WM has no decoder -> decoded frames skipped with the reason recorded",
              "dinowm_decoded" in q0["skipped"] and "no decoder" in q0["skipped"]["dinowm_decoded"] and not (qd / "s0" / "dinowm_decoded").exists())
        check("results.json collects the qualitative stage and the verdict is as without it",
              "qualitative" in res["datasets"]["cloth_size"]["seeds"]["0"] and res["verdict"]["cloth_size"]["status"] in ("criterion_met", "criterion_not_met", "not_evaluable"))
        # --unit in this process, a decoder, and skip rule of the main call
        orig_load = ce.load_dinowm

        def with_decoder(cfg, seed, device):
            m, e = orig_load(cfg, seed, device)
            m.decoder = Dec16()
            return m, e

        ce.load_dinowm = with_decoder
        try:
            (out / "s0" / "qualitative.json").unlink()
            check("--unit 0 qualitative (in process) exit 0", run_cli(config, "--unit", "0", "qualitative") == 0)
        finally:
            ce.load_dinowm = orig_load
        q0b = json.loads((out / "s0" / "qualitative.json").read_text())
        dec_pngs = sorted((qd / "s0" / "dinowm_decoded").glob("*.png"))
        im = Image.open(dec_pngs[0]) if dec_pngs else None
        check("qualitative with a decoder: 18 PNGs, two rows (real over decoded), mse by step recorded",
              len(dec_pngs) == 18 and im.size == (13 * 16, 32) and len(q0b["dinowm_decoded"]["mse_to_real_by_step_0_1_scale"]) == 13
              and "dinowm_decoded" not in q0b["skipped"], str(im.size if im else None))
        stamp = (out / "s0" / "qualitative.json").stat().st_mtime_ns
        check("main call skips finished qualitative units", run_cli(config) == 0 and (out / "s0" / "qualitative.json").stat().st_mtime_ns == stamp)
        check("missing_prerequisite: qualitative is runnable when train, extracts and probe are done",
              ce.missing_prerequisite(dict(yaml.safe_load(config.read_text()), output_dir=str(out)), 1, "qualitative") is None)
        (out / "s1" / "probe.json").unlink()
        check("missing_prerequisite: no probe.json -> qualitative 'probe is not done'",
              ce.missing_prerequisite(dict(yaml.safe_load(config.read_text()), output_dir=str(out)), 1, "qualitative") == "probe is not done")
        (out / "s1" / "qualitative.json").unlink()
        check("rerun after deleting probe and qualitative: both redone", run_cli(config) == 0 and (out / "s1" / "probe.json").is_file()
              and (out / "s1" / "qualitative.json").is_file())
        # a config without the qualitative stage / precision runs as before
        bare = yaml.safe_load(config.read_text())
        bare.pop("precision")
        bare["stages"] = ["train", "extract_lehami", "extract_dinowm", "probe"]
        bare["output_dir"] = str(root / "out_bare")
        bpath = root / "bare.yaml"
        bpath.write_text(yaml.safe_dump(bare))
        check("config without precision and qualitative: exit 0, no qualitative files, precision 'not set'",
              run_cli(bpath) == 0 and not (root / "out_bare" / "qualitative").exists() and not (root / "out_bare" / "s0" / "qualitative.json").exists()
              and json.loads((root / "out_bare" / "s0" / "probe.json").read_text())["precision"].startswith("not set")
              and json.loads((root / "out_bare" / "results.json").read_text())["provenance"]["precision"].startswith("not set"))
        badp = dict(yaml.safe_load(config.read_text()), precision="half")
        bpath.write_text(yaml.safe_dump(badp))
        check("precision: bad value is a --check problem (exit 2)", run_cli(bpath, "--check") == 2)
        os_env = __import__("os").environ
        os_env["CLOTH_NUM_WORKERS"] = "1"
        try:
            (out / "s0" / "train.json").unlink()
            check("CLOTH_NUM_WORKERS override is recorded in train.json", run_cli(config, "--unit", "0", "train") == 0
                  and json.loads((out / "s0" / "train.json").read_text())["num_workers"] == 1)
        finally:
            del os_env["CLOTH_NUM_WORKERS"]
        # cache incomplete -> check problem
        victim = next((cache_dir / "a060_train").glob("ep_*.zfr"))
        victim.rename(root / "victim.zfr")
        check("incomplete frame cache is a --check problem (exit 2)", run_cli(config, "--check") == 2)
        (root / "victim.zfr").rename(victim)
        check("check passes again", run_cli(config, "--check") == 0)
        # --force on a probe
        before = json.loads((out / "s0" / "probe.json").read_text())["stage_seconds"]
        check("--force redoes a stage", run_cli(config, "--stages", "probe", "--force") == 0 and json.loads((out / "s0" / "probe.json").read_text())["stage_seconds"] != before)

        # smoke
        check("smoke run exit 0", run_cli(config, "--smoke") == 0)
        sm = json.loads((root / "out_smoke" / "results.json").read_text())
        sv = sm["verdict"]["cloth_size"]
        check("smoke: output in <output_dir>_smoke, seeds [0], verdict not_evaluable (smoke run)", sm["seeds"] == [0] and sv["status"] == "not_evaluable" and sv["reason"] == "smoke run")
        check("smoke: tiny sizes (4 steps, 4 + 4... rows)", sm["datasets"]["cloth_size"]["seeds"]["0"]["train"]["optimizer_steps"] == 4 and sm["plan"]["n_probe_train_rows"] == 16 and sm["plan"]["n_test_per_level"]["ind"] == 3)
    finally:
        shutil.rmtree(root, ignore_errors=True)


def main() -> int:
    torch.manual_seed(0)
    test_selection()
    test_probe()
    test_verdict()
    test_extractors()
    test_precision_and_qualitative_units()
    test_pipeline()
    print(f"\nselftest: {len(PASS)} passed, {len(FAIL)} failed", flush=True)
    for name in FAIL:
        print("  FAILED:", name)
    return 1 if FAIL else 0


if __name__ == "__main__":
    sys.exit(main())
