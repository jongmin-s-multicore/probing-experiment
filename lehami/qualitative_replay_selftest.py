"""CPU selftest of lehami.qualitative_replay with a mock simulator (no dm_control, no thread0).

    conda run -n lab07 python -m lehami.qualitative_replay_selftest
"""
from __future__ import annotations

import hashlib
import json
import os
import sys
import tempfile
from pathlib import Path

import numpy as np
import yaml

from . import qualitative_replay as qr

RESULTS = []


def check(name: str, ok: bool, detail: str = "") -> None:
    RESULTS.append(bool(ok))
    print(f"[{'ok' if ok else 'FAIL'}] {name} {detail}")


class MockEnv:
    action_dim = 1


class MockReplayer:
    """Replays by summing the actions: 'success' iff the sum > 0, 'return' = the sum. Frames are constant images."""
    kind = "mock"

    def __init__(self, cfg, flip_success_for=()):
        self.env = MockEnv()
        self.flip = set(flip_success_for)
        self.calls = []

    def replay(self, episode_id, actions, extra):
        self.calls.append(int(episode_id))
        s = float(np.sum(actions))
        frames = [np.full((32, 32, 3), min(255, 10 * t), np.uint8) for t in range(len(actions) + 1)]
        ok = s > 0
        if int(episode_id) in self.flip:
            ok = not ok
        return {"frames": frames, "goal": np.full((32, 32, 3), 200, np.uint8), "success": ok, "return": s}


def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def replan_checks() -> None:
    import pickle

    import torch

    from . import action_record as ar
    from . import qualitative_replan as rp

    # --- action_record: off by default
    ar.begin({})
    ar.put_dmc(1, np.zeros((4, 1)))
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        check("action_record off by default: nothing written", ar.flush(tmp / "u.json") is None and not list(tmp.iterdir()))
        ar.begin({"record_actions": True})
        check("config record_actions turns it on", ar.enabled())
        ar.begin({})
        os.environ["LEHAMI_RECORD_ACTIONS"] = "1"
        check("env LEHAMI_RECORD_ACTIONS=1 turns it on", ar.begin({}))
        os.environ.pop("LEHAMI_RECORD_ACTIONS")
        # Push-T planner wrapper: (b, t, f*d) normalised -> (b, t*f, d) denormalised; inf action_len -> all steps
        class Pre:
            def denormalize_actions(self, a):
                return a * 2.0 + 1.0

        class Planner:
            def plan(self, *a, **k):
                x = torch.arange(2 * 3 * 4, dtype=torch.float32).reshape(2, 3, 4)  # f = 2, d = 2
                return x, np.array([1.0, np.inf])

        ws = type("W", (), {})()
        ws.planner, ws.evaluator = Planner(), type("E", (), {"preprocessor": Pre()})()
        ar.enable()
        undo = ar.wrap_pusht_planner(ws, 2)
        out = ws.planner.plan()
        undo()
        check("planner restored after undo", "plan" not in vars(ws.planner))
        side = ar.flush(tmp / "plan_default.json", [7, 9])
        z = np.load(side)
        x = np.arange(24, dtype=np.float32).reshape(2, 3, 2, 2).reshape(2, 6, 2) * 2 + 1
        check("sidecar content: shape, denormalised values, ids, action_len (inf -> 6, 1 -> 2)",
              z["actions"].shape == (2, 6, 2) and np.allclose(z["actions"], x) and list(z["episode_ids"]) == [7, 9]
              and list(z["action_len"]) == [2, 6], str(z["action_len"]))
        check("planner return value unchanged", out[0].shape == (2, 3, 4))
        # DMC run_episode: metrics identical with recording off / on, actions recorded when on
        from .dmc_mpc import CemConfig, run_episode

        class Env:
            action_dim, record_steps, reward_min = 1, 10, 0.5

            def reset(self, seed=None):
                self.t = 0

            def render(self):
                return np.zeros((8, 8, 3), np.uint8)

            def step(self, a):
                self.t += 1
                r = float(abs(a[0]) < 0.5)
                return None, r, r, [r] * 4, self.t >= 10

        class Ad:
            action_dim = 1
            rollout_seconds = 0.0

            def context(self, frames, prev):
                return None

            def cost(self, ctx, goal, actions):
                return actions.abs().sum((1, 2))

        cem = CemConfig(horizon=4, n_taken_actions=2, num_samples=16, topk=4, opt_steps=2)
        dev = torch.device("cpu")
        ar.begin({})
        m0 = run_episode(Env(), Ad(), None, cem, 5, 99, dev, 2, 10)
        check("DMC run_episode records nothing when off", ar.flush(tmp / "a.json") is None)
        ar.enable()
        m1 = run_episode(Env(), Ad(), None, cem, 5, 99, dev, 2, 10)
        side = ar.flush(tmp / "b.json")
        z = np.load(side)
        same = all(m0[k] == m1[k] for k in ("return", "reach", "hold", "env_steps", "init_seed", "n_plans"))
        check("DMC metrics identical with recording on / off", same)
        check("DMC sidecar: (1, 10, 1), id 5", z["actions"].shape == (1, 10, 1) and list(z["episode_ids"]) == [5] and list(z["action_len"]) == [10])
        # subset pairs
        pk = tmp / "pairs.pkl"
        pickle.dump({"obs_0": {"visual": np.arange(10)[:, None] * np.ones((10, 1))}, "obs_g": {"visual": np.arange(10.0)}, "state_0": np.arange(10),
                     "state_g": np.arange(10) * 2, "gt_actions": None, "goal_H": 5}, open(pk, "wb"))
        sp = rp.write_subset_pairs(pk, [3, 1, 8], tmp / "sub" / "p.pkl")
        d = pickle.load(open(sp, "rb"))
        check("subset pairs: picked rows in order, goal_H kept", list(d["state_0"]) == [3, 1, 8] and list(d["state_g"]) == [6, 2, 16]
              and d["goal_H"] == 5 and d["gt_actions"] is None and list(d["obs_g"]["visual"]) == [3.0, 1.0, 8.0])

        from .diag_dmc_replan import first_divergence

        a1 = np.zeros((6, 1), np.float32)
        a2 = a1.copy()
        a2[4] = 1e-7
        check("first_divergence: identical -> None, differs at 4, length mismatch -> shorter length",
              first_divergence(a1, a1.copy()) is None and first_divergence(a1, a2) == 4 and first_divergence(a1, a1[:3]) == 3)

        # --- config equality check (re-plan vs original unit json)
        from . import planning_precision as pp
        from .experiment import load_config

        base = {"planning_precision": "tf32", "allow_tf32": True, "allow_tf32_cudnn": True, "alpha": 0.0, "checkpoint": "a/best.pt",
                "checkpoint_sha256": "abc", "protocol": {"n_evals": 50, "seed": 99, "goal_file_path": "/x.pkl", "objective": {"alpha": 0},
                                                         "planner": {"sub_planner": {"num_samples": 300}}},
                "planner_applied": {"k": 5}, "data": {"sha": "1"}}
        c_ok = rp.compare_configs(base, dict(base, protocol=dict(base["protocol"], n_evals=6, goal_file_path="/sub.pkl")))
        check("compare_configs: equal despite subset n_evals / pairs path", c_ok["_all_equal"], str(c_ok))
        no_prec = {k: v for k, v in base.items() if k not in ("planning_precision", "allow_tf32", "allow_tf32_cudnn")}
        c_bad = rp.compare_configs(base, no_prec)
        check("compare_configs flags the missing precision record", not c_bad["_all_equal"] and c_bad["planning_precision"] == "only_in_original")
        c_obj = rp.compare_configs(base, dict(base, alpha=1.0))
        check("compare_configs flags a different objective alpha", c_obj["alpha"]["status"] == "differs")
        rec = pp.apply({"planning_precision": "tf32"}, True)
        st = rp.stamp({"episodes": []}, rec, ["plan", 0, "x"])
        check("stamp records planning_precision / allow_tf32 / allow_tf32_cudnn / unit / smoke / finished_at",
              st["planning_precision"] == "tf32" and st["allow_tf32"] is True and st["allow_tf32_cudnn"] is True
              and st["unit"] == ["plan", 0, "x"] and st["smoke"] is False and "finished_at" in st)
        check("stamp of a re-plan equals the original's precision record", rp.compare_configs(base, st)["planning_precision"] == "equal")
        # every real config of the covered experiments resolves to a target and a precision
        got = {}
        for name in ("024_lehami_pusht_rope", "028_b1_dinowm_pusht", "031_s1_pusht_cem_tune", "032_s1_pusht_upgrade1", "033_s1_cartpole_upgrade1",
                     "034_s1_ballcup_upgrade1", "035_s2_pusht_upgrade2", "036_s2_pusht_damping", "037_s2_pusht_proprio",
                     "038_s2_cartpole_upgrade2", "039_s2_ballcup_upgrade2", "044_token_sweep_cartpole",
                     "029_b2_dinowm_cartpole", "030_b3_dinowm_ballcup"):
            try:
                ec = qr.REPO_ROOT / "experiments" / name
                c, _ = load_config(ec / "config.yaml", False)
                try:
                    ts = rp.build_targets(c, ec, 0)
                except SystemExit as e:        # 033 / 034 / 038 / 039: label needs the selection file, absent locally
                    ts = [] if "not known yet" in str(e) else None
                got[name] = (pp.precision_of(c), [str(t.orig_json.relative_to(c["output_dir"])) for t in ts] if ts is not None else None)
            except Exception as err:
                got[name] = ("ERR", repr(err)[:120])
        bad = {k: v for k, v in got.items() if v[0] == "ERR" or v[1] is None}
        check("real configs: precision read and target built for 14 experiments (incl. 029 / 030 DINO-WM)", not bad, str(bad))
        check("029 / 030 resolve to plan_eval_dinowm.json (no refusal any more)",
              got["029_b2_dinowm_cartpole"][1] == ["s0/plan_eval_dinowm.json"] and got["030_b3_dinowm_ballcup"][1] == ["s0/plan_eval_dinowm.json"], str((got["029_b2_dinowm_cartpole"], got["030_b3_dinowm_ballcup"])))
        ck = tmp / "m.pth"
        ck.write_bytes(b"abc")
        ci = rp.ckpt_info(ck)
        check("ckpt_info: path + sha256 of the file (missing file -> sha None)", ci["sha256"] == hashlib.sha256(b"abc").hexdigest() and rp.ckpt_info(tmp / "none")["sha256"] is None)
        check("extra provenance only in the re-plan does not count as a mismatch",
              rp.compare_configs({"alpha": 0.0}, {"alpha": 0.0, "checkpoint": "x"})["_all_equal"])
        # --max-episodes 1: 1 success + 1 fail; only fails -> 1; Push-T estimate scaled by the batch
        check("max-episodes 1: one success + one fail", qr.select_episodes([0, 1, 0, 1], 1) == [(1, "success"), (0, "fail")])
        check("max-episodes 1: only failures -> one episode, only successes -> one", qr.select_episodes([0, 0, 0], 1) == [(0, "fail")]
              and qr.select_episodes([1, 1], 1) == [(0, "success")])
        info_p = {"ids": list(range(50)), "seconds": [None] * 50}
        est = rp.estimate_minutes(info_p, {"stage_seconds": 6000.0}, [(0, "success"), (1, "fail")], "pusht")
        check("Push-T estimate: 6000 s x 2/50 + 1 min = 5.0 min, upper bound 101.0", est["estimated_gpu_minutes"] == 5.0 and est["upper_bound_minutes"] == 101.0, str(est))
        info_d = {"ids": [1000, 1001], "seconds": [2400.0, 1800.0]}
        est = rp.estimate_minutes(info_d, {}, [(0, "fail")], "dmc")
        check("DMC DINO-WM estimate from plan_seconds_total: 40 min + 1 = 41.0", est["estimated_gpu_minutes"] == 41.0, str(est))
        print("   resolved:", {k: v for k, v in got.items()})

        # --- replan end to end with mock targets
        exp, out = tmp / "exp", tmp / "outputs"
        exp.mkdir()
        (out / "s0").mkdir(parents=True)
        (exp / "config.yaml").write_text(yaml.safe_dump({"output_dir": str(out), "seeds": [0], "seed": 0, "name": "mock"}))
        ids = list(range(200, 210))
        ok = [1, 0, 1, 1, 1, 0, 0, 0, 1, 1]
        orig = out / "s0" / "plan_eval_m1.json"
        orig.write_text(json.dumps({"episodes": [{"init_seed": i, "reach": float(o), "return": 6.0 if o else -6.0, "plan_seconds_total": 30.0}
                                                  for i, o in zip(ids, ok)], "plan_seed": 99}))
        orig_hash = sha(orig)
        calls = []

        def run(sel, work, pairs):
            calls.append(list(sel))
            ar.clear()
            for i in sel:
                ar.put_dmc(i, np.full((12, 1), 0.5 if ok[i - 200] else -0.5))
            return {"episodes": [{"init_seed": i, "reach": float(ok[i - 200]), "return": 6.0 if ok[i - 200] else -6.0} for i in sel]}

        rp.build_targets = lambda cfg, e, seed: [rp.Target("m1", orig, "dmc", run)]
        lst = rp.replan(exp, 3, 0, None, True, False)
        check("--list: planned ids, estimate (6 x 30 s + 1 min = 4.0), writes nothing",
              lst["units"][0]["episode_ids"] == [200, 202, 203, 201, 205, 206] and lst["units"][0]["estimated_gpu_minutes"] == 4.0
              and not (out / "qualitative").exists() and not calls, str(lst["units"][0]["estimated_gpu_minutes"]))
        rep = rp.replan(exp, 3, 0, None, False, False, replayer_factory=lambda cfg: MockReplayer(cfg))
        q = out / "qualitative"
        check("replan ran once with exactly the picked ids", calls == [[200, 202, 203, 201, 205, 206]])
        check("replan unit json + sidecar written under qualitative/units/",
              (q / "units" / "s0" / "plan_eval_m1.json").is_file() and (q / "units" / "s0" / "plan_eval_m1.actions.npz").is_file())
        check("6 episodes rendered, recorded vs replanned fields present, no differs",
              len(rep["episodes"]) == 6 and all("replanned" in e for e in rep["episodes"]) and rep["n_differs"] == 0
              and rep["n_replanned_differs"] == 0 and not rep["errors"], f"{rep['n_differs']} {rep['n_replanned_differs']} {rep['errors']}")
        check("original unit json untouched; no files outside qualitative/ added",
              sha(orig) == orig_hash and sorted(p.name for p in out.iterdir()) == ["qualitative", "s0"] and sorted(p.name for p in (out / "s0").iterdir()) == ["plan_eval_m1.json"])
        rep2 = rp.replan(exp, 3, 0, None, False, False, replayer_factory=lambda cfg: MockReplayer(cfg))
        check("second run reuses existing re-plan (no second call)", len(calls) == 1 and rep2["units"][0].get("reused_existing") is True)
        # lock
        import fcntl

        held = open(q / ".replan.lock", "w")
        fcntl.flock(held, fcntl.LOCK_EX)
        try:
            rp.replan(exp, 3, 0, None, False, True, replayer_factory=lambda cfg: MockReplayer(cfg))
            locked = False
        except SystemExit:
            locked = True
        held.close()
        check("second process is refused while the lock is held", locked)


def main() -> int:
    check("select_episodes first 3 + 3", qr.select_episodes([1, 0, 1, 1, 1, 0, 0, 0, 1], 3)
          == [(0, "success"), (2, "success"), (3, "success"), (1, "fail"), (5, "fail"), (6, "fail")])
    check("select_episodes fewer than N", qr.select_episodes([0, 0], 3) == [(0, "fail"), (1, "fail")])
    check("grid_indices T=12 -> 0,5,10,12", qr.grid_indices(13) == [0, 5, 10, 12])
    check("grid_indices exact multiple", qr.grid_indices(11) == [0, 5, 10])

    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        exp, out = tmp / "exp", tmp / "outputs"
        exp.mkdir()
        (out / "s0").mkdir(parents=True)
        (exp / "config.yaml").write_text(yaml.safe_dump({"output_dir": str(out)}))
        T, ids = 12, [100, 101, 102, 103, 104, 105, 106, 107]
        recorded_ok = [1, 0, 1, 1, 0, 1, 0, 0]
        eps = [{"init_seed": i, "reach": float(r), "return": (6.0 if r else -6.0)} for i, r in zip(ids, recorded_ok)]
        eps[3]["return"] = 5.0   # recorded return 5.0 vs replayed 6.0 -> differs
        unit = {"episodes": eps, "plan_seed": 99, "record_steps": T}
        (out / "s0" / "plan_eval_default.json").write_text(json.dumps(unit))
        acts = np.stack([np.full((T, 1), 0.5 if r else -0.5) for r in recorded_ok])
        np.savez(out / "s0" / "plan_eval_default.actions.npz", episode_ids=np.array(ids), actions=acts)
        # a default unit without stored actions (needs re-planning), with timing
        nop = {"episodes": [dict(e, plan_seconds_total=30.0) for e in eps]}
        (out / "s1_plan_default.json").write_text(json.dumps(nop))
        # a tuned unit and a search unit: not candidates
        (out / "s0" / "plan_tuned.json").write_text(json.dumps(unit))
        (out / "s0" / "plan_search_m0.json").write_text(json.dumps(unit))
        # Push-T style default unit without sidecar
        (out / "s2").mkdir()
        (out / "s2" / "plan_default.json").write_text(json.dumps(
            {"episodes": {"success": [True, False, False, True], "planning_amortized_ms": [2000.0] * 4}, "pairs_file": "x.pkl"}))
        # random control, actions regenerated
        (out / "random.json").write_text(json.dumps({"episodes": [{"init_seed": i, "reach": 0.0, "return": 0.0} for i in ids[:2]],
                                                     "plan_seed": 99, "record_steps": T}))
        before = {p: sha(p) for p in out.rglob("*.json")} | {p: sha(p) for p in out.rglob("*.npz")}

        rep0 = qr.run(exp, 3, None, list_only=True)
        check("--list renders nothing", not (out / "qualitative").exists() and rep0["n_replayed"] == 0)

        mock = MockReplayer(None, flip_success_for=(104,))
        rep = qr.run(exp, 3, None, replayer_factory=lambda cfg: mock)
        q = out / "qualitative"
        units = sorted({e["unit"] for e in rep["episodes"]})
        check("replayed units = sidecar unit + random control", units == ["random.json", "s0/plan_eval_default.json"], str(units))
        main_eps = [e for e in rep["episodes"] if e["unit"].startswith("s0")]
        check("6 episodes of the sidecar unit (3 success + 3 fail)", [e["episode_id"] for e in main_eps] == [100, 102, 103, 101, 104, 106])
        check("random control: 0 successes -> 3 > available 2 fails", len([e for e in rep["episodes"] if e["unit"] == "random.json"]) == 2)
        check("gif + png exist for each episode", all((q / e["gif"]).is_file() and (q / e["png"]).is_file() for e in rep["episodes"]))
        check("qualitative.json written", (q / "qualitative.json").is_file()
              and json.loads((q / "qualitative.json").read_text())["n_replayed"] == len(rep["episodes"]))
        d = {e["episode_id"]: e["differs"] for e in main_eps}
        check("differs flag: 103 (return 5 vs 6) and 104 (success flipped) only", [k for k, v in d.items() if v] == [103, 104], str(d))
        check("needs_replanning lists the 2 default units without actions",
              sorted(u["unit"] for u in rep["needs_replanning"]) == ["s1_plan_default.json", "s2/plan_default.json"])
        n1 = [u for u in rep["needs_replanning"] if u["unit"] == "s1_plan_default.json"][0]
        check("DMC estimate: 6 episodes x 30 s = 3 min, unit 4 min", n1["subset_gpu_minutes"] == 3.0 and n1["unit_gpu_minutes_all_episodes"] == 4.0, str(n1))
        n2 = [u for u in rep["needs_replanning"] if u["unit"] == "s2/plan_default.json"][0]
        check("Push-T estimate from planning_amortized_ms", n2["unit_gpu_minutes_all_episodes"] == round(8 / 60, 2), str(n2))
        check("tuned unit ignored", not any("tuned" in e["unit"] for e in rep["episodes"]) and not any("tuned" in u["unit"] for u in rep["needs_replanning"]))
        after = {p: sha(p) for p in before}
        check("no existing result file changed", before == after)
        check("goal tile + grid frame list", main_eps[0]["grid_frame_indices"] == [0, 5, 10, 12])
        from PIL import Image
        im = Image.open(q / main_eps[0]["png"])
        check("PNG grid size", im.size == (5 * qr.TILE, qr.TILE), str(im.size))
        g = Image.open(q / main_eps[0]["gif"])
        check("GIF frame count = T+1", getattr(g, "n_frames", 1) == T + 1, str(getattr(g, "n_frames", 1)))

    # random_actions == dmc_mpc.run_random_episode's draws (needs torch for the import; skipped when absent)
    try:
        from .dmc_mpc import run_random_episode

        class Rec:
            action_dim, record_steps, reward_min = 2, 5, 0.8

            def __init__(self):
                self.a = []

            def reset(self, seed=None):
                pass

            def step(self, a):
                self.a.append(np.array(a))
                return None, 0.0, 0.0, [0.0] * 4, False

        e = Rec()
        run_random_episode(e, 7, 99, 5)
        check("random_actions == run_random_episode draws", np.allclose(np.stack(e.a), qr.random_actions(99, 7, 5, 2)))
    except ImportError as err:
        print("[skip] random_actions comparison:", err)

    replan_checks()
    print(f"{sum(RESULTS)}/{len(RESULTS)} checks passed")
    return 0 if all(RESULTS) else 1


if __name__ == "__main__":
    sys.exit(main())
