"""CPU selftest of lehami.qualitative_replay with a mock simulator (no dm_control, no thread0).

    conda run -n lab07 python -m lehami.qualitative_replay_selftest
"""
from __future__ import annotations

import hashlib
import json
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

    print(f"{sum(RESULTS)}/{len(RESULTS)} checks passed")
    return 0 if all(RESULTS) else 1


if __name__ == "__main__":
    sys.exit(main())
