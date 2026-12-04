"""CPU selftest of lehami.alpha_sweep with a stub planner (no thread0, no GPU, no real data).

Trains two tiny synthetic LeHami models into a fake "024 output" folder, then runs the whole 025 runner
(ratio, search, selection, test, verdict) with ``type: synthetic_stub``, checks the numbers against
independent computations, and exercises resume, approval, and the not_evaluable paths.
Run: python experiments/025_lehami_alpha_sweep/run.py --selftest
"""
from __future__ import annotations

import json
import pickle
import shutil
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch
import yaml

from lehami import alpha_sweep as sw
from lehami import experiment as exp

PASS, FAIL = [], []


def check(name: str, ok: bool, detail: str = "") -> None:
    (PASS if ok else FAIL).append(name)
    print(f"[{'PASS' if ok else 'FAIL'}] {name} {detail}", flush=True)


def unit_tests() -> None:
    # difference_stats on a hand-made case: V differences are all 2 (mean square 4), K differences 1 / -1 (1)
    n, t, d = 4, 2, 3
    zero = torch.zeros(n, t, d)
    k_b = torch.ones(n, t, d) * torch.tensor([1.0, -1.0, 1.0, -1.0]).view(n, 1, 1)
    v_b = torch.full((n, t, d), 2.0)
    s = sw.difference_stats(zero, zero, k_b, v_b)
    check("stats second moment and r", abs(s["second_moment_v"] - 4) < 1e-12 and abs(s["second_moment_k"] - 1) < 1e-12 and abs(s["r"] - 4) < 1e-12)
    check("stats centered: constant V diff has variance 0", s["centered_var_v"] == 0.0 and abs(s["centered_var_k"] - 1) < 1e-12 and s["r_centered"] == 0.0)
    # selection: highest success among alpha > 0, ties to the smaller alpha, alpha 0 never chosen
    rows = [{"alpha": 0.0, "success": 0.9}, {"alpha": 0.1, "success": 0.3}, {"alpha": 0.3, "success": 0.5},
            {"alpha": 1.0, "success": 0.5}, {"alpha": 3.0, "success": 0.2}]
    check("select: tie -> smaller alpha, alpha 0 excluded", sw.select_alpha(rows)["alpha"] == 0.3)
    check("select: unsorted input", sw.select_alpha(list(reversed(rows)))["alpha"] == 0.3)
    # pairs_overlap on crafted files: pair 0 shared fully, pair 1 shares only the start state
    with tempfile.TemporaryDirectory() as tmp:
        def dump(name, s0, sg):
            with open(Path(tmp) / name, "wb") as handle:
                pickle.dump({"state_0": np.array(s0, float), "state_g": np.array(sg, float)}, handle)
        dump("a.pkl", [[1, 1], [2, 2], [3, 3]], [[9, 9], [8, 8], [7, 7]])
        dump("b.pkl", [[1, 1], [2, 2], [4, 4]], [[9, 9], [0, 0], [6, 6]])
        o = sw.pairs_overlap(Path(tmp) / "a.pkl", Path(tmp) / "b.pkl")
        check("pairs_overlap crafted counts", o["search_pairs_identical_to_a_test_pair"] == 1 and o["search_pairs_with_a_test_start_state"] == 2
              and o["search_pairs_with_a_test_goal_state"] == 1, str(o))
    # verdict
    crit = {"metric": "success", "rule": "gain", "margin": 0.05}

    def ps(vals, refs, alpha=1.0):
        return {"test_success": vals, "reference_success": refs, "selected_alpha": alpha}

    boundary = ps([1.0] * 7 + [0.0] * 13, [1.0] * 6 + [0.0] * 14)  # 0.35 - 0.30 = 0.04999999999999999 in floats
    check("judge: boundary 0.05 passes (float tolerance)", sw.judge_sweep(crit, [0], {0: boundary}, False)["status"] == "criterion_met")
    check("judge: 0.04 fails", sw.judge_sweep(crit, [0], {0: ps([1.0] * 5 + [0.0] * 20, [1.0] * 4 + [0.0] * 21)}, False)["status"] == "criterion_not_met")
    good = ps([1.0] * 10 + [0.0] * 10, [1.0] * 5 + [0.0] * 15)
    check("judge: 3/3 -> met", sw.judge_sweep(crit, [0, 1, 2], {0: good, 1: good, 2: good}, False)["status"] == "criterion_met")
    bad = ps([1.0] * 5 + [0.0] * 15, [1.0] * 5 + [0.0] * 15)
    check("judge: one miss -> not met", sw.judge_sweep(crit, [0, 1, 2], {0: good, 1: bad, 2: good}, False)["status"] == "criterion_not_met")
    check("judge: smoke -> not_evaluable", sw.judge_sweep(crit, [0], {0: good}, True)["status"] == "not_evaluable")
    check("judge: count mismatch -> not_evaluable", sw.judge_sweep(crit, [0], {0: ps([1.0] * 3, [1.0] * 4)}, False)["status"] == "not_evaluable")
    check("judge: reference missing -> not_evaluable", sw.judge_sweep(crit, [0], {0: {"test_success": [1.0], "reference_success": None, "missing": "x"}}, False)["status"] == "not_evaluable")


def make_reference(root: Path, n_test: int) -> Path:
    """A fake 024 output folder: trained synthetic models, plan.json and plan_pairs.pkl."""
    ref = root / "ref"
    train_cfg = {
        "name": "fake024", "seeds": [0, 1], "approved": True, "output_dir": str(ref), "device": "cpu",
        "stages": ["train"], "drive": {"remote": None},
        "model": {"dim": 32, "num_k_tokens": 4, "num_v_tokens": 4, "num_heads": 4, "history": 2, "static_init_prob": 0.5},
        "train": {"epochs": 1, "batch_size": 16, "rollout_horizon": 3, "lr": 3e-4, "weight_decay": 0.01, "amp": False, "num_workers": 0},
        "evaluate": {"horizons": [1], "batch_size": 16},
        "datasets": {"pusht": {"type": "synthetic", "num_trajectories": {"train": 64, "val": 32, "test": 32},
                               "dataset": {"num_entities": 3}, "plan": {"horizon": 3}}},
    }
    path = root / "fake024.yaml"
    path.write_text(yaml.safe_dump(train_cfg))
    code = exp.main(["--config", str(path), "--no_upload"])
    assert code == 0, "fake 024 training failed"
    rng = np.random.RandomState(5)
    with open(ref / "pusht" / "plan_pairs.pkl", "wb") as handle:
        pickle.dump({"state_0": rng.randint(0, 6, size=(n_test, 2)).astype(float),
                     "state_g": rng.randint(0, 6, size=(n_test, 2)).astype(float)}, handle)
    for seed in (0, 1):
        (ref / "pusht" / f"s{seed}" / "plan.json").write_text(json.dumps({"episodes": {"success": [0.0] * n_test}}))
    return ref


def sweep_config(root: Path, ref: Path, n_test: int, approved: bool = True) -> Path:
    cfg = {
        "name": "fake025", "seeds": [0, 1], "approved": approved, "output_dir": str(root / "out"), "device": "cpu",
        "thread0_dir": "thread0", "drive": {"remote": None},
        "criteria": {"pusht": {"metric": "success", "rule": "gain", "margin": 0.05}},
        "sweep": {"alpha_multipliers": [0, 0.1, 0.3, 1, 3, 10], "reference": {"dir": str(ref), "dataset": "pusht"},
                  "ratio": {"horizon": 3, "n_samples": 20, "batch_size": 8, "num_workers": 0},
                  "search": {"seed": 100, "n_evals": 6}},
        "datasets": {"pusht": {"type": "synthetic_stub", "num_trajectories": {"train": 64, "val": 32, "test": 32},
                               "dataset": {"num_entities": 3},
                               "plan": {"overrides": {"seed": 99, "n_evals": n_test},
                                        "lehami_overrides": {"objective": {"alpha": 0}}}}},
    }
    path = root / "fake025.yaml"
    path.write_text(yaml.safe_dump(cfg))
    return path


def run_sweep(config: Path, *extra: str) -> int:
    return sw.main(["--config", str(config), "--no_upload", *extra])


def main() -> int:
    torch.manual_seed(0)
    unit_tests()
    root = Path(tempfile.mkdtemp(prefix="sel025_"))
    try:
        n_test = 8
        ref = make_reference(root, n_test)
        config = sweep_config(root, ref, n_test, approved=False)
        check("main run refused without approval (exit 2)", run_sweep(config) == 2)
        check("check passes", run_sweep(config, "--check") == 0)
        config = sweep_config(root, ref, n_test)
        check("main run exit 0", run_sweep(config) == 0)
        out = root / "out"
        res = json.loads((out / "results.json").read_text())
        check("no failed stages", res["failed_stages"] == [])
        check("stage files: 2 ratio, 12 search, 2 select, 2 test",
              len(list((out / "pusht").glob("s*/ratio.json"))) == 2 and len(list((out / "pusht").glob("s*/search_a*.json"))) == 12
              and len(list((out / "pusht").glob("s*/select.json"))) == 2 and len(list((out / "pusht").glob("s*/test.json"))) == 2)
        s0 = res["seeds"]["0"]
        r = s0["ratio"]["r"]
        check("r positive finite and equals extracted second-moment ratio",
              r > 0 and abs(r - s0["ratio"]["extracted"]["second_moment_v"] / s0["ratio"]["extracted"]["second_moment_k"]) < 1e-9)
        check("alpha grid = multiplier * r", all(abs(row["alpha"] - m * r) < 1e-9 * max(1, r) for row, m in zip(s0["search"], [0, 0.1, 0.3, 1, 3, 10])))
        expected = sw.select_alpha(s0["search"])
        check("selected alpha matches select_alpha on the table, alpha > 0", s0["selected"]["alpha"] == expected["alpha"] and expected["alpha"] > 0)
        check("test ran with the selected alpha", abs(s0["test"]["alpha"] - s0["selected"]["alpha"]) < 1e-12 and s0["test"]["num_pairs"] == n_test)
        check("alpha 0 reference read from 024 plan.json", s0["alpha0_reference"]["success"] == 0.0 and s0["alpha0_reference"]["num_pairs"] == n_test)
        v = res["verdict"]["pusht"]
        gains = [e["gain"] for e in v["seeds"].values()]
        check("verdict status consistent with gains", v["status"] == ("criterion_met" if all(g >= 0.05 - 1e-9 for g in gains) else "criterion_not_met"), v["status"])
        # overlap counted independently
        with open(out / "pusht" / "search_pairs.pkl", "rb") as handle:
            a = pickle.load(handle)
        with open(ref / "pusht" / "plan_pairs.pkl", "rb") as handle:
            b = pickle.load(handle)
        want = sum(any(np.array_equal(a["state_0"][i], b["state_0"][j]) and np.array_equal(a["state_g"][i], b["state_g"][j]) for j in range(len(b["state_0"]))) for i in range(len(a["state_0"])))
        check("pairs overlap count equals independent count", res["pairs_overlap"]["search_pairs_identical_to_a_test_pair"] == want, f"({want})")
        check("search pairs file sampled once, all search runs shared it",
              all(json.loads(p.read_text())["pairs"] == ("sampled" if p.name == "search_a0.json" and p.parent.name == "s0" else "reused")
                  for p in (out / "pusht").glob("s*/search_a*.json")))
        check("test runs reused 024's pair file", all(json.loads(p.read_text())["pairs"] == "reused" for p in (out / "pusht").glob("s*/test.json")))
        check("provenance has git info", "git" in res["provenance"] and "reference_024" in res)

        # resume: nothing is redone
        stamp = {p: p.stat().st_mtime_ns for p in (out / "pusht").glob("s*/*.json")}
        check("rerun exit 0", run_sweep(config) == 0)
        check("rerun skipped finished stages", stamp == {p: p.stat().st_mtime_ns for p in (out / "pusht").glob("s*/*.json")})
        # interruption: delete one search result and the test of seed 1; only they are redone, select/test re-derived
        (out / "pusht" / "s1" / "search_a3.json").unlink()
        (out / "pusht" / "s1" / "select.json").unlink()
        (out / "pusht" / "s1" / "test.json").unlink()
        check("resume after deleted stage exit 0", run_sweep(config) == 0 and (out / "pusht" / "s1" / "test.json").is_file())
        # a failing stage: missing checkpoint of seed 1 and no results -> exit 1, recorded
        shutil.rmtree(out, ignore_errors=True)
        (ref / "pusht" / "s1" / "train" / "best.pt").rename(root / "best1.pt")
        check("missing checkpoint is a --check problem (exit 2)", run_sweep(config, "--check") == 2)
        (root / "best1.pt").rename(ref / "pusht" / "s1" / "train" / "best.pt")
        # not_evaluable: 024 plan.json missing for seed 1
        shutil.rmtree(out, ignore_errors=True)
        (ref / "pusht" / "s1" / "plan.json").unlink()
        check("run with missing 024 plan.json exit 0", run_sweep(config) == 0)
        res2 = json.loads((out / "results.json").read_text())
        check("missing 024 plan -> not_evaluable", res2["verdict"]["pusht"]["status"] == "not_evaluable", res2["verdict"]["pusht"].get("reason", ""))
        # pair count mismatch: 024 reference plan has the wrong number of pairs
        (ref / "pusht" / "s1" / "plan.json").write_text(json.dumps({"episodes": {"success": [0.0] * (n_test - 1)}}))
        shutil.rmtree(out, ignore_errors=True)
        check("run with count mismatch exit 0", run_sweep(config) == 0)
        res3 = json.loads((out / "results.json").read_text())
        check("pair count mismatch -> not_evaluable", res3["verdict"]["pusht"]["status"] == "not_evaluable", res3["verdict"]["pusht"].get("reason", ""))
        # pair-file count differs from config n_evals: the test stage fails loudly
        shutil.rmtree(out, ignore_errors=True)
        config_bad = sweep_config(root, ref, n_test + 1)
        check("test pairs count != n_evals -> exit 1 and failed test stages", run_sweep(config_bad) == 1
              and any(s.startswith("test/") for s in json.loads((out / "results.json").read_text())["failed_stages"]))
    finally:
        shutil.rmtree(root, ignore_errors=True)
    print(f"\nselftest: {len(PASS)} passed, {len(FAIL)} failed", flush=True)
    for name in FAIL:
        print("  FAILED:", name)
    return 1 if FAIL else 0


if __name__ == "__main__":
    sys.exit(main())
