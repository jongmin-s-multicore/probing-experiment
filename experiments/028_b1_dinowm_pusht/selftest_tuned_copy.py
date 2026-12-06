"""CPU selftest of `tuned_copy_if_identical` (user approval 2026-12-06): lehami.dinowm_runner.tuned_copy_decision / run_unit.

    python experiments/028_b1_dinowm_pusht/selftest_tuned_copy.py

No GPU, no thread0 data. The 'run' path of run_unit is detected by a mock that raises when the model-building code is reached.
"""
from __future__ import annotations

import json
import sys
import tempfile
import traceback
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))

RESULTS = {"passed": 0, "failed": 0}


class Reached(Exception):
    pass


def check(name, fn):
    try:
        fn()
    except Exception:  # noqa: BLE001
        RESULTS["failed"] += 1
        print(f"FAIL {name}\n{traceback.format_exc()}")
        return
    RESULTS["passed"] += 1
    print(f"PASS {name}")


def _setup(tmp: Path, selected: dict, tuned_copy=True):
    from lehami.experiment import load_config

    cfg, _ = load_config(HERE / "config.yaml", False)
    cfg = json.loads(json.dumps(cfg))
    plan = cfg["datasets"]["pusht"]["plan"]
    sel = tmp / "selected_planner.json"
    sel.write_text(json.dumps(dict({"format": "031_selected_planner_v1", "setting_id": "c00", "budget": plan["budget"],
                                    "success_check": plan["success_check"]}, **selected)))
    plan["arms"]["tuned"] = {"planner_file": str(sel)}
    cfg["output_dir"] = str(tmp / "out")
    cfg["tuned_copy_if_identical"] = tuned_copy
    return cfg


C00 = {"n_taken_actions": 5, "warm_start": False, "sub_planner": {"horizon": 5, "num_samples": 300, "topk": 30, "opt_steps": 30, "var_scale": 1}}


def _default_file(cfg, stage, model="vision_only"):
    from lehami import dinowm_runner as r

    f = r.unit_file(cfg, (stage, model, "default"))
    f.parent.mkdir(parents=True, exist_ok=True)
    sub = {"horizon": 5, "num_samples": 300, "topk": 30, "opt_steps": 30, "var_scale": 1}
    if stage == "plan":
        body = {"arm": "default", "unit": [stage, model, "default"], "smoke": False, "metrics": {"success_rate": 0.5},
                "episodes": {"success": [1.0, 0.0]}, "planning_precision": "tf32",
                "effective_setting": dict(sub, n_taken_actions=5, warm_start=True, planner_class="x")}
        from lehami import dinowm_eval as de

        body["effective_setting"]["planner_class"] = de.DEFAULT_MPC
    else:
        body = {"arm": "default", "unit": [stage, model, "default"], "smoke": False, "total_ms_per_action_median": 3.0,
                "planner": {"n_taken_actions": 5, "max_iter": 10, "sub_planner": dict(sub, eval_every=1)}, "planning_precision": "tf32"}
    f.write_text(json.dumps(body))
    return f


def _run(cfg, stage, model="vision_only"):
    from lehami import dinowm_runner as r

    return r.run_unit(cfg, False, [stage, model, "tuned"], False)


def t_identical_copy():
    from lehami import dinowm_runner as r

    for stage in ("plan", "efficiency"):
        with tempfile.TemporaryDirectory() as t:
            cfg = _setup(Path(t), C00)
            src = _default_file(cfg, stage)
            assert _run(cfg, stage) == 0
            out = json.loads(r.unit_file(cfg, (stage, "vision_only", "tuned")).read_text())
            assert out["arm"] == "tuned" and out["setting_id"] == "c00" and out["unit"] == [stage, "vision_only", "tuned"]
            assert out["copied_from"] == str(src) and "036 s0" in out["copy_reason"] and out["copied_at"]
            assert out["planning_precision"] == "tf32"
            orig = json.loads(src.read_text())
            assert all(out[k] == v for k, v in orig.items() if k not in ("arm", "unit")), "payload must be unchanged"


def t_differs_runs():
    from lehami import dinowm_eval as de
    from lehami import dinowm_runner as r
    from lehami import benchmarks

    cases = {"horizon": dict(C00, sub_planner=dict(C00["sub_planner"], horizon=10)),
             "num_samples": dict(C00, sub_planner=dict(C00["sub_planner"], num_samples=500)),
             "n_taken_actions": dict(C00, n_taken_actions=10),
             "var_scale": dict(C00, sub_planner=dict(C00["sub_planner"], var_scale=2)),
             "no warm_start field": {k: v for k, v in C00.items() if k != "warm_start"}}
    orig = (de.make_bench, benchmarks.use_thread0)
    de.make_bench = lambda *a, **k: (_ for _ in ()).throw(Reached())
    benchmarks.use_thread0 = lambda *a, **k: None
    try:
        for name, sel in cases.items():
            with tempfile.TemporaryDirectory() as t:
                cfg = _setup(Path(t), sel)
                _default_file(cfg, "plan")  # a default file is there: still must run
                assert r.tuned_copy_decision(cfg, "plan", "vision_only", "tuned", False)["action"] == "run", name
                try:
                    _run(cfg, "plan")
                except Reached:
                    pass
                else:
                    raise AssertionError(f"{name}: run_unit did not reach the run path")
                assert not r.unit_file(cfg, ("plan", "vision_only", "tuned")).is_file()
        with tempfile.TemporaryDirectory() as t:  # key false / missing = old behaviour although identical
            for flag in (False, None):
                cfg = _setup(Path(t), C00, tuned_copy=flag)
                if flag is None:
                    del cfg["tuned_copy_if_identical"]
                _default_file(cfg, "plan")
                try:
                    _run(cfg, "plan")
                except Reached:
                    continue
                raise AssertionError("key off: must run")
        with tempfile.TemporaryDirectory() as t:  # recorded default setting differs from the config: not trusted
            cfg = _setup(Path(t), C00)
            f = _default_file(cfg, "plan")
            d = json.loads(f.read_text())
            d["effective_setting"]["num_samples"] = 16
            f.write_text(json.dumps(d))
            assert r.tuned_copy_decision(cfg, "plan", "vision_only", "tuned", False)["action"] == "run"
    finally:
        de.make_bench, benchmarks.use_thread0 = orig


def t_default_missing_waits():
    from lehami import dinowm_runner as r

    for stage in ("plan", "efficiency"):
        with tempfile.TemporaryDirectory() as t:
            cfg = _setup(Path(t), C00)
            assert _run(cfg, stage) == 2
            assert not r.unit_file(cfg, (stage, "vision_only", "tuned")).is_file()
            d = r.tuned_copy_decision(cfg, stage, "vision_only", "tuned", False)
            assert d["action"] == "wait" and "default result" in d["missing"][0]


def t_collect_marks_copy():
    from lehami import dinowm_runner as r

    with tempfile.TemporaryDirectory() as t:
        cfg = _setup(Path(t), C00)
        _default_file(cfg, "plan")
        assert _run(cfg, "plan") == 0
        body = r.collect(cfg, {}, {})
        node = body["units"]["plan/vision_only/tuned"]
        assert node["is_copy"] and node["copied_from"] and "copy of" in node["copy_note"]
        assert "is_copy" not in body["units"]["plan/vision_only/default"]


def main() -> int:
    for name, fn in [("identical -> copy (plan, efficiency)", t_identical_copy), ("differing field / key off -> runs", t_differs_runs),
                     ("default missing -> waiting (exit 2)", t_default_missing_waits), ("collect marks the copy", t_collect_marks_copy)]:
        check(name, fn)
    print(f"selftest_tuned_copy: passed={RESULTS['passed']} failed={RESULTS['failed']}")
    return 1 if RESULTS["failed"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
