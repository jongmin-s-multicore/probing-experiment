"""CPU selftest of experiment 028: no GPU, no real data, no real DINOv2, no pod.

    python experiments/028_b1_dinowm_pusht/run.py --selftest          # torch + yaml only: thread0 tests are skipped
    <env with thread0's packages> python experiments/028_b1_dinowm_pusht/selftest.py     # also the cached-feature test

Cached-feature test (switch (b)): thread0's real ``VWorldModel`` with a small mock encoder (patch embedding, name
contains 'dino' so thread0 builds its resize transform), ``ZeroProprioEncoder`` and a linear action encoder, a
synthetic ``TrajDataset`` through ``TrajSlicerDataset``, ``lehami.dino_feature_cache``. The predictor input
``model.encode(obs, act)`` of the cached path is compared with the normal path on several samples; the tolerance is
0 (``torch.equal``): both paths run the same CPU kernels on the same inputs in eval mode. Not tested here: the real
DINOv2 checkpoint and GPU kernels (see CHANGES.md).
"""
from __future__ import annotations

import json
import types
import sys
import tempfile
import traceback
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))

import torch  # noqa: E402
import torch.nn as nn  # noqa: E402

RESULTS = {"passed": 0, "failed": 0, "skipped": 0}


def check(name, fn):
    try:
        out = fn()
    except _Skip as s:
        RESULTS["skipped"] += 1
        print(f"SKIP {name}: {s}")
        return
    except Exception:  # noqa: BLE001
        RESULTS["failed"] += 1
        print(f"FAIL {name}")
        traceback.print_exc()
        return
    RESULTS["passed"] += 1
    print(f"ok   {name}" + (f"  {out}" if out else ""))


class _Skip(Exception):
    pass


def raises(fn, exc=Exception):
    try:
        fn()
    except exc:
        return True
    raise AssertionError("expected an exception")


# ------------------------------------------------------------------------------------------------ probe


def t_ridge():
    from lehami.ridge_probe import fit_ridge

    g = torch.Generator().manual_seed(0)
    x = torch.randn(200, 12, generator=g)
    w = torch.randn(12, 3, generator=g)
    y = x @ w + 0.5 + 0.01 * torch.randn(200, 3, generator=g)
    probe = fit_ridge(x, y, [0.1, 1.0, 10.0], seed=0)
    err = float((probe.predict(x) - y).abs().max())
    assert err < 0.1, err
    # dual form (d > n) gives the same predictions as primal on the same data
    from lehami.ridge_probe import _solve_all

    xs = torch.randn(30, 50, generator=g)
    ys = torch.randn(30, 2, generator=g)
    dual = _solve_all(xs, ys, [3.0])[0]
    primal = torch.linalg.solve(xs.T @ xs + 3.0 * torch.eye(50), xs.T @ ys)
    assert float((dual - primal).abs().max()) < 1e-4
    return f"max abs err {err:.4f}"


def t_pool_and_targets():
    from lehami.ridge_probe import pool_patches, push_t_errors, push_t_targets

    z = torch.arange(2 * 196 * 4, dtype=torch.float32).reshape(2, 196, 4)
    assert pool_patches(z, 14).shape == (2, 14 * 14 * 4) and pool_patches(z, 7).shape == (2, 7 * 7 * 4)
    assert torch.allclose(pool_patches(z, 14), z.reshape(2, -1))
    s = torch.tensor([[1.0, 2.0, 3.0, 4.0, 3.0, 0.1, 0.2], [0.0, 0.0, 1.0, 1.0, -3.0, 0.0, 0.0]])
    t = push_t_targets(s)
    assert t.shape == (2, 6)
    e = push_t_errors(t, s)
    assert max(e.values()) < 1e-5, e
    shifted = t.clone()
    shifted[:, 0] += 3.0
    shifted[:, 1] += 4.0
    assert abs(push_t_errors(shifted, s)["agent_xy_dist"] - 5.0) < 1e-4
    # angle error wraps: pi - 0.1 vs -pi + 0.1 differ by 0.2
    a = torch.tensor([[0, 0, 0, 0, 3.0, 0, 0]])
    b = push_t_targets(torch.tensor([[0, 0, 0, 0, -3.0, 0, 0]]))
    assert abs(push_t_errors(b, a)["block_angle_abs_rad"] - (2 * 3.14159265 - 6.0)) < 1e-4


# ------------------------------------------------------------------------------------------------ vision-only pieces


def t_zero_proprio():
    from lehami.dinowm_vision import ZeroProprioEncoder

    enc = ZeroProprioEncoder(in_chans=4, emb_dim=10)
    out = enc(torch.randn(3, 2, 4))
    assert out.shape == (3, 2, 10) and float(out.abs().sum()) == 0.0
    assert enc.emb_dim == 10 and len(list(enc.parameters())) > 0
    # independent of the input values
    assert torch.equal(enc(torch.randn(3, 2, 4) * 100), out)


def t_budget():
    from lehami.dinowm_vision import BudgetedLoader, fraction_steps, plan_budget

    assert plan_budget(100, 5, None, None) == (100, 5, 500)           # released behaviour
    assert plan_budget(100, 5, 30, None) == (30, 5, 150)
    assert plan_budget(100, 5, None, 250) == (100, 3, 250)            # cap inside the 3rd epoch
    assert plan_budget(100, 5, None, 10 ** 9) == (100, 5, 500)        # a cap never extends
    assert fraction_steps(1000, [0.25, 0.5, 1.0]) == {250: 0.25, 500: 0.5, 1000: 1.0}
    assert fraction_steps(3, [0.25, 0.5, 1.0]) == {1: 0.25, 2: 0.5, 3: 1.0}
    raises(lambda: fraction_steps(10, [0.0]), ValueError)
    seen = []
    loader = BudgetedLoader(list(range(10)), max_batches=None, total_steps=14, on_step_done=seen.append)
    epochs = [list(loader) for _ in range(3)]
    assert [len(e) for e in epochs] == [10, 4, 0], [len(e) for e in epochs]
    assert seen == list(range(1, 15)), seen
    loader = BudgetedLoader(list(range(10)), max_batches=3, total_steps=100)
    assert len(list(loader)) == 3 and len(loader) == 3
    # unchanged default: no caps -> every batch, steps counted
    loader = BudgetedLoader(list(range(7)), None, 10 ** 9)
    assert list(loader) == list(range(7)) and loader.steps_done == 7


def t_stochastic_modules():
    from lehami.dinowm_vision import encoder_has_stochastic_modules

    assert encoder_has_stochastic_modules(nn.Sequential(nn.Linear(2, 2), nn.LayerNorm(2), nn.Dropout(0.0))) == []
    assert encoder_has_stochastic_modules(nn.Sequential(nn.Dropout(0.1), nn.BatchNorm1d(2)))


# ------------------------------------------------------------------------------------------------ config / runner logic


def _cfg(smoke=False):
    from lehami.experiment import load_config

    return load_config(HERE / "config.yaml", smoke)[0]


def t_config():
    cfg = _cfg()
    assert cfg["approved"] is False and cfg["seeds"] == [0]
    t = cfg["dinowm"]["train"]
    assert t["has_decoder"] is True and t["mixed_precision"] == "no" and t["max_optimizer_steps"] is None
    assert t["checkpoint_fractions"] == [] and t["feature_cache"]["enabled"] is False
    s = _cfg(True)
    assert s["name"].endswith("_smoke") and s["output_dir"].endswith("outputs_smoke")
    assert s["dinowm"]["train"]["epochs"] == 1 and s["datasets"]["pusht"]["frame_cache"] is None
    from lehami.dinowm_train import SWITCH_DEFAULTS, train_options

    assert train_options({}) == SWITCH_DEFAULTS
    raises(lambda: train_options({"mixed_precision": "bf16", "feature_cache": {"enabled": True}}), ValueError)
    raises(lambda: train_options({"mixed_precision": "fp8"}), ValueError)


def t_multi_gpu():
    from lehami.dinowm_train import check_batch_split, launch_command, train_options

    assert train_options({})["num_gpus"] == 1 and _cfg()["dinowm"]["train"]["num_gpus"] == 1
    assert check_batch_split(32, 1) == 32 and check_batch_split(32, 2) == 16 and check_batch_split(32, 4) == 8
    try:
        check_batch_split(32, 3)
        raise AssertionError("32 / 3 must be refused")
    except ValueError as error:
        assert "32" in str(error) and "not divisible" in str(error), error
    raises(lambda: train_options({"num_gpus": 0}), ValueError)
    cmd = launch_command(2, ["--unit", "train", "-", "-"], "bf16")
    assert "--num_processes" in cmd and cmd[cmd.index("--num_processes") + 1] == "2" and "--multi_gpu" in cmd
    assert cmd[-4:] == ["--unit", "train", "-", "-"] and "torch.distributed.run" in launch_command(2, [], "no", cpu=True)
    # the runner: --gpus sets the number of processes; a bad split is refused by --check before anything starts
    from lehami import dinowm_runner as r

    a = r.parse_args(["--config", "x", "--gpus", "1,2"])
    assert a.gpus == "1,2" and a.gpu is None


def t_ddp_cpu():
    """1 vs 2 processes (gloo, CPU) on the pieces of dinowm_train.py: steps, checkpoint, loss equality (tolerance 1e-5)."""
    import importlib.util
    import os
    import subprocess

    if importlib.util.find_spec("accelerate") is None:
        raise _Skip("accelerate not installed")
    script = str(Path(__file__).resolve().parent / "ddp_check.py")
    env = dict(os.environ, ACCELERATE_USE_CPU="true", CUDA_VISIBLE_DEVICES="")
    with tempfile.TemporaryDirectory() as tmp:
        outs = {}
        for n in (1, 2):
            d = Path(tmp) / str(n)
            d.mkdir()
            cmd = [sys.executable, script, str(d)] if n == 1 else [
                sys.executable, "-m", "torch.distributed.run", "--standalone", "--nproc_per_node", str(n), script, str(d)]
            r = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=300)
            assert r.returncode == 0, r.stderr[-800:]
            outs[n] = ([json.loads(f.read_text()) for f in sorted(d.glob("rank*.json"))], sorted(x.name for x in d.glob("*.pth")))
    (one,), (two_a, two_b) = outs[1][0], outs[2][0]
    assert one["steps"] == two_a["steps"] == two_b["steps"] == 3, "optimizer steps, not per-process batches"
    assert outs[1][1] == outs[2][1] == ["model_step2.pth"], "one checkpoint from the main process"
    assert two_a["losses"] == two_b["losses"]
    assert max(abs(a - b) for a, b in zip(one["losses"], two_a["losses"])) < 1e-5
    assert abs(one["param_sum"] - two_a["param_sum"]) < 1e-5


def t_watchdog():
    import os
    import subprocess
    import time

    from lehami.dinowm_train import run_with_watchdog, train_options

    o = train_options({})
    assert o["nccl_p2p_disable"] is True and o["watchdog_start_seconds"] > 0 and o["watchdog_step_seconds"] > 0
    with tempfile.TemporaryDirectory() as tmp:
        hb = Path(tmp) / "hb"
        py = sys.executable
        env = dict(os.environ)
        t0 = time.time()  # never any heartbeat: killed after the start limit
        assert run_with_watchdog([py, "-c", "import time; time.sleep(60)"], env, hb, 2, 60, poll=0.2) == 124
        assert time.time() - t0 < 30
        # a heartbeat then a stall: killed after the step limit (and not at the start limit)
        code = f"import time,pathlib; pathlib.Path({str(hb)!r}).write_text('step 1'); time.sleep(60)"
        t0 = time.time()
        assert run_with_watchdog([py, "-c", code], env, hb, 30, 2, poll=0.2) == 124 and time.time() - t0 < 25
        # steady progress and a clean exit: exit code passed through, not killed
        code = (f"import time,pathlib\nfor i in range(6):\n pathlib.Path({str(hb)!r}).write_text('step %d' % i); time.sleep(0.5)")
        assert run_with_watchdog([py, "-c", code], env, hb, 3, 3, poll=0.2) == 0
        assert run_with_watchdog([py, "-c", "import sys; sys.exit(3)"], env, hb, 5, 5, poll=0.2) == 3
        # the child's own children die with it (process group)
        sub = Path(tmp) / "pid"
        code = f"import subprocess,sys,time; p=subprocess.Popen([sys.executable,'-c','import time; time.sleep(60)']); open({str(sub)!r},'w').write(str(p.pid)); time.sleep(60)"
        assert run_with_watchdog([py, "-c", code], env, hb, 2, 2, poll=0.2) == 124
        time.sleep(0.5)
        pid = int(sub.read_text())
        try:
            os.kill(pid, 0)
            alive = Path(f"/proc/{pid}/status").is_file() and "Z (zombie)" not in Path(f"/proc/{pid}/status").read_text()
        except ProcessLookupError:
            alive = False
        assert not alive, "grandchild survived the watchdog kill"


def t_arms():
    from lehami import dinowm_eval as de

    plan = _cfg()["datasets"]["pusht"]["plan"]
    d = de.arm_planner("default", plan, ROOT)
    assert d["_target_"] == de.DEFAULT_MPC and d["max_iter"] == 10 and d["n_taken_actions"] == 5
    assert d["sub_planner"]["horizon"] == 5 and d["sub_planner"]["num_samples"] == 300 and d["sub_planner"]["topk"] == 30
    with tempfile.TemporaryDirectory() as tmp:
        f = Path(tmp) / "sel.json"

        def put(d):  # 031 files carry the budget and the check schedule they were selected under
            f.write_text(json.dumps(dict(d, budget=plan["budget"], success_check=plan["success_check"])))

        put({"planner": {"n_taken_actions": 2, "sub_planner": {"horizon": 10, "num_samples": 1000, "topk": 100, "opt_steps": 10}}})
        plan2 = json.loads(json.dumps(plan))
        plan2["arms"]["tuned"] = {"planner_file": str(f)}
        t = de.arm_planner("tuned", plan2, Path("/"))
        assert t["_target_"] == de.PERIODIC_MPC and t["max_iter"] == 25 and t["check_every"] == 5
        assert t["arm_horizon"] == 10 and t["arm_n_taken"] == 2
        assert t["_target_"] == de.PERIODIC_MPC and "warm_start" not in t  # absent = warm
        # 031 v1 format: top-level n_taken_actions / warm_start / sub_planner (with var_scale)
        sub = {"horizon": 10, "num_samples": 1000, "topk": 100, "opt_steps": 10, "var_scale": 0.7}
        put({"format": "031_selected_planner_v1", "n_taken_actions": 2, "warm_start": False, "sub_planner": sub})
        c = de.arm_planner("tuned", plan2, Path("/"))
        assert c["_target_"] == de.WARM_MPC and c["warm_start"] is False and c["sub_planner"]["var_scale"] == 0.7
        assert c["arm_horizon"] == 10 and c["arm_n_taken"] == 2 and c["max_iter"] == 25
        put({"format": "031_selected_planner_v1", "n_taken_actions": 2, "warm_start": True, "sub_planner": sub})
        w = de.arm_planner("tuned", plan2, Path("/"))
        assert w["_target_"] == de.PERIODIC_MPC and "warm_start" not in w and w["sub_planner"]["var_scale"] == 0.7
        # H == k == 5: nothing to carry over, thread0's own class for either value
        sub5 = dict(sub, horizon=5)
        put({"n_taken_actions": 5, "warm_start": False, "sub_planner": sub5})
        assert de.arm_planner("tuned", plan2, Path("/"))["_target_"] == de.DEFAULT_MPC
        put({"planner": {"n_taken_actions": 3, "sub_planner": {"horizon": 3}}})
        raises(lambda: de.arm_planner("tuned", plan2, Path("/")), ValueError)  # 3 does not divide 50
        put({"x": 1})
        raises(lambda: de.arm_planner("tuned", plan2, Path("/")), ValueError)  # unknown format
        # budget / success_check of the file must equal this experiment's (as pusht_protocol.read_selected)
        for key, bad in (("budget", {"env_actions": 10}), ("success_check", {"every_actions": 1})):
            f.write_text(json.dumps({"n_taken_actions": 5, "warm_start": True, "sub_planner": sub5,
                                     **{"budget": plan["budget"], "success_check": plan["success_check"]}, key: bad}))
            try:
                de.arm_planner("tuned", plan2, Path("/"))
                raise AssertionError(f"{key} mismatch must raise")
            except ValueError as error:
                assert key in str(error) and "differs from this experiment's" in str(error), error
        f.write_text(json.dumps({"n_taken_actions": 5, "warm_start": True, "sub_planner": sub5}))  # keys absent: also a mismatch
        raises(lambda: de.arm_planner("tuned", plan2, Path("/")), ValueError)


def t_warm_start_semantics():
    """warm_start true: the sub-planner gets the unexecuted rest of the last plan; false: actions=None (needs thread0)."""
    import importlib.util

    if importlib.util.find_spec("hydra") is None or importlib.util.find_spec("einops") is None:
        raise _Skip("thread0 packages not importable")
    from lehami.benchmarks import use_thread0

    use_thread0(str(ROOT / "thread0"))
    import numpy as np
    from lehami.dinowm_mpc import PeriodicCheckMPCPlanner
    from lehami.pusht_mpc import WarmStartMPCPlanner

    class Sub:
        horizon, num_samples, topk, opt_steps = 4, 2, 1, 1
        logging_prefix = ""

        def __init__(self):
            self.seen = []

        def plan(self, obs_0, obs_g, actions=None):
            self.seen.append(None if actions is None else tuple(actions.shape))
            return torch.zeros(1, 4, 2), None

    class Ev:
        frameskip = 1

        def get_init_cond(self):
            return {"visual": torch.zeros(1)}, np.zeros((1, 1))

        def assign_init_cond(self, **kw):
            pass

        def eval_actions(self, actions, action_len=None, **kw):
            n = actions.shape[1]
            return {}, np.array([False]), {"visual": torch.zeros(1, n + 1)}, np.zeros((1, n + 1, 1))

    class Log:
        def log(self, *a, **k):
            pass

    seen = {}
    for name, cls, kw in (("warm", PeriodicCheckMPCPlanner, {}), ("cold", WarmStartMPCPlanner, {"warm_start": False}),
                          ("warm2", WarmStartMPCPlanner, {"warm_start": True})):
        sub = Sub()
        import hydra.utils

        original = hydra.utils.instantiate
        hydra.utils.instantiate = lambda *a, **k: sub  # the sub-planner is the recording stub
        m = cls(max_iter=3, n_taken_actions=2, sub_planner={"target": "x"}, evaluator=Ev(), wandb_run=Log(), log_filename=None,
                wm=torch.nn.Linear(1, 1), env=None, action_dim=2, objective_fn=None,
                preprocessor=types.SimpleNamespace(normalize_actions=lambda a: a),
                check_every=5, arm_horizon=4, arm_n_taken=2, **kw)
        hydra.utils.instantiate = original
        m.dump_logs = lambda logs: None
        m.plan({"visual": torch.zeros(1, 1)}, {"visual": torch.zeros(1, 1)})
        seen[name] = sub.seen
    assert seen["warm"] == [None, (1, 2, 2), (1, 2, 2)] == seen["warm2"], seen
    assert seen["cold"] == [None, None, None], seen


def t_waiting():
    from lehami import dinowm_runner as r

    cfg = _cfg()
    import os

    os.environ.pop("DINO_CKPT", None)
    stages = list(r.STAGES)
    # pairs generated by this run: not a dependency; without the pairs stage the file is
    miss = r.missing_for(cfg, ("plan", "vision_only", "tuned"), False, stages)
    assert not any("pairs" in m for m in miss) and any("selected_planner" in m for m in miss), miss
    assert any("pairs" in m for m in r.missing_for(cfg, ("plan", "vision_only", "default"), False, ["plan"]))
    assert r.missing_for(cfg, ("train", None, None), False, stages) and r.missing_for(cfg, ("rollout_long", "proprio_released", None))
    assert r.missing_for(cfg, ("pairs", None, None), False, stages) == []
    # 024 baseline is optional: needed only with the reuse switch
    base = r.missing_for(cfg, ("plan", "proprio_released", "default"), False, stages)
    assert not any("baseline.json" in m for m in base) and any("released" in m for m in base)
    assert any("baseline.json" in m for m in r.missing_for(cfg, ("plan", "proprio_released", "default"), True, stages))
    assert r.reuse_024(cfg, False) is False and r.reuse_024(cfg, True) is True
    units = r.all_units(cfg, list(r.STAGES))
    assert units[0] == ("pairs", None, None) and units[1] == ("train", None, None)
    assert ("plan", "proprio_released", "default") in units and len(units) == 1 + 1 + 2 + 4 + 4
    p = r.paths(cfg)
    assert str(p["pairs"]).endswith("028_b1_dinowm_pusht/outputs/pusht/plan_pairs.pkl")
    assert str(p["pairs_search"]).endswith("outputs/pusht/search_pairs.pkl")
    assert cfg["pairs"]["search"]["seed"] == 100 and cfg["pairs"]["search"]["n_evals"] == 20
    o = cfg["datasets"]["pusht"]["plan"]["overrides"]
    assert (o["seed"], o["n_evals"], o["goal_H"]) == (99, 50, 5)


def t_reuse_verification():
    from lehami import dinowm_runner as r

    cfg = _cfg()
    good = {"protocol": {"n_evals": 50, "seed": 99, "goal_H": 5, "goal_source": "dset", "objective": {"alpha": 1},
                         "planner": {"max_iter": 10, "n_taken_actions": 5,
                                     "sub_planner": {"horizon": 5, "num_samples": 300, "topk": 30, "opt_steps": 30}}},
            "checkpoint": {"model_name": "pusht", "model_epoch": "latest"}, "episodes": {"success": [0.0] * 50}}
    assert r.verify_reuse(good, cfg)["passed"]
    bad = json.loads(json.dumps(good))
    bad["protocol"]["planner"]["max_iter"] = 5
    assert not r.verify_reuse(bad, cfg)["passed"]


def t_bootstrap():
    from lehami.dinowm_runner import paired_bootstrap

    r = paired_bootstrap([1.0] * 40 + [0.0] * 10, [0.0] * 50, 2000, 0, 0.95)
    assert abs(r["mean_diff"] - 0.8) < 1e-9 and r["ci"][0] > 0.6 and r["n_pairs"] == 50


# ------------------------------------------------------------------------------------------------ cached features (b)


def t_feature_cache_equivalence():
    try:
        sys.path.insert(0, str(ROOT / "thread0"))
        from datasets.traj_dset import TrajDataset, TrajSlicerDataset, TrajSubset
        from models.visual_world_model import VWorldModel
        from torch.utils.data import DataLoader
        from lehami import dino_feature_cache as dfc
        from lehami.dinowm_vision import ZeroProprioEncoder
    except ImportError as error:
        raise _Skip(f"thread0 packages not importable ({error})")

    class Frames(TrajDataset):
        def __init__(self):
            g = torch.Generator().manual_seed(1)
            self.images = torch.rand(4, 12, 3, 28, 28, generator=g)
            self.proprios = torch.rand(4, 12, 4, generator=g)
            self.actions = torch.rand(4, 12, 2, generator=g)
            self.states = torch.rand(4, 12, 7, generator=g)
            self.action_dim, self.proprio_dim, self.state_dim = 2, 4, 7
            self.transform = None

        def __len__(self):
            return 4

        def get_seq_length(self, i):
            return 12

        def __getitem__(self, i):
            return ({"visual": self.images[i].clone(), "proprio": self.proprios[i].clone()}, self.actions[i].clone(),
                    self.states[i].clone(), {})

    class Enc(nn.Module):
        name = "dino_mock"
        patch_size = 14
        emb_dim = 8
        latent_ndim = 2
        feature_key = "x_norm_patchtokens"

        def __init__(self):
            super().__init__()
            self.conv = nn.Conv2d(3, 8, 14, 14)
            self.norm = nn.LayerNorm(8)
            self.conv.requires_grad_(False)
            self.norm.requires_grad_(False)

        def forward(self, x):
            return self.norm(self.conv(x).flatten(2).transpose(1, 2))

    assert not __import__("lehami.dinowm_vision", fromlist=["x"]).encoder_has_stochastic_modules(Enc())
    torch.manual_seed(0)
    torch.use_deterministic_algorithms(True)
    data = Frames()
    train = TrajSlicerDataset(TrajSubset(data, [0, 1, 2]), 3, 2)
    valid = TrajSlicerDataset(TrajSubset(data, [3]), 3, 2)
    # image_size 28 -> 28 // 16 = 1 side patch * patch 14 = resize 14: one patch per frame
    model = VWorldModel(image_size=28, num_hist=2, num_pred=1, encoder=Enc(), proprio_encoder=ZeroProprioEncoder(4, 10),
                        action_encoder=nn.Linear(4, 10), decoder=None, predictor=nn.Linear(8 + 20, 8 + 20),
                        proprio_dim=10, action_dim=10, concat_dim=1, num_action_repeat=1, num_proprio_repeat=1,
                        train_encoder=False, train_predictor=True, train_decoder=False)
    model.encoder.eval()
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "cache"
        dfc.build_cache(path, model, {"train": train, "valid": valid})
        cache = dfc.FeatureCache(path, model)
        cached = dfc.CachedSlicer(train, "train", cache)
        cache.attach(model)
        n = 0
        for obs, act, _ in DataLoader(cached, batch_size=4, shuffle=False):
            raw = {k: v for k, v in obs.items() if k != "_dino_cached"}
            z_cached = model.encode(obs, act)       # predictor input, cached path
            z_normal = model.encode(raw, act)       # predictor input, normal path
            assert z_cached.shape == z_normal.shape and torch.equal(z_cached, z_normal)
            n += z_cached.shape[0]
            if n >= 12:
                break
    return f"{n} windows, predictor input identical (tolerance 0)"


def t_real_dino():
    """Optional (SELFTEST_REAL_DINO=1; downloads DINOv2 through torch.hub): no stochastic modules, train mode == eval
    mode and batch-size independent features on the CPU, with the real ViT-S/14."""
    import os

    if os.environ.get("SELFTEST_REAL_DINO") != "1":
        raise _Skip("set SELFTEST_REAL_DINO=1 (needs network / torch.hub cache and thread0 packages)")
    sys.path.insert(0, str(ROOT / "thread0"))
    from models.dino import DinoV2Encoder
    from lehami.dinowm_vision import encoder_has_stochastic_modules

    enc = DinoV2Encoder("dinov2_vits14", "x_norm_patchtokens")
    assert encoder_has_stochastic_modules(enc) == []
    x = torch.randn(4, 3, 196, 196)
    with torch.no_grad():
        enc.train()
        a = enc(x)
        enc.eval()
        b = enc(x)
        c = enc(x[:1])
    assert torch.equal(a, b) and torch.equal(b[:1], c)
    return "train == eval, batch 4 == batch 1 (CPU, tolerance 0)"


def main(argv=None) -> int:
    for name, fn in [("ridge probe", t_ridge), ("pooling and push-t targets", t_pool_and_targets),
                     ("zero proprio encoder", t_zero_proprio), ("step budget and fractions", t_budget),
                     ("stochastic module detector", t_stochastic_modules), ("config defaults and smoke", t_config),
                     ("planner arms", t_arms), ("waiting dependencies", t_waiting),
                     ("024 reuse verification", t_reuse_verification), ("paired bootstrap", t_bootstrap), ("multi-GPU options", t_multi_gpu), ("NCCL / watchdog", t_watchdog), ("warm_start on/off", t_warm_start_semantics), ("2-process CPU (gloo) data parallel", t_ddp_cpu),
                     ("cached features = normal predictor input", t_feature_cache_equivalence),
                     ("real DINOv2 train/eval/batch invariance", t_real_dino)]:
        check(name, fn)
    print(f"selftest: passed={RESULTS['passed']} failed={RESULTS['failed']} skipped={RESULTS['skipped']}")
    return 1 if RESULTS["failed"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
