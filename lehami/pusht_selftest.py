"""CPU selftest pieces shared by experiments 031-037 (no thread0, no data, no GPU, no simulator).

* ``fake_thread0``: thread0's real ``planning/mpc.py`` and ``planning/base_planner.py`` run with stub ``hydra`` /
  ``einops`` / ``utils`` and a fake sub-planner and evaluator, to test the success-check schedule, the warm start and the
  budget of ``lehami.dinowm_mpc.PeriodicCheckMPCPlanner`` / ``lehami.pusht_mpc.WarmStartMPCPlanner``;
* ``model_checks``: the model options of a config (AdaLN-Zero, N_V != N_K, v self-attention, damping, proprio, EMA);
* ``arm_checks``: arm resolution and the format of ``selected_planner.json`` against ``dinowm_eval.read_tuned_planner``;
* ``fixture_config`` and the flows in the folders' ``selftest.py``: the real runners on ``type: synthetic_arms``.
"""
from __future__ import annotations

import contextlib
import copy
import importlib
import importlib.util
import json
import pickle
import sys
import traceback
import types
from pathlib import Path
from typing import Any, Callable, Dict, List

import numpy as np
import torch

REPO = Path(__file__).resolve().parents[1]


class Checker:
    def __init__(self) -> None:
        self.passed = 0
        self.failed = 0

    def check(self, name: str, ok: bool, detail: str = "") -> bool:
        self.passed += bool(ok)
        self.failed += not ok
        print(f"[{'PASS' if ok else 'FAIL'}] {name} {'' if ok else detail}", flush=True)
        return bool(ok)

    def run(self, name: str, fn: Callable[[], Any]) -> None:
        try:
            fn()
        except Exception:  # noqa: BLE001
            self.failed += 1
            print(f"[FAIL] {name} raised:\n{traceback.format_exc()}", flush=True)

    def finish(self) -> int:
        print(f"\nselftest: {self.passed} passed, {self.failed} failed", flush=True)
        return 0 if self.failed == 0 else 1


# ------------------------------------------------------------------------------------------------ fake thread0 MPC


class _FakeSub:
    def __init__(self, horizon, num_samples, topk, opt_steps, var_scale=1, eval_every=1, wm=None, action_dim=10,
                 **kwargs):
        self.horizon, self.num_samples, self.topk, self.opt_steps = horizon, num_samples, topk, opt_steps
        self.action_dim, self.received = action_dim, []
        self.logging_prefix = ""

    def plan(self, obs_0, obs_g, actions=None):
        self.received.append(None if actions is None else tuple(actions.shape))
        return torch.ones(obs_0["visual"].shape[0], self.horizon, self.action_dim), None


class FakeEvaluator:
    frameskip = 5

    def __init__(self, need: List[int]):
        self.need, self.calls = np.asarray(need), []

    def get_init_cond(self):
        return {"visual": torch.zeros(len(self.need), 1, 1)}, torch.zeros(len(self.need), 3)

    def assign_init_cond(self, obs_0, state_0):
        pass

    def eval_actions(self, actions, action_len=None, filename="output", save_video=False):
        n_actions = int(actions.shape[1])
        self.calls.append((filename, n_actions))
        b = actions.shape[0]
        return {}, self.need <= n_actions, {"visual": torch.zeros(b, n_actions + 1, 1)}, torch.zeros(b, n_actions + 1, 3)


class _NullRun:
    def log(self, *_):
        pass


class _Pre:
    @staticmethod
    def normalize_actions(x):
        return x


@contextlib.contextmanager
def fake_thread0():
    """Yields ``(MPCPlanner module, helpers)`` with thread0's own ``planning/mpc.py`` importable; restores ``sys.modules``."""
    names = ["hydra", "hydra.utils", "einops", "utils", "planning", "planning.mpc", "planning.base_planner",
             "lehami.dinowm_mpc", "lehami.pusht_mpc"]
    saved = {n: sys.modules.get(n) for n in names}
    try:
        hydra = types.ModuleType("hydra")
        hydra_utils = types.ModuleType("hydra.utils")

        def instantiate(cfg, **kwargs):
            cfg = {k: v for k, v in dict(cfg).items() if k not in ("_target_", "target")}
            return _FakeSub(**cfg, **{k: v for k, v in kwargs.items() if k in ("wm", "action_dim")})

        hydra_utils.instantiate = instantiate
        hydra.utils = hydra_utils
        einops = types.ModuleType("einops")

        def rearrange(t, pattern, **kw):
            if pattern.startswith("... (f d)"):
                return t.reshape(*t.shape[:-1], kw["f"], t.shape[-1] // kw["f"])
            return t.reshape(*t.shape[:-2], t.shape[-2] * t.shape[-1])

        einops.rearrange, einops.repeat = rearrange, None
        utils = types.ModuleType("utils")
        utils.slice_trajdict_with_t = lambda d, start_idx=0, end_idx=None, step=1: {
            k: v[:, start_idx:end_idx:step] for k, v in d.items()}
        planning = types.ModuleType("planning")
        planning.__path__ = [str(REPO / "thread0" / "planning")]
        sys.modules.update({"hydra": hydra, "hydra.utils": hydra_utils, "einops": einops, "utils": utils,
                            "planning": planning})
        for n in ("planning.mpc", "planning.base_planner", "lehami.dinowm_mpc", "lehami.pusht_mpc"):
            sys.modules.pop(n, None)
        yield importlib.import_module("planning.mpc")
    finally:
        for n, mod in saved.items():
            if mod is None:
                sys.modules.pop(n, None)
            else:
                sys.modules[n] = mod


def mpc_checks(chk: Checker) -> None:
    """Spec 4.2: 50-action budget, success tested after 5, 10, ..., 50 executed actions also for k < 5 (also in the
    middle of a chunk), warm start only when asked, the arm's H and k re-applied after PlanWorkspace's overwrite."""
    from lehami.pusht_protocol import setting_planner

    plan_spec = {"budget": {"env_actions": 50}, "success_check": {"every_actions": 5}}
    need = [3, 7, 12, 50, 51]  # executed actions after which each episode is a success; the last one never is
    with fake_thread0() as mpc_module:
        from lehami import pusht_mpc

        def run(setting: Dict[str, Any]):
            planner_cfg = setting_planner(setting, plan_spec)
            target = planner_cfg.pop("_target_")
            cls = mpc_module.MPCPlanner if target.endswith("MPCPlanner") and "pusht" not in target else pusht_mpc.WarmStartMPCPlanner
            evaluator = FakeEvaluator(need)
            planner = cls(wm=torch.nn.Linear(1, 1), env=None, action_dim=10, objective_fn=None, preprocessor=_Pre(),
                          evaluator=evaluator, wandb_run=_NullRun(), log_filename=None, **planner_cfg)
            planner.sub_planner.horizon = 5  # PlanWorkspace.__init__: horizon and n_taken_actions := goal_H
            planner.n_taken_actions = 5
            obs = {"visual": torch.zeros(5, 1, 1)}
            actions, action_len = planner.plan(obs, obs)
            return planner, evaluator, actions, action_len, target

        base = {"H": 5, "k": 5, "S": 16, "topk": 4, "opt_steps": 2, "warm_start": False}
        planner, ev, actions, alen, target = run(base)
        chk.check("mpc: H = k = 5 uses thread0's own MPCPlanner (024 default)", target == "planning.mpc.MPCPlanner", target)
        chk.check("mpc: k = 5 success points 5,10,...", alen.tolist() == [5, 10, 15, 50, float("inf")], str(alen))
        chk.check("mpc: k = 5 total executed actions = 50 (budget)", actions.shape[1] == 50, str(actions.shape))

        for k, warm in ((1, True), (2, True), (2, False), (3, True)):
            setting = dict(base, H=10, k=k, warm_start=warm)
            if 50 % k:
                try:
                    setting_planner(setting, plan_spec)
                    chk.check(f"mpc: k={k} not dividing the budget is refused", False)
                except ValueError:
                    chk.check(f"mpc: k={k} not dividing the budget is refused", True)
                continue
            planner, ev, actions, alen, target = run(setting)
            chk.check(f"mpc: k={k} uses WarmStartMPCPlanner", target.endswith("WarmStartMPCPlanner"), target)
            chk.check(f"mpc: k={k} H=10 re-applied after the goal_H overwrite",
                      pusht_mpc.LAST["horizon"] == 10 and pusht_mpc.LAST["n_taken_actions"] == k, str(pusht_mpc.LAST))
            chk.check(f"mpc: k={k} success only at executed actions 5,10,..., 50 -> {alen.tolist()}",
                      alen.tolist() == [5, 10, 15, 50, float("inf")], str(alen))
            chk.check(f"mpc: k={k} budget 50 executed actions", actions.shape[1] == 50, str(actions.shape))
            sub = planner.sub_planner.received
            if warm:
                chk.check(f"mpc: k={k} warm start hands on the unexecuted rest (H-k={10 - k} actions)",
                          sub[0] is None and all(s == (5, 10 - k, 10) for s in sub[1:]), str(sub[:3]))
            else:
                chk.check(f"mpc: k={k} warm_start false never hands on actions", all(s is None for s in sub), str(sub[:3]))
            chk.check(f"mpc: k={k} {50 // k} replannings (one episode never succeeds)", len(sub) == 50 // k, str(len(sub)))
        # k = 2: the check at 5 actions falls in the middle of the third chunk (executed 6) and is a prefix evaluation
        planner, ev, actions, alen, _ = run(dict(base, H=10, k=2, warm_start=True))
        chk.check("mpc: k=2 check at 5 actions evaluates the 5-action prefix inside the chunk",
                  any(name.endswith("check5") and n == 5 for name, n in ev.calls), str(ev.calls[:8]))
        chk.check("mpc: k=2 never evaluates a 6-action prefix as a check point (6 is not a multiple of 5)",
                  not any("check6" in name for name, _ in ev.calls))
        # H = k = 2 etc. are not the default shape
        planner, ev, actions, alen, target = run(dict(base, H=5, k=5, S=32, topk=3))
        chk.check("mpc: H = k = 5 with another S still the plain class", target == "planning.mpc.MPCPlanner")


# ------------------------------------------------------------------------------------------------ model


def model_checks(chk: Checker, name: str, model_cfg: Dict[str, Any], train_cfg: Dict[str, Any],
                 expected: Dict[str, Any]) -> None:
    """Builds the experiment's model (width shrunk) on synthetic features and checks the options in ``expected``."""
    from lehami.benchmarks import SyntheticProprioBenchmark
    from lehami.datasets import collate_trajectories
    from lehami.models.lehami_world_model import LeHamiWorldModel

    cfg = dict(model_cfg, dim=32)
    spec = {"num_trajectories": {"train": 8, "val": 4, "test": 4},
            "dataset": {"num_entities": 3, "enc_dim": 16, "grid_size": 3}}
    bench = SyntheticProprioBenchmark(spec, 0)
    torch.manual_seed(0)
    model = bench.build_model(dict(cfg, rollout_horizon=int(train_cfg["rollout_horizon"])))
    for key, value in expected.items():
        if key == "proprio":
            chk.check(f"{name}: proprio_dim {'> 0' if value else '= 0'}", (model.proprio_dim > 0) == value)
        else:
            chk.check(f"{name}: model.{key} = {value}", model.config.get(key) == value, str(model.config.get(key)))
    data = bench._dataset("train", model.history + int(train_cfg["rollout_horizon"]))
    batch = collate_trajectories([data[i] for i in range(4)])
    batch = {"obs": batch["obs"], "actions": batch["actions"], **({"proprio": batch["proprio"]} if "proprio" in batch else {})}
    out = model.compute_loss(batch)
    chk.check(f"{name}: loss is finite", bool(torch.isfinite(out["loss"])), str(out["loss"]))
    out["loss"].backward()
    no_grad = [n for n, p in model.named_parameters() if p.requires_grad and p.grad is None]
    chk.check(f"{name}: every parameter received a gradient", not no_grad, str(no_grad[:5]))
    nk, nv = model.config['num_k_tokens'] + (1 if model.proprio_dim else 0), model.config['num_v_tokens'] + (1 if model.proprio_dim else 0)
    z_k, z_v = model.encode_tokens(batch["obs"][:, :2], batch.get("proprio", None)[:, :2] if "proprio" in batch else None)
    chk.check(f"{name}: token shapes Z_K {tuple(z_k.shape[1:2])} Z_V {tuple(z_v.shape[1:2])} = ({nk},), ({nv},)",
              z_k.shape[1] == nk and z_v.shape[1] == nv, f"{z_k.shape} {z_v.shape}")
    k_seq, v_seq = model.rollout(z_k, z_v, batch["actions"][:, :3])
    chk.check(f"{name}: rollout shapes (B, 3, N_K, D) / (B, 3, N_V, D)",
              tuple(k_seq.shape[1:3]) == (3, nk) and tuple(v_seq.shape[1:3]) == (3, nv), f"{k_seq.shape} {v_seq.shape}")
    if cfg.get("action_injection") == "adaln_zero":
        with torch.no_grad():
            k2, v2 = model.predict_step(z_k, z_v, batch["actions"][:, 0])
        gamma = float(model.predictor.step.gamma) if model.config.get("damping") else 0.0
        chk.check(f"{name}: AdaLN-Zero at initialisation applies no force (Z_K only damped)",
                  torch.allclose(k2, (1.0 - gamma) * z_k, atol=1e-6), f"{(k2 - (1.0 - gamma) * z_k).abs().max()}")
        chk.check(f"{name}: AdaLN-Zero at initialisation: Z_V still moves (drift)", not torch.allclose(v2, z_v))
        chk.check(f"{name}: no action tokens in the force context", model.predictor.action_injection == "adaln_zero")
    if cfg.get("damping"):
        chk.check(f"{name}: damping parameter present and learned", hasattr(model.predictor.step, "raw_gamma")
                  and model.predictor.step.raw_gamma.grad is not None)
    if int(cfg.get("v_self_attention_layers", 0)):
        chk.check(f"{name}: v self-attention block(s) present", len(model.predictor.step.v_self_attn) == int(cfg["v_self_attention_layers"]))
    # U0 default reproduced by explicit default values (same modules, same initial weights)
    plain = {k: v for k, v in cfg.items() if k not in ("action_injection", "v_self_attention_layers", "damping", "proprio",
                                                      "num_v_tokens", "num_k_tokens")}
    torch.manual_seed(1)
    a = bench.build_model(dict(plain))
    torch.manual_seed(1)
    b = bench.build_model(dict(plain, action_injection="tokens", v_self_attention_layers=0, damping=False))
    same = all(torch.equal(x, y) for x, y in zip(a.state_dict().values(), b.state_dict().values())) \
        and list(a.state_dict()) == list(b.state_dict())
    chk.check(f"{name}: explicit U0 option values give the same modules and initial weights as leaving them out", same)


# ------------------------------------------------------------------------------------------------ arms / files


def write_pairs(path: Path, n: int, seed: int = 0) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    rng = np.random.RandomState(seed)
    with open(path, "wb") as handle:
        pickle.dump({"state_0": rng.randn(n, 7), "state_g": rng.randn(n, 7), "goal_H": 5,
                     "obs_0": {"visual": np.zeros((n, 1, 2, 2, 3), np.uint8), "proprio": np.zeros((n, 1, 4))},
                     "obs_g": {"visual": np.zeros((n, 1, 2, 2, 3), np.uint8), "proprio": np.zeros((n, 1, 4))}}, handle)
    return path


def write_selected(path: Path, setting_id: str = "c05", H: int = 10, k: int = 2, S: int = 300, warm: bool = True,
                   budget: int = 50, every: int = 5, opt_steps: int = 30) -> Path:
    """A ``selected_planner.json`` in 031's documented format (hand-written, independent of ``pusht_tune``)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({
        "format": "031_selected_planner_v1", "setting_id": setting_id, "n_taken_actions": k, "warm_start": warm,
        "sub_planner": {"horizon": H, "num_samples": S, "topk": max(1, S // 10), "opt_steps": opt_steps, "var_scale": 1},
        "budget": {"env_actions": budget}, "success_check": {"every_actions": every}, "objective": {"alpha": 0}}))
    return path


def arm_checks(chk: Checker, plan_spec: Dict[str, Any], tmp: Path) -> None:
    from lehami import pusht_protocol as pp

    spec = copy.deepcopy(plan_spec)
    selected = write_selected(tmp / "selected_planner.json")
    spec["arms"]["tuned"] = {"planner_file": str(selected.relative_to(tmp))}
    default, dset = pp.resolve_arm("default", spec, tmp)
    chk.check("arms: default = thread0's pusht_mpc (H5 k5 S300 top30 opt30, 10 iterations, plain MPCPlanner)",
              (dset["H"], dset["k"], dset["S"], dset["topk"], dset["opt_steps"]) == (5, 5, 300, 30, 30)
              and default["max_iter"] == 10 and default["_target_"] == pp.DEFAULT_MPC, str(default))
    tuned, tset = pp.resolve_arm("tuned", spec, tmp)
    chk.check("arms: tuned = the selected setting (H10 k2 S300 warm), max_iter = 50 / k = 25, warm-start class",
              tuned["max_iter"] == 25 and tuned["warm_start"] is True and tuned["_target_"] == pp.WARM_MPC
              and tuned["check_every"] == 5 and tuned["arm_horizon"] == 10 and tuned["arm_n_taken"] == 2, str(tuned))
    sel2 = write_selected(tmp / "cold.json", H=10, k=5, S=300, warm=False)
    spec["arms"]["tuned"] = {"planner_file": "cold.json"}
    cold, _ = pp.resolve_arm("tuned", spec, tmp)
    chk.check("arms: warm_start false is kept in the planner dict", cold["warm_start"] is False and cold["_target_"] == pp.WARM_MPC)
    spec["arms"]["tuned"] = {"planner_file": str(selected.relative_to(tmp))}
    wall_file = tmp / "wall.json"
    wall_file.write_text(json.dumps({"num_samples": 1200}))
    wall, wset = pp.resolve_arm("wallclock", spec, tmp, wall_file)
    chk.check("arms: wallclock = tuned with S 1200 and top 10 % = 120",
              wall["sub_planner"]["num_samples"] == 1200 and wall["sub_planner"]["topk"] == 120
              and wall["n_taken_actions"] == 2 and wall["sub_planner"]["horizon"] == 10, str(wall))
    try:
        pp.resolve_arm("wallclock", spec, tmp, tmp / "nope.json")
        chk.check("arms: wallclock without its selection file is refused", False)
    except FileNotFoundError:
        chk.check("arms: wallclock without its selection file is refused", True)
    bad = write_selected(tmp / "bad.json", budget=40)
    spec["arms"]["tuned"] = {"planner_file": "bad.json"}
    try:
        pp.resolve_arm("tuned", spec, tmp)
        chk.check("arms: a selected file made for another budget is refused", False)
    except ValueError:
        chk.check("arms: a selected file made for another budget is refused", True)
    try:
        pp.setting_planner({"H": 5, "k": 3, "S": 10, "warm_start": True}, spec)
        chk.check("arms: k = 3 does not divide the budget 50", False)
    except ValueError:
        chk.check("arms: k = 3 does not divide the budget 50", True)
    # interface with A: dinowm_eval.read_tuned_planner
    from lehami import dinowm_eval

    read = dinowm_eval.read_tuned_planner(selected)
    chk.check("interface: dinowm_eval.read_tuned_planner reads the documented file",
              read["n_taken_actions"] == 2 and read["sub_planner"]["horizon"] == 10 and read["warm_start"] is True, str(read))


# ------------------------------------------------------------------------------------------------ fixtures for the flows


def sha256_of(path: Path) -> str:
    from lehami.benchmarks import file_sha256

    return file_sha256(path)


def synthetic_dataset_block(plan: Dict[str, Any]) -> Dict[str, Any]:
    return {"type": "synthetic_arms", "num_trajectories": {"train": 8, "val": 4, "test": 4},
            "dataset": {"num_entities": 3, "enc_dim": 16, "grid_size": 3}, "plan": plan}


def shrink_training(cfg: Dict[str, Any]) -> None:
    if "model" in cfg:
        cfg["model"]["dim"] = 32
    if "train" in cfg:
        cfg["train"].update(epochs=1, batch_size=4, rollout_horizon=2, amp=False, num_workers=0, max_train_batches=2,
                            max_val_batches=1)
    if "evaluate" in cfg:
        cfg["evaluate"].update(horizons=[1, 2], batch_size=4, num_workers=0, max_batches=1)
    if "rollout_long" in cfg:
        cfg["rollout_long"].update(horizons=[2, 3], probe=dict(cfg["rollout_long"]["probe"], max_fit_frames=64))
    if "efficiency" in cfg:
        cfg["efficiency"].update(plans=3, discard_first=1)


def planner_protocol(selected: Dict[str, Any], dinowm_style: bool, objective_alpha: float = 0.0) -> Dict[str, Any]:
    """The ``protocol`` of a plan result for a setting dict (``warm_start`` omitted when ``dinowm_style``)."""
    planner = {"n_taken_actions": selected["k"], "max_iter": 50 // selected["k"],
               "sub_planner": {"horizon": selected["H"], "num_samples": selected["S"], "topk": selected["topk"],
                               "opt_steps": selected["opt_steps"]}}
    if not dinowm_style:
        planner["warm_start"] = selected["warm_start"]
    return {"planner": planner, "objective": {"alpha": objective_alpha}}


def write_reference(ref: Dict[str, Any], arm: str, seeds: List[int], root: Path, sha: str, protocol: Dict[str, Any],
                    n: int, rng: np.random.RandomState, smoke: bool = False) -> None:
    """Result files of a reference experiment in the layout ``pusht_protocol.read_reference`` reads."""
    def body() -> Dict[str, Any]:
        return {"episodes": {"success": (rng.random_sample(n) < 0.4).astype(float).tolist()}, "pairs_sha256": sha,
                "protocol": protocol, "smoke": smoke}

    base = root / ref["dir"]
    if "model" in ref:
        files = [base / "pusht" / f"plan_{ref['model']}_{arm}.json"]
    elif ref.get("stage") == "evaluate_selected":
        files = [base / "evaluate_selected" / f"s{s}.json" for s in seeds]
    else:
        files = [base / ref.get("dataset", "pusht") / f"s{s}" / f"plan_{arm}.json" for s in seeds]
    for f in files:
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_text(json.dumps(body()))


# ------------------------------------------------------------------------------------------------ 032 / 035 / 036 / 037 flow


def upgrade_selftest(here: Path, expected_model: Dict[str, Any]) -> int:
    """Selftest of experiments 032, 035, 036, 037: ``here`` is the experiment folder."""
    import io
    import tempfile

    import yaml

    from lehami import pusht_protocol as pp
    from lehami import pusht_runner

    if torch.cuda.is_available():
        raise AssertionError("selftest must execute in CPU-only mode (CUDA_VISIBLE_DEVICES is blanked by run.py)")
    chk = Checker()
    src = yaml.safe_load((here / "config.yaml").read_text(encoding="utf-8"))
    name = src["name"]
    chk.check(f"{name}: config name matches the folder, approved false, seeds 0 1 2",
              name == here.name and src["approved"] is False and src["seeds"] == [0, 1, 2])
    chk.check(f"{name}: --check refuses nothing but reports waiting; the pairs are 028's file",
              src["datasets"]["pusht"]["plan"]["pairs_file"] == "experiments/028_b1_dinowm_pusht/outputs/pusht/plan_pairs.pkl"
              and "024_lehami" not in json.dumps(src["datasets"]["pusht"]["plan"]) and src["depends_on"]["pairs"].startswith("experiments/028"))
    chk.check(f"{name}: planner arms default / tuned / wallclock", list(src["datasets"]["pusht"]["plan"]["arms"]) == ["default", "tuned", "wallclock"])
    chk.check(f"{name}: budget 50 actions, success check every 5",
              src["datasets"]["pusht"]["plan"]["budget"] == {"env_actions": 50}
              and src["datasets"]["pusht"]["plan"]["success_check"] == {"every_actions": 5})
    chk.run("mpc", lambda: mpc_checks(chk))
    chk.run("model", lambda: model_checks(chk, name, src["model"], src["train"], expected_model))
    with tempfile.TemporaryDirectory(prefix=f"{name}_") as tmp_name:
        tmp = Path(tmp_name)
        chk.run("arms", lambda: arm_checks(chk, copy.deepcopy(src["datasets"]["pusht"]["plan"]), tmp / "arms"))
        chk.run("flow", lambda: _upgrade_flow(chk, src, here, tmp))
    return chk.finish()


def _upgrade_flow(chk: Checker, src: Dict[str, Any], here: Path, tmp: Path) -> None:
    import yaml

    from lehami import pusht_protocol as pp
    from lehami import pusht_runner
    from lehami.experiment import load_config

    name = src["name"]
    cfg = copy.deepcopy(src)
    cfg.pop("smoke", None)
    cfg.pop("fetch", None)
    cfg.update(name=name + "_selftest", seeds=[0, 1], approved=True, device="cpu", drive={"remote": None, "flags": []},
               output_dir=str(tmp / "out"))
    shrink_training(cfg)
    plan = cfg["datasets"]["pusht"]["plan"]
    pairs, search = tmp / "pairs" / "plan_pairs.pkl", tmp / "pairs" / "search_pairs.pkl"
    selected, ref028 = tmp / "031" / "selected_planner.json", tmp / "028"
    plan.update(pairs_file=str(pairs))
    plan["overrides"].update(n_evals=6)
    plan["arms"]["tuned"] = {"planner_file": str(selected)}
    plan["arms"]["wallclock"].update(num_samples_grid=[16, 32])
    plan["arms"]["default"]["planner"]["sub_planner"].update(num_samples=32, topk=3, opt_steps=2)  # CPU time only
    plan["arms"]["wallclock"]["timing_pairs"]["pairs_file"] = str(search)
    tmodel = plan["arms"]["wallclock"]["time_reference"]["model"]
    cfg["datasets"]["pusht"] = synthetic_dataset_block(plan)
    cfg["depends_on"]["dinowm"] = str(ref028 / "results.json")
    rng = np.random.RandomState(0)
    seeds = cfg["seeds"]
    cfg_path = tmp / "config.yaml"

    def save_cfg() -> None:
        cfg_path.write_text(yaml.safe_dump(cfg, sort_keys=False))

    # references of the criteria: files in the layouts the real references have, under tmp
    refs = {}
    for key in ("reference", "report_only"):
        for rname, ref in (cfg.get(key) or {}).items():
            if isinstance(ref, dict) and "dir" in ref:
                ref["dir"] = str(tmp / "refs" / rname)
                refs[rname] = ref
    save_cfg()

    out = tmp / "out" / "pusht"
    # 1. nothing exists: train / evaluate / rollout_long run, the planning units wait
    code = pusht_runner.main(["--config", str(cfg_path), "--no_upload"])
    chk.check(f"{name} flow 1: planning units wait for pairs / 031 file -> exit code 2", code == 2, str(code))
    for s in seeds:
        chk.check(f"{name} flow 1: s{s} train, evaluate, rollout_long finished",
                  all((out / f"s{s}" / f).is_file() for f in ("train.json", "evaluate.json", "rollout_long.json")))
        chk.check(f"{name} flow 1: s{s} no plan file while the pairs are missing", not list((out / f"s{s}").glob("plan_*.json")))
    chk.check(f"{name} flow 1: the missing pair file was not created", not pairs.exists() and not search.exists())
    results = json.loads((tmp / "out" / "results.json").read_text())
    chk.check(f"{name} flow 1: results.json records waiting units and every verdict is not_evaluable",
              len(results["waiting_units"]) > 0 and all(v["status"] == "not_evaluable" for v in results["verdict"].values()),
              json.dumps(results["verdict"])[:300])
    train0 = json.loads((out / "s0" / "train.json").read_text())
    ema = (cfg["train"].get("ema") or {}).get("decay")
    chk.check(f"{name} flow 1: EMA {'on' if ema else 'off'} in the checkpoint", ("ema" in train0) == bool(ema), str(train0.get("ema")))
    rl = json.loads((out / "s0" / "rollout_long.json").read_text())
    ok = [k for k, v in rl["results"].items() if v.get("n_episodes")]
    chk.check(f"{name} flow 1: rollout_long has results for {len(ok)} start/horizon cells with probe errors and latent ratios",
              len(ok) >= 3 and all("probe_pred_h" in rl["results"][k] and "latent" in rl["results"][k] for k in ok), str(rl["results"].keys()))
    chk.check(f"{name} flow 1: rollout_long probe fitted on real states", rl["probe"]["n_fit_frames"] > 0, str(rl["probe"]))
    chk.check(f"{name} flow 1: exit code 2 from --check", pusht_runner.main(["--config", str(cfg_path), "--check", "--no_upload"]) == 2)

    # 2. the files appear: 028's pairs, 031's selected setting, 028's DINO-WM timing
    pp_ = pairs.parent
    from lehami.pusht_selftest import write_pairs as wp, write_selected as ws

    wp(pairs, 6, 0)
    wp(search, 2, 1)
    ws(selected, "c05", 10, 2, 32, True, opt_steps=2)
    ref_dir = ref028 / "pusht"
    ref_dir.mkdir(parents=True, exist_ok=True)
    (ref_dir / f"efficiency_{tmodel}_default.json").write_text(json.dumps({"total_ms_per_action_median": 1e9,
                                                                         "gpu": {"name": "none"}}))
    sha = sha256_of(pairs)
    tuned_setting = {"H": 10, "k": 2, "S": 32, "topk": 3, "opt_steps": 2, "warm_start": True}
    default_setting = {"H": 5, "k": 5, "S": 32, "topk": 3, "opt_steps": 2, "warm_start": False}
    for rname, ref in refs.items():
        for arm in ("default", "tuned"):
            style = "model" in ref
            pp.__dict__  # noqa: B018
            write_reference(ref, arm, seeds, tmp / "refs_root", sha,
                            planner_protocol(tuned_setting if arm == "tuned" else default_setting, style, 0.0),
                            6, rng)
    # the references' dirs are absolute: read_reference joins them to the repo root, which keeps an absolute path
    code = pusht_runner.main(["--config", str(cfg_path), "--no_upload"])
    chk.check(f"{name} flow 2: after the files exist the run completes -> exit code 0", code == 0, str(code))
    ran_all = True
    for s in seeds:
        for arm in plan_arms(src):
            f = out / f"s{s}" / f"plan_{arm}.json"
            ran_all &= f.is_file()
            if f.is_file():
                d = json.loads(f.read_text())
                chk.check(f"{name} flow 2: s{s} plan_{arm}: 6 pair results, pairs sha256 = the file's, setting recorded",
                          len(d["episodes"]["success"]) == 6 and d["pairs_sha256"] == sha and d["arm"] == arm
                          and d["weights_used"] == ("ema" if ema else "raw"), str({k: d.get(k) for k in ("pairs_sha256", "arm", "weights_used")}))
        for arm in cfg["efficiency"]["arms"]:
            e = out / f"s{s}" / f"efficiency_{arm}.json"
            ran_all &= e.is_file()
    chk.check(f"{name} flow 2: every plan and efficiency file exists", ran_all)
    if "wallclock" in pusht_runner.skipped_arms(cfg):  # user decision 2026-12-06: no wallclock unit is scheduled or run
        chk.check(f"{name} flow 2: wallclock skipped by config: no wallclock_select / plan_wallclock file, no wallclock unit listed",
                  not (out / "wallclock_select.json").exists() and not (out / "s0" / "plan_wallclock.json").exists()
                  and not any(u[0] == "wallclock_select" or u[2] == "wallclock" for u in pusht_runner.all_units(cfg, list(pusht_runner.STAGES))))
        info_file = out / "wallclock_select.json"
        info_file.write_text(json.dumps({"num_samples": 4800}))  # an earlier wallclock_select result: reported as information only
        pusht_runner.main(["--config", str(cfg_path), "--no_upload"])
        skipped = json.loads((tmp / "out" / "results.json").read_text()).get("skipped_arms", {}).get("wallclock", {})
        chk.check(f"{name} flow 2: results.json skipped_arms.wallclock = skipped by user decision, old wallclock_select shown as info, not run",
                  skipped.get("status") == "skipped by user decision" and skipped.get("wallclock_select_info_only") == {"num_samples": 4800}
                  and "wallclock_select" not in json.loads((tmp / "out" / "results.json").read_text())["units"], str(skipped))
        info_file.unlink()
    else:
        wall = json.loads((out / "wallclock_select.json").read_text())
        chk.check(f"{name} flow 2: wallclock picks the largest S (reference 1e9 ms) = 32, topk 3 (10 %)",
                  wall["num_samples"] == 32 and wall["topk"] == 3 and not wall["exceeds_reference"], json.dumps(wall)[:200])
        wp_ = json.loads((out / "s0" / "plan_wallclock.json").read_text())
        chk.check(f"{name} flow 2: plan_wallclock used S = 32 on the tuned H and k",
                  wp_["setting"]["S"] == 32 and wp_["setting"]["H"] == 10 and wp_["setting"]["k"] == 2, str(wp_["setting"]))
    results = json.loads((tmp / "out" / "results.json").read_text())
    verdict = results["verdict"]
    chk.check(f"{name} flow 2: every criterion evaluable on the fixture references",
              all(v["status"] in (pp.MET, pp.NOT_MET) for v in verdict.values()), json.dumps(verdict)[:600])
    chk.check(f"{name} flow 2: results.json has per-seed plan success, mean and std (ddof 1) per arm",
              all(arm in results["summary"]["plan"] and results["summary"]["plan"][arm]["std"] is not None for arm in plan_arms(src)))
    chk.check(f"{name} flow 2: training budget recorded (optimizer steps, frames per sample)",
              results["summary"]["training"]["0"]["optimizer_steps"] > 0 and results["summary"]["training"]["0"]["frames_per_sample"] == 4)
    chk.check(f"{name} flow 2: pair files recorded with sha256", results["pair_files"]["pairs"]["sha256"] == sha)
    # 3. resume: nothing runs again
    before = {p: p.stat().st_mtime_ns for p in out.rglob("*.json")}
    code = pusht_runner.main(["--config", str(cfg_path), "--no_upload"])
    after = {p: p.stat().st_mtime_ns for p in out.rglob("*.json")}
    chk.check(f"{name} flow 3: the same command again skips every finished unit (exit 0, no file rewritten)",
              code == 0 and before == after)
    # 4. one unit lost: only it runs
    victim = out / "s1" / "plan_default.json"
    victim.unlink()
    code = pusht_runner.main(["--config", str(cfg_path), "--no_upload"])
    changed = [p.name for p in out.rglob("*.json") if before.get(p) != p.stat().st_mtime_ns and p.name not in ("results.json",)]
    chk.check(f"{name} flow 4: a deleted plan file is the only unit redone", code == 0 and victim.is_file() and changed == ["plan_default.json"], str(changed))
    # 5. the pair file disappears: waiting, never regenerated
    pairs.unlink()
    victim.unlink()
    code = pusht_runner.main(["--config", str(cfg_path), "--no_upload"])
    chk.check(f"{name} flow 5: missing pair file -> exit 2 and it is not regenerated", code == 2 and not pairs.exists() and not victim.exists())
    # 6. the refused main run
    cfg["approved"] = False
    save_cfg()
    chk.check(f"{name} flow 6: approved false refuses the main run (exit 2)", pusht_runner.main(["--config", str(cfg_path), "--no_upload"]) == 2)


def plan_arms(src: Dict[str, Any]) -> List[str]:
    skip = src.get("skip_arms") or {}
    return [a for a in src["datasets"]["pusht"]["plan"]["arms"] if a not in skip]


# ------------------------------------------------------------------------------------------------ 031 flow


def tune_selftest(here: Path) -> int:
    import tempfile

    import yaml

    from lehami import pusht_tune

    if torch.cuda.is_available():
        raise AssertionError("selftest must execute in CPU-only mode (CUDA_VISIBLE_DEVICES is blanked by run.py)")
    chk = Checker()
    src = yaml.safe_load((here / "config.yaml").read_text(encoding="utf-8"))
    name = src["name"]
    plan = src["datasets"]["pusht"]["plan"]
    chk.check(f"{name}: config name, approved false, seeds 0 1 2, 10 grid settings",
              name == here.name and src["approved"] is False and src["seeds"] == [0, 1, 2] and len(src["grid"]) == 10)
    chk.check(f"{name}: pairs are 028's files (search seed 100 / 20, evaluation 99 / 50), none of 024's",
              src["pairs"]["search"]["file"].startswith("experiments/028") and src["pairs"]["eval"]["pairs_file"].startswith("experiments/028")
              and src["pairs"]["search"]["seed"] == 100 and src["pairs"]["search"]["n_evals"] == 20
              and plan["overrides"]["seed"] == 99 and plan["overrides"]["n_evals"] == 50
              and "pairs_file" not in plan, str(src["pairs"]))
    chk.check(f"{name}: smoke grid is c00 c03 c06 only",
              pusht_tune.grid_ids(_smoke_cfg(here), here / "config.yaml", True) == ["c00", "c03", "c06"])
    chk.run("mpc", lambda: mpc_checks(chk))
    chk.run("select", lambda: _select_checks(chk))
    with tempfile.TemporaryDirectory(prefix=f"{name}_") as tmp_name:
        chk.run("flow", lambda: _tune_flow(chk, src, here, Path(tmp_name)))
    return chk.finish()


def _smoke_cfg(here: Path) -> Dict[str, Any]:
    from lehami.experiment import load_config

    return load_config(here / "config.yaml", True)[0]


def _select_checks(chk: Checker) -> None:
    from lehami.pusht_tune import select_setting

    order = ["c00", "c01", "c02", "c03"]
    table = {"c00": {"0": 0.5, "1": 0.5}, "c01": {"0": 0.6, "1": 0.4}, "c02": {"0": 0.3, "1": 0.7}, "c03": {"0": 0.2, "1": 0.2}}
    r = select_setting(table, {c: 10.0 for c in order}, order)
    chk.check("select: highest mean over seeds; three-way tie (0.5) goes to the lowest ms, then the lowest index",
              r["selected"] == "c00" and r["tied_for_top"] == ["c00", "c01", "c02"], str(r))
    r = select_setting(table, {"c00": 12.0, "c01": 9.0, "c02": 9.0, "c03": 1.0}, order)
    chk.check("select: tie -> lower planning ms per action (c03 is faster but not tied); c01 and c02 tie again -> lower index",
              r["selected"] == "c01" and r["tied_after_ms"] == ["c01", "c02"], str(r))
    table["c03"] = {"0": 0.9, "1": 0.2}
    chk.check("select: a clear winner needs no tie-break", select_setting(table, {c: 1.0 for c in order}, order)["selected"] == "c03")
    third = {"c00": {"0": 0.1, "1": 0.2, "2": 0.3}, "c01": {"0": 0.2, "1": 0.2, "2": 0.2 + 1e-12}}
    chk.check("select: means equal within 1e-9 count as tied", select_setting(third, {"c00": 1.0, "c01": 2.0}, ["c00", "c01"])["tied_for_top"] == ["c00", "c01"])


def _tune_flow(chk: Checker, src: Dict[str, Any], here: Path, tmp: Path) -> None:
    import yaml

    from lehami import dinowm_eval
    from lehami import pusht_protocol as pp
    from lehami import pusht_tune
    from lehami.benchmarks import make_benchmark
    from lehami.train import fit

    name = src["name"]
    cfg = copy.deepcopy(src)
    cfg.pop("smoke", None)
    cfg.pop("fetch", None)
    seeds = [0, 1]
    ckdir, pairs, search = tmp / "024", tmp / "pairs" / "plan_pairs.pkl", tmp / "pairs" / "search_pairs.pkl"
    cfg.update(name=name + "_selftest", seeds=seeds, approved=True, device="cpu", drive={"remote": None, "flags": []},
               output_dir=str(tmp / "out"))
    cfg["grid"] = {c: cfg["grid"][c] for c in ("c00", "c01", "c03", "c06")}
    cfg["fixed"]["opt_steps"] = 2
    cfg["checkpoints"]["dir"] = str(ckdir)
    cfg["pairs"]["search"].update(n_evals=4, file=str(search))
    cfg["pairs"]["eval"]["pairs_file"] = str(pairs)
    cfg["efficiency"].update(plans=3, discard_first=1)
    plan = cfg["datasets"]["pusht"]["plan"]
    plan["overrides"].update(n_evals=6)
    cfg["datasets"]["pusht"] = synthetic_dataset_block(plan)
    cfg_path = tmp / "config.yaml"
    cfg_path.write_text(yaml.safe_dump(cfg, sort_keys=False))
    out = tmp / "out"

    # 1. no checkpoints, no pairs: everything waits, nothing runs, nothing is created
    code = pusht_tune.main(["--config", str(cfg_path), "--no_upload"])
    chk.check(f"{name} flow 1: missing 024 checkpoints and pairs -> waiting (exit 2), no results.json, no pair file",
              code == 2 and not (out / "results.json").exists() and not pairs.exists() and not search.exists(), str(code))
    chk.check(f"{name} flow 1: --check exit code 2", pusht_tune.main(["--config", str(cfg_path), "--check", "--no_upload"]) == 2)

    # 2. 024-like checkpoints (a short synthetic training), 028-like pairs
    bench = make_benchmark(cfg["datasets"]["pusht"], 0, "thread0")
    for s in seeds:
        torch.manual_seed(s)
        model = bench.build_model(dict(cfg_model(), rollout_horizon=2))
        train_loader, val_loader = bench.train_loaders(4, 4, 0)
        fit(model, train_loader, val_loader, ckdir / "pusht" / f"s{s}" / "train", epochs=1, lr=1e-3, weight_decay=0.0,
            device=torch.device("cpu"), seed=s, max_train_batches=2, max_val_batches=1)
    write_pairs(pairs, 6, 0)
    write_pairs(search, 4, 1)
    sha_eval, sha_search = sha256_of(pairs), sha256_of(search)
    for s in seeds:  # 024's plan results (attempt 3 layout) for the verdict
        f = ckdir / "pusht" / f"s{s}" / "plan.json"
        f.write_text(json.dumps({"episodes": {"success": [1.0, 0.0, 0.0, 1.0, 0.0, 0.0]}, "pairs_sha256": sha_eval,
                                 "protocol": planner_protocol({"H": 5, "k": 5, "S": 300, "topk": 30, "opt_steps": 30,
                                                               "warm_start": False}, True)}))
    code = pusht_tune.main(["--config", str(cfg_path), "--no_upload"])
    chk.check(f"{name} flow 2: complete run -> exit code 0", code == 0, str(code))
    files = {"search": sorted((out / "search").glob("c*_s*.json")), "efficiency": sorted((out / "efficiency").glob("*.json")),
             "evaluate": sorted((out / "evaluate_selected").glob("s*.json"))}
    chk.check(f"{name} flow 2: 4 settings x 2 seeds searched, 4 efficiency files, 2 evaluations",
              (len(files["search"]), len(files["efficiency"]), len(files["evaluate"])) == (8, 4, 2),
              str({k: len(v) for k, v in files.items()}))
    searches = [json.loads(f.read_text()) for f in files["search"]]
    chk.check(f"{name} flow 2: every search run used the search pairs (sha256), 4 pairs, seed 100, never the evaluation file",
              all(d["pairs_sha256"] == sha_search and len(d["episodes"]["success"]) == 4 and d["protocol"]["seed"] == 100
                  for d in searches))
    evals = [json.loads(f.read_text()) for f in files["evaluate"]]
    chk.check(f"{name} flow 2: evaluate_selected used the evaluation pairs (sha256), 6 pairs, seed 99",
              all(d["pairs_sha256"] == sha_eval and len(d["episodes"]["success"]) == 6 and d["protocol"]["seed"] == 99 for d in evals))
    sel = json.loads((out / "selected_planner.json").read_text())
    # an independent recomputation of the selection from the stage files
    table = {c: np.mean([np.mean(json.loads((out / "search" / f"{c}_s{s}.json").read_text())["episodes"]["success"]) for s in seeds])
             for c in cfg["grid"]}
    top = max(table.values())
    tied = [c for c in cfg["grid"] if abs(table[c] - top) <= 1e-9]
    ms = {c: json.loads((out / "efficiency" / f"{c}.json").read_text())["total_ms_per_action_median"] for c in cfg["grid"]}
    expect = sorted(tied, key=lambda c: (ms[c], list(cfg["grid"]).index(c)))[0]
    chk.check(f"{name} flow 2: selected {sel['setting_id']} = independent recomputation {expect} (tied {tied})",
              sel["setting_id"] == expect, str(table))
    chk.check(f"{name} flow 2: selected_planner.json format (documented keys, budget, success check)",
              sel["format"] == pp.SELECTED_FORMAT and sel["budget"] == {"env_actions": 50} and sel["success_check"] == {"every_actions": 5}
              and set(sel["sub_planner"]) >= {"horizon", "num_samples", "topk", "opt_steps"} and isinstance(sel["warm_start"], bool))
    chk.check(f"{name} flow 2: the selection record says the evaluation pairs were not used and has no overlap",
              sel["selection"]["evaluation_pairs_used_for_selection"] is False
              and sel["provenance"]["search_vs_eval_overlap"]["disjoint"] is True, str(sel["provenance"]["search_vs_eval_overlap"]))
    chk.check(f"{name} flow 2: provenance has checkpoint hashes and the search pairs hash",
              set(sel["provenance"]["checkpoints_sha256"]) == {"0", "1"} and sel["provenance"]["search_pairs"]["sha256"] == sha_search)
    read = dinowm_eval.read_tuned_planner(out / "selected_planner.json")
    chk.check(f"{name} flow 2: dinowm_eval.read_tuned_planner (A) reads it: k {read['n_taken_actions']}, warm {read['warm_start']}",
              read["n_taken_actions"] == sel["n_taken_actions"] and read["sub_planner"]["horizon"] == sel["sub_planner"]["horizon"]
              and read["warm_start"] == sel["warm_start"])
    plan_spec = {"budget": {"env_actions": 50}, "success_check": {"every_actions": 5},
                 "arms": {"tuned": {"planner_file": str((out / "selected_planner.json"))}}}
    planner, setting = pp.resolve_arm("tuned", plan_spec, Path("/"))
    chk.check(f"{name} flow 2: pusht_protocol.resolve_arm (032-037) turns it into a planner with max_iter 50 / k",
              planner["max_iter"] == 50 // sel["n_taken_actions"] and setting["H"] == sel["sub_planner"]["horizon"])
    results = json.loads((out / "results.json").read_text())
    v = results["verdict"]["H031"]
    chk.check(f"{name} flow 2: H031 evaluable against 024's plan.json on the same pairs (planner differs by design)",
              v["status"] in (pp.MET, pp.NOT_MET) and "gain" in v["arm_results"]["default"], json.dumps(v)[:400])
    chk.check(f"{name} flow 2: search table and evaluate_selected in results.json",
              len(results["search_table"]) == 4 and results["evaluate_selected"]["std"] is not None)
    # 3. resume
    stage_files = lambda: {p: p.stat().st_mtime_ns for p in out.rglob("*.json") if p.name != "results.json"}  # noqa: E731
    before = stage_files()
    code = pusht_tune.main(["--config", str(cfg_path), "--no_upload"])
    after = stage_files()
    chk.check(f"{name} flow 3: the same command again skips every finished unit", code == 0 and before == after)
    # 4. a lost search unit blocks select until it is redone; selected_planner.json is rebuilt only then
    (out / "search" / "c01_s1.json").unlink()
    (out / "selected_planner.json").unlink()
    (out / "evaluate_selected" / "s0.json").unlink()
    code = pusht_tune.main(["--config", str(cfg_path), "--no_upload"])
    chk.check(f"{name} flow 4: a lost search file is redone, then select and evaluate follow", code == 0
              and (out / "search" / "c01_s1.json").is_file() and (out / "selected_planner.json").is_file()
              and (out / "evaluate_selected" / "s0.json").is_file())
    # 5. a missing pair file: waiting, never regenerated
    pairs.unlink()
    (out / "evaluate_selected" / "s1.json").unlink()
    code = pusht_tune.main(["--config", str(cfg_path), "--no_upload"])
    chk.check(f"{name} flow 5: missing evaluation pairs -> exit 2, not regenerated", code == 2 and not pairs.exists())
    # 6. approval
    cfg["approved"] = False
    cfg_path.write_text(yaml.safe_dump(cfg, sort_keys=False))
    chk.check(f"{name} flow 6: approved false refuses the main run (exit 2)", pusht_tune.main(["--config", str(cfg_path), "--no_upload"]) == 2)


def cfg_model() -> Dict[str, Any]:
    return {"dim": 32, "num_heads": 4, "history": 2, "num_substeps": 1, "static_init_prob": 0.5}


# ------------------------------------------------------------------------------------------------ 024 attempt 3


def attempt3_selftest(here: Path) -> int:
    """024: ``datasets.pusht.plan.pairs_file`` (an external, read-only pair file), waiting instead of sampling, sha256."""
    import tempfile

    import yaml

    from lehami import experiment
    from lehami.benchmarks import fixed_pairs_file

    chk = Checker()
    src = yaml.safe_load((here / "config.yaml").read_text(encoding="utf-8"))
    name = src["name"]
    pusht = src["datasets"]["pusht"]
    chk.check(f"{name}: approved true (user approval 2026-12-04, attempt 3), seeds 0 1 2", src["approved"] is True and src["seeds"] == [0, 1, 2])
    chk.check(f"{name}: evaluation pairs = 028's file",
              pusht["plan"]["pairs_file"] == "experiments/028_b1_dinowm_pusht/outputs/pusht/plan_pairs.pkl")
    chk.check(f"{name}: attempt-2 speed settings kept (num_workers 12, frame cache required)",
              src["train"]["num_workers"] == 12 and src["evaluate"]["num_workers"] == 12 and pusht["frame_cache"]["required"] is True)
    chk.check(f"{name}: protocol values unchanged (seed 99, 50 pairs, goal_H 5, max_iter 10, alpha 0)",
              pusht["plan"]["overrides"]["seed"] == 99 and pusht["plan"]["overrides"]["n_evals"] == 50
              and pusht["plan"]["overrides"]["goal_H"] == 5 and pusht["plan"]["overrides"]["planner"]["max_iter"] == 10
              and pusht["plan"]["lehami_overrides"]["objective"]["alpha"] == 0)
    smoke_cfg, _ = experiment.load_config(here / "config.yaml", True)
    chk.check(f"{name}: --smoke samples its own pairs (pairs_file unset in the smoke section)",
              fixed_pairs_file(smoke_cfg["datasets"]["pusht"]["plan"]) is None)
    chk.check(f"{name}: no pair-file option on rope (unchanged)", "pairs_file" not in src["datasets"]["rope"]["plan"])
    with tempfile.TemporaryDirectory(prefix=f"{name}_") as tmp_name:
        chk.run("flow", lambda: _attempt3_flow(chk, src, Path(tmp_name)))
    return chk.finish()


def _attempt3_flow(chk: Checker, src: Dict[str, Any], tmp: Path) -> None:
    import yaml

    from lehami import experiment

    cfg = copy.deepcopy(src)
    cfg.pop("smoke", None)
    cfg["datasets"] = {"pusht": {"type": "synthetic_proprio", "num_trajectories": {"train": 8, "val": 4, "test": 4},
                                 "dataset": {"num_entities": 3, "enc_dim": 16, "grid_size": 3},
                                 "plan": {"pairs_file": str(tmp / "ext" / "plan_pairs.pkl"),
                                          "overrides": {"seed": 99, "n_evals": 6}, "success_rate": 0.5}}}
    cfg.update(name="024_selftest", seeds=[0, 1], device="cpu", approved=True, stages=["train", "evaluate", "plan", "untrained"],
               drive={"remote": None, "flags": []}, output_dir=str(tmp / "out"), thread0_dir="thread0")
    cfg["model"] = dict(cfg["model"], dim=32)
    cfg["train"] = dict(cfg["train"], epochs=1, batch_size=4, rollout_horizon=2, amp=False, num_workers=0,
                        max_train_batches=2, max_val_batches=1)
    cfg["evaluate"] = dict(cfg["evaluate"], horizons=[1, 2], batch_size=4, num_workers=0, max_batches=1)
    cfg.pop("criteria", None)
    path = tmp / "c.yaml"
    path.write_text(yaml.safe_dump(cfg, sort_keys=False))
    ext = Path(cfg["datasets"]["pusht"]["plan"]["pairs_file"])
    out = tmp / "out" / "pusht"
    chk.check("024 attempt 3: --check with the pair file missing -> exit 2 (WAITING)",
              experiment.main(["--config", str(path), "--check", "--no_upload"]) == 2)
    code = experiment.main(["--config", str(path), "--no_upload"])
    chk.check("024 attempt 3: main run with the file missing: train / evaluate run, plan / untrained wait -> exit 2",
              code == 2 and all((out / f"s{s}" / f).is_file() for s in (0, 1) for f in ("train.json", "evaluate.json"))
              and not (out / "s0" / "plan.json").exists() and not (out / "untrained.json").exists(), str(code))
    chk.check("024 attempt 3: the missing pair file is not sampled, neither at the external path nor in the output directory",
              not ext.exists() and not (out / "plan_pairs.pkl").exists())
    res = json.loads((tmp / "out" / "results.json").read_text())
    chk.check("024 attempt 3: results.json lists the waiting stages and no failed stage",
              len(res["waiting_stages"]) == 3 and not res["failed_stages"], str(res.get("waiting_stages")))
    write_pairs(ext, 6, 0)
    sha = sha256_of(ext)
    code = experiment.main(["--config", str(path), "--no_upload"])
    chk.check("024 attempt 3: the same command after the file exists completes -> exit 0", code == 0, str(code))
    plans = [json.loads((out / f"s{s}" / "plan.json").read_text()) for s in (0, 1)] + [json.loads((out / "untrained.json").read_text())]
    chk.check("024 attempt 3: plan (2 seeds) and untrained read the external file and record its sha256 and path",
              all(d["pairs_sha256"] == sha and d["pairs"] == "reused" and d["pairs_file"] == cfg["datasets"]["pusht"]["plan"]["pairs_file"]
                  for d in plans))
    res = json.loads((tmp / "out" / "results.json").read_text())
    chk.check("024 attempt 3: results.json provenance records the file hash", res["provenance"]["pairs_files"]["pusht"]["sha256"] == sha
              and "waiting_stages" not in res)
    chk.check("024 attempt 3: the pair file itself is untouched", sha256_of(ext) == sha)
    # a wrong pair count is an error, not a silent resample
    write_bad = tmp / "bad.pkl"
    write_pairs(write_bad, 5, 0)
    cfg2 = copy.deepcopy(cfg)
    cfg2["datasets"]["pusht"]["plan"]["pairs_file"] = str(write_bad)
    cfg2["output_dir"] = str(tmp / "out2")
    path2 = tmp / "c2.yaml"
    path2.write_text(yaml.safe_dump(cfg2, sort_keys=False))
    code = experiment.main(["--config", str(path2), "--no_upload", "--stages", "train", "plan"])
    chk.check("024 attempt 3: a pair file with the wrong number of pairs fails the plan stage (exit 1)", code == 1, str(code))
    # unset: the old behaviour (first planning stage samples <output_dir>/pusht/plan_pairs.pkl)
    cfg3 = copy.deepcopy(cfg)
    cfg3["datasets"]["pusht"]["plan"].pop("pairs_file")
    cfg3["output_dir"] = str(tmp / "out3")
    path3 = tmp / "c3.yaml"
    path3.write_text(yaml.safe_dump(cfg3, sort_keys=False))
    code = experiment.main(["--config", str(path3), "--no_upload"])
    p3 = tmp / "out3" / "pusht"
    chk.check("024 attempt 3: with the option unset the first planning stage samples the pairs into the output directory",
              code == 0 and (p3 / "plan_pairs.pkl").is_file() and json.loads((p3 / "s0" / "plan.json").read_text())["pairs"] == "sampled"
              and json.loads((p3 / "s1" / "plan.json").read_text())["pairs"] == "reused"
              and "pairs_files" not in json.loads((tmp / "out3" / "results.json").read_text())["provenance"])
