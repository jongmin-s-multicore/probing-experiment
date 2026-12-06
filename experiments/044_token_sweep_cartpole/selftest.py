"""CPU selftest of experiment 044: config, unit list, 033 dependency (mock files), verdict rule (mock numbers), and
N_V != N_K through the DMC adapter (LeHamiAdapter) with tiny dims. No data, no GPU, no DINOv2.

    python experiments/044_token_sweep_cartpole/run.py --selftest
"""
from __future__ import annotations

import json
import sys
import tempfile
import traceback
from pathlib import Path

import yaml

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(HERE))

R = {"passed": 0, "failed": 0}


def check(name, fn):
    try:
        out = fn()
    except Exception:  # noqa: BLE001
        R["failed"] += 1
        print(f"FAIL {name}")
        traceback.print_exc()
        return
    R["passed"] += 1
    print(f"PASS {name}" + (f": {out}" if out else ""))


def run():
    import run as M
    return M


def t_config():
    M = run()
    cfg = M.load(False)
    assert cfg["seeds"] == [0, 1, 2] and cfg["plan"]["seed"] == 99 and cfg["approved"] is True
    assert cfg["planning_precision"] == "tf32"
    assert {k: (v["num_v_tokens"], v["num_k_tokens"]) for k, v in cfg["settings"].items()} == {"v16k8": (16, 8), "v8k16": (8, 16), "v16k16": (16, 16)}
    ref = yaml.safe_load((REPO / "experiments/033_s1_cartpole_upgrade1/config.yaml").read_text())
    # everything but the token counts equals 033's config
    for section in ("data", "train", "evaluate", "metrics"):
        assert cfg[section] == ref[section], section
    own_model = {k: v for k, v in cfg["model"].items() if k not in ("num_v_tokens", "num_k_tokens")}
    assert own_model == {k: v for k, v in ref["model"].items() if k not in ("num_v_tokens", "num_k_tokens")}
    for k in ("seed", "eval_init_seeds", "tune_init_seeds", "episode_record_steps", "obs_history", "cost"):
        assert cfg["plan"][k] == ref["plan"][k], k
    assert cfg["plan"]["arms"]["default"] == ref["plan"]["arms"]["default"]
    assert cfg["train"]["epochs"] * cfg["train"]["max_train_batches"] == 20000
    for s in cfg["settings"]:
        c = M.setting_cfg(cfg, s)
        assert (c["model"]["num_v_tokens"], c["model"]["num_k_tokens"]) == tuple(cfg["settings"][s].values())
        assert c["output_dir"].endswith(f"outputs/{s}")
    sm = M.load(True)
    assert sm["seeds"] == [0, 1] and sm["name"].endswith("_smoke") and M.setting_cfg(sm, "v8k16")["name"].endswith("_smoke")
    return "values equal 033 except tokens; smoke block parses"


def t_units():
    M = run()
    cfg = M.load(False)
    u = M.unit_list(cfg)
    assert len(u) == 3 * 3 * 4 == 36 and len(set(u)) == 36
    assert all(x[2] == "train" for x in u[:9]) and u[0] == ("v16k8", 0, "train", "-")
    paths = {str(M.unit_path(cfg, x)) for x in u}
    assert len(paths) == 36
    p = M.unit_path(cfg, ("v16k8", 1, "plan", "eval/m0"))
    assert str(p).endswith("outputs/v16k8/s1/plan_eval_m0.json"), p
    assert str(M.unit_path(cfg, ("v16k8", 1, "train", "-"))).endswith("outputs/v16k8/s1/train.json")
    return "36 units; train first; paths outputs/<setting>/s<seed>/"


def t_reference_path():
    M = run()
    cfg = M.load(False)
    assert str(M.reference_path(cfg, 2)).endswith("experiments/033_s1_cartpole_upgrade1/outputs/s2/plan_eval_m0.json")
    sm = M.load(True)
    assert "outputs_smoke/s0/plan_eval_m0.json" in str(M.reference_path(sm, 0))
    return "033 outputs/s<seed>/plan_eval_m0.json (smoke: outputs_smoke)"


def node(ret, returns, cem=None, seed=99):
    return {"return": ret, "returns": returns, "init_seeds": list(range(1000, 1020)), "cem": cem or {"horizon": 10},
            "obs_history": 2, "record_steps": 250, "plan_seed": seed}


def mock(gains):
    """own[setting][seed] with the seed-mean return = reference mean + gain."""
    ref = {s: node(r, [r] * 20) for s, r in zip([0, 1, 2], [70.0, 40.0, 40.0])}
    own = {k: {s: node(ref[s]["return"] + g, [ref[s]["return"] + g] * 20) for s in ref} for k, g in gains.items()}
    sha = {k: {s: "abc" for s in ref} for k in gains}
    return own, sha, ref, {s: "abc" for s in ref}


def t_verdict():
    M = run()
    seeds = [0, 1, 2]
    rep = {"paired_bootstrap": {"n_resamples": 200, "seed": 0, "level": 0.95}}
    own, sha, ref, rsha = mock({"a": 19.9, "b": -5.0, "c": 3.0})
    v = M.judge(own, sha, ref, rsha, seeds, 20.0, rep, False)
    assert v["status"] == "criterion_not_met" and all(r["status"] == "not_improved" for r in v["per_setting"].values()), v
    own, sha, ref, rsha = mock({"a": 20.0, "b": -5.0})
    v = M.judge(own, sha, ref, rsha, seeds, 20.0, rep, False)
    assert v["status"] == "criterion_met" and v["per_setting"]["a"]["status"] == "improved"
    assert abs(v["per_setting"]["a"]["gain"] - 20.0) < 1e-9 and "paired_bootstrap" in v["per_setting"]["a"]
    assert v["per_setting"]["a"]["own_per_seed"]["0"] == 90.0
    v = M.judge(own, sha, ref, rsha, seeds, 20.0, rep, True)
    assert v["status"] == "not_evaluable" and v["reason"] == "smoke run"
    # missing seed for one setting, none improved -> not_evaluable; another improved -> met
    own, sha, ref, rsha = mock({"a": 1.0, "b": 25.0})
    del own["a"][2]
    v = M.judge(own, sha, ref, rsha, seeds, 20.0, rep, False)
    assert v["status"] == "criterion_met" and v["per_setting"]["a"]["status"] == "not_evaluable"
    own, sha, ref, rsha = mock({"a": 1.0, "b": 2.0})
    del own["a"][2]
    assert M.judge(own, sha, ref, rsha, seeds, 20.0, rep, False)["status"] == "not_evaluable"
    # protocol / dataset mismatch
    own, sha, ref, rsha = mock({"a": 50.0})
    own["a"][1]["plan_seed"] = 7
    v = M.judge(own, sha, ref, rsha, seeds, 20.0, rep, False)
    assert v["status"] == "not_evaluable" and "plan_seed" in v["per_setting"]["a"]["reason"]
    own, sha, ref, rsha = mock({"a": 50.0})
    sha["a"][0] = "zzz"
    assert M.judge(own, sha, ref, rsha, seeds, 20.0, rep, False)["status"] == "not_evaluable"
    own, sha, ref, rsha = mock({"a": 50.0})
    ref = {}
    assert M.judge(own, sha, ref, rsha, seeds, 20.0, rep, False)["status"] == "not_evaluable"
    return "boundary 19.9 / 20.0, smoke, missing, protocol, sha"


def t_collect_mock():
    """collect() on mock unit files + mock 033 files in a temp output directory."""
    M = run()
    cfg = M.load(True)  # smoke: seeds 0, 1
    with tempfile.TemporaryDirectory() as td:
        td = Path(td)
        # redirect the unit files and the reference into td
        cfg["output_dir"] = str(td / "out")
        cfg["reference"]["dir"] = str(td / "ref")
        orig_dep = __import__("lehami.dmc_runner", fromlist=["dep"]).dep
        import lehami.dmc_runner as dr
        dr.dep = lambda c, rel: Path(rel) if str(rel).startswith(str(td)) else orig_dep(c, rel)
        try:
            for s in cfg["seeds"]:
                d = td / "ref" / f"s{s}"
                d.mkdir(parents=True)
                n = node(50.0, [50.0] * 20)
                n.update(data={"dataset_sha256": "abc"}, smoke=False, label="m0", lambda_k=0.0, r=0.1, finished_at="t")
                (d / "plan_eval_m0.json").write_text(json.dumps(n))
                for setting in cfg["settings"]:
                    od = td / "out" / setting / f"s{s}"
                    od.mkdir(parents=True)
                    m = dict(n, **{"return": 80.0, "returns": [80.0] * 20})
                    (od / "plan_eval_m0.json").write_text(json.dumps(m))
                    (od / "train.json").write_text(json.dumps({"optimizer_steps": 20000, "train_seconds": 1.0}))
            body = M.collect(cfg, False, {})
            v = body["verdict"]["H044"]
            assert v["status"] == "criterion_met", v
            assert body["reference"]["return_per_seed"] == {"0": 50.0, "1": 50.0}
            assert body["reference"]["per_seed"]["0"]["sha256"] and body["reference_missing_seeds"] == []
            assert body["per_setting"]["v16k8"]["per_seed"]["0"]["train"]["optimizer_steps"] == 20000
            assert body["units"]["v16k8/s0/evaluate"]["status"] == "missing"
            # a smoke reference is refused for a full run
            (td / "ref" / "s0" / "plan_eval_m0.json").write_text(json.dumps(dict(node(50.0, [50.0] * 20), data={"dataset_sha256": "abc"}, smoke=True)))
            body = M.collect(cfg, False, {})
            assert body["verdict"]["H044"]["status"] == "not_evaluable" and body["reference_missing_seeds"] == [0, 1]
        finally:
            dr.dep = orig_dep
    return "collect + verdict from mock files; smoke reference refused"


def tiny_model(nv, nk):
    import torch
    import torch.nn as nn
    from lehami.dmc_runner import StubEncoder
    from lehami.models.lehami_world_model import LeHamiWorldModel

    enc = StubEncoder(32)  # (B, 3, 32, 32) -> (B, 4, 384)
    torch.manual_seed(0)
    return LeHamiWorldModel(enc_dim=enc.emb_dim, num_patches=enc.num_patches, action_dim=1, encoder=enc, rollout_horizon=4,
                            dim=16, num_heads=4, history=2, num_substeps=1, static_init_prob=0.5, action_injection="adaln_zero",
                            num_v_tokens=nv, num_k_tokens=nk, v_self_attention_layers=0, damping=False)


def t_asym_model():
    import numpy as np
    import torch
    from lehami.dmc_mpc import LeHamiAdapter

    dev = torch.device("cpu")
    costs = {}
    for nv, nk in [(8, 8), (16, 8), (8, 16), (16, 16)]:
        m = tiny_model(nv, nk)
        # U1 training step: loss finite, gradients finite and present for token extractor and predictor
        batch = torch.randn(2, 6, 3, 32, 32)
        act = torch.randn(2, 5, 1)
        loss = m.compute_loss({"obs": batch, "actions": act})
        loss = loss[0] if isinstance(loss, (tuple, list)) else loss
        loss = loss["loss"] if isinstance(loss, dict) else loss
        assert torch.isfinite(loss), (nv, nk)
        loss.backward()
        grads = [p.grad for p in m.parameters() if p.requires_grad]
        assert all(g is not None and torch.isfinite(g).all() for g in grads), (nv, nk)
        # adapter path: goal / context / cost (the DMC planner interface)
        ad = LeHamiAdapter(m, dev, 0.0)
        frames = np.random.RandomState(0).randint(0, 255, (2, 32, 32, 3)).astype(np.uint8)
        goal = ad.goal(frames[0])
        ctx = ad.context(frames)
        assert tuple(goal["z_v"].shape[-2:])[0] == nv and goal["z_k"].shape[-2] == nk, (goal["z_v"].shape, goal["z_k"].shape)
        c = ad.cost(ctx, goal, torch.zeros(7, 5, 1))
        assert c.shape == (7,) and torch.isfinite(c).all()
        assert ad.last_shapes["z_v"][-2] == nv and ad.last_shapes["z_k"][-2] == nk, ad.last_shapes
        ad_k = LeHamiAdapter(m, dev, 0.5)
        assert ad_k.cost(ctx, goal, torch.zeros(7, 5, 1)).shape == (7,)
        counts = ad.token_counts()
        assert (counts["n_v"], counts["n_k"]) == (nv, nk)
        # checkpoint round trip as dmc_runner.load_lehami (model_config -> constructor)
        cfgd = dict(m.config)
        m2 = type(m)(**cfgd, encoder=m.encoder) if "encoder" not in cfgd else None
        assert m2 is not None and (m2.config["num_v_tokens"], m2.config["num_k_tokens"]) == (nv, nk)
        m2.load_checkpoint_state(m.state_dict()) if hasattr(m2, "load_checkpoint_state") else None
        costs[(nv, nk)] = ad.last_shapes
    # cost scale: error c everywhere -> cost c^2 for every token count (per-stream mean, dmc_mpc.py:135-137)
    import types
    scale = {}
    for nv, nk in [(8, 8), (16, 8), (8, 16), (16, 16)]:
        m = tiny_model(nv, nk)
        ad = LeHamiAdapter(m, dev, 1.0)
        zk, zv = 7, 7

        class Fake:
            def rollout(self, z_k, z_v, a):
                s = a.shape[0]
                return torch.full((s, 3, nk, 16), 0.5), torch.full((s, 3, nv, 16), 0.5)
        ad.model = types.SimpleNamespace(rollout=Fake().rollout, config=m.config)
        goal = {"z_k": torch.zeros(1, nk, 16), "z_v": torch.zeros(1, nv, 16)}
        ctx = {"z_k": torch.zeros(1, nk, 16), "z_v": torch.zeros(1, nv, 16)}
        scale[(nv, nk)] = float(ad.cost(ctx, goal, torch.zeros(zk, 3, 1))[0])
    assert all(abs(v - 0.5) < 1e-6 for v in scale.values()), scale   # 0.25 (V) + 1.0 * 0.25 (K)
    return f"4 pairs forward / backward / rollout / adapter / round trip; cost at error 0.5 and lambda 1: {sorted(set(scale.values()))}"


def t_unapproved_gate():
    """Source-level: a full run / unit refuses while approved is false (config is true now, so check the code path)."""
    text = (HERE / "run.py").read_text()
    assert 'if not smoke and not cfg.get("approved")' in text
    return "approval gate present"


def main(argv=None):
    for name, fn in [("config equals 033 except tokens", t_config), ("unit list", t_units), ("033 reference path", t_reference_path),
                     ("verdict rule (mock numbers)", t_verdict), ("collect with mock files", t_collect_mock),
                     ("N_V != N_K through the DMC adapter", t_asym_model), ("approval gate", t_unapproved_gate)]:
        check(name, fn)
    print(f"selftest: {R}")
    return 1 if R["failed"] else 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
