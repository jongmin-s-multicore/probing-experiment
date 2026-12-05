"""CPU selftest shared by the DMControl experiments (029 / 030 / 033 / 034 / 038 / 039 / 040 / 041): no GPU, no real data,
no pod, no DINOv2 download. Needs torch + numpy + pyyaml (+ dm_control for the environment tests); the thread0 test
(DinoWmAdapter against ``VWorldModel.rollout``) is skipped when thread0's packages are not importable.

    python experiments/<folder>/run.py --selftest
"""
from __future__ import annotations

import json
import sys
import tempfile
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn as nn  # noqa: E402

RESULTS = {"passed": 0, "failed": 0, "skipped": 0}


class Skip(Exception):
    pass


def check(name, fn):
    try:
        out = fn()
    except Skip as s:
        RESULTS["skipped"] += 1
        print(f"SKIP {name}: {s}")
        return
    except Exception:  # noqa: BLE001
        RESULTS["failed"] += 1
        print(f"FAIL {name}")
        traceback.print_exc()
        return
    RESULTS["passed"] += 1
    print(f"PASS {name}" + (f": {out}" if out else ""))


# ------------------------------------------------------------------------------------------------ tests


def t_metrics():
    from lehami.dmc_mpc import aggregate, episode_metrics

    r = [0.0] * 800 + [0.9] * 200
    m = episode_metrics(r, 0.8, 200)
    assert abs(m["return"] - 180.0) < 1e-9 and m["reach"] == 1.0 and m["hold"] == 1.0, m
    r = [0.9] * 10 + [0.0] * 990
    m = episode_metrics(r, 0.8, 200)
    assert m["reach"] == 1.0 and m["hold"] == 0.0
    assert aggregate([{"return": 1, "reach": 1, "hold": 0}, {"return": 3, "reach": 0, "hold": 1}])["return"] == 2.0
    return "return / reach / hold"


class ToyAdapter:
    action_dim = 2

    def cost(self, ctx, goal, actions):
        return (actions - goal).pow(2).mean(dim=(1, 2))


def t_cem():
    from lehami.dmc_mpc import CemConfig, CemPlanner

    cem = CemConfig.from_dict({"horizon": 5, "n_taken_actions": 2, "num_samples": 200, "topk": 20, "opt_steps": 8})
    planner = CemPlanner(ToyAdapter(), cem, torch.device("cpu"))
    goal = torch.tensor([0.5, -0.25])
    g = torch.Generator().manual_seed(0)
    mu = planner.plan(None, goal, g)
    assert mu.shape == (5, 2) and float((mu - goal).abs().max()) < 0.1, mu
    mu2 = planner.plan(None, goal, torch.Generator().manual_seed(0))
    assert torch.equal(mu, mu2), "same seed, same plan"
    assert float(mu.abs().max()) <= 1.0
    return "finds the optimum, deterministic, clamped"


def t_verdict():
    from lehami import dmc_verdict as V

    assert V.label_for(0) == "m0" and V.label_for(0.3) == "m0.3" and V.label_for(3.0) == "m3"
    node = lambda ret, rs=None: {"return": ret, "returns": [ret] * 3, "init_seeds": [1, 2, 3], "cem": {"a": 1},
                                 "obs_history": 2, "record_steps": 250, "plan_seed": 99}
    own = {0: node(300.0), 1: node(320.0)}
    ref = {0: node(240.0), 1: node(250.0)}
    g = V.mean_gain(own, ref, "return", 50.0, {})
    assert g["passed"] and abs(g["gain"] - 65.0) < 1e-9
    assert not V.mean_gain(own, ref, "return", 66.0, {})["passed"]
    assert V.same_protocol(node(1), node(2)) == []
    assert V.same_protocol(node(1), dict(node(2), init_seeds=[9])) == ["evaluation init seeds differ"]
    summary = {"plan": {"default": {"dinowm": {"0": node(250.0)}}}, "random": dict(node(100.0))}
    gate = V.gate_dinowm_vs_random(summary, "default", "dinowm", [0], 100.0, smoke=False)
    assert gate["status"] == V.MET, gate
    assert V.gate_dinowm_vs_random(summary, "default", "dinowm", [0], 200.0, smoke=False)["status"] == V.NOT_MET
    assert V.gate_dinowm_vs_random(summary, "default", "dinowm", [0], 100.0, smoke=True)["status"] == V.NOT_EVALUABLE
    assert V.gate_dinowm_vs_random(summary, "default", "dinowm", [1], 100.0, smoke=False)["status"] == V.NOT_EVALUABLE
    assert V.seed_range_ratio([1, 3], [0, 4], 0.6)["status"] == V.MET
    return "mean_gain, gate, protocol, seed range"


def t_runner_logic():
    from lehami import dmc_runner as R

    assert R.parse_multiple("0") == 0 and R.parse_multiple("0.3r") == 0.3 and R.parse_multiple("r") == 1.0
    assert R.parse_multiple("3r") == 3.0 and R.parse_multiple("selected") is None
    cfg = {"seeds": [0, 1], "output_dir": "/nonexistent/o", "stages": [], "model": {},
           "data": {"from": "e/040/outputs/dataset", "manifest": "e/040/outputs/dataset/manifest.json",
                    "goal_image": "e/040/outputs/dataset/goal.png"},
           "plan": {"lambda_k": {"judged": [0, "r"], "search": [0, "0.3r", "r", "3r"]},
                    "arms": {"wallclock": {"time_reference": {"experiment": "029_x"}}}}}
    assert R.search_labels(cfg) == ["m0", "m0.3", "m1", "m3"] and R.selection_mode(cfg) == "pooled"
    units = R.all_units(cfg, list(R.STAGES))
    keys = [R.unit_key(u) for u in units]
    assert "plan/s0/ratio" in keys and "plan/s1/search/m3" in keys and "plan/random" in keys and "plan/s0/wallclock" in keys
    assert "plan/s0/eval/selected" in keys  # pooled selection: one extra arm at the selected multiple
    assert len(keys) == len(set(keys))
    smoke_cfg = dict(cfg, name="x_smoke")
    assert str(R.dep(smoke_cfg, "e/040/outputs/dataset")).endswith("e/040/outputs_smoke/dataset")
    assert str(R.dep(smoke_cfg, "e/040/outputs/results.json")).endswith("outputs_smoke/results_smoke.json")
    miss = R.missing_for(cfg, ("train", 0, "-"))
    assert any("manifest" in m for m in miss), miss
    dino = {"seeds": [0], "dinowm": {}, "output_dir": "/x", "plan": {"arms": {}}, "data": cfg["data"]}
    dkeys = [R.unit_key(u) for u in R.all_units(dino, list(R.STAGES))]
    assert "plan/s0/eval/dinowm" in dkeys and not any("ratio" in k or "search" in k for k in dkeys), dkeys
    return f"{len(keys)} LeHami units, {len(dkeys)} DINO-WM units"


def t_selection():
    from lehami import dmc_runner as R

    with tempfile.TemporaryDirectory() as tmp:
        cfg = {"seeds": [0, 1], "output_dir": tmp, "model": {}, "data": {"from": "a", "manifest": "b", "goal_image": "c"},
               "plan": {"tune_init_seeds": {"base": 2000, "n": 2},
                        "lambda_k": {"judged": [0, "r"], "search": [0, "0.3r", "r", "3r"]}}}
        assert R.write_selection(cfg) is not None  # search units missing
        table = {0: {"m0": 10, "m0.3": 30, "m1": 30, "m3": 5}, 1: {"m0": 10, "m0.3": 20, "m1": 50, "m3": 5}}
        for s, row in table.items():
            for l, v in row.items():
                f = R.unit_file(cfg, ("plan", s, f"search/{l}"))
                f.parent.mkdir(parents=True, exist_ok=True)
                f.write_text(json.dumps({"return": v}))
        assert R.write_selection(cfg) is None
        sel = json.loads((Path(tmp) / "selected_lambda.json").read_text())
        assert sel["selected_label"] == "m1" and sel["selected_multiple"] == 1.0, sel  # pooled mean 40 vs 25
        table[1]["m1"] = 20  # pooled: m0.3 = 25, m1 = 25 -> tie, the smaller multiple
        f = R.unit_file(cfg, ("plan", 1, "search/m1"))
        f.write_text(json.dumps({"return": 20}))
        R.write_selection(cfg)
        sel = json.loads((Path(tmp) / "selected_lambda.json").read_text())
        assert sel["selected_label"] == "m0.3", sel
    return "pooled selection, tie to the smaller multiple"


def t_frame_normalisation():
    from lehami.dmc_data import normalize_frames, to_uint8_frames

    x = np.random.RandomState(0).randint(0, 256, (3, 8, 8, 3)).astype(np.uint8)
    n = normalize_frames(x)
    assert n.shape == (3, 3, 8, 8) and float(n.min()) >= -1 and float(n.max()) <= 1
    assert np.array_equal(to_uint8_frames(n), x)
    try:
        from torchvision import transforms

        t = transforms.Compose([transforms.Resize(8), transforms.CenterCrop(8), transforms.Normalize((0.5,) * 3, (0.5,) * 3)])
        ref = torch.stack([t(torch.from_numpy(f).permute(2, 0, 1).float() / 255.0) for f in x])
        assert torch.allclose(ref, n, atol=1e-6)
        return "round trip exact; equals thread0's default_transform arithmetic"
    except ImportError:
        return "round trip exact (torchvision absent: transform comparison skipped)"


def t_stub_encoder_and_dmc_env():
    try:
        from lehami.dmc_env import DmcEnv, ensure_backend
    except ImportError as error:
        raise Skip(f"dm_control not importable ({error})")
    ensure_backend(None)
    env = DmcEnv("cartpole", "swingup", 4, 1000, 64, 0)
    env.reset(0)
    f0 = env.render()
    assert f0.shape == (64, 64, 3) and f0.dtype == np.uint8
    env.reset(0)
    s0 = env.get_state()
    obs, r, rl, rs, done = env.step(np.array([0.5]))
    assert len(rs) == 4
    env.set_state(*s0)
    obs2, r2, _, rs2, _ = env.step(np.array([0.5]))
    assert np.allclose(obs, obs2) and r == r2, "set_state / step is deterministic"
    return "render shape, action repeat 4, set_state determinism"


def t_dinowm_adapter_matches_wm_rollout():
    try:
        sys.path.insert(0, str(ROOT / "thread0"))
        from models.visual_world_model import VWorldModel
        from lehami.dinowm_vision import ZeroProprioEncoder
    except ImportError as error:
        raise Skip(f"thread0 packages not importable ({error})")
    from lehami.dmc_mpc import DinoWmAdapter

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

        def forward(self, x):
            return self.norm(self.conv(x).flatten(2).transpose(1, 2))

    class Pred(nn.Module):
        def __init__(self, d):
            super().__init__()
            self.lin = nn.Linear(d, d)

        def forward(self, x):  # (B, T, P, D) -> same shape; the latent of a frame depends on the whole window
            return self.lin(x + x.mean(dim=1, keepdim=True))

    torch.manual_seed(0)
    # image 28 -> resize 14 -> one patch per frame; action_dim 2 -> action embedding 10
    wm = VWorldModel(image_size=28, num_hist=2, num_pred=1, encoder=Enc(), proprio_encoder=ZeroProprioEncoder(1, 10),
                     action_encoder=nn.Linear(2, 10), decoder=None, predictor=Pred(8 + 20), proprio_dim=10, action_dim=10,
                     concat_dim=1, num_action_repeat=1, num_proprio_repeat=1, train_encoder=False, train_predictor=False,
                     train_decoder=False)
    wm.eval()
    mean, std = torch.zeros(2), torch.ones(2)
    adapter = DinoWmAdapter(wm, torch.device("cpu"), mean, std, transform=lambda x: (x - 0.5) / 0.5)
    frames = np.random.RandomState(1).randint(0, 256, (2, 28, 28, 3)).astype(np.uint8)
    prev = np.array([[0.2, -0.1]], dtype=np.float32)
    plans = torch.rand(5, 4, 2) * 2 - 1
    ctx = adapter.context(frames, prev)
    mine = adapter.rollout(ctx, plans)
    obs = adapter._obs(frames)
    obs = {k: v.expand(5, *v.shape[1:]) for k, v in obs.items()}
    act = torch.cat([torch.as_tensor(prev).expand(5, -1, -1), plans], dim=1)
    z_obses, _ = wm.rollout(obs, act)
    ref = z_obses["visual"][:, -1:]
    assert mine.shape == ref.shape and torch.allclose(mine, ref, atol=1e-5), float((mine - ref).abs().max())
    return f"matches VWorldModel.rollout (max abs diff {float((mine - ref).abs().max()):.2e})"


def main(argv=None) -> int:
    for name, fn in [("metrics", t_metrics), ("cem", t_cem), ("verdict rules", t_verdict), ("runner units / waiting", t_runner_logic),
                     ("lambda_K selection", t_selection), ("frame normalisation", t_frame_normalisation),
                     ("dm_control environment", t_stub_encoder_and_dmc_env),
                     ("DINO-WM adapter vs wm.rollout", t_dinowm_adapter_matches_wm_rollout)]:
        check(name, fn)
    print(f"selftest: {RESULTS}")
    return 1 if RESULTS["failed"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
