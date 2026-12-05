"""CPU selftest of experiment 027 (no GPU, no thread0, no decord, no real data).

The numbered blocks follow section 5 of notes/specs/exp027_lehami_proprio_rollout_spec.md:

1 the model with and without proprio; 2 ``PlanningAdapter`` with a fake encoder; 3 the cloth proprio (running sum of
the actions) and the cloth read-out feature; 4 the verdict rules ``gain_over_reference`` and ``paired_difference``;
5 config sections; 6 this folder's ``config.yaml`` against the configs of 024 and 026; 7 the planning runner on
``type: synthetic_proprio``; 8 the cloth runner on the fixture of 026's selftest; 9 ``run.py``.

Blocks 1, 2, 4, 5, the proprio part of 3 and the unit part of 7 are the checks of the step-1 script
(/tmp/exp027_step1_check_d.py), moved here. The cloth fixture functions are loaded from
experiments/026_lehami_cloth_size/selftest.py under another module name; that file is not modified. Everything is
written to temporary folders that are removed at the end.
Run: python experiments/027_lehami_proprio_rollout/run.py --selftest
"""
from __future__ import annotations

import ast
import importlib.util
import json
import shutil
import sys
import tempfile
import traceback
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
import torch.nn as nn
import yaml

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(REPO))

from lehami import benchmarks as bm  # noqa: E402
from lehami import cloth_data as cd  # noqa: E402
from lehami import cloth_experiment as ce  # noqa: E402
from lehami import cloth_probe as cp  # noqa: E402
from lehami import experiment as exp  # noqa: E402
from lehami import verdict as vd  # noqa: E402
from lehami.evaluate import load_model  # noqa: E402
from lehami.models.lehami_world_model import LeHamiWorldModel, TokenExtractor  # noqa: E402

PASS, FAIL = [], []
CFG027 = HERE / "config.yaml"
CFG024 = REPO / "experiments" / "024_lehami_pusht_rope" / "config.yaml"
CFG025 = REPO / "experiments" / "025_lehami_alpha_sweep" / "config.yaml"
CFG026 = REPO / "experiments" / "026_lehami_cloth_size" / "config.yaml"
SELFTEST026 = REPO / "experiments" / "026_lehami_cloth_size" / "selftest.py"
SECTIONS = ["pusht", "cloth", "pusht_noproprio", "pusht_h4", "cloth_noproprio", "cloth_h4"]
CHANGED = ["models/lehami_world_model.py", "benchmarks.py", "experiment.py", "evaluate.py", "alpha_sweep.py", "datasets.py",
           "cloth_data.py", "cloth_experiment.py", "verdict.py"]
_MODULES = {}


def check(name: str, ok, detail: str = "") -> None:
    (PASS if ok else FAIL).append(name)
    print(f"[{'PASS' if ok else 'FAIL'}] {name} {detail}", flush=True)


def raises(kind, fn) -> bool:
    try:
        fn()
    except kind:
        return True
    except (Exception, SystemExit) as error:  # noqa: BLE001
        print("   unexpected", repr(error))
        return False
    return False


def group(title: str, fn) -> None:
    """Runs one block of checks; an exception in it is one failed check and the other blocks still run."""
    print(f"\n== {title}", flush=True)
    try:
        fn()
    except (Exception, SystemExit) as error:  # noqa: BLE001
        traceback.print_exc()
        check(f"{title}: ran without an exception", False, repr(error))


def load_module(name: str, path: Path):
    """A Python file as a module under ``name`` (the folders of the experiments have modules of the same names)."""
    if name not in _MODULES:
        spec = importlib.util.spec_from_file_location(name, path)
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
        _MODULES[name] = module
    return _MODULES[name]


def selftest026():
    """026's selftest module (its fixture functions); the one check its fixture makes is counted here."""
    module = load_module("selftest026", SELFTEST026)
    module.check = check
    return module


def run_module():
    return load_module("run027", HERE / "run.py")


def read_json(path):
    return json.loads(Path(path).read_text())


def mean(values) -> float:
    return sum(float(v) for v in values) / len(values)


def stamps(paths):
    return {path: path.stat().st_mtime_ns for path in paths}


# ------------------------------------------------------------------------------------------------ 1 model

E, P, A, PD, B, T = 16, 9, 2, 4, 4, 6
KW = dict(dim=32, num_k_tokens=4, num_v_tokens=4, num_heads=4, history=2, rollout_horizon=4)


def test_model() -> None:
    torch.manual_seed(0)
    off = LeHamiWorldModel(E, P, A, **KW)
    torch.manual_seed(0)
    off_explicit = LeHamiWorldModel(E, P, A, proprio_dim=0, **KW)
    torch.manual_seed(0)
    on = LeHamiWorldModel(E, P, A, static_init_prob=0.5, proprio_dim=PD, **KW)
    obs, act, prop = torch.randn(B, T, P, E), torch.randn(B, T - 1, A), torch.randn(B, T, PD)

    keys = list(off.state_dict())
    check("off: no proprio key in the state_dict", not [k for k in keys if "prop" in k], str([k for k in keys if "prop" in k]))
    so, se = off.state_dict(), off_explicit.state_dict()
    check("off: default and explicit proprio_dim=0 give the same keys and initial tensors",
          list(so) == list(se) and all(torch.equal(so[k], se[k]) for k in so))
    new_keys = [k for k in on.state_dict() if k not in so]
    check("on: new keys are the proprio modules / buffers only, after the old ones in their module",
          all(k.startswith(("token_extractor.v_prop", "token_extractor.k_prop", "token_extractor.prop_diff_scale", "proprio_head"))
              for k in new_keys) and len(new_keys) == 14
          and list(on.state_dict())[-4:] == [f"proprio_head.{i}.{n}" for i in (0, 3) for n in ("weight", "bias")], str(new_keys))
    son = on.state_dict()
    check("on: the extractor's old parameters are initialised as in the off model (same seed)",
          all(torch.equal(son[k], so[k]) for k in so if k.startswith("token_extractor.")))
    check("config has proprio_dim", off.config["proprio_dim"] == 0 and on.config["proprio_dim"] == PD)

    off.eval()
    l1 = off.compute_loss({"obs": obs, "actions": act})
    l2 = off.compute_loss({"obs": obs, "actions": act, "proprio": prop})
    check("off: loss keys unchanged, proprio in the batch is ignored (equal losses)",
          list(l1) == ["loss", "loss_pred", "loss_pred_k", "loss_pred_v", "loss_nce", "loss_cross", "loss_orth"]
          and list(l1) == list(l2) and all(torch.equal(l1[k], l2[k]) for k in l1))
    check("off: extractor refuses a proprio (wiring error)", raises(ValueError, lambda: off.token_extractor(obs[:, :2], prop[:, :2])))
    check("off: visual_tokens is the identity, read_proprio refuses",
          off.visual_tokens(obs) is obs and raises(ValueError, lambda: off.read_proprio(torch.zeros(1, 5, 32))))
    out_off = off.rollout_with_targets(obs, act, 4, static_init=True, proprio=prop)
    check("off: rollout_with_targets keys unchanged",
          list(out_off) == ["z_k_init", "z_v_init", "z_k_pred", "z_v_pred", "z_k_tgt", "z_v_tgt"])

    on.train()
    losses = on.compute_loss({"obs": obs, "actions": act, "proprio": prop})
    check("on: loss_proprio present and finite, all losses finite",
          "loss_proprio" in losses and all(bool(torch.isfinite(v)) for v in losses.values()),
          str({k: float(v) for k, v in losses.items()}))
    base = sum(float(w) * float(losses[k]) for w, k in ((1.0, "loss_pred"), (1.0, "loss_nce"), (0.1, "loss_cross"), (0.01, "loss_orth")))
    check("on: loss = old terms + proprio_weight * loss_proprio", abs(float(losses["loss"]) - base - float(losses["loss_proprio"])) < 1e-4)
    losses["loss"].backward()
    check("on: gradients reach proprio_head, v_prop and k_prop",
          all(m[0].weight.grad is not None and float(m[0].weight.grad.abs().sum()) > 0
              for m in (on.proprio_head, on.token_extractor.v_prop, on.token_extractor.k_prop)))
    check("on: prop_diff_scale updated in training mode", bool(on.token_extractor.prop_diff_scale_ready))
    check("on: missing proprio is an error (compute_loss, encode_tokens, rollout_with_targets)",
          raises(ValueError, lambda: on.compute_loss({"obs": obs, "actions": act}))
          and raises(ValueError, lambda: on.encode_tokens(obs[:, :2]))
          and raises(ValueError, lambda: on.rollout_with_targets(obs, act, 2)))
    check("on: wrong proprio shape is an error", raises(ValueError, lambda: on.encode_tokens(obs[:, :2], prop[:, :2, :3]))
          and raises(ValueError, lambda: on.rollout_with_targets(obs, act, 2, proprio=prop[:, :-1])))

    on.eval()
    with torch.no_grad():
        z_k, z_v = on.encode_tokens(obs[:, :2], prop[:, :2])
        check("on: token shapes (B, N + 1, D)", tuple(z_k.shape) == (B, 5, 32) and tuple(z_v.shape) == (B, 5, 32))
        out = on.rollout_with_targets(obs, act, 4, static_init=False, proprio=prop)
        check("on: rollout shapes and proprio targets",
              tuple(out["z_k_pred"].shape) == (B, 4, 5, 32) and tuple(out["z_v_tgt"].shape) == (B, 4, 5, 32)
              and tuple(out["proprio_pred"].shape) == (B, 4, PD) and torch.equal(out["proprio_tgt"], prop[:, 2:6])
              and torch.equal(out["proprio_init"], prop[:, 1])
              and torch.equal(out["proprio_pred"], on.read_proprio(out["z_v_pred"])))
        check("on: visual_tokens drops the last token", tuple(on.visual_tokens(out["z_v_pred"]).shape) == (B, 4, 4, 32)
              and torch.equal(on.visual_tokens(z_v), z_v[:, :-1]))
        k1, v1 = on.encode_tokens(obs[:, :1], prop[:, :1])
        k2, v2 = on.encode_tokens(obs[:, :1], prop[:, :1] + 3.0)
        check("on: one frame -> Z_K (incl. its proprio token) independent of the proprio value", torch.equal(k1, k2))
        check("on: one frame -> Z_V proprio token follows the proprio, visual tokens do not",
              torch.equal(v1[:, :-1], v2[:, :-1]) and not torch.allclose(v1[:, -1], v2[:, -1]))
        static = on.rollout_with_targets(obs, act, 2, static_init=True, proprio=prop)
        check("on: static start uses the single-frame Z_K of frame T_in - 1",
              torch.allclose(static["z_k_init"], on.encode_tokens(obs[:, 1:2], prop[:, 1:2])[0], atol=1e-6))
        pa = prop[:, :2].clone()
        pb = pa.clone()
        pb[:, 0] += 5.0  # only the earlier frame
        ka, va = on.encode_tokens(obs[:, :2], pa)
        kb, vb = on.encode_tokens(obs[:, :2], pb)
        check("on: Z_V depends on the last frame's proprio only", torch.equal(va, vb))
        check("on: Z_K proprio token changes with the earlier frame's proprio, visual tokens do not",
              torch.equal(ka[:, :-1], kb[:, :-1]) and not torch.allclose(ka[:, -1], kb[:, -1]))
        kc, vc = on.encode_tokens(obs[:, :2], pa + 2.5)
        check("on: Z_K proprio token depends on the difference only (same constant added to both frames)",
              torch.allclose(ka[:, -1], kc[:, -1], atol=1e-4) and not torch.allclose(va[:, -1], vc[:, -1]))
        k_off, _ = off.encode_tokens(obs[:, :2])
        check("pair helper takes proprio",
              torch.equal(on.token_extractor.extract_from_pair(obs[:, 0], obs[:, 1], pa[:, 0], pa[:, 1])[0], ka)
              and torch.equal(off.token_extractor.extract_from_pair(obs[:, 0], obs[:, 1])[0], k_off))

    clone = LeHamiWorldModel(**on.config)
    clone.load_checkpoint_state(on.checkpoint_state())
    sc = clone.state_dict()
    check("checkpoint round trip (on)", all(torch.equal(sc[k], v) for k, v in on.state_dict().items()))
    old_config = {k: v for k, v in off.config.items() if k != "proprio_dim"}
    old = LeHamiWorldModel(**old_config)
    old.load_checkpoint_state(off.checkpoint_state())
    check("a model_config without proprio_dim (old checkpoint) builds a model without proprio", old.proprio_dim == 0)
    check("an on-state does not load into an off-model", raises(RuntimeError, lambda: old.load_checkpoint_state(on.checkpoint_state())))
    tmp = Path(tempfile.mkdtemp(prefix="sel027_ckpt_"))
    try:
        torch.save({"model_state": on.checkpoint_state(), "model_config": on.config}, tmp / "on.pt")
        loaded = load_model(tmp / "on.pt", torch.device("cpu"))[0]
        with torch.no_grad():
            first = on.rollout_with_targets(obs, act, 4, static_init=False, proprio=prop)
            second = loaded.rollout_with_targets(obs, act, 4, static_init=False, proprio=prop)
        check("checkpoint file written and read back with evaluate.load_model (on): proprio_dim kept, same rollout",
              loaded.proprio_dim == PD and list(first) == list(second)
              and all(torch.allclose(first[k], second[k], atol=1e-6) for k in first))
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    te = TokenExtractor(E, P, dim=32, num_k_tokens=4, num_v_tokens=4, max_history=4, proprio_dim=PD).eval()
    with torch.no_grad():
        k3, _ = te(obs[:, :3], prop[:, :3])
    check("extractor with max_history 4 and 3 frames (zero-padded differences)", tuple(k3.shape) == (B, 5, 32)
          and te.k_prop[0].in_features == 3 * PD)


# ------------------------------------------------------------------------------------------------ 2 planning adapter


class FakeEncoder(nn.Module):
    emb_dim, num_patches = E, P

    def __init__(self):
        super().__init__()
        self.conv = nn.Conv2d(3, E, 4, stride=4)

    def forward(self, x):
        return self.conv(x).flatten(2).transpose(1, 2)


def test_adapter() -> None:
    torch.manual_seed(1)
    model = LeHamiWorldModel(E, P, A, encoder=FakeEncoder(), proprio_dim=PD, **KW)
    adapter = bm.PlanningAdapter(model)
    n = 5
    vis = torch.randn(1, 1, 3, 12, 12).repeat(n, 1, 1, 1, 1)
    prop = torch.randn(1, 1, PD, dtype=torch.float64).repeat(n, 1, 1)
    act = torch.randn(n, 3, A)
    z = adapter.encode_obs({"visual": vis, "proprio": prop})
    check("adapter: encode_obs with float64 proprio, shapes (B, 1, N + 1, D), float32",
          tuple(z["visual"].shape) == (n, 1, 5, 32) and tuple(z["proprio"].shape) == (n, 1, 5, 32) and z["visual"].dtype == torch.float32)
    out, _ = adapter.rollout({"visual": vis, "proprio": prop}, act)
    check("adapter: rollout shapes (B, 1 + 3, N + 1, D)",
          tuple(out["visual"].shape) == (n, 4, 5, 32) and tuple(out["proprio"].shape) == (n, 4, 5, 32))
    with torch.no_grad():
        z_k, z_v = adapter._states(vis, prop.float())
        k_seq, v_seq = model.rollout(z_k[:, -1], z_v[:, -1], act)
    check("adapter: shared-start shortcut equals the full computation",
          torch.allclose(out["visual"][:, 1:], v_seq, atol=1e-5) and torch.allclose(out["proprio"][:, 1:], k_seq, atol=1e-5)
          and torch.allclose(out["visual"][:, :1], z_v, atol=1e-5))
    prop2 = prop.clone()
    prop2[1] += 1.0
    out2, _ = adapter.rollout({"visual": vis, "proprio": prop2}, act)
    check("adapter: proprio differing between samples -> no shortcut (sample 1 gets its own proprio token)",
          not torch.allclose(out2["visual"][1, 0, -1], out2["visual"][0, 0, -1])
          and torch.allclose(out2["visual"][1, 0, :-1], out2["visual"][0, 0, :-1], atol=1e-5)
          and torch.allclose(out2["visual"][0], out["visual"][0], atol=1e-5))
    check("adapter: missing proprio / wrong last dim is an error",
          raises(ValueError, lambda: adapter.rollout({"visual": vis}, act))
          and raises(ValueError, lambda: adapter.encode_obs({"visual": vis, "proprio": prop[..., :3]})))
    torch.manual_seed(1)
    plain = bm.PlanningAdapter(LeHamiWorldModel(E, P, A, encoder=FakeEncoder(), **KW))
    a, _ = plain.rollout({"visual": vis, "proprio": prop}, act)
    b, _ = plain.rollout({"visual": vis}, act)
    check("adapter: a model without proprio ignores obs['proprio'] (same result, N tokens)",
          tuple(a["visual"].shape) == (n, 4, 4, 32) and torch.equal(a["visual"], b["visual"]) and torch.equal(a["proprio"], b["proprio"]))


# ------------------------------------------------------------------------------------------------ 3 cloth proprio and feature


def cloth_metadata(root: Path, dim_scale: float):
    """cloth_sim-like metadata with the size keys of the real files; ``dim_scale`` changes only those keys."""
    data = yaml.safe_load(CFG026.read_text(encoding="utf-8"))["data"]
    rng = np.random.RandomState(0)
    for level in data["levels"]:
        for part, n in (("train", 40), ("test", 4)):
            if part == "train" and level not in data["train_levels"] + ["ind"]:
                continue
            folder = root / f"{level}_{part}"
            folder.mkdir(parents=True, exist_ok=True)
            meta = [{"video_path": f"episode_{i:05d}.mp4", "actions": torch.from_numpy(rng.normal(size=(64, 8)).astype(np.float32)),
                     "length": 65, "seed": i, "cloth_dimx": int(10 * dim_scale + i), "cloth_dimy": int(7 * dim_scale),
                     "x0": float(dim_scale), "n_attempts": 1} for i in range(n)]
            torch.save(meta, folder / "metadata.pt")
    return dict(data, root=str(root), probe_train_per_level=5, test_per_level=3, select=dict(data["select"], expected_per_level=19))


def test_cloth_proprio() -> None:
    tmp = Path(tempfile.mkdtemp(prefix="sel027_cloth_"))
    try:
        data = cloth_metadata(tmp / "a", 1.0)
        data_b = cloth_metadata(tmp / "b", 3.0)  # same actions, other cloth_dimx / cloth_dimy / x0
        dims = data["action_dims"]
        off = cd.Plan(data)
        on = cd.Plan(dict(data, proprio={"source": "cumulative_action"}))
        on_b = cd.Plan(dict(data_b, proprio={"source": "cumulative_action"}))
        check("cloth: without data.proprio nothing is computed", off.proprio_dim == 0 and off.proprio_mean is None
              and raises(ValueError, lambda: off.proprio_of("a060_train", 0)))
        check("cloth: actions and episode lists unchanged by data.proprio",
              torch.equal(off.actions_of("a060_train", 3), on.actions_of("a060_train", 3)) and off.train == on.train and off.val == on.val
              and torch.equal(off.action_mean, on.action_mean))

        def by_hand(entry):
            raw = entry["actions"][:, dims].float()
            p = torch.zeros(65, len(dims))
            for t in range(64):
                p[t + 1] = p[t] + raw[t]
            return p

        allp = torch.cat([by_hand(entry) for entry in on.meta["ind_train"]])
        mean_p, std_p = allp.mean(0), allp.std(0) + 1e-6
        check("cloth: proprio statistics = mean / std + 1e-6 over all frames of action_stats_split (hand computed)",
              on.proprio_dim == 6 and torch.allclose(on.proprio_mean, mean_p, atol=1e-4) and torch.allclose(on.proprio_std, std_p, atol=1e-4))
        p = by_hand(on.meta["a060_train"][3])
        got = on.proprio_of("a060_train", 3)
        check("cloth: proprio_of = normalised running sum of the raw actions, (65, 6), row 0 from zeros",
              tuple(got.shape) == (65, 6) and torch.allclose(got, (p - mean_p) / std_p, atol=1e-4)
              and torch.allclose(got[0], -mean_p / std_p, atol=1e-4))
        check("cloth: frame 0 is the same for every episode", torch.equal(on.proprio_of("a060_train", 0)[0], on.proprio_of("a160_train", 7)[0])
              and torch.equal(on.proprio_of("a026_test", 1)[0], got[0]))
        check("cloth: proprio does not depend on cloth_dimx / cloth_dimy / x0",
              on.meta["a060_train"][3]["cloth_dimx"] != on_b.meta["a060_train"][3]["cloth_dimx"]
              and torch.equal(on.proprio_of("a060_train", 3), on_b.proprio_of("a060_train", 3)) and torch.equal(on.proprio_mean, on_b.proprio_mean))
        check("cloth: unknown proprio source is an error", raises(ValueError, lambda: cd.Plan(dict(data, proprio={"source": "picker"}))))
        entries = cd.train_entries(on, "train")
        ds = cd.ClothClips(on, str(tmp / "nocache"), entries, 13, 5, with_proprio=True)
        ds.frames.read = lambda split, number, frames: np.zeros((len(frames), 8, 8, 3), np.uint8)
        item = ds[len(ds) - 1]
        e, s = ds.index[-1]
        idx = [s + 5 * j for j in range(13)]
        check("cloth: clip item has proprio at the frame indices of obs (13 frames, start 4)",
              s == 4 and len(ds) == len(entries) * 5 and list(item) == ["obs", "actions", "proprio"] and tuple(item["proprio"].shape) == (13, 6)
              and torch.equal(item["proprio"], on.proprio_of(*ds.entries[e])[idx]) and tuple(item["actions"].shape) == (12, 30))
        plain = cd.ClothClips(on, str(tmp / "nocache"), entries, 6, 5)
        plain.frames.read = ds.frames.read
        check("cloth: clip item without with_proprio is as before", list(plain[0]) == ["obs", "actions"] and len(plain) == len(entries) * 40)
        batch = cd.collate_clips([ds[0], ds[1]])
        torch.manual_seed(0)
        model = LeHamiWorldModel(E, P, 30, proprio_dim=6, **dict(KW, rollout_horizon=11))
        fake = {"obs": torch.randn(2, 13, P, E), "actions": batch["actions"], "proprio": batch["proprio"]}
        losses = model.compute_loss(fake)
        check("cloth: a 13-frame batch with the clip proprio trains a horizon-11 model (finite loss_proprio)",
              tuple(batch["proprio"].shape) == (2, 13, 6) and bool(torch.isfinite(losses["loss_proprio"])))
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def test_cloth_features() -> None:
    torch.manual_seed(0)
    kw = dict(dim=32, num_k_tokens=4, num_v_tokens=4, num_heads=4, history=2)
    encoder = ce.StubEncoder(16, 16)
    off = LeHamiWorldModel(encoder.emb_dim, encoder.num_patches, 30, encoder=encoder, **kw).eval()
    on = LeHamiWorldModel(encoder.emb_dim, encoder.num_patches, 30, encoder=ce.StubEncoder(16, 16), proprio_dim=6, **kw).eval()
    obs0, acts, prop0 = torch.randn(3, 1, 3, 16, 16), torch.randn(3, 12, 30), torch.randn(3, 1, 6)

    def by_hand(model, proprio, visual):
        with torch.no_grad():
            z_k, z_v = model.encode_tokens(obs0, proprio)
            rows = [torch.cat([visual(z_v).mean(1), visual(z_k).mean(1)], -1)]
            for t in range(acts.shape[1]):
                z_k, z_v = model.predict_step(z_k, z_v, acts[:, t])
                rows.append(torch.cat([visual(z_v).mean(1), visual(z_k).mean(1)], -1))
        return torch.stack(rows, 1)

    f_off = ce.lehami_features(off, obs0, acts)
    check("feature (no proprio): (B, 13, 2 dim), means over all tokens as in 026; a proprio that is passed in is ignored",
          tuple(f_off.shape) == (3, 13, 64) and torch.allclose(f_off, by_hand(off, None, lambda z: z), atol=1e-6)
          and torch.equal(f_off, ce.lehami_features(off, obs0, acts, prop0)))
    f_on = ce.lehami_features(on, obs0, acts, prop0)
    check("feature (proprio): still (B, 13, 2 dim), means over the visual tokens only (the last token of each stream left out)",
          tuple(f_on.shape) == (3, 13, 64) and torch.allclose(f_on, by_hand(on, prop0, lambda z: z[:, :-1]), atol=1e-6)
          and not torch.allclose(f_on, by_hand(on, prop0, lambda z: z), atol=1e-6))
    check("feature (proprio): step 0 does not depend on the proprio value; a missing proprio is an error",
          torch.allclose(f_on[:, 0], ce.lehami_features(on, obs0, acts, prop0 + 2.0)[:, 0], atol=1e-6)
          and raises(ValueError, lambda: ce.lehami_features(on, obs0, acts)))


# ------------------------------------------------------------------------------------------------ 4 verdict


def test_verdict() -> None:
    crit = {"metric": "success", "rule": "gain_over_reference", "margin": 0.10}
    proto = {"n_evals": 10, "seed": 99, "objective": {"alpha": 0, "mode": "last"}}

    def rate(k, n=10):
        return [1.0] * k + [0.0] * (n - k)

    def plan(k, n=10, sha="abc", pairs="reused", protocol=None):
        return {"plan": {"episodes": {"success": rate(k, n)}, "start": {"episodes": {"success": rate(0, n)}},
                         "protocol": proto if protocol is None else protocol, "pairs": pairs, "pairs_sha256": sha}}

    def reference(k=4, missing=(), protocol=None, extra=True):
        node = {"pairs_sha256": "abc", "missing": list(missing),
                "seeds": {str(s): {"episodes": {"success": rate(k)}, "start": {"episodes": {"success": rate(0)}},
                                   "protocol": proto if protocol is None else protocol, "pairs": "sampled"} for s in range(3)}}
        if extra:
            node["baseline"] = {"episodes": {"success": rate(9)}}
            node["untrained"] = {"episodes": {"success": rate(1)}}
        return {"dir": "x", "datasets": {"pusht": node}, "missing": list(missing)}

    def judge(per_seed, ref, smoke=False, criterion=crit):
        datasets = {"pusht": {"seeds": {str(s): v for s, v in per_seed.items()}}}
        return vd.judge({"pusht": criterion}, datasets, [0, 1, 2], smoke, reference=ref)["pusht"]

    good = {s: plan(6) for s in range(3)}
    j = judge(good, reference())
    check("gain_over_reference: 0.6 vs 0.4 for 3/3 -> criterion_met, entries complete",
          j["status"] == "criterion_met" and abs(j["seeds"]["1"]["gain"] - 0.2) < 1e-12 and j["seeds"]["1"]["passed"]
          and list(j["seeds"]["0"]) == ["value", "reference", "start", "gain", "passed"] and j["seeds"]["0"]["start"] == 0.0
          and j["num_pairs"] == 10 and abs(j["dino_wm"] - 0.9) < 1e-12 and abs(j["reference_untrained"] - 0.1) < 1e-12, str(j))
    one_bad = dict(good)
    one_bad[2] = plan(4)
    j = judge(one_bad, reference())
    check("gain_over_reference: one seed at gain 0 -> criterion_not_met",
          j["status"] == "criterion_not_met" and not j["seeds"]["2"]["passed"] and j["seeds"]["0"]["passed"])
    hundred = {"datasets": {"pusht": dict(reference()["datasets"]["pusht"], seeds={
        str(s): {"episodes": {"success": rate(41, 100)}, "protocol": proto} for s in range(3)})}}
    check("gain_over_reference: boundary 0.5 - 0.4 (exactly the margin 0.10) passes, 0.50 - 0.41 does not",
          judge({s: plan(5) for s in range(3)}, reference())["status"] == "criterion_met"
          and judge({s: plan(50, n=100) for s in range(3)}, hundred)["status"] == "criterion_not_met")
    j = judge(good, None)
    check("gain_over_reference: no reference -> not_evaluable with a reason",
          j["status"] == "not_evaluable" and "reference" in j["reason"] and j["seeds"] == {})
    j = judge(good, reference(missing=["/x/plan.json"]))
    check("gain_over_reference: missing reference files -> not_evaluable", j["status"] == "not_evaluable" and "/x/plan.json" in j["reason"])
    j = judge({0: plan(6), 1: plan(6)}, reference())
    check("gain_over_reference: a plan result missing -> not_evaluable", j["status"] == "not_evaluable" and "missing result" in j["reason"])
    j = judge({s: {"plan": {"error": "exit code 1"}} for s in range(3)}, reference())
    check("gain_over_reference: failed plan stage -> not_evaluable", j["status"] == "not_evaluable")
    j = judge({s: plan(6, n=9) for s in range(3)}, reference())
    check("gain_over_reference: different numbers of pairs -> not_evaluable",
          j["status"] == "not_evaluable" and "numbers of start/goal pairs" in j["reason"])
    j = judge({s: plan(6, sha="other") for s in range(3)}, reference())
    check("gain_over_reference: other pair file (sha) -> not_evaluable", j["status"] == "not_evaluable" and "pair file" in j["reason"])
    j = judge({s: plan(6, pairs="sampled") for s in range(3)}, reference())
    check("gain_over_reference: pairs sampled, not read -> not_evaluable", j["status"] == "not_evaluable" and "pair file" in j["reason"])
    other = {"n_evals": 10, "seed": 99, "objective": {"alpha": 1, "mode": "last"}}
    j = judge({s: plan(6, protocol=other) for s in range(3)}, reference())
    check("gain_over_reference: protocol differs -> not_evaluable, paths listed",
          j["status"] == "not_evaluable" and j["protocol_differences"] == {str(s): ["objective.alpha"] for s in range(3)},
          str(j.get("protocol_differences")))
    j = judge({s: plan(6, protocol=other) for s in range(3)}, reference(), criterion=dict(crit, protocol_may_differ=["objective.alpha"]))
    check("gain_over_reference: protocol_may_differ exempts the path", j["status"] == "criterion_met" and "protocol_differences" not in j)
    j = judge({s: plan(6, protocol=dict(proto, extra=1)) for s in range(3)}, reference(), criterion=dict(crit, protocol_may_differ=["objective"]))
    check("gain_over_reference: a key on one side only is a difference",
          j["status"] == "not_evaluable" and j["protocol_differences"]["0"] == ["extra"])
    j = judge(good, reference(), smoke=True)
    check("gain_over_reference: smoke -> not_evaluable (smoke run) with the numbers",
          j["status"] == "not_evaluable" and j["reason"] == "smoke run" and abs(j["seeds"]["0"]["gain"] - 0.2) < 1e-12)
    j = judge(good, reference(extra=False))
    check("gain_over_reference: no baseline / untrained in the reference -> keys absent",
          j["status"] == "criterion_met" and "dino_wm" not in j and "reference_untrained" not in j)

    def cell(v, perm=0.0):
        return {"r2_unseen": v, "perm_r2_unseen": perm}

    def probe(models):
        return {"probe": {m: {"steps": {"0": cell(0.8), "12": cell(v)}} for m, v in models.items()}}

    c26 = {"rule": "paired_difference", "metric": "r2_unseen", "step": 12, "margin": 0.10,
           "precondition": {"step": 0, "margin": 0.10, "control_metric": "perm_r2_unseen"}}
    res = {"seeds": {str(s): probe({"lehami": 0.7, "dinowm": 0.55, "lehami_026": 0.4}) for s in range(3)}}
    j = vd.judge({"cloth_size": c26}, {"cloth_size": res}, [0, 1, 2], False)["cloth_size"]
    check("paired_difference default: same keys as before (lehami, dinowm, difference, passed; no 'models')",
          j["status"] == "criterion_met" and list(j["seeds"]["0"]) == ["lehami", "dinowm", "difference", "passed"]
          and list(j) == ["metric", "rule", "step", "margin", "status", "seeds", "precondition"]
          and list(j["precondition"]["seeds"]["0"]) == ["lehami", "dinowm"] and abs(j["seeds"]["0"]["difference"] - 0.15) < 1e-12, str(list(j)))
    j = vd.judge({"cloth_size": dict(c26, models=["lehami", "lehami_026"])}, {"cloth_size": res}, [0, 1, 2], False)["cloth_size"]
    check("paired_difference with models [lehami, lehami_026]: difference of these two, keyed by name",
          j["status"] == "criterion_met" and list(j["seeds"]["0"]) == ["lehami", "lehami_026", "difference", "passed"]
          and abs(j["seeds"]["0"]["difference"] - 0.3) < 1e-12 and j["models"] == ["lehami", "lehami_026"]
          and list(j["precondition"]["seeds"]["0"]) == ["lehami", "lehami_026"])
    j = vd.judge({"cloth_size": dict(c26, models=["lehami", "absent"])}, {"cloth_size": res}, [0, 1, 2], False)["cloth_size"]
    check("paired_difference: a model without a probe result -> not_evaluable", j["status"] == "not_evaluable")
    check("old rule 'gain' still dispatched to judge_benchmark, 4-argument call works",
          vd.judge({"x": {"metric": "success", "rule": "gain", "margin": 0.1}}, {}, [0], False)["x"]["status"] == "not_evaluable")


# ------------------------------------------------------------------------------------------------ 5 config sections


def old_load_config(path, smoke):
    """``experiment.load_config`` as it was before experiment 027 (commit c0847a1)."""
    cfg = yaml.safe_load(Path(path).read_text())
    overrides = cfg.pop("smoke", None) or {}
    if smoke:
        cfg = bm.deep_merge(cfg, overrides)
        cfg["name"] += "_smoke"
        cfg["output_dir"] += "_smoke"
    else:
        overrides = {}
    cfg["seeds"] = list(cfg.get("seeds") or [cfg["seed"]])
    cfg["output_dir"] = str(exp.REPO_ROOT / cfg["output_dir"])
    cfg["thread0_dir"] = str(exp.REPO_ROOT / cfg.get("thread0_dir", "thread0"))
    return cfg, overrides


def test_sections() -> None:
    loaded = {}
    for name in SECTIONS:
        for smoke in (False, True):
            cfg, overrides = exp.load_config(CFG027, smoke, name)
            loaded[(name, smoke)] = cfg
            ok = (cfg["section"] == name and cfg["approved"] is False and cfg["seeds"] == ([0, 1] if smoke else [0, 1, 2])
                  and cfg["name"].endswith("_smoke") == smoke and cfg["output_dir"].endswith("_smoke") == smoke
                  and "benchmarks" not in cfg and "smoke" not in cfg and bool(overrides) == smoke
                  and cfg["output_dir"].startswith(str(exp.REPO_ROOT)))
            check(f"027 config: section {name} smoke={smoke} loads", ok, f"({cfg['name']}, {cfg['output_dir']})")
    names = [loaded[(n, False)]["name"] for n in SECTIONS] + [loaded[(n, False)]["output_dir"] for n in SECTIONS]
    check("027 config: every section has its own name and output_dir", len(set(names)) == 2 * len(SECTIONS))
    pusht, nop, h4 = loaded[("pusht", False)], loaded[("pusht_noproprio", False)], loaded[("pusht_h4", False)]
    skip = ("name", "output_dir", "section", "base", "model")
    check("base merge is deep (pusht_noproprio): only model.proprio differs from pusht, the rest of model is kept",
          nop["model"] == dict(pusht["model"], proprio=False) and pusht["model"]["proprio"] is True and nop["model"]["dim"] == 128
          and {k: v for k, v in nop.items() if k not in skip} == {k: v for k, v in pusht.items() if k not in skip}
          and nop["base"] == "pusht" and "base" not in pusht)
    check("base merge is deep (pusht_h4): only train.rollout_horizon differs",
          h4["train"] == dict(pusht["train"], rollout_horizon=4) and pusht["train"]["rollout_horizon"] == 6 and h4["model"] == pusht["model"]
          and h4["datasets"] == pusht["datasets"] and h4["reference"] == pusht["reference"] and h4["criteria"] == pusht["criteria"])
    cloth, cnop, ch4 = loaded[("cloth", False)], loaded[("cloth_noproprio", False)], loaded[("cloth_h4", False)]
    check("base merge is deep (cloth_noproprio / cloth_h4)",
          cnop["model"] == dict(cloth["model"], proprio=False) and cnop["data"] == cloth["data"] and cnop["probe"] == cloth["probe"]
          and ch4["train"] == dict(cloth["train"], rollout_horizon=4, steps_per_epoch=4125, val_start_stride=8)
          and ch4["train"]["total_steps"] == 61875 and cloth["train"]["rollout_horizon"] == 11 and ch4["reference"] == cloth["reference"])
    check("section wins over the top level, top level kept (runner, model common block, drive)",
          pusht["runner"] == "planning" and cloth["runner"] == "cloth" and pusht["model"]["loss_kwargs"] == {"proprio_weight": 1.0}
          and pusht["drive"]["remote"] == "gdrive_rw:exp027_work" and pusht["thread0_dir"] == str(exp.REPO_ROOT / "thread0"))
    sm = loaded[("pusht_noproprio", True)]
    check("smoke of a derived section: base's smoke block applied (reference dir, pair file, train sizes), deep",
          sm["reference"] == {"dir": "experiments/024_lehami_pusht_rope/outputs_smoke", "datasets": {"pusht": "pusht"}}
          and sm["datasets"]["pusht"]["plan"]["pairs_file"].endswith("outputs_smoke/pusht/plan_pairs.pkl")
          and sm["datasets"]["pusht"]["plan"]["overrides"]["n_evals"] == 2 and sm["datasets"]["pusht"]["plan"]["overrides"]["seed"] == 99
          and sm["train"]["epochs"] == 1 and sm["train"]["rollout_horizon"] == 6 and sm["model"]["proprio"] is False)
    csm = loaded[("cloth_h4", True)]
    check("smoke of cloth_h4: smoke train sizes win, rollout_horizon 4 kept",
          csm["train"]["total_steps"] == 40 and csm["train"]["steps_per_epoch"] == 20 and csm["train"]["rollout_horizon"] == 4
          and csm["reference"]["dir"].endswith("outputs_smoke") and csm["reference"]["models"] == {"lehami_026": "lehami", "dinowm": "dinowm"})
    check("benchmarks without --section is an error", raises(ValueError, lambda: exp.load_config(CFG027, False)))
    check("unknown section is an error", raises(KeyError, lambda: exp.load_config(CFG027, False, "nope")))
    tmp = Path(tempfile.mkdtemp(prefix="sel027_cfg_"))
    try:
        loop = tmp / "loop.yaml"
        loop.write_text(yaml.safe_dump({"name": "x", "seeds": [0], "output_dir": "o",
                                        "benchmarks": {"a": {"base": "b"}, "b": {"base": "a"}}}))
        check("circular base is an error", raises(ValueError, lambda: exp.load_config(loop, False, "a")))
        chain = tmp / "chain.yaml"
        chain.write_text(yaml.safe_dump({"name": "x", "seeds": [0], "output_dir": "o", "k": {"p": 1, "q": 1},
                                         "benchmarks": {"a": {"k": {"q": 2, "r": 2}}, "b": {"base": "a", "k": {"r": 3}},
                                                        "c": {"base": "b", "k": {"s": 4}}}}))
        check("base chain of two steps: later sections win, key by key (the section over its base over the top level)",
              exp.load_config(chain, False, "c")[0]["k"] == {"p": 1, "q": 2, "r": 3, "s": 4})
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    for path in (CFG024, CFG025, CFG026, REPO / "lehami" / "configs" / "synthetic.yaml"):
        if not path.is_file():
            check(f"{path.parent.name}/{path.name}: present", False)
            continue
        same = all(exp.load_config(path, smoke) == old_load_config(path, smoke) for smoke in (False, True))
        check(f"{path.parent.name}/{path.name}: load_config (2 arguments) gives the same dicts as before", same)
        check(f"{path.parent.name}/{path.name}: --section on a config without benchmarks is an error",
              raises(ValueError, lambda p=path: exp.load_config(p, False, "pusht")))
    check("a config without 'reference' has no reference", exp.load_reference(exp.load_config(CFG024, False)[0]) is None)
    ref = exp.load_reference(dict(loaded[("pusht", False)]))
    check("load_reference does not raise on absent files and lists them (or finds them all)",
          isinstance(ref["missing"], list) and set(ref["datasets"]) == {"pusht"}
          and (bool(ref["missing"]) or len(ref["datasets"]["pusht"]["seeds"]) == 3), f"({len(ref['missing'])} missing)")


# ------------------------------------------------------------------------------------------------ 6 config.yaml against 024 / 026


def test_real_config() -> None:
    diff = vd.protocol_differences  # dotted key paths at which two nested dicts differ
    raw = yaml.safe_load(CFG027.read_text(encoding="utf-8"))
    out24 = yaml.safe_load(CFG024.read_text(encoding="utf-8"))["output_dir"]
    out26 = yaml.safe_load(CFG026.read_text(encoding="utf-8"))["output_dir"]

    def load(name, smoke=False):
        return exp.load_config(CFG027, smoke, name)

    check("config: approved is false, seeds [0, 1, 2], run_order [pusht, cloth], upload target",
          raw["approved"] is False and raw["seeds"] == [0, 1, 2] and raw["run_order"] == ["pusht", "cloth"]
          and list(raw["benchmarks"]) == SECTIONS and raw["drive"]["remote"] == "gdrive_rw:exp027_work")
    runners = {name: exp.select_section(raw, name).get("runner") for name in raw["benchmarks"]}
    check("config: every section has a runner that run.py knows (planning for pusht*, cloth for cloth*)",
          all(runner == ("planning" if name.startswith("pusht") else "cloth") for name, runner in runners.items())
          and set(runners.values()) == set(run_module().RUNNERS), str(runners))

    pusht, _ = load("pusht")
    c24, _ = exp.load_config(CFG024, False)
    found = diff(pusht["datasets"]["pusht"], c24["datasets"]["pusht"])
    check("pusht: datasets.pusht differs from 024's PushT block in baseline, evaluate and plan.pairs_file only",
          found == ["baseline", "evaluate", "plan.pairs_file"] and list(pusht["datasets"]) == ["pusht"], str(found))
    s27, s24 = exp.settings_for(pusht, "pusht", {}), exp.settings_for(c24, "pusht", {})
    check("pusht: effective settings against 024: evaluate equal, train differs in rollout_horizon (6 vs 4), model in proprio and loss_kwargs",
          s27["evaluate"] == s24["evaluate"] and diff(s27["train"], s24["train"]) == ["rollout_horizon"]
          and (s27["train"]["rollout_horizon"], s24["train"]["rollout_horizon"]) == (6, 4)
          and diff(s27["model"], s24["model"]) == ["loss_kwargs", "proprio"] and s27["model"]["proprio"] is True
          and s27["model"]["loss_kwargs"] == {"proprio_weight": 1.0},
          str((diff(s27["train"], s24["train"]), diff(s27["model"], s24["model"]), diff(s27["evaluate"], s24["evaluate"]))))
    check("pusht: stages train / evaluate / plan, rule gain_over_reference with margin 0.10 on 'success'",
          pusht["stages"] == ["train", "evaluate", "plan"]
          and pusht["criteria"] == {"pusht": {"metric": "success", "rule": "gain_over_reference", "margin": 0.10}})
    check("pusht: the reference and the pair file are in 024's output directory",
          pusht["reference"] == {"dir": out24, "datasets": {"pusht": "pusht"}}
          and pusht["datasets"]["pusht"]["plan"]["pairs_file"] == out24 + "/pusht/plan_pairs.pkl")
    shortest = 9  # the shortest PushT episode has 49 frames = 9 frames at frameskip 5 (config.yaml of 024 and 027)
    fits = {}
    for name in ("pusht", "pusht_noproprio", "pusht_h4"):
        cfg = load(name)[0]
        settings = exp.settings_for(cfg, "pusht", {})
        history = settings["model"]["history"]
        fits[name] = (history + settings["train"]["rollout_horizon"], history + max(settings["evaluate"]["horizons"]))
    check("pusht: the training and evaluation windows fit the shortest episode (history + horizon <= 9 frames)",
          fits == {"pusht": (8, 8), "pusht_noproprio": (8, 8), "pusht_h4": (6, 8)} and all(max(v) <= shortest for v in fits.values())
          and pusht["datasets"]["pusht"]["frameskip"] == 5, str(fits))
    p_sm, ov27 = load("pusht", True)
    c24_sm, ov24 = exp.load_config(CFG024, True)
    ss27, ss24 = exp.settings_for(p_sm, "pusht", ov27), exp.settings_for(c24_sm, "pusht", ov24)
    found = diff(p_sm["datasets"]["pusht"], c24_sm["datasets"]["pusht"])
    check("pusht smoke: 024's smoke sizes (seeds, PushT block, train and evaluate sizes) and 024's smoke outputs as reference",
          p_sm["seeds"] == c24_sm["seeds"] == [0, 1] and found == ["baseline", "evaluate", "plan.pairs_file"]
          and diff(ss27["train"], ss24["train"]) == ["rollout_horizon"] and ss27["evaluate"] == ss24["evaluate"]
          and p_sm["reference"] == {"dir": out24 + "_smoke", "datasets": {"pusht": "pusht"}}
          and p_sm["datasets"]["pusht"]["plan"]["pairs_file"] == out24 + "_smoke/pusht/plan_pairs.pkl", str(found))

    cloth, _ = load("cloth")
    cloth_h4, _ = load("cloth_h4")
    c26, _ = exp.load_config(CFG026, False)
    found = {key: diff(cloth[key], c26[key]) for key in ("data", "probe", "model", "train", "rollout", "encoder")}
    check("cloth: data differs from 026 in proprio only, probe in models only, model in proprio and loss_kwargs; rollout and encoder equal",
          found["data"] == ["proprio"] and cloth["data"]["proprio"] == {"source": "cumulative_action"}
          and found["probe"] == ["models"] and cloth["probe"]["models"] == ["lehami"]
          and found["model"] == ["loss_kwargs", "proprio"] and found["rollout"] == [] and found["encoder"] == [], str(found))
    check("cloth: train differs from 026 in rollout_horizon (11), steps_per_epoch (625) and val_start_stride (1); cloth_h4's train equals 026's",
          found["train"] == ["rollout_horizon", "steps_per_epoch", "val_start_stride"]
          and (cloth["train"]["rollout_horizon"], cloth["train"]["steps_per_epoch"], cloth["train"]["val_start_stride"]) == (11, 625, 1)
          and cloth_h4["train"] == c26["train"], str(found["train"]))
    check("cloth: stages without the DINO-WM extraction; criterion as 026 plus models [lehami, lehami_026]; reference in 026's output directory",
          cloth["stages"] == ["train", "extract_lehami", "probe"] and "dinowm" not in cloth and list(cloth["criteria"]) == [ce.DATASET]
          and diff(cloth["criteria"][ce.DATASET], c26["criteria"][ce.DATASET]) == ["models"]
          and cloth["criteria"][ce.DATASET]["models"] == ["lehami", "lehami_026"] and cloth["criteria"][ce.DATASET]["margin"] == 0.10
          and cloth["reference"] == {"dir": out26, "models": {"lehami_026": "lehami", "dinowm": "dinowm"}})
    check("cloth: probe settings equal 002's config (as 026's --check requires)", cp.check_against_002(cloth["probe"], cloth["data"]) == [],
          str(cp.check_against_002(cloth["probe"], cloth["data"])))

    def batches_per_pass(cfg, episodes_per_level):
        train = cfg["train"]
        window = cfg["model"]["history"] + train["rollout_horizon"]
        offsets = cd.N_ACTIONS - cfg["data"]["frameskip"] * (window - 1) + 1
        return episodes_per_level * len(cfg["data"]["train_levels"]) * offsets // train["batch_size"]

    lengths = {name: ce.total_steps_and_epochs(load(name)[0]["train"]) for name in ("cloth", "cloth_noproprio", "cloth_h4")}
    c_sm, _ = load("cloth", True)
    h4_sm, _ = load("cloth_h4", True)
    check("cloth: total_steps is a multiple of steps_per_epoch (61,875 = 99 x 625; cloth_h4 15 x 4,125; smoke 2 x 20)",
          lengths == {"cloth": (61875, 625, 99), "cloth_noproprio": (61875, 625, 99), "cloth_h4": (61875, 4125, 15)}
          and ce.total_steps_and_epochs(c_sm["train"]) == (40, 20, 2) and ce.total_steps_and_epochs(h4_sm["train"]) == (40, 20, 2), str(lengths))
    per_level = cloth["data"]["select"]["expected_per_level"]
    limit = c_sm["data"]["limit"]["train_per_level"]
    passes = {"cloth": batches_per_pass(cloth, per_level), "cloth_h4": batches_per_pass(cloth_h4, per_level),
              "cloth smoke": batches_per_pass(c_sm, limit), "cloth_h4 smoke": batches_per_pass(h4_sm, limit)}
    check("cloth: the 13-frame window fits an episode ((history + 11 - 1) * 5 <= 64) and one pass over the clips has at least steps_per_epoch batches",
          (cloth["model"]["history"] + cloth["train"]["rollout_horizon"] - 1) * cloth["data"]["frameskip"] == 60 <= cd.N_ACTIONS
          and passes["cloth"] == 791 >= cloth["train"]["steps_per_epoch"] and passes["cloth_h4"] >= cloth_h4["train"]["steps_per_epoch"]
          and passes["cloth smoke"] >= c_sm["train"]["steps_per_epoch"] and passes["cloth_h4 smoke"] >= h4_sm["train"]["steps_per_epoch"],
          str(passes))
    c26_sm, _ = exp.load_config(CFG026, True)
    check("cloth smoke: 026's smoke sizes (seeds, data limits, probe seeds: the same probe rows) and 026's smoke outputs as reference",
          c_sm["seeds"] == c26_sm["seeds"] == [0, 1] and diff(c_sm["data"], c26_sm["data"]) == ["proprio"]
          and c_sm["data"]["limit"] == c26_sm["data"]["limit"] and c_sm["probe"]["seeds"] == c26_sm["probe"]["seeds"]
          and diff(c_sm["train"], c26_sm["train"]) == ["rollout_horizon", "val_start_stride"]
          and c_sm["reference"] == {"dir": out26 + "_smoke", "models": {"lehami_026": "lehami", "dinowm": "dinowm"}},
          str((diff(c_sm["data"], c26_sm["data"]), diff(c_sm["train"], c26_sm["train"]))))


# ------------------------------------------------------------------------------------------------ 7 synthetic_proprio (unit part)


def test_synthetic_proprio() -> None:
    tmp = Path(tempfile.mkdtemp(prefix="sel027_bench_"))
    try:
        spec = {"type": "synthetic_proprio", "num_trajectories": {"train": 32, "val": 16, "test": 16}, "dataset": {"num_entities": 3},
                "plan": {"overrides": {"seed": 99, "n_evals": 6}}}
        bench = bm.make_benchmark(spec, 0, "thread0")
        train, _ = bench.train_loaders(5, 8, 0)
        batch = next(iter(train))
        check("synthetic_proprio: batches carry proprio (B, T, 4) = [pos | vel] of disc 0",
              tuple(batch["proprio"].shape) == (8, 5, 4)
              and torch.equal(batch["proprio"], torch.cat([batch["pos"][:, :, 0], batch["vel"][:, :, 0]], -1)))
        model = bench.build_model({"dim": 32, "num_k_tokens": 4, "num_v_tokens": 4, "rollout_horizon": 3, "proprio": True})
        plain = bench.build_model({"dim": 32, "num_k_tokens": 4, "num_v_tokens": 4, "rollout_horizon": 3})
        check("synthetic_proprio: build_model turns the proprio switch into proprio_dim", model.proprio_dim == 4 and plain.proprio_dim == 0
              and bool(torch.isfinite(model.compute_loss(batch)["loss_proprio"])) and "loss_proprio" not in plain.compute_loss(batch))
        synthetic = bm.make_benchmark(dict(spec, type="synthetic"), 0, "thread0")
        check("synthetic: proprio true is refused, false / absent is accepted",
              raises(ValueError, lambda: synthetic.build_model({"dim": 32, "proprio": True}))
              and synthetic.build_model({"dim": 32, "proprio": False}).proprio_dim == 0 and synthetic.build_model({"dim": 32}).proprio_dim == 0)
        first = bench.plan(model, tmp / "p1", torch.device("cpu"), tmp / "pairs.pkl")
        second = bench.plan(model, tmp / "p2", torch.device("cpu"), tmp / "pairs.pkl")
        check("synthetic_proprio: stub plan samples the pair file once, then reads it; result keys",
              first["pairs"] == "sampled" and second["pairs"] == "reused"
              and first["pairs_sha256"] == second["pairs_sha256"] == bm.file_sha256(tmp / "pairs.pkl")
              and all(k in first for k in ("episodes", "start", "protocol", "pairs", "pairs_sha256")) and len(first["episodes"]["success"]) == 6)
        fixed = bm.make_benchmark(dict(spec, plan=dict(spec["plan"], pairs_file=str(tmp / "absent.pkl"))), 0, "thread0")
        check("synthetic_proprio: plan.pairs_file missing -> check problem and FileNotFoundError, never sampled",
              len(fixed.check(["plan"])) == 1 and fixed.check(["train"]) == []
              and raises(FileNotFoundError, lambda: fixed.plan(model, tmp / "p3", torch.device("cpu"), tmp / "other.pkl"))
              and not (tmp / "absent.pkl").exists() and not (tmp / "other.pkl").exists())
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


# ------------------------------------------------------------------------------------------------ the runner fixture


def write_config(root: Path, file_name: str, cfg: dict) -> Path:
    path = root / file_name
    path.write_text(yaml.safe_dump(cfg, sort_keys=False))
    return path


def fixture_dict(root: Path, base26: dict) -> dict:
    """A config shaped like this experiment's: a common model with proprio, ``run_order`` and three sections.

    ``ref``    planning runner, no proprio, rollout horizon 2: stands for experiment 024 (output ``<root>/ref``)
    ``pusht``  planning runner, ``base: ref`` plus proprio, horizon 3, the pair file and results of ``ref`` as reference
    ``cloth``  cloth runner, the settings of the 026-style fixture config ``base26`` (whose run in ``<root>/out`` is
               the reference) plus proprio, horizon 11 and ``probe.models: [lehami]``
    """
    stub_plan = {"overrides": {"seed": 99, "n_evals": 10}, "lehami_overrides": {"objective": {"alpha": 0}}, "success_rate": 0.3}
    return {
        "name": "fake027", "seeds": [0, 1], "approved": True, "device": "cpu", "drive": {"remote": None},
        "run_order": ["pusht", "cloth"],
        "model": dict(base26["model"], proprio=True, loss_kwargs={"proprio_weight": 1.0}),
        "benchmarks": {
            "ref": {
                "runner": "planning", "name": "fake027_ref", "output_dir": str(root / "ref"),
                "stages": ["train", "evaluate", "plan"], "model": {"proprio": False},
                "train": {"epochs": 1, "batch_size": 16, "rollout_horizon": 2, "lr": 3e-4, "weight_decay": 0.01, "amp": False,
                          "num_workers": 0},
                "evaluate": {"horizons": [1, 2], "batch_size": 16},
                "datasets": {"pusht": {"type": "synthetic_proprio", "num_trajectories": {"train": 64, "val": 32, "test": 32},
                                       "dataset": {"num_entities": 3}, "plan": stub_plan}},
            },
            "pusht": {
                "base": "ref", "name": "fake027_pusht", "output_dir": str(root / "pusht"), "model": {"proprio": True},
                "train": {"rollout_horizon": 3}, "evaluate": {"horizons": [1, 2, 3]},
                "criteria": {"pusht": {"metric": "success", "rule": "gain_over_reference", "margin": 0.10}},
                "reference": {"dir": str(root / "ref"), "datasets": {"pusht": "pusht"}},
                "datasets": {"pusht": {"plan": {"pairs_file": str(root / "ref" / "pusht" / "plan_pairs.pkl"), "success_rate": 0.6}}},
                "smoke": {"seeds": [0]},
            },
            "cloth": {
                "runner": "cloth", "name": "fake027_cloth", "output_dir": str(root / "cloth"),
                "stages": ["train", "extract_lehami", "probe"],
                "criteria": {"cloth_size": dict(base26["criteria"]["cloth_size"], models=["lehami", "lehami_026"])},
                "reference": {"dir": str(root / "out"), "models": {"lehami_026": "lehami", "dinowm": "dinowm"}},
                "data": dict(base26["data"], proprio={"source": "cumulative_action"}),
                "encoder": base26["encoder"],
                "train": dict(base26["train"], rollout_horizon=11, val_start_stride=1),
                "rollout": base26["rollout"],
                "probe": dict(base26["probe"], models=["lehami"]),
                "smoke": bm.deep_merge(base26["smoke"], {"reference": {"dir": str(root / "out_smoke")}}),
            },
        },
    }


def make_runner_fixture(root: Path) -> dict:
    """026's selftest fixture (cloth_sim-like metadata, frame cache, 026-style config) and the 027-style config."""
    s26 = selftest026()
    data_root, cache_dir, ratio = s26.make_fixture(root)
    s26.build_fixture_cache(data_root, cache_dir, ratio)
    ref26 = s26.fixture_config(root, data_root, cache_dir)
    cfg = fixture_dict(root, yaml.safe_load(ref26.read_text()))
    return dict(root=root, cfg=cfg, ref26=ref26, config=write_config(root, "fake027.yaml", cfg),
                unapproved=write_config(root, "fake027_unapproved.yaml", dict(cfg, approved=False)))


# ------------------------------------------------------------------------------------------------ 7 planning runner


def test_planning_runner(fx) -> None:
    root, config = fx.root, fx.config
    ref_out, out = root / "ref", root / "pusht"

    def run(cfg_path, section, *extra):
        return exp.main(["--config", str(cfg_path), "--section", section, "--no_upload", *extra])

    check("planning: --check of the reference section passes", run(config, "ref", "--check") == 0)
    check("planning: main run refused without approval (exit 2), nothing written", run(fx.unapproved, "ref") == 2 and not ref_out.exists())
    check("planning: reference section (proprio off, horizon 2) exit 0", run(config, "ref") == 0)
    ref_res = read_json(ref_out / "results.json")
    r0 = ref_res["datasets"]["pusht"]["seeds"]["0"]
    check("planning: reference run has no proprio metrics, no reference block, proprio_dim 0, section recorded",
          ref_res["failed_stages"] == [] and "proprio" not in r0["evaluate"]["history_init"] and "reference" not in ref_res
          and "verdict" not in ref_res and r0["train"]["model_config"]["proprio_dim"] == 0
          and "train_loss_proprio" not in r0["train"]["last_epoch"] and ref_res["provenance"]["section"] == "ref",
          str(ref_res["failed_stages"]))
    check("planning: a config with benchmarks and no --section is refused",
          raises(ValueError, lambda: exp.main(["--config", str(config), "--no_upload", "--check"])))
    check("planning: a section of the other runner is refused by both runners",
          raises(SystemExit, lambda: run(config, "cloth", "--check"))
          and raises(SystemExit, lambda: ce.main(["--config", str(config), "--section", "pusht", "--no_upload", "--check"])))
    check("planning: --check passes with the reference present", run(config, "pusht", "--check") == 0)
    check("planning: main run of the 027-style section refused without approval (exit 2)",
          run(fx.unapproved, "pusht") == 2 and not out.exists())
    ref_out.rename(root / "ref_moved")
    try:
        code = run(config, "pusht", "--check")
    finally:
        (root / "ref_moved").rename(ref_out)
    check("planning: --check reports the missing reference folder (exit 2) and passes again when it is back",
          code == 2 and run(config, "pusht", "--check") == 0)

    check("planning: 027-style section (proprio, horizon 3, reference) exit 0", run(config, "pusht") == 0)
    res = read_json(out / "results.json")
    n0 = res["datasets"]["pusht"]["seeds"]["0"]
    v = res["verdict"]["pusht"]
    check("planning: no failed stages, section recorded",
          res["failed_stages"] == [] and res["provenance"]["section"] == "pusht" and res["name"] == "fake027_pusht", str(res["failed_stages"]))
    check("planning: trained with proprio (proprio_dim 4, loss_proprio logged, horizon 3)",
          n0["train"]["model_config"]["proprio_dim"] == 4 and n0["train"]["model_config"]["rollout_horizon"] == 3
          and "train_loss_proprio" in n0["train"]["last_epoch"] and "val_loss_proprio" in n0["train"]["last_epoch"])
    want = {f"{prefix}mse_h{h}" for prefix in ("", "copy_") for h in (1, 2, 3)}
    check("planning: evaluate has proprio metrics for both starts",
          set(n0["evaluate"]["history_init"]["proprio"]) == want and set(n0["evaluate"]["static_init"]["proprio"]) == want
          and all(np.isfinite(x) for x in n0["evaluate"]["history_init"]["proprio"].values()),
          str(n0["evaluate"]["history_init"].get("proprio")))
    check("planning: plan read the reference's pair file (same sha256), no pair file of its own",
          n0["plan"]["pairs"] == "reused" and n0["plan"]["pairs_sha256"] == res["reference"]["datasets"]["pusht"]["pairs_sha256"]
          and n0["plan"]["pairs_sha256"] == bm.file_sha256(ref_out / "pusht" / "plan_pairs.pkl")
          and not (out / "pusht" / "plan_pairs.pkl").exists())
    check("planning: verdict gain_over_reference 0.6 - 0.3 for both seeds -> criterion_met",
          v["status"] == "criterion_met" and all(abs(e["gain"] - 0.3) < 1e-9 and e["passed"] for e in v["seeds"].values())
          and v["num_pairs"] == 10, str(v))
    gains = {s: mean(read_json(out / "pusht" / f"s{s}" / "plan.json")["episodes"]["success"])
             - mean(read_json(ref_out / "pusht" / f"s{s}" / "plan.json")["episodes"]["success"]) for s in (0, 1)}
    status = "criterion_met" if all(g >= 0.10 - 1e-9 for g in gains.values()) else "criterion_not_met"
    check("planning: verdict status and gains equal the numbers recomputed from the plan.json files of the two runs",
          v["status"] == status and all(abs(v["seeds"][str(s)]["gain"] - g) < 1e-12 for s, g in gains.items()), str(gains))
    check("planning: reference block in results.json, nothing missing",
          res["reference"]["missing"] == [] and set(res["reference"]["datasets"]["pusht"]["seeds"]) == {"0", "1"})
    before = stamps(sorted(out.glob("pusht/s*/*.json")))
    check("planning: rerun exit 0 and skips the finished stages",
          run(config, "pusht") == 0 and before == stamps(sorted(out.glob("pusht/s*/*.json"))) and len(before) == 6)

    check("planning: smoke run exit 0", run(config, "pusht", "--smoke") == 0)
    sm = read_json(root / "pusht_smoke" / "results.json")
    sv = sm["verdict"]["pusht"]
    check("planning: smoke output in <output_dir>_smoke, seeds [0], verdict not_evaluable (smoke run) with the numbers",
          sm["name"] == "fake027_pusht_smoke" and sm["seeds"] == [0] and sm["failed_stages"] == [] and sm["provenance"]["smoke"] is True
          and sv["status"] == "not_evaluable" and sv["reason"] == "smoke run" and abs(sv["seeds"]["0"]["gain"] - 0.3) < 1e-9
          and sm["datasets"]["pusht"]["seeds"]["0"]["plan"]["pairs"] == "reused", str(sv))


# ------------------------------------------------------------------------------------------------ 8 cloth runner


def test_cloth_runner(fx) -> None:
    root, config = fx.root, fx.config
    ref_out, out = root / "out", root / "cloth"
    s26 = selftest026()

    def run(cfg_path, *extra):
        return ce.main(["--config", str(cfg_path), "--section", "cloth", "--no_upload", *extra])

    check("cloth: reference run with the 026-style config (no section) exit 0, also as smoke",
          s26.run_cli(fx.ref26) == 0 and s26.run_cli(fx.ref26, "--smoke") == 0)
    ref_res = read_json(ref_out / "results.json")
    ref0 = ref_res["datasets"]["cloth_size"]["seeds"]["0"]
    check("cloth: the reference run has no proprio, no section and no copied models",
          ref_res["failed_stages"] == [] and ref0["train"]["model_config"]["proprio_dim"] == 0
          and "train_loss_proprio" not in ref0["train"]["last_epoch"] and "section" not in ref_res["provenance"]
          and sorted(k for k, value in ref0["probe"].items() if isinstance(value, dict) and "steps" in value) == ["dinowm", "lehami"]
          and "source" not in ref0["probe"]["lehami"], str(ref_res["failed_stages"]))
    check("cloth: --check passes with the reference present", run(config, "--check") == 0)
    check("cloth: main run refused without approval (exit 2), nothing written", run(fx.unapproved) == 2 and not out.exists())
    moved = root / "probe1_moved.json"
    (ref_out / "s1" / "probe.json").rename(moved)
    try:
        code = run(config, "--check")
    finally:
        moved.rename(ref_out / "s1" / "probe.json")
    check("cloth: --check reports a missing reference probe result (exit 2)", code == 2)

    check("cloth: 027-style section (proprio, horizon 11, probe.models [lehami], reference) exit 0", run(config) == 0)
    res = read_json(out / "results.json")
    seeds = res["datasets"]["cloth_size"]["seeds"]
    check("cloth: no failed stages, section recorded",
          res["failed_stages"] == [] and res["provenance"]["section"] == "cloth" and res["name"] == "fake027_cloth", str(res["failed_stages"]))
    for s in ("0", "1"):
        sd = out / f"s{s}"
        check(f"cloth: seed {s}: train / extract_lehami / probe ran, the DINO-WM extraction did not",
              all((sd / f"{stage}.json").is_file() for stage in ("train", "extract_lehami", "probe")) and (sd / "features_lehami.npz").is_file()
              and not (sd / "extract_dinowm.json").exists() and not (sd / "features_dinowm.npz").exists() and "extract_dinowm" not in seeds[s])
    tr = seeds["0"]["train"]
    check("cloth: trained with proprio in the batches (proprio_dim 6, loss_proprio logged, horizon 11, 13-frame clips: 5 per episode)",
          tr["model_config"]["proprio_dim"] == 6 and tr["model_config"]["rollout_horizon"] == 11
          and all(np.isfinite(tr["last_epoch"].get(key, float("nan"))) for key in ("train_loss_proprio", "val_loss_proprio"))
          and tr["optimizer_steps"] == 8 and tr["epochs"] == 2 and tr["num_train_episodes"] == 152
          and tr["num_train_clips"] == 152 * 5 and tr["num_val_clips"] == 8 * 5,
          str({key: tr.get(key) for key in ("optimizer_steps", "num_train_clips", "num_val_clips")}))
    state = torch.load(out / "s0" / "train" / "last.pt", map_location="cpu", weights_only=True)
    check("cloth: the checkpoint has the proprio modules",
          state["model_config"]["proprio_dim"] == 6 and any(k.startswith("proprio_head.") for k in state["model_state"])
          and any(k.startswith("token_extractor.k_prop.") for k in state["model_state"]))

    cfg, _ = exp.load_config(config, False, "cloth")
    plan = ce.make_plan(cfg)
    rows, n_train = plan.rows()
    feats = np.load(out / "s0" / "features_lehami.npz")["feats"]
    ex = seeds["0"]["extract_lehami"]
    check("cloth: feature size is 2 * dim as in the reference run (148 rows, 13 steps, 64); the proprio tokens are left out",
          feats.shape == (148, 13, 64) and feats.shape == np.load(ref_out / "s0" / "features_lehami.npz")["feats"].shape
          and "proprio tokens are left out" in ex["feature"] and ex["finite"] and ex["rows_digest"] == ce.rows_digest(rows), str(feats.shape))
    model = load_model(out / "s0" / "train" / "last.pt", torch.device("cpu"), encoder=ce.make_encoder(cfg))[0]
    pick = [0, 1, n_train, len(rows) - 1]
    obs, acts, proprio = ce.row_inputs(plan, cd.Frames(cfg["data"]["frame_cache"]["dir"]), [rows[i] for i in pick], cfg, True)
    with torch.no_grad():
        z_k, z_v = model.encode_tokens(obs, proprio)
        tokens = tuple(z_v.shape)
        by_hand = [torch.cat([z_v[:, :-1].mean(1), z_k[:, :-1].mean(1)], -1)]
        for t in range(acts.shape[1]):
            z_k, z_v = model.predict_step(z_k, z_v, acts[:, t])
            by_hand.append(torch.cat([z_v[:, :-1].mean(1), z_k[:, :-1].mean(1)], -1))
    check("cloth: saved features = step-by-step rollout from frame 0 with the frame-0 proprio (the same for every row), "
          "means over the visual tokens only",
          tuple(proprio.shape) == (4, 1, 6) and bool((proprio == proprio[:1]).all()) and tokens == (4, 5, 32)
          and np.allclose(feats[pick], torch.stack(by_hand, 1).numpy(), atol=1e-4))

    for s in ("0", "1"):
        source = ref_out / f"s{s}" / "probe.json"
        pr, ref_pr = seeds[s]["probe"], read_json(source)
        check(f"cloth: seed {s}: lehami_026 and dinowm are copied from the reference probe.json (with source), lehami is probed here",
              all(pr[name]["steps"] == ref_pr[model_name]["steps"] and Path(pr[name]["source"]) == source
                  for name, model_name in (("lehami_026", "lehami"), ("dinowm", "dinowm")))
              and "source" not in pr["lehami"] and pr["lehami"]["feature_dim"] == 64
              and pr["rows_digest"] == ref_pr["rows_digest"] and pr["probe_seeds"] == ref_pr["probe_seeds"] == [0, 1])
    own = cp.probe_model(feats, rows, n_train, cfg["probe"], plan.levels, [12])["steps"]["12"]["r2_unseen"]
    check("cloth: the lehami probe is of this run's features (step-12 r2_unseen recomputed from features_lehami.npz)",
          abs(own - seeds["0"]["probe"]["lehami"]["steps"]["12"]["r2_unseen"]) < 1e-9)
    v = res["verdict"]["cloth_size"]
    diffs = {s: seeds[s]["probe"]["lehami"]["steps"]["12"]["r2_unseen"]
             - read_json(ref_out / f"s{s}" / "probe.json")["lehami"]["steps"]["12"]["r2_unseen"] for s in ("0", "1")}
    check("cloth: the verdict is lehami - lehami_026 (this run minus the reference run's LeHami), keyed by these names",
          v["rule"] == "paired_difference" and v.get("models") == ["lehami", "lehami_026"]
          and all(list(v["seeds"].get(s, {})) == ["lehami", "lehami_026", "difference", "passed"]
                  and abs(v["seeds"][s]["difference"] - diffs[s]) < 1e-12 for s in diffs)
          and list(v["precondition"]["seeds"]["0"]) == ["lehami", "lehami_026"], str(v.get("seeds")))
    status = ("not_evaluable" if not v["precondition"]["passed"]
              else ("criterion_met" if all(d >= 0.10 - 1e-9 for d in diffs.values()) else "criterion_not_met"))
    check("cloth: verdict status consistent with the differences and the precondition", v["status"] == status,
          f"({v['status']}, differences {diffs})")
    curves = res["curves"]["r2_unseen"]
    check("cloth: curves for this run's LeHami and both copied models (13 steps)",
          set(curves) == {"lehami", "dinowm", "lehami_026"} and all(len(c["mean"]) == 13 for c in curves.values()), str(list(curves)))
    before = stamps(sorted(out.glob("s*/*.json")))
    check("cloth: rerun exit 0 and skips the finished stages",
          run(config) == 0 and before == stamps(sorted(out.glob("s*/*.json"))) and len(before) == 6)

    shutil.copytree(out, root / "cloth_rows")
    rows_cfg = write_config(root, "fake027_rows.yaml", bm.deep_merge(fx.cfg, {"benchmarks": {"cloth": {
        "output_dir": str(root / "cloth_rows"), "data": {"test_per_level": 11}}}}))
    check("cloth: other probe rows than the reference's (test_per_level 11) -> the probe stage fails (exit 1)",
          run(rows_cfg, "--stages", "probe", "--force") == 1)
    bad = read_json(root / "cloth_rows" / "results.json")
    tail = bad["datasets"]["cloth_size"]["seeds"]["0"]["probe"].get("log_tail", "")
    check("cloth: that failure is the rows_digest comparison with the reference; it is recorded and the verdict is not_evaluable",
          bad["failed_stages"] == ["cloth_size/0/probe", "cloth_size/1/probe"] and "rows_digest" in tail
          and "differs from this run's" in tail and bad["verdict"]["cloth_size"]["status"] == "not_evaluable", tail[-300:])

    guard_cfg = write_config(root, "fake027_guard.yaml", bm.deep_merge(fx.cfg, {"seeds": [0], "benchmarks": {"cloth": {
        "output_dir": str(root / "cloth_guard"), "train": {"total_steps": 200, "steps_per_epoch": 100}}}}))
    check("cloth: steps_per_epoch above the batches of one pass (100 > 95) -> training fails (exit 1)",
          run(guard_cfg, "--stages", "train") == 1)
    guard = read_json(root / "cloth_guard" / "results.json")
    tail = guard["datasets"]["cloth_size"]["seeds"]["0"]["train"].get("log_tail", "")
    check("cloth: that failure is the new guard and nothing was trained",
          guard["failed_stages"] == ["cloth_size/0/train"] and "exceeds the 95 batches" in tail
          and not (root / "cloth_guard" / "s0" / "train" / "last.pt").exists(), tail[-300:])

    check("cloth: smoke run exit 0", run(config, "--smoke") == 0)
    sm = read_json(root / "cloth_smoke" / "results.json")
    s0 = sm["datasets"]["cloth_size"]["seeds"]["0"]
    sv = sm["verdict"]["cloth_size"]
    check("cloth: smoke output in <output_dir>_smoke, seeds [0], reference = the 026-style smoke output, verdict not_evaluable (smoke run)",
          sm["name"] == "fake027_cloth_smoke" and sm["seeds"] == [0] and sm["failed_stages"] == []
          and sv["status"] == "not_evaluable" and sv.get("reason") == "smoke run"
          and Path(s0["probe"]["lehami_026"]["source"]) == root / "out_smoke" / "s0" / "probe.json"
          and s0["train"]["optimizer_steps"] == 4 and s0["train"]["model_config"]["proprio_dim"] == 6
          and sm["plan"]["n_probe_train_rows"] == 16, str(sv.get("reason")))


# ------------------------------------------------------------------------------------------------ 9 run.py


def test_run_py(fx) -> None:
    root, config = fx.root, fx.config
    run027 = run_module()
    merged_dir = root / "merged"
    files = {name: root / name / "results.json" for name in ("ref", "pusht", "cloth")}

    def run(*argv, results_dir=merged_dir, cfg_path=config):
        return run027.main(list(argv), config=cfg_path, results_dir=results_dir)

    def times():
        return {name: path.stat().st_mtime_ns for name, path in files.items()}

    check("run.py: an unknown section name is an error", raises(SystemExit, lambda: run("--benchmark", "pusht", "nope", "--check")))
    other = write_config(root, "fake027_runner.yaml", bm.deep_merge(fx.cfg, {"benchmarks": {"cloth": {"runner": "other"}}}))
    check("run.py: a section with an unknown runner is an error", raises(SystemExit, lambda: run("--check", cfg_path=other)))
    check("run.py: --check goes through the sections of run_order (exit 0) and writes nothing",
          run("--check", "--no_upload", results_dir=root / "merged_check") == 0 and not (root / "merged_check").exists())
    moved = root / "probe1_moved.json"
    (root / "out" / "s1" / "probe.json").rename(moved)
    try:
        code = run("--check", "--no_upload")
    finally:
        moved.rename(root / "out" / "s1" / "probe.json")
    check("run.py: exit code = the largest section exit code (pusht 0, cloth 2 with a reference file missing)", code == 2)
    check("run.py: an argument that a runner refuses is that section's exit code (--stages plan: pusht 0, cloth 2)",
          run("--check", "--no_upload", "--stages", "plan") == 2)

    plans = sorted((root / "pusht" / "pusht").glob("s*/plan.json"))
    trains = sorted((root / "pusht" / "pusht").glob("s*/train.json"))
    plan_before, train_before, before = stamps(plans), stamps(trains), times()
    check("run.py: --benchmark pusht --stages plan --force redoes the plan stage of that section only (the arguments reach the runner)",
          run("--benchmark", "pusht", "--stages", "plan", "--force", "--no_upload") == 0 and len(plans) == 2
          and all(path.stat().st_mtime_ns != plan_before[path] for path in plans) and stamps(trains) == train_before
          and times()["cloth"] == before["cloth"] and times()["ref"] == before["ref"])
    before = times()
    check("run.py: default run = the sections of run_order (pusht, cloth; all stages already done), exit 0",
          run("--no_upload") == 0 and times()["ref"] == before["ref"] and all(times()[name] != before[name] for name in ("pusht", "cloth")))
    merged = read_json(merged_dir / "results.json")
    check("run.py: results.json = {name, benchmarks: {section: that runner's results.json}} for every section that has one "
          "(also 'ref', which did not run now)",
          list(merged) == ["name", "benchmarks"] and merged["name"] == "fake027" and set(merged["benchmarks"]) == set(files)
          and all(merged["benchmarks"][name] == read_json(path) for name, path in files.items())
          and not (merged_dir / "results_smoke.json").exists(), str(list(merged.get("benchmarks", {}))))
    check("run.py: --smoke exit 0", run("--smoke", "--no_upload") == 0)
    sm = read_json(merged_dir / "results_smoke.json")
    check("run.py: results_smoke.json holds the sections with a smoke output (ref has none); results.json is left as it was",
          sm["name"] == "fake027_smoke" and set(sm["benchmarks"]) == {"pusht", "cloth"}
          and all(sm["benchmarks"][name] == read_json(root / f"{name}_smoke" / "results.json") for name in ("pusht", "cloth"))
          and read_json(merged_dir / "results.json") == merged, str(list(sm.get("benchmarks", {}))))


def test_run_py_real_config() -> None:
    tmp = Path(tempfile.mkdtemp(prefix="sel027_real_"))
    try:
        code = run_module().main(["--check", "--no_upload"], results_dir=tmp / "results")
        check("run.py: this folder's config.yaml goes through both runners' --check without an exception "
              "(exit 0, or 2 where thread0 / data / reference results are absent); nothing is written",
              code in (0, 2) and not (tmp / "results").exists(), f"(exit code {code})")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def test_runners() -> None:
    root = Path(tempfile.mkdtemp(prefix="sel027_"))
    try:
        made = {}
        group("runner fixture (026's selftest fixture + the 027-style config)", lambda: made.update(make_runner_fixture(root)))
        if not made:
            return
        fx = SimpleNamespace(**made)
        group("7 planning runner", lambda: test_planning_runner(fx))
        group("8 cloth runner", lambda: test_cloth_runner(fx))
        group("9 run.py", lambda: test_run_py(fx))
    finally:
        shutil.rmtree(root, ignore_errors=True)


# ------------------------------------------------------------------------------------------------ files


def test_files() -> None:
    sources = [REPO / "lehami" / name for name in CHANGED] + [HERE / "run.py", HERE / "selftest.py"]
    for path in sources:
        text = path.read_bytes()
        try:
            ast.parse(text.decode("utf-8"), feature_version=(3, 9))
            ok = True
        except SyntaxError as error:
            ok = False
            print("  ", error)
        check(f"{path.relative_to(REPO)}: parses as Python 3.9, no CR bytes, has the __future__ import",
              ok and b"\r" not in text and b"from __future__ import annotations" in text)
    documents = [HERE / name for name in ("config.yaml", "README.md", "CHANGES.md", ".gitignore")]
    bad = [path.name for path in documents if not path.is_file() or b"\r" in path.read_bytes()]
    check("this folder's config and documents exist and have no CR bytes", not bad, str(bad))


def main() -> int:
    torch.manual_seed(0)
    group("1 model", test_model)
    group("2 planning adapter", test_adapter)
    group("3 cloth proprio", test_cloth_proprio)
    group("3 cloth read-out feature", test_cloth_features)
    group("4 verdict", test_verdict)
    group("5 config sections", test_sections)
    group("6 config.yaml against 024 and 026", test_real_config)
    group("7 synthetic_proprio benchmark", test_synthetic_proprio)
    test_runners()
    group("9 run.py --check with this folder's config.yaml", test_run_py_real_config)
    group("files", test_files)
    print(f"\nselftest: {len(PASS)} passed, {len(FAIL)} failed", flush=True)
    for name in FAIL:
        print("  FAILED:", name)
    return 1 if FAIL else 0


if __name__ == "__main__":
    sys.exit(main())
