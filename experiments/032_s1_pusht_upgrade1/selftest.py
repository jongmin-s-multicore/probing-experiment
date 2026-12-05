"""CPU-only synthetic integration test; no thread0, Push-T data, or GPU."""
from __future__ import annotations

import json
import sys
import tempfile
import traceback
from pathlib import Path

import torch
import yaml

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(REPO))

EXPECTED = {
    "032_s1_pusht_upgrade1": {
        "action_injection": "adaln_zero", "num_v_tokens": 8, "num_k_tokens": 8,
        "v_self_attention_layers": 0, "damping": False, "proprio": False,
    },
    "035_s2_pusht_upgrade2": {
        "action_injection": "adaln_zero", "num_v_tokens": 16, "num_k_tokens": 8,
        "v_self_attention_layers": 1, "damping": False, "proprio": False,
    },
    "036_s2_pusht_damping": {
        "action_injection": "adaln_zero", "num_v_tokens": 16, "num_k_tokens": 8,
        "v_self_attention_layers": 1, "damping": True, "proprio": False,
    },
    "037_s2_pusht_proprio": {
        "action_injection": "adaln_zero", "num_v_tokens": 16, "num_k_tokens": 8,
        "v_self_attention_layers": 1, "damping": False, "proprio": True,
    },
}


def _check_config(cfg: dict, expected: dict) -> None:
    assert cfg.get("approved") is False, "candidate approval must remain false"
    model = cfg["model"]
    for key, value in expected.items():
        assert model.get(key, False if isinstance(value, bool) else None) == value, (
            f"{key}: expected {value!r}, got {model.get(key)!r}"
        )
    assert cfg["seeds"] == [0, 1, 2]


def _smoke_config(source: dict, target: Path) -> dict:
    """Make a temporary config for the existing LeHami runner, using synthetic data only."""
    cfg = dict(source)
    cfg.update(
        name=HERE.name + "_cpu_smoke",
        seeds=[0],
        approved=True,  # temporary fixture only; the experiment config stays false
        output_dir=str(target / "outputs"),
        device="cpu",
        stages=["train", "evaluate", "plan"],
        drive={"remote": None, "flags": []},
    )
    cfg["model"] = dict(source["model"], dim=32)
    cfg["train"] = dict(
        source["train"], epochs=1, batch_size=4, rollout_horizon=2,
        amp=False, num_workers=0, max_train_batches=2, max_val_batches=1,
    )
    cfg["evaluate"] = dict(source["evaluate"], horizons=[1, 2], batch_size=4, num_workers=0, max_batches=1)
    # This built-in fixture exercises the same model/training/evaluation orchestration
    # but substitutes its fake planner for thread0 and real Push-T.
    cfg["datasets"] = {
        "pusht": {
            "type": "synthetic_proprio",
            "num_trajectories": {"train": 8, "val": 4, "test": 4},
            "dataset": {"num_entities": 3, "enc_dim": 16, "grid_size": 3},
            "plan": {"overrides": {"seed": 99, "n_evals": 2}, "success_rate": 0.5},
        }
    }
    # The current generic runner's verdict rules do not implement mean_gain,
    # and this smoke has no comparison references.
    cfg.pop("criteria", None)
    cfg.pop("reference", None)
    cfg.pop("depends_on", None)
    cfg.pop("smoke", None)
    return cfg


def main() -> int:
    if torch.cuda.is_initialized():
        raise AssertionError("CUDA initialized before selftest")
    if torch.cuda.is_available():
        # CUDA_VISIBLE_DEVICES is blanked by run.py before torch is imported.
        raise AssertionError("selftest must execute in CPU-only mode")

    source = yaml.safe_load((HERE / "config.yaml").read_text(encoding="utf-8"))
    _check_config(source, EXPECTED[HERE.name])
    print(f"[PASS] {HERE.name}: candidate config and approved:false")

    from lehami import experiment

    with tempfile.TemporaryDirectory(prefix=f"{HERE.name}_cpu_") as tmp:
        tmpdir = Path(tmp)
        runtime = _smoke_config(source, tmpdir)
        runtime_path = tmpdir / "smoke.yaml"
        runtime_path.write_text(yaml.safe_dump(runtime, sort_keys=False), encoding="utf-8")
        code = experiment.main([
            "--config", str(runtime_path), "--stages", "train", "evaluate", "plan", "--no_upload",
        ])
        assert code == 0, f"lehami.experiment returned {code}"

        results_path = Path(runtime["output_dir"]) / "results.json"
        assert results_path.is_file(), "synthetic runner did not write results.json"
        results = json.loads(results_path.read_text(encoding="utf-8"))
        seed = results["datasets"]["pusht"]["seeds"]["0"]
        assert all(stage in seed for stage in ("train", "evaluate", "plan")), seed.keys()
        assert not results.get("failed_stages"), results.get("failed_stages")
        assert seed["plan"]["protocol"]["planner"] == "stub (selftest)"
        assert seed["train"]["device"] == "cpu"

        checkpoint_path = Path(runtime["output_dir"]) / "pusht" / "s0" / "train" / "best.pt"
        checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
        model_config = checkpoint["model_config"]
        expected = EXPECTED[HERE.name]
        for key in ("action_injection", "num_v_tokens", "num_k_tokens", "v_self_attention_layers", "damping"):
            assert model_config[key] == expected[key], (key, model_config.get(key), expected[key])
        assert model_config["proprio_dim"] == (4 if expected["proprio"] else 0)
        assert checkpoint.get("ema", {}).get("use_for_eval") is True
        assert checkpoint.get("epoch") == 1
        print("[PASS] synthetic CPU train/evaluate/plan via lehami.experiment")
        print("[PASS] checkpoint contains the configured model variant and EMA setting")

    print("SELFTEST PASSED (synthetic CPU only; no real Push-T data or GPU)")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception:  # noqa: BLE001
        traceback.print_exc()
        raise SystemExit(1)
