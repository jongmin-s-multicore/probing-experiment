#!/usr/bin/env python3
"""Fake run.py for tests/test_overnight.sh (no torch, no GPU). Behaviour via env: FAKE_ROOT, FAIL_SPEC="seed:stage:n,..." (fail the first n calls)."""
import json
import os
import sys
import time
from pathlib import Path


def main():
    stage = sys.argv[1]
    model = sys.argv[sys.argv.index("--model") + 1] if "--model" in sys.argv else None
    root = Path(os.environ["FAKE_ROOT"])
    ev = root / "events.log"

    def event(msg):
        with open(ev, "a", encoding="utf-8") as f:
            f.write(f"{time.time():.2f} {msg}\n")

    cs = os.environ.get("EXP001_DATASET", "cloth_sim") == "cloth_sim"
    if stage == "run_name":   # mimic run.py: cloth_sim -> exp001_cs_*, acwm_phys -> exp001_*
        d_, s_ = model.split(":")
        print(("exp001_cs_" if cs else "exp001_") + f"{d_}_s{s_}")
        sys.exit(0)
    if model:
        dist, seed = model.split(":")
        name = ("exp001_cs_" if cs else "exp001_") + f"{dist}_s{seed}"
        for item in filter(None, os.environ.get("FAIL_SPEC", "").split(",")):
            s, st, n = item.split(":")
            if s == seed and st == stage:
                c = root / f"cnt_{seed}_{stage}"
                k = int(c.read_text(encoding="utf-8")) if c.exists() else 0
                c.write_text(str(k + 1), encoding="utf-8")
                if k < int(n):
                    event(f"{stage} seed{seed} FAIL#{k+1}")
                    print("some log line\nTraceback: injected failure in %s seed %s" % (stage, seed), file=sys.stderr)
                    sys.exit(3)
    event(f"{stage} seed{model.split(':')[1] if model else '-'} start")
    time.sleep(float(os.environ.get("FAKE_SLEEP", "1")))
    res = Path("results")
    if stage == "train":
        d = Path(os.environ["DINO_TRAIN"]) / "outputs" / name
        d.mkdir(parents=True, exist_ok=True)
        (d / "DONE").write_text("ok\n", encoding="utf-8")
    elif stage == "repro_check":
        (res / name).mkdir(parents=True, exist_ok=True)
        (res / name / "repro_check.json").write_text("{}", encoding="utf-8")
    elif stage == "extract":
        d = Path(os.environ["EXP001_CACHE"]) / name
        d.mkdir(parents=True, exist_ok=True)
        (d / "DONE").write_text("ok\n", encoding="utf-8")
    elif stage in ("diagnose", "probe", "intervene"):
        (res / name).mkdir(parents=True, exist_ok=True)
        (res / name / f"{stage}.json").write_text("{}", encoding="utf-8")
    elif stage == "aggregate":
        Path("results.json").write_text(json.dumps({"fake": True}), encoding="utf-8")
    elif stage == "sync":
        res.mkdir(exist_ok=True)
        (res / "sync_status.json").write_text('{"status": "skipped"}', encoding="utf-8")
    elif stage == "listing":
        Path("manifests").mkdir(exist_ok=True)
        Path("manifests/train_baseline_single.json").write_text("{}", encoding="utf-8")
    event(f"{stage} seed{model.split(':')[1] if model else '-'} end")


if __name__ == "__main__":
    main()
