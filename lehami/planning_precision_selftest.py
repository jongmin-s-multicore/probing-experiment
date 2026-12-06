"""CPU selftest of the planning precision switch (notes/specs/planning_precision_tf32.md).

``python -m lehami.planning_precision_selftest``. For every runner (experiment, dinowm_runner, dmc_runner, pusht_runner,
pusht_tune) a fresh process calls ``run_unit`` with a stub config; the unit fails later (no data, no checkpoint), which is
fine: the flags are set before anything else. Checks: planning units have ``allow_tf32`` True for ``tf32`` and False for
``fp32`` / a missing key, train / evaluate / rollout_long units leave the torch defaults, a bad value raises, the 13 main
configs say ``tf32``, and every runner merges the record into its unit json.
"""
import json
import subprocess
import sys
from pathlib import Path

import yaml

REPO = Path(__file__).resolve().parents[1]
EXPERIMENTS = ["024", "028", "029", "030", "031", "032", "033", "034", "035", "036", "037", "038", "039"]

# runner module: (call template, planning stages, non-planning stages)
RUNNERS = {
    "experiment": ("m.run_unit(cfg, {{}}, ['pusht', '0', '{stage}'])", ["plan", "untrained", "baseline"], ["train", "evaluate"]),
    "dinowm_runner": ("m.run_unit(cfg, True, ['{stage}', 'vision_only', 'default'], False)", ["plan", "efficiency"],
                      ["train", "rollout_long", "pairs"]),
    "dmc_runner": ("m.run_unit(cfg, True, ['{stage}', '0', 'default'])", ["plan", "efficiency"],
                   ["train", "evaluate", "rollout_long"]),
    "pusht_runner": ("m.run_unit(cfg, True, ['{stage}', '0', 'default'])", ["plan", "efficiency", "wallclock_select"],
                     ["train", "evaluate", "rollout_long"]),
    "pusht_tune": ("m.run_unit(cfg, Path('x.yaml'), True, ['{stage}', 'c01', '0'])",
                   ["search", "evaluate_selected", "efficiency"], []),
}

CHILD = """
import json, sys, importlib
from pathlib import Path
sys.path.insert(0, {repo!r})
import torch
cfg = {cfg!r}
m = importlib.import_module('lehami.{runner}')
try:
    {call}
except BaseException as exc:
    pass
print(json.dumps([torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32]))
"""


def flags(runner: str, stage: str, cfg: dict):
    call = RUNNERS[runner][0].format(stage=stage)
    code = CHILD.format(repo=str(REPO), cfg=cfg, runner=runner, call=call)
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, cwd=REPO)
    lines = [x for x in out.stdout.strip().splitlines() if x.startswith("[")]
    if not lines:
        raise RuntimeError(f"{runner}/{stage}: no output: {out.stderr[-500:]}")
    return json.loads(lines[-1])


def main() -> int:
    failures = []

    def check(name: str, ok: bool, detail: str = "") -> None:
        print(f"{'PASS' if ok else 'FAIL'}  {name} {detail}")
        if not ok:
            failures.append(name)

    base = {"thread0_dir": "thread0", "seeds": [0], "output_dir": "/nonexistent/x", "datasets": {}}
    for runner, (_, planning, other) in RUNNERS.items():
        for value, want in (("tf32", True), ("fp32", False), (None, False)):
            cfg = dict(base) if value is None else dict(base, planning_precision=value)
            for stage in planning:
                got = flags(runner, stage, cfg)
                check(f"{runner}/{stage} planning_precision={value}", got == [want, want], f"flags={got}")
        # unaffected stages: the torch defaults (matmul False, cudnn True) even with tf32 / fp32 configured
        for stage in other:
            for value in ("tf32", "fp32"):
                got = flags(runner, stage, dict(base, planning_precision=value))
                check(f"{runner}/{stage} unaffected (config {value})", got == [False, True], f"flags={got}")
        src = (REPO / "lehami" / f"{runner}.py").read_text()
        check(f"{runner} merges the record into the unit json", "result.update(precision)" in src)

    from lehami import planning_precision as pp

    try:
        pp.precision_of({"planning_precision": "bf16"})
        check("bad value raises", False)
    except ValueError:
        check("bad value raises", True)
    check("missing key is fp32", pp.precision_of({}) == "fp32")
    check("non-planning apply returns None", pp.apply({"planning_precision": "tf32"}, False) is None)
    rec = pp.apply({"planning_precision": "tf32"}, True)
    check("apply record", rec == {"planning_precision": "tf32", "allow_tf32": True, "allow_tf32_cudnn": True}, str(rec))

    for exp in EXPERIMENTS:
        paths = sorted((REPO / "experiments").glob(f"{exp}_*/config.yaml"))
        check(f"config {exp} exists", len(paths) == 1)
        if paths:
            cfg = yaml.safe_load(paths[0].read_text())
            check(f"config {exp} planning_precision == tf32", cfg.get("planning_precision") == "tf32", str(cfg.get("planning_precision")))

    prov = (REPO / "lehami" / "experiment.py").read_text()
    check("provenance carries planning_precision", 'out["planning_precision"]' in prov)
    print("FAILED: " + ", ".join(failures) if failures else "ALL PASSED")
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
