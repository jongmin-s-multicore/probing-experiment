# CHANGES - 033_s1_cartpole_upgrade1 (experimenter B, 2026-12-05)

Facts only. No results.json exists; `results_smoke.json` (if present) is a CPU smoke output with tiny settings, not a result.

## Files
- `lehami/dmc_runner.py` (stage runner; units as subprocesses; waiting = exit code 2; resumes), `lehami/dmc_mpc.py` (CEM, adapters, metrics, efficiency, wallclock choice), `lehami/dmc_eval.py` (rollout_long, variance ratio, LeHami evaluate), `lehami/dmc_data.py` (dataset readers, thread0 adapter), `lehami/dmc_env.py` (dm_control wrapper), `lehami/dmc_verdict.py` (mean_gain / gate / seed_range_ratio), `lehami/dmc_selftest.py` (shared selftest).
- This folder: `run.py` (thin entry point), `selftest.py` (calls the shared selftest), `config.yaml` (unchanged by B except nothing; `approved: false`), this file.

## What this experiment runs
U1. lambda_K search on the tuning episodes over [0, 0.3r, r, 3r] -> `selected_lambda.json` (pooled); judged arms evaluated at {0, r}; an extra unit `plan/s*/eval/selected` evaluates the pooled multiple on the eval episodes (additive: H038-a needs U1 at that multiple; its result is a copy of `eval/m0`/`eval/m1` when the choice is one of those, run twice). Wallclock arm: `num_samples` from the grid chosen by timing against 029's efficiency, then run on the eval episodes; waits for 029's results and for the selection file.

## Deviations from the spec and config
- Verdict code is `lehami/dmc_verdict.py`, not `lehami/verdict.py` (owned by C; it has no spec 7.9 rules). Status strings are the same.
- A smoke run reads the smoke outputs of the other experiments (`outputs` -> `outputs_smoke`, `results.json` -> `results_smoke.json`); a full run reads the full ones.
- `plan` units are separate processes per (seed, arm); every unit json records the dataset manifest sha256 (`data.manifest_file_sha256`, `data.dataset_sha256`) and the goal image sha256.
- CEM sampling distribution: N(mu, sigma) with sigma initialised to `var_scale` 1.0 (env action units), samples clamped to [-1, 1], first sample = mean, elite mean/std refit (not in the config; B's choice).
- LeHami training uses C's `lehami.train.fit` with `lehami.dmc_data.lehami_loaders` (windows of history + rollout_horizon frames, raw actions in [-1,1]); the encoder is `benchmarks.FrozenDinoEncoder` (torch.hub). `DMC_STUB_ENCODER=1` swaps a small conv encoder for CPU smokes and selftests only; never in a real run.
- `variance_ratio` uses `alpha_sweep.measure_ratio` (025's definition) with horizon = planner horizon (10); on tiny smoke data the horizon is clipped (recorded as `horizon_requested`).
- `rollout_long` start frame: a seeded random start per val episode (A's baseline uses frame 0); the ridge probe reads Z_V only.
- Open: the spec says `selected_lambda.json` without saying pooled or per seed. 033 writes pooled (mean tune return over seeds; ties to the smaller multiple) as primary and keeps the per-seed table in the same file; 034/039 write per seed.

## Conflicts / open questions
- Hypothesis candidate X is not confirmed; `approved: false` kept; notes/hypotheses.md not edited.
- The spec's rendering backend is not named; B uses MUJOCO_GL=egl (works here through Mesa llvmpipe; a GPU pod needs a libEGL ICD, apt: libegl1 libgl1-mesa-dri; osmesa needs libosmesa6).

## What a GPU run still needs
- Datasets from 040 / 041 (`outputs/dataset/manifest.json`, `goal.png`); this experiment waits (exit code 2) until they exist.
- torch.hub access for DINOv2 (`dinov2_vits14`) and `pip install dm_control`; thread0 on the path (`thread0_dir`).
- Approval: `approved: true` and the GPU cost approval per CLAUDE.md. Cost of the full run has not been measured on a GPU.
- 029/030 must finish (efficiency stage) before the wallclock arm of 033/034 can run.

## 2026-12-05 (experimenter B2): DINO-WM rollout_long fix, exit-code test
- Pod smoke of 029 failed in unit `rollout_long/s0` with `'NoneType' object has no attribute 'encode_obs'`: `DinoWmRollout.__init__` (lehami/dmc_eval.py) stored `wm.eval()`, and thread0's `VWorldModel.eval()` returns None. Now `wm.eval()` is called without chaining (same for `DinoWmAdapter` in lehami/dmc_mpc.py and the LeHami wrappers). Selftest `DINO-WM rollout_long with an encoder` runs `run_rollout_long` with thread0's `VWorldModel` and a mock encoder (skipped when thread0's packages are not importable).
- Exit codes: `lehami/dmc_runner.py` already returns 1 (failed unit), 2 (waiting), 0 (done), and `run.py` returns that value through `raise SystemExit(main())`. Selftest `runner exit codes` drives the runner with a fake subprocess for all four cases and checks that each DMControl `run.py` returns the runner's code. A real local failure (029 `--smoke --stages train` without a GPU, exit via `run.py`) ended with `FAILED: ['train/s0']` and exit status 1. The exit status 0 seen on the pod was not reproduced locally (estimate: the status of a pipeline such as `| tee`, not of python).
