# CHANGES - 029_b2_dinowm_cartpole (experimenter B, 2026-12-05)

Facts only. No results.json exists; `results_smoke.json` (if present) is a CPU smoke output with tiny settings, not a result.

## Files
- `lehami/dmc_runner.py` (stage runner; units as subprocesses; waiting = exit code 2; resumes), `lehami/dmc_mpc.py` (CEM, adapters, metrics, efficiency, wallclock choice), `lehami/dmc_eval.py` (rollout_long, variance ratio, LeHami evaluate), `lehami/dmc_data.py` (dataset readers, thread0 adapter), `lehami/dmc_env.py` (dm_control wrapper), `lehami/dmc_verdict.py` (mean_gain / gate / seed_range_ratio), `lehami/dmc_selftest.py` (shared selftest).
- This folder: `run.py` (thin entry point), `selftest.py` (calls the shared selftest), `config.yaml` (unchanged by B except nothing; `approved: false`), this file.

## What this experiment runs
G029 gate: DINO-WM vs the uniform-random control on 20 eval init states; stages train, rollout_long, plan (eval/dinowm + random), efficiency. The wallclock reference for 033/038 is the mean of `summary.efficiency.default.*.total_ms_per_action_median` of this experiment.

## Deviations from the spec and config
- Verdict code is `lehami/dmc_verdict.py`, not `lehami/verdict.py` (owned by C; it has no spec 7.9 rules). Status strings are the same.
- A smoke run reads the smoke outputs of the other experiments (`outputs` -> `outputs_smoke`, `results.json` -> `results_smoke.json`); a full run reads the full ones.
- `plan` units are separate processes per (seed, arm); every unit json records the dataset manifest sha256 (`data.manifest_file_sha256`, `data.dataset_sha256`) and the goal image sha256.
- CEM sampling distribution: N(mu, sigma) with sigma initialised to `var_scale` 1.0 (env action units), samples clamped to [-1, 1], first sample = mean, elite mean/std refit (not in the config; B's choice).
- DINO-WM is trained by A's `lehami.dinowm_train.stage_train` on a resolved thread0 config written to `outputs/dinowm_base.yaml` (`env.dataset._target_: lehami.dmc_data.load_dmc_slice_train_val`, frameskip 1, num_hist 3, num_pred 1, vision-only via `ZeroProprioEncoder`, proprio is a zero column). Smoke data limits are baked into `env.dataset`.
- A's `stage_train` reads `cfg["datasets"]["pusht"]` (frame cache); B passes a shim config with an empty `loader_kwargs` so the cache stays off. A should make that key optional (request to A).
- The DINO-WM planning adapter encodes the history once and reuses it for all CEM samples (equal to `VWorldModel.rollout`: selftest max abs diff 0.0 on a mock-encoder model); thread0's `plan.py` is not used for the DMControl rollouts.
- Actions fed to DINO-WM are normalised by the train-split mean/std; the planner works in env units.

## Conflicts / open questions
- Hypothesis candidate X is not confirmed; `approved: false` kept; notes/hypotheses.md not edited.
- The spec's rendering backend is not named; B uses MUJOCO_GL=egl (works here through Mesa llvmpipe; a GPU pod needs a libEGL ICD, apt: libegl1 libgl1-mesa-dri; osmesa needs libosmesa6).

## What a GPU run still needs
- Datasets from 040 / 041 (`outputs/dataset/manifest.json`, `goal.png`); this experiment waits (exit code 2) until they exist.
- The thread0 environment (hydra-core 1.2.0, einops, torchvision, accelerate, wandb, submitit, gym, decord) plus `pip install dm_control`; the DINOv2 and VGG(LPIPS) weights are downloaded by torch.hub on first use.
- Approval: `approved: true` and the GPU cost approval per CLAUDE.md. Cost of the full run has not been measured on a GPU.
- See the stage order in `lehami/dmc_runner.py`.

## 2026-12-05 (experimenter B2): DINO-WM rollout_long fix, exit-code test
- Pod smoke of 029 failed in unit `rollout_long/s0` with `'NoneType' object has no attribute 'encode_obs'`: `DinoWmRollout.__init__` (lehami/dmc_eval.py) stored `wm.eval()`, and thread0's `VWorldModel.eval()` returns None. Now `wm.eval()` is called without chaining (same for `DinoWmAdapter` in lehami/dmc_mpc.py and the LeHami wrappers). Selftest `DINO-WM rollout_long with an encoder` runs `run_rollout_long` with thread0's `VWorldModel` and a mock encoder (skipped when thread0's packages are not importable).
- Exit codes: `lehami/dmc_runner.py` already returns 1 (failed unit), 2 (waiting), 0 (done), and `run.py` returns that value through `raise SystemExit(main())`. Selftest `runner exit codes` drives the runner with a fake subprocess for all four cases and checks that each DMControl `run.py` returns the runner's code. A real local failure (029 `--smoke --stages train` without a GPU, exit via `run.py`) ended with `FAILED: ['train/s0']` and exit status 1. The exit status 0 seen on the pod was not reproduced locally (estimate: the status of a pipeline such as `| tee`, not of python).
