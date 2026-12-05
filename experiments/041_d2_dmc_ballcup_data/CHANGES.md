# CHANGES - 041_d2_dmc_ballcup_data (experimenter B, 2026-12-05)

Facts only. No results.json; `results_smoke.json` is the output of a CPU smoke run with tiny settings.

## Files
- `lehami/dmc_sac.py` (own torch SAC on state input, action repeat 4, snapshots every 10k env steps with 10 noise-free eval episodes), `lehami/dmc_collect.py` (stages train_agent, collect, manifest, check), `lehami/dmc_env.py`, `lehami/dmc_data.py` (readers), `lehami/dmc_selftest.py`.
- This folder: `run.py`, `selftest.py`, `config.yaml` (unchanged, `approved: false`), this file.

## Deviations / choices not fixed by the spec
- Env: ball_in_cup/catch, 1000 env steps per episode, action repeat 4 -> 250 recorded steps (251 frames, 250 actions), 224x224, camera 0, reset seeded through `env.task.random.seed`.
- Mid band: snapshots with eval return 200-600 split evenly over episodes; late band: the last snapshot with return >= 800; otherwise the nearest snapshot is used and `band_missed` is recorded.
- Goal image: a physics state set directly (no simulation): cartpole qpos 0, qvel 0 (reward 1.0); ball_in_cup the settled state (ball in the cup, cup z -0.064, reward 1.0). Rendered once, `goal.png` + `goal_state.json`.
- Frames: lehami/frame_cache.py container (zlib level 1 per frame, lossless); meta arrays as deterministic `.npy`; `manifest.json` has per-file sha256 and `dataset_sha256`.

## CPU measurements (this shared 8-CPU WSL box, load about 3.6 from other jobs)
- SAC (threads 2): about 37 agent steps/s including updates (about 41 updates/s); 75k agent steps (300k env steps) is about 30-35 min. No GPU needed.
- Env stepping about 3100-3600 env steps/s. Rendering 224x224, software EGL (Mesa llvmpipe): cartpole about 18-37 fps per process, 8 processes about 47 fps in total; ball_in_cup about 5-7 fps per process, 8 processes about 13 fps in total.
- Collection = 900 episodes x 251 frames = 225,900 frames: about 1.3-1.6 h (cartpole) and about 4.8 h (ball_in_cup) on this CPU; about 30 KB per frame, about 6.8 GB per dataset (cartpole smoke measurement).
- A GPU would only speed up rendering (hardware EGL); SAC does not need it.

## Open
- Hypothesis candidate X not confirmed; `approved: false`. The full SAC training and the collection were not run (smoke only: 6 episodes, acceptance `smoke_not_judged`).
- The selftest of this folder is the shared one (`lehami/dmc_selftest.py`); the collection stages are covered by the `--smoke` run, not by unit tests.
- Rendering backend: MUJOCO_GL=egl; on a GPU pod install libegl1 and libgl1-mesa-dri (osmesa needs libosmesa6).

## Mid-band remedy (user decision 2026-12-05; deviation from the spec's 10k snapshot interval)
Reason (reported from the pod run): no snapshot of the 10k-interval SAC run had an eval return in [200, 600] (SAC went from about 0 to about 980 between two snapshots), so `bands.mid.band_missed` was true.
- Config: `agent.snapshot_window_env_steps` (new, optional `[lo, hi]`, null = all; `agent.snapshot_every_env_steps` is the existing interval option, 10000 = the original run) and a new section `mid_remedy: {agent_dir: agent_fine, snapshot_every_env_steps: 1000, snapshot_window_env_steps: null}`. The `agent:` section keeps describing the original run (10000).
- Code: `lehami/dmc_sac.py` (`train_agent(..., snapshot_window_env_steps, legacy_rng_every_env_steps)`; `last.pt` now also stores the numpy / torch RNG state so a resume continues exactly), `lehami/dmc_collect.py` (`--remediate-mid`, `remediate_mid`, `compare_runs`, `plan_for`, `policy_source`).
- What `--remediate-mid` does: (1) SAC again with agent seed 0 into `outputs/agent_fine` (snapshot every 1000 env steps, 10 noise-free eval episodes each, same eval seeds). Actor.forward draws torch noise even for the deterministic action, so an evaluation advances torch's generator; evaluations at env steps that are not multiples of 10000 restore the generator, so the finer run draws the same random numbers as the old one (reproduction is then expected only up to CPU floating-point determinism). (2) The eval returns at the shared 10k marks are compared with the old run and written to `stages/mid_remedy.json` (`reproduction_at_shared_marks`: per mark old / new / abs diff, `max_abs_diff`, `identical`); this is reported either way. (3) `assign_policies` on the finer snapshots with the same rule (all snapshots in [200, 600], 300 episodes split evenly). None in the band: `status: band_missed` is written, the band is not widened, the dataset is not touched, exit code 3. (4) Otherwise the old mid episodes (frames, work files, meta copy, old manifest, old stage files, old results.json) are moved to `outputs/dataset/_superseded_mid/` (not deleted, not hashed into the manifest) and the 300 mid episodes (same ids and reset seeds as before) are played from the finer snapshots (noise std 0.1). Early / late episodes are kept. (5) manifest (new sha256s, split rebuilt with the same split seed; the early / late split and the mid split are compared with the old one and the booleans are stored) and check; acceptance recomputed; `results.json` rewritten with a `mid_remedy` section.
- Provenance in `manifest.json`: `policy_source` (per band: run directory and snapshot env steps; snapshot interval of each run), `mid_remedy` (the record above), per-episode `snapshot_dir`.
- Checked on CPU only with tiny settings: normal smoke, remedy smoke that ends in `band_missed` (exit 3), and a remedy smoke with a widened band on a scratch copy of the cartpole config (apply path: old mid files moved, mid episodes re-collected, new manifest, check ok, early / late and mid split unchanged, eval return at the shared mark identical). The widened-band copy was test-only and was deleted. The real run was not run locally.

## 2026-12-05 (experimenter B2): checks of the mid remedy
- CPU smoke of the apply path (scratch copy of `outputs_smoke`, mid band set to [-1, 1] in a scratch config only, `--smoke --remediate-mid`): SAC rerun with 500-step snapshots, reproduction at the shared marks identical, mid episodes 2 and 3 moved to `dataset/_superseded_mid/` and re-collected from `agent_fine`, manifest `policy_source` = `{mid: {agent_fine: [500, 1000]}, late: {agent: [2000]}}`, early / late split and mid split unchanged, exit code 0. The scratch copy was outside the repository.
- `snapshot_window_env_steps` caveat: evaluations outside the window are skipped, so torch's generator is not advanced at the old run's 10k marks outside the window and the run no longer reproduces the 10k run. The remedy config keeps it null (all 300 snapshots).
