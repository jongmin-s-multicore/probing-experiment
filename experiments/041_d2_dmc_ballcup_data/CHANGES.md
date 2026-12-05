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
