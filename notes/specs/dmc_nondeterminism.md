# DMC planning: why two plan runs of the same unit differ (code reading, 2026-12-06 ~21:45 KST)

Status: the cause is NOT identified by reading. No per-episode state that the runner loop carries over, and that a re-plan or a
repeat would not reproduce, was found. What the diag runs show is consistent with bit-level (ulp) numerical differences between
separately built pieces, amplified by the closed-loop CEM; that is an inference (estimate), not shown. A stage-wise bit check
(`lehami/diag_dmc_stages.py`, below) is the next step. Nothing here changes a runner.

## Facts from diag033 (59b7ec3, GPU2)

- probe: the first CEM call of init seed 1000 repeated 5 times on ONE built adapter / goal / context: bit-identical.
- isolated: two `unit_plan` calls in one process (each builds env, model, goal, context itself) on seeds 1000-1002: the first
  executed action already differs for all three seeds (first_divergence_step 0); returns 10.29/17.83/12.66 vs 93.05/14.47/17.96.
- sequence (original order, 20 seeds): mean 40.84 vs the original run's 29.84; first 3 = 24.55/45.09/20.99 vs 26.75/27.98/31.32.
- The original unit's own 20 returns span 7.0 to 108.9, so a spread of this size between runs is not by itself a regression.

Two of the diag record's fields were artefacts of the script, not of the runs (fixed in the script, no result affected):
`diag_dmc_replan.env_report()` was called before `planning_precision.apply`, hence `allow_tf32_matmul: false` (torch default);
`apply` itself ran before every probe / `unit_plan` (diag_dmc_replan.run_once, probe), so TF32 matmul WAS on during the runs.
The per-run `planning_precision: null` is because `dmc_runner.unit_plan` does not put that key in its result (`run_unit` adds it,
dmc_runner.py:~660); it says nothing about the flags. The fixed script records the env after apply (`env_after_planning_precision_apply`).

## Everything the first plan of an episode reads (file:line, current tree)

| Input | Where | Reset per episode / per build? | Randomness |
|---|---|---|---|
| CEM noise | `dmc_mpc.py:76` `torch.randn(..., generator=generator, device=...)`, the only random call in the CEM | generator is new per episode: `dmc_mpc.py:284` `generator_for(plan_seed, init_seed)` (`:264-267`, seeded by `plan_seed*1_000_003+init_seed`, on the planning device) | the generator is passed to the only `randn`; no `normal` / `multinomial` / `np.random` / `random` in dmc_mpc.py, in `LeHamiAdapter`, or in the rollout |
| initial mean / sigma | `dmc_mpc.py:72-74`: `mu = zeros` (first plan: `mu_init` None, `:300` `mu_next` None), `sigma = var_scale` | yes | none |
| elite selection | `dmc_mpc.py:79-83` `argsort(cost)[:topk]`, `mean`, `std` | yes | deterministic given the cost values |
| planner object | `dmc_mpc.py:283` `CemPlanner(...)` | new per episode | none |
| model forward | `lehami/models/lehami_world_model.py` `rollout` `:441-455`, predictor | model fixed | `dropout` default 0.0 and `model.eval()` (`dmc_mpc.py:103`, `evaluate.py:86`); no noise in the forward |
| model weights | `dmc_runner.py:376-380` `load_lehami` -> `evaluate.load_model` (`evaluate.py:68-87`) | rebuilt in every `unit_plan` (`dmc_runner.py:574`) | the constructor draws random `nn.Parameter`s from the global RNG, but `load_checkpoint_state` (`lehami_world_model.py:779-785`) loads every non-encoder tensor and raises on missing / unexpected keys, so nothing random survives; encoder weights come from the DINOv2 hub download (`benchmarks.py:284-307`), frozen and put in eval by the model's `train()` override (`:729-732`) |
| frames | `dmc_mpc.py:285-286` `env.reset(seed)`, `env.render()`; `dmc_data.normalize_frames` (`:54-58`) | per episode | none in preprocessing; `transforms.Resize(224)` on a 224 frame is the identity |
| goal | `dmc_runner.py:575` `adapter.goal(goal_frame)` once per unit; `load_goal` reads goal.png | once per `unit_plan` | none |
| env RNG | `dmc_env.py:109` `env.task.random.seed(seed)` then `:110` `env.reset()`; `suite.load(task_kwargs={"random": 0})` `:85` | per episode; the cartpole `initialize_episode` draws only from `task.random`, so the initial state is a function of the seed | physics has no noise; `reset_context` resets `qacc_warmstart` |
| renderer | `dmc_env.py:136` `physics.render` (EGL) | new env per unit | no randomness; GPU rasterisation, believed deterministic (estimate) |
| global RNG | `dmc_runner.py:550` `set_seed(seed)` once per `unit_plan` (`train.py:109`) | per unit | not read by the planning loop (the generator is explicit) |
| online statistics / caches | adapter: none (`rollout_seconds` counter only); model: no running normalisation in the predictor; no `torch.compile`; `cudnn.benchmark` / `deterministic` / `use_deterministic_algorithms` / `CUBLAS_WORKSPACE_CONFIG` are set nowhere in `lehami/` | n/a | see "GPU nondeterminism" |

Carry-over across episodes inside the runner loop (`run_episodes`, `dmc_mpc.py:351`): the same `adapter`, `goal`, `env` object. The
adapter and goal hold no mutable planning state; the env is reset. The re-plan / diag paths call the same `unit_plan` and
`run_episode`, so they reproduce all of it. The only thing they do not reproduce is the 17 earlier episodes of the full 20-seed
loop; `--sequence` in diag_dmc_replan adds that.

Because the probe is bit-identical while two `unit_plan` calls are not, the difference must lie in something the probe does NOT
repeat: building the env and rendering (`make_env`, `reset`, `render`), loading the model, encoding the goal. The probe built each
of these once and reused it for all 5 repeats; it only repeated `adapter.context` and the CEM.

## Candidate causes (ranked by how well they fit; none confirmed)

1. Bit-level differences in a separately built piece, amplified: any ulp difference in goal tokens, the first context, or the
   model-load path changes `cost`, hence the elite set and `mu[0]`, hence the first action; the closed loop then diverges. Sources:
   TF32 matmuls (on during planning, `planning_precision: tf32`) with cuBLAS / cuDNN algorithm choice that may depend on the
   per-call allocator / workspace state (`CUBLAS_WORKSPACE_CONFIG` unset; a second job, 026 training, shares GPU2).
2. The rendered first frame differs between env builds (EGL context state). Checked by the `frame` hash in diag_dmc_stages.
3. The DINOv2 hub encoder: SDPA kernel selection can depend on shape / memory state (`diag` records the SDP flags).

## GPU nondeterminism in this path

`torch.use_deterministic_algorithms`, `cudnn.deterministic`, `cudnn.benchmark` (default off), `CUBLAS_WORKSPACE_CONFIG` are not set;
TF32 is on (matmul and cuDNN) in planning units; SDPA flash / mem-efficient kernels may be selected by shape; `argsort` / `std` on
elite sets amplify any difference. A fixed generator removes sampling noise only.

## DINO-WM 029 / 030 and Push-T

- DINO-WM DMC (029/030): the same `run_episode` / `CemPlanner` / `generator_for` path, only the adapter differs
  (`DinoWmAdapter`, `dmc_mpc.py:~160-240`); no extra random call in it (it calls `wm.eval()` and `replace_actions_from_z`). The same
  open question applies.
- Push-T (thread0 planner through `benchmarks.run_planning`): different mechanism. thread0's CEM draws its samples from the GLOBAL
  generator (`thread0/planning/cem.py:100` `torch.randn(...)` without `generator=`), seeded once by `plan.seed(cfg["seed"])`
  (`utils.seed`, `plan.py:462`); with 50 pairs in one batch, each pair's samples depend on the batch size, the pair's slot and the
  call order. A 6-pair re-plan therefore draws different samples than the original 50-pair run by construction, independent of GPU
  numerics; and the same ulp amplification applies. Push-T re-plans are illustrations (already noted in qualitative.json).

## Proposed minimal fix (NOT applied to any runner)

For the qualitative tools only (re-plan / diag), set before CUDA init `CUBLAS_WORKSPACE_CONFIG=:4096:8` and call
`torch.use_deterministic_algorithms(True, warn_only=True)` (+ optionally `planning_precision: fp32`), which the `--deterministic` /
`--fp32` flags of the two diag scripts already do. That can make a re-plan repeatable with itself; it cannot make it equal the original
run (which ran with TF32 and without these flags), and it cannot be made to without changing the runners. So even with the fix the right
reading of a DMC re-plan is: a plan of the same policy from the same start, one sample from the closed-loop distribution; compare
distributions (the original unit's 20 returns), not single episodes. If the stage check points to the renderer or the encoder, the fix
is specific (e.g. fix the SDPA backend, render once and reuse); decide after the stage check.

## Check that would prove it (to run on the pod, GPU, a few minutes; I did not run anything)

1. Where it first differs: `MUJOCO_GL=egl CUDA_VISIBLE_DEVICES=2 python -m lehami.diag_dmc_stages --experiment experiments/033_s1_cartpole_upgrade1 --out /workspace/diag033_stages`
   (4 fresh builds in one process; sha256 of frame / weights / goal / context / context_x / plan / plan_x). The first stage with
   `distinct > 1` is the location; `plan_x` equal while `plan` differs means the CEM is fine and an input differs.
2. Whether determinism flags remove it: the same with `--deterministic` and with `--fp32` (separate `--out`). Success = every stage `distinct == 1`.
3. End to end: `python -m lehami.diag_dmc_replan ... --repeat 2 --deterministic` should give identical returns between repeats and
   first_divergence_step None for all seeds.
CPU variant: with `DMC_STUB_ENCODER=1`, `CUDA_VISIBLE_DEVICES=` and the `outputs_smoke` of an experiment, step 1 runs on CPU if dm_control is
installed (it is not in lab07 here, so I did not run it); on CPU the stages are expected to be bit-identical, which would show the GPU path is the source.
