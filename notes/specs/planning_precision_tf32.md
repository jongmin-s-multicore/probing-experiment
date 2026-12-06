# Change request: planning precision switch (TF32) — 2026-12-06

Approved by the user 2026-12-06 ~12:45 KST ("yes approve all"): all planning of 024 and 028-039 runs with TF32 matmuls,
for both models (DINO-WM and LeHami). Already-finished fp32 planning units are re-run (no mixing of fp32 and TF32
planning within the program). Training, evaluate and rollout_long are NOT changed.

Evidence (diagnostic, notes/log.md 2026-12-06 ~12:40 KST): trained 028 vision_only predictor, batch 300 forward, A100:
fp32 2051 ms, TF32 927 ms (2.21x), output relative difference vs fp32 4.84e-4.

## Requirements
1. New config key, top level: `planning_precision: tf32 | fp32`. Missing key = fp32 (old behaviour). Set it to `tf32` in the
   configs of 024, 028, 029, 030, 031, 032, 033, 034, 035, 036, 037, 038, 039 (main run; smoke may inherit).
2. Effect: in every process that runs a planning-type unit — plan (all arms incl. default / tuned / wallclock / ratio /
   search / eval / random control if it uses the model), efficiency (timing), 031 search / evaluate_selected / efficiency,
   024 plan / untrained / baseline — set, before any model is built or loaded:
   `torch.backends.cuda.matmul.allow_tf32 = (p == "tf32")` and `torch.backends.cudnn.allow_tf32 = (p == "tf32")`.
   For train / evaluate / rollout_long units keep torch defaults (unchanged behaviour).
   Runners involved: lehami/experiment.py (024), lehami/dinowm_runner.py + dinowm_eval.py (028), lehami/dmc_runner.py
   (029, 030, 033, 034, 038, 039), lehami/pusht_runner.py (032, 035, 036, 037), lehami/pusht_tune.py (031). Units run as
   subprocesses (`--unit`), so the setting must be applied inside the unit process.
3. Record it: every planning-type unit json gets `"planning_precision": "<value>"` plus the actual
   `torch.backends.cuda.matmul.allow_tf32` value; results.json provenance carries it too.
4. Do NOT modify thread0/. Do not change any other setting. No new dependencies.
5. Selftests: extend the existing selftests (or add a small one) to check that a planning unit process has allow_tf32 True
   when the config says tf32, False for fp32 / missing, and that train units are unaffected. Run all selftests that exist
   for these runners locally (CPU is fine) and report the commands and results.
6. Do not run anything on the pod and do not commit; the main session reviews the diff, commits and deploys.
   Write a short summary of the change to experiments/028_b1_dinowm_pusht/CHANGES.md (append) and list changed files.
