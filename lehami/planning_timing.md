# Planning timing

`episodes.planning_amortized_ms` is the sum, for each participating slot, of
the synchronized wall time of each planner call divided by that call's batch
size. It is **not** per-episode wall-clock latency. CUDA synchronization uses
the planner's device before and after the call; CPU uses `perf_counter`.

For thread0, the timed boundary is the MPC sub-planner's `plan` call (or the
top-level `plan` for a non-MPC planner). It includes preprocessing, logging,
and evaluator/simulator work performed *inside* that call, but excludes MPC
outer evaluation, final evaluation, and setup. This is not GPU kernel time.
The existing MPC passes the full, fixed-order batch to its sub-planner even
after a slot succeeds; it masks actions only afterward. Those completed slots
are therefore charged too. `planning_call_count` and
`planning_completed_slot_call_count` record participation and calls after
prior success respectively. All lists follow the final episode order.

The synthetic open-loop path times only `cem_mpc_plan`, after encoding and
before evaluation/simulation. Its `mpc_planning_ms_per_batch` remains available;
`mpc_planning_amortized_ms_per_episode` is the mean of the episode values.
These two paths time different boundaries and are not directly comparable.

New stage outputs include timing; the standard runner collects them in
`results.json`, as does the alpha-sweep summary. Existing stage files remain
readable and are not backfilled: resumed/skipped stages retain their old
results. The thread0 instrumentation assumes the existing full, fixed-order
batch and one workspace per process; a different planner that reorders slots
requires explicit episode-index tracking.

Focused CPU-only test command: `python -m unittest lehami.test_planning_timing`.
It uses fake planners, deterministic mocked clock values, and a mocked CUDA
synchronization; it does not execute a GPU workload or use external data.
