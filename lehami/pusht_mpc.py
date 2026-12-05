"""MPC planner of experiments 031-037 (Push-T arms): the success-check schedule of ``PeriodicCheckMPCPlanner`` plus an
explicit ``warm_start`` switch.

Import only with thread0 on ``sys.path`` (``benchmarks.use_thread0``); hydra reaches it through ``_target_``.

Why a subclass: ``lehami.dinowm_mpc.PeriodicCheckMPCPlanner.plan`` always hands the unexecuted rest of the last plan
(``actions[:, k:]``) to the next CEM as its initial mean. Grid settings with ``warm_start: false`` and H > k (031 c02)
must not get it. With ``warm_start`` false the sub-planner is called with ``actions=None``. With H == k the rest is
empty, so both values behave the same. The effective values read back from the planner object after thread0's
``PlanWorkspace`` has overwritten horizon and ``n_taken_actions`` with ``goal_H`` are stored in ``LAST``.
"""
from __future__ import annotations

from typing import Any, Dict

from lehami.dinowm_mpc import PeriodicCheckMPCPlanner

LAST: Dict[str, Any] = {}


class WarmStartMPCPlanner(PeriodicCheckMPCPlanner):
    def __init__(self, *args, warm_start=True, **kwargs):
        super().__init__(*args, **kwargs)
        self.warm_start = bool(warm_start)
        if not self.warm_start:
            warm = self.sub_planner.plan

            def cold(obs_0, obs_g, actions=None):
                return warm(obs_0=obs_0, obs_g=obs_g, actions=None)

            self.sub_planner.plan = cold  # instance attribute; benchmarks.recorded_planning_times wraps and restores it

    def plan(self, obs_0, obs_g, actions=None):
        LAST.clear()
        try:
            return super().plan(obs_0, obs_g, actions)
        finally:  # read after the call, i.e. after PlanWorkspace's own overwrite and this class's re-application
            LAST.update(
                horizon=int(self.sub_planner.horizon), n_taken_actions=int(self.n_taken_actions),
                check_every=int(self.check_every), warm_start=self.warm_start, max_iter=None if self.max_iter == float("inf") else int(self.max_iter),
                num_samples=int(self.sub_planner.num_samples), topk=int(self.sub_planner.topk),
                opt_steps=int(self.sub_planner.opt_steps), iterations_run=int(self.iter),
                check_log=[[int(i), int(e), [int(c) for c in pts]] for i, e, pts in self.check_log],
            )
