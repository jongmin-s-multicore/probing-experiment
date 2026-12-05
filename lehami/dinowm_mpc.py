"""thread0's MPC with a fixed success-check schedule (spec 4.2), for the ``tuned`` arm of experiments 028 / 032-037.

Import only with thread0 on ``sys.path`` (``benchmarks.use_thread0``); hydra reaches it through ``_target_``.

Differences to ``planning.mpc.MPCPlanner`` (thread0 itself is not changed; this is a subclass with its own ``plan``):

1. ``PlanWorkspace.__init__`` overwrites ``sub_planner.horizon`` and ``n_taken_actions`` with ``goal_H``; ``plan``
   re-applies the arm's values (``arm_horizon``, ``arm_n_taken``) first.
2. Success is only counted at executed-action counts that are multiples of ``check_every`` (5, 10, ..., 50). With
   ``n_taken_actions`` k, a check point inside a chunk is evaluated on the prefix of the executed actions (replayed
   from the start state by the evaluator); a check point at the end of the chunk uses the chunk's own evaluation.
3. With ``k == check_every`` and ``H == k`` it does what ``MPCPlanner.plan`` does (the runner uses the original
   class for such an arm).
"""
from __future__ import annotations

import numpy as np
import torch
from planning.mpc import MPCPlanner
from utils import slice_trajdict_with_t


class PeriodicCheckMPCPlanner(MPCPlanner):
    def __init__(self, *args, check_every=5, arm_horizon=None, arm_n_taken=None, **kwargs):
        super().__init__(*args, **kwargs)
        self.check_every = int(check_every)
        self.arm_horizon = arm_horizon
        self.arm_n_taken = arm_n_taken
        self.check_log = []  # (iteration, executed actions, check points evaluated)

    def plan(self, obs_0, obs_g, actions=None):
        if self.arm_horizon is not None:
            self.sub_planner.horizon = int(self.arm_horizon)
        if self.arm_n_taken is not None:
            self.n_taken_actions = int(self.arm_n_taken)
        k = self.n_taken_actions
        n_evals = obs_0["visual"].shape[0]
        self.is_success = np.zeros(n_evals, dtype=bool)
        self.action_len = np.full(n_evals, np.inf)
        init_obs_0, init_state_0 = self.evaluator.get_init_cond()

        cur_obs_0 = obs_0
        memo_actions = None
        while not np.all(self.is_success) and self.iter < self.max_iter:
            self.sub_planner.logging_prefix = f"plan_{self.iter}"
            actions, _ = self.sub_planner.plan(obs_0=cur_obs_0, obs_g=obs_g, actions=memo_actions)
            taken_actions = actions.detach()[:, :k]
            self._apply_success_mask(taken_actions)
            memo_actions = actions.detach()[:, k:]
            self.planned_actions.append(taken_actions)

            action_so_far = torch.cat(self.planned_actions, dim=1)
            self.evaluator.assign_init_cond(obs_0=init_obs_0, state_0=init_state_0)
            logs, successes, e_obses, e_states = self.evaluator.eval_actions(
                action_so_far, self.action_len, filename=f"plan{self.iter}", save_video=True
            )
            executed = (self.iter + 1) * k
            points = [c for c in range(self.check_every, executed + 1, self.check_every) if c > executed - k]
            for c in points:
                if c == executed:
                    succ = successes
                else:  # a check point inside this chunk: the state after c executed actions
                    _, succ, _, _ = self.evaluator.eval_actions(
                        action_so_far[:, :c], None, filename=f"plan{self.iter}_check{c}", save_video=False
                    )
                new_successes = succ & ~self.is_success
                self.is_success = self.is_success | succ
                self.action_len[new_successes] = c
            self.check_log.append((self.iter, executed, points))

            logs = {f"{self.logging_prefix}/{key}": v for key, v in logs.items()}
            logs.update({"step": self.iter + 1})
            self.wandb_run.log(logs)
            self.dump_logs(logs)

            e_final_obs = slice_trajdict_with_t(e_obses, start_idx=-1)
            cur_obs_0 = e_final_obs
            self.evaluator.assign_init_cond(obs_0=e_final_obs, state_0=e_states[:, -1])
            self.iter += 1
            self.sub_planner.logging_prefix = f"plan_{self.iter}"

        planned_actions = torch.cat(self.planned_actions, dim=1)
        self.evaluator.assign_init_cond(obs_0=init_obs_0, state_0=init_state_0)
        return planned_actions, self.action_len
