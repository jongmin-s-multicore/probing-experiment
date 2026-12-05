"""CPU-only focused tests: python -m unittest lehami.test_planning_timing."""

import unittest
from unittest.mock import patch

import numpy as np
import torch

from lehami import benchmarks, eval_metrics


class SubPlanner:
    device = torch.device("cpu")

    def plan(self, obs_0, obs_g, actions=None):
        return torch.zeros(len(obs_0["visual"]), 1, 1), None


class OuterPlanner:
    def __init__(self):
        self.sub_planner = SubPlanner()
        self.is_success = np.zeros(2, dtype=bool)

    def plan(self, obs_0, obs_g, actions=None):
        self.sub_planner.plan(obs_0, obs_g)
        self.is_success[0] = True
        self.sub_planner.plan(obs_0, obs_g)


class Workspace:
    def __init__(self):
        self.state_0 = [0, 1]
        self.planner = OuterPlanner()

    def perform_planning(self):
        obs = {"visual": torch.zeros(2, 1)}
        self.planner.plan(obs, obs)
        return {"final_eval/success_rate": 0.5}


class TimingTests(unittest.TestCase):
    def test_thread0_full_batch_after_success_and_restoration(self):
        workspace = Workspace()
        original_workspace_method = Workspace.perform_planning
        with patch.object(benchmarks.time, "perf_counter", side_effect=[1.0, 1.1, 2.0, 2.3]):
            with benchmarks.recorded_planning_times(Workspace) as timing:
                metrics = workspace.perform_planning()
                episodes = {"success": np.array([True, False])}
                info = benchmarks.add_planning_times(metrics, episodes, timing)
        self.assertIs(Workspace.perform_planning, original_workspace_method)
        self.assertNotIn("plan", vars(workspace.planner.sub_planner))
        self.assertEqual(episodes["planning_call_count"], [2, 2])
        self.assertEqual(episodes["planning_completed_slot_call_count"], [1, 0])
        self.assertAlmostEqual(episodes["planning_amortized_ms"][0], 200.0)
        self.assertAlmostEqual(episodes["planning_amortized_ms"][1], 200.0)
        self.assertAlmostEqual(metrics["mean_planning_amortized_ms"], 200.0)
        self.assertEqual(metrics["final_eval/success_rate"], 0.5)
        self.assertIn("not episode latency", info["definition"])

    def test_restoration_on_failure_and_reject_partial_batch(self):
        workspace = Workspace()
        original = Workspace.perform_planning
        workspace.state_0 = [0, 1, 2]
        with self.assertRaisesRegex(ValueError, "full fixed-order"):
            with benchmarks.recorded_planning_times(Workspace):
                workspace.perform_planning()
        self.assertIs(Workspace.perform_planning, original)
        self.assertNotIn("plan", vars(workspace.planner.sub_planner))

    def test_standalone_planner(self):
        class StandaloneWorkspace:
            state_0 = [0, 1]

            def __init__(self):
                self.planner = SubPlanner()

            def perform_planning(self):
                obs = {"visual": torch.zeros(2, 1)}
                return self.planner.plan(obs, obs)

        with patch.object(benchmarks.time, "perf_counter", side_effect=[1.0, 1.2]):
            with benchmarks.recorded_planning_times(StandaloneWorkspace) as timing:
                StandaloneWorkspace().perform_planning()
        self.assertAlmostEqual(timing["totals"][0], 100.0)
        self.assertEqual(timing["calls"], [1, 1])
        self.assertEqual(timing["completed_calls"], [0, 0])

    def test_alpha_summary_accepts_old_results(self):
        from lehami.alpha_sweep import _planning_timing_summary

        self.assertEqual(_planning_timing_summary({"episodes": {"success": [1]}}), {})
        data = {
            "episodes": {"success": [1], "planning_amortized_ms": [2.0], "planning_call_count": [1]},
            "metrics": {"mean_planning_amortized_ms": 2.0},
            "planning_timing": {"definition": "amortized"},
        }
        summary = _planning_timing_summary(data)
        self.assertEqual(summary["episodes"]["planning_amortized_ms"], [2.0])
        self.assertNotIn("success", summary["episodes"])
        self.assertEqual(summary["mean_planning_amortized_ms"], 2.0)

    def test_nondefault_cuda_device_is_synchronized(self):
        with patch.object(torch.cuda, "synchronize") as synchronize:
            eval_metrics.synchronize_planning_device(torch.device("cuda:2"))
            eval_metrics.synchronize_planning_device(torch.device("cpu"))
        synchronize.assert_called_once_with(torch.device("cuda:2"))

    def test_open_loop_unequal_batches(self):
        class Model:
            history = 1

            def encode_tokens(self, obs):
                z = torch.zeros(len(obs), 1, 1)
                return z, z

        def batch(size):
            return {"obs": torch.zeros(size, 2, 1), "actions": torch.zeros(size, 2, 1)}

        def plan(model, zk, zv, kg, vg, horizon, action_dim, **kwargs):
            return torch.zeros(len(zk), horizon, action_dim), {}

        def terminal(model, zk, zv, actions, *args):
            return torch.zeros(len(actions))

        times = []
        with patch.object(eval_metrics, "cem_mpc_plan", side_effect=plan), \
             patch.object(eval_metrics, "_terminal_goal_mse", side_effect=terminal), \
             patch.object(eval_metrics.time, "perf_counter", side_effect=[1.0, 1.06, 2.0, 2.06]):
            metrics = eval_metrics.evaluate_mpc_suite(
                Model(), [batch(2), batch(1)], horizon=1, num_random=1,
                device=torch.device("cpu"), episode_planning_ms=times,
            )
        self.assertEqual(len(times), 3)
        for actual, expected in zip(times, [30, 30, 60]):
            self.assertAlmostEqual(actual, expected)
        self.assertAlmostEqual(metrics["mpc_planning_ms_per_batch"], 60)
        self.assertAlmostEqual(metrics["mpc_planning_amortized_ms_per_episode"], 40)
        self.assertEqual(metrics["mpc_num_episodes"], 3)


if __name__ == "__main__":
    unittest.main()
