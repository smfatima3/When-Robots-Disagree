"""CPU checks only. No synthetic record from these checks is eligible for publication."""
import copy
import tempfile
import unittest
from pathlib import Path

from collect import check_trace, close_initial, report
from control import Scorer, Supervisor, hold
from inspect_runs import failures
from m03 import select_final, train_cmd
from study import (HERE, PANELS, TASK, assignments, initialize, journal, load, make_plan, read,
                   require_freeze, save, validate)


CFG = read(HERE / "experiment.json")


def inputs(z=0.030):
    obs = [0.001, 0.0, z, 0.0, 1.0, 0.0, 0.0] + [0.0] * 17
    obs[19] = z / 0.05
    return obs, [0.0] * 7


def supervisor(arm):
    return Supervisor(arm, CFG["sensing"], [0.606, 0], [0.6, 0])


class StudyTests(unittest.TestCase):
    def test_grid_and_disjoint_fixtures(self):
        poses = set()
        for panel, expected in zip(PANELS, [3, 80, 300, 1000, 4000]):
            plan = make_plan(CFG, "trial", panel)
            values = list(assignments(plan))
            self.assertEqual(len(set(c["run_id"] for c in values)), expected)
            ids = {tuple(p) for p in plan["positions"].values()}
            self.assertFalse(poses & ids)
            poses |= ids
            self.assertFalse(plan["inference_ready"])
            self.assertEqual(len({c["scene_seed"] for c in values}), len(ids) * plan["repetitions"])
        self.assertNotEqual(plan["positions"], make_plan(CFG, "revision", "test")["positions"])

    def test_guard_invalid_batch(self):
        cfg = copy.deepcopy(CFG)
        cfg["num_envs"] = 6
        with self.assertRaises(ValueError):
            validate(cfg)

    def test_launch_and_checkpoint(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            cmd = train_cmd(base, CFG, 17, "ppo")
            self.assertIn(TASK, cmd)
            self.assertIn("env.task.contact_penalty_scale=0.0", cmd)
            self.assertIn("env.task.contact_penalty_scale=0.2", train_cmd(base, CFG, 17, "force"))
            nn = base / "logs/rl_games/Forge/test/nn"
            nn.mkdir(parents=True)
            for name in ("Forge.pth", "last_Forge_ep_20_rew_10.pth", "last_Forge_ep_200_rew__-2._.pth"):
                (nn / name).touch()
            self.assertEqual(select_final(base, 200).name, "last_Forge_ep_200_rew__-2._.pth")
            with self.assertRaises(ValueError):
                select_final(base, 150)

    def test_frozen_inputs_and_failure_index(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "v1"
            initialize(root, CFG)
            self.assertEqual(load(root), CFG)
            with self.assertRaises(FileNotFoundError):
                require_freeze(root, CFG)
            with self.assertRaises(FileExistsError):
                save(root / "study.json", {})
            journal(root / "development", "begin", run_id="a", attempt="1")
            journal(root / "development", "technical_error", run_id="a", attempt="1", error="IOError")
            journal(root / "development", "begin", run_id="b", attempt="2")
            log = list(failures(root))
            self.assertEqual(len(log), 2)
            self.assertTrue(log[-1]["unresolved"])
            (root / "study.json").write_text("{}")
            with self.assertRaises(ValueError):
                load(root)

    def test_matching(self):
        self.assertTrue(close_initial({"p": [0.]}, {"p": [1e-6]}))
        self.assertFalse(close_initial({"p": [0.]}, {"p": [1e-3]}))

    def test_incomplete_reports_retain_failures(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "incomplete"
            initialize(root, CFG)
            self.assertEqual(report(root, CFG, "smoke"), 2)
            self.assertEqual(list(failures(root))[-1]["status"], 2)
            summary = read(next((root / "smoke").glob("reports/*/analysis/summary.json")))
            self.assertEqual(len(summary["missing"]), 3)
            self.assertFalse(summary["complete"])

    def test_wait_masks_reply_with_same_cost(self):
        obs, command = inputs()
        for arm in ("wait", "safebelief"):
            s = supervisor(arm)
            for n in range(3):
                mode, target = s.decide(obs, command, 10 - n, 0.1)
                self.assertEqual(mode, "query")
                self.assertEqual(target, hold(obs))
            fresh = s.deliver({"xy_m": [0.6, 0], "rgbd_bytes": 99}, False)
            self.assertEqual(s.query_steps, 3)
            self.assertEqual(s.query_bytes, 99)
            self.assertEqual(fresh, [0.6, 0] if arm == "safebelief" else None)
            self.assertEqual(s.decide(obs, command, 7, 0.1)[0], "policy")

    def test_no_query_for_harmless_or_out_of_bounds(self):
        obs, command = inputs()
        s = Supervisor("safebelief", CFG["sensing"], [0, 0], [0.001, 0])
        self.assertEqual(s.decide(obs, command, 9, 0.1)[0], "policy")
        obs, command = inputs(0.055)
        obs[13] = 9.0
        self.assertEqual(supervisor("safebelief").decide(obs, command, 9, 0.1)[0], "policy")

    def test_approach_and_retraction(self):
        obs, command = inputs()
        s = supervisor("safebelief")
        command[2] = 1
        self.assertEqual(s.decide(obs, command, 9, 0.1)[0], "policy")
        command[2] = 0
        self.assertEqual(s.decide(obs, command, 3, 0.1)[0], "policy")
        self.assertEqual(s.decide(obs, command, 4, 0.1)[0], "query")
        with self.assertRaises(RuntimeError):
            s.deliver({}, False)

    def test_faults_and_bound_on_retries(self):
        obs, command = inputs()
        for point, drop, reason in (([0.6, 0], True, "dropped"), ([1, 2], False, "outlier"), (None, False, "missing")):
            s = supervisor("safebelief")
            for i in range(3):
                s.decide(obs, command, 10-i, 0.1)
            self.assertIsNone(s.deliver({"xy_m": point, "rgbd_bytes": 100}, drop))
            self.assertEqual(s.reply, reason)
            self.assertEqual(s.reference, [0.606, 0])
        obs[13] = 9
        s = supervisor("recovery")
        modes = [s.decide(obs, command, 100-i, 0.1)[0] for i in range(100)]
        self.assertEqual(modes.count("unload"), 6)

    def test_dwell_load_and_stop(self):
        s = Scorer(CFG["scoring"], 1/120, 0.02)
        for _ in range(5):
            s.add([[2, 0]] * 8, 0, -0.003, 0)
        self.assertFalse(s.success)
        for _ in range(4):
            s.add([[2, 0]] * 8, 0, 0.0005, 4)
        self.assertFalse(s.success)
        s.add([[13, 0]] * 4 + [[1, 0]] * 4, 0, 0, 0)
        self.assertTrue(s.success and s.violation)
        with self.assertRaises(ValueError):
            s.add([[float("nan"), 0]], 0, 0, 0)
        s = Scorer(CFG["scoring"], 1/120, 0.02)
        s.add([[2, 1]], 0, 0, 0)
        self.assertTrue(s.violation)
        s.add([[31, 0]], 0, 0, 0)
        self.assertTrue(s.aborted and not s.success)

    def test_cross_step_violation_and_clock(self):
        s = Scorer(CFG["scoring"], 1/120, 0.025)
        s.add([[1, 0]] * 6 + [[13, 0]] * 2, .03, .02, 0)
        self.assertFalse(s.violation)
        s.add([[13, 0]] * 2 + [[1, 0]] * 6, .03, .02, 0)
        self.assertTrue(s.violation)
        metrics = s.finish(supervisor("ppo"), 1/15, .5)
        self.assertAlmostEqual(metrics["elapsed_s"], .5 + 1 + 2/15)
        self.assertTrue(metrics["timeout"])
        self.assertFalse(metrics["success"])


if __name__ == "__main__":
    unittest.main()
