"""Exercise the episode loop on CPU with explicit doubles, never as experiment evidence."""
import json
from pathlib import Path
import tempfile
import unittest

try:
    import torch
except ImportError:
    torch = None

from collect import check_trace
from collect import report
from bundle import bundle
from evaluate import episode
from study import HERE, assignments, digest, initialize, make_plan, read, save


class Player:
    is_rnn = True

    def reset(self):
        self.calls = 0

    def init_rnn(self):
        self.initialized = True

    def get_batch_size(self, obs, number):
        assert obs.shape == (1, 24) and number == 1

    def obs_to_torch(self, obs):
        return obs

    def get_action(self, obs, is_deterministic):
        assert self.initialized and is_deterministic
        self.calls += 1
        return torch.zeros(1, 7)


class Rig:
    def reset(self):
        pass

    def read(self, view, directory, tag):
        return {"xy_m": [0.6, 0.0], "rgbd_bytes": 5, "reason": None}


class SimDouble:
    max_episode_length = 150
    physics_dt, step_dt = 1/120, 1/15

    def __init__(self):
        self.rig = Rig()
        self.frames = []
        self.n = 0

    def prepare(self, position, seed):
        self.obs = torch.zeros(1, 24)
        self.obs[0, 2] = 0.03
        self.obs[0, 4] = 1
        self.obs[0, 19] = 0.6
        self.noisy_fingertip_pos = torch.tensor([[0.6, 0, 0.05]])
        return self.obs, dict(held_pos=[0.6, 0, 0.03], fixed_pos=[0.6, 0, 0], ema_factor=[0.05], reset_steps=60)

    def geometry(self):
        return (0.0, 0.03 if self.n < 6 else 0.0, 0.0)

    def change_frame(self, old, new):
        self.frames.append(new)
        return self.obs

    def tick(self, command, override):
        self.actions = torch.tensor([command])
        self.n += 1
        return self.obs, [[1.0, 0.0]] * 8


@unittest.skipUnless(torch is not None, "Optional CPU PyTorch integration check")
class RuntimeTests(unittest.TestCase):
    def test_receipts_report_archive_and_tampering(self):
        cfg = read(HERE / "experiment.json")
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "synthetic"
            initialize(root, cfg)
            model = root / "training/smoke/dummy"
            model.parent.mkdir(parents=True)
            model.write_bytes(b"unit test, no model")
            save(model.parent / "complete.json",
                 dict(path=model.relative_to(root).as_posix(), sha256=digest(model)))
            plan = read(root / "smoke/plan.json")
            for case in assignments(plan):
                target = root / "smoke/episodes" / case["run_id"]
                attempt = target / "fixture"
                attempt.mkdir(parents=True)
                row = episode(SimDouble(), Player(), cfg, plan, case, attempt)
                hashes = {p.name: digest(p) for p in attempt.iterdir()}
                save(target / "result.json", dict(**row, **case, status="ok", attempt=attempt.name,
                                                sha256=hashes, checkpoint=digest(model)))
            self.assertEqual(report(root, cfg, "smoke"), 0)
            folder = next((root / "smoke/reports").iterdir())
            bundle(root, "smoke", folder.name, root / "test.zip")
            with self.assertRaises(FileExistsError):
                bundle(root, "smoke", folder.name, root / "test.zip")
            (attempt / "trace.jsonl").write_text("")
            with self.assertRaisesRegex(ValueError, "Evidence changed"):
                report(root, cfg, "smoke")

    def test_paired_replies_and_replay(self):
        cfg = read(HERE / "experiment.json")
        plan = make_plan(cfg, "synthetic", "smoke")
        for case in assignments(plan):
            with tempfile.TemporaryDirectory() as tmp:
                path = Path(tmp)
                env, player = SimDouble(), Player()
                row = episode(env, player, cfg, plan, case, path)
                check_trace(row, path, read(path / "initial.json"), cfg)
                self.assertTrue(row["success"])
                self.assertEqual(player.calls, 10)
                self.assertAlmostEqual(row["elapsed_s"], 1.5 + 10/15)
                arm = case["method"]
                self.assertEqual(row["query_reply"], {"force": "none", "wait": "masked",
                                                      "safebelief": "accepted"}[arm])
                self.assertEqual(len(env.frames), 2 if arm == "safebelief" else 1)
                self.assertEqual(row["queries"], int(arm != "force"))
                self.assertEqual(row["query_bytes"], 5 if arm != "force" else 0)
                trace = [json.loads(line) for line in (path / "trace.jsonl").read_text().splitlines()]
                self.assertEqual(sum(t["mode"] == "query" for t in trace), 0 if arm == "force" else 3)

    def test_abort_and_timeout(self):
        cfg = read(HERE / "experiment.json")
        plan = make_plan(cfg, "synthetic", "smoke")
        for failure in ("blind", "timeout"):
            with tempfile.TemporaryDirectory() as tmp:
                path = Path(tmp)
                env = SimDouble()
                if failure == "blind":
                    env.rig.read = lambda *args: {"xy_m": None, "reason": "marker_missing"}
                else:
                    env.geometry = lambda: (0, 0.01, 0)
                row = episode(env, Player(), cfg, plan, next(assignments(plan)), path)
                check_trace(row, path, read(path / "initial.json"), cfg)
                self.assertFalse(row["success"])
                self.assertEqual(row["aborted"], failure == "blind")
                self.assertEqual(row["ticks"], 0 if failure == "blind" else 149)


if __name__ == "__main__":
    unittest.main()
