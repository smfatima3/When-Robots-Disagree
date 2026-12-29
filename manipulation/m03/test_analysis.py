"""Synthetic invariants only. No simulator outputs are generated or shipped."""

import itertools
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

if __package__:
    from .analyze import evaluate, markdown
else:
    from analyze import evaluate, markdown


def make_grid(*, full=False):
    plan = {
        "study_id": "unit", "split": "test" if full else "development",
        "methods": ["ppo", "safebelief"], "seeds": list(range(5 if full else 1)),
        "fixtures": [f"f{i}" for i in range(10 if full else 1)],
        "conditions": ["nominal", "offset"], "repetitions": 1,
        "candidate": "safebelief", "comparators": ["ppo"], "inference_ready": full,
    }
    rows = []
    for method, seed, fixture, condition in itertools.product(
            plan["methods"], plan["seeds"], plan["fixtures"], plan["conditions"]):
        rows.append({
            "study_id": plan["study_id"], "split": plan["split"], "method": method,
            "seed": seed, "fixture": fixture, "condition": condition, "rep": 0, "status": "ok",
            "success": True, "violation": False, "timeout": False, "aborted": False,
            "peak_force_n": 0.0, "queries": 0, "query_s": 0, "elapsed_s": 2.0,
            "recovery_attempted": False, "recovered": False, "run_id": "unit",
        })
    return plan, rows


class TestAnalysis(unittest.TestCase):
    def test_ppo_only_baseline(self):
        plan, rows = make_grid()
        plan.update(split="baseline", methods=["ppo"], comparators=[])
        result = evaluate(plan, [dict(r, split="baseline") for r in rows if r["method"] == "ppo"])
        self.assertTrue(result["complete"])
        self.assertEqual(result["inference"], "descriptive_only")
        self.assertEqual(result["comparisons"], {})

    def test_charged_time_and_safe_success(self):
        plan, rows = make_grid()
        rows[0].update(violation=True)
        rows[2].update(elapsed_s=4, queries=1, query_s=1, recovery_attempted=True, recovered=True)
        rows[3].update(success=False, timeout=True, elapsed_s=6)
        result = evaluate(plan, rows)
        self.assertEqual(result["inference"], "descriptive_only")
        candidate = result["methods"]["safebelief"]
        self.assertEqual(candidate["throughput_per_hour"], 360)
        self.assertEqual(candidate["mean_query_s"], 0.5)
        self.assertEqual(candidate["recovery_rate"], 1)
        self.assertEqual(candidate["timeouts"], 1)
        self.assertEqual(result["methods"]["ppo"]["violation_free_per_hour"], 900)
        comp = result["comparisons"]["ppo"]
        self.assertEqual(comp["throughput_ratio"], 0.2)
        self.assertEqual(comp["violation_free_throughput_ratio"], 0.4)
        self.assertEqual(comp["success_difference"], -0.5)
        self.assertEqual(comp["violation_difference"], -0.5)
        self.assertTrue(comp["observed_40pct_reduction"])
        self.assertIn("-50.0000", markdown(result))

    def test_diagnostic_denominators(self):
        plan, rows = make_grid()
        rows[0].update(query_failed=False, query_bytes=0)
        rows[2].update(queries=2, query_failed=True, query_bytes=300, progress_mm=-2, query_s=0.8,
                       fixture_contact=True, over_force_s=0.1)
        rows[3].update(queries=0, query_failed=False, query_bytes=0, progress_mm=10, over_force_s=0)
        result = evaluate(plan, rows)
        candidate = result["methods"]["safebelief"]
        self.assertEqual(candidate["query_failure_episode_rate"], 1)
        self.assertEqual(candidate["mean_query_bytes"], 150)
        self.assertEqual(candidate["mean_progress_mm"], 4)
        self.assertEqual(candidate["mean_over_force_s"], 0.05)
        self.assertEqual(candidate["fixture_contact_rate"], 1)
        self.assertEqual(candidate["diagnostic_counts"]["fixture_contact"], 1)
        baseline = result["methods"]["ppo"]
        for k in ("query_failure_episode_rate", "recovery_rate", "mean_query_s_when_queried",
                  "fixture_contact_rate", "mean_over_force_s"):
            self.assertIsNone(baseline[k])
        self.assertEqual(baseline["mean_query_bytes"], 0)
        self.assertIn("n/a", markdown(result))

    def test_audit_missing_errors_and_duplicates(self):
        plan, rows = make_grid()
        with self.assertRaisesRegex(ValueError, "Duplicate assignment"):
            evaluate(plan, rows + rows[:1])
        rows[0].update(status="error")
        report = evaluate(plan, rows[:1] + rows[2:3])
        self.assertFalse(report["complete"])
        self.assertEqual(len(report["missing"]), 2)
        self.assertEqual(len(report["technical_errors"]), 1)
        self.assertEqual(report["comparisons"], {})
        self.assertEqual(report["methods"]["ppo"]["n"], 0)
        self.assertIn("Technical errors 1", markdown(report))

    def test_invalid_measurements(self):
        plan, rows = make_grid()
        for change in ({"rep": 1}, {"elapsed_s": 0}, {"success": "false"}, {"timeout": True},
                       {"query_s": 3}, {"seed": False}, {"peak_force_n": float("nan")},
                       {"split": "test"}, {"fixture": "other"}, {"recovered": True},
                       {"progress_mm": float("inf")}, {"over_force_s": 3}, {"query_bytes": -1},
                       {"query_failed": True}, {"fixture_contact": 1}):
            with self.subTest(change=change), self.assertRaises(ValueError):
                evaluate(plan, [dict(rows[0], **change)] + rows[1:])

    def test_small_and_degenerate_panels(self):
        plan, rows = make_grid()
        plan.update(inference_ready=True, split="test")
        for row in rows:
            row.update(split="test")
        self.assertEqual(evaluate(plan, rows)["inference"], "descriptive_only")
        plan, rows = make_grid(full=True)
        for row in rows:
            row["success"] = row["seed"] != 2 and row["fixture"] != "f1"
            row["violation"] = row["condition"] == "offset" and row["seed"] == 0
        result = evaluate(plan, rows)
        self.assertEqual(result["inference"], "inconclusive")
        self.assertIsNone(result["comparisons"]["ppo"]["simultaneous_bounds"]["violation_difference"])
        for row in rows:
            row.update(violation=False, success=False)
        comp = evaluate(plan, rows)["comparisons"]["ppo"]
        for k in ("violation_risk_ratio", "observed_40pct_reduction", "throughput_ratio"):
            self.assertIsNone(comp[k])

    def test_safety_improvement_cannot_cover_lost_productivity(self):
        plan, rows = make_grid(full=True)
        for r in rows:
            offset = r["condition"] == "offset"
            if r["method"] == "ppo":
                r["violation"] = offset or (r["seed"] + int(r["fixture"][1:])) % 2 == 0
                r["success"] = not offset or r["fixture"] in ("f0", "f1")
            else:
                r["elapsed_s"] = 20.0
        result = evaluate(plan, rows)
        bounds = result["comparisons"]["ppo"]["simultaneous_bounds"]
        self.assertLess(bounds["violation_difference"][1], 0)
        self.assertGreater(bounds["success_difference"][0], 0)
        self.assertLess(bounds["throughput_ratio"][1], 0.98)
        self.assertEqual(result["inference"], "criteria_not_met")

    def test_cli_rejects_overwrite_and_marks_missing(self):
        plan, rows = make_grid()
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            (d / "plan.json").write_text(json.dumps(plan), encoding="utf-8")
            (d / "rows.jsonl").write_text(json.dumps(rows[0]) + "\n", encoding="utf-8")
            cmd = [sys.executable, "-B", Path(__file__).with_name("analyze.py"), d / "rows.jsonl",
                   "--plan", d / "plan.json", "--out", d / "report"]
            self.assertEqual(subprocess.run(cmd, capture_output=True).returncode, 2)
            output = d / "report" / "summary.json"
            original = output.read_bytes()
            self.assertEqual(len(json.loads(original)["missing"]), 3)
            (d / "rows.jsonl").write_text("\n".join(map(json.dumps, rows)), encoding="utf-8")
            self.assertEqual(subprocess.run(cmd, capture_output=True).returncode, 2)
            self.assertEqual(output.read_bytes(), original)


if __name__ == "__main__":
    unittest.main()
