"""Verify per-episode evidence, pairing and failures before producing an analysis."""
import hashlib
import json
import math
import subprocess
import sys
import uuid

from analyze import validate_row
from control import Scorer
from study import (HERE, assignments, checkpoint, digest, encode, journal, panel_plan,
                   read, require, require_freeze, save, weights_key)


def close_initial(a, b):
    # Only roundoff-scale state variation is allowed. This is not a test of outcomes.
    if a.keys() != b.keys():
        return False
    for field in a:
        if field == "reset_steps":
            if a[field] != b[field]:
                return False
        elif len(a[field]) != len(b[field]) or any(
                not math.isclose(x, y, abs_tol=1e-5 if field != "policy" else 1e-3, rel_tol=1e-5)
                for x, y in zip(a[field], b[field])):
            return False
    return True


def check_trace(row, attempt, initial, cfg):
    samples = [json.loads(line) for line in (attempt / "trace.jsonl").read_bytes().splitlines()]
    require(len(samples) == row["ticks"] and len(samples) <= 149, "Trace length differs")
    reset_s = initial["reset_steps"] / 120
    expected = reset_s + len(samples) / 15 + cfg["scoring"]["turnaround_s"]
    require(math.isclose(row["elapsed_s"], expected, abs_tol=1e-7), "Cycle time mismatch")
    views = read(attempt / "views.json")
    if row["overhead_failed"]:
        require(views["overhead"]["xy_m"] is None and not samples and row["aborted"] and not row["success"],
                "Invalid registration abort")
        return
    require(samples, "No action record")
    scorer = Scorer(cfg["scoring"], 1 / 120, initial["held_pos"][2] - initial["fixed_pos"][2])
    queries = 0
    for t, s in enumerate(samples, 1):
        require(t == s["step"] and len(s["wrist_fixture_n"]) == 8, "Missing physics data")
        require(not scorer.aborted and not scorer.success, "Command after terminal state")
        scorer.add(s["wrist_fixture_n"], s["xy_m"], s["z_m"], s["tilt_deg"])
        require(s["violation"] == scorer.violation and s["dwell"] == scorer.dwell, "Trace scoring mismatch")
        queries += int(s["mode"] == "query")
    require((row["success"], row["aborted"], row["violation"]) ==
            (scorer.success, scorer.aborted, scorer.violation), "Terminal metrics mismatch")
    require(row["timeout"] == (not scorer.success and not scorer.aborted)
            and (not row["timeout"] or len(samples) == 149), "Incorrect task deadline")
    require(math.isclose(row["query_s"], queries / 15) and row["queries"] == int(queries > 0)
            and queries <= cfg["sensing"]["query_steps"], "Invalid query clock")
    require(row["query_bytes"] == views.get("reply", {}).get("rgbd_bytes", 0), "Payload mismatch")
    require(math.isclose(row["peak_force_n"], scorer.peak)
            and math.isclose(row["over_force_s"], scorer.above / 120), "Force mismatch")


def audit(root, plan):
    panel = plan["panel"]
    cfg = read(root / "study.json")["config"]
    base = root / panel / "episodes"
    records, issues, starts, models = [], [], {}, {}
    planned = {c["run_id"]: c for c in assignments(plan)}
    unexpected = {p.parent.name for p in base.glob("*/result.json")} - set(planned)
    require(not unexpected, f"Unplanned episodes {sorted(unexpected)}")
    for name, case in planned.items():
        folder = base / name
        receipt = folder / "result.json"
        if not receipt.is_file():
            if folder.exists():
                records.append(dict(**case, status="error"))
            continue
        row = read(receipt)
        require(all(row.get(k) == v for k, v in case.items()), f"Assignment mismatch {name}")
        validate_row(plan, row)
        require(row["status"] == "ok", f"Invalid receipt {name}")
        key = weights_key(panel, case["seed"], case["method"])
        if key not in models:
            models[key] = checkpoint(root, key)[1]
        require(row["checkpoint"] == models[key], f"Wrong model {name}")
        attempt = folder / row["attempt"]
        require(attempt.resolve().parent == folder.resolve(), "Attempt path escaped episode")
        paths = {f.relative_to(attempt).as_posix() for f in attempt.rglob("*") if f.is_file()}
        require(paths == set(row["sha256"]) and {"trace.jsonl", "views.json", "initial.json"} <= paths,
                f"Missing or unindexed evidence {name}")
        for path, sha in row["sha256"].items():
            require(digest(attempt / path) == sha, f"Evidence changed in {name} / {path}")
        initial = read(attempt / "initial.json")
        check_trace(row, attempt, initial, cfg)
        pair = (case["seed"], case["fixture"], case["condition"], case["rep"])
        other = starts.setdefault(pair, (initial, row))
        if not close_initial(initial, other[0]):
            issues.append(dict(run_id=name, reason="unmatched_physics_reset"))
        if panel != "baseline":
            for key in ("overhead_failed", "wrist_missing"):
                if row[key] != other[1][key]:
                    issues.append(dict(run_id=name, reason="unmatched_" + key))
            for key in ("start_reference", "disagreement_m"):
                a, b = row.get(key), other[1].get(key)
                if a is not None and b is not None:
                    delta = math.dist(a, b) if key == "start_reference" else abs(a - b)
                    if delta > 0.0005:
                        issues.append(dict(run_id=name, reason="unmatched_" + key))
        if any(p.is_dir() and p.name != row["attempt"] for p in folder.iterdir()):
            issues.append(dict(run_id=name, reason="previous_technical_attempt"))
        records.append(row)
    # The two arms share policy, initial evidence and trigger until the reply.
    by_case = {(r["seed"], r["fixture"], r["condition"], r["rep"]): r for r in records
               if r["method"] == "wait" and r["status"] == "ok"}
    for r in records:
        if r["method"] != "safebelief" or r["status"] != "ok":
            continue
        w = by_case.get((r["seed"], r["fixture"], r["condition"], r["rep"]))
        if w and (w["queries"] != r["queries"] or w["query_s"] != r["query_s"]
                  or w.get("query_start_tick") != r.get("query_start_tick")):
            issues.append(dict(run_id=r["run_id"], reason="unmatched_delay_control"))
    return records, issues


def report(root, cfg, panel):
    plan = panel_plan(root, cfg, panel)
    lock = require_freeze(root, cfg) if panel == "test" else None
    rows, issues = audit(root, plan)
    directory = root / panel / "reports" / uuid.uuid4().hex
    directory.mkdir(parents=True, exist_ok=False)
    plan["inference_ready"] = bool(lock and lock["inference_ready"] and not issues)
    save(directory / "plan.json", plan)
    save(directory / "audit.json", {"issues": issues, "paired_validation": "failed" if issues else "no_discrepancy",
                                    "freeze": lock, "evidence_sha256": hashlib.sha256(encode(rows).encode()).hexdigest()})
    records = directory / "records.jsonl"
    with records.open("x", encoding="utf8") as output:
        for row in rows:
            output.write(encode(row) + "\n")
    print("Report directory", directory, flush=True)
    if issues:
        journal(root, "audit_failed", panel=panel, issue_count=len(issues))
        print("Pairing or retry issues. Only descriptive statistics are eligible. See audit.json.")
    code = subprocess.call([sys.executable, str(HERE / "analyze.py"), str(records), "--plan",
                            str(directory / "plan.json"), "--out", str(directory / "analysis")])
    if (directory / "analysis/summary.json").is_file() and issues:
        path = directory / "analysis/report.md"
        path.write_text("> Pairing or retry audit failed. Descriptive only. See ../audit.json.\n\n" +
                        path.read_text(encoding="utf8"), encoding="utf8")
    journal(root, "report", panel=panel, report_dir=directory.relative_to(root).as_posix(),
            status=code, issues=len(issues))
    return 2 if issues else code
