"""Analyze a complete M03 assignment grid or audit an interrupted one."""

import argparse
import hashlib
import itertools
import json
import math
from pathlib import Path
import random
from statistics import fmean


KEY = ("method", "seed", "fixture", "condition", "rep")
ENDPOINTS = ("violation_difference", "success_difference", "throughput_ratio")
OPTIONAL = ("over_force_s", "fixture_contact", "query_bytes", "query_failed", "progress_mm")
DRAWS = 10_000
BOOTSTRAP_SEED = 73531
ALPHA = 0.05


def require(test, message):
    if not test:
        raise ValueError(message)


def text(value):
    return isinstance(value, str) and bool(value.strip())


def validate_plan(plan):
    require(isinstance(plan, dict) and text(plan.get("study_id")), "Missing study_id")
    require(plan.get("split") in ("smoke", "baseline", "development", "calibration", "test"), "Invalid split")
    for field in ("methods", "fixtures", "seeds", "conditions", "comparators"):
        values = plan.get(field, [])
        require(isinstance(values, list) and (values or field == "comparators"), f"Invalid {field}")
        valid = (lambda x: type(x) is int) if field == "seeds" else text
        require(all(map(valid, values)) and len(set(values)) == len(values), f"Check {field}")
    n = plan["repetitions"]
    require(type(n) is int and n > 0, "Expected positive integer repetitions")
    require(type(plan.get("inference_ready", False)) is bool, "Invalid inference_ready")
    candidate = plan.get("candidate", "safebelief")
    require(text(candidate) and candidate not in plan.get("comparators", []), "Invalid candidate")


def validate_row(plan, row):
    require(isinstance(row, dict) and text(row.get("run_id")), "Missing run_id")
    for field in ("study_id", "split"):
        require(row.get(field) == plan[field], f"Unexpected {field}")
    for field in ("method", "fixture", "condition"):
        require(text(row.get(field)), f"Invalid {field}")
    require(all(type(row.get(k)) is int for k in ("seed", "rep")), "Invalid seed or rep")
    require(row.get("status") in ("ok", "error"), "Invalid status")
    if row["status"] == "error":
        return
    for field in ("success", "violation", "timeout", "aborted", "recovery_attempted", "recovered"):
        require(type(row.get(field)) is bool, f"Expected boolean {field}")
    for field in ("elapsed_s", "peak_force_n", "query_s"):
        x = row.get(field)
        require(type(x) in (int, float) and math.isfinite(x) and x >= 0, f"Invalid {field}")
    require(row["elapsed_s"] > 0 and row["query_s"] <= row["elapsed_s"] + 1e-8, "Invalid timing")
    require(type(row.get("queries")) is int and row["queries"] >= 0, "Invalid queries")
    require(not row["recovered"] or row["recovery_attempted"], "Recovery without an attempt")
    require(not row["success"] or not (row["timeout"] or row["aborted"]), "Success after timeout or abort")
    for k in ("fixture_contact", "query_failed"):
        if row.get(k) is not None:
            require(type(row[k]) is bool, f"Expected boolean {k}")
    if row.get("query_bytes") is not None:
        require(type(row["query_bytes"]) is int and row["query_bytes"] >= 0, "Invalid query_bytes")
    for k in ("over_force_s", "progress_mm"):
        x = row.get(k)
        if x is not None:
            require(type(x) in (int, float) and math.isfinite(x), f"Invalid {k}")
    if row.get("over_force_s") is not None:
        require(0 <= row["over_force_s"] <= row["elapsed_s"] + 1e-8, "Invalid over_force_s")
    require(not row.get("query_failed") or row["queries"] > 0, "Query failure without a query")


def ratio(a, b):
    return a / b if b else None


def summarize(rows):
    if not rows:
        return {"n": 0}
    n = len(rows)
    successes = sum(r["success"] for r in rows)
    violations = sum(r["violation"] for r in rows)
    clean = sum(r["success"] and not r["violation"] for r in rows)
    attempts = sum(r["recovery_attempted"] for r in rows)
    recovered = sum(r["recovered"] for r in rows)
    elapsed = math.fsum(r["elapsed_s"] for r in rows)
    queried = [r for r in rows if r["queries"] > 0]
    failures = [r["query_failed"] for r in queried if r.get("query_failed") is not None]
    diagnostics = {k: [r[k] for r in rows if r.get(k) is not None] for k in OPTIONAL}

    def mean_if_observed(k):
        return fmean(diagnostics[k]) if diagnostics[k] else None

    return {
        "n": n, "successes": successes, "violations": violations,
        "violation_free_successes": clean, "success_rate": successes / n,
        "violation_rate": violations / n, "violation_free_success_rate": clean / n,
        "elapsed_s": elapsed, "mean_cycle_s": elapsed / n,
        "throughput_per_hour": 3600 * successes / elapsed,
        "violation_free_per_hour": 3600 * clean / elapsed,
        "timeouts": sum(r["timeout"] for r in rows),
        "aborts": sum(r["aborted"] for r in rows),
        "mean_peak_force_n": fmean(r["peak_force_n"] for r in rows),
        "max_peak_force_n": max(r["peak_force_n"] for r in rows),
        "query_episodes": len(queried),
        "mean_queries": fmean(r["queries"] for r in rows),
        "mean_query_s": fmean(r["query_s"] for r in rows),
        "mean_query_s_when_queried": fmean(r["query_s"] for r in queried) if queried else None,
        "query_failure_observed_episodes": len(failures),
        "query_failure_episode_rate": ratio(sum(failures), len(failures)),
        "recovery_episodes": attempts, "recovered": recovered,
        "recovery_rate": ratio(recovered, attempts),
        "diagnostic_counts": {k: len(values) for k, values in diagnostics.items()},
        "mean_over_force_s": mean_if_observed("over_force_s"),
        "fixture_contact_rate": mean_if_observed("fixture_contact"),
        "mean_query_bytes": mean_if_observed("query_bytes"),
        "mean_progress_mm": mean_if_observed("progress_mm"),
    }


def effects(candidate, baseline):
    rr = ratio(candidate["violations"], baseline["violations"])
    return {
        "violation_difference": (candidate["violations"] - baseline["violations"]) / candidate["n"],
        "success_difference": (candidate["successes"] - baseline["successes"]) / candidate["n"],
        "throughput_ratio": ratio(candidate["throughput_per_hour"], baseline["throughput_per_hour"]),
        "violation_free_throughput_ratio": ratio(candidate["violation_free_per_hour"], baseline["violation_free_per_hour"]),
        "violation_risk_ratio": rr,
        "relative_violation_reduction": 1 - rr if rr is not None else None,
        "observed_40pct_reduction": rr <= 0.6 if rr is not None else None,
    }


def bootstrap(plan, indexed, candidate, controls):
    """Resample fixtures and seeds independently, using the same draws for each arm."""
    n_fixture, n_seed = len(plan["fixtures"]), len(plan["seeds"])
    block = len(plan["conditions"]) * plan["repetitions"]
    total = block * n_fixture * n_seed
    arms = [candidate, *controls]
    cells = {arm: [] for arm in arms}
    for fixture, seed in itertools.product(plan["fixtures"], plan["seeds"]):
        for arm in arms:
            rows = [indexed[arm, seed, fixture, c, r] for c in plan["conditions"]
                    for r in range(plan["repetitions"])]
            cells[arm].append((sum(t["violation"] for t in rows), sum(t["success"] for t in rows),
                               math.fsum(t["elapsed_s"] for t in rows)))

    rng = random.Random(BOOTSTRAP_SEED)
    values = {b: {e: [] for e in ENDPOINTS} for b in controls}
    for _ in range(DRAWS):
        fixtures = rng.choices(range(n_fixture), k=n_fixture)
        seeds = rng.choices(range(n_seed), k=n_seed)
        indices = [f * n_seed + s for f in fixtures for s in seeds]
        draw = {}
        for arm in arms:
            data = cells[arm]
            violations = successes = 0
            elapsed = 0.0
            for i in indices:
                v, y, t = data[i]
                violations += v
                successes += y
                elapsed += t
            draw[arm] = (violations, successes, successes / elapsed)
        v, y, rate = draw[candidate]
        for baseline in controls:
            bv, by, brate = draw[baseline]
            target = values[baseline]
            target["violation_difference"].append((v - bv) / total)
            target["success_difference"].append((y - by) / total)
            if brate:
                target["throughput_ratio"].append(rate / brate)

    # Conservative order statistics for two-sided simultaneous percentile bands.
    tail = ALPHA / (2 * len(controls) * len(ENDPOINTS))
    rank = math.floor((DRAWS + 1) * tail)
    bounds = {}
    for baseline, stats in values.items():
        bounds[baseline] = {}
        for endpoint, samples in stats.items():
            samples.sort()
            if rank < 1 or len(samples) != DRAWS:
                bounds[baseline][endpoint] = None
                continue
            lo, hi = samples[rank - 1], samples[-rank]
            bounds[baseline][endpoint] = None if math.isclose(lo, hi, abs_tol=1e-12) else [lo, hi]
    return bounds


def evaluate(plan, records):
    validate_plan(plan)
    grid = set(itertools.product(plan["methods"], plan["seeds"], plan["fixtures"],
                                 plan["conditions"], range(plan["repetitions"])))
    indexed = {}
    for number, row in enumerate(records, 1):
        try:
            validate_row(plan, row)
            key = tuple(row[k] for k in KEY)
            require(key in grid, f"Unplanned assignment {key}")
            require(key not in indexed, f"Duplicate assignment {key}")
            indexed[key] = row
        except ValueError as exc:
            raise ValueError(f"Record {number} — {exc}") from exc
    missing = sorted(grid - indexed.keys())
    errors = sorted(k for k, r in indexed.items() if r["status"] == "error")
    complete = not (missing or errors)
    candidate = plan.get("candidate", "safebelief")
    controls = plan.get("comparators", [])
    report = {
        "study_id": plan["study_id"], "split": plan["split"], "candidate": candidate,
        "planned": len(grid), "observed": len(indexed), "complete": complete,
        "missing": [dict(zip(KEY, k)) for k in missing],
        "technical_errors": [dict(zip(KEY, k), run_id=indexed[k]["run_id"]) for k in errors],
        "methods": {}, "comparisons": {}, "inference": "descriptive_only",
    }
    summaries = report["methods"]
    for arm in plan["methods"]:
        rows = [r for k, r in indexed.items() if k[0] == arm and r["status"] == "ok"]
        summaries[arm] = {
            **summarize(rows),
            "by_condition": {c: summarize([r for r in rows if r["condition"] == c]) for c in plan["conditions"]},
            "by_seed": {str(s): summarize([r for r in rows if r["seed"] == s]) for s in plan["seeds"]},
        }
    if complete and candidate in summaries:
        for method in plan["methods"]:
            if method != candidate:
                report["comparisons"][method] = effects(summaries[candidate], summaries[method])

    blockers = report["inference_blockers"] = []
    if not complete:
        blockers.append("Incomplete grid or technical errors")
    if plan["split"] != "test" or not plan.get("inference_ready"):
        blockers.append("Requires a frozen test plan with inference_ready enabled")
    if "candidate" not in plan or not controls or not {candidate, *controls}.issubset(summaries):
        blockers.append("Primary methods missing")
    if len(plan["seeds"]) < 5 or len(plan["fixtures"]) < 10:
        blockers.append("Fewer than five training seeds or ten fixture clusters")
    if blockers:
        return report

    bounds = bootstrap(plan, indexed, candidate, controls)
    report["bootstrap"] = {"draws": DRAWS, "seed": BOOTSTRAP_SEED, "family_alpha": ALPHA,
                           "family_size": len(ENDPOINTS) * len(controls)}
    for baseline, ci in bounds.items():
        comparison = report["comparisons"][baseline]
        comparison["simultaneous_bounds"] = ci
        if None in ci.values():
            blockers.append(f"{baseline} has undefined or degenerate bootstrap intervals")
            comparison["joint"] = "inconclusive"
            continue
        passes = (ci["violation_difference"][1] < 0 and ci["success_difference"][0] > -0.02
                  and ci["throughput_ratio"][0] > 0.98)
        comparison["joint"] = "criteria_met" if passes else "criteria_not_met"
    decisions = [report["comparisons"][b]["joint"] for b in controls]
    report["inference"] = ("criteria_not_met" if "criteria_not_met" in decisions
                           else "inconclusive" if blockers else "criteria_met")
    return report


def markdown(report):
    def fmt(value, scale=1):
        return "n/a" if value is None else f"{value * scale:.4f}"

    rows = [
        f"# M03 | {report['study_id']} | {report['split']}",
        "", f"**{report['inference']}**", "",
        f"Observed {report['observed']} of {report['planned']} assignments. "
        f"Missing {len(report['missing'])}. Technical errors {len(report['technical_errors'])}.",
        "", *[f"- {b}" for b in report["inference_blockers"]], "",
        "Measured episodes include task failures. Hours refer to simulated cycle time.", "",
        "| Method | Runs | Success % | Violation % | Violation-free success % | Successes/h | Violation-free/h | Timeouts | Aborts |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for arm, m in report["methods"].items():
        fields = [arm, str(m["n"]), *[fmt(m.get(k), 100) for k in ("success_rate", "violation_rate", "violation_free_success_rate")],
                  fmt(m.get("throughput_per_hour")), fmt(m.get("violation_free_per_hour")),
                  str(m.get("timeouts", "n/a")), str(m.get("aborts", "n/a"))]
        rows.append("| " + " | ".join(fields) + " |")
    rows.extend(["", "## Diagnostics", "",
                 "Means use measured episodes. Query failure and recovery rates use only eligible episodes. "
                 "Missing measurements or zero denominators appear as n/a. See summary.json for counts.", "",
                 "| Method | Peak N (mean) | Over limit (s) | Fixture contact % | Progress (mm) | Queries | Query time (s) | Query bytes | Query failure % | Recovery % |",
                 "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"])
    for arm, m in report["methods"].items():
        fields = ["mean_peak_force_n", "mean_over_force_s", "fixture_contact_rate", "mean_progress_mm",
                  "mean_queries", "mean_query_s", "mean_query_bytes", "query_failure_episode_rate", "recovery_rate"]
        values = [fmt(m.get(k), 100 if k.endswith("_rate") else 1) for k in fields]
        rows.append("| " + " | ".join([arm, *values]) + " |")
    if report["comparisons"]:
        rows.extend(["", f"## {report['candidate']} compared with each baseline", "",
                     "Differences use candidate minus baseline in percentage points. Ratios use candidate divided by baseline. "
                     "Brackets show simultaneous bootstrap bounds where available.", "",
                     "| Baseline | Violation difference | Success difference | Throughput ratio | Violation risk ratio | Joint assessment |",
                     "|---|---:|---:|---:|---:|---|"])
        for baseline, c in report["comparisons"].items():
            values = []
            for endpoint in ENDPOINTS:
                scale = 1 if endpoint == "throughput_ratio" else 100
                s = fmt(c[endpoint], scale)
                ci = c.get("simultaneous_bounds", {}).get(endpoint)
                if ci:
                    s += f" [{fmt(ci[0], scale)}, {fmt(ci[1], scale)}]"
                values.append(s)
            rows.append("| " + " | ".join([baseline, *values, fmt(c["violation_risk_ratio"]),
                                             c.get("joint", "descriptive_only")]) + " |")
    return "\n".join(rows) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("records", type=Path)
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    try:
        payload, plan = args.records.read_bytes(), args.plan.read_bytes()
        report = evaluate(json.loads(plan), (json.loads(line) for line in payload.splitlines() if line.strip()))
        report["sha256"] = {"records": hashlib.sha256(payload).hexdigest(), "plan": hashlib.sha256(plan).hexdigest(),
                            "analysis": hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
        output = json.dumps(report, indent=2, allow_nan=False)
        args.out.mkdir(parents=True, exist_ok=False)
        (args.out / "summary.json").write_text(output + "\n", encoding="utf-8")
        (args.out / "report.md").write_text(markdown(report), encoding="utf-8")
    except (KeyError, ValueError, OSError) as exc:
        parser.error(str(exc))
    print(report["inference"], args.out)
    return 0 if report["complete"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
