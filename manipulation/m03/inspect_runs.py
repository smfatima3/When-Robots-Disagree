"""Inspect saved episode evidence and build a durable index of failed or interrupted work."""
import argparse
from collections import Counter
import json
import math
from pathlib import Path
import uuid

from study import PANELS, assignments, digest, encode, read, require, save


def events(path):
    if path.is_file():
        with path.open("rb") as source:
            for i, line in enumerate(source, 1):
                try:
                    yield json.loads(line)
                except ValueError:
                    yield {"event": "incomplete_journal_line", "line": i}


def failures(root):
    for panel in ("", *PANELS):
        folder = root / panel
        ongoing = {}
        for event in events(folder / "events.jsonl"):
            kind = event["event"]
            if kind in {"begin", "started"}:
                ongoing[event.get("attempt", event.get("work"))] = event
            else:
                ongoing.pop(event.get("attempt", event.get("work")), None)
            if (kind in {"command_failed", "technical_error", "audit_failed", "incomplete_journal_line"}
                    or event.get("code") or event.get("issues") or event.get("status")):
                yield dict(event, panel=panel or event.get("panel"))
        for event in ongoing.values():
            yield dict(event, panel=panel, unresolved=True)
        if not panel:
            continue
        for path in sorted((folder / "episodes").glob("*/result.json")):
            row = read(path)
            views = read(path.parent / row["attempt"] / "views.json")
            for view, data in views.items():
                if data.get("reason"):
                    yield dict(panel=panel, run_id=row["run_id"], event="camera_rejection",
                               view=view, reason=data["reason"])


def calibration(root):
    """Audit RGB-D estimates before injecting faults and summarize observed forces."""
    import numpy as np
    from vision import replay
    data = []
    base = root / "calibration"
    for case in assignments(read(base / "plan.json")):
        path = base / "episodes" / case["run_id"] / "result.json"
        if not path.is_file():
            continue
        row = read(path)
        directory = path.parent / row["attempt"]
        truth = read(directory / "initial.json")["fixed_pos"][:2]
        metrics = {}
        for key, meta in read(directory / "views.json").items():
            raw = directory / meta["file"]
            require(raw.resolve().is_relative_to(directory.resolve()), "Invalid frame path")
            require(digest(raw) == row["sha256"][meta["file"]], "Frame changed")
            with np.load(raw, allow_pickle=False) as image:
                result = replay(**image)
            require(result["reason"] == meta["reason"] and result["xy_m"] == meta["xy_m"],
                    f"Image replay failed in {case['run_id']}")
            xy = result["xy_m"]
            metrics[key] = {"reason": result["reason"],
                            "error_mm": 1000 * math.dist(xy, truth) if xy is not None else None}
        data.append(dict(**case, views=metrics, peak_force_n=row["peak_force_n"], fixture_peak_n=row["fixture_peak_n"],
                         success=row["success"], violation=row["violation"], query_reply=row["query_reply"]))
    require(data, "No calibration runs")
    summary = {}
    for view in ("overhead", "wrist", "reply"):
        captures = [r["views"][view] for r in data if view in r["views"]]
        errors = [v["error_mm"] for v in captures if v["error_mm"] is not None]
        summary[view] = {"captures": len(captures), "valid": len(errors),
                         "p95_error_mm": float(np.percentile(errors, 95)) if errors else None}
    return {"per_view": summary, "replies": dict(Counter(r["query_reply"] for r in data)),
            "planned": sum(1 for _ in assignments(read(base / "plan.json"))), "observed": len(data),
            "peak_force_n_percentiles": {str(q): float(np.percentile([r["peak_force_n"] for r in data], q))
                                         for q in (50, 90, 95, 99, 100)},
            "robot_fixture_contact_detections": sum(r["fixture_peak_n"] > 0 for r in data), "rows": data}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("study", type=Path)
    p.add_argument("--calibration", action="store_true")
    args = p.parse_args()
    root = args.study.resolve()
    require((root / "study.json").exists(), "Unknown study")
    output = root / "inspections" / uuid.uuid4().hex
    output.mkdir(parents=True)
    incidents = list(failures(root))
    with (output / "incidents.jsonl").open("x", encoding="utf8") as file:
        for event in incidents:
            file.write(encode(event) + "\n")
    print(output, dict(Counter(e["event"] for e in incidents)))
    if args.calibration:
        info = calibration(root)
        save(output / "calibration.json", info)
        print(json.dumps({k: v for k, v in info.items() if k != "rows"}, indent=2))


if __name__ == "__main__":
    main()
