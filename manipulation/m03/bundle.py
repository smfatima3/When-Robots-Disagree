"""Build a compact, local evidence ZIP from a checked report. Never publish automatically."""
from pathlib import Path
import argparse
import hashlib
import json
import zipfile

from collect import audit
from study import HERE, PANELS, digest, encode, load, panel_plan, read, require, require_freeze


def bundle(root, panel, report_id, output):
    cfg = load(root)
    plan = panel_plan(root, cfg, panel)
    if panel == "test":
        plan["inference_ready"] = require_freeze(root, cfg)["inference_ready"]
    folder = root / panel / "reports" / report_id
    require(folder.resolve().parent == (root / panel / "reports").resolve(), "Invalid report ID")
    rows, issues = audit(root, plan)
    require(not issues and read(folder / "plan.json") == plan, "Audit issues or mismatched plan")
    summary = read(folder / "analysis/summary.json")
    require(summary["complete"], "Cannot bundle incomplete data as complete")
    require(read(folder / "audit.json")["evidence_sha256"] == hashlib.sha256(encode(rows).encode()).hexdigest(),
            "Report is stale")
    records = [json.loads(line) for line in (folder / "records.jsonl").read_bytes().splitlines()]
    require(records == rows, "Report does not match the episode receipts")
    from analyze import evaluate, markdown
    recomputed = evaluate(plan, rows)
    hashes = summary.pop("sha256")
    require(summary == recomputed and markdown(recomputed) ==
            (folder / "analysis/report.md").read_text(encoding="utf8"), "Analysis replay mismatch")
    for key, path in [("records", folder / "records.jsonl"), ("plan", folder / "plan.json"),
                      ("analysis", HERE / "analyze.py")]:
        require(hashes[key] == digest(path), "Analysis inputs changed")
    paths = [root / "study.json", folder / "plan.json", folder / "records.jsonl", folder / "audit.json",
             folder / "analysis/summary.json", folder / "analysis/report.md"]
    if panel == "test":
        paths.extend([root / "freeze.json", root / "review.json"])
    payload = {p.relative_to(root).as_posix(): p for p in paths}
    payload.update({"analysis_source/" + name: HERE / name for name in ("analyze.py", "ANALYSIS.md")})
    index = {name: digest(p) for name, p in payload.items()}
    with zipfile.ZipFile(output, "x", compression=zipfile.ZIP_DEFLATED) as archive:
        for name, source in payload.items():
            archive.write(source, name)
        archive.writestr("checksums.json", json.dumps(index, indent=2) + "\n")
    with zipfile.ZipFile(output) as archive:
        require(archive.testzip() is None, "ZIP CRC check failed")
        for key, expected in index.items():
            require(hashlib.sha256(archive.read(key)).hexdigest() == expected, "ZIP digest mismatch")
    print(output, digest(output))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("study", type=Path)
    parser.add_argument("panel", choices=PANELS)
    parser.add_argument("report_id")
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    bundle(args.study.resolve(), args.panel, args.report_id, args.output)
