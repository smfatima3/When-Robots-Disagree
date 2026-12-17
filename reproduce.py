"""Recompute the primary analysis without overwriting the recorded evidence."""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys

ROOT = Path(__file__).resolve().parent


def read(path):
    return json.loads(path.read_bytes())


def compare(actual, expected, path="root"):
    if isinstance(expected, dict):
        if actual.keys() != expected.keys():
            raise ValueError(f"Different keys in {path}")
        for key in expected:
            compare(actual[key], expected[key], f"{path}.{key}")
    elif isinstance(expected, list):
        if len(actual) != len(expected):
            raise ValueError(f"Different lengths in {path}")
        for i, item in enumerate(expected):
            compare(actual[i], item, f"{path}[{i}]")
    elif isinstance(expected, float):
        if not math.isclose(actual, expected, rel_tol=1e-9, abs_tol=1e-12):
            raise ValueError(f"Different estimates in {path}")
    elif actual != expected:
        raise ValueError(f"Different values in {path}")


def verify():
    files = read(ROOT / "provenance/checksums.json")
    for name, checksum in files.items():
        if hashlib.sha256((ROOT / name).read_bytes()).hexdigest() != checksum:
            raise ValueError(f"Checksum mismatch for {name}")
    print(f"Verified {len(files)} files.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ROOT / "reproduced")
    parser.add_argument("--verify-only", action="store_true")
    parser.add_argument("--figures", action="store_true")
    args = parser.parse_args()
    verify()
    if args.verify_only:
        return
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=False)
    primary = ROOT / "primary"
    env = dict(os.environ, PYTHONPATH=str(primary / "source"), PYTHONUTF8="1",
               PYTHONDONTWRITEBYTECODE="1", MPLCONFIGDIR=str(out / ".matplotlib"))
    subprocess.run([sys.executable, "-m", "analysis.primary_results",
                    "records/primary_4220.jsonl", str(out / "analysis"),
                    "protocol/test_manifest.json"], cwd=primary, env=env, check=True)
    compare(read(out / "analysis/analysis.json"), read(primary / "audit/frozen_analysis.json"))
    compare(read(out / "analysis/tables.json"), read(primary / "tables/frozen_all_groups.json"))
    print("Recomputed statistics and group summaries match the frozen analysis.")
    if args.figures:
        build = out / "paper"
        shutil.copytree(primary, build)
        for alias, original in read(ROOT / "provenance/duplicate_paths.json").items():
            if alias.startswith("primary/"):
                target = build / Path(alias).relative_to("primary")
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(ROOT / original, target)
        shutil.copyfile(out / "analysis/analysis.json", build / "audit/frozen_analysis.json")
        shutil.copyfile(out / "analysis/tables.json", build / "tables/frozen_all_groups.json")
        subprocess.run([sys.executable, "scripts/build_figures_tables.py"], cwd=build, env=env, check=True)
        print("Generated figures and tables under", build)


if __name__ == "__main__":
    main()
