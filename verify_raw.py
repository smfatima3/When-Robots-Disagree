"""Verify a downloaded subset of SafeBelief release ZIPs against the study receipts."""
import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import zipfile

ROOT = Path(__file__).resolve().parent


def contents():
    result = defaultdict(dict)
    for study in ("december", "repair"):
        folder = ROOT / "studies" / study
        for line in (folder / "jobs.jsonl").read_bytes().splitlines():
            job = json.loads(line)
            prefix = f"jobs/{job['job']}/{job['attempt']}/"
            for part in job["archives"]:
                result[part["asset"]][prefix + part["file"]] = part
    for line in (ROOT / "studies/repair/groups.jsonl").read_bytes().splitlines():
        group = json.loads(line)
        case = "{split}_{scene}_{seed}".format(**group["case"])
        for part in group["raw"]:
            result[part["asset"]][f"refit/groups/{case}/{part['file']}"] = part
    return result


def check(stream, size, checksum):
    digest = hashlib.sha256()
    total = 0
    while data := stream.read(4 << 20):
        total += len(data)
        digest.update(data)
    if total != size or digest.hexdigest() != checksum:
        raise ValueError(f"Size or SHA-256 mismatch for {stream.name}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path, nargs="?", default=ROOT / "raw")
    args = parser.parse_args()
    parts = contents()
    early = json.loads((ROOT / "provenance/early_archives.json").read_bytes())
    downloads = sorted(p for p in args.folder.glob("*.zip") if p.name in parts or p.name in early)
    if not downloads:
        parser.error("No recognized SafeBelief archives found in " + str(args.folder))
    for path in downloads:
        if path.name in early:
            info = early[path.name]
            with path.open("rb") as stream:
                check(stream, info["bytes"], info["sha256"])
        else:
            expected = parts[path.name]
            with zipfile.ZipFile(path) as archive:
                if sorted(archive.namelist()) != sorted(expected):
                    raise ValueError(f"Unexpected archive contents in {path}")
                for name, part in expected.items():
                    with archive.open(name) as stream:
                        check(stream, part["bytes"], part["sha256"])
        print("Verified", path.name)
    print(f"Verified {len(downloads)} of {len(parts) + len(early)} indexed archives.")


if __name__ == "__main__":
    main()
