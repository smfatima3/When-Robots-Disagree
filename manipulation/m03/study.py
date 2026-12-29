"""Portable experiment definitions, evidence records and provenance. No simulator imports."""

from datetime import datetime, timezone
from hashlib import sha256
from itertools import product
import json
import math
import os
from pathlib import Path
import re
import uuid


HERE = Path(__file__).resolve().parent
TASK = "Isaac-Forge-PegInsert-Direct-v0"
LAB = "37ddf626871758333d6ed89cf64ad702aef127d0"
PANELS = ("smoke", "baseline", "calibration", "development", "test")
METHODS = ("ppo", "force", "recovery", "wait", "safebelief")


def require(value, message):
    if not value:
        raise ValueError(message)


def digest(path):
    with path.open("rb") as f:
        h = sha256()
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def encode(value):
    return json.dumps(value, sort_keys=True, allow_nan=False, separators=(",", ":"))


def read(path):
    return json.loads(path.read_bytes())


def save(path, data):
    """Publish a complete file, never replace a previous receipt."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{uuid.uuid4().hex}.partial")
    with tmp.open("x", encoding="utf8", newline="\n") as f:
        json.dump(data, f, indent=2, sort_keys=True, allow_nan=False)
        f.write("\n")
        f.flush()
        os.fsync(f.fileno())
    os.link(tmp, path)
    tmp.unlink()


def journal(directory, kind, **fields):
    # Write one sanitized, structured event per append. Never send a shell environment.
    directory.mkdir(exist_ok=True, parents=True)
    msg = encode(dict(utc=datetime.now(timezone.utc).isoformat(), event=kind, **fields))
    with (directory / "events.jsonl").open("ab", buffering=0) as output:
        output.write((msg + "\n").encode())


def source_index():
    return {p.name: digest(p) for p in HERE.glob("*.py") if not p.name.startswith("test_")}


def rng_id(*key):
    return int(sha256(encode(key).encode()).hexdigest()[:8], 16) % 2_147_483_647


def validate(cfg):
    require(cfg["task"] == TASK and cfg["isaaclab_revision"] == LAB, "Unreviewed task or Isaac Lab revision")
    require(tuple(cfg["methods"]) == METHODS and cfg["comparators"] == ["force", "recovery", "wait"],
            "Unexpected comparison family")
    seeds = cfg["seeds"]
    require(len(seeds) >= 5 and len(seeds) == len(set(seeds)) and
            all(type(s) is int and 0 < s < 2**31 for s in seeds), "Expected five or more distinct positive seeds")
    require(type(cfg["num_envs"]) is int and cfg["num_envs"] > 0 and cfg["num_envs"] % 4 == 0,
            "PPO needs a positive multiple of four environments for this minibatch")
    require(type(cfg["epochs"]) is int and cfg["epochs"] >= 2, "Invalid epoch budget")
    require(set(cfg["panels"]) == set(PANELS), "Invalid panels")
    for panel in PANELS:
        for name in ("fixtures", "repetitions"):
            x = cfg["panels"][panel][name]
            require(type(x) is int and x > 0, f"Invalid {panel} {name}")
    require(set(cfg["conditions"]) == {"clean", "small_offset", "large_offset", "dropped"}
            and cfg["conditions"]["clean"] == 0 and
            0 < cfg["conditions"]["small_offset"] < cfg["conditions"]["large_offset"] == cfg["conditions"]["dropped"],
            "Invalid perception conditions")
    require(cfg["penalty"]["ppo"] == 0 and cfg["penalty"]["force"] > 0, "Check PPO training variants")
    for section in ("scoring", "sensing"):
        for key, value in cfg[section].items():
            require(type(value) in (int, float) and math.isfinite(value) and value > 0, f"Check {key}")
            if key.endswith(("_steps", "_samples")) or key == "max_recoveries":
                require(type(value) is int, f"Integer required for {key}")
    require(cfg["sensing"]["recover_force_n"] < cfg["scoring"]["force_limit_n"] < cfg["scoring"]["stop_force_n"],
            "Expected recovery, sustained and emergency force limits in increasing order")
    require(cfg["sensing"]["query_steps"] < 149 and cfg["scoring"]["dwell_steps"] <= 149, "Invalid time budget")
    require(cfg["panels"]["test"]["fixtures"] >= 10, "At least ten test fixture clusters required by analysis")
    encode(cfg)


def make_plan(cfg, study_id, panel):
    spec = cfg["panels"][panel]
    offset = sum(cfg["panels"][k]["fixtures"] for k in PANELS[:PANELS.index(panel)])
    if panel == "test":
        # Use a new prospective placement block after a revision. Keep development cases comparable.
        offset += 1000 * (1 + rng_id("test-block", study_id) % 1_000_000)
    # Deterministic, disjoint fixture placements. Each is one configuration of the same 8 mm jig.
    fixtures = {}
    for i in range(offset + 1, offset + 1 + spec["fixtures"]):
        x = 0.6 + 0.072 * ((i * 0.61803398875) % 1 - 0.5)
        y = 0.072 * ((i * 0.41421356237) % 1 - 0.5)
        fixtures[f"{panel}-{i:04d}"] = [round(x, 6), round(y, 6), 0.05]
    methods = list(cfg["methods"])
    conditions = sorted(cfg["conditions"])
    if panel == "baseline":
        methods, conditions = ["ppo", "force"], ["clean"]
    elif panel == "smoke":
        methods, conditions = ["force", "wait", "safebelief"], ["large_offset"]
    return dict(study_id=study_id, panel=panel, split="development" if panel == "baseline" else panel,
                seeds=cfg["seeds"][:1] if panel == "smoke" else cfg["seeds"],
                fixtures=list(fixtures), positions=fixtures, conditions=conditions,
                methods=methods, repetitions=spec["repetitions"], candidate="safebelief",
                comparators=cfg["comparators"] if "recovery" in methods else [], inference_ready=False)


def assignments(plan, selected=None):
    for seed, fixture, condition, rep in product(plan["seeds"], plan["fixtures"], plan["conditions"],
                                                  range(plan["repetitions"])):
        if selected is not None and seed != selected:
            continue
        for method in plan["methods"]:
            run_id = f"{seed}_{fixture}_{condition}_{rep}_{method}"
            yield dict(run_id=run_id, study_id=plan["study_id"], split=plan["split"], seed=seed, fixture=fixture,
                       condition=condition, rep=rep, method=method,
                       scene_seed=rng_id("scene", fixture, rep), offset_seed=rng_id("fault", fixture, rep))


def initialize(root, cfg):
    validate(cfg)
    require(re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,79}", root.name), "Use a simple study directory name")
    root.mkdir(parents=True, exist_ok=False)
    save(root / "study.json", dict(study_id=root.name, config=cfg, code=source_index()))
    for panel in PANELS:
        plan = make_plan(cfg, root.name, panel)
        save(root / panel / "plan.json", plan)
        print(panel, sum(1 for _ in assignments(plan)), "assignments")
    journal(root, "initialized", manifest=digest(root / "study.json"))


def load(root):
    with (root / "events.jsonl").open("rb") as history:
        first = json.loads(history.readline())
    require(first.get("manifest") == digest(root / "study.json"), "Study settings changed. Initialize a new revision.")
    study = read(root / "study.json")
    require(study.get("study_id") == root.name, "Study ID changed")
    require(study["code"] == source_index(), "Code has changed. Use the original checkout or a new study ID.")
    validate(study["config"])
    return study["config"]


def panel_plan(root, cfg, panel):
    plan = read(root / panel / "plan.json")
    require(plan == make_plan(cfg, root.name, panel), f"{panel} plan differs from the original")
    return plan


def weights_key(panel, seed, method):
    return "smoke" if panel == "smoke" else f"{'ppo' if method == 'ppo' else 'force'}-{seed}"


def checkpoint(root, key):
    meta = read(root / "training" / key / "complete.json")
    p = (root / meta["path"]).resolve()
    require(p.is_relative_to((root / "training" / key).resolve()) and digest(p) == meta["sha256"],
            f"Checkpoint mismatch for {key}")
    return p, meta["sha256"]


def frozen_inputs(root, cfg):
    plan = panel_plan(root, cfg, "test")
    return dict(study=digest(root / "study.json"), plan=digest(root / "test/plan.json"),
                checkpoints={key: checkpoint(root, key)[1] for key in sorted({
                    weights_key("test", seed, method) for seed in plan["seeds"] for method in plan["methods"]})},
                review=digest(root / "review.json"))


def require_freeze(root, cfg):
    lock = read(root / "freeze.json")
    require(lock["inputs"] == frozen_inputs(root, cfg), "Test inputs differ from the freeze")
    expected = digest(root / "freeze.json")
    events = [json.loads(line) for line in (root / "events.jsonl").read_bytes().splitlines()]
    require([e["sha256"] for e in events if e["event"] == "freeze"] == [expected], "Missing or changed freeze")
    return lock
