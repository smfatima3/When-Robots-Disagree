"""Plan, train, evaluate, inspect and freeze Franka peg insertion experiments."""
import argparse
from contextlib import contextmanager
import importlib.metadata as md
import importlib.util
import json
import os
from pathlib import Path
import platform
import re
import shutil
import subprocess
import sys
import uuid

from study import (HERE, LAB, PANELS, TASK, assignments, checkpoint, digest, frozen_inputs, initialize,
                   journal, load, panel_plan, read, require, require_freeze, save, weights_key)


def host(cfg):
    """Preflight is separate from actual renderer/physics validation."""
    errors = []
    info = dict(python=platform.python_version(), platform=sys.platform)
    if sys.version_info[:2] != (3, 11) or sys.platform != "linux":
        errors.append("Expected Linux, Python 3.11")
    lab = Path(os.getenv("ISAACLAB_ROOT", ".")).resolve()
    if not (lab / "scripts/reinforcement_learning/rl_games/train.py").is_file():
        errors.append("ISAACLAB_ROOT lacks the RL Games trainer")
    else:
        info["lab"] = subprocess.check_output(["git", "-C", str(lab), "rev-parse", "HEAD"], text=True).strip()
        if info["lab"] != LAB or subprocess.call(["git", "-C", str(lab), "diff", "--quiet", "HEAD", "--",
                                                  "source", "scripts/reinforcement_learning/rl_games"]):
            errors.append("Isaac Lab revision or tracked source differs")
        spec = importlib.util.find_spec("isaaclab")
        if not spec or not spec.origin or not Path(spec.origin).resolve().is_relative_to(lab):
            errors.append("Isaac Lab Python import is outside ISAACLAB_ROOT")
    for name, versions in (("isaacsim", {"5.1.0", "5.1.0.0"}), ("torch", {"2.7.0+cu128"}),
                           ("torchvision", {"0.22.0+cu128"}), ("rl-games", {"1.6.1"})):
        try:
            info[name] = md.version(name)
            if info[name] not in versions:
                errors.append(f"Unexpected version of {name}")
            if name == "rl-games":
                meta = json.loads(md.distribution(name).read_text("direct_url.json") or "{}")
                if meta.get("vcs_info", {}).get("commit_id") != cfg["rl_games_revision"]:
                    errors.append("RL Games revision not confirmed")
        except md.PackageNotFoundError:
            errors.append(f"Missing {name}")
    if not shutil.which("nvidia-smi") or not shutil.which("vulkaninfo"):
        errors.append("NVIDIA/Vulkan tools unavailable")
    elif info.get("torch") == "2.7.0+cu128":
        import torch
        if not torch.cuda.is_available():
            errors.append("CUDA unavailable")
        else:
            gpu = info["gpu"] = torch.cuda.get_device_name(0)
            vk = subprocess.check_output(["vulkaninfo"], text=True, stderr=subprocess.DEVNULL, timeout=90)
            devices = re.split(r"(?m)^\s*GPU\d+\s*:\s*$", vk)[1:]
            if not any(re.search(r"(?m)^\s*deviceName\s*=\s*" + re.escape(gpu) + r"\s*$", d)
                       and "VK_KHR_ray_tracing_pipeline" in d and "VK_KHR_acceleration_structure" in d
                       for d in devices):
                errors.append("No matching Vulkan ray-tracing device")
    if os.getenv("OMNI_KIT_ACCEPT_EULA") != "YES":
        errors.append("See SETUP.md for license and setup instructions")
    print(json.dumps({"host": info, "problems": errors}, indent=2))
    require(not errors, "Host not ready. See the preflight report.")
    return lab, info


def train_cmd(lab, cfg, seed, variant, smoke=False, resume=None):
    num = 8 if smoke else cfg["num_envs"]
    epochs = 2 if smoke else cfg["epochs"]
    cmd = [sys.executable, str(lab / "scripts/reinforcement_learning/rl_games/train.py"),
           "--task", TASK, "--headless", "--device", "cuda:0", "--seed", str(seed),
           "--num_envs", str(num), "--max_iterations", str(epochs),
           f"env.task.contact_penalty_scale={cfg['penalty'][variant]}",
           f"agent.params.config.full_experiment_name=m03_{variant}_{seed}",
           "agent.params.config.save_frequency=25"]
    if resume:
        cmd.extend(["--checkpoint", str(resume)])
    return cmd


def select_final(attempt, epochs):
    # Both periodic and last saves can appear at epoch 200. Never rank by reward.
    matches = list(attempt.glob(f"logs/rl_games/Forge/*/nn/last_Forge_ep_{epochs}_rew_*.pth"))
    require(matches, f"No terminal checkpoint for epoch {epochs}")
    return max(matches, key=lambda p: (p.stat().st_mtime_ns, p.name))


@contextmanager
def lock(base):
    import fcntl  # GPU workers run on Linux. Locks are released on process exit.
    base.mkdir(parents=True, exist_ok=True)
    with (base / ".worker.lock").open("a") as handle:
        fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield


def execute(root, work, command, info, phase):
    work.mkdir(parents=True, exist_ok=False)
    save(work / "launch.json", dict(host=info, command=command))
    journal(root, "started", phase=phase, work=work.relative_to(root).as_posix())
    print("Running", phase, "Log", work / "console.log", flush=True)
    env = dict(os.environ, PYTHONUNBUFFERED="1", WANDB_MODE="disabled")
    with (work / "console.log").open("xb") as output:
        result = subprocess.run(command, env=env, cwd=work, stdout=output, stderr=subprocess.STDOUT)
    save(work / "exit.json", {"returncode": result.returncode})
    journal(root, "exited", phase=phase, code=result.returncode, work=work.relative_to(root).as_posix())
    require(result.returncode == 0, f"{phase} failed. Inspect {work / 'console.log'}")


def train(root, cfg, args):
    seeds = [args.seed] if args.seed is not None else cfg["seeds"]
    variants = ["ppo", "force"] if args.variant == "all" else [args.variant]
    if args.smoke:
        require(args.seed is None and not args.resume and args.variant == "all", "Smoke uses a fixed seed and variant")
        seeds, variants = cfg["seeds"][:1], ["force"]
    require(set(seeds) <= set(cfg["seeds"]), "Unplanned seed")
    if args.resume:
        require(len(seeds) == len(variants) == 1, "Resume one seed and variant per command")
    lab, info = (Path("$ISAACLAB_ROOT"), {}) if args.dry_run else host(cfg)
    for seed in seeds:
        for variant in variants:
            key = "smoke" if args.smoke else f"{variant}-{seed}"
            base = root / "training" / key
            command = train_cmd(lab, cfg, seed, variant, args.smoke, args.resume)
            if args.dry_run:
                print(command)
                continue
            with lock(base):
                if (base / "complete.json").exists():
                    checkpoint(root, key)
                    print("Verified existing", key)
                    continue
                if args.resume:
                    require(args.resume.is_relative_to(base) and args.resume.is_file()
                            and args.resume.name.startswith("last_Forge_ep_") and args.resume.suffix == ".pth",
                            "Resume requires a trusted checkpoint from this seed and variant")
                    journal(root, "resume", key=key, checkpoint=digest(args.resume))
                attempt = base / uuid.uuid4().hex
                execute(root, attempt, command, info, f"train-{key}")
                epochs = 2 if args.smoke else cfg["epochs"]
                final = select_final(attempt, epochs)
                require(final.stat().st_size > 0, "Empty checkpoint")
                save(base / "complete.json", dict(seed=seed, variant=variant, epochs=epochs,
                     path=final.relative_to(root).as_posix(), sha256=digest(final)))
                journal(root, "checkpoint", key=key, sha256=digest(final))


def simulate(root, cfg, args):
    plan = panel_plan(root, cfg, args.panel)
    if args.panel == "test" and not args.dry_run:
        require_freeze(root, cfg)
    seeds = [args.seed] if args.seed is not None else plan["seeds"]
    require(set(seeds) <= set(plan["seeds"]), "Unplanned seed")
    info = {} if args.dry_run else host(cfg)[1]
    base = root / args.panel
    for seed in seeds:
        cmd = [sys.executable, str(HERE / "evaluate.py"), "--study", str(root), "--panel",
               args.panel, "--seed", str(seed), "--headless", "--device", "cuda:0"]
        if args.dry_run:
            print(cmd)
            continue
        with lock(base / "workers" / str(seed)):
            for key in sorted({weights_key(args.panel, seed, m) for m in plan["methods"]}):
                checkpoint(root, key)
            runs = [base / "episodes" / c["run_id"] / "result.json" for c in assignments(plan, seed)]
            if not all(p.is_file() for p in runs):
                execute(root, base / "workers" / str(seed) / uuid.uuid4().hex, cmd, info, f"{args.panel}-{seed}")
            require(all(p.is_file() for p in runs), "Worker exited with missing assignments")


def freeze(root, cfg):
    from collect import audit
    require(not (root / "test/episodes").exists(), "Test data already exist")
    review = read(root / "review.json")
    for key in ("force_calibration", "contact_validation", "vision_validation", "sample_size_rationale",
                "margin_rationale", "failure_review", "independent_fixtures", "reviewer"):
        require(isinstance(review.get(key), str) and review[key].strip(), f"Document {key} in review.json")
    require(review.get("approved") is True and type(review.get("inference_ready")) is bool, "Incomplete review")
    data_hashes = {}
    for panel in ("smoke", "baseline", "calibration", "development"):
        plan = panel_plan(root, cfg, panel)
        records, issues = audit(root, plan)
        require(not issues and len(records) == sum(1 for _ in assignments(plan))
                and all(r["status"] == "ok" for r in records), f"Resolve incomplete or unmatched {panel} data")
        if panel == "baseline":
            for method in plan["methods"]:
                rows = [r for r in records if r["method"] == method]
                rate = sum(r["success"] for r in rows) / len(rows)
                require(rate >= 0.90, f"{method} achieved {rate:.1%} clean success. Diagnose before held-out runs.")
        if panel == "development":
            require(any(r["query_reply"] == "accepted" for r in records), "No fresh view accepted in development")
            require(any(r["query_reply"] == "masked" for r in records), "No masked control in development")
        from hashlib import sha256
        from study import encode
        data_hashes[panel] = sha256(encode(records).encode()).hexdigest()
    save(root / "freeze.json", {"inputs": frozen_inputs(root, cfg), "development_evidence": data_hashes,
                                "inference_ready": review["inference_ready"]})
    journal(root, "freeze", sha256=digest(root / "freeze.json"))
    print("Frozen", digest(root / "freeze.json"))


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--study", type=Path, required=True, help="Persistent working directory for one revision")
    commands = p.add_subparsers(dest="command", required=True)
    init = commands.add_parser("init")
    init.add_argument("--config", type=Path, default=HERE / "experiment.json")
    for cmd in ("doctor", "freeze", "status"):
        commands.add_parser(cmd)
    for cmd in ("train", "evaluate", "report"):
        c = commands.add_parser(cmd)
        if cmd != "train":
            c.add_argument("panel", choices=PANELS)
        if cmd == "train":
            c.add_argument("--variant", choices=["ppo", "force", "all"], default="all")
            c.add_argument("--smoke", action="store_true")
            c.add_argument("--resume", type=lambda f: Path(f).resolve())
        if cmd != "report":
            c.add_argument("--seed", type=int)
            c.add_argument("--dry-run", action="store_true")
    return p


def main():
    args = parser().parse_args()
    root = args.study.expanduser().resolve()
    try:
        if args.command == "init":
            initialize(root, read(args.config))
            return 0
        cfg = load(root)
        if args.command == "doctor":
            _, info = host(cfg)
            journal(root, "preflight_passed", host=info)
        elif args.command == "train":
            train(root, cfg, args)
        elif args.command == "evaluate":
            simulate(root, cfg, args)
        elif args.command == "freeze":
            freeze(root, cfg)
        elif args.command == "status":
            for panel in PANELS:
                plan = panel_plan(root, cfg, panel)
                paths = [root / panel / "episodes" / c["run_id"] for c in assignments(plan)]
                print(panel, sum((p / "result.json").exists() for p in paths), "/", len(paths),
                      "recorded,", sum(len(list(p.glob("*/error.json"))) for p in paths if p.is_dir()), "errors")
        else:
            from collect import report
            return report(root, cfg, args.panel)
        return 0
    except (Exception, KeyboardInterrupt) as exc:
        if args.command != "init" and (root / "events.jsonl").is_file():
            journal(root, "command_failed", command=args.command, error=type(exc).__name__,
                    panel=getattr(args, "panel", None), seed=getattr(args, "seed", None))
        print(type(exc).__name__, str(exc), file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
