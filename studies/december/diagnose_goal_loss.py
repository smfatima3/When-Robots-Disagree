"""Read completed primary and development records. No simulator, network, or held-out inputs."""
import argparse
from bisect import bisect_right
from collections import Counter, defaultdict
import copy
import hashlib
import io
import json
from pathlib import Path
from statistics import mean, median
import sys
from zipfile import ZipFile

root = Path(__file__).resolve().parents[2]
folder = Path(__file__).resolve().parent
sys.path.insert(0, str(root / "primary/source"))


def records(data):
    return [json.loads(line) for line in data.splitlines() if line.strip()]


def natural_rows():
    rows = records((root/"primary/records/primary_4220.jsonl").read_bytes())
    cohort = [r for r in rows if r["stage"] == "E03" and r["panel"] == "natural"]
    by_method = {}
    for method in ("P", "B3", "B6", "B7", "B8", "B0"):
        runs = [r for r in cohort if r["method"] == method]
        # Reaching a 25 cm goal disk requires traveling at least initial planar distance minus 25 cm.
        # The archived 3-D path length even credits vertical movement.
        short = [r for r in runs if any(d + .25 + 1e-6 < g for d,g in
                                      zip(r["robot_distances_m"],r["goal_distances_initial_m"]))]
        assert not any(r["success"] for r in short)
        failed = [r for r in runs if not r["success"]]
        no_query = [r for r in runs if r["queries"] == 0]
        free = [r for r in runs if not r["contact"]]
        by_method[method] = dict(n=len(runs), failures=len(failed), contact_free=len(free),
            contact_free_success=sum(r["success"] for r in free),
            insufficient_travel=len(short), zero_query=len(no_query), zero_query_success=sum(r["success"] for r in no_query),
            zero_query_low_forward=mean(r["wait_fraction"] for r in no_query) if no_query else None,
            mean_low_forward=mean(r["wait_fraction"] for r in runs),
            mean_distance_m=mean(r["distance_m"] for r in runs),
            mean_progress_m=mean(r["team_goal_progress_m"] for r in runs),
            queries=sum(r["queries"] for r in runs),valid=sum(r["query_valid_responses"] for r in runs),
            fallback=sum(r["query_fallbacks"] for r in runs),pending=sum(r["query_inflight_at_end"] for r in runs))
    return by_method


def train_info(rows):
    reports = {}
    for split in ("train", "calibration"):
        subset = [r for r in rows if r["split"] == split]
        fresh = [r for r in subset if r["branch"] == "fresh"]
        times = [r["features"][13] * 30 for r in fresh]
        reports[split] = dict(states=len(fresh), time_s=[min(times),max(times)],
            successes=sum(r["task_success"] for r in subset),total=len(subset),
            success_by_branch={b:sum(r["task_success"] for r in subset if r["branch"] == b)
                               for b in ("fresh","wait","no_query")},
            source_age_values_s=sorted({r["features"][14] for r in subset}))
    return reports


def summarise_controls(policy, goals, evaluator=None):
    hold0 = sender_until = -1
    sender = query = None
    hold0_from = None
    training_ego_start = training_ego_end = -1
    times = [e["t"] for e in evaluator] if evaluator else []
    counters = Counter()
    reasons = Counter()
    for r in policy:
        event = r.get("event")
        if event == "query_selection":
            action = r["response"]["selected"]
            q = action["candidate"]
            if action["kind"] == "wait":
                sender = q["sender"]
                sender_until = r["t"] + 5
                hold0 = sender_until + q["post_hold_s"]
                hold0_from = "wait"
                training_ego_start,training_ego_end=sender_until,hold0
            elif action["kind"] == "query":
                query = q["sender"]
            else:
                hold0 = r["t"] + q["post_hold_s"]
                hold0_from = "no_query"
        elif event == "query_response":
            hold0 = r["delivery_s"] + r["post_hold_s"]
            hold0_from = "query_continuation"
            query = None
        elif "proposed_command" in r:
            i = r["robot"]
            j = bisect_right(times,r["t"]+1e-7)-1
            reached = bool(evaluator[j]["goal_reached"][i]) if evaluator and j>=0 else False
            counters["commands"] += 1
            if r["proposed_command"][0] < .01:
                counters["reference_low_forward"] += 1
                if r["localization_unavailable_stop"]: reason = "localization_unavailable"
                elif sum((x-y)**2 for x,y in zip(r["estimated_pose"][:2],goals[i])) <= .2**2: reason = "estimated_goal"
                elif len(r["path"]) < 2: reason = "empty_or_short_path"
                else: reason = "forward_below_threshold_with_path"
                counters["reference_low_"+reason] += 1
                if evaluator and reason=="estimated_goal" and not reached:counters["estimated_goal_before_true_arrival"]+=1
                continue
            counters["reference_forward"] += 1
            if abs(r["command"][0]) >= .01: continue
            counters["suppressed"] += 1
            if evaluator and not reached:counters["suppressed_before_true_arrival"]+=1
            counters["suppressed_robot_"+str(i)]+=1
            labels = []
            if query == i: labels.append("camera_query")
            if sender == i and r["t"] < sender_until: labels.append("wait_sender")
            if i == 0 and r["t"] < hold0: labels.append("robot0_hold")
            if (i==0 and r["t"]<hold0 and hold0_from=="wait" and sender==1 and
                    r["t"] < training_ego_start and query!=0):
                counters["suppressed_ego_while_peer_waited_before_post_hold"]+=1
            reasons["+".join(labels) or "unexplained"] += 1
    result=dict(counts=dict(counters),override_reasons=dict(reasons))
    if evaluator:result["individual_goals_reached"]=evaluator[-1]["goal_reached"]
    return result


def selection_audit(policy, selector, trained_range):
    import numpy as np
    result = []
    for r in policy:
        if r.get("event") != "query_selection":continue
        response = r["response"]
        rows = response["candidates"]
        options = [copy.deepcopy(o["candidate"]) for o in rows if o["kind"] == "no_query"]
        allowed = any(o["kind"] == "query" for o in rows)
        old = response["selected"]
        replay = selector.choose(options,allowed)
        # Compare all archived candidate losses before any input perturbation.
        errors=[abs(x["loss"]-y["loss"]) for x,y in zip(rows,replay["candidates"],strict=True)]
        assert max(errors) < 1e-4
        assert old["kind"] == replay["selected"]["kind"] and old["candidate"] == replay["selected"]["candidate"]
        t = old["candidate"]["features"][13] * 30
        for q in options:q["features"][13]=selector.mean[13]
        alternate = selector.choose(options,allowed)["selected"]
        # At deployment a wait never rotates to the putative yaw. Compare only rows with identical
        # sender and post-hold, for which every physical wait command is the same.
        yaws=defaultdict(list)
        for o in rows:
            if o["kind"]=="wait":
                q=o["candidate"]
                yaws[q["sender"],q["post_hold_s"]].append(o["loss"])
        spans=[max(v)-min(v) for v in yaws.values()]
        corrected=[o for o in rows if o["kind"]!="wait" or o["candidate"]["relative_yaw"]==0]
        canonical=min(corrected,key=lambda o:(o["loss"],o["kind"]=="query",abs(o["candidate"]["relative_yaw"])))
        go=min((o for o in rows if o["kind"]=="no_query" and o["candidate"]["post_hold_s"]==0),key=lambda o:o["loss"])
        delta = {}
        if old["kind"]=="wait":
            delta={name:old["predictions"][i]-go["predictions"][i] for i,name in enumerate(("contact","success","duration"))}
        result.append(dict(t=t,kind=old["kind"],sender=old["candidate"]["sender"],yaw=old["candidate"]["relative_yaw"],
             hold=old["candidate"]["post_hold_s"],training_time_support=trained_range[0]-1e-6 <= t <= trained_range[1]+1e-6,
             standardized_time=float((t/30-selector.mean[13])/selector.std[13]),max_abs_replay_error=max(errors),
             kind_at_training_mean_time=alternate["kind"],hold_at_training_mean_time=alternate["candidate"]["post_hold_s"],
             largest_equivalent_wait_loss_range=max(spans),kind_at_zero_wait_yaw=canonical["kind"],
             selected_wait_minus_proceed_predictions=delta))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", type=Path, default=root / "raw")
    parser.add_argument("--output", type=Path, default=root / "reproduced/goal_loss_diagnosis.json")
    args = parser.parse_args()
    from adapters.query_selection import ValueSelector

    fitted = root / "inputs/fitted"
    selector = ValueSelector(fitted, "P", 17)
    train = train_info(json.loads((fitted / "dataset.json").read_bytes())["samples"])
    scenes = {}
    decisions = []
    for receipt in records((folder / "jobs.jsonl").read_bytes()):
        row = receipt["rows"][0]
        method = row["method"]
        if row["stage"] not in ("E00", "E02") or method not in ("P", "B3", "B6", "NAVMESH_DIAGNOSTIC"):
            continue
        scene = scenes.setdefault(row["scene_id"], {})
        result = scene[method] = {"success": row["success"], "contact": row["contact"]}
        if method == "NAVMESH_DIAGNOSTIC":
            continue
        part, = receipt["archives"]
        member = "/".join(("jobs", receipt["job"], receipt["attempt"], part["file"]))
        with ZipFile(args.raw / part["asset"]) as pack:
            data = pack.read(member)
        if hashlib.sha256(data).hexdigest() != part["sha256"]:
            raise ValueError("Archive checksum mismatch for " + member)
        with ZipFile(io.BytesIO(data)) as job:
            policy = records(job.read("raw/episode_0000/policy.jsonl"))
            task = json.loads(job.read("raw/episode_0000/evaluator_task.json"))
            result["initial_frames"] = row["initial_images_sha256"]
            evaluator = records(job.read("raw/episode_0000/evaluator.jsonl")) if method == "P" else None
            result.update(summarise_controls(policy, task["goals"], evaluator))
            if method == "P":
                for event in selection_audit(policy, selector, train["train"]["time_s"]):
                    decisions.append(dict(scene=row["scene_id"], **event))
    if len(scenes) != 4 or len(decisions) != 20:
        raise ValueError("Development scene or decision coverage changed")
    for scene in scenes.values():
        if len({tuple(scene[m]["initial_frames"]) for m in ("P", "B3", "B6")}) != 1:
            raise ValueError("Starting frames differ")
    report = dict(primary=natural_rows(), training=train, dev_scenes=scenes, dev_selector=decisions,
                  calibration=json.loads((folder/"reports/E02_calibration.json").read_bytes())["models"],
                  scope="Original completed natural E03; four separate development scenes, P seed 17. CPU selector re-scoring only. No new trajectories.")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as output:
        json.dump(report, output, indent=2, allow_nan=False)
    print("Wrote", args.output)


if __name__ == "__main__":
    main()
