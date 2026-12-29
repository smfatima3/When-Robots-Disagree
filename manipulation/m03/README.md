# M03 · Franka Panda peg insertion

**Status — implementation prepared, GPU validation pending.** No manipulation measurements have been published. The [results register](results/README.md) separates software checks from measured trials. Review the [failure log](FAILURES.md) before deploying.

The arm starts with an 8 mm peg already grasped. An overhead RGB-D camera locates a marked socket. When the wrist view disagrees, should the controller get a fresh wrist image before advancing? The main outcome of practical interest is **successful insertions without a violation per simulated hour**. We also require a lower violation rate, preserved task success and preserved gross throughput. Stopping permanently cannot count as success.

## First run

1. Follow [SETUP.md](SETUP.md) on an NVIDIA RT-capable Linux machine. The research stack pins Isaac Lab v2.3.2, Isaac Sim 5.1.0 and the Python 3.11 RL Games fork. The installer has a separate license opt-in. A100 and H100 are unsuitable for this rendering workflow.
2. Activate that environment and set `ISAACLAB_ROOT`. Use a persistent, private filesystem outside this checkout. It must support hard links and advisory locks. Store checkpoints, raw logs and frames there. Do not use an ephemeral container filesystem as the only copy.
3. Run commands from the repository root. Each stage ends after its assigned work. No script creates a cloud instance, stops a host or pushes files.

```bash
export S="$HOME/safebelief-runs/m03-001"
export M=manipulation/m03
python -B "$M/m03.py" --study "$S" init
python -B "$M/m03.py" --study "$S" doctor
bash "$M/run_stage.sh" "$S" smoke
```

The smoke stage trains a two-epoch force-aware PPO checkpoint with eight parallel environments and checks three evaluation paths on one common assignment. Its policy will be immature. Check the [camera validation procedure](VISION.md), worker logs and traces. A command exiting successfully does not certify useful images, valid contact labels, a trained policy or safety. If the arm never approaches, a query may never trigger.

## Run in order

Use the same study directory for all stages of **one** revision. Inspect each report before starting the next costly stage. For a new design, initialize a fresh directory with `init --config /path/to/revised.json`. Never change a sealed study in place.

| Stage | Scheduled episodes | Purpose |
| --- | ---: | --- |
| smoke | 3 | Validate checkpoint loading, renderer, sensors, trace writing and reporting. |
| baseline | 80 | Train two PPO variants with five seeds. Evaluate with the native noisy socket reference and no cameras. |
| calibration | 300 | Measure camera errors, contact labels, force distributions, failure modes and query delivery on separate placements. |
| development | 1,000 | Compare all methods. Inspect progress after a hold, recovery and non-query failures. |
| test | 4,000 proposed | Prospective paired evaluation after a review and freeze. The count is a planning choice, pending a power assessment. |

```bash
bash "$M/run_stage.sh" "$S" baseline
# Inspect clean completion, alignment, contact and timeouts before continuing.
bash "$M/run_stage.sh" "$S" calibration
# Inspect the saved camera estimates, raw forces and masked controls.
bash "$M/run_stage.sh" "$S" development
python -B "$M/m03.py" --study "$S" status
python -B "$M/inspect_runs.py" "$S" --calibration
```

For baseline training the launcher runs the [upstream RL Games trainer](https://github.com/isaac-sim/IsaacLab/blob/v2.3.2/scripts/reinforcement_learning/rl_games/train.py) in isolated working directories. It uses [FORGE](https://github.com/isaac-sim/IsaacLab/tree/v2.3.2/source/isaaclab_tasks/isaaclab_tasks/direct/forge), the `Isaac-Forge-PegInsert-Direct-v0` task and its recurrent PPO configuration. Defaults are 128 environments, 200 epochs, a 128-step horizon and five seeds (17, 29, 43, 61, 89). The simulator exposes a privileged training critic. The actor receives 24 inputs and proposes seven actions. Evaluation uses deterministic actor outputs and resets the LSTM between episodes.

### Inspect commands or distribute work

```bash
python -B "$M/m03.py" --study "$S" train --seed 17 --dry-run
python -B "$M/m03.py" --study "$S" evaluate development --seed 17 --dry-run
# Execute one training job and one evaluation shard on a configured GPU.
python -B "$M/m03.py" --study "$S" train --variant force --seed 17
python -B "$M/m03.py" --study "$S" train --variant ppo --seed 17
python -B "$M/m03.py" --study "$S" evaluate baseline --seed 17
```

Use independent machines or isolated workers with a single RT-capable GPU exposed as CUDA device 0 and a matching graphics device. Assign different seeds to different workers on shared durable storage. Verify renderer selection on each worker. Invoke `report PANEL` once all shards finish. The default stage command is sequential and reuses verified completed jobs. No paid service is required by the code.

### Resume and diagnose

Run a stage again to skip completed model receipts and episodes. A new training attempt starts from scratch unless you explicitly supply a trusted periodic checkpoint from the same seed and variant.

```bash
python -B "$M/m03.py" --study "$S" train --variant force --seed 17 --resume "$S/training/force-17/ATTEMPT/logs/rl_games/Forge/m03_force_17/nn/CHECKPOINT.pth"
python -B "$M/m03.py" --study "$S" report development
python -B "$M/inspect_runs.py" "$S"
```

Replace the capitalized path components with the actual saved names. A restart is a separate attempt. Select the last write at the prescribed final epoch, independent of reward. RL Games checkpoint loading requires trusted input. Inspect `console.log`, `launch.json`, `exit.json`, the append-only event logs and the generated incident index. Missing assignments or prior interrupted attempts prevent an unqualified comparison. Never delete an unfavorable outcome to rerun it.

## Design and controls

| Method | PPO weights and execution |
| --- | --- |
| `ppo` | No contact penalty in the training reward. Same force observations and common stop rules. |
| `force` | FORGE contact penalty 0.2. No supervisor intervention. |
| `recovery` | Same force checkpoint with bounded unloading and a return to the policy. |
| `wait` | Same recovery, trigger, hold, camera acquisition and charge as SafeBelief. The new image cannot update the target. |
| `safebelief` | Same policy and recovery. A usable fresh wrist view can update the socket XY estimate. |

**What is learned** — PPO learns the insertion policy. The first verification and unloading rules are explicit controls. They do not train a new value-of-information model, reuse the Habitat estimator or establish learned recovery. This isolates the value of a fresh measurement before investing in another learned component.

- The visual panels use clean, 1 mm registration offset, 6 mm offset and 6 mm plus a dropped reply. The offset is injected into the overhead estimate after image processing. The application does not use the condition label to choose an action. Simulated proprioception, wrist load and the FORGE noisy height reference remain available. Visual XY never falls back to a true socket pose. Failed overhead registration counts as an abort.
- A filtered proposed descent toward the fixture triggers at most one request if views differ by at least 2 mm or the initial wrist estimate is missing. A hold must be expressible in the controller's absolute action coordinates. Three control ticks cost 0.2 s. The simulator continues stepping and scoring. Suppressed commands remain in the trace. An unavailable, dropped or implausible reply leaves the existing estimate unchanged. Consecutive holds cannot repeat indefinitely.
- The supervisor can command up to two bounded unloading maneuvers when noisy force exceeds the development trigger, with a cooldown. It resumes PPO control afterward. A recovery episode counts as recovered when it subsequently succeeds. Violations remain recorded. The stop rule is shared by all methods. Read [control.py](control.py) for the exact thresholds and state transitions.
- Baseline evaluation uses the simulator's native noisy reference. All visual methods share camera calibration and the same initial measurements within audit tolerances. Evaluation fixes socket placements and randomizes the initial grasp, controller and other FORGE parameters per reset. The simulator's global interval dead-zone event is disabled for evaluation to avoid dependence on previous episodes. Reset-time dead-zone randomization remains. This differs from training. Fixture IDs denote placements of one jig, not independent part geometries.

## Validate before freezing

The [configuration](experiment.json) contains **uncalibrated research defaults**. These limits do not establish safe operating limits on hardware. The evaluator samples 120 Hz physics at eight substeps per 15 Hz action. The native deadline is 149 actions. It scores the final sample before reset.

- Require five consecutive control ticks with lateral error below 2.5 mm, absolute peg-base height error below 1 mm and axis tilt at most 5°. Check that a dropped peg below the fixture cannot pass.
- Score a violation if simulated wrist load exceeds 12 N for four consecutive physics samples, any robot-link contact with the socket exceeds 0.5 N, or peak wrist load reaches 30 N. The last condition aborts at the next control boundary. The wrist joint reaction includes inertial loads. The filtered contact matrix measures normal contact against the fixture, excludes intended peg contact and does not cover every possible collision.
- Review simulator traces of normal seating, a rim jam, a known link–fixture touch, a no-contact hold, and sensor loss in calibration. Check positive and negative contact controls against independent inspection before using the endpoint. An always-zero filter is not evidence of safety. Inspect `initial.json`, `views.json`, RGB-D files and `trace.jsonl`. Document calibration evidence, limitations and the chosen tolerances.
- Simulated cycle time includes measured reset physics steps, all action ticks, and a provisional 1 s handling allowance common to all arms. Holds and retries are part of those action ticks. `query_bytes` counts the visible RGB-D payload acquired, including dropped replies. It is not measured network traffic. Render wall time and file size are separate. Actual factory throughput requires timing on a physical installation.
- Aim for 95% clean success. The freeze gate requires at least 90% for each baseline variant on its clean development panel. Inspect every seed. A 40% relative violation reduction is a target. Use [ANALYSIS.md](ANALYSIS.md) for the simultaneous statistical decision rule, denominators and limits. Check power and attainable precision with development data, especially for rare violations. If the design is underpowered or the fixtures are dependent, leave inference disabled.

## Held-out evaluation

The holdout is logically separated by study ID, plan and command checks. It is not a private test server. A new revision changes the prospective placement block. Predeclare the comparison family, sample sizes, calibration and retry rules before test access. Use independent fixtures for external generalization. These scripts support conclusions only for the tested simulation settings.

```bash
cp -n "$M/review.template.json" "$S/review.json"
# Complete the review with evidence. Leave inference_ready false for exploratory studies.
python -B "$M/m03.py" --study "$S" freeze
bash "$M/run_stage.sh" "$S" test
```

The freeze records source, plan, checkpoint, development and review hashes. Preserve the printed digest outside the run directory before test execution. A hash alone cannot establish when a decision was made. The test launcher verifies the lock. The primary family uses the force-aware policy, recovery-only policy and matched wait. The unpenalized PPO comparison is descriptive. Do not revise the family or re-use test outcomes for tuning.

## Reporting and archiving

`report` checks stored evidence, replays the force and seating metrics, audits paired initial states and verifies the delay control. It creates a fresh report directory even for incomplete grids. Return code 2 signals missing data, a technical issue or a failed pairing audit. A complete negative result exits normally. The complete raw experiment remains in the study directory.

```bash
python -B "$M/m03.py" --study "$S" report development
# Use the report ID printed by the previous command.
python -B "$M/bundle.py" "$S" development REPORT_ID "$HOME/m03-development.zip"
```

The compact ZIP verifies the report against the episode receipts, reruns the analysis and includes checksums, analysis source, settings and metrics. No camera files, videos, weights or console logs are included. Review the text for private information before sharing. Keep original traces separately. Publish an entry in the [results register](results/README.md) for every completed study.

## CPU-only workflow checks

From the repository root with Python 3.11 and NumPy installed, run the command below. PyTorch enables the additional episode-loop checks. Temporary synthetic cases do not count as simulator evidence.

```bash
python -B -m unittest discover -s manipulation/m03 -p 'test_*.py'
```
