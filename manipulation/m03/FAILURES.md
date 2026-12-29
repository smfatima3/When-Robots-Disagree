# M03 issue and failure log

Scope covers setup, implementation, validation and subsequent simulator experiments. The entries below are engineering findings. No Isaac Lab manipulation trials have been observed.

## Initial implementation review

| ID | Observation and impact | Action and status |
| --- | --- | --- |
| M03-01 | The [Habitat audit](../../studies/december/GOAL_LOSS_DIAGNOSIS.md) found insufficient travel in 293 of 298 SafeBelief failures. Waiting could suppress productive actions. | Bound verification to one request, record overrides and include a delay-matched control and productivity criteria. Effect on insertion unmeasured. |
| M03-02 | GitHub access was blocked on the initial connection and after a turn change. | Restored scoped network permission and verified the existing branch. No credentials are stored in this repository. |
| M03-03 | Two assumed upstream paths returned HTTP 404 during inspection. The RL Games wrapper is a subpackage and the peg task shares the FORGE YAML. | Checked the pinned registry, wrapper, task and trainer. Load by task ID. |
| M03-04 | The native trainer uses a common output folder across seeds, and its best checkpoint may be missing after short training. | Use separate attempt directories, final-epoch checkpoints and SHA-256 receipts. Checked selection on temporary files. |
| M03-05 | An absolute zero target can move the arm. A clipped hold can press down. The raw proposal differs from the smoothed target. | Encode and bound the current pose, use the projected filtered descent and log proposal, command and filtered action. CPU regression checks pass. |
| M03-06 | Factory can reset before returning a terminal observation. The stock geometric rule lacks a lower height bound. | Score before reset, require absolute height error, tilt and stable dwell. Replay traces independently. GPU timing still needs checking. |
| M03-07 | FORGE resamples its quaternion sign after constructing the reset observation. Global interval events can depend on preceding episodes. | Reset sign consistently, disable the global evaluation interval and compare paired reset snapshots. Verify on GPU. |
| M03-08 | Initial camera configuration disabled Fabric. GPU pose updates could be stale. | Enable Fabric, synchronize transforms, check camera pose and hidden-marker reference. Analytic camera checks passed. Real rendering remains open. |
| M03-09 | The initial contact binding used an incorrect count property and did not explicitly enable contact processing. | Use the PhysX sensor count and enable contact processing. Positive and negative simulator controls remain mandatory before interpreting contact metrics. |
| M03-10 | The initial communication counter measured archive size. A compressed frame archive includes extra calibration data. | Count acquired RGB-D bytes separately from file size and wall time. This does not measure transport overhead. |
| M03-11 | The preliminary analysis schema omitted the baseline label. | Added standalone baseline validation, tested partial and single-method input. The launcher treats the clean baseline as a development split. |
| M03-12 | A corrupted manifest raised a missing-key error before the digest was checked. | Validate digest first. Corruption regression passed. |
| M03-13 | The first end-to-end empty report raised an argument collision in the event journal. | Rename the report directory field. Missing grids now produce a report and exit 2. Regression passed. |
| M03-14 | The local preflight found Windows, Python 3.13, different PyTorch versions, no Isaac Sim, no RL Games and no NVIDIA/Vulkan tooling. Bash was installed under the Git runtime's sh executable. | Shell syntax and CPU checks are available. Linux RTX installation, training, camera and contact verification remain open. |
| M03-15 | The frozen Isaac Sim 5.1 research stack is no longer supported by NVIDIA. | Keep the pin for reproducibility, test the installation on an isolated host and treat migration as a separate revision. |

## Ongoing capture

The launcher writes structured `events.jsonl` records at study and panel level. Raw console output stays in private worker directories. Technical exceptions retain an attempt ID and error class. Registration failures, timeouts, violations, dropped observations and failed recoveries remain in the outcome records. A started attempt without a terminal event remains unresolved until inspected.

Run `python -B manipulation/m03/inspect_runs.py "$S"` after interruptions and at the end of every panel. Each invocation creates a new private incident index. It can list more than one event per failure. Do not infer episode counts from the number of events. Failed setup before study creation needs a manual entry using the local installer log.

For each distinct new defect append its ID, UTC date, study and run ID, expected behavior, observed symptom, affected records, cause or open hypothesis, correction commit, validation evidence and unresolved limitations. Keep secrets, personal paths and raw credentials out of the public log. Never edit failed trials into successes. Use a new study revision when behavior changes.
