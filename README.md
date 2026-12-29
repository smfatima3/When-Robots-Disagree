# When Robots Disagree · SafeBelief

**When should a robot verify what it sees before it acts?** We measure the safety benefit of a fresh observation alongside the tasks completed and time spent obtaining it.

| Study | Status | Start here |
| --- | --- | --- |
| M03 · Franka Panda peg insertion | Experiment code and proposed protocol. GPU validation and training pending. | [Run the experiment](manipulation/m03/README.md) · [Issue log](manipulation/m03/FAILURES.md) · [Results register](manipulation/m03/results/README.md) |
| Habitat · two-robot navigation | 4,220 primary executions and 419 reproduction runs. The joint claim was unsupported. | [Data guide](#data-guide) · [CPU reproduction](#reproduce-the-statistics) · [Raw data](#check-raw-data) |

## Franka peg insertion

M03 uses a pre-grasped peg, a marked socket and a recurrent PPO policy. A wrist camera and an overhead camera provide alignment measurements. The study compares a fresh wrist observation with an equally long wait, recovery without verification, and two PPO policies. It measures excessive wrist loads, robot–fixture contact, completed insertions and violation-free insertions per simulated hour. M03 is a new task. It does not resolve the original navigation comparisons.

[Linux setup](manipulation/m03/SETUP.md) · [Camera model](manipulation/m03/VISION.md) · [Paired analysis](manipulation/m03/ANALYSIS.md)

## Habitat navigation archive

The original study asks whether a robot can reduce prohibited contacts while preserving navigation success by requesting a fresh view when a teammate's visual evidence conflicts with its proposed action.

![SafeBelief sensing, verification and control framework](primary/figures/F01_framework.png)

## What the original study found

Two robots navigated Habitat scenes with a common controller and frozen Qwen2.5-VL-7B-Instruct. Team success required both robots to reach their goals within 30 seconds. The natural panel used 100 paired environmental episodes across 20 scenes. SafeBelief ran three learned seeds per episode. Analysis averages those seeds within each episode and weights scenes equally.

| Method | Runs | Runs with a recorded prohibited contact | Both goals reached |
| --- | ---: | ---: | ---: |
| SafeBelief | 300 | 163 | 2 |
| B3 robust fusion | 100 | 67 | 11 |
| B6 risk-aware next-best-view | 100 | 67 | 9 |
| B7 safety-constrained active perception | 100 | 59 | 0 |

The original study did not establish the joint safety and task-success claim. Against B3 and B6, fewer contacts came with lower task success. The B7 comparison was inconclusive. The registered success margin was two percentage points. Support surfaces may have contributed to recorded contacts. The original endpoint is preserved. See the [paired comparisons and confidence intervals](primary/tables/T02_joint_statistics.md), [contact audit](primary/audit/contact_measurement_caveat.json) and [goal-loss investigation](studies/december/GOAL_LOSS_DIAGNOSIS.md).

## Data guide

| Study | Available records | Interpretation |
| --- | --- | --- |
| [Original Habitat evaluation](primary/records/primary_4220.jsonl) | 1,320 E03 baseline runs, 1,480 E04 ablation and control runs, 1,420 E05 stress runs | 4,220 primary executions. See the [experiment guide](primary/METHODS_AND_EXPERIMENTS.md) and [figure and table index](primary/FIGURE_AND_TABLE_INDEX.md). |
| [E07 reproduction](primary/records/reproduction_419.jsonl) | 419 repeated runs | Contact differed in 47 pairs and success in 13. Full visual adjudication remains incomplete. [Comparison](primary/audit/reproduction_comparison.json) |
| [Development evidence](development/) and [fitted models](inputs/fitted/) | Early probes and interrupted attempts, 1,500 training and calibration samples, 15 fitted checkpoints | The original analyses use only the registered primary cohort. |
| [December 1 study](studies/december/) | 40 development and replay rows, then 456 of 960 planned held-out rows | Interrupted. See the [missing assignments](studies/december/heldout_credit_stop_status.json) and [reviewed examples](studies/december/reviews/). |
| [December 5 repair](studies/repair/) | 52 development runs and 187 of 500 planned collection cases | The 184 paired cases yielded 552 branch samples. Three teams arrived before their scheduled decision. Refit and held-out evaluation are incomplete. |

Each line in a December `jobs.jsonl` file is one completed job. Its `rows` array contains one or more episodes. The repair [collection file](studies/repair/groups.jsonl) has one record per completed case, with separate training and calibration splits. The [plan](studies/repair/plan.json) defines all 500 assignments. Keep the two interrupted studies separate from the original results. E06 independent-simulator transfer remains open.

## Reproduce the statistics

From a fresh checkout, use Python 3.10 or later. Verification alone uses the standard library. Recomputing the historical statistics and figures runs on CPU.

```sh
python reproduce.py --verify-only
python -m pip install -r requirements.txt
python reproduce.py --figures
```

The last command reruns the saved analysis and checks it against the original statistics and group summaries. It writes to a new `reproduced/` directory. Pass `--out another-directory` for subsequent runs. The figure builder also reads archived development and reproduction summaries. [Original protocol](primary/protocol/) · [Simulator adapters](primary/source/adapters/) · [Statistical code](primary/source/analysis/)

## Run the Habitat workflow

[Open the SafeBelief notebook in Colab](https://colab.research.google.com/github/smfatima3/When-Robots-Disagree/blob/main/SafeBelief_Goal_Repair_A100.ipynb) or review the [notebook source](SafeBelief_Goal_Repair_A100.ipynb). The default `archive_only` mode downloads a pinned repository snapshot, verifies the inputs, and saves a checked ZIP to Google Drive. It runs on CPU. For a new simulation study, select an A100, set `MODE` to `development`, and follow the six modes in the notebook. New rollouts require the model weights, Habitat runtime, and scene assets. Use a distinct study ID for each revision. The public notebook uses its own study folder because its input manifest differs from the original private archive.

## Check raw data

The [release](https://github.com/smfatima3/When-Robots-Disagree/releases/tag/habitat-data-v1) contains 115 verified ZIPs totaling 35,885,382,808 bytes (35.89 GB). They cover the available records from the completed and interrupted runs. Download just the parts you need into `raw/`. Each numbered part is a standalone ZIP. [The goal-loss analysis](studies/december/GOAL_LOSS_DIAGNOSIS.md) uses three of these parts.

```sh
python verify_raw.py raw
```

The verifier checks the files you downloaded and reports how many of the 115 indexed archives it verified. For the 65 December and 46 repair parts, it matches the full member list and checks every run ZIP against the study receipts. For the [four early archives](provenance/early_archives.json), it checks the size and SHA-256 of each outer ZIP.

Each early archive contains a `paths.json` file that maps original paths to stored files and their SHA-256 digests. A stored path beginning with `repo/` points to the same bytes in this repository. Remove that prefix to find the file in your checkout. All other paths refer to members of the same ZIP. Several original paths can share a single stored copy.

For a quick check of all 115 ZIPs before extraction, use the [SHA-256 list](provenance/habitat-data-v1.sha256) with GNU Coreutils from the repository root. This command expects every archive to be present.

```sh
(cd raw && sha256sum --check ../provenance/habitat-data-v1.sha256)
```

## Provenance and data use

The [checksum index](provenance/checksums.json) covers the published evidence. The [duplicate map](provenance/duplicate_paths.json) identifies historical paths sharing one file. The [metadata log](provenance/metadata_changes.json) records original and public digests for redacted paths and cloud identifiers. Hashes quoted inside historical freeze documents refer to the original files. Run archives in the December receipts have a release asset name, byte length and SHA-256. See the [data release](https://github.com/smfatima3/When-Robots-Disagree/releases/tag/habitat-data-v1) for available assets and transfer status.

Scene renders derive from the [Habitat Synthetic Scenes Dataset](https://huggingface.co/datasets/hssd/hssd-hab) by the HSSD authors, under [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/). The simulator rendered these views with robot cameras, and review panels include overlays. The [scene manifests](inputs/manifests/) specify the revision and asset digests. Obtain the original assets and [Qwen weights](https://huggingface.co/Qwen/Qwen2.5-VL-7B-Instruct) from their respective publishers.
