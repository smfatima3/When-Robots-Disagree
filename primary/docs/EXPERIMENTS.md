# Active primary-only revision

User overrides: E00→initial E01→complete E01/E02→freeze→independent E03/E04/E05→primary E07. E06 is deferred. Execution completeness is independent of favorable findings. See protocol/USER_EXECUTION_OVERRIDE.md.

# Eight ordered execution stages

These consolidate work, not scientific requirements. Every stage specifies why, outputs and a gate. Stage completion and research success are separate. The runner records an output as EXECUTED_UNREVIEWED; an evidence review must authorize progression.

## E00 — Setup, source fidelity and measurement validation

**Phase:** preliminary. **Maps from:** P00–P02; report prerequisites.

Implement and validate the primary adapter first. Lock robot footprint, camera intrinsics/resolution, estimated pose source, velocities/acceleration, physics/control/sensor frequencies, task deadline/goal tolerance, contact predicate and units. Set the pilot query cap to 2 requests per 10 simulated seconds per team; idle and acquisition time count. Tune alternatives fairly on development only. Test 20 labelled positives/negatives covering obstacle, human, robot–robot, floor contact, blocked action, latency/timeout, simultaneous motion and replay. Native B6/B7 fidelity checks are E02 requirements before comparison, not E00 requirements. Require image-level annotations and evaluator/policy access separation. Secondary installation is deferred until E06 to save setup cost; its criteria are identical.

**Output:** stage-specific source_lock.json, sensor/contact tests and development scene manifest; the 20-episode timing profile is required before scale. **Gate:** measurement and execution checks pass; no hidden perfect map or collision-preventing API used as physical contact evidence. Missing assets/adapter/metric fidelity means BLOCKED. This stage is infrastructure, not proof of method efficacy.

## E01 — Conflict causality and feasible verification

**Phase:** preliminary. **Maps from:** P03–P04; report 01–04,12–13.

Sample up to 100 development decision states using a prespecified method-independent rule, covering natural occlusion/staleness, clean agreement, irrelevant disagreement and unresolvable conflicts. Maintain separate natural and controlled-intervention panels. Branch consistent-correct, conflicting and corrected evidence while preserving initial physical state and exogenous random seeds. Acquire real imperfect fresh views; compare no query and matched-duration wait. Hold evidence fixed and vary the proposed action: cross disputed area versus move away. Count actual contacts during continued motion, not only predicted risk. Preserve reactive actor responses after trajectories diverge.

**Output:** conflict precision/recall, false-safe rate, query resolution/errors/timeouts/cost, evidence→belief→action traces, paired contact differences, accessible-query oracle headroom. **Gate:** complete valid matched diagnostic branches and report whether causal headroom exists; B6/B7 comparison follows when implemented. Negative/inconclusive findings are valid. If all evidence branches behave the same, or every query is perfect/free, repair the experiment before training. This is developmental mechanism evidence, not confirmatory inference.

## E02 — Estimator, paired pilot and pre-test freeze

**Phase:** preliminary. **Maps from:** P05–P07; report 05 and G08/G14/G15.

Train/calibrate the small outcome/value estimator with scene-disjoint data. Run 200 paired development episodes across at least eight scenes for B3/B5/B6/B7/B8/P; B0 and weak fusion diagnostics can reuse E01 if identical. All compared methods use the same frozen episode panel. Run all three learned/policy seeds for variance estimation. Include wait-only/fixed-query controls on a prespecified subset. Report positive and negative cases, query ranking/regret, contact, success, costs and acquisition contacts. Twenty baseline contact episodes is a feasibility indicator, not a quota obtained by cherry-picking.

**Output:** pilot.csv, model/calibration hashes, power analysis and gate memo. **Gate:** Complete technically valid development and lock the primary protocol. Report headroom, ranking, safety/success estimates honestly; favorable findings are not a readiness prerequisite. Use an authorized, affordable resource plan; designate an underpowered study exploratory before testing. A suggested 20% relative contact reduction is a development target, not a result or acceptance criterion. Use REVISE/STOP/INCONCLUSIVE as appropriate. Freeze test scenes, sample sizes, weights, seeds, thresholds, margins, exclusions and analysis before E03. Register proposed work without a positive-results claim if empirical evidence is absent.

## E03 — One primary comparative rollout study

**Phase:** main. **Maps from:** M01; report 06–08,12.

Run B0/B3/B5/B6/B7/B8/P on the powered primary panel. Contact safety, success noninferiority, collision-free success, timeouts/deadlocks, SPL/team progress, waiting/movement, visual correction/calibration and resource metrics are computed from these SAME episodes. Do not launch separate success or safety experiments. Keep challenge and naturalistic panels separate. Use the locked operating point; no test threshold search.

**Output:** complete episode rows, per-step image/evidence/action traces, primary seven-method table, per-scene/panel intervals and failure videos. **Gate:** each comparison remains PASS/FAIL/INCONCLUSIVE under the locked joint endpoint rule. A broad claim cannot be rescued by selecting only the easiest comparator.

## E04 — Mechanism, six ablations and cost frontier

**Phase:** main. **Maps from:** M03–M05; report 04,09,11,13.

Select snapshot/episode subsets before test freeze: planning targets 200 snapshot states and 400 episode IDs, subject to power and scenes. Compare fresh query, same-duration wait, no query, random feasible query, risk-EIG query, and masked/shuffled returned evidence with equal delay. Existing-evidence/history inspection is a separate control. Include budgeted fixed-frequency verification and conservative-stop controls. Run A1–A6; reuse identical B5/B8/B0/P rows rather than duplicating. Use budgets 0/1/2/4 requests per 10 s, with thresholds selected on development. Retrain affected estimators with the same seeds. Charge acquisition collisions, both robots' task delay, compute and bytes.

**Output:** prevented-minus-induced contacts, beneficial query yield, action switches, ranking regret, six-ablation table and safety/success/cost frontier. **Gate:** complete the frozen controls and ablations; if evidence does not support improvement beyond waiting/alternatives, report NOT_SUPPORTED or INCONCLUSIVE and narrow claims. No individual causal certainty from nondeterministic replay.

## E05 — Compact robustness and team scaling

**Phase:** main. **Maps from:** M06–M07,M09; report 10 and G17/G18.

Use B3/B6/P and the relevant ablation only. One factor at a time: delay 0/0.5/2 s; packet loss 0/10/30%; duplicated lineage/correlated pose bias; confidently wrong agreement; wrong response; no reachable view; all-queries-fail boundary. Define physical occlusion recipes in E02 and include one mixed severe condition. Test 2/3/4 actual physical robots, maintaining a declared workload/density rule. Do not cross every model × simulator × corruption × team size. Suggested 100 paired episodes per stress level and 200 layouts per team size are planning values, not guaranteed power.

**Output:** team and exposure-normalized contacts, success, deadlocks, missed-dangerous-conflict rate, calibration, p50/p95 latency and bytes. **Gate:** report breakdowns and boundary failures; confidently wrong agreement limits a conflict-triggered method and must not be hidden.

## E06 — Independent transfer and second backbone

**Phase:** main. **Maps from:** M02,M08; report cross-domain gap added.

Run B3/B6/B7/P on the independent OmniGibson panel after the same instrumentation gate as E00. Freeze the method; allow only declared sensor calibration on separate data. E06 is deferred and outside this primary task; it would be required for a cross-simulator claim; do not pool different contact/severity definitions. On a prespecified primary subset, replace the visual backbone with Gemini ER 2 after verified access, or a separately pinned open visual model if unavailable. Compare B3/B6/P with the same planner to isolate perception transfer. Claim planner transfer only after replacing the planner too and adding a targeted-query/audit comparator where applicable. Scope this additional study to a declared subset, not all conditions.

**Output:** separate simulator tables, model/version/timing records, external-validity limitations. **Gate:** transfer must be measured, not inferred from rendering a second world. HumanoidToolBench and recorded real data are optional follow-up modules; omitting them forbids humanoid or real-world harm claims but does not invalidate a bounded simulation method paper.

## E07 — Locked analysis, reproduction and manuscript evidence

**Phase:** final. **Maps from:** F01–F05; report full evidence audit.

Validate completeness against the frozen manifest. Compute paired scene-aware effects, joint safety/utility decisions, multiplicity correction and sensitivities. Rebuild and rerun a hash-selected 10% of IDs with original logs preserved. Classify all P contact episodes and a stratified sample of successes: missed conflict, poor query value, wrong/late response, unsafe acquisition, planner/controller failure, unresolvable uncertainty. Review at least 50 clips or all failures if fewer; report actual annotators rather than invent agreement. Reproduce each figure/table from records and link every sentence claiming an improvement to its result ID.

**Output:** analysis JSON/CSV, reproducible figures, source/config hashes, bounded abstract, failure videos and final package. **Gate:** all required experiments completed or explicitly blocked; supported PASS claims only. No result claim follows from code tests alone.

## Source-report gap disposition

| Gap | Resolution |
|---|---|
| G01, G12 | E00 schema + E01 image annotations + E03 visual metrics; RGB-D input required |
| G02, G13 | E01 intervention and E04 response/wait controls |
| G03 | E01 imperfect real sensing, E05 query failures; no oracle online |
| G04, G05 | B6/B7 robust-fusion combinations, B8 task-only value, E04 ablations |
| G06 | E00 contact validation + E03 executed trajectories |
| G07 | E03 independent task success, E04 wait/conservative controls |
| G08 | 0.02 absolute margin; illustrative 0.03 in source report superseded |
| G09 | E03 full cost logs + E04 matched-budget frontier |
| G10 | E05 actual 2/3/4 robots with explicit workload and density |
| G11 | E04 six ablations plus reused B0/B8/evidence controls |
| G14 | E02 split/hash/freeze; no pilot rows in confirmatory data |
| G15 | E02 paired scene-aware power; no zero-event safety proof |
| G16 | Common controller; documented baseline exceptions; no treatment-only shield |
| G17 | Natural panel separate from synthetic interventions; confidently wrong agreement test |
| G18 | E05 failure boundaries + E07 complete failure taxonomy |

## Efficiency and sample accounting

The earlier worst-case main-study capacity estimate was `11*3*N_H + 5*3*N_O`. This revision is `7*3*N_H + 4*3*N_O`, a 31.25% reduction if N_H=N_O and all methods need three seeds. It excludes development, branches, ablations, stress and transfer-backbone runs; it is not a promised total cost reduction. Deterministic baselines run once, not three fake repeats. Count unique environmental episodes separately from rollout executions and decision-state branches. Estimate actual hours from 20 measured complete episodes before purchasing scale.

Main counts are chosen from prospective power, not from a blanket floor. Explore N=500/1000/1500/2000/3000/4000 per simulator; if inadequate, compute a larger requirement or report underpowered. Ideally use at least 20 held-out scenes per simulator; fewer scenes narrows scene-generalization claims. Reuse only identical closed-loop configurations; once evidence changes actions, subsequent trajectories must be simulated separately.
