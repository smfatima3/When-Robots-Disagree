# Figure and table index

All figures: PDF for manuscript, SVG for editable vector artwork, PNG at 300 dpi for preview. Captions below describe the plotted evidence.

## F01_framework

Implemented information flow. The evaluator is isolated from sensor-only policy inputs. Mechanism illustration, not efficacy evidence.

Files: figures/F01_framework.pdf / .svg / .png
Source: source/adapters/query_selection.py; study_rollouts.py; robust_fusion.py

## F02_primary_outcomes

Recorded contact, success and collision-free success. Frozen 95% scene intervals; displayed rate bounds intersect [0,1]. Primary support-contact caveat applies.

Files: figures/F02_primary_outcomes.pdf / .svg / .png
Source: tables/T01_primary_methods.csv

## F03_joint_effects

Natural-panel paired contrasts. Reduced recorded contacts do not establish a joint benefit: B3/B6 success noninferiority is not supported, B7 is inconclusive.

Files: figures/F03_joint_effects.pdf / .svg / .png
Source: tables/T02_joint_statistics.csv

## F04_six_ablations

Six frozen ablations, exploratory paired contrasts. Intervals are not family-adjusted. Full labels are in METHODS_AND_EXPERIMENTS.md.

Files: figures/F04_six_ablations.pdf / .svg / .png
Source: tables/T03_ablations.csv

## F05_mechanism_controls

Fresh, no-query, masked and shuffled evidence against matched wait; 20 paired development-independent test states, exploratory. No causal superiority established by an interval crossing zero.

Files: figures/F05_mechanism_controls.pdf / .svg / .png
Source: tables/T04_mechanism.csv

## F06_budget_tradeoff

Matched-subset budget frontier; descriptive means, no test-time operating-point selection.

Files: figures/F06_budget_tradeoff.pdf / .svg / .png
Source: tables/T05_matched_budget_frontier.csv

## F07_robustness_and_scaling

All E05 robustness and actual-team-scaling groups. Empty cells were not allocated; methods and factors were not fully crossed.

Files: figures/F07_robustness_and_scaling.pdf / .svg / .png
Source: tables/T06_robustness_rates.csv

## F08_runtime_and_communication

Natural-panel resource trade-offs. Actual payload bytes and team query counts are recorded; waiting is not evidence of safe task completion.

Files: figures/F08_runtime_and_communication.pdf / .svg / .png
Source: tables/T01_primary_methods.csv

## F09_reproduction_agreement

419 fresh-environment reproduction runs; identical initial RGB hashes, non-identical timed closed-loop outcomes. Original and reproduction rows remain separate.

Files: figures/F09_reproduction_agreement.pdf / .svg / .png
Source: audit/reproduction_comparison.json

## F10_estimator_calibration

Separate development calibration, three training seeds per critic variant. No test-data calibration or reliable-risk claim is inferred.

Files: figures/F10_estimator_calibration.pdf / .svg / .png
Source: tables/T13_estimator_calibration.csv

# Tables

- **T01_primary_methods** (14 rows): Seven methods, natural and congestion panels separately; frozen scene-aware rates and recorded costs.
- **T02_joint_statistics** (6 rows): Frozen P-minus-baseline paired scene-aware contrasts. Three joint claims; success noninferiority margin 2 pp.
- **T03_ablations** (13 rows): Frozen exploratory paired contrasts; ablation minus P, mechanism treatment minus wait, or stress minus same-method default. No adjusted superiority claim.
- **T04_mechanism** (4 rows): Frozen exploratory paired contrasts; ablation minus P, mechanism treatment minus wait, or stress minus same-method default. No adjusted superiority claim.
- **T06_robustness_contrasts** (41 rows): Frozen exploratory paired contrasts; ablation minus P, mechanism treatment minus wait, or stress minus same-method default. No adjusted superiority claim.
- **T08_all_evaluation_metrics** (73 rows): All measured metrics by stage, panel, method and condition; missing fields retained as NA. Raw rates are recorded endpoints, not validated injury metrics.
- **T06_robustness_rates** (41 rows): Every frozen stress condition, with costs and diagnostics.
- **T07_team_scaling** (6 rows): Physical 3/4-robot stress groups. Matched two-robot reference contrasts are in T06.
- **T05_matched_budget_frontier** (4 rows): Same episode subset across budgets; descriptive frontier. Budget 2 reuses identical E03 records.
- **T12_E01_diagnostics** (2 rows): E01 final development diagnostic panels; not main-study estimates.
- **T13_estimator_calibration** (15 rows): Fifteen checkpoints, scene-disjoint calibration. These are development estimates, not test risk calibration.
- **T09_reproduction_pairs.csv**: 419 matched original/rerun rows, initial-image agreement and endpoint deltas.
- **T10_failure_taxonomy.csv**: 855 unique P contact/success records; observational diagnostics and unresolved causal labels.
- **T11_contact_measurement_flags.csv**: post-outcome contact-normal/timing audit, not relabeled endpoints.
