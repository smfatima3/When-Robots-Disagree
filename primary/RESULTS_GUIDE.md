# Results guide for paper writing

## Research question

Does action-conditioned verification of conflicting shared visual beliefs reduce recorded physical safety violations while preserving team task success? The proposed mechanism is shown in F01. The answer must use the joint endpoint rule, not contact alone.

## Suggested paper organization

1. **Method:** F01 and METHODS_AND_EXPERIMENTS.md describe evidence fusion, action-conditioned query valuation, physical acquisition, frozen visual grounding and fallback.
2. **Experimental setup:** 20 held-out HSSD scenes; frozen Qwen2.5-VL-7B; common navigation limits; actual two-robot primary rollouts and 3/4-robot scaling. Natural and congestion panels stay separate.
3. **Main comparison:** T01/F02 show seven methods. T02/F03 give paired effects and uncertainty; use both safety and success.
4. **Mechanism and ablation:** T03/F04 and T04/F05 explain component and evidence-versus-wait comparisons. They are exploratory.
5. **Costs and robustness:** T05/F06, T06/F07, T07 and T08/F08 cover query budgets, stress, scaling, timing, clearance and communication.
6. **Reproducibility:** T09/F09 and audit/reproduction_comparison.json report rerun agreement without claiming bitwise determinism.
7. **Development diagnostics:** T12 and T13/F10 document E01 and E02 separately from held-out findings.

## Main results, exact frozen estimates

All differences below are P minus baseline; intervals are 95% scene-aware intervals. The success noninferiority margin is −2 percentage points.

| Panel | Comparator | Contact difference, pp (95% CI) | Success difference, pp (95% CI) | Joint Holm p | Decision |
|---|---|---|---|---|---|
| natural | B3 | -12.67 [-21.99, -3.34] | -10.33 [-15.92, -4.75] | 1.0000 | NOT_SUPPORTED |
| natural | B6 | -12.67 [-20.76, -4.57] | -8.33 [-12.96, -3.71] | 1.0000 | NOT_SUPPORTED |
| natural | B7 | -4.67 [-10.66, 1.33] | 0.67 [-0.73, 2.06] | 0.1798 | INCONCLUSIVE |
| challenge | B3 | -10.00 [-22.50, 2.50] | -28.33 [-49.37, -7.30] | 1.0000 | NOT_SUPPORTED |
| challenge | B6 | -5.00 [-12.63, 2.63] | -23.33 [-44.87, -1.80] | 1.0000 | INCONCLUSIVE |
| challenge | B7 | -5.00 [-16.62, 6.62] | 1.67 [-1.82, 5.16] | 0.5689 | INCONCLUSIVE |

The contact differences describe the frozen recorded endpoint and remain qualified by the measurement audit. A lower contact rate coupled to lower success can reflect reduced task execution. Do not translate it into injury prevention, formal guarantees, or demonstrated useful safety improvement.

## Reproduction

All 419 selected runs completed with 0 initial-image mismatches. Contact agreed in 372/419; success in 406/419; collision-free success in 411/419. Outcomes differ under real wall-clock asynchronous control; reruns are not pooled into primary rates.

## Source hierarchy

- records/primary_4220.jsonl is the primary record set; records/reproduction_419.jsonl is separate.
- audit/frozen_analysis.json and audit/frozen_sensitivity.json retain original analysis and sensitivity outputs.
- protocol/ contains the allocation, freeze, calibration/model manifests, adaptation disclosures, corrections and migration amendment.
- source/ contains the corresponding analysis and adapter code; scripts/build_figures_tables.py regenerates package tables and figures.
- development/ contains existing E01 record metadata; protocol/E01_FINAL_REVIEW.json and MODEL_FITTING_REVIEW.json provide development review evidence.
- Per-frame images, depth arrays, full physical traces, model weights and licensed scene assets remain at their original notebook locations. This compact writing package is not a complete asset mirror.

## Supplementary material and project page

Use this accurate placeholder: “Cross-transfer generalization evaluation is reserved for supplementary materials; its independent-simulator execution is not yet complete. Demonstration videos will be provided separately in supplementary materials and on the project page.”
Do not cite a transfer result, video link or supplementary table as completed until it exists. No videos are embedded in this package.
