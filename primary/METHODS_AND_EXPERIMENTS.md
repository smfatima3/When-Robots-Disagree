# Methods and experiments

## Methods

| ID | Implemented comparison |
|---|---|
| P | SafeBelief: calibrated response/outcome critic, action-conditioned expected loss, query/no-query/wait choices and response-dependent continuation |
| B0 | Ego-only RGB-D occupancy and common navigation |
| B3 | Age-aware robust shared fusion without active visual query |
| B5 | Visibility-weighted Bernoulli map-entropy query selection |
| B6 | Declared risk-aware next-best-view adaptation: private online RGB-D Gaussian maps, rendered Fisher information, AVaR mask and consensus optimization |
| B7 | Declared safety-constrained active-perception adaptation: Fisher ascent and constrained QP modifying common nominal control |
| B8 | Task-only learned query value, with contact loss removed |
| A1 | Remove action-related critic features; separately trained critic |
| A2 | Collapse disagreement-related critic features; separately trained critic |
| A3 | Remove source-lineage treatment in fusion and critic training |
| A4 | Replace response-distribution expectation by the most probable response |
| A5 | Omit acquisition harm from harm target and deduct modeled query delay from query cost |
| A6 | Remove fusion and outcome/response temperature calibration |
| RANDOM | Random feasible sender/orientation query control |
| FIXED | Fixed-frequency budgeted query control |
| CONSERVATIVE | Conservative navigation/stop control |

B6/B7 are documented adaptations, not unmodified author implementations. Read protocol/BASELINE_ADAPTATION_REVIEW.json before describing their fidelity. B7 retains its native constrained-control objective; common nominal limits do not imply identical executed control.

## Stages and counts

| Stage | Question / execution | Evidence |
|---|---|---|
| E00 | Instrumentation and policy/evaluator separation | Protocol/source contracts; measurement report provenance |
| E01 | Controlled conflict/action/evidence causality and real-query headroom | 72 controlled + 12 natural branches; developmental, not efficacy proof |
| E02 | Small critic training and calibration | 1,200 training + 300 calibration rollouts = 400 + 100 matched states; 15 checkpoints |
| E03 | Seven-method primary comparison | 1,320 runs; 100 natural + 20 congestion environment IDs, 20 held-out scenes |
| E04 | Six ablations, mechanism controls and budgets | 1,480 runs; use the frozen allocation rather than counting reused references as new runs |
| E05 | Robustness and actual 3/4-robot scaling | 1,420 runs; one-factor stress and one mixed condition |
| E06 | Independent simulator / industrial transfer | Deferred; no completed independent-simulator generalization claim |
| E07 | Analysis, reproduction and evidence review | Statistics and 419 reruns complete; visual and causal review unfinished |

The comparative 200-episode pilot described in the original planning document was closed by user instruction. The final allocation was prospectively designated exploratory; no 80% power claim is supported. Three learned seeds are 17, 29, 43. Deterministic baselines run once per environment ID, never three pseudo-replicates.

## Physical and sensing setup

Frozen Qwen/Qwen2.5-VL-7B-Instruct revision cc594898137f460bfe9f0759e9844b3ce807cfb5; Habitat-Sim/Bullet; RGB-D 320×240 with 90° horizontal FOV; nominal body half-extents 0.2/0.25/0.2 m. Online poses use registered anchors then RGB-D PnP/ICP. True poses, ray labels and contacts are evaluator-only.

Common nominal limits: 0.25 m/s, 0.6 rad/s; at least a 0.2 s control period plus measured computation delay; team goal tolerance 0.25 m and deadline 30 s. Primary budget: two team queries per rolling 10 s, first allowed after 4 s. Physical camera/body rotation and inference consume world time. Acquisition and response timeout: 5 s. Invalid/late/lost responses retain current depth-derived belief.

## Statistical interpretation

Natural and congestion panels remain separate. Average trained seeds within matched episodes, then average within scene; the estimand weights scenes equally. The frozen procedure uses approximate scene-cluster t tests, with conservative bounded-variable handling at zero variance. Three joint P-versus-B3/B6/B7 claims use p_joint=max(p_safety,p_success_noninferiority) followed by Holm correction at family alpha 0.05. The success margin is 0.02.

Intervals in original outputs are preserved. Proportion plots intersect interval endpoints with [0,1] only for display; CSV/JSON retain exact bounds. Ablation/mechanism/stress contrasts are exploratory and are not multiplicity-adjusted efficacy claims. Sensitivities retain the frozen analysis and do not replace it.
