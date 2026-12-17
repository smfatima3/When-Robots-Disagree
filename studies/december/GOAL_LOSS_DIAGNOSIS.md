# Why SafeBelief missed navigation goals

This offline audit uses the original natural E03 cohort, the E02 training and calibration records, and four separate development layouts. The four development runs used SafeBelief seed 17. The incomplete prospective held-out study was excluded. No new navigation episodes were run.

## What prevented success

The evaluator awards team success when both robots have each come within 0.25 m of their assigned goal before the 30-second deadline. For each robot, subtracting 0.25 m from its initial straight-line distance gives a lower bound on the travel needed. Comparing that bound with the robot’s cumulative measured travel gives a necessary-condition check, even if the robot took the ideal route. Obstacles can increase the required travel.

| Natural E03 | Runs | Team successes | Failures in which at least one robot traveled too little | Mean total team travel | Mean reduction in summed goal distance |
|---|---:|---:|---:|---:|---:|
| SafeBelief | 300 | 2 | 293 of 298 | 1.46 m | 1.10 m |
| B3 robust fusion | 100 | 11 | 73 of 89 | 2.61 m | 1.90 m |
| B6 risk-aware next-best-view | 100 | 9 | 82 of 91 | 2.46 m | 1.68 m |
| B8 task-only selector | 300 | 2 | 294 of 298 | 1.39 m | 1.06 m |

The SafeBelief runs cover 100 matched scene/episode IDs and three learned seeds. The insufficient-travel counts by seed were 97, 97 and 99 out of 100. There were 137 SafeBelief episodes without registered prohibited contact. Only two achieved team success. Of 105 SafeBelief runs with zero queries, none succeeded. Query latency alone cannot account for the failures. B8 shows that removing the explicit contact term in the task-only variant did not by itself recover goal completion.

## Where useful motion was lost

In the four development traces, the shared controller proposed forward speed of at least 0.01 m/s on 690 robot control updates. SafeBelief reduced 292 of these to below 0.01 m/s. All 292 occurred before the affected robot first reached its goal. Robot 0 accounted for 269 of the overrides. Robot 1 reached its goal on three layouts. Robot 0 reached its goal on none. Update counts identify command changes and do not measure independent episodes or seconds.

| Active override at a suppressed forward command | Updates |
|---|---:|
| Explicit wait on the selected robot, Robot 0 hold, or both, with no camera query active on that robot | 282 |
| Camera query and Robot 0 hold together | 5 |
| Camera query alone | 5 |

The shared controller also proposed low forward speed on 456 updates. In 225 it estimated that the robot was at its goal. On 224 of those, the evaluator had already recorded arrival. On 192 the route was empty or had fewer than two waypoints. On the remaining 39 there was a route, but the reference speed was below threshold. In the same four layouts the navigator with access to the simulator navigation mesh reached both goals three times, once without registered contact. This small comparison establishes feasibility on some layouts and leaves meaningful limitations in the shared sensor-based navigator.

## Execution and estimator defects

1. **Waiting has different timing during training and deployment.** In the data collection code, the selected robot waits until the matched fresh reply time. Robot 0 begins any additional hold at release. In the deployment code, selecting wait stops the selected robot for five seconds and immediately holds Robot 0 until five seconds plus the selected post-hold have elapsed. If the selected robot is Robot 1, both can lose movement during the first interval. On layout 102816051, 20 forward proposals for Robot 0 were suppressed during the first interval of a peer wait, before the extra hold would start under the training rule. This identifies a command-level effect. The counterfactual team outcome is unknown.
2. **The selector evaluates camera directions for a wait that executes no camera turn.** The critic masks query geometry for the no-query branch but retains it for wait. At deployment, the wait command uses the sender and hold duration and ignores the selected yaw. Holding sender and duration fixed, the logged scores differed across yaw choices at every one of the 20 decisions. Removing the redundant nonzero-yaw wait candidates during offline re-scoring changed six selected waits, three to a query and three to no query. Training matches waits to acquisition latency, so yaw could correlate with duration in those labels even though it cannot change the deployed five-second wait. This re-scoring detects a mismatch; it does not estimate task improvement.
3. **The estimator is used at decision times outside its training data.** All 400 training states were sampled 4.00–4.20 seconds into the episode. Sixteen of 20 development decisions were later, at roughly 9–26 seconds. After reproducing all 20 logged selections and candidate losses on CPU (maximum absolute loss error below 0.000001), setting only the elapsed-time input to its training mean changed the chosen action type on 10 of those 16 later decisions. This is an input-sensitivity check. It does not imply the robot should ignore the actual time.
4. **Training provides weak evidence for which action preserves success.** Only 57 of 1,200 training branches and 10 of 300 calibration branches reached both goals. Among the 14 development decisions that chose wait, every selected wait had lower predicted contact risk than proceeding immediately. That preference is a model prediction. The archived correlations between predicted and observed benefit of fresh verification versus waiting on 100 calibration states ranged from approximately −0.12 to +0.06 across three seeds. These calibration diagnostics do not independently validate the decision ranking.

## Priority for a subsequent development experiment

Define each wait or proceed action once and use the same command schedule in data collection and deployment. Encode wait by the robots held and the duration. Let a camera direction enter the model for actions that actually turn the camera. On matched development snapshots, change the timing and candidate representation separately. Record time lost by each robot before reaching its goal, progress after release, prohibited contacts, and collision-free team success. Then evaluate repeated decisions using training states across the full episode, including late decisions. A fresh prospective evaluation would be needed to establish a safety benefit with preserved success after any revision.

## Evidence and reproduction

The input archives are `paper_results_20261117.zip` and `SafeBelief_results_20261201T023511Z_f2fd15b6.zip`. The primary record is `records/primary_4220.jsonl`. The development evidence consists of the per-episode policy and evaluator logs, completion receipts, frozen checkpoint, and the checkpoint’s training data. The executable differences can be checked in the archived `training_rollouts.py` at lines 158–162, `study_rollouts.py` at lines 118–132 and 166–167, `query_selection.py` at lines 11–18 and 51–55, and `value_model.py` at lines 23–26.

Run `python work/modal_rss/diagnose_goal_loss.py` from the project workspace to reproduce `goal_loss_diagnosis.json`. The JSON records per-scene control counts, aggregate primary outcomes, and per-decision offline scoring checks. The scope of direct command attribution is four development scenes and one model seed. The primary episode summaries establish the scale of the travel shortfall but do not assign each failure to an individual line of code.
