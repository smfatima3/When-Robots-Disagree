# Metric dictionary

| Metric | Meaning / scope |
|---|---|
| contact | Any recorded prohibited active Bullet manifold involving a team robot; includes contacts during queries. Support-label validity remains under review. |
| success | Every assigned goal reached within 0.25 m by the 30 s deadline, independently of contact. |
| collision_free_success | success AND no recorded prohibited contact. |
| duration_s | Simulated episode duration, including timeout failures; not success-only completion time. |
| distance_m | Summed actual team path distance. |
| wait_fraction / movement_fraction | Recorded team motion/wait accounting; consult source for aggregation. |
| team_goal_progress_m | Initial minus final summed goal distance, not success. |
| team_spl | Recorded implementation-specific team SPL; inspect source/adapters/study_rollouts.py before a benchmark-standard SPL claim. |
| minimum_sampled_clearance_m | Minimum from 24 horizontal rays at three body heights, sampled 5 Hz, capped at 2 m; not exact mesh clearance. |
| near_miss_entries | Entries into 0 < sampled clearance < 0.1 m without active contact; summed over robots. |
| occupancy_brier / occupancy_nll | Preceding sensor-derived occupancy belief against evaluator-only sampled ray labels. Not semantic object accuracy or learned contact-risk calibration. |
| false_free_rate | Fraction of occupied evaluator ray labels with predicted occupancy below 0.35. Not a general false-safe action rate. |
| queries | Actual initiated team queries. |
| query_valid_responses / query_fallbacks | Recorded valid responses and fallback events. |
| useful_query_update_fraction | Implementation's delivered-update proxy; not verified prevented-contact yield. |
| query_latency_p50_s / p95_s | Pooled observed response/timeout latencies, with acquisition and delay accounting. |
| acquisition_contact | Team contact while a query is pending; not independently adjudicated observer-caused contact. |
| bytes_sent | Actual encoded message/image payload bytes charged by the implementation. |
| pose_error_p95_m | Evaluator-only planar estimated-versus-true pose error, summarized per episode. |
| timeout / deadlock | Recorded task failure / stalled-motion indicators; not proof of refusal causality. |
| wall_s / max_rss_mb | Process wall time and main-process memory; do not treat main RSS as whole-GPU/model memory. |

NA is missing/not defined, not zero. Human contacts, real-world injury severity, exact mesh clearance, test semantic precision/recall, and confirmed individual-query counterfactual benefit are not established metrics in these records.
