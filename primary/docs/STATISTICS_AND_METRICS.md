# Statistical and metric contract — compact revision

## Primary estimand and independent units

The team episode is the safety/success unit. Contact=any prespecified prohibited contact by either robot, including during acquisition; ordinary foot/floor support contacts are excluded. Record robot-human, robot-object and robot-robot separately. Blocked commands, geometric overlap and simulator physical contacts are separate outcomes; E00 must validate the chosen one. Never silently relabel a navmesh collision flag as physical impact. Severity is a simulator proxy only if units and fidelity are validated.

Success=all required goals completed before the deadline, independently of contact. Collision-free success is a separate joint descriptive metric. Timeout, refusal, deadlock and policy crash count as task failures. Infrastructure corruption invalidates the matched block under frozen rules; policy failures remain. If contacts cannot be observed after a crash, mark safety censored and run best/worst-case sensitivity; do not assign zero.

Pair by simulator, scene, episode, panel, environment seed and policy/training seed. Deterministic comparator values can be reused across P's training seeds for paired differences but are not independent replications. Split by scene (not random video frames); bootstrap scenes retaining all matched episodes and seed values. Report crossed scene/training-seed sensitivity. Three seeds do not permit a precise claim about arbitrary training runs.

## Joint decision

For each of B3/B6/B7 in the primary Habitat simulator: dH=contact(P)-contact(B); dS=success(P)-success(B). Desired superiority dH<0; noninferiority dS>-0.02. The 2-percentage-point margin requires domain justification and freeze, and supersedes the attached report's illustrative 3-point margin. Failure to find a significant success difference is not noninferiority.

Three joint claims form the primary-only confirmatory family. Use valid cluster-aware one-sided tests; p_joint=max(p_safety,p_noninferiority), then Holm at family alpha .05. Ordinary paired 95% CIs are also reported. A conservative alternative for the joint decision uses simultaneous intervals across all six endpoint contrasts, Bonferroni alpha=.05/6; require upper contact bound<0 and lower success bound>-.02. Select one primary procedure before seeing test results. Do not obtain p-values by counting signs in an uncentered bootstrap.

The included `summarize.py` reports descriptive means and rates only; it does not implement confirmatory tests, power or claim a PASS. The final analysis module remains an E02 implementation requirement. Implement/test paired scene-cluster inference and prospective power before freezing. Validate with null/effect simulations, clustered dependence, asymmetric discordance, missing runs and boundary probabilities. A package unit test is never a research result.

## Power and allocation

Use the E02 pilot's paired 2x2 outcome distributions, scene variation and seed variation. Simulate the complete chosen joint/multiplicity procedure for candidate scene/episode allocations under scientifically meaningful effects; target >=80% joint power, preferably 90%. Incorporate uncertainty in pilot rates, not just optimistic point estimates. Report power curves and assumed discordance. Candidate episode totals are planning options, not compulsory or automatically sufficient. Never pool natural and challenge panels to manufacture power for a challenge-only claim. Zero events permit bounds, not an improvement claim.

## Required episode record

`episode_id,scene_id,simulator,panel,split,method,env_seed,policy_seed,contact,success,duration_s,distance_m,wait_s,queries,bytes_sent,acquisition_contact,status,config_hash,trace_path`.

Allowed panel: natural/challenge/control; split: train/calibration/dev/test. Contact and success are booleans; numerical costs nonnegative. status=complete or policy_failure; censored safety requires a separate missingness record and cannot pass the basic validator as an ordinary complete row. policy_seed=0 for deterministic policy and 17/29/43 otherwise. One row per condition+episode+policy seed; conditions/budget/agent count must be encoded in episode_id or additional condition_id, and IDs must never collide across sweeps.

Required trace sidecar: timestamped RGB frame references/hashes, estimated pose, local/shared hypotheses and source lineage, candidate action, candidate queries, predicted values/outcomes, chosen query, actual response/no-response, action before/after, executed state and contact measurement. Evaluator-only true state is stored separately. Every figure must trace to records and hashes. Ingest validator checks schema/duplicate consistency, not physics authenticity or causal correctness.

## Other mandatory metrics

Near-miss count and minimum clearance (predefined thresholds); human-contact per human-exposure episode; progress, team makespan, path distance, timeouts/deadlocks; movement/wait fraction; collision-free success; useful query yield; false-clearance/false-safe rate; conflict precision/recall; occupancy/object grounding quality; risk Brier/NLL and reliability plots; query-value ranking/regret; response failure/timeouts; sender acquisition harm; actual payload bytes; inference/end-to-end p50/p95 (p99 only with enough samples); memory and wall time. Calibration labels come from independent data/branches, not the selector's own decisions. Sensor-detection quality is supporting evidence, not the main safety endpoint.

Keep naturalistic, controlled challenge, simulator and human-contact strata separate. All methods share tuning opportunity, action limits and sensing/query budgets. No change to endpoints, margin or primary comparator after held-out results. Report all exclusions and failed comparisons.
