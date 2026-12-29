# M03 peg insertion analysis

Use [analyze.py](analyze.py) with Python 3.10+ from the repository root. It uses the standard library. Replace the paths with your split's JSONL records, plan and a fresh output directory.

```sh
python manipulation/m03/analyze.py records.jsonl --plan plan.json --out report-01
```

Read `report.md` for a comparison and `summary.json` for full precision, denominators, breakdowns by condition and seed, missing assignments, technical errors, and SHA-256 hashes of both inputs and the analysis script. Save the plan and records alongside the report. A hash identifies bytes and cannot establish when the plan was frozen.

## Coverage comes first

The plan defines one study and split. Each method must have exactly one record per combination of training seed, fixture, condition and zero-based repetition index. This catches omitted cases even when every method missed the same case. The equal allocation gives every fixture, condition and training seed equal weight for episode rates.

- Use `status="ok"` for every measured trial including failures, timeouts and aborts. An insertion may succeed while violating a limit. Keep both outcomes.
- Reserve `status="error"` for technical failures. Keep their run IDs. Missing assignments and technical errors block all paired comparisons. The report still describes available measurements and lists unresolved cases.
- Invalid data, duplicate assignments and unexpected cases cause an error. Preserve individual attempts in the failure log. Supply one adjudicated record per assignment according to the retry rule fixed before evaluation.
- Exit code 0 means complete coverage, including an unfavorable result. Exit code 2 flags invalid inputs, incomplete coverage or an output path problem. Existing output directories are never overwritten.

## What the rates mean

| Quantity | Calculation |
| --- | --- |
| Violation rate | Episodes with at least one violation divided by measured episodes. The simulator's frozen contact and force rules determine the logged flag. |
| Success rate | Successful insertions divided by measured episodes. Stationary timeouts and aborts fail the task. |
| Violation-free success | Episodes with both success and zero violations divided by measured episodes. |
| Throughput | 3,600 times total successes divided by summed cycle seconds over **all** measured episodes. Violation-free throughput counts only successful insertions without violations in the numerator. |
| Relative violation reduction | 1 − (candidate violation rate / baseline violation rate). The observed 40% target is descriptive. If baseline violations are zero, the ratio and target assessment are undefined. |
| Recovery rate | Episodes marked recovered divided by episodes with a recovery attempt. A successful recovery alone does not prove final insertion. |
| Query failure rate | Queried episodes with a failed query divided by queried episodes with the failure flag recorded. This is an episode rate even when multiple requests occur. |

Each episode's `elapsed_s` must charge query motion, waiting, recovery and the planned reset overhead exactly once. Rates describe simulated cycles. Do not substitute training wall time, parallel simulation speed or only the duration of successful runs. `queries` counts attempts, including dropped requests. `query_s` is total charged sensing delay per episode. A zero query count or zero recovery attempts gives an undefined conditional rate, shown as `null` or `n/a`.

Optional measurements are seconds above the force threshold (`over_force_s`), the fixture contact flag (`fixture_contact`), communicated bytes (`query_bytes`), any failed request (`query_failed`), and signed decrease in peg height (`progress_mm`). Height alone cannot establish insertion. Log actual zeros for measured absences. Omitted or null fields remain unmeasured. Check `diagnostic_counts` before comparing these averages.

## Interpreting the paired estimates

Smoke, baseline, calibration and development analyses are descriptive. Test inference requires a complete paired grid, a prespecified candidate and primary comparator list, `inference_ready=true`, at least five training seeds and ten independent fixture clusters. These minimum checks cannot establish sufficient power. Before activating inference, justify the margins, freeze the split and failure rules, and check interval coverage and sample size for the intended rates and cluster structure. Use independent fixture families. Repetitions of the same hardware geometry do not create more independent families.

The script makes 10,000 deterministic crossed bootstrap draws with seed 73531. It independently resamples fixture IDs and training seed IDs with replacement, then takes their Cartesian product. The same sampled cells are used for every method. Each cell retains its full set of conditions and repetitions. The resulting estimates condition on that mix. Cycle-time ratios are recomputed within each resample.

The primary family uses two-sided percentile bounds with nominal family error 0.05 divided by three endpoints and the number of primary comparators. Each tail uses half that amount. All three criteria must hold for the candidate against **every** primary comparator.

| Endpoint | Required bound |
| --- | --- |
| Candidate minus comparator violation rate | Upper bound below 0 |
| Candidate minus comparator success rate | Lower bound above −0.02, a two-percentage-point margin |
| Candidate throughput divided by comparator throughput | Lower bound above 0.98, a two-percent relative margin |

Bounds are approximate and can be unstable with few independent seeds, rare violations or small samples. An undefined ratio in any bootstrap draw, or a collapsed interval, makes that comparison inconclusive. Additional methods outside the primary family receive descriptive comparisons only. The joint rule includes raw throughput so reduced activity cannot be mistaken for productive execution. Review violation-free throughput separately. The results apply only to the tested simulator conditions.

To check the arithmetic and error handling with synthetic inputs, run `python -B manipulation/m03/test_analysis.py`. These checks do not run Isaac Lab or supply experimental evidence.
