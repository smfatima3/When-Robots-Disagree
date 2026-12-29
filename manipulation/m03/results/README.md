# M03 results register

**No Isaac Lab measurements are available yet.** This register tracks measured runs, including negative results and stopped studies. The budget below comes from [experiment.json](../experiment.json). It is not an outcome table.

| Panel | Planned episodes | Evidence available |
| --- | ---: | --- |
| Smoke | 3 | None |
| Clean baseline | 80 | None |
| Calibration | 300 | None |
| Development | 1,000 | None |
| Prospective test | 4,000 provisional | None |

## Publication checklist

1. Add one directory per study ID and revision. Include the source commit, plan and review digests, task version, hardware, training seeds, checkpoint hashes and accounting of planned, observed, failed and missing runs.
2. Store the audited Markdown report and summary JSON. Link a checksum-verified compact evidence package and the access location for raw traces. Review private text and asset permissions first. Keep videos outside the main results package.
3. Include the baseline, calibration, development and held-out stages separately. Preserve aborts, timeouts, excessive load, contact, verification delay, success and violation-free throughput. Link the [incident notes](../FAILURES.md).
4. Record execution status separately from statistical support. Explain exclusions, interrupted attempts, unsupported hypotheses and limited generalization.

The previous [Habitat evidence](../../../README.md#data-guide) concerns navigation. It does not count toward these totals.
