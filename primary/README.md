# SafeBelief — paper-writing results package

This package contains the completed primary Habitat results, frozen statistical analysis, reproduction comparison, editable figure sources, and a framework overview. **It contains no videos.**

Start with [RESULTS_GUIDE.md](RESULTS_GUIDE.md), [METHODS_AND_EXPERIMENTS.md](METHODS_AND_EXPERIMENTS.md), and [FIGURE_AND_TABLE_INDEX.md](FIGURE_AND_TABLE_INDEX.md).

## What is complete

- E03: 1,320 runs; E04: 1,480 runs; E05: 1,420 runs. Total: 4,220 original primary executions.
- E01 diagnostic review and E02 fitting/calibration records are included separately.
- E07 frozen statistics, completeness audit, sensitivity analysis, and all 419 reproduction runs plus comparison are complete.
- Ten figures are supplied in PDF, SVG and 300-dpi PNG. Tables have CSV/JSON; selected main tables also have Markdown/LaTeX.

## Interpretation needed before manuscript claims

The exploratory primary study does not establish the joint claim of fewer prohibited contacts without material success loss. The natural-panel B3/B6 comparisons are NOT_SUPPORTED; B7 is INCONCLUSIVE under the frozen procedure. Recorded contacts also have an unresolved support-surface classification concern; original endpoints have not been changed.

E07 full-clip visual review and causal adjudication are not complete. The package is ready for evidence-based drafting, not a declaration that every E07 acceptance criterion passed. See [PACKAGE_STATUS.json](PACKAGE_STATUS.json) and [LIMITATIONS_AND_REVIEW_STATUS.md](LIMITATIONS_AND_REVIEW_STATUS.md).

Cross-transfer generalization is reserved for supplementary materials and is currently incomplete. Videos are reserved for supplementary materials and the project page. Do not write that an independent-simulator study has established generalization.

Rebuild the figures with: python scripts/build_figures_tables.py
