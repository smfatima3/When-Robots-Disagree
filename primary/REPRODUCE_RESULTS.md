# Reproduce this writing package

The notebook environment is /home/ec2-user/SageMaker/safebelief/runtime/analysis/bin/python.

1. From the package directory, run that Python executable on scripts/build_figures_tables.py. It regenerates tables and all ten PDF/SVG/PNG figures from records and copied frozen analysis.
2. Frozen inference can be rerun in a new, nonexistent output directory: PYTHONPATH=source python -m analysis.primary_results records/primary_4220.jsonl NEW_OUTPUT protocol/test_manifest.json
3. Compare generated analysis JSON with audit/frozen_analysis.json. Do not overwrite the historical analysis. Sensitivity output is in audit/frozen_sensitivity.json.
4. The 419 fresh-environment reruns are in records/reproduction_419.jsonl; per-row deltas are in tables/T09_reproduction_pairs.csv.

Requirements: Python 3.10, NumPy, SciPy, Matplotlib. Exact notebook reconstruction/provenance is preserved in audit and protocol. Raw simulator reruns require the original licensed HSSD assets, model snapshot, small critic weights and full environment; this compact writing ZIP is not that deployment bundle.

No videos are included. Do not rerun scripts/review_full_clips.py unless intentionally resuming the unfinished review with access to the notebook video archive.
