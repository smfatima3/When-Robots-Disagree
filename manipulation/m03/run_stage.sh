#!/usr/bin/env bash
# One requested stage at a time. No cloud provisioning or automatic publication.
set -euo pipefail
umask 077
[[ $# == 2 ]] || { echo "Usage: bash run_stage.sh STUDY {smoke|baseline|calibration|development|test}" >&2; exit 2; }
dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)"
study="$1"
panel="$2"
run() { python -B "$dir/m03.py" --study "$study" "$@"; }
case "$panel" in
  smoke)
    [[ -e "$study/study.json" ]] || run init
    run doctor
    run train --smoke
    ;;
  baseline)
    run train
    ;;
  calibration|development|test) ;;
  *) echo "Unknown panel $panel" >&2; exit 2 ;;
esac
run evaluate "$panel"
run report "$panel"
if [[ "$panel" == calibration ]]; then
    python -B "$dir/inspect_runs.py" "$study" --calibration
else
    python -B "$dir/inspect_runs.py" "$study"
fi
