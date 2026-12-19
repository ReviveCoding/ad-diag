#!/usr/bin/env bash
set -euo pipefail

script_path="$(realpath -- "${BASH_SOURCE[0]}")" || exit 1
cd -P -- "${script_path%/*}/.." || exit 1
command="${1:-twin}"
stamp="$(date -u +%Y%m%dT%H%M%SZ)"
mkdir -p artifacts/logs
PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}" \
    .venv/bin/python -m ad_diag.digital_twin "$command" \
    2>&1 | tee "artifacts/logs/digital-twin-$command-$stamp.log"
