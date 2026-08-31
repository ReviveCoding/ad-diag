#!/usr/bin/env bash
set -euo pipefail

cd /mnt/c/Users/bjw-0/Downloads/ad-diag
stamp="$(date -u +%Y%m%dT%H%M%SZ)"
mkdir -p artifacts/logs
PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}" \
    .venv/bin/python -m ad_diag.contract_coverage "$@" \
    2>&1 | tee "artifacts/logs/contract-coverage-$stamp.log"
