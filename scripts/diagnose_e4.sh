#!/usr/bin/env bash
set -euo pipefail

cd /mnt/c/Users/bjw-0/Downloads/ad-diag
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
.venv/bin/python -m ad_diag.e4_diagnostic
