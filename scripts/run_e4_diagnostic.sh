#!/usr/bin/env bash
set -euo pipefail

cd /mnt/c/Users/bjw-0/Downloads/ad-diag
export AD_DIAG_E4_LIMIT=4
exec bash scripts/run_logged.sh experiment run E4 --profile full
