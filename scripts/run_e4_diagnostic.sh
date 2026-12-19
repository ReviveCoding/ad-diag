#!/usr/bin/env bash
set -euo pipefail

script_path="$(realpath -- "${BASH_SOURCE[0]}")" || exit 1
cd -P -- "${script_path%/*}/.." || exit 1
export AD_DIAG_E4_LIMIT=4
exec bash scripts/run_logged.sh experiment run E4 --profile full
