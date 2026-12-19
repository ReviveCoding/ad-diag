#!/usr/bin/env bash
set -euo pipefail

script_path="$(realpath -- "${BASH_SOURCE[0]}")" || exit 1
cd -P -- "${script_path%/*}/.." || exit 1
export OMP_NUM_THREADS=4
export MKL_NUM_THREADS=4
export OPENBLAS_NUM_THREADS=4
export NUMEXPR_MAX_THREADS=4
export TOKENIZERS_PARALLELISM=false
export CMAKE_BUILD_PARALLEL_LEVEL=2
stamp="$(date -u +%Y%m%dT%H%M%SZ)"
mkdir -p artifacts/logs
PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}" \
    .venv/bin/python -m ad_diag.contract_coverage "$@" \
    2>&1 | tee "artifacts/logs/contract-coverage-$stamp.log"
