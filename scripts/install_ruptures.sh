#!/usr/bin/env bash
set -euo pipefail

script_path="$(realpath -- "${BASH_SOURCE[0]}")" || exit 1
cd -P -- "${script_path%/*}/.." || exit 1
.venv/bin/python -m pip install --disable-pip-version-check 'ruptures>=1.1.10'
