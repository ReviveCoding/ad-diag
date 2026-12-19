#!/usr/bin/env bash
set -euo pipefail

script_path="$(realpath -- "${BASH_SOURCE[0]}")" || exit 1
cd -P -- "${script_path%/*}/.." || exit 1
.venv/bin/python -m pip install --disable-pip-version-check 'pytest>=8.3' 'ruff>=0.6' 'mypy>=1.11'
