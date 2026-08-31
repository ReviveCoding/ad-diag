#!/usr/bin/env bash
set -euo pipefail

cd /mnt/c/Users/bjw-0/Downloads/ad-diag
.venv/bin/python -m pip install --disable-pip-version-check 'pytest>=8.3' 'ruff>=0.6' 'mypy>=1.11'
