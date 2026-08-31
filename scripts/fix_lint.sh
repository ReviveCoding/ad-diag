#!/usr/bin/env bash
set -euo pipefail

cd /mnt/c/Users/bjw-0/Downloads/ad-diag
.venv/bin/ruff check --fix src tests
