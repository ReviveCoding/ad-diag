#!/usr/bin/env bash
set -euo pipefail

cd /mnt/c/Users/bjw-0/Downloads/ad-diag
mkdir -p data/raw/criteo artifacts/probes
archive="data/raw/criteo/criteo_attribution_dataset.zip"
if [[ -f "$archive" ]]; then
    bash scripts/verify_criteo_zip.sh
    exit 0
fi
target="https://go.criteo.net/criteo-research-attribution-dataset.zip"
curl --fail --location --continue-at - --output "$archive" "$target"
bash scripts/verify_criteo_zip.sh
