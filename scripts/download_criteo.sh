#!/usr/bin/env bash
set -euo pipefail

script_path="$(realpath -- "${BASH_SOURCE[0]}")" || exit 1
cd -P -- "${script_path%/*}/.." || exit 1
mkdir -p data/raw/criteo artifacts/probes
archive="data/raw/criteo/criteo_attribution_dataset.zip"
if [[ -f "$archive" ]]; then
    bash scripts/verify_criteo_zip.sh
    exit 0
fi
target="https://go.criteo.net/criteo-research-attribution-dataset.zip"
curl --fail --location --continue-at - --output "$archive" "$target"
bash scripts/verify_criteo_zip.sh
