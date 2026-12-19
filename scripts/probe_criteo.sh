#!/usr/bin/env bash
set -u

script_path="$(realpath -- "${BASH_SOURCE[0]}")" || exit 1
cd -P -- "${script_path%/*}/.." || exit 1
probe_dir="artifacts/probes/criteo-$(date -u +%Y%m%dT%H%M%SZ)"
mkdir -p "$probe_dir"
entry="https://go.criteo.net/criteo-research-attribution-dataset.zip"
target="https://criteostorage.blob.core.windows.net/criteo-research-datasets/criteo_attribution_dataset.zip"
printf '%s\n' "timestamp_utc=$(date -u +%Y-%m-%dT%H:%M:%SZ)" > "$probe_dir/metadata.txt"
printf '%s\n' "entry_url=$entry" >> "$probe_dir/metadata.txt"
printf '%s\n' "official_target_url=$target" >> "$probe_dir/metadata.txt"
curl --silent --show-error --location --head --dump-header "$probe_dir/entry_head.headers" --output /dev/null --write-out '%{http_code}\n' "$entry" > "$probe_dir/entry_head.status"
curl --silent --show-error --location --range 0-1023 --dump-header "$probe_dir/entry_range.headers" --output "$probe_dir/entry_range.bin" --write-out '%{http_code}\n' "$entry" > "$probe_dir/entry_range.status"
curl --silent --show-error --head --dump-header "$probe_dir/target_head.headers" --output /dev/null --write-out '%{http_code}\n' "$target" > "$probe_dir/target_head.status"
curl --silent --show-error --range 0-1023 --dump-header "$probe_dir/target_range.headers" --output "$probe_dir/target_range.bin" --write-out '%{http_code}\n' "$target" > "$probe_dir/target_range.status"
printf '%s\n' "$probe_dir" > artifacts/probes/latest_criteo_probe.txt
