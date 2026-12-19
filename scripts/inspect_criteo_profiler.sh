#!/usr/bin/env bash
set -euo pipefail

script_path="$(realpath -- "${BASH_SOURCE[0]}")" || exit 1
cd -P -- "${script_path%/*}/.." || exit 1
printf '%s\n' 'process_matches'
pgrep -af 'profile_criteo[.]sh|profile_criteo_worker[.]py' || true
printf '%s\n' 'process_details'
ps -eo pid,ppid,lstart,time,pcpu,rss,vsz,args
printf '%s\n' 'artifacts'
for path in artifacts/anchors/criteo_profile.json artifacts/anchors/criteo_profile.json.tmp artifacts/logs/profile_criteo.log artifacts/logs/profile_criteo.exit; do
    if [[ -e "$path" ]]; then
        stat --printf='%n size=%s mtime=%y\n' "$path"
    else
        printf '%s\n' "$path missing"
    fi
done
for pid in $(pgrep -f 'profile_criteo[.]sh|profile_criteo_worker[.]py' || true); do
    printf 'pid=%s open_files\n' "$pid"
    ls -l "/proc/$pid/fd" || true
    printf 'pid=%s io\n' "$pid"
    sed -n '1,20p' "/proc/$pid/io" || true
done
