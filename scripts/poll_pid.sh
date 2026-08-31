#!/usr/bin/env bash
set -euo pipefail

pid="$1"
while kill -0 "$pid" 2>/dev/null; do
    ps -p "$pid" -o pid,ppid,lstart,time,pcpu,rss,vsz,args
    if [[ -e artifacts/anchors/criteo_profile.json.tmp ]]; then
        stat --printf='temp_size=%s temp_mtime=%y\n' artifacts/anchors/criteo_profile.json.tmp
    fi
    sleep 15
done
printf 'pid=%s exited\n' "$pid"
