#!/usr/bin/env bash
set -uo pipefail

cd /mnt/c/Users/bjw-0/Downloads/ad-diag
mkdir -p artifacts/logs artifacts/manifests
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"

stamp="$(date -u +%Y%m%dT%H%M%SZ)"
log="artifacts/logs/profile_criteo-${stamp}.log"
exit_file="artifacts/logs/profile_criteo-${stamp}.exit"
pid_file="artifacts/logs/profile_criteo.pid"
latest_log="artifacts/logs/profile_criteo.log"
latest_exit="artifacts/logs/profile_criteo.exit"

if [[ -f "$pid_file" ]]; then
    prior_pid="$(tr -dc '0-9' < "$pid_file")"
    if [[ -n "$prior_pid" ]] && [[ -r "/proc/$prior_pid/cmdline" ]]; then
        prior_cmd="$(tr '\0' ' ' < "/proc/$prior_pid/cmdline")"
        prior_cwd="$(readlink -f "/proc/$prior_pid/cwd" 2>/dev/null || true)"
        if [[ "$prior_cmd" == *"ad_diag.criteo_profile"* ]] && \
           [[ "$prior_cwd" == "/mnt/c/Users/bjw-0/Downloads/ad-diag" ]]; then
            printf 'Refusing duplicate ad-diag profiler; PID %s is active.\n' "$prior_pid" >&2
            exit 73
        fi
    fi
fi

printf 'started_at_utc=%s\n' "$(date -u +%Y-%m-%dT%H:%M:%SZ)" > "$log"
/mnt/c/Users/bjw-0/Downloads/ad-diag/.venv/bin/python -m ad_diag.criteo_profile \
    >> "$log" 2>&1 &
worker_pid=$!
printf '%s\n' "$worker_pid" > "$pid_file"
wait "$worker_pid"
status=$?
printf '%s\n' "$status" > "$exit_file"
printf 'completed_at_utc=%s\nexit_code=%s\n' \
    "$(date -u +%Y-%m-%dT%H:%M:%SZ)" "$status" >> "$log"
cp "$log" "$latest_log"
cp "$exit_file" "$latest_exit"
exit "$status"
