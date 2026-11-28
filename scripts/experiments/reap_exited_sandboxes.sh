#!/usr/bin/env bash
set -uo pipefail

# OpenHands 0.54 DockerRuntime.close() stops its container but does not remove
# it. Reap only exited OpenHands runtimes so live Gateway sessions are untouched.
root="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
log_dir="$root/work/runs/gateway_cleanup"
mkdir -p "$log_dir"
log="$log_dir/reaper.log"
inventory="$log_dir/reaped_containers.txt"
interval="${SANDBOX_REAPER_INTERVAL_SECONDS:-20}"
exec 9>/run/openhands-runtime-cleanup.lock
exec >> "$log" 2>&1

echo "[$(date -u '+%F %T UTC')] exited-runtime reaper started interval=${interval}s"
while true; do
    if ! flock -n 9; then
        sleep "$interval"
        continue
    fi
    mapfile -t ids < <(docker ps -aq --filter status=exited --filter name=openhands-runtime)
    if ((${#ids[@]})); then
        count="${#ids[@]}"
        if ! docker ps -a --filter status=exited --filter name=openhands-runtime \
            --format '{{.ID}} {{.Names}} {{.Status}} {{.Image}}' >> "$inventory"; then
            echo "[$(date -u '+%F %T UTC')] WARNING: could not append exited-container inventory"
        fi
        if docker rm "${ids[@]}" >/dev/null; then
            echo "[$(date -u '+%F %T UTC')] removed ${count} exited OpenHands runtime(s)"
        else
            echo "[$(date -u '+%F %T UTC')] WARNING: docker rm failed for ${count} exited runtime(s)"
        fi
    fi
    flock -u 9
    sleep "$interval"
done
