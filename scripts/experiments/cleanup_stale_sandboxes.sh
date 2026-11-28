#!/usr/bin/env bash
set -euo pipefail

# A Gateway that is not listening cannot own a live session. Preserve a compact
# inventory, then remove all of its runtime containers: exited containers still
# retain overlay data and inode-heavy metadata on the ECS root disk.
root="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
port="${GATEWAY_PORT:-8099}"
if ss -ltn "sport = :$port" 2>/dev/null | tail -n +2 | grep -q .; then
    echo "Refusing sandbox cleanup: a process is listening on Gateway port $port" >&2
    exit 2
fi

# Serialize startup cleanup against the live exited-container reaper.
exec 9>/run/openhands-runtime-cleanup.lock
flock -x 9

mapfile -t container_ids < <(docker ps -aq --filter 'name=openhands-runtime')

if ((${#container_ids[@]})); then
    inventory_dir="$root/work/runs/gateway_cleanup"
    stamp="$(date -u '+%Y%m%dT%H%M%SZ')"
    inventory_tmp="/dev/shm/openhands-runtimes_${stamp}.txt"
    inventory=""
    if docker ps -a --filter 'name=openhands-runtime' \
        --format '{{.ID}} {{.Names}} {{.Status}} {{.Image}}' > "$inventory_tmp"; then
        if mkdir -p "$inventory_dir" 2>/dev/null \
            && cp "$inventory_tmp" "$inventory_dir/containers_${stamp}.txt" 2>/dev/null; then
            inventory="$inventory_dir/containers_${stamp}.txt"
            rm -f "$inventory_tmp"
        else
            echo "Root disk cannot archive container inventory; temporary copy: $inventory_tmp" >&2
        fi
    else
        echo "Could not capture container inventory before cleanup" >&2
    fi
    docker rm -f "${container_ids[@]}" >/dev/null
    if [[ -n "$inventory" ]]; then
        echo "Archived runtime inventory at $inventory"
    fi
fi
echo "Removed ${#container_ids[@]} orphaned OpenHands runtime container(s) before Gateway startup"
