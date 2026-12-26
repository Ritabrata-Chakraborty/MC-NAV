#!/usr/bin/env bash
# Sync lab files. Usage: scripts/lab_sync.sh push|pull|agile|light|watch
# light copies GIFs, plots, logs and evaluations but no checkpoints; watch does so every minute.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
HOST="${LAB_HOST:?set LAB_HOST=user@host}"
REMOTE="${LAB_DIR:-mc-nav}"

light() {
    rsync -az --prune-empty-dirs --exclude isaac_preview --include "*/" --include "*.gif" \
        --include "*.png" --include "*.json" --include "*.jsonl" --include "*.log" --exclude "*" \
        -e "ssh -o ConnectTimeout=10 -o BatchMode=yes" "$HOST:$REMOTE/results/" "$ROOT/results/"
}

case "${1:-}" in
    push)
        ssh "$HOST" "mkdir -p '$REMOTE/results'"
        rsync -az --info=stats1 --exclude .git --exclude external --exclude papers \
            --exclude results --exclude /maps --exclude .cache --exclude .ruff_cache \
            --exclude __pycache__ "$ROOT/" "$HOST:$REMOTE/" ;;
    pull)
        # Raw frames and recorded flights stay on the lab; the merged GIFs come back.
        rsync -az --info=stats1 --exclude frames --exclude tmp.pt "$HOST:$REMOTE/results/" "$ROOT/results/"
        # Maps are made on the lab, so they only travel this way.
        ssh "$HOST" "mkdir -p '$REMOTE/maps'"
        rsync -az --info=stats1 "$HOST:$REMOTE/maps/" "$ROOT/maps/" ;;
    agile)
        mkdir -p "$ROOT/results/agile"
        rsync -az --info=stats1 --exclude frames --exclude tmp.pt --exclude '*.tmp' \
            -e 'ssh -o ConnectTimeout=10 -o BatchMode=yes' \
            "$HOST:$REMOTE/results/agile/" "$ROOT/results/agile/" ;;
    light) light ;;
    watch)
        while true; do
            light && echo "$(date +%T) synced" || echo "$(date +%T) lab unreachable, retrying"
            sleep 60
        done ;;
    *) echo "Usage: $0 push|pull|agile|light|watch" >&2; exit 2 ;;
esac
ssh "$HOST" "df -h --output=avail,pcent / | tail -1" | sed 's/^/[lab_sync] lab disk free, used: /'
