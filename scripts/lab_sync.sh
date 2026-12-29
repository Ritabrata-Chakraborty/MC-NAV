#!/usr/bin/env bash
# Sync with the lab. Usage: LAB_HOST=user@host LAB_DIR=path scripts/lab_sync.sh push|pull|watch
# push   code to the lab; deletes nothing there
# pull   results with checkpoints, but without the large last.pt that only serves to resume
# watch  pull and redraw the plots every 5 minutes
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
HOST="${LAB_HOST:?set LAB_HOST=user@host}"
REMOTE="${LAB_DIR:?set LAB_DIR to the lab copy}"
EVERY_S="${EVERY_S:-300}"
SSH='ssh -o ConnectTimeout=10 -o BatchMode=yes'

pull() {
    rsync -az --exclude last.pt --exclude tmp.pt -e "$SSH" "$HOST:$REMOTE/results/" "$ROOT/results/"
}

case "${1:-}" in
    push)
        shopt -s nullglob  # notes at the root go along if there are any
        rsync -az --info=stats1 -e "$SSH" --exclude __pycache__ \
            "$ROOT"/{config.py,requirements.txt,scripts,src} "$ROOT"/*.md \
            "$HOST:$REMOTE/" ;;
    pull) pull ;;
    watch)
        cd "$ROOT"
        while true; do
            if pull; then
                python3 -m src.draw.plot && echo "$(date +%T) plots updated" \
                    || echo "$(date +%T) plotting failed"
            else
                echo "$(date +%T) lab unreachable, retrying"
            fi
            sleep "$EVERY_S"
        done ;;
    *) echo "Usage: $0 push|pull|watch" >&2; exit 2 ;;
esac
$SSH "$HOST" "df -h --output=avail,pcent / | tail -1" | sed 's/^/[lab_sync] lab disk free, used: /'
