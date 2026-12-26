#!/usr/bin/env bash
# Open a map in Gazebo on this laptop. Usage: scripts/view_level.sh [NAME] [gz sim options]
# Uses gz if installed, otherwise the wrapper script named by WITH_JAZZY.
set -euo pipefail

# ── Paths ────────────────────────────────────────────────────────────────────
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
MAPS="${MAPS_DIR:-$ROOT/maps}"
JAZZY="${WITH_JAZZY:-$HOME/with_jazzy.sh}"

# ── Pick the world ───────────────────────────────────────────────────────────
name="${1:-}"
if [[ -n "$name" && -f "$MAPS/$name/gazebo.sdf" ]]; then
    WORLD="$MAPS/$name/gazebo.sdf"
else
    echo "Maps:"
    find "$MAPS" -name '*.sdf' 2>/dev/null | sort \
        | sed -E 's|/gazebo\.sdf$||; s|.*/|  |'
    exit 2
fi
shift

# ── Run ──────────────────────────────────────────────────────────────────────
export WORLD GZ_PARTITION="mcnav_map_$$"
export MOTION_PATH="$ROOT/src"  # maps.gazebo_motion
run=()
command -v gz >/dev/null || run=(bash "$JAZZY")
exec ${run[@]+"${run[@]}"} bash -c '
    export PYTHONDONTWRITEBYTECODE=1 PYTHONPATH="$MOTION_PATH:${PYTHONPATH:-}"
    plugins=/opt/ros/jazzy/opt/gz_sim_vendor/lib
    export GZ_SIM_SYSTEM_PLUGIN_PATH="$plugins:${GZ_SIM_SYSTEM_PLUGIN_PATH:-}"
    exec gz sim -r "$WORLD" "$@"' gz "$@"
