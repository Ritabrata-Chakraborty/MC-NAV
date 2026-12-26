#!/usr/bin/env bash
# Progress of every run plus use of the lab PC and free disk on both machines. Run on the laptop.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
HOST="${LAB_HOST:?set LAB_HOST=user@host}"
cd "$ROOT"

scripts/lab_sync.sh light
python3 -m src.tests.status
ssh -o ConnectTimeout=10 "$HOST" '
    for _ in $(seq 20); do
        nvidia-smi --query-gpu=utilization.gpu,memory.used,temperature.gpu,power.draw \
            --format=csv,noheader,nounits
        sleep 0.5
    done | awk -F, "{u += \$1; m = \$2; t = \$3; p += \$4}
        END {printf \"GPU  %.0f%% (mean of 10 s), %.1f of 24 GB, %d C, %.0f W\n\", u/NR, m/1024, t, p/NR}"
    echo "CPU  load $(cut -d" " -f1-3 /proc/loadavg) of $(nproc) threads"
    free -g | awk "/Mem/ {print \"RAM  \" \$3 \" of \" \$2 \" GB used\"}"
    echo "DISK lab $(df -BG --output=avail / | tail -1 | tr -d " ") free, results $(du -sh '"${LAB_DIR:-mc-nav}"'/results | cut -f1)"
    docker stats --no-stream --format "{{.Name}}  CPU {{.CPUPerc}}  RAM {{.MemUsage}}" | grep mcnav || echo "no mcnav container is running"'
echo "DISK laptop $(df -BG --output=avail "$ROOT" | tail -1 | tr -d ' ') free"
