#!/usr/bin/env bash
# Run a command in a container with GPU access. Works without the NVIDIA Container
# Toolkit (missing on the lab PC) by passing the devices and driver files directly.
# Usage: [IMAGE=..] [NAME=..] [MIN_FREE_GB=..] scripts/docker_run.sh CMD [ARGS...]
set -euo pipefail

# ── Parameters ───────────────────────────────────────────────────────────────
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
IMAGE="${IMAGE:-jackal-sim:jazzy-isaac6}"
EXTRA_PYTHONPATH="${EXTRA_PYTHONPATH:-/work/.cache/py}"  # packages the image lacks
NAME="${NAME:-mcnav-$$}"
MIN_FREE_GB="${MIN_FREE_GB:-25}"
MEMORY="${MEMORY:-48g}"
CPUS="${CPUS:-24}"
LIB=/usr/lib/x86_64-linux-gnu

# ── Disk check ───────────────────────────────────────────────────────────────
free_gb="$(df --output=avail -BG "$ROOT" | tail -1 | tr -dc 0-9)"
echo "[docker_run] free disk: ${free_gb} GB (minimum ${MIN_FREE_GB} GB)"
if (( free_gb < MIN_FREE_GB )); then
    echo "[docker_run] LOW DISK: not starting. Report this to the user." >&2
    exit 3
fi

# ── GPU passthrough ──────────────────────────────────────────────────────────
gpu_args=()
for dev in /dev/nvidia0 /dev/nvidiactl /dev/nvidia-uvm /dev/nvidia-uvm-tools \
           /dev/nvidia-modeset /dev/dri; do
    [[ -e "$dev" ]] && gpu_args+=(--device "$dev")
done
version="$(nvidia-smi --query-gpu=driver_version --format=csv,noheader | head -1)"
shopt -s nullglob
for lib in "$LIB"/*.so."$version" "$LIB"/libnvidia-*.so.[0-9]* \
           "$LIB"/lib{cuda,GLX_nvidia,EGL_nvidia,GLESv1_CM_nvidia,GLESv2_nvidia}.so.[0-9] \
           "$LIB"/lib{nvcuvid,nvoptix}.so.[0-9]; do
    [[ " ${gpu_args[*]} " == *" $lib:$lib:ro "* ]] || gpu_args+=(-v "$lib:$lib:ro")
done
[[ -e /usr/bin/nvidia-smi ]] && gpu_args+=(-v /usr/bin/nvidia-smi:/usr/bin/nvidia-smi:ro)

# Keep compiled Warp kernels between runs.
mkdir -p "$ROOT/.cache/warp"
cache_args=(-v "$ROOT/.cache/warp:/root/.cache/warp")

# ── Run ──────────────────────────────────────────────────────────────────────
# ldconfig needs root, so files are handed back to the calling user on exit.
exec docker run --rm --name "$NAME" --entrypoint bash \
    --memory "$MEMORY" --cpus "$CPUS" --shm-size 8g \
    "${gpu_args[@]}" "${cache_args[@]}" -v "$ROOT:/work" -w /work \
    -e PYTHONPATH="/work:$EXTRA_PYTHONPATH" \
    -e OMP_NUM_THREADS="${THREADS:-4}" -e MKL_NUM_THREADS="${THREADS:-4}" \
    -e PYTHONDONTWRITEBYTECODE=1 -e HOST_IDS="$(id -u):$(id -g)" \
    "$IMAGE" -c 'ldconfig 2>/dev/null
        PATH="$PATH:/opt/isaacsim6/bin"  # the Python with PyTorch and Warp
        trap "chown -R $HOST_IDS /work/results /work/maps /work/.cache 2>/dev/null || true" EXIT
        "$@"' _ "$@"
