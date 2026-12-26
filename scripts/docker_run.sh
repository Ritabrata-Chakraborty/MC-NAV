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
RENDER="${RENDER:-0}"  # 1 exposes Vulkan, needed only for camera frames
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
           "$LIB"/lib{cuda,GLX_nvidia,EGL_nvidia,GLESv1_CM_nvidia,GLESv2_nvidia,nvcuvid,nvoptix}.so.[0-9]; do
    [[ " ${gpu_args[*]} " == *" $lib:$lib:ro "* ]] || gpu_args+=(-v "$lib:$lib:ro")
done
# Vulkan needs the GBM backend and the EGL vendor files, not only the libraries.
[[ "$RENDER" == 1 ]] && gpu_args+=(-v /usr/share/vulkan/icd.d/nvidia_icd.json:/usr/share/vulkan/icd.d/nvidia_icd.json:ro)
for path in /usr/share/nvidia /usr/bin/nvidia-smi \
            "$LIB"/gbm/nvidia-drm_gbm.so /usr/share/glvnd/egl_vendor.d/10_nvidia.json \
            /usr/share/egl/egl_external_platform.d; do
    [[ -e "$path" ]] && gpu_args+=(-v "$path:$path:ro")
done

# Keep compiled shaders between runs; the first render otherwise takes about 2 minutes.
KIT_CACHE="${KIT_CACHE:-/opt/isaacsim6/lib/python3.12/site-packages/isaacsim/kit/cache}"
mkdir -p "$ROOT/.cache/kit" "$ROOT/.cache/ov" "$ROOT/.cache/nvidia" "$ROOT/.cache/warp"
cache_args=(-v "$ROOT/.cache/kit:$KIT_CACHE" -v "$ROOT/.cache/ov:/root/.cache/ov"
            -v "$ROOT/.cache/nvidia:/root/.cache/nvidia" -v "$ROOT/.cache/warp:/root/.cache/warp")

# ── Run ──────────────────────────────────────────────────────────────────────
# ldconfig needs root, so files are handed back to the calling user on exit.
exec docker run --rm --name "$NAME" --entrypoint bash \
    --memory "$MEMORY" --cpus "$CPUS" --shm-size 8g \
    "${gpu_args[@]}" "${cache_args[@]}" -v "$ROOT:/work" -w /work \
    -e ACCEPT_EULA=Y -e OMNI_KIT_ACCEPT_EULA=YES -e PYTHONPATH="/work:$EXTRA_PYTHONPATH" \
    -e OMP_NUM_THREADS="${THREADS:-4}" -e MKL_NUM_THREADS="${THREADS:-4}" \
    -e PYTHONDONTWRITEBYTECODE=1 -e HOST_IDS="$(id -u):$(id -g)" \
    "$IMAGE" -c 'ldconfig 2>/dev/null
        PATH="$PATH:/opt/isaacsim6/bin"  # "python" is Isaac Sim, "python3" the system
        trap "chown -R $HOST_IDS /work/results /work/maps /work/.cache 2>/dev/null || true" EXIT
        "$@"' _ "$@"
