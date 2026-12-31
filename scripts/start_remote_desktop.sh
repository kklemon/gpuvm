#!/usr/bin/env bash
set -euo pipefail

# Launch gpuvm with the built-in H.264 WebSocket remote desktop server.
# Access from a remote machine via SSH port forwarding:
#   ssh -N -L 8080:127.0.0.1:8080 <user>@<gpu-host>
# Then open http://localhost:8080/ in a browser.

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"

PORT="${GPUVM_PORT:-8080}"
BIND="${GPUVM_BIND:-127.0.0.1}"
CPUS="${GPUVM_CPUS:-4}"
DEFAULT_MEM="2G"
if (( CPUS > 128 )); then
    DEFAULT_MEM="4G"
fi
MEM="${GPUVM_MEM:-$DEFAULT_MEM}"
FB="${GPUVM_FB:-1024x600}"
FPS="${GPUVM_FPS:-30}"
BITRATE="${GPUVM_BITRATE:-4000}"
KERNEL="${GPUVM_KERNEL:-$ROOT_DIR/images/Image}"
DISK="${GPUVM_DISK:-$ROOT_DIR/images/ubuntu-riscv64.img}"

DISK_ARGS=()
if [[ "${GPUVM_EPHEMERAL:-0}" == "1" ]]; then
    DISK_ARGS=(--ephemeral-disk)
fi

TOKEN_ARGS=()
if [[ -n "${GPUVM_TOKEN:-}" ]]; then
    TOKEN_ARGS=(--http-token "$GPUVM_TOKEN")
fi

EXTRA_ARGS=("$@")

echo "========================================================================"
echo "  gpuvm Remote Desktop (H.264 WebCodecs / MSE + VirtIO Input + UART)"
echo "  Listen : http://${BIND}:${PORT}/  (FB=${FB}, ${FPS} fps, ${BITRATE} kbps)"
echo "  Tunnel : ssh -N -L ${PORT}:127.0.0.1:${PORT} <user>@<gpu-host>"
echo "  Open   : http://localhost:${PORT}/"
echo "========================================================================"

exec "$ROOT_DIR/build/gpuvm" \
    --arch D \
    --cpus "$CPUS" \
    --mem "$MEM" \
    --kernel "$KERNEL" \
    --disk "$DISK" \
    "${DISK_ARGS[@]}" \
    --fb "$FB" \
    --http "$PORT" \
    --http-bind "$BIND" \
    --stream-fps "$FPS" \
    --stream-bitrate "$BITRATE" \
    "${TOKEN_ARGS[@]}" \
    --cmdline "console=ttyS0 earlycon=sbi root=/dev/vda rw rcupdate.rcu_expedited=1 init=/sbin/gpuvm-init gpuvm_autorun=/root/gpuvm-demos/start_desktop.sh" \
    --interactive \
    --stats \
    "${EXTRA_ARGS[@]}"
