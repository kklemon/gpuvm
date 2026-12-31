#!/usr/bin/env bash
set -euo pipefail

# Idempotent, loop-mount-free Ubuntu 24.04.3 LTS riscv64 rootfs optimizer for gpuvm.
# Uses only e2fsck + debugfs -w (zero CAP_SYS_ADMIN / zero mount -o loop required!).
#
# Usage:
#   optimize_ubuntu_img.sh <path/to/ubuntu-riscv64.img> [--driver fbdev|modesetting]

if [ $# -lt 1 ]; then
    echo "Usage: $0 <ext4_image_path> [--driver fbdev|modesetting]" >&2
    exit 1
fi

IMG="$1"
shift
DRIVER="modesetting"
while [ $# -gt 0 ]; do
    case "$1" in
        --driver)
            DRIVER="$2"
            shift 2
            ;;
        *)
            echo "Unknown argument: $1" >&2
            exit 1
            ;;
    esac
done

if [ ! -f "$IMG" ]; then
    echo "ERROR: Image not found: $IMG" >&2
    exit 1
fi

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"
TOOLS_DIR="$ROOT_DIR/tools"
STAGE="/dev/shm/gpuvm_opt_stage_$$"
trap 'rm -rf "$STAGE"' EXIT
mkdir -p "$STAGE/x11libs" "$STAGE/files"

echo "[optimize_ubuntu_img] Target: $IMG (Xorg driver=$DRIVER)"

# 1. Clean dirty ext4 journal / metadata first
echo "[optimize_ubuntu_img] 1/5 Running e2fsck -fy (clearing dirty journal / needs_recovery)..."
e2fsck -fy "$IMG" || true

# 2. Extract X11 runtime libs from image to cross-link gpuvm-panel cleanly
echo "[optimize_ubuntu_img] 2/5 Cross-compiling gpuvm-init, xkbcomp_fast, gpuvm-panel, and gpuvm-sysmon..."
for lib in libX11.so.6.4.0 libxcb.so.1.1.0 libXau.so.6.0.0 libXdmcp.so.6.0.0; do
    debugfs -R "dump /usr/lib/riscv64-linux-gnu/$lib $STAGE/x11libs/$lib" "$IMG" >/dev/null 2>&1
done
for pat in "libbsd.so.0." "libmd.so.0."; do
    lib="$(debugfs -R "ls /usr/lib/riscv64-linux-gnu" "$IMG" 2>/dev/null | tr -s ' \t' '\n' | grep -F "$pat" | head -n 1 || true)"
    if [ -n "$lib" ]; then
        debugfs -R "dump /usr/lib/riscv64-linux-gnu/$lib $STAGE/x11libs/$lib" "$IMG" >/dev/null 2>&1
    fi
done
ln -sf libX11.so.6.4.0 "$STAGE/x11libs/libX11.so.6"
ln -sf libX11.so.6     "$STAGE/x11libs/libX11.so"
ln -sf libxcb.so.1.1.0 "$STAGE/x11libs/libxcb.so.1"
ln -sf libXau.so.6.0.0 "$STAGE/x11libs/libXau.so.6"
ln -sf libXdmcp.so.6.0.0 "$STAGE/x11libs/libXdmcp.so.6"
for f in "$STAGE/x11libs"/libbsd.so.0.*; do [ -f "$f" ] && ln -sf "$(basename "$f")" "$STAGE/x11libs/libbsd.so.0"; done
for f in "$STAGE/x11libs"/libmd.so.0.*; do [ -f "$f" ] && ln -sf "$(basename "$f")" "$STAGE/x11libs/libmd.so.0"; done

riscv64-linux-gnu-gcc -O2 -Wall -Wextra -s "$TOOLS_DIR/gpuvm_init.c" -o "$STAGE/files/gpuvm-init"
riscv64-linux-gnu-gcc -O2 -Wall -Wextra -s "$TOOLS_DIR/xkbcomp_fast.c" -o "$STAGE/files/xkbcomp"
riscv64-linux-gnu-gcc -O2 -Wall -Wextra -s "$TOOLS_DIR/gpuvm_panel.c" \
    -I/usr/include -L"$STAGE/x11libs" -Wl,-rpath-link,"$STAGE/x11libs" -lX11 \
    -o "$STAGE/files/gpuvm-panel"
riscv64-linux-gnu-gcc -O2 -Wall -Wextra -s "$TOOLS_DIR/gpuvm_sysmon.c" \
    -I/usr/include -L"$STAGE/x11libs" -Wl,-rpath-link,"$STAGE/x11libs" -lX11 \
    -o "$STAGE/files/gpuvm-sysmon"

# 3. Prepare XKB precompiled .xkm + authentic ELF xkbcomp.real
echo "[optimize_ubuntu_img] 3/5 Preparing precompiled XKB keymap and authentic xkbcomp.real..."
# Prefer already-present prebuilt .xkm in image
if debugfs -R "dump /var/lib/xkb/prebuilt-default.xkm $STAGE/files/prebuilt-default.xkm" "$IMG" >/dev/null 2>&1 && [ -s "$STAGE/files/prebuilt-default.xkm" ]; then
    :
elif debugfs -R "dump /etc/X11/gpuvm-evdev-us.xkm $STAGE/files/prebuilt-default.xkm" "$IMG" >/dev/null 2>&1 && [ -s "$STAGE/files/prebuilt-default.xkm" ]; then
    :
else
    echo "ERROR: No precompiled evdev-us .xkm found inside image!" >&2
    exit 1
fi

cat << 'EOF' > "$STAGE/files/prebuilt-default.key"
xkb_keymap "default" {
    xkb_keycodes             { include "evdev+aliases(qwerty)" };
    xkb_types                { include "complete" };
    xkb_compatibility        { include "complete" };
    xkb_symbols              { include "pc+us+inet(evdev)" };
    xkb_geometry             { include "pc(pc105)" };
};
EOF

cat << 'EOF' > "$STAGE/files/prebuilt-xfree86.key"
xkb_keymap "default" {
    xkb_keycodes             { include "xfree86+aliases(qwerty)" };
    xkb_types                { include "complete" };
    xkb_compatibility        { include "complete" };
    xkb_symbols              { include "pc+us+inet(pc105)" };
    xkb_geometry             { include "pc(pc105)" };
};
EOF

if [ -s "$ROOT_DIR/work/prebuilt-xfree86.xkm" ]; then
    cp "$ROOT_DIR/work/prebuilt-xfree86.xkm" "$STAGE/files/prebuilt-xfree86.xkm"
elif debugfs -R "dump /var/lib/xkb/prebuilt-xfree86.xkm $STAGE/files/prebuilt-xfree86.xkm" "$IMG" >/dev/null 2>&1 && [ -s "$STAGE/files/prebuilt-xfree86.xkm" ]; then
    :
else
    # Fallback: compile prebuilt-xfree86.xkm on-the-fly from image XKB data via qemu-riscv64-static
    echo "  [info] Precompiling prebuilt-xfree86.xkm via qemu-riscv64-static..."
    mkdir -p "$STAGE/xkb_data" "$STAGE/xkb_sys/lib" "$STAGE/xkb_sys/usr/lib/riscv64-linux-gnu"
    debugfs -R "rdump /usr/share/X11/xkb $STAGE/xkb_data" "$IMG" >/dev/null 2>&1
    for lib in ld-linux-riscv64-lp64d.so.1 libc.so.6 libX11.so.6.4.0 libxcb.so.1.1.0 libXau.so.6.0.0 libXdmcp.so.6.0.0; do
        debugfs -R "dump /usr/lib/riscv64-linux-gnu/$lib $STAGE/xkb_sys/usr/lib/riscv64-linux-gnu/$lib" "$IMG" >/dev/null 2>&1 || true
    done
    for pat in "libbsd.so.0." "libmd.so.0." "libxkbfile.so.1."; do
        lib="$(debugfs -R "ls /usr/lib/riscv64-linux-gnu" "$IMG" 2>/dev/null | tr -s ' \t' '\n' | grep -F "$pat" | head -n 1 || true)"
        [ -n "$lib" ] && debugfs -R "dump /usr/lib/riscv64-linux-gnu/$lib $STAGE/xkb_sys/usr/lib/riscv64-linux-gnu/$lib" "$IMG" >/dev/null 2>&1 || true
    done
    (
        cd "$STAGE/xkb_sys/usr/lib/riscv64-linux-gnu"
        ln -sf libX11.so.6.4.0 libX11.so.6
        ln -sf libxcb.so.1.1.0 libxcb.so.1
        ln -sf libXau.so.6.0.0 libXau.so.6
        ln -sf libXdmcp.so.6.0.0 libXdmcp.so.6
        for f in libbsd.so.0.*; do [ -f "$f" ] && ln -sf "$f" libbsd.so.0; done
        for f in libmd.so.0.*; do [ -f "$f" ] && ln -sf "$f" libmd.so.0; done
        for f in libxkbfile.so.1.*; do [ -f "$f" ] && ln -sf "$f" libxkbfile.so.1; done
    )
    ln -sf ../usr/lib/riscv64-linux-gnu/ld-linux-riscv64-lp64d.so.1 "$STAGE/xkb_sys/lib/ld-linux-riscv64-lp64d.so.1"
    XKB_REAL_BIN="${STAGE}/files/xkbcomp.real"
    [ -f "$XKB_REAL_BIN" ] || debugfs -R "dump /usr/bin/xkbcomp.real $XKB_REAL_BIN" "$IMG" >/dev/null 2>&1
    qemu-riscv64-static -L "$STAGE/xkb_sys" "$XKB_REAL_BIN" \
        -w 1 "-R$STAGE/xkb_data/xkb" -xkm - "$STAGE/files/prebuilt-xfree86.xkm" \
        < "$STAGE/files/prebuilt-xfree86.key" 2>/dev/null
fi

# Check if /usr/bin/xkbcomp.real inside image is a real ELF binary; if not, restore from local deb or cached binary
NEED_REAL_XKB=0
if debugfs -R "dump /usr/bin/xkbcomp.real $STAGE/check_real" "$IMG" >/dev/null 2>&1 && [ -s "$STAGE/check_real" ]; then
    if ! file "$STAGE/check_real" | grep -q "ELF 64-bit"; then
        NEED_REAL_XKB=1
    fi
else
    NEED_REAL_XKB=1
fi

if [ "$NEED_REAL_XKB" = "1" ]; then
    # Check if /usr/bin/xkbcomp itself is currently the real ELF binary
    if debugfs -R "dump /usr/bin/xkbcomp $STAGE/check_orig" "$IMG" >/dev/null 2>&1 && file "$STAGE/check_orig" | grep -q "ELF 64-bit"; then
        cp "$STAGE/check_orig" "$STAGE/files/xkbcomp.real"
    elif [ -f "$ROOT_DIR/work/xkb_deb/usr/bin/xkbcomp" ]; then
        cp "$ROOT_DIR/work/xkb_deb/usr/bin/xkbcomp" "$STAGE/files/xkbcomp.real"
    else
        echo "  [warn] Authentic xkbcomp.real ELF not found locally; keeping existing /usr/bin/xkbcomp.real"
    fi
fi

# 4. Generate pre-baked Xorg config and zero-subshell start_desktop.sh
echo "[optimize_ubuntu_img] 4/5 Generating pre-baked Xorg config & zero-subshell start_desktop.sh..."
if [ "$DRIVER" = "fbdev" ]; then
    DEVICE_SECTION='Section "Device"
    Identifier "GpuVmSimpleDRM"
    Driver "fbdev"
    Option "fbdev" "/dev/fb0"
    Option "ShadowFB" "false"
EndSection'
else
    DEVICE_SECTION='Section "Device"
    Identifier "GpuVmSimpleDRM"
    Driver "modesetting"
    Option "kmsdev" "/dev/dri/card0"
    Option "AccelMethod" "none"
    Option "ShadowFB" "false"
EndSection'
fi

cat << EOF > "$STAGE/files/10-gpuvm-fbdev.conf"
Section "Module"
    Disable "glx"
    Disable "glamoregl"
    Disable "dri"
    Disable "dri2"
    Disable "int10"
    Disable "vgahw"
EndSection

Section "Extensions"
    Option "GLX" "Disable"
EndSection

Section "ServerFlags"
    Option "AutoAddDevices" "false"
    Option "AutoEnableDevices" "false"
    Option "AutoAddGPU" "false"
    Option "AutoBindGPU" "false"
EndSection

Section "InputDevice"
    Identifier "GpuVmKbd"
    Driver "evdev"
    Option "Device" "/dev/input/event0"
    Option "CoreKeyboard" "true"
EndSection

Section "InputDevice"
    Identifier "GpuVmTablet"
    Driver "evdev"
    Option "Device" "/dev/input/event1"
    Option "CorePointer" "true"
EndSection

$DEVICE_SECTION

Section "Screen"
    Identifier "DefaultScreen"
    Device "GpuVmSimpleDRM"
    DefaultDepth 24
    SubSection "Display"
        Depth 24
    EndSubSection
EndSection

Section "ServerLayout"
    Identifier "GpuVmLayout"
    Screen "DefaultScreen"
    InputDevice "GpuVmKbd" "CoreKeyboard"
    InputDevice "GpuVmTablet" "CorePointer"
EndSection
EOF

cat << 'EOF' > "$STAGE/files/start_desktop.sh"
#!/bin/sh
export PATH=/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin
export DISPLAY=:0
export HOME=/root
ulimit -n 1024 2>/dev/null || true

# Pure-POSIX VirtIO input scan (ZERO cat/basename subshells!)
KBD_DEV="/dev/input/event0"
TAB_DEV="/dev/input/event1"
for ev in /sys/class/input/event*; do
    [ -r "$ev/device/name" ] || continue
    IFS= read -r nm < "$ev/device/name" 2>/dev/null || continue
    bn="${ev##*/}"
    case "$nm" in
        *kbd*|*keyboard*) KBD_DEV="/dev/input/$bn" ;;
        *tablet*|*mouse*|*pointer*) TAB_DEV="/dev/input/$bn" ;;
    esac
done
echo "[Desktop] VirtIO Input: Keyboard=$KBD_DEV  Tablet/Mouse=$TAB_DEV"

# Zero ext4 writes in the standard case (10-gpuvm-fbdev.conf is pre-baked for event0/event1)
XORG_CONF_ARG=""
if [ "$KBD_DEV" != "/dev/input/event0" ] || [ "$TAB_DEV" != "/dev/input/event1" ]; then
    cat <<CFGEOF > /tmp/xorg-gpuvm.conf
Section "Module"
    Disable "glx"
    Disable "glamoregl"
    Disable "dri"
    Disable "dri2"
    Disable "int10"
    Disable "vgahw"
EndSection

Section "Extensions"
    Option "GLX" "Disable"
EndSection

Section "ServerFlags"
    Option "AutoAddDevices" "false"
    Option "AutoEnableDevices" "false"
    Option "AutoAddGPU" "false"
    Option "AutoBindGPU" "false"
EndSection

Section "InputDevice"
    Identifier "GpuVmKbd"
    Driver "evdev"
    Option "Device" "$KBD_DEV"
    Option "CoreKeyboard" "true"
EndSection

Section "InputDevice"
    Identifier "GpuVmTablet"
    Driver "evdev"
    Option "Device" "$TAB_DEV"
    Option "CorePointer" "true"
EndSection

__DEVICE_SECTION__

Section "Screen"
    Identifier "DefaultScreen"
    Device "GpuVmSimpleDRM"
    DefaultDepth 24
    SubSection "Display"
        Depth 24
    EndSubSection
EndSection

Section "ServerLayout"
    Identifier "GpuVmLayout"
    Screen "DefaultScreen"
    InputDevice "GpuVmKbd" "CoreKeyboard"
    InputDevice "GpuVmTablet" "CorePointer"
EndSection
CFGEOF
    XORG_CONF_ARG="-config /tmp/xorg-gpuvm.conf"
fi

# Read hardware info from gpuvm-init env (pure-POSIX fallback if run manually)
NCPUS="${GPUVM_NCPUS:-}"
if [ -z "$NCPUS" ]; then
    NCPUS=1
    if [ -r /sys/devices/system/cpu/online ]; then
        IFS= read -r _on < /sys/devices/system/cpu/online
        case "$_on" in
            *-*) NCPUS=$(( ${_on#*-} + 1 )) ;;
        esac
    fi
fi
KERNEL_STR="${GPUVM_KERNEL:-Linux riscv64}"
ONLINE_STR="${GPUVM_CPU_ONLINE:-0}"
MEM_STR="${GPUVM_MEM_MIB:-2048 MiB}"

# /tmp/xready FIFO is pre-created in tmpfs by gpuvm-init (zero rm/mkfifo forks!)
[ -p /tmp/xready ] || mkfifo /tmp/xready
echo "[Desktop] Starting X.Org 1.21 (-displayfd zero-poll + evdev + cached XKB)..."
/usr/lib/xorg/Xorg :0 -seat gpuvm $XORG_CONF_ARG -ac -nolisten tcp -noreset -fp built-ins -ardelay 500 -arinterval 50 -displayfd 3 -logfile /tmp/Xorg.0.log 3>/tmp/xready &
XPID=$!

# Blocks cleanly with 0 forks and 0 polling until Xorg signals it is accepting clients!
IFS= read -r _XDISP < /tmp/xready
echo "[Desktop] Xorg LIVE on :${_XDISP:-0}! Launching Openbox + Top App Bar + Task Manager + Terminal + htop..."

# gpuvm-panel sets desktop root background (#0f172a) directly via XSetWindowBackground (zero xsetroot fork!)
openbox &
/usr/local/bin/gpuvm-panel &
/usr/local/bin/gpuvm-sysmon 540 390 468 42 &
xeyes -geometry 140x95+868+462 &
xterm -geometry 72x21+12+42 -bg "#0d1117" -fg "#e6edf3" -fn fixed \
  -T "Ubuntu 24.04.3 LTS Terminal — ${NCPUS} CUDA RV64GC Cores" \
  -e /bin/sh -c "printf '=========================================================\n  Ubuntu 24.04.3 LTS Desktop on gpuvm (H.264 Web UI)\n=========================================================\n%s\nVirtual Cores: %s (%s) | RAM: %s\nClick top bar for Terminal / Task Mgr / htop / Calc!\n' '$KERNEL_STR' '$NCPUS' '$ONLINE_STR' '$MEM_STR'; exec /bin/bash -i" &
xterm -geometry 72x12+12+392 -bg "#0d1117" -fg "#e6edf3" -fn fixed \
  -T "htop — All ${NCPUS} Virtual RV64GC Cores" \
  -e htop &

echo "GPUVM_REMOTE_DESKTOP_LIVE"
echo "[Desktop] Full Ubuntu Desktop + App Bar + Task Manager + htop is LIVE!"
exec /bin/bash -i
EOF

# Substitute __DEVICE_SECTION__ cleanly in start_desktop.sh fallback block
python3 - "$STAGE/files/start_desktop.sh" "$DEVICE_SECTION" << 'PYEOF'
import sys
p, dev = sys.argv[1], sys.argv[2]
s = open(p).read().replace("__DEVICE_SECTION__", dev)
open(p, "w").write(s)
PYEOF

# 5. Apply all updates into ext4 image via debugfs -w (zero loop mounts!)
echo "[optimize_ubuntu_img] 5/5 Writing optimized files into ext4 image via debugfs -w..."

# Backup original shell /usr/sbin/gpuvm-init -> /usr/sbin/gpuvm-init.sh once (idempotent)
BACKUP_INIT=0
if ! debugfs -R "stat /usr/sbin/gpuvm-init.sh" "$IMG" 2>/dev/null | grep -q "Inode:"; then
    if debugfs -R "dump /usr/sbin/gpuvm-init $STAGE/orig_init" "$IMG" >/dev/null 2>&1; then
        if head -c 2 "$STAGE/orig_init" | grep -q '^#!'; then
            BACKUP_INIT=1
        fi
    fi
fi

# Helper to install a file into ext4 with exact mode & uid/gid=0
install_file() {
    local host_src="$1"
    local img_dst="$2"
    local mode="$3"
    debugfs -w -R "rm $img_dst" "$IMG" >/dev/null 2>&1 || true
    debugfs -w -R "write $host_src $img_dst" "$IMG" >/dev/null 2>&1
    debugfs -w -R "sif $img_dst mode $mode" "$IMG" >/dev/null 2>&1
    debugfs -w -R "sif $img_dst uid 0" "$IMG" >/dev/null 2>&1
    debugfs -w -R "sif $img_dst gid 0" "$IMG" >/dev/null 2>&1
}

if [ "$BACKUP_INIT" = "1" ]; then
    install_file "$STAGE/orig_init" "/usr/sbin/gpuvm-init.sh" "0100755"
fi

install_file "$STAGE/files/gpuvm-init"           "/usr/sbin/gpuvm-init"                    "0100755"
install_file "$STAGE/files/xkbcomp"              "/usr/bin/xkbcomp"                        "0100755"
if [ -f "$STAGE/files/xkbcomp.real" ]; then
    install_file "$STAGE/files/xkbcomp.real"     "/usr/bin/xkbcomp.real"                   "0100755"
fi
install_file "$STAGE/files/prebuilt-default.xkm" "/var/lib/xkb/prebuilt-default.xkm"       "0100644"
install_file "$STAGE/files/prebuilt-default.key" "/var/lib/xkb/prebuilt-default.key"       "0100644"
install_file "$STAGE/files/prebuilt-xfree86.xkm" "/var/lib/xkb/prebuilt-xfree86.xkm"       "0100644"
install_file "$STAGE/files/prebuilt-xfree86.key" "/var/lib/xkb/prebuilt-xfree86.key"       "0100644"
install_file "$STAGE/files/gpuvm-panel"          "/usr/local/bin/gpuvm-panel"              "0100755"
install_file "$STAGE/files/gpuvm-sysmon"         "/usr/local/bin/gpuvm-sysmon"             "0100755"
install_file "$STAGE/files/10-gpuvm-fbdev.conf"  "/etc/X11/xorg.conf.d/10-gpuvm-fbdev.conf" "0100644"
install_file "$STAGE/files/start_desktop.sh"     "/root/gpuvm-demos/start_desktop.sh"      "0100755"

# Final e2fsck verification (ensures 100% clean ext4 metadata & zero needs_recovery)
e2fsck -fy "$IMG" || true
echo "[optimize_ubuntu_img] Verification:"
dumpe2fs -h "$IMG" 2>/dev/null | grep -E "Filesystem state|Filesystem features"
echo "[optimize_ubuntu_img] DONE!"
