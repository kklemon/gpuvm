#!/usr/bin/env bash
set -euo pipefail

# Container-friendly Ubuntu 24.04.3 LTS (noble) riscv64 rootfs builder for gpuvm.
# Uses official Ubuntu Base riscv64 tarball + sandboxed apt-get riscv64 dependency
# resolution + dpkg-deb unpack + qemu-riscv64-static ldconfig/XKB precompile + mkfs.ext4 -d.
# Requires no loop mounts, CAP_SYS_ADMIN, or host binfmt_misc registration.

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
TOOLS_DIR="${GPUVM_TOOLS_DIR:-$REPO_ROOT/tools}"
OUT_IMG="${2:-$REPO_ROOT/images/ubuntu-riscv64.img}"
WORK="${GPUVM_UBUNTU_WORK:-/tmp/gpuvm-ubuntu-build-$$}"
ROOT_DIR="$WORK/rootfs"
APT_DIR="$WORK/apt"
IMG_SIZE_MB="${1:-3584}"

trap 'rm -rf "$WORK"' EXIT
mkdir -p "$(dirname "$OUT_IMG")"
rm -rf "$WORK" "$OUT_IMG"
mkdir -p "$ROOT_DIR" "$APT_DIR"/{lists/partial,archives/partial,preferences.d,sources.list.d}
touch "$APT_DIR/status"

echo "[build_ubuntu] 1/6 Downloading official Ubuntu 24.04.3 LTS (noble) riscv64 base..."
BASE_TAR="$(dirname "$OUT_IMG")/ubuntu-base-24.04.3-base-riscv64.tar.gz"
if [ ! -f "$BASE_TAR" ]; then
    curl -fL --progress-bar \
      "https://cdimage.ubuntu.com/ubuntu-base/releases/24.04/release/ubuntu-base-24.04.3-base-riscv64.tar.gz" \
      -o "$BASE_TAR"
fi
tar -xzf "$BASE_TAR" -C "$ROOT_DIR"

echo "[build_ubuntu] 2/6 Resolving & downloading riscv64 packages (Xorg, Openbox, Blender, Mesa, Python3)..."
cat << 'EOF' > "$APT_DIR/sources.list"
deb [arch=riscv64 trusted=yes] http://ports.ubuntu.com/ubuntu-ports noble main universe
deb [arch=riscv64 trusted=yes] http://ports.ubuntu.com/ubuntu-ports noble-updates main universe
EOF

APT_OPTS=(
  -o "APT::Architecture=riscv64"
  -o "APT::Architectures::=riscv64"
  -o "Dir::Etc::sourcelist=$APT_DIR/sources.list"
  -o "Dir::Etc::sourceparts=$APT_DIR/sources.list.d"
  -o "Dir::State::lists=$APT_DIR/lists"
  -o "Dir::State::status=$APT_DIR/status"
  -o "Dir::Cache::archives=$APT_DIR/archives"
  -o "Acquire::Languages=none"
)

cp "$ROOT_DIR/var/lib/dpkg/status" "$APT_DIR/status"
apt-get "${APT_OPTS[@]}" update -qq

PKGS=(
  procps psmisc iproute2 iputils-ping net-tools kmod dbus dbus-x11
  ncurses-term less file htop
  python3 python3-minimal
  xserver-xorg-core xserver-xorg-video-fbdev xserver-xorg-input-evdev xinit
  x11-xserver-utils x11-utils x11-apps xterm
  openbox xfce4-panel xfce4-terminal
  fonts-dejavu-core fontconfig
  mesa-utils libgl1-mesa-dri libglx-mesa0
  blender
)

DEBIAN_FRONTEND=noninteractive apt-get "${APT_OPTS[@]}" install -y --download-only --no-install-recommends "${PKGS[@]}" 2>&1 | tail -n 25

echo "[build_ubuntu] 3/6 Unpacking $(ls "$APT_DIR/archives/"*.deb | wc -l) riscv64 .deb packages..."
for deb in "$APT_DIR/archives/"*.deb; do
    dpkg-deb -x "$deb" "$ROOT_DIR"
done
for d in bin sbin lib; do
    if [ -d "$ROOT_DIR/$d" ] && [ ! -L "$ROOT_DIR/$d" ]; then
        cp -a "$ROOT_DIR/$d/." "$ROOT_DIR/usr/$d/"
        rm -rf "$ROOT_DIR/$d"
        ln -s "usr/$d" "$ROOT_DIR/$d"
    fi
done

echo "[build_ubuntu] 4/6 Running ldconfig, fontconfig & precompiling default XKB .xkm via qemu-riscv64-static..."
cp /usr/bin/qemu-riscv64-static "$ROOT_DIR/usr/bin/qemu-riscv64-static"

[ -e "$ROOT_DIR/usr/bin/X" ] || ln -sf Xorg "$ROOT_DIR/usr/bin/X"
[ -e "$ROOT_DIR/usr/bin/x-terminal-emulator" ] || ln -sf xterm "$ROOT_DIR/usr/bin/x-terminal-emulator"
[ -e "$ROOT_DIR/etc/ld.so.conf.d/riscv64-linux-gnu.conf" ] || echo "/usr/lib/riscv64-linux-gnu" > "$ROOT_DIR/etc/ld.so.conf.d/riscv64-linux-gnu.conf"
find "$ROOT_DIR/usr/lib" -maxdepth 4 -name "*.so*" -printf '%h\n' | sort -u | sed "s|^$ROOT_DIR||" > "$ROOT_DIR/etc/ld.so.conf.d/gpuvm-all.conf"

chroot "$ROOT_DIR" /usr/bin/qemu-riscv64-static /usr/sbin/ldconfig.real || true
chroot "$ROOT_DIR" /usr/bin/qemu-riscv64-static /usr/bin/fc-cache -f 2>/dev/null || true

# Precompile BOTH default Xorg keymaps (evdev + core xfree86) once at build time!
mkdir -p "$ROOT_DIR/var/lib/xkb"
cat << 'EOF' > "$ROOT_DIR/var/lib/xkb/prebuilt-default.key"
xkb_keymap "default" {
    xkb_keycodes             { include "evdev+aliases(qwerty)" };
    xkb_types                { include "complete" };
    xkb_compatibility        { include "complete" };
    xkb_symbols              { include "pc+us+inet(evdev)" };
    xkb_geometry             { include "pc(pc105)" };
};
EOF
cat << 'EOF' > "$ROOT_DIR/var/lib/xkb/prebuilt-xfree86.key"
xkb_keymap "default" {
    xkb_keycodes             { include "xfree86+aliases(qwerty)" };
    xkb_types                { include "complete" };
    xkb_compatibility        { include "complete" };
    xkb_symbols              { include "pc+us+inet(pc105)" };
    xkb_geometry             { include "pc(pc105)" };
};
EOF
mv "$ROOT_DIR/usr/bin/xkbcomp" "$ROOT_DIR/usr/bin/xkbcomp.real"
chroot "$ROOT_DIR" /usr/bin/qemu-riscv64-static /usr/bin/xkbcomp.real \
    -w 1 -R/usr/share/X11/xkb -xkm - /var/lib/xkb/prebuilt-default.xkm \
    < "$ROOT_DIR/var/lib/xkb/prebuilt-default.key"
chroot "$ROOT_DIR" /usr/bin/qemu-riscv64-static /usr/bin/xkbcomp.real \
    -w 1 -R/usr/share/X11/xkb -xkm - /var/lib/xkb/prebuilt-xfree86.xkm \
    < "$ROOT_DIR/var/lib/xkb/prebuilt-xfree86.key"
cp "$ROOT_DIR/var/lib/xkb/prebuilt-default.xkm" "$ROOT_DIR/etc/X11/gpuvm-evdev-us.xkm"

echo -n "  Verify python3 : "; chroot "$ROOT_DIR" /usr/bin/qemu-riscv64-static /usr/bin/python3 --version
echo -n "  Verify blender : "; chroot "$ROOT_DIR" /usr/bin/qemu-riscv64-static /usr/bin/blender --version | head -n 1
echo -n "  Verify Xorg    : "; chroot "$ROOT_DIR" /usr/bin/qemu-riscv64-static /usr/lib/xorg/Xorg -version 2>&1 | grep -m1 "X.Org" || true
rm -f "$ROOT_DIR/usr/bin/qemu-riscv64-static"

echo "[build_ubuntu] 5/6 Cross-compiling native C gpuvm-init, xkbcomp_fast, gpuvm-panel & installing configs..."
echo "gpuvm-ubuntu" > "$ROOT_DIR/etc/hostname"
cat << 'EOF' > "$ROOT_DIR/etc/hosts"
127.0.0.1 localhost gpuvm-ubuntu
EOF
sed -i 's/^root:[^:]*:/root::/' "$ROOT_DIR/etc/shadow"

# Cross-compile C helpers
mkdir -p "$ROOT_DIR/usr/local/bin" "$WORK/x11libs"
ln -sf "$ROOT_DIR/usr/lib/riscv64-linux-gnu/libX11.so.6" "$WORK/x11libs/libX11.so"
riscv64-linux-gnu-gcc -O2 -Wall -Wextra -s "$TOOLS_DIR/gpuvm_init.c" -o "$ROOT_DIR/usr/sbin/gpuvm-init"
riscv64-linux-gnu-gcc -O2 -Wall -Wextra -s "$TOOLS_DIR/xkbcomp_fast.c" -o "$ROOT_DIR/usr/bin/xkbcomp"
riscv64-linux-gnu-gcc -O2 -Wall -Wextra -s "$TOOLS_DIR/gpuvm_panel.c" \
    -I/usr/include -L"$WORK/x11libs" -L"$ROOT_DIR/usr/lib/riscv64-linux-gnu" \
    -Wl,-rpath-link,"$ROOT_DIR/usr/lib/riscv64-linux-gnu" -lX11 \
    -o "$ROOT_DIR/usr/local/bin/gpuvm-panel"
SYSMON_SRC="$TOOLS_DIR/gpuvm_sysmon.c"
if [ -f "$SYSMON_SRC" ]; then
    riscv64-linux-gnu-gcc -O2 -Wall -Wextra -s "$SYSMON_SRC" \
        -I/usr/include -L"$WORK/x11libs" -L"$ROOT_DIR/usr/lib/riscv64-linux-gnu" \
        -Wl,-rpath-link,"$ROOT_DIR/usr/lib/riscv64-linux-gnu" -lX11 \
        -o "$ROOT_DIR/usr/local/bin/gpuvm-sysmon"
fi

# Pre-baked Xorg config (zero ext4 writes during boot)
mkdir -p "$ROOT_DIR/etc/X11/xorg.conf.d"
cat << 'EOF' > "$ROOT_DIR/etc/X11/xorg.conf.d/10-gpuvm-fbdev.conf"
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

Section "Device"
    Identifier "GpuVmSimpleDRM"
    Driver "modesetting"
    Option "kmsdev" "/dev/dri/card0"
    Option "AccelMethod" "none"
    Option "ShadowFB" "false"
EndSection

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

# Keep legacy shell init script backup at /sbin/gpuvm-init.sh
cat << 'EOF' > "$ROOT_DIR/usr/sbin/gpuvm-init.sh"
#!/bin/bash
export PATH=/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin
export HOME=/root
export TERM=xterm-256color
mount -t proc proc /proc 2>/dev/null || true
mount -t sysfs sysfs /sys 2>/dev/null || true
mount -t devtmpfs devtmpfs /dev 2>/dev/null || true
mkdir -p /dev/pts /dev/shm /run /tmp /tmp/.X11-unix
chmod 1777 /tmp /tmp/.X11-unix
mount -t devpts devpts /dev/pts 2>/dev/null || true
mount -t tmpfs tmpfs /dev/shm 2>/dev/null || true
mount -t tmpfs tmpfs /run 2>/dev/null || true
mount -t tmpfs tmpfs /tmp 2>/dev/null || true
mkdir -p /tmp/.X11-unix && chmod 1777 /tmp/.X11-unix
hostname gpuvm-ubuntu
ip link set lo up 2>/dev/null || true
ip link set eth0 up 2>/dev/null || true
ip addr add 10.0.2.15/24 dev eth0 2>/dev/null || true
exec /bin/bash -i
EOF
chmod +x "$ROOT_DIR/usr/sbin/gpuvm-init.sh"

# Zero-subshell POSIX dash start_desktop.sh
mkdir -p "$ROOT_DIR/root/gpuvm-demos"
cat << 'EOF' > "$ROOT_DIR/root/gpuvm-demos/start_desktop.sh"
#!/bin/sh
export PATH=/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin
export DISPLAY=:0
export HOME=/root
ulimit -n 1024 2>/dev/null || true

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

XORG_CONF_ARG=""
if [ "$KBD_DEV" != "/dev/input/event0" ] || [ "$TAB_DEV" != "/dev/input/event1" ]; then
    sed "s|/dev/input/event0|$KBD_DEV|; s|/dev/input/event1|$TAB_DEV|" \
        /etc/X11/xorg.conf.d/10-gpuvm-fbdev.conf > /tmp/xorg-gpuvm.conf
    XORG_CONF_ARG="-config /tmp/xorg-gpuvm.conf"
fi

NCPUS="${GPUVM_NCPUS:-1}"
KERNEL_STR="${GPUVM_KERNEL:-Linux riscv64}"
ONLINE_STR="${GPUVM_CPU_ONLINE:-0}"
MEM_STR="${GPUVM_MEM_MIB:-2048 MiB}"

[ -p /tmp/xready ] || mkfifo /tmp/xready
echo "[Desktop] Starting X.Org 1.21 (-displayfd zero-poll + evdev + cached XKB)..."
/usr/lib/xorg/Xorg :0 -seat gpuvm $XORG_CONF_ARG -ac -nolisten tcp -noreset -fp built-ins -ardelay 500 -arinterval 50 -displayfd 3 -logfile /tmp/Xorg.0.log 3>/tmp/xready &
XPID=$!

IFS= read -r _XDISP < /tmp/xready
echo "[Desktop] Xorg LIVE on :${_XDISP:-0}! Launching Openbox + Top App Bar + Task Manager + Terminal + htop..."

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
chmod +x "$ROOT_DIR/root/gpuvm-demos/start_desktop.sh"

echo "[build_ubuntu] 6/6 Packing rootfs ($(du -sh "$ROOT_DIR" | cut -f1)) into ${IMG_SIZE_MB} MiB clean ext4 image..."
truncate -s "${IMG_SIZE_MB}M" "$OUT_IMG"
mkfs.ext4 -q -F -L gpuvm-ubuntu -d "$ROOT_DIR" "$OUT_IMG"
e2fsck -fy "$OUT_IMG" || true

ls -lh "$OUT_IMG"
echo "[build_ubuntu] DONE!"
