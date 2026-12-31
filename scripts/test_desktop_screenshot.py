#!/usr/bin/env python3
"""
Automated Linux 6.12 + Ubuntu 24.04.3 graphical desktop boot & screenshot verifier.
Runs in ephemeral VRAM disk mode so the rootfs image on disk is never modified.
"""
import argparse
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import threading
import time

ROOT_DIR = Path(__file__).resolve().parents[1]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--screenshot", default=str(ROOT_DIR / "results" / "ubuntu_desktop.png"), help="Output PNG path")
    ap.add_argument("--log", default=str(ROOT_DIR / "results" / "ubuntu_desktop.log"), help="Output console log path")
    ap.add_argument("--bin", default=str(ROOT_DIR / "build" / "gpuvm"), help="Path to gpuvm binary")
    ap.add_argument("--kernel", default=str(ROOT_DIR / "images" / "Image"), help="Path to RISC-V Linux Image")
    ap.add_argument("--disk", default=str(ROOT_DIR / "images" / "ubuntu-riscv64.img"), help="Path to Ubuntu ext4 image")
    ap.add_argument("--cpus", type=int, default=4)
    ap.add_argument("--mem", default=None, help="Guest RAM size (default: 2G for <=128 CPUs, 4G for >128 CPUs)")
    ap.add_argument("--settle-sec", type=float, default=14.0)
    ap.add_argument("--timeout-sec", type=float, default=240.0)
    ap.add_argument("--cold-cache", action="store_true", help="Purge persistent CUBIN caches before boot")
    args = ap.parse_args()

    os.makedirs(os.path.dirname(os.path.abspath(args.screenshot)), exist_ok=True)
    os.makedirs(os.path.dirname(os.path.abspath(args.log)), exist_ok=True)

    if args.cold_cache:
        for cdir in ("/dev/shm/gpuvm_cubin_cache", "/var/tmp/gpuvm_cubin_cache"):
            if os.path.exists(cdir):
                shutil.rmtree(cdir)
        print("[DesktopTest] Purged L1 (/dev/shm) and L2 (/var/tmp) CUBIN caches (cold boot)", flush=True)

    mem_size = args.mem if args.mem else ("4G" if args.cpus > 128 else "2G")

    for p in (args.screenshot, args.log):
        if os.path.exists(p):
            os.remove(p)

    cmd = [
        args.bin,
        "--arch", "D",
        "--cpus", str(args.cpus),
        "--mem", mem_size,
        "--kernel", args.kernel,
        "--disk", args.disk,
        "--ephemeral-disk",
        "--fb", "1024x600",
        "--screenshot", args.screenshot,
        "--console-log", args.log,
        "--cmdline",
        "console=ttyS0 earlycon=sbi root=/dev/vda rw rcupdate.rcu_expedited=1 "
        "init=/sbin/gpuvm-init "
        "gpuvm_autorun=/root/gpuvm-demos/start_desktop.sh",
        "--stats",
        "--timeout", str(int(args.timeout_sec)),
    ]

    proc = None
    try:
        t0 = time.monotonic()
        proc = subprocess.Popen(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="replace",
            bufsize=1,
        )

        t_smp = None
        t_init = None
        t_online = None
        t_xorg = None
        t_live = None
        stop_sent = False
        lock = threading.Lock()

        def reader():
            nonlocal t_smp, t_init, t_online, t_xorg, t_live
            for line in proc.stdout:
                now = time.monotonic() - t0
                with lock:
                    if t_smp is None and "smp: Brought up 1 node," in line:
                        t_smp = now
                        print(f"[DesktopTest] Milestone: SMP CPUs online at t={now:.2f}s", flush=True)
                    if t_init is None and "Run /sbin/gpuvm-init as init process" in line:
                        t_init = now
                        print(f"[DesktopTest] Milestone: /sbin/gpuvm-init reached at t={now:.2f}s", flush=True)
                    if t_online is None and "virtual RV64GC cores online" in line:
                        t_online = now
                        print(f"[DesktopTest] Milestone: gpuvm-init banner online at t={now:.2f}s", flush=True)
                    if t_xorg is None and "Xorg :0 is LIVE!" in line:
                        t_xorg = now
                        print(f"[DesktopTest] Milestone: Xorg :0 LIVE at t={now:.2f}s", flush=True)
                    if t_live is None and "GPUVM_REMOTE_DESKTOP_LIVE" in line:
                        t_live = now
                        print(f"[DesktopTest] Milestone: GPUVM_REMOTE_DESKTOP_LIVE at t={now:.2f}s!", flush=True)
                if any(k in line for k in (
                    "[VirtIO-Blk0]", "[Stats ", "Summary", "Wall time", "Cores active",
                    "Instructions", "Native SASS", "TLB hit", "CUDA launches",
                    "VirtIO-Blk I/O", "GPUVM_REMOTE_DESKTOP_LIVE",
                )):
                    sys.stdout.write(line)
                    sys.stdout.flush()

        th = threading.Thread(target=reader, daemon=True)
        th.start()

        while proc.poll() is None:
            elapsed = time.monotonic() - t0
            with lock:
                live_at = t_live
            if live_at is not None and not stop_sent and (elapsed - live_at) >= args.settle_sec:
                print(f"[DesktopTest] Desktop settled ({args.settle_sec:.1f}s post-LIVE); sending SIGINT...", flush=True)
                proc.send_signal(signal.SIGINT)
                stop_sent = True
            if elapsed > args.timeout_sec + 15.0:
                print("[DesktopTest] Hard timeout reached; terminating gpuvm...", flush=True)
                proc.kill()
                break
            time.sleep(0.25)

        th.join(timeout=5.0)
        rc = proc.wait(timeout=10.0)
        total_wall = time.monotonic() - t0

        shot_ok = os.path.exists(args.screenshot) and os.path.getsize(args.screenshot) > 4096
        shot_sz = os.path.getsize(args.screenshot) if os.path.exists(args.screenshot) else 0
        print(
            f"[DesktopTest] Finished rc={rc} total_wall={total_wall:.2f}s "
            f"t_smp={t_smp if t_smp else -1:.2f}s "
            f"t_init={t_init if t_init else -1:.2f}s "
            f"t_live={t_live if t_live else -1:.2f}s "
            f"screenshot={args.screenshot} ({shot_sz} bytes)",
            flush=True,
        )
        return 0 if (t_live is not None and shot_ok) else 1
    finally:
        if proc is not None and proc.poll() is None:
            try:
                proc.kill()
            except Exception:
                pass


if __name__ == "__main__":
    sys.exit(main())
