#!/usr/bin/env python3
"""
Single-core & 1,024-core RV64GC microbenchmark suite for gpuvm.
Automatically cross-compiles benchmark ELFs if missing and verifies bit-exact checksums.
"""
import argparse
import json
import os
from pathlib import Path
import re
import subprocess
import time

BENCH_DIR = Path(__file__).resolve().parent
ROOT_DIR = BENCH_DIR.parent
BDIR = BENCH_DIR / "build"
DEFAULT_BIN = str(ROOT_DIR / "build" / "gpuvm")
DEFAULT_OUT = str(ROOT_DIR / "results" / "microbench.json")

SOURCES = [
    "bench_branchy_os",
    "bench_mmu_sv39",
    "bench_syscall_trap",
    "bench_fp_bvh",
    "bench_cold_ramp",
]

CASES = [
    ("1c_branchy_os",    "bench_branchy_os.elf",   1,    "64M",  120),
    ("1c_mmu_sv39",      "bench_mmu_sv39.elf",     1,    "64M",  120),
    ("1c_syscall_trap",  "bench_syscall_trap.elf", 1,    "64M",  120),
    ("1c_fp_bvh",        "bench_fp_bvh.elf",       1,    "64M",  120),
    ("1c_cold_ramp",     "bench_cold_ramp.elf",    1,    "64M",  120),
    ("1024c_fp_bvh",     "bench_fp_bvh.elf",       1024, "256M", 120),
    ("1024c_branchy_os", "bench_branchy_os.elf",   1024, "256M", 120),
]


def ensure_built():
    os.makedirs(BDIR, exist_ok=True)
    ld_script = str(ROOT_DIR / "tests" / "bare.ld")
    cflags = [
        "riscv64-linux-gnu-gcc", "-O2", "-march=rv64gc", "-mabi=lp64d",
        "-static", "-fno-pie", "-no-pie", "-ffreestanding", "-nostdlib",
        "-nostartfiles", "-fno-math-errno", "-mcmodel=medany",
        "-Wl,--no-warn-rwx-segments", "-T", ld_script,
    ]
    for stem in SOURCES:
        src = BENCH_DIR / f"{stem}.c"
        elf = BDIR / f"{stem}.elf"
        if not elf.exists() or elf.stat().st_mtime < src.stat().st_mtime:
            subprocess.run(cflags + [str(src), "-o", str(elf)], check=True)


def run_one(name, elf_name, cpus, mem, timeout, arch="D", jit_thresh=32, bin_path=DEFAULT_BIN, cold_cache=False):
    cmd = [
        bin_path, "--arch", arch, "--cpus", str(cpus), "--mem", mem,
        "--elf", str(BDIR / elf_name), "--smp-bare", "--fb", "0",
        "--jit-thresh", str(jit_thresh), "--timeout", str(timeout),
    ]
    env = os.environ.copy()
    if cold_cache:
        env["GPUVM_COLD_CACHE"] = "1"

    t0 = time.monotonic()
    p = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, env=env, timeout=timeout + 20)
    wall = time.monotonic() - t0
    out = p.stdout + "\n" + p.stderr

    def grab(pat, cast=float, default=0.0):
        m = re.search(pat, out)
        return cast(m.group(1)) if m else default

    line = next((l.strip() for l in p.stdout.splitlines() if "PASS" in l), "")
    res = {
        "name": name, "arch": arch, "cpus": cpus, "rc": p.returncode,
        "pass": ("PASS" in line), "stdout": line,
        "wall_s": grab(r"Wall time\s*:\s*([0-9.]+)\s*s", float, wall),
        "insts": grab(r"Instructions\s*:\s*(\d+)", int, 0),
        "mips": grab(r"->\s*([0-9.]+)\s*MIPS", float, 0.0),
        "gips": grab(r"\(([0-9.]+)\s*GIPS\)", float, 0.0),
        "jit_pct": grab(r"Native SASS JIT\s*:.*?\(([0-9.]+)%\)", float, 0.0),
        "jit_blks": grab(r"Native SASS JIT\s*:.*?\|\s*(\d+)\s*blocks", int, 0),
        "jit_comp_ms": grab(r"compiles\s*\(([0-9.]+)\s*ms\)", float, 0.0),
        "tlb_hit": grab(r"TLB hit rate\s*:\s*([0-9.]+)%", float, 100.0),
    }
    status = "PASS" if res["pass"] else "FAIL"
    print(
        f"[{name:18s}] {status} | wall={res['wall_s']:6.3f}s | {res['mips']:10.2f} MIPS ({res['gips']:7.3f} GIPS) "
        f"| JIT={res['jit_pct']:5.1f}% ({res['jit_blks']:5d} blks, {res['jit_comp_ms']:7.1f}ms) | {line[:55]}",
        flush=True,
    )
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bin", default=DEFAULT_BIN)
    ap.add_argument("--arch", default="D")
    ap.add_argument("--jit-thresh", type=int, default=32)
    ap.add_argument("--out", default=DEFAULT_OUT)
    ap.add_argument("--only", default="")
    ap.add_argument("--cold-cache", action="store_true", help="Disable persistent CUBIN cache (measure cold JIT)")
    args = ap.parse_args()

    ensure_built()
    runs = []
    for name, elf_name, cpus, mem, to in CASES:
        if args.only and args.only not in name:
            continue
        runs.append(run_one(
            name, elf_name, cpus, mem, to,
            arch=args.arch, jit_thresh=args.jit_thresh, bin_path=args.bin, cold_cache=args.cold_cache,
        ))

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w") as f:
        json.dump({"timestamp": time.strftime("%Y-%m-%d %H:%M:%S UTC", time.gmtime()), "runs": runs}, f, indent=2)
    print(f"\nSaved results to {args.out}")


if __name__ == "__main__":
    main()
