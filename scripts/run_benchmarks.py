#!/usr/bin/env python3
"""
gpuvm Architecture & Many-Core Scaling Benchmark Suite.

Compares Arch A (SIMT-Naive), Arch B (MIMD-WarpCore), Arch C (Warp-Hive),
and Arch D (Apex-PTX Native SASS JIT + Megakernel) across:
  1. 1,024-core RV64GC ISA + hardware atomic SMP torture (test_rv64_isa.elf)
  2. 1,024-core 3D floating-point raytracer (test_raytrace_1024.elf)
  3. Core-count scaling (1 -> 4,096 virtual RV64GC cores) on test_compute_loop.elf
"""
import json
import os
from pathlib import Path
import re
import subprocess
import time

ROOT_DIR = Path(__file__).resolve().parents[1]
BUILD_DIR = ROOT_DIR / "build"
RESULTS_DIR = ROOT_DIR / "results"
GPUVM = str(BUILD_DIR / "gpuvm")
OUT_JSON = str(RESULTS_DIR / "benchmark_results.json")


def run_case(name, args, timeout=60):
    cmd = [GPUVM] + args
    t0 = time.monotonic()
    p = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, timeout=timeout)
    wall_ext = time.monotonic() - t0
    out = p.stdout + "\n" + p.stderr

    def grab(pattern, cast=float, default=0.0):
        m = re.search(pattern, out)
        return cast(m.group(1)) if m else default

    res = {
        "name": name,
        "cmd": " ".join(cmd),
        "rc": p.returncode,
        "wall_s": grab(r"Wall time\s*:\s*([0-9.]+)\s*s", float, wall_ext),
        "cores_started": grab(r"Cores active\s*:\s*(\d+)\s*/", int, 0),
        "cores_total": grab(r"Cores active\s*:\s*\d+\s*/\s*(\d+)", int, 0),
        "instructions": grab(r"Instructions\s*:\s*(\d+)", int, 0),
        "mips": grab(r"->\s*([0-9.]+)\s*MIPS", float, 0.0),
        "gips": grab(r"\(([0-9.]+)\s*GIPS\)", float, 0.0),
        "jit_pct": grab(r"Native SASS JIT\s*:.*?\(([0-9.]+)%\)", float, 0.0),
        "jit_blocks": grab(r"Native SASS JIT\s*:.*?\|\s*(\d+)\s*blocks", int, 0),
        "tlb_hit_pct": grab(r"TLB hit rate\s*:\s*([0-9.]+)%", float, 100.0),
        "stdout_line": next((ln.strip() for ln in p.stdout.splitlines() if ln.strip()), ""),
    }
    print(
        f"[{name:30s}] wall={res['wall_s']:6.3f}s | {res['mips']:10.2f} MIPS ({res['gips']:7.3f} GIPS) "
        f"| JIT={res['jit_pct']:5.1f}% | {res['stdout_line'][:60]}",
        flush=True,
    )
    return res


def main():
    os.makedirs(RESULTS_DIR, exist_ok=True)
    if not (BUILD_DIR / "gpuvm").exists() or not (BUILD_DIR / "test_compute_loop.elf").exists():
        subprocess.run(["make", "-C", str(ROOT_DIR), "-j", "all", "tests"], check=True)

    results = {"timestamp": time.strftime("%Y-%m-%d %H:%M:%S UTC", time.gmtime()), "runs": []}

    print("=== 1. 1,024-Core RV64GC ISA + Hardware Atomic SMP Torture ===", flush=True)
    for arch in ["A", "B", "C", "D"]:
        r = run_case(
            f"isa_1024_arch_{arch}",
            [
                "--arch", arch, "--cpus", "1024", "--mem", "256M",
                "--elf", str(BUILD_DIR / "test_rv64_isa.elf"), "--smp-bare",
                "--fb", "0", "--jit-thresh", "4", "--timeout", "30",
            ],
        )
        assert "[PASS]" in r["stdout_line"], f"ISA test failed for Arch {arch}: {r['stdout_line']}"
        results["runs"].append(r)

    print("\n=== 2. 1,024-Core 3D Floating-Point Raytracer (640x360) ===", flush=True)
    checksums = set()
    for arch in ["A", "B", "C", "D"]:
        r = run_case(
            f"raytrace_1024_arch_{arch}",
            [
                "--arch", arch, "--cpus", "1024", "--mem", "256M",
                "--elf", str(BUILD_DIR / "test_raytrace_1024.elf"), "--smp-bare",
                "--fb", "640x360", "--screenshot", str(RESULTS_DIR / f"raytrace_arch_{arch}.png"),
                "--jit-thresh", "4", "--timeout", "45",
            ],
        )
        m = re.search(r"checksum=(\d+)", r["stdout_line"])
        assert m, f"Missing raytracer checksum for Arch {arch}: {r['stdout_line']}"
        checksums.add(m.group(1))
        results["runs"].append(r)
    assert len(checksums) == 1, f"Raytracer checksum mismatch across architectures: {checksums}"
    print(f"  Verified bit-identical raytracer checksum across A/B/C/D: {next(iter(checksums))}", flush=True)

    print("\n=== 3. Single-Core Compute Throughput (Arch A vs B vs C vs D) ===", flush=True)
    for arch in ["A", "B", "C", "D"]:
        r = run_case(
            f"compute_1c_arch_{arch}",
            [
                "--arch", arch, "--cpus", "1", "--mem", "64M",
                "--elf", str(BUILD_DIR / "test_compute_loop.elf"), "--smp-bare",
                "--fb", "0", "--jit-thresh", "2", "--slice-steps", "500000", "--timeout", "180",
            ],
            timeout=200,
        )
        results["runs"].append(r)

    print("\n=== 4. Many-Core Scaling Sweep (1 -> 4,096 Virtual RV64GC Cores, Arch D) ===", flush=True)
    for cpus in [1, 16, 64, 256, 1024, 2048, 4096]:
        mem = "512M" if cpus >= 2048 else "256M"
        r = run_case(
            f"scale_arch_D_{cpus}c",
            [
                "--arch", "D", "--cpus", str(cpus), "--mem", mem,
                "--elf", str(BUILD_DIR / "test_compute_loop.elf"), "--smp-bare",
                "--fb", "0", "--jit-thresh", "2", "--slice-steps", "500000", "--timeout", "60",
            ],
        )
        results["runs"].append(r)

    print("\n=== 5. Many-Core Comparison at 1,024 Cores (Arch A vs B vs C vs D) ===", flush=True)
    for arch in ["A", "B", "C"]:
        r = run_case(
            f"scale_arch_{arch}_1024c",
            [
                "--arch", arch, "--cpus", "1024", "--mem", "256M",
                "--elf", str(BUILD_DIR / "test_compute_loop.elf"), "--smp-bare",
                "--fb", "0", "--slice-steps", "500000", "--timeout", "240",
            ],
            timeout=260,
        )
        results["runs"].append(r)

    with open(OUT_JSON, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nSaved benchmark results to {OUT_JSON}")


if __name__ == "__main__":
    main()
