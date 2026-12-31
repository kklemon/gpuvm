# Benchmarks

All measurements below were collected on the following system:
- **GPU**: NVIDIA GeForce RTX 3090 (`sm_86`, 82 SMs, 24 GiB GDDR6X, CUDA 13.2)
- **Host**: Linux `x86_64` (`PCIe HostNativeAtomics=0`)
- **Verification**: Every bare-metal and microbenchmark run checks bit-exact arithmetic/cryptographic checksums; every Linux/Ubuntu desktop boot verifies `0` kernel panics/Oops/ext4 errors and captures a live VRAM framebuffer PNG.

---

## 1. Linux 6.12.6 + Ubuntu 24.04.3 LTS Graphical Desktop Cold Boot

Full-system boot from process start (`t = 0`, including 8-thread GDDR6X VRAM disk preload and dynamic FDT generation) to `Run /sbin/gpuvm-init` (`t_init`) and live graphical X11 desktop (`Xorg` + `Openbox` + `gpuvm-panel` + `gpuvm-sysmon` + `xeyes` + `xterm` + `htop`, `GPUVM_REMOTE_DESKTOP_LIVE`):

| Configuration | Guest RAM | Disk Preload (`2.2 GiB`) | SMP Online (`t_smp`) | Kernel &rightarrow; Init (`t_init`) | **Full Desktop (`t_live`, True Cold)** | **Full Desktop (`t_live`, Warm)** | Compiled JIT Blocks |
|---:|---:|---:|---:|---:|---:|---:|---:|
| **4 vCPUs** | 2 GiB | 77.7 ms | 7.99 s | **17.23 s** | **49.12 s** | **49.63 s** | 30,218 (`0` evictions) |
| **1,024 vCPUs** | 4 GiB | 89.8 ms | 162.19 s | **227.76 s** | **271.16 s** *(4m 31s)* | **281.61 s** | 51,898 (`89.0%` JIT) |
| **2,048 vCPUs** | 4 GiB | 76.0 ms | 466.63 s | **617.43 s** | **668.31 s** *(11m 08s)* | **664.36 s** | 61,478 (`90.3%` JIT) |

- **Zero-pause cold compilation**: Cold-cache (`GPUVM_COLD_CACHE=1` / purged `/dev/shm` & `/var/tmp` caches) and warm-cache Linux boot times are nearly identical because `nvPTXCompiler` and off-thread `nvlink` run asynchronously on host CPU threads while the GPU executes inside the persistent megakernel.
- **$O(1)$ userspace desktop startup across core counts**: Userspace boot (`t_init -> t_live`) takes **31.9 s** at 4 vCPUs, **43.4 s** at 1,024 vCPUs, and **50.9 s** at 2,048 vCPUs (`Xorg` RSS: `9.1 MiB`; total 4-core desktop RAM: `39 MiB`).

---

## 2. Single-Core & 1,024-Core Microbenchmarks (`benchmarks/run_microbench.py`)

End-to-end wall time and throughput (including startup and JIT compilation on cold runs):

| Benchmark | Workload Description | Virtual Cores | Cold Wall *(MIPS / GIPS)* | **Warm Wall *(MIPS / GIPS)*** |
|---|---|---:|---:|---:|
| `1c_fp_bvh` | FP32 BVH ray-box/triangle traversal | 1 | 0.538 s *(9.35 MIPS)* | **0.051 s *(98.67 MIPS)*** |
| `1c_mmu_sv39` | 3-level `Sv39` virtual-memory pointer walk | 1 | 0.774 s *(31.31 MIPS)* | **0.363 s *(66.74 MIPS)*** |
| `1c_syscall_trap` | U-mode `ecall` &rightarrow; `stvec` &rightarrow; `sret` ping-pong | 1 | 0.184 s *(3.15 MIPS)* | **0.016 s *(35.59 MIPS)*** |
| `1c_branchy_os` | 2,850-block branch-heavy OS scheduler/VFS | 1 | 1.770 s *(13.03 MIPS)* | **0.799 s *(28.85 MIPS)*** |
| `1c_cold_ramp` | 3,107-block low-reuse cold code stream | 1 | **0.719 s *(7.77 MIPS)*** | 0.896 s *(6.24 MIPS)* |
| `1024c_fp_bvh` | 1,024-core concurrent FP32 BVH raytracing | 1,024 | 0.444 s *(1.471 GIPS)* | **0.048 s *(13.461 GIPS)*** |
| `1024c_branchy_os` | 1,024-core divergent OS dispatch | 1,024 | 0.797 s *(0.988 GIPS)* | **0.094 s *(8.344 GIPS)*** |

Additional targeted kernel/ISA accelerators on RTX 3090:
- **Sv39 Linux bulk memory/string loops (`Warp-Turbo`)**: up to **315.8 MIPS** on single-core `memset`/`clear_page`/`memcpy`/`copy_page`/`strlen`.
- **RISC-V Vector `RVV 1.0` (`test_rv64_rvv.elf`, `VLEN=1024`)**: **89.8×** guest instruction reduction and **3.6–4.2×** single-core wall-clock speedup over scalar `RV64GC`.

---

## 3. Many-Core Scaling: 1 &rightarrow; 4,096 Virtual RV64GC Cores

Measured on `build/test_compute_loop.elf` (`120M` RV64GC instructions per core, `--arch D`):

| Virtual Cores | Execution Mode | Wall Time | Aggregate Throughput | Scaling vs. 1 Core |
|---:|---|---:|---:|---:|
| **1** | MIMD-1 (1 warp) | 0.303 s | **0.396 GIPS** *(395.9 MIPS)* | 1.0× |
| **64** | MIMD-1 (64 warps) | 0.308 s | **24.93 GIPS** | 63.0× |
| **256** | MIMD-1 (256 warps) | 0.309 s | **99.34 GIPS** | 251.0× |
| **1,024** | MIMD-1 (1,024 warps) | 1.326 s | **92.64 GIPS** | 234.0× |
| **2,048** | MIMD-1 (2,048 warps) | 2.216 s | **110.90 GIPS** | 280.1× |
| **4,096** | **SIMT-32 Hive (128 warps × 32 lanes)** | **0.923 s** *(1.033 s cold)* | **532.41 GIPS** *(475.9 GIPS cold)* | **1,344.9×** |

Up to 256 cores (~3.1 warps/SM across 82 SMs), `MIMD-1` scales nearly linearly in constant `~0.31 s` wall time while keeping full per-core branch independence. Above 2,048 active cores, `Arch D` switches homogeneous clusters to `SIMT-32` (32 vCPUs per warp), utilizing all 10,496 INT32/FP32 lanes to reach **0.532 TIPS** (`532.41 GIPS`).

---

## 4. Execution Engine Comparison (`--arch=A|B|C|D`)

| Workload | Arch A *(SIMT-Naive)* | Arch B *(MIMD-WarpCore)* | Arch C *(Warp-Hive)* | **Arch D *(Apex-PTX JIT)*** |
|---|---:|---:|---:|---:|
| **1-Core Compute** (`120M` insts) | 1.30 MIPS (`92.6s`) | 1.32 MIPS (`90.8s`) | 1.54 MIPS (`78.1s`) | **395.9 MIPS (`0.30s`)** |
| **1,024-Core Compute** (`122.9B` insts) | 0.66 GIPS (`186.9s`) | 1.16 GIPS (`106.0s`) | 0.73 GIPS (`169.4s`) | **92.6 GIPS (`1.33s`)** |
| **1,024-Core SMP Atomics** (`test_rv64_isa.elf`) | 212 MIPS (`1.85s`) | 444 MIPS (`1.34s`) | 226 MIPS (`1.95s`) | **601.7 MIPS (`0.66s`)** |
| **1,024-Core 3D Raytracer** (`640×360`) | 191 MIPS (`0.69s`) | 901 MIPS (`0.15s`) | 204 MIPS (`0.64s`) | **440+ MIPS (`0.30s`)** |

---

## 5. Reproducing Benchmarks

```bash
# Build gpuvm and bare-metal test ELFs
make -j$(nproc) all tests

# Run the 7-case 1c & 1024c microbenchmark suite (add --cold-cache for uncached JIT timings)
python3 benchmarks/run_microbench.py
python3 benchmarks/run_microbench.py --cold-cache

# Run the full Arch A/B/C/D comparison & 1 -> 4,096 core scaling sweep
python3 scripts/run_benchmarks.py

# Benchmark a full cold-cache Linux 6.12.6 + Ubuntu 24.04.3 graphical desktop boot
python3 scripts/test_desktop_screenshot.py --cpus 4 --cold-cache
```
