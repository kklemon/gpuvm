<p align="center">
  <img src="assets/banner.png" alt="gpuvm — 4,096 RISC-V cores crammed into one GPU" width="100%">
</p>

<p align="center">
  <strong>An experimental many-core 64-bit RISC-V virtual machine that runs directly on an NVIDIA GPU.</strong>
</p>

<p align="center">
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-MIT-blue.svg" alt="MIT License"></a>
</p>

<p align="center">
  <a href="docs/architecture.md">Architecture</a> &middot;
  <a href="docs/benchmarks.md">Benchmarks</a> &middot;
  <a href="docs/linux-desktop.md">Linux &amp; Ubuntu Desktop</a> &middot;
  <a href="docs/remote-desktop.md">Remote Desktop &amp; Snapshots</a>
</p>

---

**`gpuvm`** is a full-system 64-bit RISC-V (**RV64GCV + Sv39/Sv48 + Sstc**) virtual machine written in CUDA and PTX that turns a single NVIDIA GPU into a **1 to 4,096-core virtual computer**. It boots Linux 6.12.6 SMP and runs an interactive Ubuntu 24.04.3 LTS X11 desktop directly out of GPU VRAM.

Every guest CPU instruction, MMU page-table walk, TLB lookup, atomic memory operation, and VRAM disk/framebuffer access executes on the GPU. The host CPU only services asynchronous peripheral I/O (UART, VirtIO network/input, H.264/VNC display streaming) and compiles hot guest code regions to native GPU SASS in the background.

### What It Runs

Measured on a single **NVIDIA GeForce RTX 3090** (`sm_86`, 82 SMs, 24 GiB VRAM):

| Workload | Virtual Cores | Performance / Boot Time | Notes |
|---|---:|---:|---|
| **Ubuntu 24.04.3 LTS X11 Desktop** | 4 | **~49 s** cold boot (`~17 s` to `init`) | `Xorg` + `Openbox` + `xterm` + `htop` in 39 MiB guest RAM |
| **Ubuntu 24.04.3 LTS X11 Desktop** | 1,024 | **~4.5 min** cold boot | All 1,024 SMP cores online (`0–1023`) + live core heatmap |
| **Ubuntu 24.04.3 LTS X11 Desktop** | 2,048 | **~11 min** cold boot | All 2,048 SMP cores online (`0–2047`) in 4 GiB guest RAM |
| **1,024-Core 3D FP Raytracer** | 1,024 | **~0.30 s** (`640×360`) | Bit-identical across all 4 GPU execution engines |
| **Single-Core RV64GC Compute / BVH** | 1 | **98 – 396 MIPS** | Native SASS JIT + software OoO scheduling |
| **Many-Core RV64GC Compute** | 4,096 | **532.4 GIPS** (`0.53 TIPS`) | Adaptive MIMD-1 &leftrightarrow; SIMT-32 warp morphing |

<p align="center">
  <img src="assets/ubuntu-desktop-2048c.png" alt="2,048-core RISC-V Ubuntu 24.04.3 LTS desktop running in RTX 3090 VRAM" width="100%">
</p>

See [docs/benchmarks.md](docs/benchmarks.md) for cold- vs. warm-cache numbers, microbenchmarks, and scaling curves.

> [!WARNING]
> **`gpuvm` is an experimental research virtual machine.** It was built as a proof of concept to explore how far single-thread and thousand-core full-system CPU virtualization can be pushed on a SIMT GPU. Expect rough edges, slow cold single-threaded dynamic linking compared to native CPUs, and breaking changes. Do not run production workloads on it (unless your production workload specifically requires 2,048 RISC-V cores inside one graphics card).

---

## Quickstart

**Requirements**: Linux (`x86_64`), NVIDIA GPU (`sm_80`+ recommended), CUDA Toolkit (`nvcc`), FFmpeg/libpng headers (`libavcodec-dev`, `libavformat-dev`, `libavutil-dev`, `libpng-dev`), and a RISC-V cross-compiler (`gcc-riscv64-linux-gnu`) for bare-metal tests and guest tools.

```bash
# Build gpuvm (auto-detects your GPU architecture via nvidia-smi)
make -j$(nproc)

# Build and run the bare-metal RV64GCV, 1,024-core SMP atomics, SMC, and VirtIO test suites
make test

# Render a 640x360 3D raytraced scene across 1,024 virtual RV64GC cores
./build/gpuvm --arch D --cpus 1024 --mem 256M --smp-bare \
  --fb 640x360 --screenshot results/raytrace.png --elf build/test_raytrace_1024.elf
```

To build the Linux 6.12.6 kernel and Ubuntu 24.04.3 desktop image and connect over a browser, see [Linux & Ubuntu Desktop](docs/linux-desktop.md) and [Remote Desktop & Snapshots](docs/remote-desktop.md).

---

## How It Works

```mermaid
flowchart LR
    GUEST["Guest RV64GCV<br/>1–4,096 vCPUs in VRAM"] --> MK["Persistent GPU Megakernel<br/>Inline MMU · SBI · Traps · Uop Cache"]
    MK --> PROF["Hot-Block Profiler<br/>& Non-Overlapping CFG"]
    PROF --> JIT["Async Apex-PTX JIT<br/>OoO · Outlining · Macro-Shards"]
    JIT --> SASS["Native GPU SASS<br/>MIMD-1 ↔ SIMT-32 + Warp-Turbo"]
    SASS --> IO["VRAM Framebuffer & Disk<br/>+ Async Host VirtIO / NVENC"]
```

- **Adaptive MIMD-1 &leftrightarrow; SIMT-32 Execution**: Heterogeneous OS/desktop threads run 1 vCPU per warp across SMs with zero branch-divergence penalty, while idle lanes assist with 32-wide bulk memory ops (`Warp-Turbo`), `RVV 1.0` vector instructions, and register victim D-TLBs. Above 2,048 active cores, homogeneous compute threads pack 32 vCPUs per warp across all CUDA cores.
- **Background RV64 &rightarrow; PTX &rightarrow; SASS JIT**: Hot guest regions are translated asynchronously into raw PTX, optimized (software OoO scheduling, hyperblock if-conversion, structural outlining, incremental macro-shards), linked off-thread via `nvlink`, and hot-swapped with zero GPU pause.
- **Persistent Full-System GPU Megakernel**: Cold blocks, `Sv39`/`Sv48` page walks, page faults, interrupts, `SBI` calls (`TIME`, `IPI`, `RFENCE`, `HSM`), and `16550A` UART/RTC MMIO execute inline on the GPU without exiting to the host.
- **Zero-IPI-Storm Coherence & GDDR6X VRAM I/O**: RISC-V atomics (`LR/SC`, `AMO*`) map to L2-coherent GPU atomics, `SBI_EXT_RFENCE` performs $O(1)$ epoch-based TLB shootdowns across 4,096 cores, and `VirtIO-Blk` / `SimpleDRM` operate directly on GPU VRAM.

For the memory map, all four explored execution engines (`--arch=A|B|C|D`), and source layout, see [docs/architecture.md](docs/architecture.md).

---

## Booting Linux 6.12.6 & Ubuntu 24.04.3

```bash
# Build images/Image (NR_CPUS=4096) and images/ubuntu-riscv64.img
bash scripts/build_kernel.sh
bash scripts/build_ubuntu.sh

# Launch a 4-core (or GPUVM_CPUS=1024 / 2048) Ubuntu desktop streamed over HTTP/WebSocket
GPUVM_CPUS=4 GPUVM_PORT=8080 ./scripts/start_remote_desktop.sh
```

```text
[    0.358260] smp: Bringing up secondary CPUs ...
[    2.207781] smp: Brought up 1 node, 1024 CPUs
[    2.592585] VFS: Mounted root (ext4 filesystem) on device 254:0.
[    2.596299] Run /sbin/gpuvm-init as init process
================================================================
  Ubuntu 24.04.3 LTS (riscv64) booted on gpuvm CUDA GPU VM!
  Kernel  : Linux 6.12.6 riscv64
  CPUs    : 1024 virtual RV64GC cores online (0-1023)
================================================================
```

Kernel patches for parallel many-core bringup and rootfs customization details are documented in [docs/linux-desktop.md](docs/linux-desktop.md).

---

## Current Limitations

- **Experimental research VM**: Built to explore GPU-hosted system virtualization, not as a hardened or production-ready hypervisor.
- **Single-thread cold-code latency**: Unlike out-of-order CPUs with large branch predictors and low-latency L1 caches, a single GPU warp has high memory latency and executes cold one-shot code (such as `ld.so` relocating 150+ MiB of shared libraries) at ~2–15 MIPS before hot paths reach native SASS.
- **Many-core SMP boot time**: While 4-core Ubuntu boots to a live X11 desktop in ~49 s, bringing up 1,024 or 2,048 Linux SMP cores on a single 82-SM GPU still takes ~4.5 min and ~11 min respectively due to per-CPU kernel thread creation and hotplug callbacks.
- **Software-rendered guest graphics**: X.Org renders into a linear VRAM `SimpleDRM` framebuffer without guest 3D/Vulkan acceleration (host H.264 encoding runs on NVENC/CUDA outside the guest).
- **NVIDIA CUDA-only**: Requires an NVIDIA GPU with independent thread scheduling and PTX `brx.idx` support (`sm_80`+ recommended; tested on `sm_86`).

---

## Roadmap

- [ ] **Faster cold-code execution**. Virtual-PC / position-independent JIT caching across ASLR processes and GPU-parallel binary translation
- [ ] **Sub-minute 2,048/4,096-core Linux boot**. Parallelized per-CPU kernel thread/hotplug initialization and hierarchical wakeups
- [ ] **Paravirtualized GPU acceleration**. VirtIO-GPU / Venus forwarding so guest 3D and compute workloads can dispatch directly to the host GPU
- [ ] **Broader RISC-V ISA extensions**. Bit-manipulation (`Zba`/`Zbb`/`Zbs`), supervisor timer/interrupt extensions (`Sscofpmf`, `AIA`), and hypervisor (`H`) support
- [ ] **Multi-GPU scaling**. Partitioning virtual cores and shared physical address spaces across NVLink / PCIe peer GPUs
- [ ] **Wider GPU architecture support**. Tuning for Hopper/Blackwell (`sm_90`/`sm_100`) and exploring AMD ROCm/HIP portability

---

## Documentation

- [docs/architecture.md](docs/architecture.md) — ISA rationale, physical memory map, `--arch=A|B|C|D` engines, Apex-PTX JIT & Megakernel, and source layout
- [docs/benchmarks.md](docs/benchmarks.md) — Microbenchmarks, many-core scaling (`1–4,096` vCPUs), and Linux/Ubuntu cold-boot measurements
- [docs/linux-desktop.md](docs/linux-desktop.md) — Building and booting many-core Linux 6.12.6 and the Ubuntu 24.04.3 X11 desktop
- [docs/remote-desktop.md](docs/remote-desktop.md) — H.264 WebCodecs/MSE browser desktop, VNC, VRAM snapshots, and CLI reference

## License

[MIT](LICENSE)
