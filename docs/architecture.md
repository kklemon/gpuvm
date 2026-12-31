# Architecture

`gpuvm` emulates a 1 to 4,096-core 64-bit RISC-V (`RV64GCV` + `Sv39`/`Sv48` + `Sstc`) machine directly inside NVIDIA GPU VRAM, pairing a **Persistent Full-System GPU Megakernel** with an **asynchronous `RV64 -> PTX -> SASS` dynamic binary translator** (`src/apex_*.hpp`, `src/jit_rv64_ptx.hpp`).

---

## 1. Why RISC-V (`RV64GCV`) for a GPU Virtual Machine?

Emulating thousands of OS-capable cores on a SIMT GPU favors an ISA with minimal decode state, zero implicit condition flags, and scalable interrupt/timer primitives:

| Dimension | `x86-64` | `AArch64` | **`RV64GCV` + `Sstc`** |
|---|---|---|---|
| **Encoding** | Variable 1–15 B, prefixes, ModRM/SIB | Fixed 32-bit, ~500 core ops | **32-bit + 16-bit RVC** (~130 core ops, fixed register bitfields) |
| **Condition Flags** | Implicit `RFLAGS` on nearly every ALU op | Explicit `NZCV` flags | **None.** Direct GPR compare-and-branch (`beq`, `blt`) |
| **Register File** | 16 GPRs + XMM/YMM + segments/MSRs | 31 GPRs + 32×128b V-regs | **32 GPRs + 32 FPRs + 32 V-regs** (1:1 match with a 32-lane CUDA warp) |
| **MMU** | 4/5-level paging + segmentation | Dual TTBR0/1 + MAIR/TCR | **`Sv39` / `Sv48`** via a single `satp` CSR |
| **1,000+ Core SMP** | x2APIC + IOAPIC + ACPI MADT | GICv3 redistributors + ITS | **SBI v2.0 (`HSM`, `IPI`, `RFENCE`) + `Sstc` (`stimecmp`) + SiFive PLIC** |

---

## 2. Physical Memory Map (`gpuvm-virt`)

At startup, `src/dtb_gen.hpp` generates a Flattened Device Tree (FDT) for `1..4,096` harts (including a 64-byte `/dev/urandom` `rng-seed` for instant kernel CRNG initialization):

| Physical Range | Size | Device / DT Compatible | IRQ | Notes |
|---|---:|---|---:|---|
| `0x0010_0000` | 4 KB | `sifive,test1` | — | System poweroff (`0x5555`) / reboot (`0x7777`) |
| `0x0010_1000` | 4 KB | `google,goldfish-rtc` | — | Wall-clock Unix ns RTC (handled inline on GPU) |
| `0x0200_0000` | 64 KB | `riscv,clint0` | — | `msip`, `mtimecmp`, `mtime` (`%globaltimer`-backed) |
| `0x0C00_0000` | 64 MB | `sifive,plic-1.0.0` | — | External interrupt controller (64 IRQ sources) |
| `0x1000_0000` | 4 KB | `ns16550a` | 10 | Console UART (inline GPU TX/LSR + pinned UVA RX/TX rings) |
| `0x1000_1000` | 4 KB | `virtio,mmio` (`blk0`) | 1 | Root disk (`/dev/vda`), GDDR6X VRAM-preloaded + zero-PCIe queue |
| `0x1000_2000` | 4 KB | `virtio,mmio` (`blk1`) | 2 | Optional secondary disk (`/dev/vdb`) |
| `0x1000_3000` | 4 KB | `virtio,mmio` (`input0`) | 3 | `evdev` keyboard (`/dev/input/event0`) |
| `0x1000_4000` | 4 KB | `virtio,mmio` (`input1`) | 4 | `evdev` absolute tablet/mouse (`/dev/input/event1`) |
| `0x1000_5000` | 4 KB | `virtio,mmio` (`net0`) | 5 | Network interface (`eth0`, user-mode NAT/ping bridge) |
| `0x5000_0000` | 16 MB | `simple-framebuffer` | — | Linear `x8r8g8b8` framebuffer in VRAM (Direct-VRAM TLB path) |
| `0x8000_0000` | 2–12 GB | Guest Physical RAM | — | Kernel @ `0x8020_0000`, optional initrd + FDT near top of RAM |

---

## 3. Execution Engines (`--arch=A|B|C|D`)

Like `gpucc`, `gpuvm` retains four GPU execution engines to benchmark architectural trade-offs:

| Arch | Core Mapping | Summary |
|---|---|---|
| **A** (`--arch=A`) | 1 vCPU per CUDA thread | Baseline SIMT interpreter; suffers up to 32× warp serialization and uncoalesced fetches on divergent OS code. |
| **B** (`--arch=B`) | 1 vCPU per CUDA warp | Uses all 32 warp lanes for a **register-resident 32-entry CAM I/D-TLB** (`__ballot_sync`) and a **128-byte coalesced parallel pre-decode L0 I-cache**. |
| **C** (`--arch=C`) | Dynamic PC-sorted SIMT | Clusters active vCPUs by `(asid, pc >> 5)` into homogeneous SIMT warps backed by a VRAM pre-decoded micro-op cache. |
| **D** (default) | **Adaptive MIMD-1 &leftrightarrow; SIMT-32 + Native SASS JIT** | **Default.** Combines the Apex-PTX optimizing JIT, 508-shard incremental macro-cache, persistent GPU megakernel, Warp-Turbo, RVV 1.0, and idle-SM elastic boost. |

---

## 4. Architecture D Pipeline

1. **Non-Overlapping CFG Discovery (`src/apex_cfg.hpp`)**: Hot physical PCs streamed from GPU profiling counters are split at sorted block leaders, merged across single-entry chains, and compacted (`compact_cfg_fallthroughs`) without superblock duplication.
2. **Optimizing Flat & Outlined PTX Emission (`src/apex_r3_opt.hpp`, `src/apex_ptx_emitter.hpp`, `src/apex_loop_opt.hpp`, `src/apex_narrow_ssa.hpp`)**:
   - SSA micro-IR with constant folding, GVN/CSE, intra-block store-to-load forwarding, 32-bit narrow shadow promotion, `KnownBits`-proven `v2.f32`/`v2.u64` vector load coalescing, and Ampere `sm_86` software OoO list scheduling.
   - Speculative `ecall -> stvec -> sret` trap-trace fusion and CFG-isomorphic structural outlining via `.const c_ptbl[]`.
   - Tight loop algebraic induction bursting and call-depth-0 sub-warp dual-path branch speculation (`src/apex_subwarp_spec.hpp`).
3. **508-Shard Incremental Macro-Cache & Background `nvlink` (`src/apex_macro_shard.hpp`, `src/jit_rv64_ptx.hpp`, `src/apex_jit_cache.hpp`)**:
   - Large OS/desktop working sets (`60,000+` blocks) compile incrementally across up to **508 relocatable macro-shards** with liveness-pruned 128-bit SMEM register transfers and zero FIFO eviction thrashing.
   - Relocatable CUBINs are linked off-thread via `nvlink` (zero `CUcontext` lock stall) and persisted across runs in a two-tier SHA-256 cache (`/dev/shm` L1 + `/var/tmp` L2).
   - Multi-warp sleeping/stopped CTAs exit via Warp-0 `vote.sync.any.pred` before initializing the 56 KB shared-memory TLB/hash tables.
4. **Warp-Cooperative Accelerators (`src/apex_warp_turbo.hpp`, `src/apex_rvv.hpp`, `src/apex_warp_dtlb.hpp`, `src/apex_elastic_boost.hpp`)**:
   - In MIMD-1 mode, parked lanes `1..31` wake at `bar.warp.sync` to execute recognized `memset`/`clear_page`/`memcpy`/`copy_page`/`memcmp`/`strcmp`/`strlen` loops at 512 B/iter (`Warp-Turbo`), hardware-parallel `RVV 1.0` (`VLEN=1024`) vector instructions, and a 32-lane warp-shuffle victim D-TLB.
   - On low-core-count workloads (`<= 48` vCPUs), idle SMs run an ahead-of-time read-only `uop_cache` pre-decoder and L2 page-table pre-warmer on a separate non-blocking stream.
5. **Persistent GPU Megakernel (`src/apex_megakernel.hpp`)**:
   - Linked directly into every JIT module as `__apex_megakernel_fallback` (`0` stack frame). Services cold blocks (with per-hart `uop_cache` + macro-op fusion), `Sv39`/`Sv48` PTE A/D atomic updates, page faults, interrupts, `satp`/`sfence.vma`/`wfi`/`sret`, `SBI` (`TIME`, `IPI`, `RFENCE`, `HSM`, `DBCN`), `16550A` UART, and Goldfish RTC inline on GPU, returning straight to native SASS as soon as a compiled block is reached.
6. **Coherence & Host Bridge (`src/common.cuh`, `src/rv64_mmu.cuh`, `src/virtio_host.hpp`)**:
   - Cross-SM SMP coherence uses `-dlcm=cg -dscm=cg` L2-coherent loads/stores, `O(1)` `tlb_epoch` shootdowns, and a 256-byte subpage self-modifying-code bitmap (`d_sub_bmap`).
   - Host/GPU I/O uses single-writer Lamport sequence rings over pinned UVA memory (safe even on PCIe topologies with `HostNativeAtomics=0`).

---

## 5. Source Layout

```text
src/
├── main.cu                 # CLI, ELF/Linux/Snapshot loader, I/O thread, adaptive time_shift & slice loop
├── common.cuh              # CpuState, VmState, HostBridge, physical memory map, 256B SMC helpers
├── dtb_gen.hpp             # Dynamic Flattened Device Tree generator (1..4,096 CPUs, RVV, VirtIO, SimpleDRM)
├── rv64_decode.cuh         # RV64IMAFDCV + RVC 16->32 expander
├── rv64_mmu.cuh            # Sv39/Sv48 walker, software/CAM TLBs, Direct-VRAM FB & GPU VirtIO-Blk queue
├── rv64_fp.cuh             # IEEE-754 RV64F/D with NaN-boxing, rounding modes, FMA & conversions
├── rv64_csr_sbi.cuh        # Privileged CSRs, Sstc timers, trap delegation & GPU-native SBI v2.0
├── rv64_exec.cuh           # Reference RV64GCV execution core + L2-coherent LR/SC & AMO
├── engine_arch_a.cu        # Arch A: SIMT-Naive (1 vCPU / thread)
├── engine_arch_b.cu        # Arch B: MIMD-WarpCore (32-lane register CAM TLB + Warp L0 I-Cache)
├── engine_arch_c.cu        # Arch C: Warp-Hive (PC-radix-sort compaction + pre-decoded uop cache)
├── engine_arch_d.cu        # Arch D: Tier-1 fast fallback (SMEM regfile + pure-PTX V2 interpreter)
├── jit_rv64_ptx.hpp        # Async Apex-PTX compiler thread, background nvlink, SMC & hot-swap manager
├── apex_cfg.hpp            # Non-overlapping CFG discovery, chain merging & fallthrough compaction
├── apex_ptx_emitter.hpp    # Flat raw PTX 8.0 emitter, persistent L2 TLB & CTA early-cull helpers
├── apex_r3_opt.hpp         # SSA micro-IR, software OoO scheduler, trap-trace fusion & structural outlining
├── apex_macro_shard.hpp    # 508-shard incremental macro-shard emitter & zero-stack dispatcher
├── apex_megakernel.hpp     # Precompiled relocatable __apex_megakernel_fallback device runtime
├── apex_loop_opt.hpp       # Self-loop unrolling, algebraic induction bursts & diamond-latch hoisting
├── apex_narrow_ssa.hpp     # 32-bit narrow SSA shadow register promotion
├── apex_warp_turbo.hpp     # 32-lane parked-warp bulk memory/string accelerators (Warp-Turbo 1.0/2.0)
├── apex_warp_dtlb.hpp      # 32-lane warp-register victim D-TLB & pointer-chase runahead prefetcher
├── apex_subwarp_spec.hpp   # Call-depth-0 sub-warp dual-path branch speculation
├── apex_rvv.hpp            # RVV 1.0 (VLEN=1024) reference executor & 32-lane warp-JIT vector emitter
├── apex_elastic_boost.hpp  # Idle-SM ahead-of-time uop pre-decoder & read-only page-table L2 warmer
├── apex_jit_cache.hpp      # Two-tier (/dev/shm + /var/tmp) SHA-256 persistent CUBIN cache
├── virtio_host.hpp         # VirtIO-MMIO v2 (blk, input, net) + 8-thread GDDR6X VRAM disk preloader
├── display_server.hpp      # VRAM framebuffer sync, PNG capture, RFB/VNC & HTTP/WebSocket server
├── nvenc_streamer.hpp/.cu  # Zero-copy RTX NVENC / CUDA-CSC H.264 encoder & WebCodecs/fMP4 packager
└── web_ui.hpp              # Embedded HTML5 WebCodecs/MSE remote desktop & UART console client
```
