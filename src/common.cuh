#pragma once

#include <cuda_runtime.h>
#include <stdint.h>
#include <stddef.h>

namespace gpuvm {

// ============================================================================
// Platform Constants & Physical Memory Map (gpuvm-virt)
// ============================================================================
static constexpr uint32_t MAX_CPUS          = 4096;
static constexpr uint32_t PLIC_NUM_IRQS     = 64;
static constexpr uint32_t NUM_VIRTIO_DEVS   = 5;

// Physical addresses (matching QEMU virt conventions for upstream Linux drivers)
static constexpr uint64_t PHYS_TEST_BASE    = 0x00100000ULL; // SiFive test finisher (4 KB)
static constexpr uint64_t PHYS_RTC_BASE     = 0x00101000ULL; // Goldfish RTC (4 KB)
static constexpr uint64_t PHYS_CLINT_BASE   = 0x02000000ULL; // CLINT (64 KB)
static constexpr uint64_t PHYS_CLINT_SIZE   = 0x00010000ULL;
static constexpr uint64_t PHYS_PLIC_BASE    = 0x0C000000ULL; // SiFive PLIC (64 MB)
static constexpr uint64_t PHYS_PLIC_SIZE    = 0x04000000ULL;
static constexpr uint64_t PHYS_UART_BASE    = 0x10000000ULL; // NS16550A UART (4 KB)
static constexpr uint64_t PHYS_VIRTIO_BASE  = 0x10001000ULL; // 5 x 4 KB VirtIO-MMIO v2
static constexpr uint64_t PHYS_VIRTIO_STRIDE= 0x00001000ULL;
static constexpr uint64_t PHYS_FB_BASE      = 0x50000000ULL; // SimpleFB linear framebuffer (16 MB)
static constexpr uint64_t PHYS_FB_MAX_SIZE  = 0x01000000ULL;
static constexpr uint64_t PHYS_RAM_BASE     = 0x80000000ULL; // Guest main RAM in VRAM

// PLIC IRQ assignments
static constexpr uint32_t IRQ_VIRTIO_BLK0   = 1;
static constexpr uint32_t IRQ_VIRTIO_BLK1   = 2;
static constexpr uint32_t IRQ_VIRTIO_KBD    = 3;
static constexpr uint32_t IRQ_VIRTIO_TABLET = 4;
static constexpr uint32_t IRQ_VIRTIO_NET    = 5;
static constexpr uint32_t IRQ_UART          = 10;

// Timer frequency advertised in DTB (10 MHz, backed by hardware %globaltimer / 100)
static constexpr uint64_t TIMEBASE_HZ       = 10000000ULL;

// Privilege modes
static constexpr uint32_t PRIV_U = 0;
static constexpr uint32_t PRIV_S = 1;
static constexpr uint32_t PRIV_M = 3;

// Hart execution states
static constexpr uint32_t HART_STOPPED = 0;
static constexpr uint32_t HART_RUNNING = 1;
static constexpr uint32_t HART_WFI     = 2;
static constexpr uint32_t HART_HALTED  = 3;

// Interrupt bits (mip / sip / mie / sie)
static constexpr uint64_t IRQ_BIT_SSIP = (1ULL << 1);
static constexpr uint64_t IRQ_BIT_MSIP = (1ULL << 3);
static constexpr uint64_t IRQ_BIT_STIP = (1ULL << 5);
static constexpr uint64_t IRQ_BIT_MTIP = (1ULL << 7);
static constexpr uint64_t IRQ_BIT_SEIP = (1ULL << 9);
static constexpr uint64_t IRQ_BIT_MEIP = (1ULL << 11);

// Exception cause codes (scause / mcause)
static constexpr uint64_t CAUSE_INST_MISALIGNED    = 0;
static constexpr uint64_t CAUSE_INST_ACCESS        = 1;
static constexpr uint64_t CAUSE_ILLEGAL_INST       = 2;
static constexpr uint64_t CAUSE_BREAKPOINT         = 3;
static constexpr uint64_t CAUSE_LOAD_MISALIGNED    = 4;
static constexpr uint64_t CAUSE_LOAD_ACCESS        = 5;
static constexpr uint64_t CAUSE_STORE_MISALIGNED   = 6;
static constexpr uint64_t CAUSE_STORE_ACCESS       = 7;
static constexpr uint64_t CAUSE_ECALL_U            = 8;
static constexpr uint64_t CAUSE_ECALL_S            = 9;
static constexpr uint64_t CAUSE_ECALL_M            = 11;
static constexpr uint64_t CAUSE_INST_PAGE_FAULT    = 12;
static constexpr uint64_t CAUSE_LOAD_PAGE_FAULT    = 13;
static constexpr uint64_t CAUSE_STORE_PAGE_FAULT   = 15;
static constexpr uint64_t CAUSE_INTERRUPT_BIT      = (1ULL << 63);

// sstatus / mstatus bit masks
static constexpr uint64_t MSTATUS_SIE  = (1ULL << 1);
static constexpr uint64_t MSTATUS_MIE  = (1ULL << 3);
static constexpr uint64_t MSTATUS_SPIE = (1ULL << 5);
static constexpr uint64_t MSTATUS_MPIE = (1ULL << 7);
static constexpr uint64_t MSTATUS_SPP  = (1ULL << 8);
static constexpr uint64_t MSTATUS_VS_SHIFT  = 9;
static constexpr uint64_t MSTATUS_VS_MASK   = (3ULL << 9);
static constexpr uint64_t MSTATUS_MPP_SHIFT = 11;
static constexpr uint64_t MSTATUS_MPP_MASK  = (3ULL << 11);
static constexpr uint64_t MSTATUS_FS_SHIFT  = 13;
static constexpr uint64_t MSTATUS_FS_MASK   = (3ULL << 13);
static constexpr uint64_t MSTATUS_SUM  = (1ULL << 18);
static constexpr uint64_t MSTATUS_MXR  = (1ULL << 19);
static constexpr uint64_t MSTATUS_UXL_64 = (2ULL << 32);
static constexpr uint64_t MSTATUS_SXL_64 = (2ULL << 34);
static constexpr uint64_t MSTATUS_SD   = (1ULL << 63);

static constexpr uint64_t SSTATUS_WRITE_MASK =
    MSTATUS_SIE | MSTATUS_SPIE | MSTATUS_SPP | MSTATUS_VS_MASK | MSTATUS_FS_MASK | MSTATUS_SUM | MSTATUS_MXR;

// RVV 1.0 architectural parameters (32 hardware warp lanes x 32 bits/lane = 1024 bits!)
static constexpr uint32_t RVV_VLEN  = 1024u;
static constexpr uint32_t RVV_VLENB = 128u;
static constexpr uint32_t RVV_ELEN  = 64u;

// Software TLB dimensions (per-vCPU split I/R/W direct-mapped cache)
static constexpr uint32_t SW_TLB_BITS = 8; // 256 entries each
static constexpr uint32_t SW_TLB_SIZE = (1u << SW_TLB_BITS);
static constexpr uint32_t SW_TLB_MASK = SW_TLB_SIZE - 1;

// Arch C Tier-1 Pre-Decoded Micro-Op Cache size (direct-mapped by phys_pc >> 1)
static constexpr uint32_t UOP_CACHE_BITS = 20; // 1M entries (~16 MB VRAM)
static constexpr uint32_t UOP_CACHE_SIZE = (1u << UOP_CACHE_BITS);
static constexpr uint32_t UOP_CACHE_MASK = UOP_CACHE_SIZE - 1;

// Arch D JIT Hash Table & Profiler dimensions (1M slots = 4x fewer kernel/userspace collisions!)
static constexpr uint32_t JIT_HASH_BITS  = 20; // 1,048,576 slots
static constexpr uint32_t JIT_HASH_SIZE  = (1u << JIT_HASH_BITS);
static constexpr uint32_t JIT_HASH_MASK  = JIT_HASH_SIZE - 1;
static constexpr uint32_t JIT_MAX_BLOCKS = 4096;
static constexpr uint32_t HOT_QUEUE_SIZE = 4096;

// ============================================================================
// System-Scope Memory Access Primitives (PCIe / Host-Mapped UVA Coherence)
// ============================================================================
#ifdef __CUDACC__
__device__ __forceinline__ uint32_t sys_load32(const volatile uint32_t* p) {
    uint32_t v;
    asm volatile("ld.global.cv.u32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
    return v;
}
__device__ __forceinline__ uint64_t sys_load64(const volatile uint64_t* p) {
    uint64_t v;
    asm volatile("ld.global.cv.u64 %0, [%1];" : "=l"(v) : "l"(p) : "memory");
    return v;
}
__device__ __forceinline__ void sys_store32(volatile uint32_t* p, uint32_t v) {
    asm volatile("st.global.wt.u32 [%0], %1;" :: "l"(p), "r"(v) : "memory");
}
__device__ __forceinline__ void sys_store64(volatile uint64_t* p, uint64_t v) {
    asm volatile("st.global.wt.u64 [%0], %1;" :: "l"(p), "l"(v) : "memory");
}
__device__ __forceinline__ uint32_t sys_atomic_or32(uint32_t* p, uint32_t v) {
    uint32_t old;
    asm volatile("atom.sys.global.or.b32 %0, [%1], %2;" : "=r"(old) : "l"(p), "r"(v) : "memory");
    return old;
}
__device__ __forceinline__ uint32_t sys_atomic_and32(uint32_t* p, uint32_t v) {
    uint32_t old;
    asm volatile("atom.sys.global.and.b32 %0, [%1], %2;" : "=r"(old) : "l"(p), "r"(v) : "memory");
    return old;
}
__device__ __forceinline__ uint32_t sys_atomic_exch32(uint32_t* p, uint32_t v) {
    uint32_t old;
    asm volatile("atom.sys.global.exch.b32 %0, [%1], %2;" : "=r"(old) : "l"(p), "r"(v) : "memory");
    return old;
}
__device__ __forceinline__ uint32_t sys_atomic_add32(uint32_t* p, uint32_t v) {
    uint32_t old;
    asm volatile("atom.sys.global.add.u32 %0, [%1], %2;" : "=r"(old) : "l"(p), "r"(v) : "memory");
    return old;
}
__device__ __forceinline__ uint64_t gpu_globaltimer_ns() {
    uint64_t ns;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(ns));
    return ns;
}
#endif

// ============================================================================
// VirtIO-MMIO v2 Device Register Bank & Split Virtqueue POD Structs
// ============================================================================
static constexpr uint32_t VIRTIO_MAX_QUEUES = 4;

static constexpr uint16_t VRING_DESC_F_NEXT  = 1;
static constexpr uint16_t VRING_DESC_F_WRITE = 2;

static constexpr uint32_t VIRTIO_BLK_T_IN     = 0;
static constexpr uint32_t VIRTIO_BLK_T_OUT    = 1;
static constexpr uint32_t VIRTIO_BLK_T_FLUSH  = 4;
static constexpr uint32_t VIRTIO_BLK_T_GET_ID = 8;

struct VirtqDesc {
    uint64_t addr;
    uint32_t len;
    uint16_t flags;
    uint16_t next;
};
static_assert(sizeof(VirtqDesc) == 16, "VirtqDesc must be 16 bytes");

struct VirtqUsedElem {
    uint32_t id;
    uint32_t len;
};
static_assert(sizeof(VirtqUsedElem) == 8, "VirtqUsedElem must be 8 bytes");

struct VirtioBlkReqHdr {
    uint32_t type;
    uint32_t reserved;
    uint64_t sector;
};
static_assert(sizeof(VirtioBlkReqHdr) == 16, "VirtioBlkReqHdr must be 16 bytes");

struct VirtioInputEvent {
    uint16_t type;
    uint16_t code;
    uint32_t value;
};
static_assert(sizeof(VirtioInputEvent) == 8, "VirtioInputEvent must be 8 bytes");

struct VirtioQueueRegs {
    uint32_t num_max;
    uint32_t num;
    uint32_t ready;
    uint32_t _pad;
    uint64_t desc_addr;
    uint64_t avail_addr;
    uint64_t used_addr;
};

struct VirtioMmioDev {
    uint32_t present;        // 1 if active device
    uint32_t device_id;      // 2=blk, 1=net, 18=input
    uint32_t vendor_id;      // 0x554d4551 ('QEMU')
    uint32_t irq_num;
    uint64_t host_features;
    uint64_t guest_features;
    uint32_t host_feat_sel;
    uint32_t guest_feat_sel;
    uint32_t queue_sel;
    uint32_t status;
    uint32_t interrupt_status;
    uint32_t config_gen;
    uint32_t num_queues;
    uint32_t input_select;   // for virtio-input config queries
    uint32_t input_subsel;
    uint32_t input_kind;     // 0=none, 1=keyboard, 2=tablet
    VirtioQueueRegs q[VIRTIO_MAX_QUEUES];
    uint8_t  config[256];    // Device-specific config space (0x100..0x1FF)
};

// ============================================================================
// Zero-Copy Pinned Host-GPU Bridge (cudaHostAllocMapped)
// ============================================================================
static constexpr uint32_t UART_TX_SIZE = 65536;
static constexpr uint32_t UART_RX_SIZE = 4096;

struct alignas(128) HostBridge {
    // Control flags
    volatile uint32_t force_exit;      // Host sets to end current GPU slice cleanly
    volatile uint32_t shutdown_flag;   // GPU sets: 1=poweroff, 2=reboot, 3=halt/panic
    volatile uint32_t shutdown_code;
    volatile uint32_t active_harts;    // Snapshot of running harts
    volatile uint32_t wfi_harts;       // Snapshot of WFI harts
    volatile uint32_t gpu_jit_epoch;   // Pinned mirror of vm->jit_epoch
    volatile uint32_t fb_need_bridge;  // Set by V2 fallback when any hart needs slow_bridge
    volatile uint32_t jit_swap_ready;  // Set by host when pending JIT cubin is ready to swap

    // UART NS16550A rings (TX: GPU->Host, RX: Host->GPU)
    volatile uint32_t uart_tx_head;    // Host consumer
    volatile uint32_t uart_tx_tail;    // GPU producer
    volatile uint32_t uart_rx_head;    // GPU consumer
    volatile uint32_t uart_rx_tail;    // Host producer
    volatile uint32_t uart_ier;
    volatile uint32_t uart_lcr;
    volatile uint32_t uart_mcr;
    volatile uint32_t uart_scr;
    volatile uint32_t uart_dll;
    volatile uint32_t uart_dlm;
    volatile uint32_t uart_tx_lock;    // Spinlock for multi-hart UART writes
    volatile uint32_t uart_rx_lock;
    uint8_t  uart_tx_buf[UART_TX_SIZE];
    uint8_t  uart_rx_buf[UART_RX_SIZE];

    // Goldfish RTC
    uint64_t rtc_boot_unix_ns;
    volatile uint32_t rtc_time_high_latch;
    volatile uint32_t rtc_irq_enabled;

    // Async Host -> GPU PLIC IRQ injection (single-writer monotonic counters: 100% race-free even when HostNativeAtomics=0!)
    uint32_t host_irq_raise[2];        // Legacy (unused)
    uint32_t host_irq_level[2];        // Legacy (unused)
    uint32_t host_irq_seq[PLIC_NUM_IRQS]; // ONLY Host increments; GPU compares against vm->seen_irq_seq

    // GPU -> Host VirtIO doorbells & reset flags (single-writer monotonic counters!)
    uint32_t virtio_doorbell;          // Legacy (unused)
    uint32_t virtio_reset_mask;        // Legacy (unused)
    uint32_t virtio_doorbell_seq[NUM_VIRTIO_DEVS]; // ONLY GPU increments
    uint32_t virtio_reset_seq[NUM_VIRTIO_DEVS];    // ONLY GPU increments
    uint32_t virtio_irq_raise_seq[NUM_VIRTIO_DEVS];// ONLY Host increments
    uint32_t virtio_irq_ack_seq[NUM_VIRTIO_DEVS];  // ONLY GPU writes
    uint32_t blk_dirty_seq[2];                     // ONLY GPU writes (VRAM-Blk async writeback trigger)
    uint32_t blk_flush_seq[2];                     // ONLY GPU writes (VRAM-Blk VIRTIO_BLK_T_FLUSH trigger)
    uint32_t blk_cow_bounce_seq[2];                // ONLY GPU increments when CoW pool overflows -> Host bounce
    uint32_t blk_cow_bounce_avail[2];              // ONLY GPU stores avail_idx where Host should resume
    VirtioMmioDev virtio[NUM_VIRTIO_DEVS];

    // Display framebuffer dirty flag
    volatile uint32_t fb_dirty;
    uint32_t fb_width;
    uint32_t fb_height;

    // Arch D Hot-Block Profiler Queue (GPU -> Host Async PTX JIT)
    uint32_t hot_queue_head;           // Host consumer
    uint32_t hot_queue_tail;           // GPU producer
    uint64_t hot_queue_pcs[HOT_QUEUE_SIZE];
};

// ============================================================================
// Per-vCPU Architectural State (Lives in VRAM)
// ============================================================================
struct alignas(128) CpuState {
    uint64_t x[32];        // Integer GPRs (x[0] == 0)
    uint64_t f[32];        // FP64 / NaN-boxed FP32 registers
    uint64_t pc;
    uint32_t priv;         // PRIV_U / PRIV_S / PRIV_M
    uint32_t state;        // HART_STOPPED / HART_RUNNING / HART_WFI / HART_HALTED
    uint32_t hart_id;
    uint32_t fcsr;         // fflags[4:0] | (frm[2:0] << 5)

    // Supervisor CSRs
    uint64_t sstatus;
    uint64_t sie;
    uint64_t stvec;
    uint64_t scounteren;
    uint64_t senvcfg;
    uint64_t sscratch;
    uint64_t sepc;
    uint64_t scause;
    uint64_t stval;
    uint64_t satp;
    uint64_t stimecmp;

    // Machine CSRs (full spec support for bare-metal / M-mode tests)
    uint64_t mstatus;
    uint64_t misa;
    uint64_t medeleg;
    uint64_t mideleg;
    uint64_t mie;
    uint64_t mtvec;
    uint64_t mcounteren;
    uint64_t mscratch;
    uint64_t mepc;
    uint64_t mcause;
    uint64_t mtval;
    uint64_t mip;
    uint64_t menvcfg;

    // Interrupts & TLB coherence
    uint32_t pending_sip;   // Atomic SSIP / STIP / SEIP software bits
    uint32_t tlb_gen;       // Local TLB generation (compared with VmState::tlb_epoch)

    // LR/SC reservation (verified via hardware atomicCAS!)
    uint64_t lr_addr;
    uint64_t lr_val;
    uint32_t lr_size;       // 0=none, 4=word, 8=dword
    uint32_t fb_need_bridge;// Set by V2 fallback when this hart needs 1 slow_bridge step

    // Performance counters
    uint64_t instret;
    uint64_t cycles;
    uint64_t traps;
    uint64_t tlb_hits;
    uint64_t tlb_misses;
    uint64_t jit_insts;

    // RVV 1.0 Vector Extension State (VLEN = 1024 bits = 128 bytes/reg, ELEN = 64)
    alignas(16) uint64_t vtype;
    uint64_t vl;
    uint64_t vstart;
    uint64_t vcsr;                 // bit 0 = vxsat, bits [2:1] = vxrm
    alignas(16) uint8_t  vreg[32][128];
};

// ============================================================================
// Per-vCPU Split Software TLB (I / R / W — RAM-Only Fast Paths!)
// ============================================================================
// Tag encoding:
//   bits [39:0]  = vpn (va >> 12, sign-extended bits masked to 40 bits)
//   bits [41:40] = priv (0=U, 1=S, 3=M)
//   bit  [42]    = sum (sstatus.SUM)
//   bit  [43]    = mxr (sstatus.MXR)
//   bits [59:44] = satp_asid (16 bits)
//   bit  [60]    = satp_mode_nonzero (1 if paging on)
//   bit  [63]    = valid (1 = valid entry, 0 = empty; invalid entries have tag = 0)
struct alignas(128) CpuTlb {
    uint64_t itag[SW_TLB_SIZE];
    uint64_t ipa[SW_TLB_SIZE];   // Offset from PHYS_RAM_BASE (page-aligned)
    uint64_t rtag[SW_TLB_SIZE];
    uint64_t rpa[SW_TLB_SIZE];   // Offset from PHYS_RAM_BASE
    uint64_t wtag[SW_TLB_SIZE];
    uint64_t wpa[SW_TLB_SIZE];   // Offset from PHYS_RAM_BASE
};

// ============================================================================
// Arch C: Tier-1 GPU Pre-Decoded Micro-Op Entry (16 bytes -> 128-bit coalesced load!)
// ============================================================================
struct alignas(16) PredecUop {
    uint64_t phys_pc_tag;  // (phys_pc | (1ULL << 63)) when valid, else 0
    uint32_t insn32;       // Expanded 32-bit RV64 instruction (RVC already expanded!)
    uint16_t flags;        // bits[1:0]=ilen(2 or 4), bit[2]=is_branch_or_jump, bits[9:3]=opcode
    uint16_t gen;          // Matches vm->jit_epoch (for fence.i / SMC coherence)
};

// ============================================================================
// Arch D: Native SASS JIT Lookup Table Entry
// ============================================================================
struct JitSlot {
    uint64_t phys_pc;      // Guest physical PC (0 = empty)
    uint32_t block_id;     // Index into compiled PTX brx.idx table (1..JIT_MAX_BLOCKS)
    uint32_t epoch;        // Matches vm->jit_epoch
};

// ============================================================================
// Main GPU-Resident VM State (Passed by pointer to all CUDA kernels)
// ============================================================================
struct alignas(128) VmState {
    uint8_t*    ram;
    uint64_t    ram_size;
    uint32_t*   fb;
    uint32_t    fb_width;
    uint32_t    fb_height;

    CpuState*   cpus;
    CpuTlb*     tlbs;
    HostBridge* bridge;

    uint32_t    num_cpus;
    uint32_t    linux_sbi_mode;   // 1 = S-mode + CUDA SBI v2.0 hypervisor
    uint32_t    tlb_epoch;        // Atomic global TLB shootdown epoch
    uint32_t    jit_epoch;        // Atomic code/fence.i epoch
    uint32_t    fb_dirty_gpu;     // VRAM-local FB dirty flag (synced to PCIe once/slice!)
    uint32_t    stop_gpu;         // VRAM-local L2-cached stop flag (avoids PCIe reads!)

    uint64_t    boot_globaltimer_ns;
    uint64_t    time_warp_ticks;  // Fast-forward ticks added when all cores sleep in WFI!
    uint32_t    time_shift;       // Shift applied to delta_ns (default 11 -> /2048, avoids timer livelock!)
    uint32_t    _pad_t0;

    // Active / WFI core bitmasks (64 bits per word, up to 4096 cores = 64 words)
    uint64_t    running_mask[MAX_CPUS / 64];

    // PLIC state (64 IRQs, up to MAX_CPUS S-mode contexts)
    uint32_t    plic_priority[PLIC_NUM_IRQS];
    uint32_t    plic_pending[2];
    uint32_t    plic_claimed[2];
    uint32_t    plic_enable[MAX_CPUS][2];
    uint32_t    plic_threshold[MAX_CPUS];

    // CLINT state
    uint32_t    clint_msip[MAX_CPUS];
    uint64_t    clint_mtimecmp[MAX_CPUS];

    // Arch C: Tier-1 GPU-resident Pre-Decoded Uop Cache & Warp-Hive schedule
    PredecUop*  uop_cache;
    uint32_t*   hive_order;       // Sorted hart IDs (by PC bucket) for SIMT compaction
    uint32_t*   hive_cluster_sz;  // Size of each hart's PC cluster
    uint32_t    hive_active_cnt;  // Number of active non-WFI harts in current slice
    uint32_t    uop_cache_mask;   // Total uop_cache entries - 1 (default UOP_CACHE_MASK)
    uint32_t    uop_part_mask;    // Per-hart partition mask for tear-free SMP uop_cache
    uint32_t    uop_part_shift;   // Per-hart partition shift (0 for 1-core, else log2(per_hart))
    uint32_t    uop_tag_shift;    // Tag shift (13 when uop_part_mask>=4095, else 12)

    // Arch D: SASS-JIT Metadata & Self-Modifying Code Bitmap
    uint32_t*   jit_page_bitmap;  // 1 bit per 4 KB RAM page containing compiled code
    uint32_t*   jit_sub_bitmap;   // 16 bits per 4 KB page (1 bit per 256 B subpage)
    JitSlot*    jit_table;        // Direct-mapped (phys_pc >> 1) & jit_hash_mask -> block_id
    uint32_t*   prof_counts;      // Hot-block counter per JIT hash slot
    uint32_t    jit_hash_mask;    // Direct-mapped jit_table & prof_counts mask (default JIT_HASH_MASK)
    uint32_t    jit_enabled;      // 1 if Arch D compiled module is active
    uint32_t    jit_hot_thresh;   // Execution threshold to submit block to async JIT
    uint32_t    jit_pub_epoch;    // Epoch for which active d_smem_ht / d_jit_table was published

    // Lightweight live trap & syscall diagnostics (snapshot-compatible!)
    uint32_t    diag_exc_cnt[16];
    uint32_t    diag_irq_cnt[16];
    uint32_t    diag_sys_cnt[512];
    uint64_t    diag_last_scause;
    uint64_t    diag_last_sepc;
    uint64_t    diag_last_stval;
    char        diag_last_path[96];

    // GPU-private monotonic sequence mirror for Host->GPU IRQs (100% race-free without PCIe atomics)
    uint32_t    seen_irq_seq[PLIC_NUM_IRQS];
    uint32_t    jit_irq_wake;     // Set by Companion Helper Warp when host_irq_seq != seen_irq_seq
    uint32_t    jit_swap_gpu;     // Set by Companion Helper Warp when HostBridge::jit_swap_ready != 0

    // Persistent VRAM L2 host_delta TLB (survives across JIT kernel launches!)
    uint64_t*   jit_tlb;          // 2 x uint64_t {tag, host_delta} per entry, per hart
    uint64_t*   jit_tlb_epoch;    // 2 x uint64_t {satp, (tep<<32)|(jep<<12)|tlb_mask} per hart
    uint32_t    jit_tlb_entries;  // Entries per hart (2048 for <=64c, 512 for >64c)
    uint32_t    jit_active_blocks;// >0 when Arch D has active compiled blocks in jit_table

    // GPU-Resident GDDR6X VRAM VirtIO-Blk Engine (Zero-PCIe QueueNotify!)
    uint8_t*        blk_vram_ptr[2];      // Preloaded disk image in VRAM (nullptr = host PCIe fallback)
    uint64_t        blk_vram_size[2];     // Logical disk size in bytes
    uint32_t        blk_readonly_gpu[2];  // 1 if read-only
    uint32_t        blk_gpu_lock[2];      // Per-device warp-safe SMP spinlock
    uint32_t        blk_last_avail[2];    // GPU-owned avail ring consumer index (uint16_t in low bits)
    uint32_t        blk_qsel[2];          // Cached QueueSel register
    uint32_t        blk_irq_num[2];       // Cached PLIC IRQ number
    uint32_t        blk_irq_raise_seq[2]; // GPU-local IRQ raise counter (zero-PCIe InterruptStatus)
    uint32_t        blk_irq_ack_seq[2];   // GPU-local IRQ ack counter (zero-PCIe InterruptACK)
    VirtioQueueRegs blk_q0[2];            // Cached q[0] descriptor/avail/used regs in VRAM
    uint32_t*       blk_dirty_gen[2];     // Per-64KiB-chunk dirty generation array in VRAM
    uint32_t        blk_dirty_chunks[2];  // Number of 64KiB chunks in blk_dirty_gen[slot]
    uint32_t        blk_dirty_seq_gpu[2]; // Monotonic GPU dirty-batch counter (mirrored to HostBridge)
    uint32_t        blk_flush_seq_gpu[2]; // Monotonic GPU flush counter (mirrored to HostBridge)
    uint64_t        blk_gpu_reads[2];     // Telemetry: read requests serviced on GPU
    uint64_t        blk_gpu_writes[2];    // Telemetry: write requests serviced on GPU
    uint64_t        blk_gpu_bytes_io[2];  // Telemetry: bytes transferred on GPU

    // Per-VM 64 KiB Copy-on-Write VRAM Block Layer (Shared Golden Base + Private CoW Pool)
    uint32_t        blk_cow_enabled[2];        // 1 if slot uses Shared Golden VRAM + CoW Pool
    const uint8_t*  blk_golden_ptr[2];         // Shared RO golden image in VRAM (owned by gpuvmd)
    uint64_t        blk_golden_size[2];        // Golden image size in bytes
    uint8_t*        blk_cow_pool[2];           // Per-VM VRAM CoW pool (blk_cow_max_slots * 65536 B)
    uint32_t*       blk_cow_map[2];            // chunk_idx -> pool_slot (0xFFFFFFFF=unmodified, 0xFFFFFFFE=host-only)
    uint32_t*       blk_cow_slot_chunk[2];     // pool_slot -> chunk_idx
    uint32_t*       blk_cow_slot_dirty_gen[2]; // pool_slot -> monotonic dirty generation
    uint32_t        blk_cow_num_chunks[2];     // logical_size / 65536
    uint32_t        blk_cow_max_slots[2];      // CoW pool capacity in 64 KiB slots
    uint32_t        blk_cow_alloc_cnt[2];      // Allocated VRAM CoW slots (0 .. max_slots)
    uint32_t        blk_cow_overflow[2];       // 1 if any chunk overflowed VRAM pool to host overlay.cow
    uint32_t        blk_cow_host_busy[2];      // 1 while host is servicing a bounced request

    uint32_t        uop_epoch;            // Atomic uop_cache generation (bumped on FENCE.I / REMOTE_FENCE_I / DMA without flushing compiled SASS!)
    uint32_t        last_active_harts;    // Active RUNNING hart count from previous slice (enables exact 0-loss JIT profiling when <=16 harts active!)

    // Elastic SM-Cluster Core Boost control & telemetry (VRAM L2-coherent, zero PCIe!)
    uint32_t        boost_stop_gpu;       // 0=active, 1=exit helper CTAs immediately
    uint32_t        boost_epoch;          // Monotonic boost generation (updated on exec_stream)
    uint64_t        boost_uops_filled;    // Telemetry: uop_cache slots pre-decoded by idle SMs
    uint64_t        boost_ptes_warmed;    // Telemetry: Sv39/Sv48 PTEs/pages pre-walked by idle SMs
    uint64_t        boost_l2_prefetches;  // Telemetry: L2 cache-line prefetches issued by idle SMs
};

// Compute tear-free per-hart uop_cache partition geometry for any (num_cpus, total_uop_entries)
inline void compute_uop_partition(uint32_t num_cpus, uint32_t total_uop_entries,
                                  uint32_t& out_cache_mask, uint32_t& out_part_mask,
                                  uint32_t& out_part_shift, uint32_t& out_tag_shift) {
    // Round total_uop_entries down to a power of 2 >= 4096
    uint32_t total = 4096u;
    while ((total << 1) <= total_uop_entries && (total << 1) != 0u) total <<= 1;
    out_cache_mask = total - 1u;

    if (num_cpus <= 1u) {
        out_part_mask  = total - 1u;
        out_part_shift = 0u;
    } else {
        uint32_t np2 = 1u;
        while (np2 < num_cpus && np2 < MAX_CPUS) np2 <<= 1;
        uint32_t per_hart = total / np2;
        if (per_hart < 1u) per_hart = 1u;
        // Clamp per_hart to a power of 2
        uint32_t p2 = 1u;
        while ((p2 << 1) <= per_hart) p2 <<= 1;
        out_part_mask = p2 - 1u;
        uint32_t sh = 0u;
        for (uint32_t v = p2; v > 1u; v >>= 1) sh++;
        out_part_shift = sh;
    }
    // Bit 12 of i_roff is in index iff out_part_mask >= 4095 (per_hart >= 4096).
    out_tag_shift = (out_part_mask >= 4095u) ? 13u : 12u;
}

// ============================================================================
// Helper: Current guest time (10 MHz) from GPU hardware %globaltimer
// ============================================================================
#ifdef __CUDACC__
__device__ __forceinline__ uint64_t vm_get_time(const VmState* vm) {
    uint64_t now_ns = gpu_globaltimer_ns();
    uint64_t delta = (now_ns >= vm->boot_globaltimer_ns) ? (now_ns - vm->boot_globaltimer_ns) : 0ULL;
    // 1-cycle bit-shift scaled virtual timebase + WFI fast-forward warp!
    // Default time_shift=11 (/2048 -> ~20x dilation at 10MHz) prevents HZ=100 timer livelock on GPU!
    return (delta >> vm->time_shift) + vm->time_warp_ticks;
}

// Mark a 4KB guest RAM page as containing JIT-compiled code (host sets) or invalidate on write
__device__ __forceinline__ bool vm_page_has_jit(const VmState* vm, uint64_t ram_off) {
    if (!vm->jit_page_bitmap || ram_off >= vm->ram_size) return false;
    uint64_t pfn = ram_off >> 12;
    uint32_t word = vm->jit_page_bitmap[pfn >> 5];
    return (word & (1u << (pfn & 31))) != 0;
}

__device__ __forceinline__ void vm_smc_notify_write(VmState* vm, uint64_t ram_off) {
    if (vm_page_has_jit(vm, ram_off)) {
        if (vm->jit_sub_bitmap) {
            uint64_t pfn = ram_off >> 12;
            uint32_t sub = (uint32_t)((ram_off >> 8) & 15u);
            uint32_t word = vm->jit_sub_bitmap[pfn >> 1];
            uint32_t mask = (word >> ((pfn & 1u) * 16u)) & 0xFFFFu;
            if ((mask & (1u << sub)) == 0u) return; // Data subpage on shared 4KB code/data page
        }
        uint64_t pfn = ram_off >> 12;
        atomicAnd(&vm->jit_page_bitmap[pfn >> 5], ~(1u << (pfn & 31)));
        uint32_t njep = atomicAdd(&vm->jit_epoch, 1u) + 1u;
        atomicAdd(&vm->tlb_epoch, 1u);
        if (vm->bridge) sys_store32((volatile uint32_t*)&vm->bridge->gpu_jit_epoch, njep);
    }
}
#endif

} // namespace gpuvm
