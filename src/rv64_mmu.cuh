#pragma once

#include "common.cuh"

namespace gpuvm {

// ============================================================================
// RISC-V Sv39 / Sv48 MMU + Split Software TLB + 32-Lane Register CAM TLB
// + MMIO Fabric (PLIC, CLINT, NS16550A UART, VirtIO-MMIO v2, RTC, Test, FB)
// ============================================================================

static constexpr uint32_t ACC_FETCH = 0;
static constexpr uint32_t ACC_LOAD  = 1;
static constexpr uint32_t ACC_STORE = 2;

static constexpr uint64_t PTE_V = (1ULL << 0);
static constexpr uint64_t PTE_R = (1ULL << 1);
static constexpr uint64_t PTE_W = (1ULL << 2);
static constexpr uint64_t PTE_X = (1ULL << 3);
static constexpr uint64_t PTE_U = (1ULL << 4);
static constexpr uint64_t PTE_G = (1ULL << 5);
static constexpr uint64_t PTE_A = (1ULL << 6);
static constexpr uint64_t PTE_D = (1ULL << 7);

#ifdef __CUDACC__

// ============================================================================
// TLB Tag Builder & Flush Helpers
// ============================================================================
__device__ __forceinline__ uint64_t tlb_make_tag(const CpuState* cpu, uint64_t va) {
    uint64_t vpn = (va >> 12) & 0xFFFFFFFFFFULL; // 40 bits covers Sv48 (36b) & bare 52b
    uint64_t priv = (uint64_t)(cpu->priv & 3u);
    uint64_t sum  = (cpu->sstatus & MSTATUS_SUM) ? 1ULL : 0ULL;
    uint64_t mxr  = (cpu->sstatus & MSTATUS_MXR) ? 1ULL : 0ULL;
    uint64_t asid = (cpu->satp >> 44) & 0xFFFFULL;
    uint64_t pgon = ((cpu->satp >> 60) != 0 && cpu->priv != PRIV_M) ? 1ULL : 0ULL;
    return (1ULL << 63) | (pgon << 60) | (asid << 44) | (mxr << 43) | (sum << 42) | (priv << 40) | vpn;
}

__device__ __forceinline__ void sw_tlb_flush_all(CpuTlb* tlb) {
    for (uint32_t i = 0; i < SW_TLB_SIZE; ++i) {
        tlb->itag[i] = 0;
        tlb->rtag[i] = 0;
        tlb->wtag[i] = 0;
    }
}

__device__ __forceinline__ void sw_tlb_check_epoch(VmState* vm, CpuState* cpu, CpuTlb* tlb) {
    uint32_t global_ep = vm->tlb_epoch;
    if (cpu->tlb_gen != global_ep) {
        sw_tlb_flush_all(tlb);
        cpu->tlb_gen = global_ep;
    }
}

// ============================================================================
// Arch B Innovation: 32-Lane Fully-Associative Hardware CAM TLB in Registers!
// Every warp lane holds 1 I-TLB entry + 1 D-TLB-R entry + 1 D-TLB-W entry
// in private GPU registers (96 fully-associative TLB entries per vCPU!).
// Lookup executes across all 32 lanes simultaneously via __ballot_sync!
// ============================================================================
struct WarpCamTlb {
    uint64_t my_itag, my_ipa;
    uint64_t my_rtag, my_rpa;
    uint64_t my_wtag, my_wpa;
    uint32_t i_rr, r_rr, w_rr; // Round-robin replacement pointers (lane 0)

    __device__ __forceinline__ void init() {
        my_itag = 0; my_ipa = 0;
        my_rtag = 0; my_rpa = 0;
        my_wtag = 0; my_wpa = 0;
        i_rr = 0; r_rr = 0; w_rr = 0;
    }

    __device__ __forceinline__ void flush_all() {
        my_itag = 0;
        my_rtag = 0;
        my_wtag = 0;
    }

    // All 32 lanes call this together! Returns hit on lane 0 (and sets out_ram_off on lane 0)
    __device__ __forceinline__ bool lookup_i(uint64_t tag, uint64_t& out_ram_off) const {
        uint64_t qtag = __shfl_sync(0xFFFFFFFFu, tag, 0);
        uint32_t mask = __ballot_sync(0xFFFFFFFFu, my_itag == qtag);
        if (mask != 0) {
            int hit_lane = __ffs(mask) - 1;
            out_ram_off = __shfl_sync(0xFFFFFFFFu, my_ipa, hit_lane);
            return true;
        }
        return false;
    }

    __device__ __forceinline__ void insert_i(uint32_t lane, uint64_t tag, uint64_t ram_off) {
        uint32_t slot = __shfl_sync(0xFFFFFFFFu, i_rr, 0);
        uint64_t btag = __shfl_sync(0xFFFFFFFFu, tag, 0);
        uint64_t bpa  = __shfl_sync(0xFFFFFFFFu, ram_off, 0);
        if (lane == slot) { my_itag = btag; my_ipa = bpa; }
        if (lane == 0) i_rr = (i_rr + 1u) & 31u;
    }

    __device__ __forceinline__ bool lookup_r(uint64_t tag, uint64_t& out_ram_off) const {
        uint64_t qtag = __shfl_sync(0xFFFFFFFFu, tag, 0);
        uint32_t mask = __ballot_sync(0xFFFFFFFFu, my_rtag == qtag);
        if (mask != 0) {
            int hit_lane = __ffs(mask) - 1;
            out_ram_off = __shfl_sync(0xFFFFFFFFu, my_rpa, hit_lane);
            return true;
        }
        return false;
    }

    __device__ __forceinline__ void insert_r(uint32_t lane, uint64_t tag, uint64_t ram_off) {
        uint32_t slot = __shfl_sync(0xFFFFFFFFu, r_rr, 0);
        uint64_t btag = __shfl_sync(0xFFFFFFFFu, tag, 0);
        uint64_t bpa  = __shfl_sync(0xFFFFFFFFu, ram_off, 0);
        if (lane == slot) { my_rtag = btag; my_rpa = bpa; }
        if (lane == 0) r_rr = (r_rr + 1u) & 31u;
    }

    __device__ __forceinline__ bool lookup_w(uint64_t tag, uint64_t& out_ram_off) const {
        uint64_t qtag = __shfl_sync(0xFFFFFFFFu, tag, 0);
        uint32_t mask = __ballot_sync(0xFFFFFFFFu, my_wtag == qtag);
        if (mask != 0) {
            int hit_lane = __ffs(mask) - 1;
            out_ram_off = __shfl_sync(0xFFFFFFFFu, my_wpa, hit_lane);
            return true;
        }
        return false;
    }

    __device__ __forceinline__ void insert_w(uint32_t lane, uint64_t tag, uint64_t ram_off) {
        uint32_t slot = __shfl_sync(0xFFFFFFFFu, w_rr, 0);
        uint64_t btag = __shfl_sync(0xFFFFFFFFu, tag, 0);
        uint64_t bpa  = __shfl_sync(0xFFFFFFFFu, ram_off, 0);
        if (lane == slot) { my_wtag = btag; my_wpa = bpa; }
        if (lane == 0) w_rr = (w_rr + 1u) & 31u;
    }
};

// ============================================================================
// Full Sv39 / Sv48 Page Table Walker (with Atomic Hardware A/D Bit Updates)
// ============================================================================
static __device__ __noinline__ bool mmu_translate_slow(
    VmState* vm, CpuState* cpu, uint64_t va, uint32_t access_type,
    uint64_t& out_pa, uint64_t& out_cause)
{
    uint64_t satp = cpu->satp;
    uint32_t mode = (uint32_t)(satp >> 60);
    uint32_t eff_priv = cpu->priv;

    // Bare mode or M-mode (no MPRV paging)
    if (eff_priv == PRIV_M || mode == 0) {
        out_pa = va;
        return true;
    }

    int levels = 0;
    if (mode == 8) {
        // Sv39: bits [63:39] must equal bit 38
        int64_t sign_ext = ((int64_t)(va << 25)) >> 25;
        if ((uint64_t)sign_ext != va) {
            out_cause = (access_type == ACC_FETCH) ? CAUSE_INST_PAGE_FAULT :
                        (access_type == ACC_STORE) ? CAUSE_STORE_PAGE_FAULT : CAUSE_LOAD_PAGE_FAULT;
            return false;
        }
        levels = 3;
    } else if (mode == 9) {
        // Sv48: bits [63:48] must equal bit 47
        int64_t sign_ext = ((int64_t)(va << 16)) >> 16;
        if ((uint64_t)sign_ext != va) {
            out_cause = (access_type == ACC_FETCH) ? CAUSE_INST_PAGE_FAULT :
                        (access_type == ACC_STORE) ? CAUSE_STORE_PAGE_FAULT : CAUSE_LOAD_PAGE_FAULT;
            return false;
        }
        levels = 4;
    } else {
        out_pa = va;
        return true;
    }

    uint64_t a = (satp & 0x00000FFFFFFFFFFFULL) << 12;
    uint64_t pte = 0;
    uint64_t pte_pa = 0;
    int level = levels - 1;

    for (; level >= 0; --level) {
        uint64_t vpn_i = (va >> (12 + 9 * level)) & 0x1FFULL;
        pte_pa = a + vpn_i * 8ULL;

        if (pte_pa < PHYS_RAM_BASE || pte_pa + 8ULL > PHYS_RAM_BASE + vm->ram_size) {
            out_cause = (access_type == ACC_FETCH) ? CAUSE_INST_ACCESS :
                        (access_type == ACC_STORE) ? CAUSE_STORE_ACCESS : CAUSE_LOAD_ACCESS;
            return false;
        }

        pte = *(const volatile uint64_t*)(vm->ram + (pte_pa - PHYS_RAM_BASE));

        // Invalid or reserved R=0, W=1
        if (!(pte & PTE_V) || (!(pte & PTE_R) && (pte & PTE_W))) {
            out_cause = (access_type == ACC_FETCH) ? CAUSE_INST_PAGE_FAULT :
                        (access_type == ACC_STORE) ? CAUSE_STORE_PAGE_FAULT : CAUSE_LOAD_PAGE_FAULT;
            return false;
        }

        // Leaf PTE?
        if ((pte & PTE_R) || (pte & PTE_X)) break;

        // Non-leaf at level 0 is invalid
        if (level == 0) {
            out_cause = (access_type == ACC_FETCH) ? CAUSE_INST_PAGE_FAULT :
                        (access_type == ACC_STORE) ? CAUSE_STORE_PAGE_FAULT : CAUSE_LOAD_PAGE_FAULT;
            return false;
        }

        // Non-leaf must have D=A=U=0
        if (pte & (PTE_D | PTE_A | PTE_U)) {
            out_cause = (access_type == ACC_FETCH) ? CAUSE_INST_PAGE_FAULT :
                        (access_type == ACC_STORE) ? CAUSE_STORE_PAGE_FAULT : CAUSE_LOAD_PAGE_FAULT;
            return false;
        }
        a = ((pte >> 10) & 0x00000FFFFFFFFFFFULL) << 12;
    }

    // Privilege checks
    bool is_u = (pte & PTE_U) != 0;
    if (eff_priv == PRIV_U && !is_u) {
        out_cause = (access_type == ACC_FETCH) ? CAUSE_INST_PAGE_FAULT :
                    (access_type == ACC_STORE) ? CAUSE_STORE_PAGE_FAULT : CAUSE_LOAD_PAGE_FAULT;
        return false;
    }
    if (eff_priv == PRIV_S && is_u) {
        if (access_type == ACC_FETCH || !(cpu->sstatus & MSTATUS_SUM)) {
            out_cause = (access_type == ACC_FETCH) ? CAUSE_INST_PAGE_FAULT :
                        (access_type == ACC_STORE) ? CAUSE_STORE_PAGE_FAULT : CAUSE_LOAD_PAGE_FAULT;
            return false;
        }
    }

    // Access permission checks
    if (access_type == ACC_FETCH) {
        if (!(pte & PTE_X)) { out_cause = CAUSE_INST_PAGE_FAULT; return false; }
    } else if (access_type == ACC_LOAD) {
        bool readable = (pte & PTE_R) || ((cpu->sstatus & MSTATUS_MXR) && (pte & PTE_X));
        if (!readable) { out_cause = CAUSE_LOAD_PAGE_FAULT; return false; }
    } else { // ACC_STORE
        if (!(pte & PTE_W)) { out_cause = CAUSE_STORE_PAGE_FAULT; return false; }
    }

    // Superpage alignment check
    uint64_t ppn = (pte >> 10) & 0x00000FFFFFFFFFFFULL;
    if (level > 0) {
        uint64_t mask = (1ULL << (9 * level)) - 1ULL;
        if (ppn & mask) {
            out_cause = (access_type == ACC_FETCH) ? CAUSE_INST_PAGE_FAULT :
                        (access_type == ACC_STORE) ? CAUSE_STORE_PAGE_FAULT : CAUSE_LOAD_PAGE_FAULT;
            return false;
        }
        ppn = (ppn & ~mask) | ((va >> 12) & mask);
    }

    // Atomic hardware A/D bit update (Svadu compliant)
    uint64_t needed_ad = PTE_A | ((access_type == ACC_STORE) ? PTE_D : 0ULL);
    if ((pte & needed_ad) != needed_ad) {
        atomicOr((unsigned long long*)(vm->ram + (pte_pa - PHYS_RAM_BASE)), (unsigned long long)needed_ad);
    }

    out_pa = (ppn << 12) | (va & 0xFFFULL);
    return true;
}

// ============================================================================
// Software Split-TLB Translate + Cache Populate
// ============================================================================
__device__ __forceinline__ bool mmu_translate_sw(
    VmState* vm, CpuState* cpu, CpuTlb* tlb,
    uint64_t va, uint32_t access_type,
    uint64_t& out_pa, uint64_t& out_cause, bool& out_is_ram)
{
    uint64_t tag = tlb_make_tag(cpu, va);
    uint32_t idx = (uint32_t)((va >> 12) & SW_TLB_MASK);

    if (access_type == ACC_FETCH) {
        if (tlb->itag[idx] == tag) {
            cpu->tlb_hits++;
            out_pa = PHYS_RAM_BASE + tlb->ipa[idx] + (va & 0xFFFULL);
            out_is_ram = true;
            return true;
        }
    } else if (access_type == ACC_LOAD) {
        if (tlb->rtag[idx] == tag && tlb->rpa[idx] < vm->ram_size) {
            cpu->tlb_hits++;
            out_pa = PHYS_RAM_BASE + tlb->rpa[idx] + (va & 0xFFFULL);
            out_is_ram = true;
            return true;
        }
    } else {
        if (tlb->wtag[idx] == tag && tlb->wpa[idx] < vm->ram_size) {
            cpu->tlb_hits++;
            out_pa = PHYS_RAM_BASE + tlb->wpa[idx] + (va & 0xFFFULL);
            out_is_ram = true;
            return true;
        }
    }

    cpu->tlb_misses++;
    if (!mmu_translate_slow(vm, cpu, va, access_type, out_pa, out_cause)) return false;

    if (out_pa >= PHYS_RAM_BASE && out_pa < PHYS_RAM_BASE + vm->ram_size) {
        uint64_t ram_page_off = (out_pa - PHYS_RAM_BASE) & ~0xFFFULL;
        out_is_ram = true;
        if (access_type == ACC_FETCH) {
            tlb->itag[idx] = tag;
            tlb->ipa[idx]  = ram_page_off;
        } else if (access_type == ACC_LOAD) {
            tlb->rtag[idx] = tag;
            tlb->rpa[idx]  = ram_page_off;
        } else {
            // Only populate write fast-TLB if page doesn't hold JIT code
            if (!vm_page_has_jit(vm, ram_page_off)) {
                tlb->wtag[idx] = tag;
                tlb->wpa[idx]  = ram_page_off;
            }
        }
    } else {
        out_is_ram = false;
        // Direct-VRAM Framebuffer TLB acceleration for aligned loads/stores!
        if (access_type != ACC_FETCH && vm->fb && out_pa >= PHYS_FB_BASE) {
            uint64_t fb_bytes = (uint64_t)vm->fb_width * (uint64_t)vm->fb_height * 4ULL;
            uint64_t fb_off = out_pa - PHYS_FB_BASE;
            if (fb_off < fb_bytes) {
                uint64_t fb_delta = (uint64_t)((uintptr_t)vm->fb - (uintptr_t)vm->ram) + (fb_off & ~0xFFFULL);
                if (access_type == ACC_LOAD) {
                    tlb->rtag[idx] = tag;
                    tlb->rpa[idx]  = fb_delta;
                } else {
                    tlb->wtag[idx] = tag;
                    tlb->wpa[idx]  = fb_delta;
                    vm->fb_dirty_gpu = 1u;
                }
            }
        }
    }
    return true;
}

// ============================================================================
// PLIC IRQ Routing Helpers
// ============================================================================
__device__ __forceinline__ void plic_update_hart_seip(VmState* vm, uint32_t hart) {
    if (hart >= vm->num_cpus || hart >= 64) return;
    uint32_t pend0 = vm->plic_pending[0] & ~vm->plic_claimed[0];
    uint32_t pend1 = vm->plic_pending[1] & ~vm->plic_claimed[1];
    uint32_t en0   = vm->plic_enable[hart][0];
    uint32_t en1   = vm->plic_enable[hart][1];
    uint32_t act0  = pend0 & en0;
    uint32_t act1  = pend1 & en1;
    uint32_t thresh = vm->plic_threshold[hart];
    bool raise = false;
    uint32_t m = act0;
    while (m) {
        uint32_t bit = __ffs(m) - 1;
        m &= ~(1u << bit);
        if (bit > 0 && vm->plic_priority[bit] > thresh) { raise = true; break; }
    }
    if (!raise) {
        m = act1;
        while (m) {
            uint32_t bit = __ffs(m) - 1;
            m &= ~(1u << bit);
            if (vm->plic_priority[32 + bit] > thresh) { raise = true; break; }
        }
    }
    if (raise) {
        atomicOr(&vm->cpus[hart].pending_sip, (uint32_t)IRQ_BIT_SEIP);
        if (vm->cpus[hart].state == HART_WFI) {
            atomicCAS(&vm->cpus[hart].state, HART_WFI, HART_RUNNING);
        }
    } else {
        atomicAnd(&vm->cpus[hart].pending_sip, ~(uint32_t)IRQ_BIT_SEIP);
    }
}

__device__ __forceinline__ void plic_raise_irq(VmState* vm, uint32_t irq) {
    if (irq == 0 || irq >= PLIC_NUM_IRQS) return;
    atomicOr(&vm->plic_pending[irq >> 5], 1u << (irq & 31));
    uint32_t plic_harts = vm->num_cpus < 64 ? vm->num_cpus : 64;
    for (uint32_t h = 0; h < plic_harts; ++h) {
        if (vm->plic_enable[h][irq >> 5] & (1u << (irq & 31))) {
            plic_update_hart_seip(vm, h);
        }
    }
}

__device__ __forceinline__ void plic_clear_irq(VmState* vm, uint32_t irq) {
    if (irq == 0 || irq >= PLIC_NUM_IRQS) return;
    atomicAnd(&vm->plic_pending[irq >> 5], ~(1u << (irq & 31)));
    uint32_t plic_harts = vm->num_cpus < 64 ? vm->num_cpus : 64;
    for (uint32_t h = 0; h < plic_harts; ++h) {
        if (vm->plic_enable[h][irq >> 5] & (1u << (irq & 31))) {
            plic_update_hart_seip(vm, h);
        }
    }
}

// Poll async Host->GPU IRQs & stop flags ONCE per ~4096 steps on hart 0 ONLY!
// Mirrors host stop flags into VRAM-local vm->stop_gpu so other cores NEVER touch PCIe!
static __device__ __noinline__ void vm_poll_host_irqs(VmState* vm) {
    vm->jit_irq_wake = 0u;
    HostBridge* b = vm->bridge;
    if (!b) return;
    if (vm->fb_dirty_gpu) {
        vm->fb_dirty_gpu = 0;
        sys_store32(&b->fb_dirty, 1u);
    }
    if (sys_load32(&b->force_exit) || sys_load32(&b->shutdown_flag)) {
        vm->stop_gpu = 1u;
    }
    // Lock-free single-writer Host->GPU IRQ consumption (race-free even when HostNativeAtomics=0!)
    for (uint32_t irq = 1; irq < PLIC_NUM_IRQS; ++irq) {
        uint32_t seq = sys_load32(&b->host_irq_seq[irq]);
        if (seq != vm->seen_irq_seq[irq]) {
            vm->seen_irq_seq[irq] = seq;
            plic_raise_irq(vm, irq);
        }
    }
    // Level-triggered VirtIO-MMIO IRQ wires: if raise_seq != ack_seq
    // and its IRQ is neither pending nor currently claimed, re-assert it on the PLIC!
    for (uint32_t i = 0; i < NUM_VIRTIO_DEVS; ++i) {
        if (i < 2u && (vm->blk_vram_ptr[i] != nullptr || vm->blk_cow_enabled[i] != 0u)) {
            bool gpu_pend = (*((const volatile uint32_t*)&vm->blk_irq_raise_seq[i]) !=
                             *((const volatile uint32_t*)&vm->blk_irq_ack_seq[i]));
            bool host_pend = (vm->blk_cow_overflow[i] != 0u) &&
                             (sys_load32(&b->virtio_irq_raise_seq[i]) != sys_load32(&b->virtio_irq_ack_seq[i]));
            if (gpu_pend || host_pend) {
                uint32_t irq = vm->blk_irq_num[i];
                if (irq > 0 && irq < PLIC_NUM_IRQS) {
                    uint32_t bit = 1u << (irq & 31);
                    if (!((vm->plic_pending[irq >> 5] | vm->plic_claimed[irq >> 5]) & bit)) {
                        plic_raise_irq(vm, irq);
                    }
                }
            }
            continue;
        }
        if (sys_load32(&b->virtio[i].present) &&
            (sys_load32(&b->virtio_irq_raise_seq[i]) != sys_load32(&b->virtio_irq_ack_seq[i]))) {
            uint32_t irq = sys_load32(&b->virtio[i].irq_num);
            if (irq > 0 && irq < PLIC_NUM_IRQS) {
                uint32_t bit = 1u << (irq & 31);
                if (!((vm->plic_pending[irq >> 5] | vm->plic_claimed[irq >> 5]) & bit)) {
                    plic_raise_irq(vm, irq);
                }
            }
        }
    }
    // Same for UART RX level-triggered wire
    if ((sys_load32(&b->uart_ier) & 1u) &&
        (sys_load32(&b->uart_rx_head) != sys_load32(&b->uart_rx_tail))) {
        uint32_t bit = 1u << (IRQ_UART & 31);
        if (!((vm->plic_pending[IRQ_UART >> 5] | vm->plic_claimed[IRQ_UART >> 5]) & bit)) {
            plic_raise_irq(vm, IRQ_UART);
        }
    }
}

// ============================================================================
// VirtIO-Input Dynamic Config Response (Keyboard & Absolute Tablet)
// ============================================================================
__device__ inline uint8_t virtio_input_read_cfg(const VirtioMmioDev* d, uint32_t cfg_off) {
    uint32_t sel = d->input_select;
    uint32_t sub = d->input_subsel;
    if (cfg_off == 0) return (uint8_t)sel;
    if (cfg_off == 1) return (uint8_t)sub;
    if (cfg_off >= 3 && cfg_off < 8) return 0; // reserved

    // sel == 1: ID_NAME
    if (sel == 1) {
        const char* name = (d->input_kind == 1) ? "gpuvm-kbd" : "gpuvm-tablet";
        uint32_t len = (d->input_kind == 1) ? 9 : 12;
        if (cfg_off == 2) return (uint8_t)len;
        if (cfg_off >= 8 && cfg_off < 8 + len) return (uint8_t)name[cfg_off - 8];
        return 0;
    }
    // sel == 0x11: EV_BITS
    if (sel == 0x11) {
        if (d->input_kind == 1 && sub == 1) { // EV_KEY bitmap (keys 0..255)
            if (cfg_off == 2) return 32;
            if (cfg_off >= 8 && cfg_off < 40) return 0xFF;
            return 0;
        }
        if (d->input_kind == 2 && sub == 1) { // EV_KEY: BTN_LEFT/RIGHT/MIDDLE (0x110..0x112)
            if (cfg_off == 2) return 48;
            if (cfg_off == 8 + (0x110 / 8)) return 0x07;
            return 0;
        }
        if (d->input_kind == 2 && sub == 2) { // EV_REL: REL_HWHEEL (6), REL_WHEEL (8)
            if (cfg_off == 2) return 2;
            if (cfg_off == 8) return 0x40; // bit 6 = REL_HWHEEL
            if (cfg_off == 9) return 0x01; // bit 8 = REL_WHEEL
            return 0;
        }
        if (d->input_kind == 2 && sub == 3) { // EV_ABS: ABS_X (0), ABS_Y (1)
            if (cfg_off == 2) return 1;
            if (cfg_off == 8) return 0x03;
            return 0;
        }
        return 0;
    }
    // sel == 0x12: ABS_INFO (min=0, max=32767, fuzz=0, flat=0, res=0)
    if (sel == 0x12 && d->input_kind == 2 && (sub == 0 || sub == 1)) {
        if (cfg_off == 2) return 20;
        if (cfg_off >= 8 && cfg_off < 28) {
            uint32_t vals[5] = {0u, 32767u, 0u, 0u, 0u};
            uint32_t idx = (cfg_off - 8) >> 2;
            uint32_t sh  = ((cfg_off - 8) & 3) * 8;
            return (uint8_t)((vals[idx] >> sh) & 0xFFu);
        }
    }
    return 0;
}

// ============================================================================
// 100% On-GPU GDDR6X VRAM VirtIO-Blk QueueNotify Service Engine
// Zero PCIe round-trips on reads/writes/IRQs; 256B DMA-SMC coherent; SMP safe!
// Factored into compact __noinline__ helpers to keep kernel REG usage <= 96!
// ============================================================================
static __device__ __noinline__ void vram_blk_memcpy(uint8_t* dst, const uint8_t* src, uint32_t len) {
    uint32_t i = 0u;
    uintptr_t align_or = ((uintptr_t)dst) | ((uintptr_t)src);
    if ((align_or & 15ULL) == 0ULL) {
        #pragma unroll 1
        for (; i + 16u <= len; i += 16u) {
            *(uint4*)(dst + i) = *(const uint4*)(src + i);
        }
    } else if ((align_or & 7ULL) == 0ULL) {
        #pragma unroll 1
        for (; i + 8u <= len; i += 8u) {
            *(uint64_t*)(dst + i) = *(const uint64_t*)(src + i);
        }
    } else if ((align_or & 3ULL) == 0ULL) {
        #pragma unroll 1
        for (; i + 4u <= len; i += 4u) {
            *(uint32_t*)(dst + i) = *(const uint32_t*)(src + i);
        }
    }
    #pragma unroll 1
    for (; i < len; ++i) dst[i] = src[i];
}

static __device__ __noinline__ void vram_blk_memzero(uint8_t* dst, uint32_t len) {
    uint32_t i = 0u;
    uintptr_t a = (uintptr_t)dst;
    if ((a & 15ULL) == 0ULL) {
        uint4 z4 = make_uint4(0u, 0u, 0u, 0u);
        #pragma unroll 1
        for (; i + 16u <= len; i += 16u) *(uint4*)(dst + i) = z4;
    } else if ((a & 7ULL) == 0ULL) {
        #pragma unroll 1
        for (; i + 8u <= len; i += 8u) *(uint64_t*)(dst + i) = 0ULL;
    }
    #pragma unroll 1
    for (; i < len; ++i) dst[i] = 0u;
}

static __device__ __noinline__ void vram_blk_dma_smc_invalidate(VmState* vm, uint64_t ram_off, uint32_t len) {
    if (len == 0u) return;
    if (vm->jit_page_bitmap) {
        uint64_t p0 = ram_off >> 12;
        uint64_t p1 = (ram_off + (uint64_t)len - 1ULL) >> 12;
        #pragma unroll 1
        for (uint64_t p = p0; p <= p1; ++p) {
            if (!vm_page_has_jit(vm, p << 12)) continue;
            uint64_t lo = (p == p0) ? ram_off : (p << 12);
            uint64_t hi = (p == p1) ? (ram_off + (uint64_t)len - 1ULL) : ((p << 12) | 0xFFFULL);
            uint64_t s0 = lo >> 8;
            uint64_t s1 = hi >> 8;
            #pragma unroll 1
            for (uint64_t s = s0; s <= s1; ++s) {
                vm_smc_notify_write(vm, s << 8);
                if (!vm_page_has_jit(vm, p << 12)) break;
            }
        }
    }
    if (vm->uop_cache) {
        // O(1) instant invalidation of Arch D uop_cache without thrashing compiled SASS jit_epoch!
        atomicAdd(&vm->uop_epoch, 1u);
        PredecUop* uops = vm->uop_cache;
        uint32_t umask = vm->uop_cache_mask ? vm->uop_cache_mask : UOP_CACHE_MASK;
        uint64_t u_start = (ram_off >= 6ULL) ? ((ram_off - 6ULL) & ~1ULL) : 0ULL;
        uint64_t u_end   = ram_off + (uint64_t)len;
        #pragma unroll 1
        for (uint64_t uo = u_start; uo < u_end; uo += 2ULL) {
            uint32_t uidx = (uint32_t)((uo >> 1) & umask);
            uint64_t tag64 = uops[uidx].phys_pc_tag;
            if (tag64 == ((PHYS_RAM_BASE + uo) | (1ULL << 63))) {
                uops[uidx].phys_pc_tag = 0ULL;
            }
        }
    }
}

static __device__ __noinline__ void cow_blk_read(
    VmState* vm, uint32_t slot, uint8_t* dst, uint64_t disk_off, uint32_t len)
{
    const uint8_t*  golden      = vm->blk_golden_ptr[slot];
    const uint64_t  golden_sz   = vm->blk_golden_size[slot];
    const uint8_t*  cow_pool    = vm->blk_cow_pool[slot];
    const uint32_t* cow_map     = vm->blk_cow_map[slot];
    const uint32_t  num_chunks  = vm->blk_cow_num_chunks[slot];
    const uint64_t  logical_sz  = vm->blk_vram_size[slot];

    uint32_t done = 0u;
    #pragma unroll 1
    while (done < len) {
        uint64_t off = disk_off + done;
        if (off >= logical_sz) {
            vram_blk_memzero(dst + done, len - done);
            break;
        }
        uint32_t cidx = (uint32_t)(off >> 16);
        uint32_t coff = (uint32_t)(off & 0xFFFFu);
        uint32_t step = len - done;
        if (step > 65536u - coff) step = 65536u - coff;

        uint32_t pslot = (cidx < num_chunks) ? cow_map[cidx] : 0xFFFFFFFFu;
        if (pslot != 0xFFFFFFFFu && pslot < vm->blk_cow_max_slots[slot]) {
            vram_blk_memcpy(dst + done, cow_pool + ((uint64_t)pslot << 16) + coff, step);
        } else if (golden && off < golden_sz) {
            uint64_t avail = golden_sz - off;
            uint32_t copy_n = (avail < (uint64_t)step) ? (uint32_t)avail : step;
            vram_blk_memcpy(dst + done, golden + off, copy_n);
            if (copy_n < step) vram_blk_memzero(dst + done + copy_n, step - copy_n);
        } else {
            vram_blk_memzero(dst + done, step);
        }
        done += step;
    }
}

static __device__ __noinline__ void cow_blk_write(
    VmState* vm, uint32_t slot, const uint8_t* src, uint64_t disk_off, uint32_t len)
{
    const uint8_t* golden      = vm->blk_golden_ptr[slot];
    const uint64_t golden_sz   = vm->blk_golden_size[slot];
    uint8_t*       cow_pool    = vm->blk_cow_pool[slot];
    uint32_t*      cow_map     = vm->blk_cow_map[slot];
    uint32_t*      slot_chunk  = vm->blk_cow_slot_chunk[slot];
    uint32_t*      dirty_gen   = vm->blk_cow_slot_dirty_gen[slot];

    uint32_t done = 0u;
    #pragma unroll 1
    while (done < len) {
        uint64_t off  = disk_off + done;
        uint32_t cidx = (uint32_t)(off >> 16);
        uint32_t coff = (uint32_t)(off & 0xFFFFu);
        uint32_t step = len - done;
        if (step > 65536u - coff) step = 65536u - coff;

        uint32_t pslot = cow_map[cidx];
        if (pslot == 0xFFFFFFFFu) {
            pslot = vm->blk_cow_alloc_cnt[slot];
            vm->blk_cow_alloc_cnt[slot] = pslot + 1u;
            uint8_t* chunk_dst = cow_pool + ((uint64_t)pslot << 16);
            uint64_t base_off  = (uint64_t)cidx << 16;
            if (golden && base_off < golden_sz) {
                uint64_t avail = golden_sz - base_off;
                uint32_t copy_n = (avail < 65536ULL) ? (uint32_t)avail : 65536u;
                vram_blk_memcpy(chunk_dst, golden + base_off, copy_n);
                if (copy_n < 65536u) vram_blk_memzero(chunk_dst + copy_n, 65536u - copy_n);
            } else {
                vram_blk_memzero(chunk_dst, 65536u);
            }
            slot_chunk[pslot] = cidx;
            __threadfence();
            cow_map[cidx] = pslot;
        }
        vram_blk_memcpy(cow_pool + ((uint64_t)pslot << 16) + coff, src + done, step);
        __threadfence();
        atomicAdd(&dirty_gen[pslot], 1u);
        done += step;
    }
}

static __device__ __noinline__ void virtio_blk_gpu_service(VmState* vm, uint32_t slot) {
    if (slot >= 2u) return;
    const bool cow_mode = (vm->blk_cow_enabled[slot] != 0u);
    uint8_t* vram_disk  = vm->blk_vram_ptr[slot];
    if (!vram_disk && !cow_mode) return;

    // Warp-safe SMP spinlock (zero intra-warp reconvergence deadlock even in SIMT!)
    bool done = false;
    while (!done) {
        if (atomicCAS(&vm->blk_gpu_lock[slot], 0u, 1u) == 0u) {
            __threadfence();

            if (cow_mode && *((const volatile uint32_t*)&vm->blk_cow_host_busy[slot]) != 0u) {
                // Host is currently draining overflowed requests; notify host to re-poll avail_idx
                __threadfence_system();
                sys_atomic_add32(&vm->bridge->blk_cow_bounce_seq[slot], 1u);
                __threadfence_system();
                atomicExch(&vm->blk_gpu_lock[slot], 0u);
                done = true;
                continue;
            }

            const uint32_t q_ready = vm->blk_q0[slot].ready;
            const uint32_t q_num   = vm->blk_q0[slot].num;
            const uint64_t desc_pa  = vm->blk_q0[slot].desc_addr;
            const uint64_t avail_pa = vm->blk_q0[slot].avail_addr;
            const uint64_t used_pa  = vm->blk_q0[slot].used_addr;
            const uint64_t ram_sz   = vm->ram_size;
            uint8_t* const ram      = vm->ram;

            auto pa_valid = [&](uint64_t pa, uint64_t len) -> bool {
                if (pa < PHYS_RAM_BASE) return false;
                uint64_t off = pa - PHYS_RAM_BASE;
                return (off <= ram_sz) && (len <= ram_sz - off);
            };

            if (q_ready && q_num > 0u && q_num <= 1024u &&
                ((desc_pa & 7ULL) == 0ULL) && ((avail_pa & 1ULL) == 0ULL) && ((used_pa & 3ULL) == 0ULL) &&
                pa_valid(desc_pa,  (uint64_t)q_num * 16ULL) &&
                pa_valid(avail_pa, 4ULL + (uint64_t)q_num * 2ULL) &&
                pa_valid(used_pa,  4ULL + (uint64_t)q_num * 8ULL)) {

                const uint8_t* desc_base  = ram + (desc_pa  - PHYS_RAM_BASE);
                const uint8_t* avail_base = ram + (avail_pa - PHYS_RAM_BASE);
                uint8_t*       used_base  = ram + (used_pa  - PHYS_RAM_BASE);

                uint16_t last_av   = (uint16_t)(vm->blk_last_avail[slot] & 0xFFFFu);
                uint16_t avail_idx = *(const volatile uint16_t*)(avail_base + 2);
                uint32_t completed = 0u;
                bool     wrote_disk   = false;
                bool     flushed_disk = false;
                bool     bounced_host = false;

                uint32_t max_reqs = q_num;
                #pragma unroll 1
                while (last_av != avail_idx && max_reqs > 0u) {
                    max_reqs--;
                    uint16_t ring_slot = (uint16_t)(last_av % q_num);
                    uint16_t head = *(const volatile uint16_t*)(avail_base + 4 + (uint32_t)ring_slot * 2u);
                    uint16_t req_av = last_av;
                    last_av++;

                    if (head >= q_num) continue;

                    const uint8_t* d0p = desc_base + (uint32_t)head * 16u;
                    uint64_t d0_addr  = *(const uint64_t*)(d0p + 0);
                    uint32_t d0_len   = *(const uint32_t*)(d0p + 8);
                    uint16_t d0_flags = *(const uint16_t*)(d0p + 12);
                    uint16_t d0_next  = *(const uint16_t*)(d0p + 14);

                    if (!(d0_flags & VRING_DESC_F_NEXT) || d0_len < sizeof(VirtioBlkReqHdr) ||
                        !pa_valid(d0_addr, sizeof(VirtioBlkReqHdr))) {
                        uint16_t used_idx = *(const volatile uint16_t*)(used_base + 2);
                        uint16_t uslot = (uint16_t)(used_idx % q_num);
                        uint32_t* up = (uint32_t*)(used_base + 4 + (uint32_t)uslot * 8u);
                        up[0] = (uint32_t)head;
                        up[1] = 0u;
                        __threadfence();
                        *(volatile uint16_t*)(used_base + 2) = (uint16_t)(used_idx + 1u);
                        completed++;
                        avail_idx = *(const volatile uint16_t*)(avail_base + 2);
                        continue;
                    }

                    uint32_t hdr_type = 0u;
                    uint64_t hdr_sector = 0ULL;
                    const uint8_t* hp = ram + (d0_addr - PHYS_RAM_BASE);
                    if ((d0_addr & 7ULL) == 0ULL) {
                        hdr_type   = *(const uint32_t*)(hp + 0);
                        hdr_sector = *(const uint64_t*)(hp + 8);
                    } else {
                        for (uint32_t i = 0u; i < 4u; ++i) hdr_type |= ((uint32_t)hp[i]) << (i * 8u);
                        for (uint32_t i = 0u; i < 8u; ++i) hdr_sector |= ((uint64_t)hp[8u + i]) << (i * 8u);
                    }

                    const uint64_t disk_sz = vm->blk_vram_size[slot];
                    const uint32_t ro      = vm->blk_readonly_gpu[slot];

                    // CoW overflow pre-check: if read touches a host-only chunk (0xFFFFFFFE) or
                    // write would exceed cow_max_slots, bounce cleanly to host VirtioHostEngine!
                    if (cow_mode && (hdr_type == VIRTIO_BLK_T_IN || (hdr_type == VIRTIO_BLK_T_OUT && !ro))) {
                        uint64_t total_data_len = 0ULL;
                        uint16_t pcur = d0_next;
                        #pragma unroll 1
                        for (uint32_t guard = 0u; guard < 256u; ++guard) {
                            if (pcur >= q_num) break;
                            const uint8_t* dp = desc_base + (uint32_t)pcur * 16u;
                            uint32_t dlen   = *(const uint32_t*)(dp + 8);
                            uint16_t dflags = *(const uint16_t*)(dp + 12);
                            uint16_t dnext  = *(const uint16_t*)(dp + 14);
                            if (!(dflags & VRING_DESC_F_NEXT)) break;
                            total_data_len += dlen;
                            pcur = dnext;
                        }
                        uint64_t req_off = hdr_sector * 512ULL;
                        if (total_data_len > 0ULL && req_off < disk_sz) {
                            uint64_t req_end = req_off + total_data_len;
                            if (req_end > disk_sz) req_end = disk_sz;
                            uint32_t c0 = (uint32_t)(req_off >> 16);
                            uint32_t c1 = (uint32_t)((req_end - 1ULL) >> 16);
                            uint32_t nchunks = vm->blk_cow_num_chunks[slot];
                            const uint32_t* cmap = vm->blk_cow_map[slot];
                            uint32_t need_new = 0u;
                            bool need_bounce = false;
                            #pragma unroll 1
                            for (uint32_t c = c0; c <= c1 && c < nchunks; ++c) {
                                uint32_t ps = cmap[c];
                                if (ps == 0xFFFFFFFEu) { need_bounce = true; break; }
                                if (hdr_type == VIRTIO_BLK_T_OUT && ps == 0xFFFFFFFFu) need_new++;
                            }
                            if (!need_bounce && hdr_type == VIRTIO_BLK_T_OUT &&
                                (vm->blk_cow_alloc_cnt[slot] + need_new > vm->blk_cow_max_slots[slot])) {
                                need_bounce = true;
                            }
                            if (need_bounce) {
                                last_av = req_av;
                                vm->blk_cow_overflow[slot]  = 1u;
                                *((volatile uint32_t*)&vm->blk_cow_host_busy[slot]) = 1u;
                                bounced_host = true;
                                break;
                            }
                        }
                    }

                    uint8_t  status_byte   = 0u; // VIRTIO_BLK_S_OK
                    uint32_t total_written = 0u;
                    uint64_t disk_off      = hdr_sector * 512ULL;

                    if (hdr_type == VIRTIO_BLK_T_IN) vm->blk_gpu_reads[slot]++;
                    else if (hdr_type == VIRTIO_BLK_T_OUT && !ro) vm->blk_gpu_writes[slot]++;

                    uint16_t cur = d0_next;
                    uint64_t status_pa = 0ULL;
                    bool     have_status = false;
                    uint32_t seg_idx = 0u;

                    #pragma unroll 1
                    for (uint32_t guard = 0u; guard < 256u; ++guard) {
                        if (cur >= q_num) break;
                        const uint8_t* dp = desc_base + (uint32_t)cur * 16u;
                        uint64_t desc_addr  = *(const uint64_t*)(dp + 0);
                        uint32_t desc_len   = *(const uint32_t*)(dp + 8);
                        uint16_t desc_flags = *(const uint16_t*)(dp + 12);
                        uint16_t desc_next  = *(const uint16_t*)(dp + 14);

                        if (!(desc_flags & VRING_DESC_F_NEXT)) {
                            if (desc_len >= 1u && pa_valid(desc_addr, 1u)) {
                                status_pa   = desc_addr;
                                have_status = true;
                            }
                            break;
                        }

                        if (desc_len > 0u && pa_valid(desc_addr, desc_len)) {
                            uint64_t ram_off = desc_addr - PHYS_RAM_BASE;
                            uint8_t* gptr    = ram + ram_off;

                            if (hdr_type == VIRTIO_BLK_T_IN) {
                                if (cow_mode) {
                                    cow_blk_read(vm, slot, gptr, disk_off, desc_len);
                                } else {
                                    uint32_t copy_len = 0u;
                                    if (disk_off < disk_sz) {
                                        uint64_t avail_disk = disk_sz - disk_off;
                                        copy_len = (avail_disk < (uint64_t)desc_len) ? (uint32_t)avail_disk : desc_len;
                                    }
                                    if (copy_len > 0u) {
                                        vram_blk_memcpy(gptr, vram_disk + disk_off, copy_len);
                                    }
                                    if (copy_len < desc_len) {
                                        vram_blk_memzero(gptr + copy_len, desc_len - copy_len);
                                    }
                                }
                                vram_blk_dma_smc_invalidate(vm, ram_off, desc_len);
                                disk_off      += desc_len;
                                total_written += desc_len;
                                vm->blk_gpu_bytes_io[slot] += desc_len;
                            } else if (hdr_type == VIRTIO_BLK_T_OUT) {
                                if (ro || disk_off >= disk_sz || (uint64_t)desc_len > disk_sz - disk_off) {
                                    status_byte = 1u;
                                } else {
                                    if (cow_mode) {
                                        cow_blk_write(vm, slot, gptr, disk_off, desc_len);
                                    } else {
                                        vram_blk_memcpy(vram_disk + disk_off, gptr, desc_len);
                                        uint32_t* dgen = vm->blk_dirty_gen[slot];
                                        if (dgen) {
                                            uint64_t c0 = disk_off >> 16;
                                            uint64_t c1 = (disk_off + (uint64_t)desc_len - 1ULL) >> 16;
                                            uint32_t max_c = vm->blk_dirty_chunks[slot];
                                            #pragma unroll 1
                                            for (uint64_t c = c0; c <= c1 && c < max_c; ++c) {
                                                dgen[c] = dgen[c] + 1u;
                                            }
                                        }
                                    }
                                    wrote_disk = true;
                                    disk_off  += desc_len;
                                    vm->blk_gpu_bytes_io[slot] += desc_len;
                                }
                            } else if (hdr_type == VIRTIO_BLK_T_GET_ID && seg_idx == 0u) {
                                const char id_str[20] = {
                                    'g','p','u','v','m','-','v','r','a','m','-','b','l','k',
                                    (char)('0' + slot), '\0', '\0', '\0', '\0', '\0'
                                };
                                uint32_t wlen = (desc_len < 20u) ? desc_len : 20u;
                                #pragma unroll 1
                                for (uint32_t i = 0u; i < wlen; ++i) gptr[i] = (uint8_t)id_str[i];
                                total_written += wlen;
                            }
                        } else if (desc_len > 0u) {
                            status_byte = 1u;
                        }

                        seg_idx++;
                        cur = desc_next;
                    }

                    if (hdr_type == VIRTIO_BLK_T_FLUSH) {
                        flushed_disk = true;
                    } else if (hdr_type != VIRTIO_BLK_T_IN &&
                               hdr_type != VIRTIO_BLK_T_OUT &&
                               hdr_type != VIRTIO_BLK_T_GET_ID) {
                        status_byte = 2u; // VIRTIO_BLK_S_UNSUPP
                    }

                    if (have_status) {
                        ram[status_pa - PHYS_RAM_BASE] = status_byte;
                    }

                    uint16_t used_idx = *(const volatile uint16_t*)(used_base + 2);
                    uint16_t uslot = (uint16_t)(used_idx % q_num);
                    uint32_t* up = (uint32_t*)(used_base + 4 + (uint32_t)uslot * 8u);
                    up[0] = (uint32_t)head;
                    up[1] = total_written + (have_status ? 1u : 0u);
                    __threadfence();
                    *(volatile uint16_t*)(used_base + 2) = (uint16_t)(used_idx + 1u);
                    completed++;

                    avail_idx = *(const volatile uint16_t*)(avail_base + 2);
                }

                vm->blk_last_avail[slot] = (uint32_t)last_av;

                if (wrote_disk || flushed_disk || bounced_host) {
                    __threadfence_system();
                    if (wrote_disk) {
                        uint32_t dseq = vm->blk_dirty_seq_gpu[slot] + 1u;
                        vm->blk_dirty_seq_gpu[slot] = dseq;
                        sys_store32(&vm->bridge->blk_dirty_seq[slot], dseq);
                    }
                    if (flushed_disk) {
                        uint32_t fseq = vm->blk_flush_seq_gpu[slot] + 1u;
                        vm->blk_flush_seq_gpu[slot] = fseq;
                        sys_store32(&vm->bridge->blk_flush_seq[slot], fseq);
                    }
                    if (bounced_host) {
                        sys_store32(&vm->bridge->blk_cow_bounce_avail[slot], (uint32_t)last_av);
                        __threadfence_system();
                        sys_atomic_add32(&vm->bridge->blk_cow_bounce_seq[slot], 1u);
                    }
                    __threadfence_system();
                }

                if (completed > 0u) {
                    __threadfence();
                    uint32_t rseq = vm->blk_irq_raise_seq[slot] + 1u;
                    *((volatile uint32_t*)&vm->blk_irq_raise_seq[slot]) = rseq;
                    __threadfence();
                    plic_raise_irq(vm, vm->blk_irq_num[slot]);
                }
            }

            __threadfence();
            atomicExch(&vm->blk_gpu_lock[slot], 0u);
            done = true;
        }
    }
}

// ============================================================================
// MMIO Read / Write Dispatch
// ============================================================================
static __device__ __noinline__ uint64_t mmio_read(VmState* vm, CpuState* cpu, uint64_t pa, uint32_t size) {
    // 1. Framebuffer read (0x5000_0000)
    uint64_t fb_bytes = (uint64_t)vm->fb_width * vm->fb_height * 4ULL;
    if (pa >= PHYS_FB_BASE && pa + size <= PHYS_FB_BASE + fb_bytes && vm->fb) {
        uint64_t off = pa - PHYS_FB_BASE;
        uint64_t v = 0;
        const uint8_t* p = ((const uint8_t*)vm->fb) + off;
        for (uint32_t i = 0; i < size; ++i) v |= ((uint64_t)p[i]) << (i * 8);
        return v;
    }

    // 2. NS16550A UART (0x1000_0000)
    if (pa >= PHYS_UART_BASE && pa < PHYS_UART_BASE + 0x1000ULL) {
        HostBridge* b = vm->bridge;
        uint32_t reg = (uint32_t)(pa - PHYS_UART_BASE);
        uint32_t lcr = sys_load32(&b->uart_lcr);
        switch (reg) {
            case 0: // RBR / DLL
                if (lcr & 0x80u) return sys_load32(&b->uart_dll);
                {
                    // Spinlock for multi-hart RX pop
                    while (sys_atomic_exch32((uint32_t*)&b->uart_rx_lock, 1u) != 0) {}
                    uint32_t head = sys_load32(&b->uart_rx_head);
                    uint32_t tail = sys_load32(&b->uart_rx_tail);
                    uint8_t ch = 0;
                    if (head != tail) {
                        ch = ((volatile uint8_t*)b->uart_rx_buf)[head & (UART_RX_SIZE - 1)];
                        sys_store32(&b->uart_rx_head, head + 1);
                        __threadfence_system();
                    }
                    bool empty = ((head + 1) == tail) || (head == tail);
                    sys_store32(&b->uart_rx_lock, 0u);
                    if (empty) plic_clear_irq(vm, IRQ_UART);
                    return ch;
                }
            case 1: // IER / DLM
                return (lcr & 0x80u) ? sys_load32(&b->uart_dlm) : sys_load32(&b->uart_ier);
            case 2: // IIR
                {
                    uint32_t head = sys_load32(&b->uart_rx_head);
                    uint32_t tail = sys_load32(&b->uart_rx_tail);
                    uint32_t ier  = sys_load32(&b->uart_ier);
                    if ((ier & 1u) && head != tail) return 0xC4u; // RX data available
                    if (ier & 2u) return 0xC2u;                   // THR empty
                    return 0xC1u;                                 // No pending interrupt
                }
            case 3: return lcr;
            case 4: return sys_load32(&b->uart_mcr);
            case 5: // LSR: bit 0 = DR, bit 5 = THRE, bit 6 = TEMT
                {
                    uint32_t head = sys_load32(&b->uart_rx_head);
                    uint32_t tail = sys_load32(&b->uart_rx_tail);
                    return 0x60u | ((head != tail) ? 1u : 0u);
                }
            case 6: return 0xB0u; // MSR (DCD|DSR|CTS)
            case 7: return sys_load32(&b->uart_scr);
            default: return 0;
        }
    }

    // 3. VirtIO-MMIO v2 devices (0x1000_1000 .. 0x1000_5FFF)
    if (pa >= PHYS_VIRTIO_BASE && pa < PHYS_VIRTIO_BASE + NUM_VIRTIO_DEVS * PHYS_VIRTIO_STRIDE) {
        uint32_t dev_idx = (uint32_t)((pa - PHYS_VIRTIO_BASE) / PHYS_VIRTIO_STRIDE);
        uint32_t off = (uint32_t)((pa - PHYS_VIRTIO_BASE) & 0xFFFULL);
        // Zero-PCIe fast path for VRAM-backed VirtIO-Blk hot status/queue reads!
        if (dev_idx < 2u && (vm->blk_vram_ptr[dev_idx] != nullptr || vm->blk_cow_enabled[dev_idx] != 0u)) {
            if (off == 0x60) {
                bool pend = (*((const volatile uint32_t*)&vm->blk_irq_raise_seq[dev_idx]) !=
                             *((const volatile uint32_t*)&vm->blk_irq_ack_seq[dev_idx]));
                if (!pend && vm->blk_cow_overflow[dev_idx] != 0u) {
                    pend = (sys_load32(&vm->bridge->virtio_irq_raise_seq[dev_idx]) !=
                            sys_load32(&vm->bridge->virtio_irq_ack_seq[dev_idx]));
                }
                return pend ? 1u : 0u;
            }
            if (off == 0x44) return (vm->blk_qsel[dev_idx] == 0u) ? vm->blk_q0[dev_idx].ready : 0u;
            if (off == 0x34) return (vm->blk_qsel[dev_idx] == 0u) ? vm->blk_q0[dev_idx].num_max : 0u;
        }
        VirtioMmioDev* d = &vm->bridge->virtio[dev_idx];
        if (!sys_load32(&d->present)) {
            return (off == 0x00) ? 0x74726976u : 0ULL; // magic ok, device_id = 0 (unpopulated)
        }
        if (off >= 0x100) {
            uint32_t cfg_off = off - 0x100;
            uint64_t val = 0;
            for (uint32_t i = 0; i < size && cfg_off + i < 256; ++i) {
                uint8_t byte = (d->device_id == 18)
                    ? virtio_input_read_cfg(d, cfg_off + i)
                    : ((volatile uint8_t*)d->config)[cfg_off + i];
                val |= ((uint64_t)byte) << (i * 8);
            }
            return val;
        }
        uint32_t qsel = sys_load32(&d->queue_sel);
        switch (off) {
            case 0x00: return 0x74726976u; // MagicValue "virt"
            case 0x04: return 2u;          // Version 2 (modern VirtIO)
            case 0x08: return sys_load32(&d->device_id);
            case 0x0C: return sys_load32(&d->vendor_id);
            case 0x10: {
                uint32_t sel = sys_load32(&d->host_feat_sel);
                uint64_t f = sys_load64(&d->host_features);
                return (sel == 0) ? (uint32_t)f : (sel == 1 ? (uint32_t)(f >> 32) : 0u);
            }
            case 0x34: return (qsel < d->num_queues) ? sys_load32(&d->q[qsel].num_max) : 0u;
            case 0x44: return (qsel < d->num_queues) ? sys_load32(&d->q[qsel].ready) : 0u;
            case 0x60:
                return (sys_load32(&vm->bridge->virtio_irq_raise_seq[dev_idx]) !=
                        sys_load32(&vm->bridge->virtio_irq_ack_seq[dev_idx])) ? 1u : 0u;
            case 0x70: return sys_load32(&d->status);
            case 0xFC: return sys_load32(&d->config_gen);
            default: return 0;
        }
    }

    // 4. SiFive PLIC (0x0C00_0000 .. 0x0FFF_FFFF)
    if (pa >= PHYS_PLIC_BASE && pa < PHYS_PLIC_BASE + PHYS_PLIC_SIZE) {
        uint64_t off = pa - PHYS_PLIC_BASE;
        if (off < 0x1000ULL) {
            uint32_t irq = (uint32_t)(off >> 2);
            return (irq < PLIC_NUM_IRQS) ? vm->plic_priority[irq] : 0u;
        }
        if (off >= 0x1000ULL && off < 0x1080ULL) {
            uint32_t w = (uint32_t)((off - 0x1000ULL) >> 2);
            return (w < 2) ? vm->plic_pending[w] : 0u;
        }
        if (off >= 0x2000ULL && off < 0x1F2000ULL) {
            uint32_t ctx = (uint32_t)((off - 0x2000ULL) / 0x80ULL);
            uint32_t w   = (uint32_t)(((off - 0x2000ULL) % 0x80ULL) >> 2);
            return (ctx < MAX_CPUS && w < 2) ? vm->plic_enable[ctx][w] : 0u;
        }
        if (off >= 0x200000ULL) {
            uint32_t ctx = (uint32_t)((off - 0x200000ULL) / 0x1000ULL);
            uint32_t reg = (uint32_t)((off - 0x200000ULL) & 0xFFFULL);
            if (ctx >= MAX_CPUS) return 0;
            if (reg == 0x00) return vm->plic_threshold[ctx];
            if (reg == 0x04) {
                // Claim highest-priority pending & enabled & unclaimed IRQ
                uint32_t thresh = vm->plic_threshold[ctx];
                uint32_t best_irq = 0, best_prio = thresh;
                for (uint32_t w = 0; w < 2; ++w) {
                    uint32_t m = vm->plic_pending[w] & ~vm->plic_claimed[w] & vm->plic_enable[ctx][w];
                    while (m) {
                        uint32_t bit = __ffs(m) - 1;
                        m &= ~(1u << bit);
                        uint32_t irq = w * 32 + bit;
                        if (irq > 0 && vm->plic_priority[irq] > best_prio) {
                            best_prio = vm->plic_priority[irq];
                            best_irq = irq;
                        }
                    }
                }
                if (best_irq != 0) {
                    // Atomically claim it so two harts never claim the same IRQ
                    uint32_t prev = atomicOr(&vm->plic_claimed[best_irq >> 5], 1u << (best_irq & 31));
                    if (prev & (1u << (best_irq & 31))) return 0; // Another hart won the race
                    atomicAnd(&vm->plic_pending[best_irq >> 5], ~(1u << (best_irq & 31)));
                    // Update SEIP on ALL harts that had this IRQ enabled so no other hart keeps stale SEIP!
                    uint32_t plic_harts = vm->num_cpus < 64 ? vm->num_cpus : 64;
                    for (uint32_t h = 0; h < plic_harts; ++h) {
                        if (vm->plic_enable[h][best_irq >> 5] & (1u << (best_irq & 31))) {
                            plic_update_hart_seip(vm, h);
                        }
                    }
                }
                return best_irq;
            }
        }
        return 0;
    }

    // 5. CLINT (0x0200_0000)
    if (pa >= PHYS_CLINT_BASE && pa < PHYS_CLINT_BASE + PHYS_CLINT_SIZE) {
        uint64_t off = pa - PHYS_CLINT_BASE;
        if (off < 0x4000ULL) {
            uint32_t h = (uint32_t)(off >> 2);
            return (h < MAX_CPUS) ? vm->clint_msip[h] : 0u;
        }
        if (off >= 0x4000ULL && off < 0xBFF8ULL) {
            uint32_t h = (uint32_t)((off - 0x4000ULL) >> 3);
            if (h < MAX_CPUS) {
                uint64_t v = vm->clint_mtimecmp[h];
                return (size == 4 && (off & 4)) ? (v >> 32) : v;
            }
            return 0;
        }
        if (off == 0xBFF8ULL || off == 0xBFFCULL) {
            uint64_t t = vm_get_time(vm);
            return (off == 0xBFFCULL) ? (t >> 32) : t;
        }
        return 0;
    }

    // 6. Goldfish RTC (0x0010_1000)
    if (pa >= PHYS_RTC_BASE && pa < PHYS_RTC_BASE + 0x1000ULL) {
        HostBridge* b = vm->bridge;
        uint32_t off = (uint32_t)(pa - PHYS_RTC_BASE);
        if (off == 0x00) { // TIME_LOW (latches TIME_HIGH)
            uint64_t delta_ns = gpu_globaltimer_ns() - vm->boot_globaltimer_ns;
            uint64_t unix_ns  = b->rtc_boot_unix_ns + delta_ns;
            sys_store32(&b->rtc_time_high_latch, (uint32_t)(unix_ns >> 32));
            return (uint32_t)unix_ns;
        }
        if (off == 0x04) return sys_load32(&b->rtc_time_high_latch);
        return 0;
    }

    // 7. SiFive Test finisher
    if (pa >= PHYS_TEST_BASE && pa < PHYS_TEST_BASE + 0x1000ULL) return 0;

    return 0;
}

static __device__ __noinline__ void mmio_write(VmState* vm, CpuState* cpu, uint64_t pa, uint32_t size, uint64_t val) {
    // 1. Framebuffer write (0x5000_0000) — zero PCIe traffic! Sets VRAM-local dirty flag!
    uint64_t fb_bytes = (uint64_t)vm->fb_width * vm->fb_height * 4ULL;
    if (pa >= PHYS_FB_BASE && pa + size <= PHYS_FB_BASE + fb_bytes && vm->fb) {
        uint64_t off = pa - PHYS_FB_BASE;
        uint8_t* p = ((uint8_t*)vm->fb) + off;
        if (size == 4 && ((off & 3ULL) == 0)) *(uint32_t*)p = (uint32_t)val;
        else if (size == 8 && ((off & 7ULL) == 0)) *(uint64_t*)p = val;
        else for (uint32_t i = 0; i < size; ++i) p[i] = (uint8_t)((val >> (i * 8)) & 0xFFu);
        vm->fb_dirty_gpu = 1u;
        return;
    }

    // 2. NS16550A UART (0x1000_0000)
    if (pa >= PHYS_UART_BASE && pa < PHYS_UART_BASE + 0x1000ULL) {
        HostBridge* b = vm->bridge;
        uint32_t reg = (uint32_t)(pa - PHYS_UART_BASE);
        uint32_t lcr = sys_load32(&b->uart_lcr);
        switch (reg) {
            case 0: // THR / DLL
                if (lcr & 0x80u) {
                    sys_store32(&b->uart_dll, (uint32_t)(val & 0xFFu));
                } else {
                    while (sys_atomic_exch32((uint32_t*)&b->uart_tx_lock, 1u) != 0) {}
                    uint32_t tail = sys_load32(&b->uart_tx_tail);
                    uint32_t head = sys_load32(&b->uart_tx_head);
                    if ((tail - head) < UART_TX_SIZE - 1) {
                        ((volatile uint8_t*)b->uart_tx_buf)[tail & (UART_TX_SIZE - 1)] = (uint8_t)(val & 0xFFu);
                        __threadfence_system();
                        sys_store32(&b->uart_tx_tail, tail + 1);
                        __threadfence_system();
                    }
                    sys_store32(&b->uart_tx_lock, 0u);
                    if (sys_load32(&b->uart_ier) & 2u) plic_raise_irq(vm, IRQ_UART);
                }
                break;
            case 1:
                if (lcr & 0x80u) sys_store32(&b->uart_dlm, (uint32_t)(val & 0xFFu));
                else {
                    sys_store32(&b->uart_ier, (uint32_t)(val & 0xFFu));
                    if (val & 2u) plic_raise_irq(vm, IRQ_UART);
                    else if (sys_load32(&b->uart_rx_head) == sys_load32(&b->uart_rx_tail)) plic_clear_irq(vm, IRQ_UART);
                }
                break;
            case 3: sys_store32(&b->uart_lcr, (uint32_t)(val & 0xFFu)); break;
            case 4: sys_store32(&b->uart_mcr, (uint32_t)(val & 0xFFu)); break;
            case 7: sys_store32(&b->uart_scr, (uint32_t)(val & 0xFFu)); break;
            default: break;
        }
        return;
    }

    // 3. VirtIO-MMIO v2 (0x1000_1000 .. 0x1000_5FFF)
    if (pa >= PHYS_VIRTIO_BASE && pa < PHYS_VIRTIO_BASE + NUM_VIRTIO_DEVS * PHYS_VIRTIO_STRIDE) {
        uint32_t dev_idx = (uint32_t)((pa - PHYS_VIRTIO_BASE) / PHYS_VIRTIO_STRIDE);
        uint32_t off = (uint32_t)((pa - PHYS_VIRTIO_BASE) & 0xFFFULL);
        // Zero-PCIe fast path for VRAM-backed VirtIO-Blk QueueNotify & InterruptACK!
        if (dev_idx < 2u && (vm->blk_vram_ptr[dev_idx] != nullptr || vm->blk_cow_enabled[dev_idx] != 0u)) {
            if (off == 0x50) {
                virtio_blk_gpu_service(vm, dev_idx);
                return;
            }
            if (off == 0x64) {
                if (val & 1u) {
                    uint32_t rseq = *((const volatile uint32_t*)&vm->blk_irq_raise_seq[dev_idx]);
                    *((volatile uint32_t*)&vm->blk_irq_ack_seq[dev_idx]) = rseq;
                    if (vm->blk_cow_overflow[dev_idx] != 0u) {
                        uint32_t hrseq = sys_load32(&vm->bridge->virtio_irq_raise_seq[dev_idx]);
                        sys_store32(&vm->bridge->virtio_irq_ack_seq[dev_idx], hrseq);
                        __threadfence_system();
                    }
                    __threadfence();
                    plic_clear_irq(vm, vm->blk_irq_num[dev_idx]);
                    bool still = (*((const volatile uint32_t*)&vm->blk_irq_raise_seq[dev_idx]) != rseq);
                    if (!still && vm->blk_cow_overflow[dev_idx] != 0u) {
                        still = (sys_load32(&vm->bridge->virtio_irq_raise_seq[dev_idx]) !=
                                 sys_load32(&vm->bridge->virtio_irq_ack_seq[dev_idx]));
                    }
                    if (still) {
                        plic_raise_irq(vm, vm->blk_irq_num[dev_idx]);
                    }
                }
                return;
            }
        }
        HostBridge* b = vm->bridge;
        VirtioMmioDev* d = &b->virtio[dev_idx];
        if (!sys_load32(&d->present)) return;

        if (off >= 0x100) {
            uint32_t cfg_off = off - 0x100;
            if (d->device_id == 18) {
                if (cfg_off == 0) sys_store32(&d->input_select, (uint32_t)(val & 0xFFu));
                else if (cfg_off == 1) sys_store32(&d->input_subsel, (uint32_t)(val & 0xFFu));
            }
            return;
        }
        uint32_t qsel = sys_load32(&d->queue_sel);
        switch (off) {
            case 0x14: sys_store32(&d->host_feat_sel, (uint32_t)val); break;
            case 0x20: {
                uint32_t sel = sys_load32(&d->guest_feat_sel);
                uint64_t cur = sys_load64(&d->guest_features);
                if (sel == 0) cur = (cur & 0xFFFFFFFF00000000ULL) | (uint32_t)val;
                else if (sel == 1) cur = (cur & 0xFFFFFFFFULL) | ((uint64_t)(uint32_t)val << 32);
                sys_store64(&d->guest_features, cur);
                break;
            }
            case 0x24: sys_store32(&d->guest_feat_sel, (uint32_t)val); break;
            case 0x30:
                sys_store32(&d->queue_sel, (uint32_t)val);
                if (dev_idx < 2u) vm->blk_qsel[dev_idx] = (uint32_t)val;
                break;
            case 0x38:
                if (qsel < d->num_queues) {
                    sys_store32(&d->q[qsel].num, (uint32_t)val);
                    if (dev_idx < 2u && qsel == 0u) vm->blk_q0[dev_idx].num = (uint32_t)val;
                }
                break;
            case 0x44:
                if (qsel < d->num_queues) {
                    sys_store32(&d->q[qsel].ready, (uint32_t)val);
                    if (dev_idx < 2u && qsel == 0u) vm->blk_q0[dev_idx].ready = (uint32_t)val;
                }
                break;
            case 0x50: // QueueNotify -> Ring single-writer doorbell to Host I/O Thread!
                __threadfence_system();
                sys_atomic_add32(&b->virtio_doorbell_seq[dev_idx], 1u);
                __threadfence_system();
                break;
            case 0x64: { // InterruptACK (100% single-writer ack_seq: race-free even when HostNativeAtomics=0!)
                if (val & 1u) {
                    uint32_t rseq = sys_load32(&b->virtio_irq_raise_seq[dev_idx]);
                    sys_store32(&b->virtio_irq_ack_seq[dev_idx], rseq);
                    __threadfence_system();
                    plic_clear_irq(vm, d->irq_num);
                    if (sys_load32(&b->virtio_irq_raise_seq[dev_idx]) != rseq) {
                        plic_raise_irq(vm, d->irq_num);
                    }
                }
                break;
            }
            case 0x70: // Status
                if (val == 0) {
                    if (dev_idx < 2u && (vm->blk_vram_ptr[dev_idx] != nullptr || vm->blk_cow_enabled[dev_idx] != 0u)) {
                        bool rdone = false;
                        while (!rdone) {
                            if (atomicCAS(&vm->blk_gpu_lock[dev_idx], 0u, 1u) == 0u) {
                                __threadfence();
                                vm->blk_q0[dev_idx].ready = 0u;
                                vm->blk_last_avail[dev_idx] = 0u;
                                vm->blk_irq_ack_seq[dev_idx] = vm->blk_irq_raise_seq[dev_idx];
                                vm->blk_cow_host_busy[dev_idx] = 0u;
                                __threadfence();
                                atomicExch(&vm->blk_gpu_lock[dev_idx], 0u);
                                rdone = true;
                            }
                        }
                    }
                    sys_store32(&d->status, 0u);
                    sys_store32(&b->virtio_irq_ack_seq[dev_idx], sys_load32(&b->virtio_irq_raise_seq[dev_idx]));
                    for (uint32_t q = 0; q < VIRTIO_MAX_QUEUES; ++q) {
                        sys_store32(&d->q[q].ready, 0u);
                    }
                    __threadfence_system();
                    sys_atomic_add32(&b->virtio_reset_seq[dev_idx], 1u);
                    plic_clear_irq(vm, d->irq_num);
                } else {
                    sys_store32(&d->status, (uint32_t)val);
                }
                __threadfence_system();
                break;
            case 0x80: if (qsel < d->num_queues) {
                uint64_t a = (sys_load64(&d->q[qsel].desc_addr) & 0xFFFFFFFF00000000ULL) | (uint32_t)val;
                sys_store64(&d->q[qsel].desc_addr, a);
                if (dev_idx < 2u && qsel == 0u) vm->blk_q0[dev_idx].desc_addr = a;
            } break;
            case 0x84: if (qsel < d->num_queues) {
                uint64_t a = (sys_load64(&d->q[qsel].desc_addr) & 0xFFFFFFFFULL) | ((uint64_t)(uint32_t)val << 32);
                sys_store64(&d->q[qsel].desc_addr, a);
                if (dev_idx < 2u && qsel == 0u) vm->blk_q0[dev_idx].desc_addr = a;
            } break;
            case 0x90: if (qsel < d->num_queues) {
                uint64_t a = (sys_load64(&d->q[qsel].avail_addr) & 0xFFFFFFFF00000000ULL) | (uint32_t)val;
                sys_store64(&d->q[qsel].avail_addr, a);
                if (dev_idx < 2u && qsel == 0u) vm->blk_q0[dev_idx].avail_addr = a;
            } break;
            case 0x94: if (qsel < d->num_queues) {
                uint64_t a = (sys_load64(&d->q[qsel].avail_addr) & 0xFFFFFFFFULL) | ((uint64_t)(uint32_t)val << 32);
                sys_store64(&d->q[qsel].avail_addr, a);
                if (dev_idx < 2u && qsel == 0u) vm->blk_q0[dev_idx].avail_addr = a;
            } break;
            case 0xA0: if (qsel < d->num_queues) {
                uint64_t a = (sys_load64(&d->q[qsel].used_addr) & 0xFFFFFFFF00000000ULL) | (uint32_t)val;
                sys_store64(&d->q[qsel].used_addr, a);
                if (dev_idx < 2u && qsel == 0u) vm->blk_q0[dev_idx].used_addr = a;
            } break;
            case 0xA4: if (qsel < d->num_queues) {
                uint64_t a = (sys_load64(&d->q[qsel].used_addr) & 0xFFFFFFFFULL) | ((uint64_t)(uint32_t)val << 32);
                sys_store64(&d->q[qsel].used_addr, a);
                if (dev_idx < 2u && qsel == 0u) vm->blk_q0[dev_idx].used_addr = a;
            } break;
            default: break;
        }
        return;
    }

    // 4. SiFive PLIC
    if (pa >= PHYS_PLIC_BASE && pa < PHYS_PLIC_BASE + PHYS_PLIC_SIZE) {
        uint64_t off = pa - PHYS_PLIC_BASE;
        if (off < 0x1000ULL) {
            uint32_t irq = (uint32_t)(off >> 2);
            if (irq > 0 && irq < PLIC_NUM_IRQS) vm->plic_priority[irq] = (uint32_t)(val & 7u);
            return;
        }
        if (off >= 0x2000ULL && off < 0x1F2000ULL) {
            uint32_t ctx = (uint32_t)((off - 0x2000ULL) / 0x80ULL);
            uint32_t w   = (uint32_t)(((off - 0x2000ULL) % 0x80ULL) >> 2);
            if (ctx < MAX_CPUS && w < 2) {
                vm->plic_enable[ctx][w] = (uint32_t)val;
                plic_update_hart_seip(vm, ctx);
            }
            return;
        }
        if (off >= 0x200000ULL) {
            uint32_t ctx = (uint32_t)((off - 0x200000ULL) / 0x1000ULL);
            uint32_t reg = (uint32_t)((off - 0x200000ULL) & 0xFFFULL);
            if (ctx >= MAX_CPUS) return;
            if (reg == 0x00) {
                vm->plic_threshold[ctx] = (uint32_t)(val & 7u);
                plic_update_hart_seip(vm, ctx);
            } else if (reg == 0x04) {
                // Complete IRQ
                uint32_t irq = (uint32_t)val;
                if (irq > 0 && irq < PLIC_NUM_IRQS) {
                    atomicAnd(&vm->plic_claimed[irq >> 5], ~(1u << (irq & 31)));
                    bool still_pending = (vm->plic_pending[irq >> 5] & (1u << (irq & 31))) != 0;
                    // Re-check level-triggered host devices (UART RX or VirtIO pending)
                    if (irq == IRQ_UART) {
                        uint32_t ier = sys_load32(&vm->bridge->uart_ier);
                        bool rx_pend = (sys_load32(&vm->bridge->uart_rx_head) != sys_load32(&vm->bridge->uart_rx_tail)) && (ier & 1u);
                        bool tx_pend = (ier & 2u) != 0;
                        if (rx_pend || tx_pend) still_pending = true;
                    } else if (irq >= 1 && irq <= NUM_VIRTIO_DEVS) {
                        uint32_t slot = irq - 1u;
                        if (slot < 2u && (vm->blk_vram_ptr[slot] != nullptr || vm->blk_cow_enabled[slot] != 0u)) {
                            if (*((const volatile uint32_t*)&vm->blk_irq_raise_seq[slot]) !=
                                *((const volatile uint32_t*)&vm->blk_irq_ack_seq[slot])) {
                                still_pending = true;
                            } else if (vm->blk_cow_overflow[slot] != 0u &&
                                       sys_load32(&vm->bridge->virtio_irq_raise_seq[slot]) !=
                                       sys_load32(&vm->bridge->virtio_irq_ack_seq[slot])) {
                                still_pending = true;
                            }
                        } else if (sys_load32(&vm->bridge->virtio_irq_raise_seq[slot]) !=
                                   sys_load32(&vm->bridge->virtio_irq_ack_seq[slot])) {
                            still_pending = true;
                        }
                    }
                    if (still_pending) {
                        plic_raise_irq(vm, irq);
                    } else {
                        plic_update_hart_seip(vm, ctx);
                    }
                }
            }
        }
        return;
    }

    // 5. CLINT
    if (pa >= PHYS_CLINT_BASE && pa < PHYS_CLINT_BASE + PHYS_CLINT_SIZE) {
        uint64_t off = pa - PHYS_CLINT_BASE;
        if (off < 0x4000ULL) {
            uint32_t h = (uint32_t)(off >> 2);
            if (h < vm->num_cpus) {
                vm->clint_msip[h] = (uint32_t)(val & 1u);
                if (val & 1u) {
                    atomicOr(&vm->cpus[h].pending_sip, (uint32_t)IRQ_BIT_MSIP);
                    atomicCAS(&vm->cpus[h].state, HART_WFI, HART_RUNNING);
                } else {
                    atomicAnd(&vm->cpus[h].pending_sip, ~(uint32_t)IRQ_BIT_MSIP);
                }
            }
        } else if (off >= 0x4000ULL && off < 0xBFF8ULL) {
            uint32_t h = (uint32_t)((off - 0x4000ULL) >> 3);
            if (h < vm->num_cpus) {
                if (size == 8) vm->clint_mtimecmp[h] = val;
                else if (off & 4) vm->clint_mtimecmp[h] = (vm->clint_mtimecmp[h] & 0xFFFFFFFFULL) | (val << 32);
                else vm->clint_mtimecmp[h] = (vm->clint_mtimecmp[h] & 0xFFFFFFFF00000000ULL) | (uint32_t)val;
            }
        }
        return;
    }

    // 6. SiFive Test finisher (Poweroff / Reboot)
    if (pa >= PHYS_TEST_BASE && pa < PHYS_TEST_BASE + 0x1000ULL) {
        uint32_t v = (uint32_t)(val & 0xFFFFu);
        if (v == 0x5555u || v == 0x3333u) {
            sys_store32(&vm->bridge->shutdown_code, (uint32_t)(val >> 16));
            sys_store32(&vm->bridge->shutdown_flag, 1u); // poweroff
            vm->stop_gpu = 1u;
            __threadfence_system();
        } else if (v == 0x7777u) {
            sys_store32(&vm->bridge->shutdown_flag, 2u); // reboot
            vm->stop_gpu = 1u;
            __threadfence_system();
        }
        return;
    }
}

// ============================================================================
// High-Level Virtual Memory Access:
//   - __forceinline__ fast path: 0-spill inline Split-TLB hit straight to VRAM!
//   - __noinline__ slow path: TLB miss, MMIO, or unaligned cross-page (non-recursive!)
// ============================================================================
static __device__ __noinline__ bool vm_load_slow(
    VmState* vm, CpuState* cpu, CpuTlb* tlb,
    uint64_t va, uint32_t size, uint64_t& out_val, uint64_t& out_cause, uint64_t& out_tval)
{
    if (((va & 0xFFFULL) + size) <= 0x1000ULL) {
        uint64_t pa = 0;
        bool is_ram = false;
        if (!mmu_translate_sw(vm, cpu, tlb, va, ACC_LOAD, pa, out_cause, is_ram)) {
            out_tval = va;
            return false;
        }
        if (is_ram) {
            const uint8_t* p = vm->ram + (pa - PHYS_RAM_BASE);
            if ((pa & (size - 1)) == 0) {
                if (size == 1) out_val = *(const uint8_t*)p;
                else if (size == 2) out_val = *(const uint16_t*)p;
                else if (size == 4) out_val = *(const uint32_t*)p;
                else out_val = *(const uint64_t*)p;
            } else {
                uint64_t v = 0;
                for (uint32_t i = 0; i < size; ++i) v |= ((uint64_t)p[i]) << (i * 8);
                out_val = v;
            }
            return true;
        }
        out_val = mmio_read(vm, cpu, pa, size);
        return true;
    }

    // Non-recursive cross-page load (byte by byte)
    uint64_t v = 0;
    for (uint32_t i = 0; i < size; ++i) {
        uint64_t pa = 0;
        bool is_ram = false;
        if (!mmu_translate_sw(vm, cpu, tlb, va + i, ACC_LOAD, pa, out_cause, is_ram)) {
            out_tval = va + i;
            return false;
        }
        uint64_t b = is_ram ? (uint64_t)vm->ram[pa - PHYS_RAM_BASE] : mmio_read(vm, cpu, pa, 1);
        v |= (b & 0xFFULL) << (i * 8);
    }
    out_val = v;
    return true;
}

__device__ __forceinline__ bool vm_load(
    VmState* vm, CpuState* cpu, CpuTlb* tlb,
    uint64_t va, uint32_t size, uint64_t& out_val, uint64_t& out_cause, uint64_t& out_tval)
{
    if (((va & (size - 1)) == 0)) {
        uint64_t tag = tlb_make_tag(cpu, va);
        uint32_t idx = (uint32_t)((va >> 12) & SW_TLB_MASK);
        if (tlb->rtag[idx] == tag) {
            cpu->tlb_hits++;
            const uint8_t* p = vm->ram + tlb->rpa[idx] + (va & 0xFFFULL);
            if (size == 1) out_val = *(const uint8_t*)p;
            else if (size == 2) out_val = *(const uint16_t*)p;
            else if (size == 4) out_val = *(const uint32_t*)p;
            else out_val = *(const uint64_t*)p;
            return true;
        }
    }
    return vm_load_slow(vm, cpu, tlb, va, size, out_val, out_cause, out_tval);
}

static __device__ __noinline__ bool vm_store_slow(
    VmState* vm, CpuState* cpu, CpuTlb* tlb,
    uint64_t va, uint32_t size, uint64_t val, uint64_t& out_cause, uint64_t& out_tval)
{
    if (((va & 0xFFFULL) + size) <= 0x1000ULL) {
        uint64_t pa = 0;
        bool is_ram = false;
        if (!mmu_translate_sw(vm, cpu, tlb, va, ACC_STORE, pa, out_cause, is_ram)) {
            out_tval = va;
            return false;
        }
        if (is_ram) {
            uint64_t ram_off = pa - PHYS_RAM_BASE;
            uint8_t* p = vm->ram + ram_off;
            if ((pa & (size - 1)) == 0) {
                if (size == 1) *(uint8_t*)p = (uint8_t)val;
                else if (size == 2) *(uint16_t*)p = (uint16_t)val;
                else if (size == 4) *(uint32_t*)p = (uint32_t)val;
                else *(uint64_t*)p = val;
            } else {
                for (uint32_t i = 0; i < size; ++i) p[i] = (uint8_t)((val >> (i * 8)) & 0xFFu);
            }
            vm_smc_notify_write(vm, ram_off);
            return true;
        }
        mmio_write(vm, cpu, pa, size, val);
        return true;
    }

    // Non-recursive cross-page store: validate both pages before mutating!
    uint64_t pa0 = 0, pa1 = 0;
    bool r0 = false, r1 = false;
    if (!mmu_translate_sw(vm, cpu, tlb, va, ACC_STORE, pa0, out_cause, r0)) { out_tval = va; return false; }
    uint64_t va1 = (va + size - 1) & ~0xFFFULL;
    if (!mmu_translate_sw(vm, cpu, tlb, va1, ACC_STORE, pa1, out_cause, r1)) { out_tval = va1; return false; }

    for (uint32_t i = 0; i < size; ++i) {
        uint64_t pa = 0;
        bool is_ram = false;
        if (!mmu_translate_sw(vm, cpu, tlb, va + i, ACC_STORE, pa, out_cause, is_ram)) {
            out_tval = va + i;
            return false;
        }
        uint8_t b = (uint8_t)((val >> (i * 8)) & 0xFFu);
        if (is_ram) {
            uint64_t off = pa - PHYS_RAM_BASE;
            vm->ram[off] = b;
            vm_smc_notify_write(vm, off);
        } else {
            mmio_write(vm, cpu, pa, 1, b);
        }
    }
    return true;
}

__device__ __forceinline__ bool vm_store(
    VmState* vm, CpuState* cpu, CpuTlb* tlb,
    uint64_t va, uint32_t size, uint64_t val, uint64_t& out_cause, uint64_t& out_tval)
{
    if (((va & (size - 1)) == 0)) {
        uint64_t tag = tlb_make_tag(cpu, va);
        uint32_t idx = (uint32_t)((va >> 12) & SW_TLB_MASK);
        if (tlb->wtag[idx] == tag) {
            cpu->tlb_hits++;
            uint8_t* p = vm->ram + tlb->wpa[idx] + (va & 0xFFFULL);
            if (size == 1) *(uint8_t*)p = (uint8_t)val;
            else if (size == 2) *(uint16_t*)p = (uint16_t)val;
            else if (size == 4) *(uint32_t*)p = (uint32_t)val;
            else *(uint64_t*)p = val;
            return true;
        }
    }
    return vm_store_slow(vm, cpu, tlb, va, size, val, out_cause, out_tval);
}

// Fetch 16-bit or 32-bit instruction (handles 2-byte aligned cross-page fetch!)
__device__ inline bool vm_fetch_insn(
    VmState* vm, CpuState* cpu, CpuTlb* tlb,
    uint64_t pc, uint32_t& out_raw, uint32_t& out_len, uint64_t& out_phys_pc,
    uint64_t& out_cause, uint64_t& out_tval)
{
    uint64_t pa0 = 0;
    bool is_ram = false;
    if (!mmu_translate_sw(vm, cpu, tlb, pc, ACC_FETCH, pa0, out_cause, is_ram)) {
        out_tval = pc;
        return false;
    }
    out_phys_pc = pa0;
    if (!is_ram) {
        out_cause = CAUSE_INST_ACCESS;
        out_tval  = pc;
        return false;
    }
    const uint8_t* p0 = vm->ram + (pa0 - PHYS_RAM_BASE);
    uint16_t lo = *(const uint16_t*)p0;
    if ((lo & 3u) != 3u) {
        // 16-bit compressed RVC instruction
        out_raw = lo;
        out_len = 2;
        return true;
    }
    out_len = 4;
    if ((pc & 0xFFFULL) <= 0xFFCULL) {
        uint16_t hi = *(const uint16_t*)(p0 + 2);
        out_raw = (uint32_t)lo | ((uint32_t)hi << 16);
        return true;
    }
    // Straddles 4KB page boundary!
    uint64_t pa1 = 0;
    bool is_ram1 = false;
    if (!mmu_translate_sw(vm, cpu, tlb, pc + 2, ACC_FETCH, pa1, out_cause, is_ram1)) {
        out_tval = pc + 2;
        return false;
    }
    if (!is_ram1) { out_cause = CAUSE_INST_ACCESS; out_tval = pc + 2; return false; }
    uint16_t hi = *(const uint16_t*)(vm->ram + (pa1 - PHYS_RAM_BASE));
    out_raw = (uint32_t)lo | ((uint32_t)hi << 16);
    return true;
}

#endif // __CUDA_ARCH__

} // namespace gpuvm
