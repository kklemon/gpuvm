#pragma once

#include "common.cuh"
#include "rv64_mmu.cuh"

namespace gpuvm {

// ============================================================================
// CSR File, Traps, Interrupt Delivery, Sstc Timer, and
// CUDA-Native SBI v2.0 Hypervisor (Zero-IPI-Storm O(1) RFENCE, HSM, IPI, TIME)
// ============================================================================

#ifdef __CUDACC__

// Read effective pending interrupt mask (reads global L2-coherent pending_sip even when cpu is in SMEM!)
__device__ __forceinline__ uint64_t cpu_get_mip(VmState* vm, CpuState* cpu) {
    uint64_t mip = (uint64_t)(*(const volatile uint32_t*)&vm->cpus[cpu->hart_id].pending_sip);
    uint64_t now = vm_get_time(vm);
    if (now >= cpu->stimecmp) mip |= IRQ_BIT_STIP;
    if (!vm->linux_sbi_mode && now >= vm->clint_mtimecmp[cpu->hart_id]) mip |= IRQ_BIT_MTIP;
    return mip;
}

// Deliver a synchronous exception or asynchronous interrupt
__device__ __forceinline__ void cpu_take_trap(
    VmState* vm, CpuState* cpu, uint64_t cause, uint64_t tval, bool is_irq)
{
    cpu->traps++;
    cpu->lr_size = 0; // Clear LR/SC reservation on any trap!

    if (is_irq) {
        if (cause < 16) atomicAdd(&vm->diag_irq_cnt[cause], 1u);
    } else {
        if (cause < 16) atomicAdd(&vm->diag_exc_cnt[cause], 1u);
        vm->diag_last_scause = cause;
        vm->diag_last_sepc   = cpu->pc;
        vm->diag_last_stval  = tval;
        if (cause == 8) { // U-mode Linux syscall (a7 = syscall nr)
            uint64_t nr = cpu->x[17];
            if (nr < 512) {
                uint32_t c = atomicAdd(&vm->diag_sys_cnt[nr], 1u);
                // Sample pathname for openat (56) / fstatat (79) / faccessat (48) every 16 calls
                if ((nr == 56 || nr == 79 || nr == 48) && (c & 15u) == 0) {
                    uint64_t pva = cpu->x[11]; // a1 = const char __user *pathname
                    uint64_t ppa = 0, dc = 0;
                    if (mmu_translate_slow(vm, cpu, pva, ACC_LOAD, ppa, dc) &&
                        ppa >= PHYS_RAM_BASE && ppa < PHYS_RAM_BASE + vm->ram_size) {
                        uint64_t off = ppa - PHYS_RAM_BASE;
                        uint64_t rem1 = 4096ULL - (off & 4095ULL);
                        uint64_t rem2 = vm->ram_size - off;
                        uint64_t rem  = (rem1 < rem2) ? rem1 : rem2;
                        uint32_t max_len = (rem < 95ULL) ? (uint32_t)rem : 95u;
                        uint32_t i = 0;
                        for (; i < max_len; ++i) {
                            char ch = (char)vm->ram[off + i];
                            vm->diag_last_path[i] = ch;
                            if (ch == '\0') break;
                        }
                        vm->diag_last_path[i] = '\0';
                    }
                }
            }
        }
    }

    uint64_t full_cause = is_irq ? (CAUSE_INTERRUPT_BIT | cause) : cause;
    bool to_s = false;
    if (vm->linux_sbi_mode) {
        to_s = true;
    } else if (cpu->priv <= PRIV_S) {
        uint64_t deleg = is_irq ? cpu->mideleg : cpu->medeleg;
        if (deleg & (1ULL << (cause & 63ULL))) to_s = true;
    }

    if (to_s) {
        cpu->sepc   = cpu->pc;
        cpu->scause = full_cause;
        cpu->stval  = tval;
        // sstatus: SPIE = SIE, SIE = 0, SPP = priv
        uint64_t sie = (cpu->sstatus & MSTATUS_SIE) ? 1ULL : 0ULL;
        cpu->sstatus = (cpu->sstatus & ~(MSTATUS_SIE | MSTATUS_SPIE | MSTATUS_SPP))
                     | (sie << 5)
                     | ((uint64_t)(cpu->priv & 1u) << 8);
        cpu->priv = PRIV_S;
        uint64_t base = cpu->stvec & ~3ULL;
        uint64_t mode = cpu->stvec & 3ULL;
        cpu->pc = (is_irq && mode == 1ULL) ? (base + 4ULL * cause) : base;
    } else {
        cpu->mepc   = cpu->pc;
        cpu->mcause = full_cause;
        cpu->mtval  = tval;
        uint64_t mie = (cpu->mstatus & MSTATUS_MIE) ? 1ULL : 0ULL;
        cpu->mstatus = (cpu->mstatus & ~(MSTATUS_MIE | MSTATUS_MPIE | MSTATUS_MPP_MASK))
                     | (mie << 7)
                     | ((uint64_t)(cpu->priv & 3u) << MSTATUS_MPP_SHIFT);
        cpu->priv = PRIV_M;
        uint64_t base = cpu->mtvec & ~3ULL;
        uint64_t mode = cpu->mtvec & 3ULL;
        cpu->pc = (is_irq && mode == 1ULL) ? (base + 4ULL * cause) : base;
    }
}

// Check and take highest-priority pending enabled interrupt. Returns true if trap taken.
__device__ __forceinline__ bool cpu_check_interrupts(VmState* vm, CpuState* cpu) {
    uint64_t mip = cpu_get_mip(vm, cpu);

    if (vm->linux_sbi_mode) {
        uint64_t pending = mip & cpu->sie & (IRQ_BIT_SEIP | IRQ_BIT_STIP | IRQ_BIT_SSIP);
        if (!pending) return false;
        // Wake WFI even if SIE == 0 (RISC-V spec requirement!)
        if (cpu->state == HART_WFI) {
            cpu->state = HART_RUNNING;
            atomicExch(&vm->cpus[cpu->hart_id].state, HART_RUNNING);
        }
        bool s_enabled = (cpu->priv == PRIV_U) || ((cpu->sstatus & MSTATUS_SIE) != 0);
        if (!s_enabled) return false;

        uint64_t cause = 0;
        if (pending & IRQ_BIT_SEIP)      cause = 9;
        else if (pending & IRQ_BIT_SSIP) cause = 1;
        else if (pending & IRQ_BIT_STIP) cause = 5;
        else return false;

        cpu_take_trap(vm, cpu, cause, 0, true);
        return true;
    } else {
        // Full M + S interrupt priority
        uint64_t m_pend = mip & cpu->mie & ~cpu->mideleg;
        uint64_t s_pend = mip & cpu->sie & cpu->mideleg;
        if ((m_pend | s_pend) && cpu->state == HART_WFI) cpu->state = HART_RUNNING;

        if (m_pend && (cpu->priv < PRIV_M || (cpu->mstatus & MSTATUS_MIE))) {
            uint64_t cause = (m_pend & IRQ_BIT_MEIP) ? 11 :
                             (m_pend & IRQ_BIT_MSIP) ? 3  :
                             (m_pend & IRQ_BIT_MTIP) ? 7  : 0;
            if (cause) { cpu_take_trap(vm, cpu, cause, 0, true); return true; }
        }
        if (s_pend && (cpu->priv < PRIV_S || (cpu->priv == PRIV_S && (cpu->sstatus & MSTATUS_SIE)))) {
            uint64_t cause = (s_pend & IRQ_BIT_SEIP) ? 9 :
                             (s_pend & IRQ_BIT_SSIP) ? 1 :
                             (s_pend & IRQ_BIT_STIP) ? 5 : 0;
            if (cause) { cpu_take_trap(vm, cpu, cause, 0, true); return true; }
        }
        return false;
    }
}

// ============================================================================
// CUDA-Native SBI v2.0 Hypervisor (Handles S-mode `ecall` in CUDA Device Code!)
// Supports: BASE (0x10), TIME (0x54494D45), IPI (0x735049), RFENCE (0x52464E43),
//           HSM (0x48534D), SRST (0x53525354), DBCN (0x4442434E), + Legacy
// ============================================================================
static constexpr int64_t SBI_SUCCESS          =  0;
static constexpr int64_t SBI_ERR_FAILED       = -1;
static constexpr int64_t SBI_ERR_NOT_SUPPORTED= -2;
static constexpr int64_t SBI_ERR_INVALID_PARAM= -3;
static constexpr int64_t SBI_ERR_ALREADY_AVAIL= -6;

__device__ inline void sbi_uart_putc(VmState* vm, uint8_t ch) {
    HostBridge* b = vm->bridge;
    if (!b) return;
    while (sys_atomic_exch32((uint32_t*)&b->uart_tx_lock, 1u) != 0) {}
    uint32_t tail = sys_load32(&b->uart_tx_tail);
    uint32_t head = sys_load32(&b->uart_tx_head);
    if ((tail - head) < UART_TX_SIZE - 1) {
        ((volatile uint8_t*)b->uart_tx_buf)[tail & (UART_TX_SIZE - 1)] = ch;
        __threadfence_system();
        sys_store32(&b->uart_tx_tail, tail + 1);
        __threadfence_system();
    }
    sys_store32(&b->uart_tx_lock, 0u);
}

static __device__ __noinline__ void sbi_handle_ecall(VmState* vm, CpuState* cpu, CpuTlb* tlb) {
    uint64_t eid = cpu->x[17]; // a7
    uint64_t fid = cpu->x[16]; // a6
    uint64_t a0  = cpu->x[10];
    uint64_t a1  = cpu->x[11];
    uint64_t a2  = cpu->x[12];
    int64_t  err = SBI_SUCCESS;
    int64_t  val = 0;

    switch (eid) {
        // Legacy extensions (0x00..0x08) for earlycon=sbi & fallback
        case 0x00: // Legacy SET_TIMER
            cpu->stimecmp = a0;
            atomicAnd(&vm->cpus[cpu->hart_id].pending_sip, ~(uint32_t)IRQ_BIT_STIP);
            cpu->x[10] = 0;
            return;
        case 0x01: // Legacy CONSOLE_PUTCHAR
            sbi_uart_putc(vm, (uint8_t)(a0 & 0xFFu));
            cpu->x[10] = 0;
            return;
        case 0x02: { // Legacy CONSOLE_GETCHAR
            HostBridge* b = vm->bridge;
            int64_t ch = -1;
            while (sys_atomic_exch32((uint32_t*)&b->uart_rx_lock, 1u) != 0) {}
            uint32_t head = sys_load32(&b->uart_rx_head);
            uint32_t tail = sys_load32(&b->uart_rx_tail);
            if (head != tail) {
                ch = ((volatile uint8_t*)b->uart_rx_buf)[head & (UART_RX_SIZE - 1)];
                sys_store32(&b->uart_rx_head, head + 1);
                __threadfence_system();
            }
            sys_store32(&b->uart_rx_lock, 0u);
            cpu->x[10] = (uint64_t)ch;
            return;
        }
        case 0x03: // Legacy CLEAR_IPI
            atomicAnd(&vm->cpus[cpu->hart_id].pending_sip, ~(uint32_t)IRQ_BIT_SSIP);
            cpu->x[10] = 0;
            return;
        case 0x08: // Legacy SHUTDOWN
            sys_store32(&vm->bridge->shutdown_flag, 1u);
            vm->stop_gpu = 1u;
            __threadfence_system();
            cpu->x[10] = 0;
            return;

        // SBI v2.0 BASE Extension (0x10)
        case 0x10:
            switch (fid) {
                case 0: val = 0x02000000LL; break; // SBI Spec v2.0
                case 1: val = 0x47505556LL; break; // Impl ID: "GPUV"
                case 2: val = 0x00010000LL; break; // Impl version 1.0
                case 3: { // Probe extension
                    uint64_t ext = a0;
                    bool ok = (ext == 0x10 || ext == 0x54494D45ULL || ext == 0x735049ULL ||
                               ext == 0x52464E43ULL || ext == 0x48534DULL ||
                               ext == 0x53525354ULL || ext == 0x4442434EULL ||
                               ext == 0x01 || ext == 0x02);
                    val = ok ? 1 : 0;
                    break;
                }
                case 4: val = 0; break; // mvendorid
                case 5: val = 0; break; // marchid
                case 6: val = 0; break; // mimpid
                default: err = SBI_ERR_NOT_SUPPORTED; break;
            }
            break;

        // TIME Extension ('TIME' = 0x54494D45)
        case 0x54494D45ULL:
            if (fid == 0) {
                cpu->stimecmp = a0;
                atomicAnd(&vm->cpus[cpu->hart_id].pending_sip, ~(uint32_t)IRQ_BIT_STIP);
            } else {
                err = SBI_ERR_NOT_SUPPORTED;
            }
            break;

        // IPI Extension ('sPI' = 0x735049)
        case 0x735049ULL:
            if (fid == 0) {
                uint64_t mask = a0;
                uint64_t base = a1;
                if (base == UINT64_MAX) {
                    // Broadcast to ALL harts!
                    for (uint32_t h = 0; h < vm->num_cpus; ++h) {
                        if (vm->cpus[h].state == HART_RUNNING || vm->cpus[h].state == HART_WFI) {
                            atomicOr(&vm->cpus[h].pending_sip, (uint32_t)IRQ_BIT_SSIP);
                            atomicCAS(&vm->cpus[h].state, HART_WFI, HART_RUNNING);
                        }
                    }
                } else {
                    while (mask) {
                        uint32_t bit = __ffsll((long long)mask) - 1;
                        mask &= ~(1ULL << bit);
                        uint64_t h = base + bit;
                        if (h < vm->num_cpus) {
                            atomicOr(&vm->cpus[h].pending_sip, (uint32_t)IRQ_BIT_SSIP);
                            atomicCAS(&vm->cpus[h].state, HART_WFI, HART_RUNNING);
                        }
                    }
                }
            } else {
                err = SBI_ERR_NOT_SUPPORTED;
            }
            break;

        // RFENCE Extension ('RFNC' = 0x52464E43)
        // RADICAL OPTIMIZATION: Zero-IPI-Storm O(1) Global Atomic Epoch Shootdown!
        // Note: vm_smc_notify_write() already increments jit_epoch on any write to a
        // JIT-compiled RAM page, so benign REMOTE_FENCE_I does NOT flush unmodified JIT!
        case 0x52464E43ULL:
            if (fid == 0) { // REMOTE_FENCE_I
                __threadfence();
                atomicAdd(&vm->uop_epoch, 1u);
                atomicAdd(&vm->tlb_epoch, 1u);
            } else if (fid == 1 || fid == 2) { // REMOTE_SFENCE_VMA / ASID
                __threadfence();
                atomicAdd(&vm->tlb_epoch, 1u);
            } else {
                err = SBI_ERR_NOT_SUPPORTED;
            }
            break;

        // HSM Extension ('HSM' = 0x48534D) — Wakes 1..4,096 Secondary GPU Cores!
        case 0x48534DULL:
            if (fid == 0) { // HART_START(hartid=a0, start_addr=a1, opaque=a2)
                if (a0 >= vm->num_cpus) {
                    err = SBI_ERR_INVALID_PARAM;
                } else {
                    CpuState* target = &vm->cpus[a0];
                    uint32_t prev = atomicCAS(&target->state, HART_STOPPED, HART_HALTED);
                    if (prev != HART_STOPPED) {
                        err = SBI_ERR_ALREADY_AVAIL;
                    } else {
                        // Initialize secondary hart per SBI HSM spec
                        for (int i = 0; i < 32; ++i) { target->x[i] = 0; target->f[i] = 0; }
                        target->x[10]    = a0;  // a0 = hartid
                        target->x[11]    = a2;  // a1 = opaque
                        target->pc       = a1;
                        target->priv     = PRIV_S;
                        target->sstatus  = MSTATUS_UXL_64 | (1ULL << MSTATUS_FS_SHIFT);
                        target->vtype    = (1ULL << 63); // vill=1 on reset
                        target->vl       = 0;
                        target->vstart   = 0;
                        target->vcsr     = 0;
                        target->sie      = 0;
                        target->satp     = 0;
                        target->stvec    = 0;
                        target->stimecmp = UINT64_MAX;
                        target->scounteren = 0x7ULL;
                        target->pending_sip = 0;
                        target->lr_size  = 0;
                        target->tlb_gen  = vm->tlb_epoch - 1u; // Force fresh TLB on start
                        __threadfence();
                        // Mark running in atomic bitmask AND state
                        atomicOr((unsigned long long*)&vm->running_mask[a0 >> 6], 1ULL << (a0 & 63));
                        atomicExch(&target->state, HART_RUNNING);
                        __threadfence();
                    }
                }
            } else if (fid == 1) { // HART_STOP (current hart)
                cpu->state = HART_STOPPED;
                atomicExch(&vm->cpus[cpu->hart_id].state, HART_STOPPED);
                atomicAnd((unsigned long long*)&vm->running_mask[cpu->hart_id >> 6],
                          ~(1ULL << (cpu->hart_id & 63)));
            } else if (fid == 2) { // HART_GET_STATUS(hartid=a0)
                if (a0 >= vm->num_cpus) {
                    err = SBI_ERR_INVALID_PARAM;
                } else {
                    uint32_t st = vm->cpus[a0].state;
                    val = (st == HART_RUNNING || st == HART_WFI) ? 0 : 1; // 0=STARTED, 1=STOPPED
                }
            } else if (fid == 3) { // HART_SUSPEND
                cpu->state = HART_WFI;
                atomicExch(&vm->cpus[cpu->hart_id].state, HART_WFI);
            } else {
                err = SBI_ERR_NOT_SUPPORTED;
            }
            break;

        // SRST System Reset Extension ('SRST' = 0x53525354)
        case 0x53525354ULL:
            if (fid == 0) {
                uint32_t reset_type = (uint32_t)a0;
                sys_store32(&vm->bridge->shutdown_code, (uint32_t)a1);
                sys_store32(&vm->bridge->shutdown_flag, (reset_type == 0) ? 1u : 2u);
                vm->stop_gpu = 1u;
                __threadfence_system();
            } else {
                err = SBI_ERR_NOT_SUPPORTED;
            }
            break;

        // DBCN Debug Console Extension ('DBCN' = 0x4442434E)
        case 0x4442434EULL:
            if (fid == 0) { // CONSOLE_WRITE(num_bytes=a0, base_lo=a1, base_hi=a2)
                uint64_t pa = a1;
                uint64_t n = a0;
                uint64_t written = 0;
                if (pa >= PHYS_RAM_BASE && pa + n <= PHYS_RAM_BASE + vm->ram_size) {
                    const uint8_t* p = vm->ram + (pa - PHYS_RAM_BASE);
                    for (uint64_t i = 0; i < n; ++i) sbi_uart_putc(vm, p[i]);
                    written = n;
                }
                val = (int64_t)written;
            } else if (fid == 2) { // CONSOLE_WRITE_BYTE(byte=a0)
                sbi_uart_putc(vm, (uint8_t)(a0 & 0xFFu));
            } else {
                err = SBI_ERR_NOT_SUPPORTED;
            }
            break;

        default:
            err = SBI_ERR_NOT_SUPPORTED;
            break;
    }

    cpu->x[10] = (uint64_t)err;
    cpu->x[11] = (uint64_t)val;
}

// ============================================================================
// CSR Read / Write
// ============================================================================
static __device__ __noinline__ bool csr_read(VmState* vm, CpuState* cpu, uint32_t csr, uint64_t& out_val) {
    uint32_t min_priv = (csr >> 8) & 3u;
    if (cpu->priv < min_priv) return false;

    switch (csr) {
        // Floating-point CSRs
        case 0x001: // fflags
            if ((cpu->sstatus & MSTATUS_FS_MASK) == 0) return false;
            out_val = cpu->fcsr & 0x1Fu; return true;
        case 0x002: // frm
            if ((cpu->sstatus & MSTATUS_FS_MASK) == 0) return false;
            out_val = (cpu->fcsr >> 5) & 7u; return true;
        case 0x003: // fcsr
            if ((cpu->sstatus & MSTATUS_FS_MASK) == 0) return false;
            out_val = cpu->fcsr & 0xFFu; return true;

        // RVV 1.0 Vector CSRs (trap with ILLEGAL_INST when sstatus.VS == 0!)
        case 0x008: // vstart
            if ((cpu->sstatus & MSTATUS_VS_MASK) == 0) return false;
            out_val = cpu->vstart; return true;
        case 0x009: // vxsat
            if ((cpu->sstatus & MSTATUS_VS_MASK) == 0) return false;
            out_val = cpu->vcsr & 1ULL; return true;
        case 0x00A: // vxrm
            if ((cpu->sstatus & MSTATUS_VS_MASK) == 0) return false;
            out_val = (cpu->vcsr >> 1) & 3ULL; return true;
        case 0x00F: // vcsr
            if ((cpu->sstatus & MSTATUS_VS_MASK) == 0) return false;
            out_val = cpu->vcsr & 7ULL; return true;
        case 0xC20: // vl (RO)
            if ((cpu->sstatus & MSTATUS_VS_MASK) == 0) return false;
            out_val = cpu->vl; return true;
        case 0xC21: // vtype (RO)
            if ((cpu->sstatus & MSTATUS_VS_MASK) == 0) return false;
            out_val = cpu->vtype; return true;
        case 0xC22: // vlenb (RO) = VLEN / 8 = 128
            if ((cpu->sstatus & MSTATUS_VS_MASK) == 0) return false;
            out_val = (uint64_t)RVV_VLENB; return true;

        // Counters (U/S/M)
        case 0xC00: // cycle
            if (cpu->priv == PRIV_U && !(cpu->scounteren & 1ULL)) return false;
            out_val = cpu->cycles; return true;
        case 0xC01: // time (hardware 10 MHz %globaltimer!)
            if (cpu->priv == PRIV_U && !(cpu->scounteren & 2ULL)) return false;
            out_val = vm_get_time(vm); return true;
        case 0xC02: // instret
            if (cpu->priv == PRIV_U && !(cpu->scounteren & 4ULL)) return false;
            out_val = cpu->instret; return true;

        // Supervisor CSRs
        case 0x100: { // sstatus
            uint64_t s = cpu->sstatus & (SSTATUS_WRITE_MASK | MSTATUS_UXL_64);
            if ((((s >> MSTATUS_FS_SHIFT) & 3ULL) == 3ULL) ||
                (((s >> MSTATUS_VS_SHIFT) & 3ULL) == 3ULL)) s |= MSTATUS_SD;
            out_val = s | MSTATUS_UXL_64;
            return true;
        }
        case 0x104: out_val = cpu->sie & (IRQ_BIT_SEIP | IRQ_BIT_STIP | IRQ_BIT_SSIP); return true;
        case 0x105: out_val = cpu->stvec; return true;
        case 0x106: out_val = cpu->scounteren; return true;
        case 0x10A: out_val = cpu->senvcfg; return true;
        case 0x140: out_val = cpu->sscratch; return true;
        case 0x141: out_val = cpu->sepc; return true;
        case 0x142: out_val = cpu->scause; return true;
        case 0x143: out_val = cpu->stval; return true;
        case 0x144: // sip
            out_val = cpu_get_mip(vm, cpu) & (IRQ_BIT_SEIP | IRQ_BIT_STIP | IRQ_BIT_SSIP);
            return true;
        case 0x14D: // stimecmp (Sstc!)
            out_val = cpu->stimecmp; return true;
        case 0x180: // satp
            out_val = cpu->satp; return true;

        // Machine CSRs (when priv == PRIV_M)
        case 0x300: out_val = cpu->mstatus | MSTATUS_UXL_64 | MSTATUS_SXL_64; return true;
        case 0x301: out_val = cpu->misa; return true;
        case 0x302: out_val = cpu->medeleg; return true;
        case 0x303: out_val = cpu->mideleg; return true;
        case 0x304: out_val = cpu->mie; return true;
        case 0x305: out_val = cpu->mtvec; return true;
        case 0x306: out_val = cpu->mcounteren; return true;
        case 0x30A: out_val = cpu->menvcfg; return true;
        case 0x340: out_val = cpu->mscratch; return true;
        case 0x341: out_val = cpu->mepc; return true;
        case 0x342: out_val = cpu->mcause; return true;
        case 0x343: out_val = cpu->mtval; return true;
        case 0x344: out_val = cpu_get_mip(vm, cpu); return true;
        case 0xF11: case 0xF12: case 0xF13: out_val = 0; return true; // mvendorid/marchid/mimpid
        case 0xF14: out_val = cpu->hart_id; return true; // mhartid
        case 0xB00: out_val = cpu->cycles; return true;
        case 0xB02: out_val = cpu->instret; return true;

        // HPM / PMP / debug CSRs: return 0 gracefully
        default:
            if ((csr >= 0x3A0 && csr <= 0x3EF) || (csr >= 0xC03 && csr <= 0xC1F) ||
                (csr >= 0xB03 && csr <= 0xB1F) || (csr >= 0x320 && csr <= 0x33F)) {
                out_val = 0;
                return true;
            }
            return false;
    }
}

static __device__ __noinline__ bool csr_write(VmState* vm, CpuState* cpu, CpuTlb* tlb, uint32_t csr, uint64_t val, bool& out_flush_tlb) {
    uint32_t min_priv = (csr >> 8) & 3u;
    if (cpu->priv < min_priv || ((csr >> 10) & 3u) == 3u) return false; // read-only CSR

    switch (csr) {
        case 0x001:
            if ((cpu->sstatus & MSTATUS_FS_MASK) == 0) return false;
            cpu->fcsr = (cpu->fcsr & ~0x1Fu) | ((uint32_t)val & 0x1Fu);
            cpu->sstatus = (cpu->sstatus & ~MSTATUS_FS_MASK) | (3ULL << MSTATUS_FS_SHIFT) | MSTATUS_SD;
            return true;
        case 0x002:
            if ((cpu->sstatus & MSTATUS_FS_MASK) == 0) return false;
            cpu->fcsr = (cpu->fcsr & ~0xE0u) | (((uint32_t)val & 7u) << 5);
            cpu->sstatus = (cpu->sstatus & ~MSTATUS_FS_MASK) | (3ULL << MSTATUS_FS_SHIFT) | MSTATUS_SD;
            return true;
        case 0x003:
            if ((cpu->sstatus & MSTATUS_FS_MASK) == 0) return false;
            cpu->fcsr = (uint32_t)val & 0xFFu;
            cpu->sstatus = (cpu->sstatus & ~MSTATUS_FS_MASK) | (3ULL << MSTATUS_FS_SHIFT) | MSTATUS_SD;
            return true;

        // RVV 1.0 Vector CSRs
        case 0x008: // vstart
            if ((cpu->sstatus & MSTATUS_VS_MASK) == 0) return false;
            cpu->vstart = val & 0x3FFULL;
            cpu->sstatus = (cpu->sstatus & ~MSTATUS_VS_MASK) | (3ULL << MSTATUS_VS_SHIFT) | MSTATUS_SD;
            cpu->mstatus = (cpu->mstatus & ~MSTATUS_VS_MASK) | (3ULL << MSTATUS_VS_SHIFT) | MSTATUS_SD;
            return true;
        case 0x009: // vxsat
            if ((cpu->sstatus & MSTATUS_VS_MASK) == 0) return false;
            cpu->vcsr = (cpu->vcsr & ~1ULL) | (val & 1ULL);
            cpu->sstatus = (cpu->sstatus & ~MSTATUS_VS_MASK) | (3ULL << MSTATUS_VS_SHIFT) | MSTATUS_SD;
            cpu->mstatus = (cpu->mstatus & ~MSTATUS_VS_MASK) | (3ULL << MSTATUS_VS_SHIFT) | MSTATUS_SD;
            return true;
        case 0x00A: // vxrm
            if ((cpu->sstatus & MSTATUS_VS_MASK) == 0) return false;
            cpu->vcsr = (cpu->vcsr & ~6ULL) | ((val & 3ULL) << 1);
            cpu->sstatus = (cpu->sstatus & ~MSTATUS_VS_MASK) | (3ULL << MSTATUS_VS_SHIFT) | MSTATUS_SD;
            cpu->mstatus = (cpu->mstatus & ~MSTATUS_VS_MASK) | (3ULL << MSTATUS_VS_SHIFT) | MSTATUS_SD;
            return true;
        case 0x00F: // vcsr
            if ((cpu->sstatus & MSTATUS_VS_MASK) == 0) return false;
            cpu->vcsr = val & 7ULL;
            cpu->sstatus = (cpu->sstatus & ~MSTATUS_VS_MASK) | (3ULL << MSTATUS_VS_SHIFT) | MSTATUS_SD;
            cpu->mstatus = (cpu->mstatus & ~MSTATUS_VS_MASK) | (3ULL << MSTATUS_VS_SHIFT) | MSTATUS_SD;
            return true;

        // Supervisor CSRs
        case 0x100: {
            uint64_t old = cpu->sstatus;
            cpu->sstatus = (old & ~SSTATUS_WRITE_MASK) | (val & SSTATUS_WRITE_MASK) | MSTATUS_UXL_64;
            if ((((cpu->sstatus >> MSTATUS_FS_SHIFT) & 3ULL) == 3ULL) ||
                (((cpu->sstatus >> MSTATUS_VS_SHIFT) & 3ULL) == 3ULL)) cpu->sstatus |= MSTATUS_SD;
            else cpu->sstatus &= ~MSTATUS_SD;
            return true;
        }
        case 0x104: cpu->sie = val & (IRQ_BIT_SEIP | IRQ_BIT_STIP | IRQ_BIT_SSIP); return true;
        case 0x105: cpu->stvec = val & ~2ULL; return true;
        case 0x106: cpu->scounteren = val; return true;
        case 0x10A: cpu->senvcfg = val; return true;
        case 0x140: cpu->sscratch = val; return true;
        case 0x141: cpu->sepc = val & ~1ULL; return true;
        case 0x142: cpu->scause = val; return true;
        case 0x143: cpu->stval = val; return true;
        case 0x144: // sip: only SSIP is writable by S-mode
            if (val & IRQ_BIT_SSIP) atomicOr(&vm->cpus[cpu->hart_id].pending_sip, (uint32_t)IRQ_BIT_SSIP);
            else atomicAnd(&vm->cpus[cpu->hart_id].pending_sip, ~(uint32_t)IRQ_BIT_SSIP);
            return true;
        case 0x14D: // stimecmp (Sstc!)
            cpu->stimecmp = val;
            return true;
        case 0x180: { // satp: accept Bare (0), Sv39 (8), Sv48 (9); ignore unsupported (e.g. Sv57=10)!
            uint32_t mode = (uint32_t)(val >> 60);
            if (mode == 0 || mode == 8 || mode == 9) {
                if (cpu->satp != val) {
                    cpu->satp = val;
                    if (tlb) sw_tlb_flush_all(tlb);
                    if (vm->jit_tlb_epoch) {
                        vm->jit_tlb_epoch[cpu->hart_id * 2 + 0] = 0ULL;
                        vm->jit_tlb_epoch[cpu->hart_id * 2 + 1] = 0ULL;
                    }
                    out_flush_tlb = true;
                }
            }
            return true;
        }

        // Machine CSRs
        case 0x300:
            cpu->mstatus = val | MSTATUS_UXL_64 | MSTATUS_SXL_64;
            cpu->sstatus = (cpu->sstatus & ~SSTATUS_WRITE_MASK) | (val & SSTATUS_WRITE_MASK) | MSTATUS_UXL_64;
            return true;
        case 0x301: return true; // misa read-only/WARL
        case 0x302: cpu->medeleg = val; return true;
        case 0x303: cpu->mideleg = val; return true;
        case 0x304: cpu->mie = val; return true;
        case 0x305: cpu->mtvec = val & ~2ULL; return true;
        case 0x306: cpu->mcounteren = val; return true;
        case 0x30A: cpu->menvcfg = val; return true;
        case 0x340: cpu->mscratch = val; return true;
        case 0x341: cpu->mepc = val & ~1ULL; return true;
        case 0x342: cpu->mcause = val; return true;
        case 0x343: cpu->mtval = val; return true;
        case 0x344:
            if (val & IRQ_BIT_SSIP) atomicOr(&vm->cpus[cpu->hart_id].pending_sip, (uint32_t)IRQ_BIT_SSIP);
            else atomicAnd(&vm->cpus[cpu->hart_id].pending_sip, ~(uint32_t)IRQ_BIT_SSIP);
            return true;

        default:
            if ((csr >= 0x3A0 && csr <= 0x3EF) || (csr >= 0x320 && csr <= 0x33F) ||
                (csr >= 0xB00 && csr <= 0xB1F)) {
                return true;
            }
            return false;
    }
}

#endif // __CUDA_ARCH__

} // namespace gpuvm
