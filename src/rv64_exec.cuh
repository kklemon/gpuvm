#pragma once

#include "common.cuh"
#include "rv64_decode.cuh"
#include "rv64_fp.cuh"
#include "rv64_mmu.cuh"
#include "rv64_csr_sbi.cuh"
#include "apex_rvv.hpp"

namespace gpuvm {

// ============================================================================
// Core RV64GC (RV64IMAFDC + Zicsr + Zifencei + Sstc) Execution Engine
// Used by Arch A (SIMT), Arch B (MIMD-WarpCore), Arch C (Warp-Hive),
// and Arch D (SASS-JIT fallback for cold/system/MMIO/trap instructions).
// ============================================================================

#ifdef __CUDACC__

// Hardware-coherent 32-bit and 64-bit AMO CAS helpers for signed/unsigned min/max
__device__ __forceinline__ uint32_t gpu_amo_op32(uint32_t* addr, uint32_t f5, uint32_t val) {
    switch (f5) {
        case 0x01: return atomicExch(addr, val);
        case 0x00: return atomicAdd(addr, val);
        case 0x04: return atomicXor(addr, val);
        case 0x0C: return atomicAnd(addr, val);
        case 0x08: return atomicOr(addr, val);
        case 0x10: { // AMOMIN.W (signed)
            uint32_t old = *addr, assumed;
            do {
                assumed = old;
                uint32_t nv = ((int32_t)assumed < (int32_t)val) ? assumed : val;
                old = atomicCAS(addr, assumed, nv);
            } while (old != assumed);
            return old;
        }
        case 0x14: { // AMOMAX.W (signed)
            uint32_t old = *addr, assumed;
            do {
                assumed = old;
                uint32_t nv = ((int32_t)assumed > (int32_t)val) ? assumed : val;
                old = atomicCAS(addr, assumed, nv);
            } while (old != assumed);
            return old;
        }
        case 0x18: return atomicMin(addr, val); // AMOMINU.W
        case 0x1C: return atomicMax(addr, val); // AMOMAXU.W
        default: return 0;
    }
}

__device__ __forceinline__ uint64_t gpu_amo_op64(unsigned long long* addr, uint32_t f5, uint64_t val) {
    switch (f5) {
        case 0x01: return (uint64_t)atomicExch(addr, (unsigned long long)val);
        case 0x00: return (uint64_t)atomicAdd(addr, (unsigned long long)val);
        case 0x04: return (uint64_t)atomicXor(addr, (unsigned long long)val);
        case 0x0C: return (uint64_t)atomicAnd(addr, (unsigned long long)val);
        case 0x08: return (uint64_t)atomicOr(addr, (unsigned long long)val);
        case 0x10: { // AMOMIN.D (signed)
            unsigned long long old = *addr, assumed;
            do {
                assumed = old;
                unsigned long long nv = ((int64_t)assumed < (int64_t)val) ? assumed : (unsigned long long)val;
                old = atomicCAS(addr, assumed, nv);
            } while (old != assumed);
            return (uint64_t)old;
        }
        case 0x14: { // AMOMAX.D (signed)
            unsigned long long old = *addr, assumed;
            do {
                assumed = old;
                unsigned long long nv = ((int64_t)assumed > (int64_t)val) ? assumed : (unsigned long long)val;
                old = atomicCAS(addr, assumed, nv);
            } while (old != assumed);
            return (uint64_t)old;
        }
        case 0x18: { // AMOMINU.D
            unsigned long long old = *addr, assumed;
            do {
                assumed = old;
                unsigned long long nv = ((uint64_t)assumed < val) ? assumed : (unsigned long long)val;
                old = atomicCAS(addr, assumed, nv);
            } while (old != assumed);
            return (uint64_t)old;
        }
        case 0x1C: { // AMOMAXU.D
            unsigned long long old = *addr, assumed;
            do {
                assumed = old;
                unsigned long long nv = ((uint64_t)assumed > val) ? assumed : (unsigned long long)val;
                old = atomicCAS(addr, assumed, nv);
            } while (old != assumed);
            return (uint64_t)old;
        }
        default: return 0;
    }
}

// Execution return flags
static constexpr uint32_t EXEC_OK          = 0;
static constexpr uint32_t EXEC_FLUSH_TLB   = 1u << 0;
static constexpr uint32_t EXEC_FLUSH_ICACHE= 1u << 1;
static constexpr uint32_t EXEC_WFI         = 1u << 2;
static constexpr uint32_t EXEC_TRAP        = 1u << 3;

// Execute a single ALREADY-EXPANDED 32-bit RV64GC instruction (with original raw bits & len 2 or 4)
__device__ inline uint32_t rv64_exec_insn32(
    VmState* vm, CpuState* cpu, CpuTlb* tlb,
    uint32_t insn, uint32_t raw_insn, uint32_t ilen)
{
    uint32_t flags = EXEC_OK;
    if (insn == 0) {
        cpu_take_trap(vm, cpu, CAUSE_ILLEGAL_INST, raw_insn, false);
        return EXEC_TRAP;
    }

    uint32_t op  = insn & 0x7Fu;
    uint32_t rd  = (insn >> 7)  & 0x1Fu;
    uint32_t f3  = (insn >> 12) & 7u;
    uint32_t rs1 = (insn >> 15) & 0x1Fu;
    uint32_t rs2 = (insn >> 20) & 0x1Fu;
    uint32_t f7  = (insn >> 25) & 0x7Fu;

    uint64_t next_pc = cpu->pc + ilen;

    switch (op) {
        case 0x37: { // LUI
            if (rd) cpu->x[rd] = (uint64_t)rv_imm_u(insn);
            break;
        }
        case 0x17: { // AUIPC
            if (rd) cpu->x[rd] = cpu->pc + (uint64_t)rv_imm_u(insn);
            break;
        }
        case 0x6F: { // JAL
            int64_t off = rv_imm_j(insn);
            if (rd) cpu->x[rd] = next_pc;
            next_pc = cpu->pc + (uint64_t)off;
            break;
        }
        case 0x67: { // JALR
            if (f3 != 0) { cpu_take_trap(vm, cpu, CAUSE_ILLEGAL_INST, raw_insn, false); return EXEC_TRAP; }
            uint64_t base = cpu->x[rs1];
            int64_t off = rv_imm_i(insn);
            if (rd) cpu->x[rd] = next_pc;
            next_pc = (base + (uint64_t)off) & ~1ULL;
            break;
        }
        case 0x63: { // BRANCH
            uint64_t a = cpu->x[rs1], b = cpu->x[rs2];
            bool take = false;
            switch (f3) {
                case 0: take = (a == b); break;
                case 1: take = (a != b); break;
                case 4: take = ((int64_t)a < (int64_t)b); break;
                case 5: take = ((int64_t)a >= (int64_t)b); break;
                case 6: take = (a < b); break;
                case 7: take = (a >= b); break;
                default: cpu_take_trap(vm, cpu, CAUSE_ILLEGAL_INST, raw_insn, false); return EXEC_TRAP;
            }
            if (take) next_pc = cpu->pc + (uint64_t)rv_imm_b(insn);
            break;
        }
        case 0x03: { // LOAD
            uint64_t va = cpu->x[rs1] + (uint64_t)rv_imm_i(insn);
            uint32_t sz = 1u << (f3 & 3u);
            if (f3 == 7 || sz > 8) { cpu_take_trap(vm, cpu, CAUSE_ILLEGAL_INST, raw_insn, false); return EXEC_TRAP; }
            uint64_t val = 0, cause = 0, tval = 0;
            if (!vm_load(vm, cpu, tlb, va, sz, val, cause, tval)) {
                cpu_take_trap(vm, cpu, cause, tval, false);
                return EXEC_TRAP;
            }
            if (rd) {
                switch (f3) {
                    case 0: cpu->x[rd] = (uint64_t)(int64_t)(int8_t)val; break;
                    case 1: cpu->x[rd] = (uint64_t)(int64_t)(int16_t)val; break;
                    case 2: cpu->x[rd] = (uint64_t)(int64_t)(int32_t)val; break;
                    case 3: cpu->x[rd] = val; break;
                    case 4: cpu->x[rd] = val & 0xFFULL; break;
                    case 5: cpu->x[rd] = val & 0xFFFFULL; break;
                    case 6: cpu->x[rd] = val & 0xFFFFFFFFULL; break;
                }
            }
            break;
        }
        case 0x23: { // STORE
            uint64_t va = cpu->x[rs1] + (uint64_t)rv_imm_s(insn);
            if (f3 > 3) { cpu_take_trap(vm, cpu, CAUSE_ILLEGAL_INST, raw_insn, false); return EXEC_TRAP; }
            uint32_t sz = 1u << f3;
            uint64_t cause = 0, tval = 0;
            if (!vm_store(vm, cpu, tlb, va, sz, cpu->x[rs2], cause, tval)) {
                cpu_take_trap(vm, cpu, cause, tval, false);
                return EXEC_TRAP;
            }
            break;
        }
        case 0x13: { // OP-IMM
            uint64_t a = cpu->x[rs1];
            int64_t imm = rv_imm_i(insn);
            uint64_t res = 0;
            switch (f3) {
                case 0: res = a + (uint64_t)imm; break;
                case 2: res = ((int64_t)a < imm) ? 1ULL : 0ULL; break;
                case 3: res = (a < (uint64_t)imm) ? 1ULL : 0ULL; break;
                case 4: res = a ^ (uint64_t)imm; break;
                case 6: res = a | (uint64_t)imm; break;
                case 7: res = a & (uint64_t)imm; break;
                case 1: {
                    if ((insn >> 26) != 0) { cpu_take_trap(vm, cpu, CAUSE_ILLEGAL_INST, raw_insn, false); return EXEC_TRAP; }
                    res = a << ((insn >> 20) & 0x3Fu);
                    break;
                }
                case 5: {
                    uint32_t top = insn >> 26;
                    uint32_t sh  = (insn >> 20) & 0x3Fu;
                    if (top == 0x00) res = a >> sh;
                    else if (top == 0x10) res = (uint64_t)((int64_t)a >> sh);
                    else { cpu_take_trap(vm, cpu, CAUSE_ILLEGAL_INST, raw_insn, false); return EXEC_TRAP; }
                    break;
                }
            }
            if (rd) cpu->x[rd] = res;
            break;
        }
        case 0x1B: { // OP-IMM-32
            uint32_t a = (uint32_t)cpu->x[rs1];
            int32_t imm = (int32_t)rv_imm_i(insn);
            int32_t res = 0;
            switch (f3) {
                case 0: res = (int32_t)(a + (uint32_t)imm); break;
                case 1:
                    if (f7 != 0) { cpu_take_trap(vm, cpu, CAUSE_ILLEGAL_INST, raw_insn, false); return EXEC_TRAP; }
                    res = (int32_t)(a << (rs2 & 0x1Fu));
                    break;
                case 5:
                    if (f7 == 0x00) res = (int32_t)(a >> (rs2 & 0x1Fu));
                    else if (f7 == 0x20) res = (int32_t)a >> (rs2 & 0x1Fu);
                    else { cpu_take_trap(vm, cpu, CAUSE_ILLEGAL_INST, raw_insn, false); return EXEC_TRAP; }
                    break;
                default: cpu_take_trap(vm, cpu, CAUSE_ILLEGAL_INST, raw_insn, false); return EXEC_TRAP;
            }
            if (rd) cpu->x[rd] = (uint64_t)(int64_t)res;
            break;
        }
        case 0x33: { // OP (RV64I + RV64M)
            uint64_t a = cpu->x[rs1], b = cpu->x[rs2];
            uint64_t res = 0;
            if (f7 == 0x01) { // RV64M
                switch (f3) {
                    case 0: res = a * b; break;
                    case 1: res = (uint64_t)__mul64hi((long long)a, (long long)b); break;
                    case 2: { // MULHSU
                        uint64_t hi = __umul64hi(a, b);
                        if ((int64_t)a < 0) hi -= b;
                        res = hi;
                        break;
                    }
                    case 3: res = __umul64hi(a, b); break;
                    case 4: // DIV
                        if (b == 0) res = UINT64_MAX;
                        else if ((int64_t)a == INT64_MIN && (int64_t)b == -1) res = (uint64_t)INT64_MIN;
                        else res = (uint64_t)((int64_t)a / (int64_t)b);
                        break;
                    case 5: // DIVU
                        res = (b == 0) ? UINT64_MAX : (a / b);
                        break;
                    case 6: // REM
                        if (b == 0) res = a;
                        else if ((int64_t)a == INT64_MIN && (int64_t)b == -1) res = 0;
                        else res = (uint64_t)((int64_t)a % (int64_t)b);
                        break;
                    case 7: // REMU
                        res = (b == 0) ? a : (a % b);
                        break;
                }
            } else if (f7 == 0x00) {
                switch (f3) {
                    case 0: res = a + b; break;
                    case 1: res = a << (b & 0x3Fu); break;
                    case 2: res = ((int64_t)a < (int64_t)b) ? 1ULL : 0ULL; break;
                    case 3: res = (a < b) ? 1ULL : 0ULL; break;
                    case 4: res = a ^ b; break;
                    case 5: res = a >> (b & 0x3Fu); break;
                    case 6: res = a | b; break;
                    case 7: res = a & b; break;
                }
            } else if (f7 == 0x20) {
                if (f3 == 0) res = a - b;
                else if (f3 == 5) res = (uint64_t)((int64_t)a >> (b & 0x3Fu));
                else { cpu_take_trap(vm, cpu, CAUSE_ILLEGAL_INST, raw_insn, false); return EXEC_TRAP; }
            } else {
                cpu_take_trap(vm, cpu, CAUSE_ILLEGAL_INST, raw_insn, false);
                return EXEC_TRAP;
            }
            if (rd) cpu->x[rd] = res;
            break;
        }
        case 0x3B: { // OP-32 (RV64I + RV64M)
            uint32_t a = (uint32_t)cpu->x[rs1], b = (uint32_t)cpu->x[rs2];
            int32_t res = 0;
            if (f7 == 0x01) {
                switch (f3) {
                    case 0: res = (int32_t)(a * b); break;
                    case 4: // DIVW
                        if (b == 0) res = -1;
                        else if ((int32_t)a == INT32_MIN && (int32_t)b == -1) res = INT32_MIN;
                        else res = (int32_t)a / (int32_t)b;
                        break;
                    case 5: // DIVUW
                        res = (b == 0) ? -1 : (int32_t)(a / b);
                        break;
                    case 6: // REMW
                        if (b == 0) res = (int32_t)a;
                        else if ((int32_t)a == INT32_MIN && (int32_t)b == -1) res = 0;
                        else res = (int32_t)a % (int32_t)b;
                        break;
                    case 7: // REMUW
                        res = (b == 0) ? (int32_t)a : (int32_t)(a % b);
                        break;
                    default: cpu_take_trap(vm, cpu, CAUSE_ILLEGAL_INST, raw_insn, false); return EXEC_TRAP;
                }
            } else if (f7 == 0x00) {
                switch (f3) {
                    case 0: res = (int32_t)(a + b); break;
                    case 1: res = (int32_t)(a << (b & 0x1Fu)); break;
                    case 5: res = (int32_t)(a >> (b & 0x1Fu)); break;
                    default: cpu_take_trap(vm, cpu, CAUSE_ILLEGAL_INST, raw_insn, false); return EXEC_TRAP;
                }
            } else if (f7 == 0x20) {
                if (f3 == 0) res = (int32_t)(a - b);
                else if (f3 == 5) res = (int32_t)a >> (b & 0x1Fu);
                else { cpu_take_trap(vm, cpu, CAUSE_ILLEGAL_INST, raw_insn, false); return EXEC_TRAP; }
            } else {
                cpu_take_trap(vm, cpu, CAUSE_ILLEGAL_INST, raw_insn, false);
                return EXEC_TRAP;
            }
            if (rd) cpu->x[rd] = (uint64_t)(int64_t)res;
            break;
        }
        case 0x2F: { // RV64A (LR/SC + AMO — Hardware L2-Coherent Atomics!)
            uint32_t f5 = f7 >> 2;
            uint64_t va = cpu->x[rs1];
            uint32_t sz = (f3 == 2) ? 4u : (f3 == 3 ? 8u : 0u);
            if (sz == 0) { cpu_take_trap(vm, cpu, CAUSE_ILLEGAL_INST, raw_insn, false); return EXEC_TRAP; }
            if (va & (sz - 1)) {
                cpu_take_trap(vm, cpu, (f5 == 0x02) ? CAUSE_LOAD_MISALIGNED : CAUSE_STORE_MISALIGNED, va, false);
                return EXEC_TRAP;
            }
            uint64_t pa = 0, cause = 0;
            bool is_ram = false;
            uint32_t acc = (f5 == 0x02) ? ACC_LOAD : ACC_STORE;
            if (!mmu_translate_sw(vm, cpu, tlb, va, acc, pa, cause, is_ram)) {
                cpu_take_trap(vm, cpu, cause, va, false);
                return EXEC_TRAP;
            }
            if (!is_ram) {
                cpu_take_trap(vm, cpu, (f5 == 0x02) ? CAUSE_LOAD_ACCESS : CAUSE_STORE_ACCESS, va, false);
                return EXEC_TRAP;
            }
            uint64_t ram_off = pa - PHYS_RAM_BASE;
            void* ptr = vm->ram + ram_off;

            if (f5 == 0x02) { // LR.W / LR.D
                __threadfence();
                uint64_t val = (sz == 4) ? (uint64_t)(*(volatile uint32_t*)ptr)
                                         : (*(volatile uint64_t*)ptr);
                cpu->lr_addr = pa;
                cpu->lr_val  = val;
                cpu->lr_size = sz;
                if (rd) cpu->x[rd] = (sz == 4) ? (uint64_t)(int64_t)(int32_t)val : val;
            } else if (f5 == 0x03) { // SC.W / SC.D (True Hardware atomicCAS!)
                uint64_t fail = 1ULL;
                if (cpu->lr_size == sz && cpu->lr_addr == pa) {
                    if (sz == 4) {
                        uint32_t expected = (uint32_t)cpu->lr_val;
                        uint32_t desired  = (uint32_t)cpu->x[rs2];
                        uint32_t old = atomicCAS((uint32_t*)ptr, expected, desired);
                        if (old == expected) { fail = 0ULL; vm_smc_notify_write(vm, ram_off); }
                    } else {
                        unsigned long long expected = (unsigned long long)cpu->lr_val;
                        unsigned long long desired  = (unsigned long long)cpu->x[rs2];
                        unsigned long long old = atomicCAS((unsigned long long*)ptr, expected, desired);
                        if (old == expected) { fail = 0ULL; vm_smc_notify_write(vm, ram_off); }
                    }
                    __threadfence();
                }
                cpu->lr_size = 0;
                if (rd) cpu->x[rd] = fail;
            } else { // AMO*
                __threadfence();
                uint64_t old = (sz == 4)
                    ? (uint64_t)(int64_t)(int32_t)gpu_amo_op32((uint32_t*)ptr, f5, (uint32_t)cpu->x[rs2])
                    : gpu_amo_op64((unsigned long long*)ptr, f5, cpu->x[rs2]);
                __threadfence();
                vm_smc_notify_write(vm, ram_off);
                if (rd) cpu->x[rd] = old;
            }
            break;
        }
        case 0x0F: { // MISC-MEM (FENCE, FENCE.I)
            if (f3 == 0) {
                __threadfence();
            } else if (f3 == 1) {
                __threadfence();
                // Invalidate uop_cache in O(1) without flushing compiled JIT pages!
                atomicAdd(&vm->uop_epoch, 1u);
                flags |= EXEC_FLUSH_ICACHE;
            } else {
                cpu_take_trap(vm, cpu, CAUSE_ILLEGAL_INST, raw_insn, false);
                return EXEC_TRAP;
            }
            break;
        }
        case 0x07: { // LOAD-FP (FLW, FLD) + RVV 1.0 Vector Loads (f3 in {0,5,6,7})
            if (f3 == 0 || f3 == 5 || f3 == 6 || f3 == 7) {
                if (!rvv_exec_load(vm, cpu, tlb, insn, raw_insn)) return EXEC_TRAP;
                break;
            }
            if ((cpu->sstatus & MSTATUS_FS_MASK) == 0) {
                cpu_take_trap(vm, cpu, CAUSE_ILLEGAL_INST, raw_insn, false);
                return EXEC_TRAP;
            }
            uint64_t va = cpu->x[rs1] + (uint64_t)rv_imm_i(insn);
            uint32_t sz = (f3 == 2) ? 4u : (f3 == 3 ? 8u : 0u);
            if (sz == 0) { cpu_take_trap(vm, cpu, CAUSE_ILLEGAL_INST, raw_insn, false); return EXEC_TRAP; }
            uint64_t val = 0, cause = 0, tval = 0;
            if (!vm_load(vm, cpu, tlb, va, sz, val, cause, tval)) {
                cpu_take_trap(vm, cpu, cause, tval, false);
                return EXEC_TRAP;
            }
            cpu->f[rd] = (sz == 4) ? fp_box_f32((uint32_t)val) : val;
            fp_mark_dirty(cpu);
            break;
        }
        case 0x27: { // STORE-FP (FSW, FSD) + RVV 1.0 Vector Stores (f3 in {0,5,6,7})
            if (f3 == 0 || f3 == 5 || f3 == 6 || f3 == 7) {
                if (!rvv_exec_store(vm, cpu, tlb, insn, raw_insn)) return EXEC_TRAP;
                break;
            }
            if ((cpu->sstatus & MSTATUS_FS_MASK) == 0) {
                cpu_take_trap(vm, cpu, CAUSE_ILLEGAL_INST, raw_insn, false);
                return EXEC_TRAP;
            }
            uint64_t va = cpu->x[rs1] + (uint64_t)rv_imm_s(insn);
            uint32_t sz = (f3 == 2) ? 4u : (f3 == 3 ? 8u : 0u);
            if (sz == 0) { cpu_take_trap(vm, cpu, CAUSE_ILLEGAL_INST, raw_insn, false); return EXEC_TRAP; }
            uint64_t cause = 0, tval = 0;
            if (!vm_store(vm, cpu, tlb, va, sz, cpu->f[rs2], cause, tval)) {
                cpu_take_trap(vm, cpu, cause, tval, false);
                return EXEC_TRAP;
            }
            break;
        }
        case 0x57: { // RVV 1.0 OP-V (vsetvli/vsetivli/vsetvl + Vector Int/FP/Mask/Red ALU)
            if (!rvv_exec_opv(vm, cpu, insn, raw_insn)) return EXEC_TRAP;
            break;
        }
        case 0x43: // FMADD
        case 0x47: // FMSUB
        case 0x4B: // FNMSUB
        case 0x4F: { // FNMADD
            if ((cpu->sstatus & MSTATUS_FS_MASK) == 0) {
                cpu_take_trap(vm, cpu, CAUSE_ILLEGAL_INST, raw_insn, false);
                return EXEC_TRAP;
            }
            uint32_t fmt = (insn >> 25) & 3u;
            uint32_t rs3 = (insn >> 27) & 0x1Fu;
            uint32_t rm  = fp_resolve_rm(cpu, f3);
            if (fmt == 0) { // Single
                float a = fp_unbox_f32(cpu->f[rs1]);
                float b = fp_unbox_f32(cpu->f[rs2]);
                float c = fp_unbox_f32(cpu->f[rs3]);
                if (op == 0x47) c = -c;
                else if (op == 0x4B) a = -a;
                else if (op == 0x4F) { a = -a; c = -c; }
                cpu->f[rd] = fp_canon_f32(fp_fma_s(a, b, c, rm));
            } else if (fmt == 1) { // Double
                double a = fp_as_f64(cpu->f[rs1]);
                double b = fp_as_f64(cpu->f[rs2]);
                double c = fp_as_f64(cpu->f[rs3]);
                if (op == 0x47) c = -c;
                else if (op == 0x4B) a = -a;
                else if (op == 0x4F) { a = -a; c = -c; }
                cpu->f[rd] = fp_canon_f64(fp_fma_d(a, b, c, rm));
            } else {
                cpu_take_trap(vm, cpu, CAUSE_ILLEGAL_INST, raw_insn, false);
                return EXEC_TRAP;
            }
            fp_mark_dirty(cpu);
            break;
        }
        case 0x53: { // OP-FP (RV64F & RV64D)
            if ((cpu->sstatus & MSTATUS_FS_MASK) == 0) {
                cpu_take_trap(vm, cpu, CAUSE_ILLEGAL_INST, raw_insn, false);
                return EXEC_TRAP;
            }
            uint32_t rm = fp_resolve_rm(cpu, f3);
            switch (f7) {
                // Single-precision ALU
                case 0x00: cpu->f[rd] = fp_canon_f32(fp_add_s(fp_unbox_f32(cpu->f[rs1]), fp_unbox_f32(cpu->f[rs2]), rm)); fp_mark_dirty(cpu); break;
                case 0x04: cpu->f[rd] = fp_canon_f32(fp_sub_s(fp_unbox_f32(cpu->f[rs1]), fp_unbox_f32(cpu->f[rs2]), rm)); fp_mark_dirty(cpu); break;
                case 0x08: cpu->f[rd] = fp_canon_f32(fp_mul_s(fp_unbox_f32(cpu->f[rs1]), fp_unbox_f32(cpu->f[rs2]), rm)); fp_mark_dirty(cpu); break;
                case 0x0C: cpu->f[rd] = fp_canon_f32(fp_div_s(fp_unbox_f32(cpu->f[rs1]), fp_unbox_f32(cpu->f[rs2]), rm)); fp_mark_dirty(cpu); break;
                case 0x2C: cpu->f[rd] = fp_canon_f32(fp_sqrt_s(fp_unbox_f32(cpu->f[rs1]), rm)); fp_mark_dirty(cpu); break;
                case 0x10: { // FSGNJ.S
                    uint32_t a = fp_unbox_f32_bits(cpu->f[rs1]);
                    uint32_t b = fp_unbox_f32_bits(cpu->f[rs2]);
                    uint32_t s = (f3 == 0) ? (b & 0x80000000u) :
                                 (f3 == 1) ? ((~b) & 0x80000000u) : ((a ^ b) & 0x80000000u);
                    cpu->f[rd] = fp_box_f32((a & 0x7FFFFFFFu) | s);
                    fp_mark_dirty(cpu);
                    break;
                }
                case 0x14: // FMIN.S / FMAX.S
                    cpu->f[rd] = fp_minmax_s(cpu, cpu->f[rs1], cpu->f[rs2], f3 == 1);
                    fp_mark_dirty(cpu);
                    break;
                case 0x50: { // FEQ/FLT/FLE.S
                    uint32_t ba = fp_unbox_f32_bits(cpu->f[rs1]);
                    uint32_t bb = fp_unbox_f32_bits(cpu->f[rs2]);
                    bool na = fp_is_nan_f32(ba), nb = fp_is_nan_f32(bb);
                    uint64_t r = 0;
                    if (!na && !nb) {
                        float fa = __uint_as_float(ba), fb = __uint_as_float(bb);
                        if (f3 == 2) r = (fa == fb) ? 1ULL : 0ULL;
                        else if (f3 == 1) r = (fa < fb) ? 1ULL : 0ULL;
                        else if (f3 == 0) r = (fa <= fb) ? 1ULL : 0ULL;
                    } else if (f3 != 2 || fp_is_snan_f32(ba) || fp_is_snan_f32(bb)) {
                        cpu->fcsr |= FFLAG_NV;
                    }
                    if (rd) cpu->x[rd] = r;
                    break;
                }
                case 0x60: { // FCVT.{W,WU,L,LU}.S
                    uint32_t ba = fp_unbox_f32_bits(cpu->f[rs1]);
                    bool is_nan = fp_is_nan_f32(ba);
                    double da = (double)__uint_as_float(ba);
                    uint64_t r = 0;
                    if (rs2 == 0) r = fp_cvt_to_i32(cpu, da, is_nan, rm);
                    else if (rs2 == 1) r = fp_cvt_to_u32(cpu, da, is_nan, rm);
                    else if (rs2 == 2) r = fp_cvt_to_i64(cpu, da, is_nan, rm);
                    else if (rs2 == 3) r = fp_cvt_to_u64(cpu, da, is_nan, rm);
                    else { cpu_take_trap(vm, cpu, CAUSE_ILLEGAL_INST, raw_insn, false); return EXEC_TRAP; }
                    if (rd) cpu->x[rd] = r;
                    break;
                }
                case 0x68: { // FCVT.S.{W,WU,L,LU}
                    if (rs2 == 0) cpu->f[rd] = fp_cvt_i32_s((int32_t)cpu->x[rs1], rm);
                    else if (rs2 == 1) cpu->f[rd] = fp_cvt_u32_s((uint32_t)cpu->x[rs1], rm);
                    else if (rs2 == 2) cpu->f[rd] = fp_cvt_i64_s((int64_t)cpu->x[rs1], rm);
                    else if (rs2 == 3) cpu->f[rd] = fp_cvt_u64_s(cpu->x[rs1], rm);
                    else { cpu_take_trap(vm, cpu, CAUSE_ILLEGAL_INST, raw_insn, false); return EXEC_TRAP; }
                    fp_mark_dirty(cpu);
                    break;
                }
                case 0x70: // FMV.X.W / FCLASS.S
                    if (f3 == 0) { if (rd) cpu->x[rd] = (uint64_t)(int64_t)(int32_t)(uint32_t)cpu->f[rs1]; }
                    else if (f3 == 1) { if (rd) cpu->x[rd] = fp_class_s(cpu->f[rs1]); }
                    else { cpu_take_trap(vm, cpu, CAUSE_ILLEGAL_INST, raw_insn, false); return EXEC_TRAP; }
                    break;
                case 0x78: // FMV.W.X
                    cpu->f[rd] = fp_box_f32((uint32_t)cpu->x[rs1]);
                    fp_mark_dirty(cpu);
                    break;

                // Double-precision ALU
                case 0x01: cpu->f[rd] = fp_canon_f64(fp_add_d(fp_as_f64(cpu->f[rs1]), fp_as_f64(cpu->f[rs2]), rm)); fp_mark_dirty(cpu); break;
                case 0x05: cpu->f[rd] = fp_canon_f64(fp_sub_d(fp_as_f64(cpu->f[rs1]), fp_as_f64(cpu->f[rs2]), rm)); fp_mark_dirty(cpu); break;
                case 0x09: cpu->f[rd] = fp_canon_f64(fp_mul_d(fp_as_f64(cpu->f[rs1]), fp_as_f64(cpu->f[rs2]), rm)); fp_mark_dirty(cpu); break;
                case 0x0D: cpu->f[rd] = fp_canon_f64(fp_div_d(fp_as_f64(cpu->f[rs1]), fp_as_f64(cpu->f[rs2]), rm)); fp_mark_dirty(cpu); break;
                case 0x2D: cpu->f[rd] = fp_canon_f64(fp_sqrt_d(fp_as_f64(cpu->f[rs1]), rm)); fp_mark_dirty(cpu); break;
                case 0x11: { // FSGNJ.D
                    uint64_t a = cpu->f[rs1], b = cpu->f[rs2];
                    uint64_t s = (f3 == 0) ? (b & (1ULL << 63)) :
                                 (f3 == 1) ? ((~b) & (1ULL << 63)) : ((a ^ b) & (1ULL << 63));
                    cpu->f[rd] = (a & ~(1ULL << 63)) | s;
                    fp_mark_dirty(cpu);
                    break;
                }
                case 0x15: // FMIN.D / FMAX.D
                    cpu->f[rd] = fp_minmax_d(cpu, cpu->f[rs1], cpu->f[rs2], f3 == 1);
                    fp_mark_dirty(cpu);
                    break;
                case 0x20: { // FCVT.S.D
                    double d = fp_as_f64(cpu->f[rs1]);
                    float f;
                    switch (rm) {
                        case 1: f = __double2float_rz(d); break;
                        case 2: f = __double2float_rd(d); break;
                        case 3: f = __double2float_ru(d); break;
                        default: f = __double2float_rn(d); break;
                    }
                    cpu->f[rd] = fp_canon_f32(f);
                    fp_mark_dirty(cpu);
                    break;
                }
                case 0x21: { // FCVT.D.S
                    float f = fp_unbox_f32(cpu->f[rs1]);
                    cpu->f[rd] = fp_canon_f64((double)f);
                    fp_mark_dirty(cpu);
                    break;
                }
                case 0x51: { // FEQ/FLT/FLE.D
                    uint64_t ba = cpu->f[rs1], bb = cpu->f[rs2];
                    bool na = fp_is_nan_f64(ba), nb = fp_is_nan_f64(bb);
                    uint64_t r = 0;
                    if (!na && !nb) {
                        double da = fp_as_f64(ba), db = fp_as_f64(bb);
                        if (f3 == 2) r = (da == db) ? 1ULL : 0ULL;
                        else if (f3 == 1) r = (da < db) ? 1ULL : 0ULL;
                        else if (f3 == 0) r = (da <= db) ? 1ULL : 0ULL;
                    } else if (f3 != 2 || fp_is_snan_f64(ba) || fp_is_snan_f64(bb)) {
                        cpu->fcsr |= FFLAG_NV;
                    }
                    if (rd) cpu->x[rd] = r;
                    break;
                }
                case 0x61: { // FCVT.{W,WU,L,LU}.D
                    uint64_t ba = cpu->f[rs1];
                    bool is_nan = fp_is_nan_f64(ba);
                    double da = fp_as_f64(ba);
                    uint64_t r = 0;
                    if (rs2 == 0) r = fp_cvt_to_i32(cpu, da, is_nan, rm);
                    else if (rs2 == 1) r = fp_cvt_to_u32(cpu, da, is_nan, rm);
                    else if (rs2 == 2) r = fp_cvt_to_i64(cpu, da, is_nan, rm);
                    else if (rs2 == 3) r = fp_cvt_to_u64(cpu, da, is_nan, rm);
                    else { cpu_take_trap(vm, cpu, CAUSE_ILLEGAL_INST, raw_insn, false); return EXEC_TRAP; }
                    if (rd) cpu->x[rd] = r;
                    break;
                }
                case 0x69: { // FCVT.D.{W,WU,L,LU}
                    if (rs2 == 0) cpu->f[rd] = (uint64_t)__double_as_longlong((double)(int32_t)cpu->x[rs1]);
                    else if (rs2 == 1) cpu->f[rd] = (uint64_t)__double_as_longlong((double)(uint32_t)cpu->x[rs1]);
                    else if (rs2 == 2) cpu->f[rd] = fp_cvt_i64_d((int64_t)cpu->x[rs1], rm);
                    else if (rs2 == 3) cpu->f[rd] = fp_cvt_u64_d(cpu->x[rs1], rm);
                    else { cpu_take_trap(vm, cpu, CAUSE_ILLEGAL_INST, raw_insn, false); return EXEC_TRAP; }
                    fp_mark_dirty(cpu);
                    break;
                }
                case 0x71: // FMV.X.D / FCLASS.D
                    if (f3 == 0) { if (rd) cpu->x[rd] = cpu->f[rs1]; }
                    else if (f3 == 1) { if (rd) cpu->x[rd] = fp_class_d(cpu->f[rs1]); }
                    else { cpu_take_trap(vm, cpu, CAUSE_ILLEGAL_INST, raw_insn, false); return EXEC_TRAP; }
                    break;
                case 0x79: // FMV.D.X
                    cpu->f[rd] = cpu->x[rs1];
                    fp_mark_dirty(cpu);
                    break;
                default:
                    cpu_take_trap(vm, cpu, CAUSE_ILLEGAL_INST, raw_insn, false);
                    return EXEC_TRAP;
            }
            break;
        }
        case 0x73: { // SYSTEM
            if (f3 == 0) {
                if (insn == 0x00000073u) { // ECALL
                    if (vm->linux_sbi_mode && cpu->priv == PRIV_S) {
                        sbi_handle_ecall(vm, cpu, tlb);
                    } else {
                        uint64_t c = (cpu->priv == PRIV_U) ? CAUSE_ECALL_U :
                                     (cpu->priv == PRIV_S) ? CAUSE_ECALL_S : CAUSE_ECALL_M;
                        cpu_take_trap(vm, cpu, c, 0, false);
                        return EXEC_TRAP;
                    }
                } else if (insn == 0x00100073u) { // EBREAK
                    cpu_take_trap(vm, cpu, CAUSE_BREAKPOINT, cpu->pc, false);
                    return EXEC_TRAP;
                } else if (insn == 0x10200073u) { // SRET
                    if (cpu->priv < PRIV_S) {
                        cpu_take_trap(vm, cpu, CAUSE_ILLEGAL_INST, raw_insn, false);
                        return EXEC_TRAP;
                    }
                    uint64_t spp  = (cpu->sstatus >> 8) & 1ULL;
                    uint64_t spie = (cpu->sstatus >> 5) & 1ULL;
                    cpu->sstatus  = (cpu->sstatus & ~(MSTATUS_SIE | MSTATUS_SPIE | MSTATUS_SPP))
                                  | (spie << 1) | MSTATUS_SPIE;
                    cpu->priv     = (uint32_t)spp;
                    cpu->lr_size  = 0;
                    next_pc       = cpu->sepc;
                } else if (insn == 0x30200073u) { // MRET
                    if (cpu->priv < PRIV_M) {
                        cpu_take_trap(vm, cpu, CAUSE_ILLEGAL_INST, raw_insn, false);
                        return EXEC_TRAP;
                    }
                    uint64_t mpp  = (cpu->mstatus >> MSTATUS_MPP_SHIFT) & 3ULL;
                    uint64_t mpie = (cpu->mstatus >> 7) & 1ULL;
                    cpu->mstatus  = (cpu->mstatus & ~(MSTATUS_MIE | MSTATUS_MPIE | MSTATUS_MPP_MASK))
                                  | (mpie << 3) | MSTATUS_MPIE;
                    cpu->priv     = (uint32_t)mpp;
                    cpu->lr_size  = 0;
                    next_pc       = cpu->mepc;
                } else if (insn == 0x10500073u) { // WFI
                    if (cpu->priv < PRIV_S) {
                        cpu_take_trap(vm, cpu, CAUSE_ILLEGAL_INST, raw_insn, false);
                        return EXEC_TRAP;
                    }
                    // Only park in WFI if no enabled interrupt is currently pending (Dekker fence!)
                    uint64_t mip = cpu_get_mip(vm, cpu);
                    if ((mip & cpu->sie) == 0) {
                        atomicExch(&vm->cpus[cpu->hart_id].state, HART_WFI);
                        __threadfence();
                        if ((cpu_get_mip(vm, cpu) & cpu->sie) != 0) {
                            atomicExch(&vm->cpus[cpu->hart_id].state, HART_RUNNING);
                        } else {
                            cpu->state = HART_WFI;
                            flags |= EXEC_WFI;
                        }
                    }
                } else if (f7 == 0x09) { // SFENCE.VMA
                    if (cpu->priv < PRIV_S) {
                        cpu_take_trap(vm, cpu, CAUSE_ILLEGAL_INST, raw_insn, false);
                        return EXEC_TRAP;
                    }
                    if (tlb) sw_tlb_flush_all(tlb);
                    if (vm->jit_tlb_epoch) {
                        vm->jit_tlb_epoch[cpu->hart_id * 2 + 0] = 0ULL;
                        vm->jit_tlb_epoch[cpu->hart_id * 2 + 1] = 0ULL;
                    }
                    flags |= EXEC_FLUSH_TLB;
                } else {
                    cpu_take_trap(vm, cpu, CAUSE_ILLEGAL_INST, raw_insn, false);
                    return EXEC_TRAP;
                }
            } else { // CSR instructions
                uint32_t csr = (insn >> 20) & 0xFFFu;
                bool is_imm  = (f3 & 4u) != 0;
                uint32_t sub = f3 & 3u;
                uint64_t src = is_imm ? (uint64_t)rs1 : cpu->x[rs1];
                uint64_t old = 0;

                if (sub == 1) { // CSRRW / CSRRWI
                    if (rd != 0) {
                        if (!csr_read(vm, cpu, csr, old)) {
                            cpu_take_trap(vm, cpu, CAUSE_ILLEGAL_INST, raw_insn, false);
                            return EXEC_TRAP;
                        }
                    }
                    bool fl = false;
                    if (!csr_write(vm, cpu, tlb, csr, src, fl)) {
                        cpu_take_trap(vm, cpu, CAUSE_ILLEGAL_INST, raw_insn, false);
                        return EXEC_TRAP;
                    }
                    if (fl) flags |= EXEC_FLUSH_TLB;
                    if (rd != 0) cpu->x[rd] = old;
                } else if (sub == 2 || sub == 3) { // CSRRS / CSRRC / I
                    if (!csr_read(vm, cpu, csr, old)) {
                        cpu_take_trap(vm, cpu, CAUSE_ILLEGAL_INST, raw_insn, false);
                        return EXEC_TRAP;
                    }
                    if (rs1 != 0) {
                        uint64_t nw = (sub == 2) ? (old | src) : (old & ~src);
                        bool fl = false;
                        if (!csr_write(vm, cpu, tlb, csr, nw, fl)) {
                            cpu_take_trap(vm, cpu, CAUSE_ILLEGAL_INST, raw_insn, false);
                            return EXEC_TRAP;
                        }
                        if (fl) flags |= EXEC_FLUSH_TLB;
                    }
                    if (rd != 0) cpu->x[rd] = old;
                } else {
                    cpu_take_trap(vm, cpu, CAUSE_ILLEGAL_INST, raw_insn, false);
                    return EXEC_TRAP;
                }
            }
            break;
        }
        default:
            cpu_take_trap(vm, cpu, CAUSE_ILLEGAL_INST, raw_insn, false);
            return EXEC_TRAP;
    }

    cpu->x[0] = 0;
    cpu->pc = next_pc;
    cpu->instret++;
    cpu->cycles++;
    return flags;
}

#endif // __CUDA_ARCH__

} // namespace gpuvm
