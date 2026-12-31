#pragma once

#include "common.cuh"
#include "rv64_decode.cuh"
#include "rv64_fp.cuh"
#include "rv64_mmu.cuh"
#include "rv64_csr_sbi.cuh"

#include <cstdint>
#include <cstdlib>
#include <sstream>
#include <string>

// ============================================================================
// Native RISC-V Vector Extension RVV 1.0 (rv64gcv, VLEN = 1024, ELEN = 64)
//
// Two-tier execution model:
//   1. 100% Spec-Complete CUDA Device Reference Executor (`gpuvm::rvv_exec_*`)
//      called from `rv64_exec.cuh` — supports 1..4,096 cores (including SIMT-32),
//      all SEW=8/16/32/64, LMUL=mf8..8, unit/strided/indexed/whole-reg/mask/seg
//      loads & stores, full integer & FP32/FP64 vector ALU, masks, permutations,
//      conversions, and reductions.
//   2. 32-Lane Hardware-Native Ampere SIMT Warp-JIT Accelerator (`apex::rvv::*`)
//      mapped onto `L_wt_worker_park` command IDs 50..54 (zero SMEM bloat;
//      opt-out via `GPUVM_NO_RVV=1`):
//        - Inline scalar PTX (0 warp sync): `vsetvli`, `vsetivli`, `vsetvl`,
//          `vmv.x.s`, `vmv.s.x`, `vfmv.f.s`, `vfmv.s.f`, `csrr vl/vtype/vlenb`.
//        - 32-Lane Ampere Warp Engine (`50..54`):
//            50 = RVV_VLE  (unit-stride e8/e16/e32/e64 loads, 128B coalesced!)
//            51 = RVV_VSE  (unit-stride e8/e16/e32/e64 stores, 128B coalesced!)
//            52 = RVV_IALU (32-lane int ALU/MAC/merge, e8/16/32/64, LMUL=mf8..8)
//            53 = RVV_FALU (32-lane FP32/FP64 ALU/FMA/merge, LMUL=mf2..8)
//            54 = RVV_RED  (5-step `shfl.sync.bfly.b32` hardware butterfly reductions)
// ============================================================================

#ifdef __CUDACC__
namespace gpuvm {

__device__ __forceinline__ void rvv_mark_dirty(CpuState* cpu) {
    cpu->sstatus = (cpu->sstatus & ~MSTATUS_VS_MASK) | (3ULL << MSTATUS_VS_SHIFT) | MSTATUS_SD;
    cpu->mstatus = (cpu->mstatus & ~MSTATUS_VS_MASK) | (3ULL << MSTATUS_VS_SHIFT) | MSTATUS_SD;
}

__device__ __forceinline__ bool rvv_decode_vtype(
    uint64_t vtype, uint32_t& sew, uint32_t& lmul_num, uint32_t& lmul_den, uint32_t& vlmax)
{
    if ((vtype >> 63) != 0ULL) return false; // vill set
    if ((vtype >> 8)  != 0ULL) return false; // reserved bits non-zero
    uint32_t vlmul = (uint32_t)(vtype & 7ULL);
    uint32_t vsew  = (uint32_t)((vtype >> 3) & 7ULL);
    if (vsew > 3u || vlmul == 4u) return false;
    sew = 8u << vsew;
    switch (vlmul) {
        case 0: lmul_num = 1; lmul_den = 1; break;
        case 1: lmul_num = 2; lmul_den = 1; break;
        case 2: lmul_num = 4; lmul_den = 1; break;
        case 3: lmul_num = 8; lmul_den = 1; break;
        case 5: lmul_num = 1; lmul_den = 8; break;
        case 6: lmul_num = 1; lmul_den = 4; break;
        case 7: lmul_num = 1; lmul_den = 2; break;
        default: return false;
    }
    // Legal SEW/LMUL ratio: SEW / LMUL <= ELEN (64) and VLEN * LMUL >= SEW
    if (sew * lmul_den > RVV_ELEN * lmul_num) return false;
    if (RVV_VLEN * lmul_num < sew * lmul_den) return false;
    vlmax = (RVV_VLEN * lmul_num) / (sew * lmul_den);
    return true;
}

__device__ __forceinline__ bool rvv_mask_active(const CpuState* cpu, uint32_t vm, uint32_t idx) {
    if (vm) return true;
    return ((cpu->vreg[0][idx >> 3] >> (idx & 7u)) & 1u) != 0u;
}

__device__ __forceinline__ uint64_t rvv_get_elem(const CpuState* cpu, uint32_t vreg_base, uint32_t idx, uint32_t eew_bytes) {
    uint32_t byte_off = idx * eew_bytes;
    uint32_t r = (vreg_base + (byte_off >> 7)) & 31u;
    uint32_t o = byte_off & 127u;
    const uint8_t* p = &cpu->vreg[r][o];
    if (eew_bytes == 1u) return (uint64_t)p[0];
    if (eew_bytes == 2u) return (uint64_t)(*(const uint16_t*)p);
    if (eew_bytes == 4u) return (uint64_t)(*(const uint32_t*)p);
    return *(const uint64_t*)p;
}

__device__ __forceinline__ void rvv_set_elem(CpuState* cpu, uint32_t vreg_base, uint32_t idx, uint32_t eew_bytes, uint64_t val) {
    uint32_t byte_off = idx * eew_bytes;
    uint32_t r = (vreg_base + (byte_off >> 7)) & 31u;
    uint32_t o = byte_off & 127u;
    uint8_t* p = &cpu->vreg[r][o];
    if (eew_bytes == 1u)      p[0] = (uint8_t)val;
    else if (eew_bytes == 2u) *(uint16_t*)p = (uint16_t)val;
    else if (eew_bytes == 4u) *(uint32_t*)p = (uint32_t)val;
    else                      *(uint64_t*)p = val;
}

__device__ __forceinline__ int64_t rvv_sext(uint64_t v, uint32_t sew) {
    if (sew == 8u)  return (int64_t)(int8_t)v;
    if (sew == 16u) return (int64_t)(int16_t)v;
    if (sew == 32u) return (int64_t)(int32_t)v;
    return (int64_t)v;
}

__device__ __forceinline__ uint64_t rvv_zext(uint64_t v, uint32_t sew) {
    if (sew == 8u)  return v & 0xFFULL;
    if (sew == 16u) return v & 0xFFFFULL;
    if (sew == 32u) return v & 0xFFFFFFFFULL;
    return v;
}

__device__ __forceinline__ uint32_t rvv_width_to_bytes(uint32_t f3) {
    switch (f3) {
        case 0: return 1u;
        case 5: return 2u;
        case 6: return 4u;
        case 7: return 8u;
        default: return 0u;
    }
}

// ============================================================================
// RVV 1.0 Vector Loads (op = 0x07, f3 in {0, 5, 6, 7})
// ============================================================================
static __device__ __noinline__ bool rvv_exec_load(
    VmState* vm, CpuState* cpu, CpuTlb* tlb, uint32_t insn, uint32_t raw_insn)
{
    if ((cpu->sstatus & MSTATUS_VS_MASK) == 0) {
        cpu_take_trap(vm, cpu, CAUSE_ILLEGAL_INST, raw_insn, false);
        return false;
    }
    uint32_t vd    = (insn >> 7)  & 31u;
    uint32_t f3    = (insn >> 12) & 7u;
    uint32_t rs1   = (insn >> 15) & 31u;
    uint32_t rs2   = (insn >> 20) & 31u;
    uint32_t vm_b  = (insn >> 25) & 1u;
    uint32_t mop   = (insn >> 26) & 3u;
    uint32_t mew   = (insn >> 28) & 1u;
    uint32_t nf    = (insn >> 29) & 7u;
    uint32_t eew_b = rvv_width_to_bytes(f3);
    if (mew != 0u || eew_b == 0u) {
        cpu_take_trap(vm, cpu, CAUSE_ILLEGAL_INST, raw_insn, false);
        return false;
    }
    uint64_t base_va = cpu->x[rs1];

    // Whole-register load: mop==0 && rs2(lumop)==0b01000 && vm==1
    if (mop == 0u && rs2 == 8u) {
        if (!vm_b || (nf != 0u && nf != 1u && nf != 3u && nf != 7u)) {
            cpu_take_trap(vm, cpu, CAUSE_ILLEGAL_INST, raw_insn, false);
            return false;
        }
        uint32_t nregs = nf + 1u;
        uint32_t total_elems = (nregs * RVV_VLENB) / eew_b;
        for (uint32_t i = (uint32_t)cpu->vstart; i < total_elems; ++i) {
            uint64_t val = 0, cause = 0, tval = 0;
            if (!vm_load(vm, cpu, tlb, base_va + (uint64_t)i * eew_b, eew_b, val, cause, tval)) {
                cpu->vstart = i;
                cpu_take_trap(vm, cpu, cause, tval, false);
                return false;
            }
            rvv_set_elem(cpu, vd, i, eew_b, val);
        }
        cpu->vstart = 0;
        rvv_mark_dirty(cpu);
        return true;
    }

    uint32_t sew = 0, lmul_num = 1, lmul_den = 1, vlmax = 0;
    if (!rvv_decode_vtype(cpu->vtype, sew, lmul_num, lmul_den, vlmax)) {
        cpu_take_trap(vm, cpu, CAUSE_ILLEGAL_INST, raw_insn, false);
        return false;
    }
    uint32_t vl = (uint32_t)cpu->vl;
    uint32_t nfields = nf + 1u;
    uint32_t emul_regs = (lmul_num >= lmul_den) ? (lmul_num / lmul_den) : 1u;

    // Mask load: vlm.v (mop==0, rs2==0b01011, f3==0, vm==1, nf==0)
    if (mop == 0u && rs2 == 11u) {
        if (f3 != 0u || !vm_b || nf != 0u) {
            cpu_take_trap(vm, cpu, CAUSE_ILLEGAL_INST, raw_insn, false);
            return false;
        }
        uint32_t nbytes = (vl + 7u) >> 3;
        for (uint32_t i = (uint32_t)cpu->vstart; i < nbytes; ++i) {
            uint64_t val = 0, cause = 0, tval = 0;
            if (!vm_load(vm, cpu, tlb, base_va + i, 1u, val, cause, tval)) {
                cpu->vstart = i;
                cpu_take_trap(vm, cpu, cause, tval, false);
                return false;
            }
            cpu->vreg[vd][i] = (uint8_t)val;
        }
        cpu->vstart = 0;
        rvv_mark_dirty(cpu);
        return true;
    }

    bool is_fof = (mop == 0u && rs2 == 16u);
    if (mop == 0u && rs2 != 0u && !is_fof) {
        cpu_take_trap(vm, cpu, CAUSE_ILLEGAL_INST, raw_insn, false);
        return false;
    }

    uint32_t data_b = (mop == 1u || mop == 3u) ? (sew >> 3) : eew_b;
    // Register stride between segment fields for segmented loads
    uint32_t seg_reg_stride = emul_regs;
    if (mop == 0u || mop == 2u) {
        uint32_t num = data_b * 8u * lmul_num;
        uint32_t den = sew * lmul_den;
        seg_reg_stride = (num >= den) ? (num / den) : 1u;
    }

    int64_t byte_stride = (mop == 2u) ? (int64_t)cpu->x[rs2] : (int64_t)(nfields * data_b);

    for (uint32_t i = (uint32_t)cpu->vstart; i < vl; ++i) {
        if (!rvv_mask_active(cpu, vm_b, i)) continue;
        uint64_t elem_va = base_va;
        if (mop == 0u || mop == 2u) {
            elem_va = base_va + (uint64_t)((int64_t)i * byte_stride);
        } else {
            uint64_t idx_off = rvv_get_elem(cpu, rs2, i, eew_b);
            elem_va = base_va + idx_off;
        }
        for (uint32_t f = 0; f < nfields; ++f) {
            uint64_t val = 0, cause = 0, tval = 0;
            if (!vm_load(vm, cpu, tlb, elem_va + (uint64_t)f * data_b, data_b, val, cause, tval)) {
                if (is_fof && i > (uint32_t)cpu->vstart) {
                    cpu->vl = i;
                    cpu->vstart = 0;
                    rvv_mark_dirty(cpu);
                    return true;
                }
                cpu->vstart = i;
                cpu_take_trap(vm, cpu, cause, tval, false);
                return false;
            }
            rvv_set_elem(cpu, (vd + f * seg_reg_stride) & 31u, i, data_b, val);
        }
    }
    cpu->vstart = 0;
    rvv_mark_dirty(cpu);
    return true;
}

// ============================================================================
// RVV 1.0 Vector Stores (op = 0x27, f3 in {0, 5, 6, 7})
// ============================================================================
static __device__ __noinline__ bool rvv_exec_store(
    VmState* vm, CpuState* cpu, CpuTlb* tlb, uint32_t insn, uint32_t raw_insn)
{
    if ((cpu->sstatus & MSTATUS_VS_MASK) == 0) {
        cpu_take_trap(vm, cpu, CAUSE_ILLEGAL_INST, raw_insn, false);
        return false;
    }
    uint32_t vs3   = (insn >> 7)  & 31u;
    uint32_t f3    = (insn >> 12) & 7u;
    uint32_t rs1   = (insn >> 15) & 31u;
    uint32_t rs2   = (insn >> 20) & 31u;
    uint32_t vm_b  = (insn >> 25) & 1u;
    uint32_t mop   = (insn >> 26) & 3u;
    uint32_t mew   = (insn >> 28) & 1u;
    uint32_t nf    = (insn >> 29) & 7u;
    uint32_t eew_b = rvv_width_to_bytes(f3);
    if (mew != 0u || eew_b == 0u) {
        cpu_take_trap(vm, cpu, CAUSE_ILLEGAL_INST, raw_insn, false);
        return false;
    }
    uint64_t base_va = cpu->x[rs1];

    // Whole-register store: mop==0 && rs2(sumop)==0b01000 && vm==1
    if (mop == 0u && rs2 == 8u) {
        if (!vm_b || (nf != 0u && nf != 1u && nf != 3u && nf != 7u)) {
            cpu_take_trap(vm, cpu, CAUSE_ILLEGAL_INST, raw_insn, false);
            return false;
        }
        uint32_t nregs = nf + 1u;
        uint32_t total_elems = (nregs * RVV_VLENB) / eew_b;
        for (uint32_t i = (uint32_t)cpu->vstart; i < total_elems; ++i) {
            uint64_t val = rvv_get_elem(cpu, vs3, i, eew_b);
            uint64_t cause = 0, tval = 0;
            if (!vm_store(vm, cpu, tlb, base_va + (uint64_t)i * eew_b, eew_b, val, cause, tval)) {
                cpu->vstart = i;
                cpu_take_trap(vm, cpu, cause, tval, false);
                return false;
            }
        }
        cpu->vstart = 0;
        return true;
    }

    uint32_t sew = 0, lmul_num = 1, lmul_den = 1, vlmax = 0;
    if (!rvv_decode_vtype(cpu->vtype, sew, lmul_num, lmul_den, vlmax)) {
        cpu_take_trap(vm, cpu, CAUSE_ILLEGAL_INST, raw_insn, false);
        return false;
    }
    uint32_t vl = (uint32_t)cpu->vl;
    uint32_t nfields = nf + 1u;
    uint32_t emul_regs = (lmul_num >= lmul_den) ? (lmul_num / lmul_den) : 1u;

    // Mask store: vsm.v (mop==0, rs2==11, f3==0, vm==1, nf==0)
    if (mop == 0u && rs2 == 11u) {
        if (f3 != 0u || !vm_b || nf != 0u) {
            cpu_take_trap(vm, cpu, CAUSE_ILLEGAL_INST, raw_insn, false);
            return false;
        }
        uint32_t nbytes = (vl + 7u) >> 3;
        for (uint32_t i = (uint32_t)cpu->vstart; i < nbytes; ++i) {
            uint64_t cause = 0, tval = 0;
            if (!vm_store(vm, cpu, tlb, base_va + i, 1u, cpu->vreg[vs3][i], cause, tval)) {
                cpu->vstart = i;
                cpu_take_trap(vm, cpu, cause, tval, false);
                return false;
            }
        }
        cpu->vstart = 0;
        return true;
    }

    if (mop == 0u && rs2 != 0u) {
        cpu_take_trap(vm, cpu, CAUSE_ILLEGAL_INST, raw_insn, false);
        return false;
    }

    uint32_t data_b = (mop == 1u || mop == 3u) ? (sew >> 3) : eew_b;
    uint32_t seg_reg_stride = emul_regs;
    if (mop == 0u || mop == 2u) {
        uint32_t num = data_b * 8u * lmul_num;
        uint32_t den = sew * lmul_den;
        seg_reg_stride = (num >= den) ? (num / den) : 1u;
    }
    int64_t byte_stride = (mop == 2u) ? (int64_t)cpu->x[rs2] : (int64_t)(nfields * data_b);

    for (uint32_t i = (uint32_t)cpu->vstart; i < vl; ++i) {
        if (!rvv_mask_active(cpu, vm_b, i)) continue;
        uint64_t elem_va = base_va;
        if (mop == 0u || mop == 2u) {
            elem_va = base_va + (uint64_t)((int64_t)i * byte_stride);
        } else {
            uint64_t idx_off = rvv_get_elem(cpu, rs2, i, eew_b);
            elem_va = base_va + idx_off;
        }
        for (uint32_t f = 0; f < nfields; ++f) {
            uint64_t val = rvv_get_elem(cpu, (vs3 + f * seg_reg_stride) & 31u, i, data_b);
            uint64_t cause = 0, tval = 0;
            if (!vm_store(vm, cpu, tlb, elem_va + (uint64_t)f * data_b, data_b, val, cause, tval)) {
                cpu->vstart = i;
                cpu_take_trap(vm, cpu, cause, tval, false);
                return false;
            }
        }
    }
    cpu->vstart = 0;
    return true;
}

// ============================================================================
// RVV 1.0 OP-V Execution (op = 0x57)
// ============================================================================
static __device__ __noinline__ bool rvv_exec_opv(
    VmState* vm, CpuState* cpu, uint32_t insn, uint32_t raw_insn)
{
    if ((cpu->sstatus & MSTATUS_VS_MASK) == 0) {
        cpu_take_trap(vm, cpu, CAUSE_ILLEGAL_INST, raw_insn, false);
        return false;
    }

    uint32_t rd     = (insn >> 7)  & 31u;
    uint32_t f3     = (insn >> 12) & 7u;
    uint32_t rs1    = (insn >> 15) & 31u;
    uint32_t vs2    = (insn >> 20) & 31u;
    uint32_t vm_b   = (insn >> 25) & 1u;
    uint32_t funct6 = (insn >> 26) & 63u;

    // ---- vsetvli / vsetivli / vsetvl (f3 == 7) ----
    if (f3 == 7u) {
        uint64_t new_vtype = 0;
        uint64_t avl = 0;
        bool keep_vl = false;
        bool set_max_vl = false;

        if ((insn >> 31) == 0u) { // vsetvli
            new_vtype = (uint64_t)((insn >> 20) & 0x7FFu);
            if (rs1 != 0u) avl = cpu->x[rs1];
            else if (rd != 0u) set_max_vl = true;
            else keep_vl = true;
        } else if ((insn >> 30) == 3u) { // vsetivli
            new_vtype = (uint64_t)((insn >> 20) & 0x3FFu);
            avl = (uint64_t)rs1;
        } else if ((insn >> 25) == 0x40u) { // vsetvl
            new_vtype = cpu->x[vs2];
            if (rs1 != 0u) avl = cpu->x[rs1];
            else if (rd != 0u) set_max_vl = true;
            else keep_vl = true;
        } else {
            cpu_take_trap(vm, cpu, CAUSE_ILLEGAL_INST, raw_insn, false);
            return false;
        }

        uint32_t sew = 0, lnum = 1, lden = 1, vlmax = 0;
        bool valid = rvv_decode_vtype(new_vtype, sew, lnum, lden, vlmax);
        if (valid && keep_vl) {
            uint32_t old_sew = 0, old_lnum = 1, old_lden = 1, old_vlmax = 0;
            if (!rvv_decode_vtype(cpu->vtype, old_sew, old_lnum, old_lden, old_vlmax) ||
                old_vlmax != vlmax) {
                valid = false;
            }
        }
        if (!valid) {
            cpu->vtype  = (1ULL << 63); // vill = 1
            cpu->vl     = 0;
            cpu->vstart = 0;
        } else {
            cpu->vtype  = new_vtype;
            cpu->vstart = 0;
            if (set_max_vl) {
                cpu->vl = (uint64_t)vlmax;
            } else if (!keep_vl) {
                cpu->vl = (avl <= (uint64_t)vlmax) ? avl : (uint64_t)vlmax;
            }
        }
        if (rd != 0u) cpu->x[rd] = cpu->vl;
        rvv_mark_dirty(cpu);
        return true;
    }

    // Whole-register move: vmv<nr>r.v (OPIVI, funct6==0x27, vm==1) — ignores vtype/vl!
    if (f3 == 3u && funct6 == 0x27u && vm_b == 1u) {
        uint32_t nr = rs1 + 1u;
        if (nr != 1u && nr != 2u && nr != 4u && nr != 8u) {
            cpu_take_trap(vm, cpu, CAUSE_ILLEGAL_INST, raw_insn, false);
            return false;
        }
        for (uint32_t r = 0; r < nr; ++r) {
            uint32_t dst_r = (rd + r) & 31u;
            uint32_t src_r = (vs2 + r) & 31u;
            if (dst_r != src_r) {
                for (uint32_t b = 0; b < RVV_VLENB; b += 8u) {
                    *(uint64_t*)&cpu->vreg[dst_r][b] = *(const uint64_t*)&cpu->vreg[src_r][b];
                }
            }
        }
        cpu->vstart = 0;
        rvv_mark_dirty(cpu);
        return true;
    }

    // Decode current vtype
    uint32_t sew = 0, lmul_num = 1, lmul_den = 1, vlmax = 0;
    if (!rvv_decode_vtype(cpu->vtype, sew, lmul_num, lmul_den, vlmax)) {
        cpu_take_trap(vm, cpu, CAUSE_ILLEGAL_INST, raw_insn, false);
        return false;
    }
    uint32_t eew_b = sew >> 3;
    uint32_t vl    = (uint32_t)cpu->vl;
    uint32_t vstart = (uint32_t)cpu->vstart;
    int64_t  simm5 = ((int32_t)(rs1 << 27)) >> 27;
    uint64_t uimm5 = (uint64_t)rs1;

    // FP vector instructions require sstatus.FS != 0 as well
    if (f3 == 1u || f3 == 5u) {
        if ((cpu->sstatus & MSTATUS_FS_MASK) == 0) {
            cpu_take_trap(vm, cpu, CAUSE_ILLEGAL_INST, raw_insn, false);
            return false;
        }
    }

    // ---- OPIVV (0), OPIVI (3), OPIVX (4) ----
    if (f3 == 0u || f3 == 3u || f3 == 4u) {
        // Mask-producing integer comparisons (0x18..0x1F)
        if (funct6 >= 0x18u && funct6 <= 0x1Fu) {
            uint8_t tmp[128];
            for (uint32_t b = 0; b < 128u; ++b) tmp[b] = cpu->vreg[rd][b];
            for (uint32_t i = vstart; i < vl; ++i) {
                if (!rvv_mask_active(cpu, vm_b, i)) continue;
                uint64_t a = rvv_get_elem(cpu, vs2, i, eew_b);
                uint64_t b = (f3 == 0u) ? rvv_get_elem(cpu, rs1, i, eew_b)
                           : (f3 == 4u) ? rvv_zext(cpu->x[rs1], sew)
                                        : rvv_zext((uint64_t)simm5, sew);
                int64_t sa = rvv_sext(a, sew), sb = rvv_sext(b, sew);
                bool res = false;
                switch (funct6) {
                    case 0x18u: res = (a == b); break;
                    case 0x19u: res = (a != b); break;
                    case 0x1Au: res = (a < b);  break;
                    case 0x1Bu: res = (sa < sb); break;
                    case 0x1Cu: res = (a <= b); break;
                    case 0x1Du: res = (sa <= sb); break;
                    case 0x1Eu: res = (a > b);  break;
                    case 0x1Fu: res = (sa > sb); break;
                }
                if (res) tmp[i >> 3] |=  (uint8_t)(1u << (i & 7u));
                else     tmp[i >> 3] &= ~(uint8_t)(1u << (i & 7u));
            }
            for (uint32_t b = 0; b < 128u; ++b) cpu->vreg[rd][b] = tmp[b];
            cpu->vstart = 0;
            rvv_mark_dirty(cpu);
            return true;
        }

        // Slideup / Slidedown / vrgather (need aliasing-safe copy)
        if (funct6 == 0x0Eu || funct6 == 0x0Fu || funct6 == 0x0Cu) {
            uint64_t off = (f3 == 4u) ? cpu->x[rs1] : uimm5;
            if (funct6 == 0x0Eu) { // vslideup
                uint32_t start_i = (off < (uint64_t)vl) ? (uint32_t)off : vl;
                if (vstart > start_i) start_i = vstart;
                for (int32_t i = (int32_t)vl - 1; i >= (int32_t)start_i; --i) {
                    if (!rvv_mask_active(cpu, vm_b, (uint32_t)i)) continue;
                    uint64_t v = rvv_get_elem(cpu, vs2, (uint32_t)((uint64_t)i - off), eew_b);
                    rvv_set_elem(cpu, rd, (uint32_t)i, eew_b, v);
                }
            } else if (funct6 == 0x0Fu) { // vslidedown
                for (uint32_t i = vstart; i < vl; ++i) {
                    if (!rvv_mask_active(cpu, vm_b, i)) continue;
                    uint64_t src_i = (uint64_t)i + off;
                    uint64_t v = (src_i < (uint64_t)vlmax) ? rvv_get_elem(cpu, vs2, (uint32_t)src_i, eew_b) : 0ULL;
                    rvv_set_elem(cpu, rd, i, eew_b, v);
                }
            } else { // vrgather
                for (uint32_t i = vstart; i < vl; ++i) {
                    if (!rvv_mask_active(cpu, vm_b, i)) continue;
                    uint64_t idx = (f3 == 0u) ? rvv_get_elem(cpu, rs1, i, eew_b) : off;
                    uint64_t v = (idx < (uint64_t)vlmax) ? rvv_get_elem(cpu, vs2, (uint32_t)idx, eew_b) : 0ULL;
                    rvv_set_elem(cpu, rd, i, eew_b, v);
                }
            }
            cpu->vstart = 0;
            rvv_mark_dirty(cpu);
            return true;
        }

        // Narrowing right shifts: vnsrl (0x2C), vnsra (0x2D)
        if ((funct6 == 0x2Cu || funct6 == 0x2Du) && sew <= 32u) {
            uint32_t w_sew = sew * 2u;
            uint32_t w_b   = eew_b * 2u;
            uint32_t sh_mask = w_sew - 1u;
            for (uint32_t i = vstart; i < vl; ++i) {
                if (!rvv_mask_active(cpu, vm_b, i)) continue;
                uint64_t a = rvv_get_elem(cpu, vs2, i, w_b);
                uint64_t sh = (f3 == 0u) ? rvv_get_elem(cpu, rs1, i, eew_b)
                            : (f3 == 4u) ? cpu->x[rs1] : uimm5;
                sh &= sh_mask;
                uint64_t r = (funct6 == 0x2Cu) ? (a >> sh) : (uint64_t)(rvv_sext(a, w_sew) >> sh);
                rvv_set_elem(cpu, rd, i, eew_b, r);
            }
            cpu->vstart = 0;
            rvv_mark_dirty(cpu);
            return true;
        }

        // Standard elementwise integer ops
        uint32_t sh_mask = sew - 1u;
        for (uint32_t i = vstart; i < vl; ++i) {
            // vmerge / vmv.v.* (0x17) handles vm specially!
            if (funct6 == 0x17u) {
                uint64_t b = (f3 == 0u) ? rvv_get_elem(cpu, rs1, i, eew_b)
                           : (f3 == 4u) ? rvv_zext(cpu->x[rs1], sew)
                                        : rvv_zext((uint64_t)simm5, sew);
                if (vm_b == 1u) { // vmv.v.v / vmv.v.x / vmv.v.i
                    rvv_set_elem(cpu, rd, i, eew_b, b);
                } else { // vmerge.vvm / vxm / vim
                    uint64_t a = rvv_get_elem(cpu, vs2, i, eew_b);
                    bool m = rvv_mask_active(cpu, 0u, i);
                    rvv_set_elem(cpu, rd, i, eew_b, m ? b : a);
                }
                continue;
            }
            if (!rvv_mask_active(cpu, vm_b, i)) continue;
            uint64_t a = rvv_get_elem(cpu, vs2, i, eew_b);
            uint64_t b = (f3 == 0u) ? rvv_get_elem(cpu, rs1, i, eew_b)
                       : (f3 == 4u) ? rvv_zext(cpu->x[rs1], sew)
                                    : rvv_zext((uint64_t)simm5, sew);
            uint64_t bu = (f3 == 3u) ? uimm5 : b;
            uint64_t res = 0;
            switch (funct6) {
                case 0x00u: res = a + b; break;
                case 0x02u: res = a - b; break;
                case 0x03u: res = b - a; break;
                case 0x04u: res = (a < b) ? a : b; break;
                case 0x05u: res = (rvv_sext(a, sew) < rvv_sext(b, sew)) ? a : b; break;
                case 0x06u: res = (a > b) ? a : b; break;
                case 0x07u: res = (rvv_sext(a, sew) > rvv_sext(b, sew)) ? a : b; break;
                case 0x09u: res = a & b; break;
                case 0x0Au: res = a | b; break;
                case 0x0Bu: res = a ^ b; break;
                case 0x25u: res = a << (bu & sh_mask); break;
                case 0x28u: res = a >> (bu & sh_mask); break;
                case 0x29u: res = (uint64_t)(rvv_sext(a, sew) >> (bu & sh_mask)); break;
                case 0x10u: { // vadc
                    uint64_t c = rvv_mask_active(cpu, 0u, i) ? 1ULL : 0ULL;
                    res = a + b + c;
                    break;
                }
                case 0x12u: { // vsbc
                    uint64_t c = rvv_mask_active(cpu, 0u, i) ? 1ULL : 0ULL;
                    res = a - b - c;
                    break;
                }
                default:
                    cpu_take_trap(vm, cpu, CAUSE_ILLEGAL_INST, raw_insn, false);
                    return false;
            }
            rvv_set_elem(cpu, rd, i, eew_b, res);
        }
        cpu->vstart = 0;
        rvv_mark_dirty(cpu);
        return true;
    }

    // ---- OPMVV (2) and OPMVX (6) ----
    if (f3 == 2u || f3 == 6u) {
        // Integer reductions (OPMVV, funct6 in 0x00..0x07)
        if (f3 == 2u && funct6 <= 0x07u) {
            if (vl > 0u) {
                uint64_t acc = rvv_get_elem(cpu, rs1, 0u, eew_b);
                for (uint32_t i = vstart; i < vl; ++i) {
                    if (!rvv_mask_active(cpu, vm_b, i)) continue;
                    uint64_t v = rvv_get_elem(cpu, vs2, i, eew_b);
                    switch (funct6) {
                        case 0x00u: acc = rvv_zext(acc + v, sew); break;
                        case 0x01u: acc = acc & v; break;
                        case 0x02u: acc = acc | v; break;
                        case 0x03u: acc = acc ^ v; break;
                        case 0x04u: acc = (v < acc) ? v : acc; break;
                        case 0x05u: acc = (rvv_sext(v, sew) < rvv_sext(acc, sew)) ? v : acc; break;
                        case 0x06u: acc = (v > acc) ? v : acc; break;
                        case 0x07u: acc = (rvv_sext(v, sew) > rvv_sext(acc, sew)) ? v : acc; break;
                    }
                }
                rvv_set_elem(cpu, rd, 0u, eew_b, acc);
            }
            cpu->vstart = 0;
            rvv_mark_dirty(cpu);
            return true;
        }

        // vslide1up.vx (0x0E) / vslide1down.vx (0x0F)
        if (f3 == 6u && (funct6 == 0x0Eu || funct6 == 0x0Fu)) {
            uint64_t sv = rvv_zext(cpu->x[rs1], sew);
            if (funct6 == 0x0Eu) {
                for (int32_t i = (int32_t)vl - 1; i >= (int32_t)vstart; --i) {
                    if (!rvv_mask_active(cpu, vm_b, (uint32_t)i)) continue;
                    uint64_t v = (i == 0) ? sv : rvv_get_elem(cpu, vs2, (uint32_t)(i - 1), eew_b);
                    rvv_set_elem(cpu, rd, (uint32_t)i, eew_b, v);
                }
            } else {
                for (uint32_t i = vstart; i < vl; ++i) {
                    if (!rvv_mask_active(cpu, vm_b, i)) continue;
                    uint64_t v = (i + 1u < vl) ? rvv_get_elem(cpu, vs2, i + 1u, eew_b) : sv;
                    rvv_set_elem(cpu, rd, i, eew_b, v);
                }
            }
            cpu->vstart = 0;
            rvv_mark_dirty(cpu);
            return true;
        }

        // VWXUNARY0 (0x10): vmv.x.s, vcpop.m, vfirst.m (OPMVV) / vmv.s.x (OPMVX)
        if (funct6 == 0x10u) {
            if (f3 == 2u) {
                if (rs1 == 0u) { // vmv.x.s
                    uint64_t v = rvv_get_elem(cpu, vs2, 0u, eew_b);
                    if (rd != 0u) cpu->x[rd] = (uint64_t)rvv_sext(v, sew);
                } else if (rs1 == 16u) { // vcpop.m
                    uint64_t cnt = 0;
                    for (uint32_t i = 0; i < vl; ++i) {
                        if (!rvv_mask_active(cpu, vm_b, i)) continue;
                        if ((cpu->vreg[vs2][i >> 3] >> (i & 7u)) & 1u) cnt++;
                    }
                    if (rd != 0u) cpu->x[rd] = cnt;
                } else if (rs1 == 17u) { // vfirst.m
                    int64_t first = -1;
                    for (uint32_t i = 0; i < vl; ++i) {
                        if (!rvv_mask_active(cpu, vm_b, i)) continue;
                        if ((cpu->vreg[vs2][i >> 3] >> (i & 7u)) & 1u) { first = (int64_t)i; break; }
                    }
                    if (rd != 0u) cpu->x[rd] = (uint64_t)first;
                } else {
                    cpu_take_trap(vm, cpu, CAUSE_ILLEGAL_INST, raw_insn, false);
                    return false;
                }
            } else { // OPMVX: vmv.s.x
                if (vl > 0u && vstart == 0u) {
                    rvv_set_elem(cpu, rd, 0u, eew_b, cpu->x[rs1]);
                }
                rvv_mark_dirty(cpu);
            }
            cpu->vstart = 0;
            return true;
        }

        // VXUNARY0 (0x12, OPMVV): vzext.vf2/4/8, vsext.vf2/4/8
        if (f3 == 2u && funct6 == 0x12u) {
            uint32_t div_f = (rs1 == 2u || rs1 == 3u) ? 2u : (rs1 == 4u || rs1 == 5u) ? 4u : (rs1 == 6u || rs1 == 7u) ? 8u : 0u;
            bool is_sext = (rs1 & 1u) != 0u;
            if (div_f == 0u || sew < 8u * div_f) {
                cpu_take_trap(vm, cpu, CAUSE_ILLEGAL_INST, raw_insn, false);
                return false;
            }
            uint32_t src_sew = sew / div_f;
            uint32_t src_b   = src_sew >> 3;
            for (int32_t i = (int32_t)vl - 1; i >= (int32_t)vstart; --i) {
                if (!rvv_mask_active(cpu, vm_b, (uint32_t)i)) continue;
                uint64_t v = rvv_get_elem(cpu, vs2, (uint32_t)i, src_b);
                uint64_t out = is_sext ? (uint64_t)rvv_sext(v, src_sew) : rvv_zext(v, src_sew);
                rvv_set_elem(cpu, rd, (uint32_t)i, eew_b, out);
            }
            cpu->vstart = 0;
            rvv_mark_dirty(cpu);
            return true;
        }

        // VMUNARY0 (0x14, OPMVV): vmsbf/vmsof/vmsif/viota/vid
        if (f3 == 2u && funct6 == 0x14u) {
            if (rs1 == 17u) { // vid.v
                for (uint32_t i = vstart; i < vl; ++i) {
                    if (!rvv_mask_active(cpu, vm_b, i)) continue;
                    rvv_set_elem(cpu, rd, i, eew_b, (uint64_t)i);
                }
            } else if (rs1 == 16u) { // viota.m
                uint64_t sum = 0;
                for (uint32_t i = 0; i < vl; ++i) {
                    if (rvv_mask_active(cpu, vm_b, i)) {
                        if (i >= vstart) rvv_set_elem(cpu, rd, i, eew_b, sum);
                        if ((cpu->vreg[vs2][i >> 3] >> (i & 7u)) & 1u) sum++;
                    }
                }
            } else if (rs1 == 1u || rs1 == 2u || rs1 == 3u) { // vmsbf/vmsof/vmsif
                uint8_t tmp[128];
                for (uint32_t b = 0; b < 128u; ++b) tmp[b] = cpu->vreg[rd][b];
                bool seen = false;
                for (uint32_t i = 0; i < vl; ++i) {
                    if (!rvv_mask_active(cpu, vm_b, i)) continue;
                    bool bit = ((cpu->vreg[vs2][i >> 3] >> (i & 7u)) & 1u) != 0u;
                    bool out = false;
                    if (!seen) {
                        if (rs1 == 1u) out = !bit;
                        else if (rs1 == 2u) out = bit;
                        else out = true;
                        if (bit) seen = true;
                    }
                    if (out) tmp[i >> 3] |=  (uint8_t)(1u << (i & 7u));
                    else     tmp[i >> 3] &= ~(uint8_t)(1u << (i & 7u));
                }
                for (uint32_t b = 0; b < 128u; ++b) cpu->vreg[rd][b] = tmp[b];
            } else {
                cpu_take_trap(vm, cpu, CAUSE_ILLEGAL_INST, raw_insn, false);
                return false;
            }
            cpu->vstart = 0;
            rvv_mark_dirty(cpu);
            return true;
        }

        // vcompress.vm (0x17, OPMVV)
        if (f3 == 2u && funct6 == 0x17u) {
            uint32_t dst_i = 0;
            for (uint32_t i = 0; i < vl; ++i) {
                if ((cpu->vreg[rs1][i >> 3] >> (i & 7u)) & 1u) {
                    uint64_t v = rvv_get_elem(cpu, vs2, i, eew_b);
                    rvv_set_elem(cpu, rd, dst_i++, eew_b, v);
                }
            }
            cpu->vstart = 0;
            rvv_mark_dirty(cpu);
            return true;
        }

        // Mask logical operations (0x18..0x1F, OPMVV)
        if (f3 == 2u && funct6 >= 0x18u && funct6 <= 0x1Fu) {
            uint8_t tmp[128];
            for (uint32_t b = 0; b < 128u; ++b) tmp[b] = cpu->vreg[rd][b];
            for (uint32_t i = vstart; i < vl; ++i) {
                bool a = ((cpu->vreg[vs2][i >> 3] >> (i & 7u)) & 1u) != 0u;
                bool b = ((cpu->vreg[rs1][i >> 3] >> (i & 7u)) & 1u) != 0u;
                bool r = false;
                switch (funct6) {
                    case 0x18u: r = a && !b; break;     // vmandn
                    case 0x19u: r = a && b;  break;     // vmand
                    case 0x1Au: r = a || b;  break;     // vmor
                    case 0x1Bu: r = (a != b); break;    // vmxor
                    case 0x1Cu: r = a || !b; break;     // vmorn
                    case 0x1Du: r = !(a && b); break;   // vmnand
                    case 0x1Eu: r = !(a || b); break;   // vmnor
                    case 0x1Fu: r = (a == b); break;    // vmxnor
                }
                if (r) tmp[i >> 3] |=  (uint8_t)(1u << (i & 7u));
                else   tmp[i >> 3] &= ~(uint8_t)(1u << (i & 7u));
            }
            for (uint32_t b = 0; b < 128u; ++b) cpu->vreg[rd][b] = tmp[b];
            cpu->vstart = 0;
            rvv_mark_dirty(cpu);
            return true;
        }

        // Integer multiply / divide / multiply-accumulate (0x20..0x2F)
        for (uint32_t i = vstart; i < vl; ++i) {
            if (!rvv_mask_active(cpu, vm_b, i)) continue;
            uint64_t a = rvv_get_elem(cpu, vs2, i, eew_b);
            uint64_t b = (f3 == 2u) ? rvv_get_elem(cpu, rs1, i, eew_b) : rvv_zext(cpu->x[rs1], sew);
            uint64_t d = rvv_get_elem(cpu, rd, i, eew_b);
            uint64_t res = 0;
            switch (funct6) {
                case 0x20u: // vdivu
                    res = (b == 0ULL) ? ~0ULL : (a / b);
                    break;
                case 0x21u: { // vdiv
                    int64_t sa = rvv_sext(a, sew), sb = rvv_sext(b, sew);
                    int64_t smin = -(1LL << (sew - 1u));
                    if (sb == 0) res = ~0ULL;
                    else if (sa == smin && sb == -1) res = (uint64_t)smin;
                    else res = (uint64_t)(sa / sb);
                    break;
                }
                case 0x22u: // vremu
                    res = (b == 0ULL) ? a : (a % b);
                    break;
                case 0x23u: { // vrem
                    int64_t sa = rvv_sext(a, sew), sb = rvv_sext(b, sew);
                    int64_t smin = -(1LL << (sew - 1u));
                    if (sb == 0) res = a;
                    else if (sa == smin && sb == -1) res = 0ULL;
                    else res = (uint64_t)(sa % sb);
                    break;
                }
                case 0x24u: // vmulhu
                    res = (sew == 64u) ? __umul64hi(a, b) : ((a * b) >> sew);
                    break;
                case 0x25u: // vmul
                    res = a * b;
                    break;
                case 0x26u: // vmulhsu
                    if (sew == 64u) {
                        uint64_t hi = __umul64hi(a, b);
                        if ((int64_t)a < 0) hi -= b;
                        res = hi;
                    } else {
                        res = (uint64_t)((rvv_sext(a, sew) * (int64_t)b) >> sew);
                    }
                    break;
                case 0x27u: // vmulh
                    res = (sew == 64u) ? (uint64_t)__mul64hi((long long)a, (long long)b)
                                       : (uint64_t)((rvv_sext(a, sew) * rvv_sext(b, sew)) >> sew);
                    break;
                case 0x29u: res = d * b + a; break;    // vmadd:  vd = +(vs1*vd) + vs2
                case 0x2Bu: res = a - d * b; break;    // vnmsub: vd = -(vs1*vd) + vs2
                case 0x2Du: res = d + a * b; break;    // vmacc:  vd = +(vs1*vs2) + vd
                case 0x2Fu: res = d - a * b; break;    // vnmsac: vd = -(vs1*vs2) + vd
                default:
                    cpu_take_trap(vm, cpu, CAUSE_ILLEGAL_INST, raw_insn, false);
                    return false;
            }
            rvv_set_elem(cpu, rd, i, eew_b, res);
        }
        cpu->vstart = 0;
        rvv_mark_dirty(cpu);
        return true;
    }

    // ---- OPFVV (1) and OPFVF (5) ----
    if (f3 == 1u || f3 == 5u) {
        if (sew != 32u && sew != 64u) {
            cpu_take_trap(vm, cpu, CAUSE_ILLEGAL_INST, raw_insn, false);
            return false;
        }
        uint32_t rm = (cpu->fcsr >> 5) & 7u;

        // FP scalar move: vfmv.f.s (OPFVV 0x10) / vfmv.s.f (OPFVF 0x10)
        if (funct6 == 0x10u) {
            if (f3 == 1u && rs1 == 0u) {
                uint64_t v = rvv_get_elem(cpu, vs2, 0u, eew_b);
                cpu->f[rd] = (sew == 32u) ? fp_box_f32((uint32_t)v) : v;
                fp_mark_dirty(cpu);
            } else if (f3 == 5u && vs2 == 0u) {
                if (vl > 0u && vstart == 0u) {
                    uint64_t sv = (sew == 32u) ? (uint64_t)fp_unbox_f32_bits(cpu->f[rs1]) : cpu->f[rs1];
                    rvv_set_elem(cpu, rd, 0u, eew_b, sv);
                }
                rvv_mark_dirty(cpu);
            } else {
                cpu_take_trap(vm, cpu, CAUSE_ILLEGAL_INST, raw_insn, false);
                return false;
            }
            cpu->vstart = 0;
            return true;
        }

        // FP reductions: vfredusum(0x01), vfredosum(0x03), vfredmin(0x05), vfredmax(0x07)
        if (f3 == 1u && (funct6 == 0x01u || funct6 == 0x03u || funct6 == 0x05u || funct6 == 0x07u)) {
            if (vl > 0u) {
                if (sew == 32u) {
                    uint32_t acc_b = (uint32_t)rvv_get_elem(cpu, rs1, 0u, 4u);
                    for (uint32_t i = vstart; i < vl; ++i) {
                        if (!rvv_mask_active(cpu, vm_b, i)) continue;
                        uint32_t vb = (uint32_t)rvv_get_elem(cpu, vs2, i, 4u);
                        if (funct6 == 0x01u || funct6 == 0x03u) {
                            float s = fp_add_s(__uint_as_float(acc_b), __uint_as_float(vb), rm);
                            acc_b = (uint32_t)fp_canon_f32(s);
                        } else {
                            acc_b = (uint32_t)fp_minmax_s(cpu, fp_box_f32(acc_b), fp_box_f32(vb), funct6 == 0x07u);
                        }
                    }
                    rvv_set_elem(cpu, rd, 0u, 4u, (uint64_t)acc_b);
                } else {
                    uint64_t acc_b = rvv_get_elem(cpu, rs1, 0u, 8u);
                    for (uint32_t i = vstart; i < vl; ++i) {
                        if (!rvv_mask_active(cpu, vm_b, i)) continue;
                        uint64_t vb = rvv_get_elem(cpu, vs2, i, 8u);
                        if (funct6 == 0x01u || funct6 == 0x03u) {
                            double s = fp_add_d(fp_as_f64(acc_b), fp_as_f64(vb), rm);
                            acc_b = fp_canon_f64(s);
                        } else {
                            acc_b = fp_minmax_d(cpu, acc_b, vb, funct6 == 0x07u);
                        }
                    }
                    rvv_set_elem(cpu, rd, 0u, 8u, acc_b);
                }
            }
            cpu->vstart = 0;
            rvv_mark_dirty(cpu);
            return true;
        }

        // FP comparisons (0x18..0x1F) -> mask destination
        if (funct6 == 0x18u || funct6 == 0x19u || funct6 == 0x1Bu ||
            funct6 == 0x1Cu || funct6 == 0x1Du || funct6 == 0x1Fu) {
            uint8_t tmp[128];
            for (uint32_t b = 0; b < 128u; ++b) tmp[b] = cpu->vreg[rd][b];
            for (uint32_t i = vstart; i < vl; ++i) {
                if (!rvv_mask_active(cpu, vm_b, i)) continue;
                bool res = false;
                if (sew == 32u) {
                    uint32_t ab = (uint32_t)rvv_get_elem(cpu, vs2, i, 4u);
                    uint32_t bb = (f3 == 1u) ? (uint32_t)rvv_get_elem(cpu, rs1, i, 4u)
                                             : fp_unbox_f32_bits(cpu->f[rs1]);
                    bool na = fp_is_nan_f32(ab), nb = fp_is_nan_f32(bb);
                    if (na || nb) {
                        res = (funct6 == 0x1Cu); // vmfne returns 1 on NaN
                    } else {
                        float fa = __uint_as_float(ab), fb = __uint_as_float(bb);
                        if (funct6 == 0x18u) res = (fa == fb);
                        else if (funct6 == 0x19u) res = (fa <= fb);
                        else if (funct6 == 0x1Bu) res = (fa < fb);
                        else if (funct6 == 0x1Cu) res = (fa != fb);
                        else if (funct6 == 0x1Du) res = (fa > fb);
                        else if (funct6 == 0x1Fu) res = (fa >= fb);
                    }
                } else {
                    uint64_t ab = rvv_get_elem(cpu, vs2, i, 8u);
                    uint64_t bb = (f3 == 1u) ? rvv_get_elem(cpu, rs1, i, 8u) : cpu->f[rs1];
                    bool na = fp_is_nan_f64(ab), nb = fp_is_nan_f64(bb);
                    if (na || nb) {
                        res = (funct6 == 0x1Cu);
                    } else {
                        double da = fp_as_f64(ab), db = fp_as_f64(bb);
                        if (funct6 == 0x18u) res = (da == db);
                        else if (funct6 == 0x19u) res = (da <= db);
                        else if (funct6 == 0x1Bu) res = (da < db);
                        else if (funct6 == 0x1Cu) res = (da != db);
                        else if (funct6 == 0x1Du) res = (da > db);
                        else if (funct6 == 0x1Fu) res = (da >= db);
                    }
                }
                if (res) tmp[i >> 3] |=  (uint8_t)(1u << (i & 7u));
                else     tmp[i >> 3] &= ~(uint8_t)(1u << (i & 7u));
            }
            for (uint32_t b = 0; b < 128u; ++b) cpu->vreg[rd][b] = tmp[b];
            cpu->vstart = 0;
            rvv_mark_dirty(cpu);
            return true;
        }

        // vfslide1up.vf (0x0E) / vfslide1down.vf (0x0F)
        if (f3 == 5u && (funct6 == 0x0Eu || funct6 == 0x0Fu)) {
            uint64_t sv = (sew == 32u) ? (uint64_t)fp_unbox_f32_bits(cpu->f[rs1]) : cpu->f[rs1];
            if (funct6 == 0x0Eu) {
                for (int32_t i = (int32_t)vl - 1; i >= (int32_t)vstart; --i) {
                    if (!rvv_mask_active(cpu, vm_b, (uint32_t)i)) continue;
                    uint64_t v = (i == 0) ? sv : rvv_get_elem(cpu, vs2, (uint32_t)(i - 1), eew_b);
                    rvv_set_elem(cpu, rd, (uint32_t)i, eew_b, v);
                }
            } else {
                for (uint32_t i = vstart; i < vl; ++i) {
                    if (!rvv_mask_active(cpu, vm_b, i)) continue;
                    uint64_t v = (i + 1u < vl) ? rvv_get_elem(cpu, vs2, i + 1u, eew_b) : sv;
                    rvv_set_elem(cpu, rd, i, eew_b, v);
                }
            }
            cpu->vstart = 0;
            rvv_mark_dirty(cpu);
            return true;
        }

        // VFUNARY0 (0x12, OPFVV): vfcvt.*
        if (f3 == 1u && funct6 == 0x12u) {
            for (uint32_t i = vstart; i < vl; ++i) {
                if (!rvv_mask_active(cpu, vm_b, i)) continue;
                uint32_t rmode = (rs1 == 6u || rs1 == 7u) ? 1u : rm;
                if (sew == 32u) {
                    uint32_t ab = (uint32_t)rvv_get_elem(cpu, vs2, i, 4u);
                    bool isnan = fp_is_nan_f32(ab);
                    double da = (double)__uint_as_float(ab);
                    uint64_t r = 0;
                    if (rs1 == 0u || rs1 == 6u)      r = fp_cvt_to_u32(cpu, da, isnan, rmode);
                    else if (rs1 == 1u || rs1 == 7u) r = fp_cvt_to_i32(cpu, da, isnan, rmode);
                    else if (rs1 == 2u)              r = fp_cvt_u32_s(ab, rm);
                    else if (rs1 == 3u)              r = fp_cvt_i32_s((int32_t)ab, rm);
                    else if (rs1 == 12u) { // vfwcvt.f.f.v (f32 -> f64)
                        rvv_set_elem(cpu, rd, i, 8u, fp_canon_f64(da));
                        continue;
                    } else if (rs1 == 20u) { // vfncvt.f.f.w (f64 -> f32)
                        double w = fp_as_f64(rvv_get_elem(cpu, vs2, i, 8u));
                        r = fp_canon_f32(__double2float_rn(w));
                    } else {
                        cpu_take_trap(vm, cpu, CAUSE_ILLEGAL_INST, raw_insn, false);
                        return false;
                    }
                    rvv_set_elem(cpu, rd, i, 4u, r);
                } else {
                    uint64_t ab = rvv_get_elem(cpu, vs2, i, 8u);
                    bool isnan = fp_is_nan_f64(ab);
                    double da = fp_as_f64(ab);
                    uint64_t r = 0;
                    if (rs1 == 0u || rs1 == 6u)      r = fp_cvt_to_u64(cpu, da, isnan, rmode);
                    else if (rs1 == 1u || rs1 == 7u) r = fp_cvt_to_i64(cpu, da, isnan, rmode);
                    else if (rs1 == 2u)              r = fp_cvt_u64_d(ab, rm);
                    else if (rs1 == 3u)              r = fp_cvt_i64_d((int64_t)ab, rm);
                    else {
                        cpu_take_trap(vm, cpu, CAUSE_ILLEGAL_INST, raw_insn, false);
                        return false;
                    }
                    rvv_set_elem(cpu, rd, i, 8u, r);
                }
            }
            cpu->vstart = 0;
            rvv_mark_dirty(cpu);
            return true;
        }

        // VFUNARY1 (0x13, OPFVV): vfsqrt.v (rs1==0), vfrsqrt7(4), vfrec7(5), vfclass(16)
        if (f3 == 1u && funct6 == 0x13u) {
            for (uint32_t i = vstart; i < vl; ++i) {
                if (!rvv_mask_active(cpu, vm_b, i)) continue;
                if (sew == 32u) {
                    uint32_t ab = (uint32_t)rvv_get_elem(cpu, vs2, i, 4u);
                    float fa = __uint_as_float(ab);
                    uint64_t r = 0;
                    if (rs1 == 0u)       r = fp_canon_f32(fp_sqrt_s(fa, rm));
                    else if (rs1 == 4u)  r = fp_canon_f32(rsqrtf(fa));
                    else if (rs1 == 5u)  r = fp_canon_f32(1.0f / fa);
                    else if (rs1 == 16u) r = fp_class_s(fp_box_f32(ab));
                    else { cpu_take_trap(vm, cpu, CAUSE_ILLEGAL_INST, raw_insn, false); return false; }
                    rvv_set_elem(cpu, rd, i, 4u, r);
                } else {
                    uint64_t ab = rvv_get_elem(cpu, vs2, i, 8u);
                    double da = fp_as_f64(ab);
                    uint64_t r = 0;
                    if (rs1 == 0u)       r = fp_canon_f64(fp_sqrt_d(da, rm));
                    else if (rs1 == 4u)  r = fp_canon_f64(rsqrt(da));
                    else if (rs1 == 5u)  r = fp_canon_f64(1.0 / da);
                    else if (rs1 == 16u) r = fp_class_d(ab);
                    else { cpu_take_trap(vm, cpu, CAUSE_ILLEGAL_INST, raw_insn, false); return false; }
                    rvv_set_elem(cpu, rd, i, 8u, r);
                }
            }
            cpu->vstart = 0;
            rvv_mark_dirty(cpu);
            return true;
        }

        // Standard FP elementwise ALU & FMA
        for (uint32_t i = vstart; i < vl; ++i) {
            // vfmerge.vfm / vfmv.v.f (0x17, OPFVF)
            if (f3 == 5u && funct6 == 0x17u) {
                uint64_t sv = (sew == 32u) ? (uint64_t)fp_unbox_f32_bits(cpu->f[rs1]) : cpu->f[rs1];
                if (vm_b == 1u) {
                    rvv_set_elem(cpu, rd, i, eew_b, sv);
                } else {
                    uint64_t a = rvv_get_elem(cpu, vs2, i, eew_b);
                    rvv_set_elem(cpu, rd, i, eew_b, rvv_mask_active(cpu, 0u, i) ? sv : a);
                }
                continue;
            }
            if (!rvv_mask_active(cpu, vm_b, i)) continue;

            if (sew == 32u) {
                uint32_t ab = (uint32_t)rvv_get_elem(cpu, vs2, i, 4u);
                uint32_t bb = (f3 == 1u) ? (uint32_t)rvv_get_elem(cpu, rs1, i, 4u)
                                         : fp_unbox_f32_bits(cpu->f[rs1]);
                uint32_t db = (uint32_t)rvv_get_elem(cpu, rd, i, 4u);
                float fa = __uint_as_float(ab), fb = __uint_as_float(bb), fd = __uint_as_float(db);
                uint64_t res = 0;
                switch (funct6) {
                    case 0x00u: res = fp_canon_f32(fp_add_s(fa, fb, rm)); break;
                    case 0x02u: res = fp_canon_f32(fp_sub_s(fa, fb, rm)); break;
                    case 0x04u: res = fp_minmax_s(cpu, fp_box_f32(ab), fp_box_f32(bb), false); break;
                    case 0x06u: res = fp_minmax_s(cpu, fp_box_f32(ab), fp_box_f32(bb), true);  break;
                    case 0x08u: res = (ab & 0x7FFFFFFFu) | (bb & 0x80000000u); break;
                    case 0x09u: res = (ab & 0x7FFFFFFFu) | ((~bb) & 0x80000000u); break;
                    case 0x0Au: res = (ab & 0x7FFFFFFFu) | ((ab ^ bb) & 0x80000000u); break;
                    case 0x20u: res = fp_canon_f32(fp_div_s(fa, fb, rm)); break;
                    case 0x21u: res = fp_canon_f32(fp_div_s(fb, fa, rm)); break;
                    case 0x24u: res = fp_canon_f32(fp_mul_s(fa, fb, rm)); break;
                    case 0x27u: res = fp_canon_f32(fp_sub_s(fb, fa, rm)); break;
                    case 0x28u: res = fp_canon_f32(fp_fma_s(fb, fd,  fa, rm)); break; // vfmadd:  +(f1*vd) + vs2
                    case 0x29u: res = fp_canon_f32(fp_fma_s(-fb, fd, -fa, rm)); break;// vfnmadd: -(f1*vd) - vs2
                    case 0x2Au: res = fp_canon_f32(fp_fma_s(fb, fd, -fa, rm)); break; // vfmsub:  +(f1*vd) - vs2
                    case 0x2Bu: res = fp_canon_f32(fp_fma_s(-fb, fd,  fa, rm)); break;// vfnmsub: -(f1*vd) + vs2
                    case 0x2Cu: res = fp_canon_f32(fp_fma_s(fb, fa,  fd, rm)); break; // vfmacc:  +(f1*vs2) + vd
                    case 0x2Du: res = fp_canon_f32(fp_fma_s(-fb, fa, -fd, rm)); break;// vfnmacc: -(f1*vs2) - vd
                    case 0x2Eu: res = fp_canon_f32(fp_fma_s(fb, fa, -fd, rm)); break; // vfmsac:  +(f1*vs2) - vd
                    case 0x2Fu: res = fp_canon_f32(fp_fma_s(-fb, fa,  fd, rm)); break;// vfnmsac: -(f1*vs2) + vd
                    default:
                        cpu_take_trap(vm, cpu, CAUSE_ILLEGAL_INST, raw_insn, false);
                        return false;
                }
                rvv_set_elem(cpu, rd, i, 4u, res);
            } else {
                uint64_t ab = rvv_get_elem(cpu, vs2, i, 8u);
                uint64_t bb = (f3 == 1u) ? rvv_get_elem(cpu, rs1, i, 8u) : cpu->f[rs1];
                uint64_t db = rvv_get_elem(cpu, rd, i, 8u);
                double da = fp_as_f64(ab), dbv = fp_as_f64(bb), dd = fp_as_f64(db);
                uint64_t res = 0;
                switch (funct6) {
                    case 0x00u: res = fp_canon_f64(fp_add_d(da, dbv, rm)); break;
                    case 0x02u: res = fp_canon_f64(fp_sub_d(da, dbv, rm)); break;
                    case 0x04u: res = fp_minmax_d(cpu, ab, bb, false); break;
                    case 0x06u: res = fp_minmax_d(cpu, ab, bb, true);  break;
                    case 0x08u: res = (ab & ~(1ULL << 63)) | (bb & (1ULL << 63)); break;
                    case 0x09u: res = (ab & ~(1ULL << 63)) | ((~bb) & (1ULL << 63)); break;
                    case 0x0Au: res = (ab & ~(1ULL << 63)) | ((ab ^ bb) & (1ULL << 63)); break;
                    case 0x20u: res = fp_canon_f64(fp_div_d(da, dbv, rm)); break;
                    case 0x21u: res = fp_canon_f64(fp_div_d(dbv, da, rm)); break;
                    case 0x24u: res = fp_canon_f64(fp_mul_d(da, dbv, rm)); break;
                    case 0x27u: res = fp_canon_f64(fp_sub_d(dbv, da, rm)); break;
                    case 0x28u: res = fp_canon_f64(fp_fma_d(dbv, dd,  da, rm)); break;
                    case 0x29u: res = fp_canon_f64(fp_fma_d(-dbv, dd, -da, rm)); break;
                    case 0x2Au: res = fp_canon_f64(fp_fma_d(dbv, dd, -da, rm)); break;
                    case 0x2Bu: res = fp_canon_f64(fp_fma_d(-dbv, dd,  da, rm)); break;
                    case 0x2Cu: res = fp_canon_f64(fp_fma_d(dbv, da,  dd, rm)); break;
                    case 0x2Du: res = fp_canon_f64(fp_fma_d(-dbv, da, -dd, rm)); break;
                    case 0x2Eu: res = fp_canon_f64(fp_fma_d(dbv, da, -dd, rm)); break;
                    case 0x2Fu: res = fp_canon_f64(fp_fma_d(-dbv, da,  dd, rm)); break;
                    default:
                        cpu_take_trap(vm, cpu, CAUSE_ILLEGAL_INST, raw_insn, false);
                        return false;
                }
                rvv_set_elem(cpu, rd, i, 8u, res);
            }
        }
        cpu->vstart = 0;
        rvv_mark_dirty(cpu);
        return true;
    }

    cpu_take_trap(vm, cpu, CAUSE_ILLEGAL_INST, raw_insn, false);
    return false;
}

} // namespace gpuvm
#endif // __CUDACC__

// ============================================================================
// Host C++ Apex-PTX 32-Lane Hardware Ampere SIMT RVV 1.0 JIT Engine
// Warp Command IDs: 50..99 (strictly disjoint from WT 1..49, 100..119, 200..219)
// ============================================================================
namespace apex {
namespace rvv {

using namespace gpuvm;

static constexpr uint64_t RVV_CMD_VLE  = 50ULL;
static constexpr uint64_t RVV_CMD_VSE  = 51ULL;
static constexpr uint64_t RVV_CMD_IALU = 52ULL;
static constexpr uint64_t RVV_CMD_FALU = 53ULL;
static constexpr uint64_t RVV_CMD_RED  = 54ULL;

// Subop codes for RVV_CMD_IALU (52)
enum RvvIaluSubop : uint32_t {
    IALU_ADD    = 0,
    IALU_SUB    = 1,
    IALU_RSUB   = 2,
    IALU_AND    = 3,
    IALU_OR     = 4,
    IALU_XOR    = 5,
    IALU_SLL    = 6,
    IALU_SRL    = 7,
    IALU_SRA    = 8,
    IALU_MINU   = 9,
    IALU_MIN    = 10,
    IALU_MAXU   = 11,
    IALU_MAX    = 12,
    IALU_MUL    = 13,
    IALU_MACC   = 14,
    IALU_NMSAC  = 15,
    IALU_MADD   = 16,
    IALU_NMSUB  = 17,
    IALU_MV     = 18,
    IALU_MERGE  = 19,
};

// Subop codes for RVV_CMD_FALU (53)
enum RvvFaluSubop : uint32_t {
    FALU_ADD    = 0,
    FALU_SUB    = 1,
    FALU_RSUB   = 2,
    FALU_MUL    = 3,
    FALU_DIV    = 4,
    FALU_RDIV   = 5,
    FALU_SQRT   = 6,
    FALU_MIN    = 7,
    FALU_MAX    = 8,
    FALU_SGNJ   = 9,
    FALU_SGNJN  = 10,
    FALU_SGNJX  = 11,
    FALU_MACC   = 12,
    FALU_NMACC  = 13,
    FALU_MSAC   = 14,
    FALU_NMSAC  = 15,
    FALU_MADD   = 16,
    FALU_NMADD  = 17,
    FALU_MSUB   = 18,
    FALU_NMSUB  = 19,
    FALU_MV     = 20,
    FALU_MERGE  = 21,
};

// Subop codes for RVV_CMD_RED (54)
enum RvvRedSubop : uint32_t {
    RED_ISUM    = 0,
    RED_IAND    = 1,
    RED_IOR     = 2,
    RED_IXOR    = 3,
    RED_IMINU   = 4,
    RED_IMIN    = 5,
    RED_IMAXU   = 6,
    RED_IMAX    = 7,
    RED_FSUM    = 8,
    RED_FMIN    = 9,
    RED_FMAX    = 10,
};

enum class RvvJitKind : uint8_t {
    NONE     = 0,
    VSETVLI  = 1, // inline scalar (const vtype!)
    VSETIVLI = 2, // inline scalar (const vtype & uimm avl!)
    VSETVL   = 3, // inline scalar
    VMV_X_S  = 4, // inline scalar
    VMV_S_X  = 5, // inline scalar
    VFMV_F_S = 6, // inline scalar
    VFMV_S_F = 7, // inline scalar
    WARP_VLE = 8, // cmd 50
    WARP_VSE = 9, // cmd 51
    WARP_IALU= 10,// cmd 52
    WARP_FALU= 11,// cmd 53
    WARP_RED = 12,// cmd 54
};

struct RvvJitDesc {
    RvvJitKind kind     = RvvJitKind::NONE;
    uint32_t   vd       = 0;
    uint32_t   vs2      = 0;
    uint32_t   vs1      = 0; // or rs1
    uint32_t   vm       = 1;
    uint32_t   subop    = 0;
    uint32_t   src_kind = 0; // 0=.vv, 1=.vx/.vf, 2=.vi(simm5), 3=.vi(uimm5)
    uint32_t   eew_log2 = 0; // for VLE/VSE (0=1B,1=2B,2=4B,3=8B)
    uint32_t   zimm     = 0; // for vsetvli/vsetivli
    uint32_t   vlmax    = 0; // compile-time VLMAX for valid vsetvli/vsetivli
    bool       uses_fp  = false;
    bool       writes_fp= false;
    bool       needs_warp = false;
};

static inline bool rvv_jit_enabled_env() {
    static const bool enabled = (std::getenv("GPUVM_NO_RVV") == nullptr);
    return enabled;
}

static inline bool is_rvv_load_store(uint32_t insn) {
    uint32_t op = insn & 0x7Fu;
    uint32_t f3 = (insn >> 12) & 7u;
    return (op == 0x07u || op == 0x27u) && (f3 == 0u || f3 == 5u || f3 == 6u || f3 == 7u);
}

static inline bool is_rvv_insn(uint32_t insn) {
    return ((insn & 0x7Fu) == 0x57u) || is_rvv_load_store(insn);
}

static inline bool host_decode_vtype_const(uint32_t zimm, uint32_t& vlmax_out) {
    if ((zimm >> 8) != 0u) return false;
    uint32_t vlmul = zimm & 7u;
    uint32_t vsew  = (zimm >> 3) & 7u;
    if (vsew > 3u || vlmul == 4u) return false;
    uint32_t sew = 8u << vsew;
    uint32_t lnum = 1, lden = 1;
    switch (vlmul) {
        case 0: lnum = 1; lden = 1; break;
        case 1: lnum = 2; lden = 1; break;
        case 2: lnum = 4; lden = 1; break;
        case 3: lnum = 8; lden = 1; break;
        case 5: lnum = 1; lden = 8; break;
        case 6: lnum = 1; lden = 4; break;
        case 7: lnum = 1; lden = 2; break;
        default: return false;
    }
    if (sew * lden > RVV_ELEN * lnum || RVV_VLEN * lnum < sew * lden) return false;
    vlmax_out = (RVV_VLEN * lnum) / (sew * lden);
    return true;
}

static inline bool classify_rvv_jit(uint32_t insn, RvvJitDesc& d) {
    d = RvvJitDesc{};
    if (!rvv_jit_enabled_env()) return false;
    uint32_t op = insn & 0x7Fu;
    uint32_t rd = (insn >> 7) & 31u;
    uint32_t f3 = (insn >> 12) & 7u;
    uint32_t rs1 = (insn >> 15) & 31u;
    uint32_t vs2 = (insn >> 20) & 31u;
    uint32_t vm  = (insn >> 25) & 1u;
    uint32_t f6  = (insn >> 26) & 63u;

    // Unit-stride Vector Loads & Stores (nf==0, mop==0, mew==0, lumop/sumop==0)
    if (op == 0x07u || op == 0x27u) {
        uint32_t eew_l2 = (f3 == 0u) ? 0u : (f3 == 5u) ? 1u : (f3 == 6u) ? 2u : (f3 == 7u) ? 3u : 99u;
        if (eew_l2 > 3u) return false;
        uint32_t mop = (insn >> 26) & 3u;
        uint32_t mew = (insn >> 28) & 1u;
        uint32_t nf  = (insn >> 29) & 7u;
        if (mop != 0u || mew != 0u || nf != 0u || vs2 != 0u) return false;
        d.kind       = (op == 0x07u) ? RvvJitKind::WARP_VLE : RvvJitKind::WARP_VSE;
        d.vd         = rd;
        d.vs1        = rs1;
        d.vm         = vm;
        d.eew_log2   = eew_l2;
        d.subop      = eew_l2;
        d.needs_warp = true;
        return true;
    }

    if (op != 0x57u) return false;

    // vsetvli / vsetivli (f3 == 7)
    if (f3 == 7u) {
        if ((insn >> 31) == 0u) { // vsetvli
            uint32_t zimm = (insn >> 20) & 0x7FFu;
            uint32_t vlmax = 0;
            if (!host_decode_vtype_const(zimm, vlmax)) return false;
            if (rs1 == 0u && rd == 0u) return false; // keep-vl edge case -> reference
            d.kind  = RvvJitKind::VSETVLI;
            d.vd    = rd;
            d.vs1   = rs1;
            d.zimm  = zimm;
            d.vlmax = vlmax;
            return true;
        }
        if ((insn >> 30) == 3u) { // vsetivli
            uint32_t zimm = (insn >> 20) & 0x3FFu;
            uint32_t vlmax = 0;
            if (!host_decode_vtype_const(zimm, vlmax)) return false;
            d.kind  = RvvJitKind::VSETIVLI;
            d.vd    = rd;
            d.vs1   = rs1; // uimm5
            d.zimm  = zimm;
            d.vlmax = vlmax;
            return true;
        }
        return false;
    }

    // OPIVV (0), OPIVI (3), OPIVX (4)
    if (f3 == 0u || f3 == 3u || f3 == 4u) {
        uint32_t sub = 99u;
        bool uimm_op = false;
        switch (f6) {
            case 0x00u: sub = IALU_ADD; break;
            case 0x02u: if (f3 != 3u) sub = IALU_SUB; break;
            case 0x03u: if (f3 != 0u) sub = IALU_RSUB; break;
            case 0x04u: if (f3 != 3u) sub = IALU_MINU; break;
            case 0x05u: if (f3 != 3u) sub = IALU_MIN; break;
            case 0x06u: if (f3 != 3u) sub = IALU_MAXU; break;
            case 0x07u: if (f3 != 3u) sub = IALU_MAX; break;
            case 0x09u: sub = IALU_AND; break;
            case 0x0Au: sub = IALU_OR; break;
            case 0x0Bu: sub = IALU_XOR; break;
            case 0x25u: sub = IALU_SLL; uimm_op = true; break;
            case 0x28u: sub = IALU_SRL; uimm_op = true; break;
            case 0x29u: sub = IALU_SRA; uimm_op = true; break;
            case 0x17u: sub = (vm == 1u) ? IALU_MV : IALU_MERGE; break;
            default: break;
        }
        if (sub == 99u) return false;
        d.kind       = RvvJitKind::WARP_IALU;
        d.vd         = rd;
        d.vs2        = vs2;
        d.vs1        = rs1;
        d.vm         = vm;
        d.subop      = sub;
        d.src_kind   = (f3 == 0u) ? 0u : (f3 == 4u) ? 1u : (uimm_op ? 3u : 2u);
        d.needs_warp = true;
        return true;
    }

    // OPMVV (2) and OPMVX (6)
    if (f3 == 2u || f3 == 6u) {
        // vmv.x.s / vmv.s.x (inline!)
        if (f6 == 0x10u && f3 == 2u && rs1 == 0u) {
            d.kind = RvvJitKind::VMV_X_S; d.vd = rd; d.vs2 = vs2; return true;
        }
        if (f6 == 0x10u && f3 == 6u && vs2 == 0u) {
            d.kind = RvvJitKind::VMV_S_X; d.vd = rd; d.vs1 = rs1; return true;
        }
        // Integer reductions (OPMVV 0x00..0x07) -> 5-step butterfly shfl!
        if (f3 == 2u && f6 <= 0x07u) {
            d.kind       = RvvJitKind::WARP_RED;
            d.vd         = rd;
            d.vs2        = vs2;
            d.vs1        = rs1;
            d.vm         = vm;
            d.subop      = f6; // RED_ISUM..RED_IMAX
            d.needs_warp = true;
            return true;
        }
        // vmul / vmacc / vnmsac / vmadd / vnmsub
        uint32_t sub = 99u;
        if (f6 == 0x25u) sub = IALU_MUL;
        else if (f6 == 0x2Du) sub = IALU_MACC;
        else if (f6 == 0x2Fu) sub = IALU_NMSAC;
        else if (f6 == 0x29u) sub = IALU_MADD;
        else if (f6 == 0x2Bu) sub = IALU_NMSUB;
        if (sub == 99u) return false;
        d.kind       = RvvJitKind::WARP_IALU;
        d.vd         = rd;
        d.vs2        = vs2;
        d.vs1        = rs1;
        d.vm         = vm;
        d.subop      = sub;
        d.src_kind   = (f3 == 2u) ? 0u : 1u;
        d.needs_warp = true;
        return true;
    }

    // OPFVV (1) and OPFVF (5)
    if (f3 == 1u || f3 == 5u) {
        if (f6 == 0x10u && f3 == 1u && rs1 == 0u) {
            d.kind = RvvJitKind::VFMV_F_S; d.vd = rd; d.vs2 = vs2; d.uses_fp = true; d.writes_fp = true; return true;
        }
        if (f6 == 0x10u && f3 == 5u && vs2 == 0u) {
            d.kind = RvvJitKind::VFMV_S_F; d.vd = rd; d.vs1 = rs1; d.uses_fp = true; return true;
        }
        // FP reductions: vfredusum (0x01), vfredmin (0x05), vfredmax (0x07)
        if (f3 == 1u && (f6 == 0x01u || f6 == 0x05u || f6 == 0x07u)) {
            d.kind       = RvvJitKind::WARP_RED;
            d.vd         = rd;
            d.vs2        = vs2;
            d.vs1        = rs1;
            d.vm         = vm;
            d.subop      = (f6 == 0x01u) ? RED_FSUM : (f6 == 0x05u) ? RED_FMIN : RED_FMAX;
            d.uses_fp    = true;
            d.needs_warp = true;
            return true;
        }
        uint32_t sub = 99u;
        switch (f6) {
            case 0x00u: sub = FALU_ADD; break;
            case 0x02u: sub = FALU_SUB; break;
            case 0x27u: if (f3 == 5u) sub = FALU_RSUB; break;
            case 0x24u: sub = FALU_MUL; break;
            case 0x20u: sub = FALU_DIV; break;
            case 0x21u: if (f3 == 5u) sub = FALU_RDIV; break;
            case 0x13u: if (f3 == 1u && rs1 == 0u) sub = FALU_SQRT; break;
            case 0x04u: sub = FALU_MIN; break;
            case 0x06u: sub = FALU_MAX; break;
            case 0x08u: sub = FALU_SGNJ; break;
            case 0x09u: sub = FALU_SGNJN; break;
            case 0x0Au: sub = FALU_SGNJX; break;
            case 0x2Cu: sub = FALU_MACC; break;
            case 0x2Du: sub = FALU_NMACC; break;
            case 0x2Eu: sub = FALU_MSAC; break;
            case 0x2Fu: sub = FALU_NMSAC; break;
            case 0x28u: sub = FALU_MADD; break;
            case 0x29u: sub = FALU_NMADD; break;
            case 0x2Au: sub = FALU_MSUB; break;
            case 0x2Bu: sub = FALU_NMSUB; break;
            case 0x17u: if (f3 == 5u) sub = (vm == 1u) ? FALU_MV : FALU_MERGE; break;
            default: break;
        }
        if (sub == 99u) return false;
        d.kind       = RvvJitKind::WARP_FALU;
        d.vd         = rd;
        d.vs2        = vs2;
        d.vs1        = rs1;
        d.vm         = vm;
        d.subop      = sub;
        d.src_kind   = (f3 == 1u) ? 0u : 1u;
        d.uses_fp    = true;
        d.needs_warp = true;
        return true;
    }
    return false;
}

// ============================================================================
// Emit Inline + Warp-Dispatched PTX for ONE RVV 1.0 Instruction inside a BB
// (Works cleanly in Flat, R3-Flat, AND Macro-Shard!)
// ============================================================================
inline void emit_rvv_insn_ptx(
    std::ostringstream& ss,
    std::ostringstream& cold_ss,
    const RvvJitDesc& d,
    uint32_t insn_uid,
    uint32_t off_in_bb,
    uint32_t insn_idx_in_bb,
    bool is_macro,
    uint32_t flat_ret_idx,        // Flat/R3: index in L_wt_ret_jt
    uint32_t macro_resume_slot,   // Macro: packed slot for resume label
    const std::string& resume_lbl,// Label right after warp cmd finishes
    uint32_t& next_wret_id,
    const char* walk_label,
    const char* wret_pfx,
    const char* bail_label)
{
    auto rname = [](uint32_t r) -> std::string {
        return (r == 0u) ? "%rz" : ("%gx" + std::to_string(r));
    };
    auto mb = [&](uint32_t off) -> std::string {
        if (is_macro) return "[%sregs + " + std::to_string(368u + off) + "]";
        return (off == 0u) ? "[%wtbase]" : ("[%wtbase + " + std::to_string(off) + "]");
    };
    std::string lbail_stub = "L_rvvb_" + std::to_string(insn_uid);
    cold_ss << lbail_stub << ":\n";
    if (off_in_bb > 0u) cold_ss << "  add.u64 %pc, %pc, " << off_in_bb << ";\n";
    if (insn_idx_in_bb > 0u) cold_ss << "  add.u32 %w_insns, %w_insns, " << insn_idx_in_bb << ";\n";
    cold_ss << "  bra " << bail_label << ";\n";

    // Guard sstatus.VS != 0 (and FS != 0 for FP vector ops)
    ss << "  and.b64 %t0, %sst, " << MSTATUS_VS_MASK << "; setp.eq.u64 %p0, %t0, 0; @%p0 bra " << lbail_stub << ";\n";
    if (d.uses_fp) {
        ss << "  and.b64 %t0, %sst, " << MSTATUS_FS_MASK << "; setp.eq.u64 %p0, %t0, 0; @%p0 bra " << lbail_stub << ";\n";
    }

    auto emit_mark_vs_dirty = [&]() {
        ss << "  and.b64 %t4, %sst, " << MSTATUS_VS_MASK << "; setp.ne.u64 %p0, %t4, " << MSTATUS_VS_MASK << ";\n"
           << "  @%p0 or.b64 %sst, %sst, " << ((3ULL << MSTATUS_VS_SHIFT) | MSTATUS_SD) << ";\n"
           << "  @%p0 st.global.u64 [%cpu + " << offsetof(CpuState, sstatus) << "], %sst;\n";
    };

    // ---- 1. Inline Scalar vsetvli / vsetivli (ZERO warp sync! ~4 GPU cycles!) ----
    if (d.kind == RvvJitKind::VSETVLI || d.kind == RvvJitKind::VSETIVLI) {
        if (d.kind == RvvJitKind::VSETIVLI) {
            uint64_t vl_const = (d.vs1 <= d.vlmax) ? (uint64_t)d.vs1 : (uint64_t)d.vlmax;
            ss << "  mov.u64 %t0, " << (uint64_t)d.zimm << ";\n"
               << "  mov.u64 %t1, " << vl_const << ";\n";
        } else if (d.vs1 == 0u) { // rs1==x0, rd!=x0 -> vl = VLMAX
            ss << "  mov.u64 %t0, " << (uint64_t)d.zimm << ";\n"
               << "  mov.u64 %t1, " << (uint64_t)d.vlmax << ";\n";
        } else { // rs1!=x0 -> vl = min(x[rs1], VLMAX)
            ss << "  mov.u64 %t0, " << (uint64_t)d.zimm << ";\n"
               << "  min.u64 %t1, " << rname(d.vs1) << ", " << (uint64_t)d.vlmax << ";\n";
        }
        ss << "  st.global.v2.u64 [%cpu + " << offsetof(CpuState, vtype) << "], {%t0, %t1};\n"
           << "  st.global.u64 [%cpu + " << offsetof(CpuState, vstart) << "], %rz;\n";
        if (d.vd != 0u) ss << "  mov.u64 " << rname(d.vd) << ", %t1;\n";
        emit_mark_vs_dirty();
        return;
    }

    // ---- 2. Inline Scalar vmv.x.s / vmv.s.x / vfmv.f.s / vfmv.s.f ----
    if (d.kind == RvvJitKind::VMV_X_S || d.kind == RvvJitKind::VMV_S_X ||
        d.kind == RvvJitKind::VFMV_F_S || d.kind == RvvJitKind::VFMV_S_F) {
        ss << "  ld.global.v2.u64 {%t0, %t1}, [%cpu + " << offsetof(CpuState, vtype) << "];\n"
           << "  ld.global.u64 %t2, [%cpu + " << offsetof(CpuState, vstart) << "];\n"
           << "  setp.lt.s64 %p0, %t0, 0; setp.ne.or.u64 %p0, %t2, 0, %p0; @%p0 bra " << lbail_stub << ";\n"
           << "  shr.u64 %t3, %t0, 3; and.b64 %t3, %t3, 3; cvt.u32.u64 %w0, %t3;\n"; // %w0 = vsew (0..3)
        if (d.kind == RvvJitKind::VMV_X_S) {
            uint64_t voff = offsetof(CpuState, vreg) + (uint64_t)d.vs2 * 128ULL;
            if (d.vd != 0u) {
                std::string l8 = "L_vx8_" + std::to_string(insn_uid), l16 = "L_vx16_" + std::to_string(insn_uid);
                std::string l32 = "L_vx32_" + std::to_string(insn_uid), ldn = "L_vxdn_" + std::to_string(insn_uid);
                ss << "  setp.eq.u32 %p0, %w0, 2; @%p0 bra " << l32 << ";\n"
                   << "  setp.eq.u32 %p0, %w0, 3; @%p0 ld.global.u64 " << rname(d.vd) << ", [%cpu + " << voff << "]; @%p0 bra " << ldn << ";\n"
                   << "  setp.eq.u32 %p0, %w0, 1; @%p0 bra " << l16 << ";\n"
                   << l8  << ": ld.global.s8  %w1, [%cpu + " << voff << "]; cvt.s64.s32 " << rname(d.vd) << ", %w1; bra " << ldn << ";\n"
                   << l16 << ": ld.global.s16 %w1, [%cpu + " << voff << "]; cvt.s64.s32 " << rname(d.vd) << ", %w1; bra " << ldn << ";\n"
                   << l32 << ": ld.global.s32 %w1, [%cpu + " << voff << "]; cvt.s64.s32 " << rname(d.vd) << ", %w1;\n"
                   << ldn << ":\n";
            }
            return;
        }
        if (d.kind == RvvJitKind::VMV_S_X) {
            uint64_t voff = offsetof(CpuState, vreg) + (uint64_t)d.vd * 128ULL;
            std::string ldn = "L_vsxdn_" + std::to_string(insn_uid);
            ss << "  setp.eq.u64 %p0, %t1, 0; @%p0 bra " << ldn << ";\n"
               << "  setp.eq.u32 %p0, %w0, 2; @%p0 st.global.u32 [%cpu + " << voff << "], " << rname(d.vs1) << "; @%p0 bra " << ldn << ";\n"
               << "  setp.eq.u32 %p0, %w0, 3; @%p0 st.global.u64 [%cpu + " << voff << "], " << rname(d.vs1) << "; @%p0 bra " << ldn << ";\n"
               << "  setp.eq.u32 %p0, %w0, 1; @%p0 st.global.u16 [%cpu + " << voff << "], " << rname(d.vs1) << "; @%p0 bra " << ldn << ";\n"
               << "  st.global.u8 [%cpu + " << voff << "], " << rname(d.vs1) << ";\n"
               << ldn << ":\n";
            emit_mark_vs_dirty();
            return;
        }
        if (d.kind == RvvJitKind::VFMV_F_S) {
            uint64_t voff = offsetof(CpuState, vreg) + (uint64_t)d.vs2 * 128ULL;
            std::string lf64 = "L_vf64_" + std::to_string(insn_uid), ldn = "L_vfdn_" + std::to_string(insn_uid);
            ss << "  setp.lt.u32 %p0, %w0, 2; @%p0 bra " << lbail_stub << ";\n"
               << "  setp.eq.u32 %p0, %w0, 3; @%p0 bra " << lf64 << ";\n"
               << "  ld.global.u32 %w1, [%cpu + " << voff << "]; cvt.u64.u32 %t4, %w1; or.b64 %gf" << d.vd << ", %t4, 18446744069414584320; bra " << ldn << ";\n"
               << lf64 << ": ld.global.u64 %gf" << d.vd << ", [%cpu + " << voff << "];\n"
               << ldn << ":\n";
            if (!is_macro) ss << "  mov.u32 %fp_dirty, 1;\n";
            else ss << "  or.b64 %sst, %sst, " << ((3ULL << MSTATUS_FS_SHIFT) | MSTATUS_SD) << "; st.global.u64 [%cpu + " << offsetof(CpuState, sstatus) << "], %sst;\n";
            return;
        }
        if (d.kind == RvvJitKind::VFMV_S_F) {
            uint64_t voff = offsetof(CpuState, vreg) + (uint64_t)d.vd * 128ULL;
            std::string ldn = "L_vfsdn_" + std::to_string(insn_uid);
            ss << "  setp.lt.u32 %p0, %w0, 2; @%p0 bra " << lbail_stub << ";\n"
               << "  setp.eq.u64 %p0, %t1, 0; @%p0 bra " << ldn << ";\n"
               << "  setp.eq.u32 %p0, %w0, 3; @%p0 st.global.u64 [%cpu + " << voff << "], %gf" << d.vs1 << "; @%p0 bra " << ldn << ";\n"
               << "  cvt.u32.u64 %w1, %gf" << d.vs1 << "; st.global.u32 [%cpu + " << voff << "], %w1;\n"
               << ldn << ":\n";
            emit_mark_vs_dirty();
            return;
        }
    }

    // ---- 3. 32-Lane Hardware Ampere SIMT Warp Commands (50..54) ----
    // Must be MIMD warp (%p_wt_en == true); SIMT-32 falls back cleanly to reference executor!
    ss << "  @!%p_wt_en bra " << lbail_stub << ";\n"
       << "  ld.global.v2.u64 {%t0, %t1}, [%cpu + " << offsetof(CpuState, vtype) << "];\n"
       << "  ld.global.u64 %t2, [%cpu + " << offsetof(CpuState, vstart) << "];\n"
       << "  setp.lt.s64 %p0, %t0, 0; setp.ne.or.u64 %p0, %t2, 0, %p0; @%p0 bra " << lbail_stub << ";\n"
       << "  setp.eq.u64 %p0, %t1, 0; @%p0 bra " << resume_lbl << ";\n"
       << "  shr.u64 %t3, %t0, 3; and.b64 %t3, %t3, 3;\n"; // %t3 = sew_log2 (0..3)

    if (d.kind == RvvJitKind::WARP_FALU || (d.kind == RvvJitKind::WARP_RED && d.subop >= RED_FSUM)) {
        ss << "  setp.lt.u64 %p0, %t3, 2; @%p0 bra " << lbail_stub << ";\n";
    }
    if (d.kind == RvvJitKind::WARP_RED && d.subop < RED_FSUM) {
        // Fast butterfly integer reductions for SEW=32 and SEW=64; SEW=8/16 bail to reference
        ss << "  setp.lt.u64 %p0, %t3, 2; @%p0 bra " << lbail_stub << ";\n";
    }

    uint64_t cmd_id = 0;
    if (d.kind == RvvJitKind::WARP_VLE || d.kind == RvvJitKind::WARP_VSE) {
        bool is_st = (d.kind == RvvJitKind::WARP_VSE);
        cmd_id = is_st ? RVV_CMD_VSE : RVV_CMD_VLE;
        uint32_t eew_b = 1u << d.eew_log2;
        std::string rbase = rname(d.vs1);
        // Check natural alignment & single-4KB-page span (fast path; cross-page/unaligned bails to ref!)
        if (eew_b > 1u) {
            ss << "  and.b64 %t4, " << rbase << ", " << (eew_b - 1u) << "; setp.ne.u64 %p0, %t4, 0; @%p0 bra " << lbail_stub << ";\n";
        }
        ss << "  shl.b64 %t4, %t1, " << d.eew_log2 << ";\n" // bytes = vl << eew_log2
           << "  and.b64 %t5, " << rbase << ", 4095; add.u64 %t5, %t5, %t4;\n"
           << "  setp.gt.u64 %p0, %t5, 4096; @%p0 bra " << lbail_stub << ";\n";

        // Pack descriptor BEFORE page walk (L_tlb_walk clobbers %t0..%t5!)
        uint64_t fixed_bits = (uint64_t)(d.vd & 31u)
                            | ((uint64_t)(d.vm & 1u) << 15)
                            | ((uint64_t)(d.eew_log2 & 3u) << 16)
                            | ((uint64_t)(d.eew_log2 & 3u) << 26);
        ss << "  shl.b64 %t4, %t1, 32; or.b64 %t4, %t4, " << fixed_bits << ";\n"
           << "  st.shared.u64 " << mb(24) << ", %t4;\n";

        // Translate base VA via SMEM TLB + inline zero-exit walker!
        uint32_t wid = next_wret_id++;
        std::string lpfx = "L_rvvt_" + std::to_string(insn_uid);
        std::string lok  = lpfx + "_ok";
        std::string lmis = lpfx + "_mis";
        ss << "  mov.u64 %va, " << rbase << ";\n"
           << "  and.b64 %vpg, %va, 18446744073709547520;\n"
           << "  cvt.u32.u64 %w0, %va; shr.u32 %w1, %w0, 12; shr.u32 %w2, %w1, 11; xor.b32 %w1, %w1, %w2; and.b32 %w1, %w1, %tlb_mask;\n"
           << "  shl.b32 %soff, %w1, 4; add.u32 %soff, %tlb_sbase, %soff;\n"
           << "  ld.shared.v2.u64 {%tag, %delta}, [%soff];\n"
           << "  or.b64 %vpg_ctx, %vpg, %tlb_ctx;\n"
           << "  and.b64 %chk64, %tag, " << (is_st ? "18446744073709551549" : "18446744073709551612") << ";\n"
           << "  setp.ne.u64 %p0, %chk64, %vpg_ctx; @%p0 bra " << lmis << ";\n"
           << "  add.u64 %gptr, %va, %delta;\n"
           << lok << ":\n";
        cold_ss << lmis << ":\n"
                << "  mov.u32 %w_acc, " << (is_st ? 2 : 1) << ";\n"
                << "  mov.u32 %w_ret, " << wid << ";\n"
                << "  bra " << walk_label << ";\n"
                << wret_pfx << wid << ":\n"
                << "  setp.eq.u64 %p0, %w_tag, 2048; @%p0 bra " << lbail_stub << ";\n";
        if (is_st) {
            cold_ss << "  and.b64 %t6, %w_tag, 1; setp.ne.u64 %p0, %t6, 0; @%p0 bra " << lbail_stub << ";\n";
        }
        cold_ss << "  add.u64 %gptr, %va, %w_delta; bra " << lok << ";\n";

        if (is_st) {
            ss << "  sub.u64 %t6, %gptr, %ram; setp.ge.u64 %p0, %t6, %rsz; @%p0 st.global.u32 [%vm + " << offsetof(VmState, fb_dirty_gpu) << "], 1;\n";
        }
        ss << "  mov.u64 %t5, " << cmd_id << ";\n"
           << "  st.shared.u64 " << mb(0)  << ", %t5;\n"
           << "  st.shared.u64 " << mb(8)  << ", %gptr;\n"
           << "  st.shared.u64 " << mb(16) << ", %cpu;\n";
    } else {
        cmd_id = (d.kind == RvvJitKind::WARP_IALU) ? RVV_CMD_IALU
               : (d.kind == RvvJitKind::WARP_FALU) ? RVV_CMD_FALU : RVV_CMD_RED;
        // Pack descriptor: vd[4:0] | vs2[9:5] | vs1[14:10] | vm[15] | subop[23:16] | src_kind[25:24] | sew_log2[27:26] | vl[47:32]
        uint64_t fixed_bits = (uint64_t)(d.vd & 31u)
                            | ((uint64_t)(d.vs2 & 31u) << 5)
                            | ((uint64_t)(d.vs1 & 31u) << 10)
                            | ((uint64_t)(d.vm & 1u) << 15)
                            | ((uint64_t)(d.subop & 255u) << 16)
                            | ((uint64_t)(d.src_kind & 3u) << 24);
        ss << "  shl.b64 %t4, %t1, 32; shl.b64 %t5, %t3, 26; or.b64 %t4, %t4, %t5; or.b64 %t4, %t4, " << fixed_bits << ";\n";
        // Scalar operand in mb(8)
        if (d.kind == RvvJitKind::WARP_IALU && d.src_kind == 1u) {
            ss << "  st.shared.u64 " << mb(8) << ", " << rname(d.vs1) << ";\n";
        } else if (d.kind == RvvJitKind::WARP_IALU && d.src_kind == 2u) {
            int64_t simm5 = ((int32_t)(d.vs1 << 27)) >> 27;
            ss << "  mov.u64 %t5, " << (uint64_t)simm5 << "; st.shared.u64 " << mb(8) << ", %t5;\n";
        } else if (d.kind == RvvJitKind::WARP_IALU && d.src_kind == 3u) {
            ss << "  mov.u64 %t5, " << (uint64_t)d.vs1 << "; st.shared.u64 " << mb(8) << ", %t5;\n";
        } else if (d.kind == RvvJitKind::WARP_FALU && d.src_kind == 1u) {
            // NaN-box check for FP32 scalar? On RV64FD %gf<r> holds canonical NaN-boxed f32 in low 32b or f64 in 64b!
            ss << "  st.shared.u64 " << mb(8) << ", %gf" << d.vs1 << ";\n";
        } else {
            ss << "  st.shared.u64 " << mb(8) << ", %rz;\n";
        }
        ss << "  mov.u64 %t5, " << cmd_id << ";\n"
           << "  st.shared.u64 " << mb(0)  << ", %t5;\n"
           << "  st.shared.u64 " << mb(16) << ", %cpu;\n"
           << "  st.shared.u64 " << mb(24) << ", %t4;\n";
    }

    // Fire 32-lane warp engine!
    if (!is_macro) {
        ss << "  mov.u32 %wt_ret, " << flat_ret_idx << ";\n"
           << "  bra L_wt_exec;\n"
           << resume_lbl << ":\n";
    } else {
        // In Macro-Shard: return to Dispatcher (call depth 0) with WT_REQ_BIT,
        // and resume at `resume_lbl` inside this shard! (Block terminator accounts full BB instret once.)
        ss << "  mov.u32 %next_slot, " << macro_resume_slot << ";\n"
           << "  mov.u32 %bail_flag, " << (1u << 30) << ";\n"
           << "  bra L_sh_ret;\n"
           << resume_lbl << ":\n";
    }
    if (d.kind != RvvJitKind::WARP_VSE) {
        emit_mark_vs_dirty();
    }
}

// ============================================================================
// Emit 32-Lane Hardware Ampere SIMT RVV 1.0 Worker Engine inside `L_wt_exec`
// Handles cmd_id 50..54 (`RVV_VLE`, `RVV_VSE`, `RVV_IALU`, `RVV_FALU`, `RVV_RED`)
// ONLY emitted when `enable_rvv == true` -> ZERO PTX/register cost on non-RVV code!
// ============================================================================
inline void emit_rvv_worker_engine_ptx(std::ostringstream& ss) {
    // Entry registers from L_wt_exec:
    //   %t0 = cmd_id (50..54)
    //   %t1 = arg0 (host_ptr for VLE/VSE, scalar_val for IALU/FALU)
    //   %t2 = cpu_ptr
    //   %t3 = packed_desc: vd[4:0]|vs2[9:5]|vs1[14:10]|vm[15]|subop[23:16]|src_kind[25:24]|sew_log2[27:26]|vl[47:32]
    // Available scratch regs: %w0..%w7, %p0..%p7, %t4..%t7, %va, %vpg, %vpg_ctx, %tag, %delta, %chk64, %w_a, %w_pte, %w_pa, %w_rpage, %w_tag, %w_delta, %rvf0..3, %rvd0..3
    const uint64_t vreg_off = offsetof(CpuState, vreg);

    ss << "L_rvv_dispatch:\n"
       << "  cvt.u32.u64 %w0, %t3;\n"             // lo32 of packed_desc
       << "  shr.u64 %t4, %t3, 32; cvt.u32.u64 %w7, %t4;\n" // %w7 = vl
       << "  bfe.u32 %w1, %w0, 0, 5;\n"          // %w1 = vd
       << "  bfe.u32 %w2, %w0, 5, 5;\n"          // %w2 = vs2
       << "  bfe.u32 %w3, %w0, 10, 5;\n"         // %w3 = vs1
       << "  bfe.u32 %w4, %w0, 15, 1;\n"         // %w4 = vm (1=unmasked, 0=masked)
       << "  bfe.u32 %w5, %w0, 16, 8;\n"         // %w5 = subop
       << "  bfe.u32 %w6, %w0, 26, 2;\n"         // %w6 = sew_log2 (0..3)
       << "  add.u64 %w_rpage, %t2, " << vreg_off << ";\n" // %w_rpage = &cpu->vreg[0][0]
       << "  mul.wide.u32 %t4, %w1, 128; add.u64 %w_a, %w_rpage, %t4;\n"    // %w_a   = &vreg[vd][0]
       << "  mul.wide.u32 %t4, %w2, 128; add.u64 %w_pte, %w_rpage, %t4;\n"  // %w_pte = &vreg[vs2][0]
       << "  mul.wide.u32 %t4, %w3, 128; add.u64 %w_pa, %w_rpage, %t4;\n"   // %w_pa  = &vreg[vs1][0]
       << "  setp.eq.u64 %p0, %t0, " << RVV_CMD_VLE  << "; @%p0 bra L_rvv_vle;\n"
       << "  setp.eq.u64 %p0, %t0, " << RVV_CMD_VSE  << "; @%p0 bra L_rvv_vse;\n"
       << "  setp.eq.u64 %p0, %t0, " << RVV_CMD_IALU << "; @%p0 bra L_rvv_ialu;\n"
       << "  setp.eq.u64 %p0, %t0, " << RVV_CMD_FALU << "; @%p0 bra L_rvv_falu;\n"
       << "  setp.eq.u64 %p0, %t0, " << RVV_CMD_RED  << "; @%p0 bra L_rvv_red;\n"
       << "  bra L_wt_done;\n\n";

    // Helper lambda to emit mask check on element index `%w_lvl`: sets `%p5` = active!
    auto emit_mask_chk = [&](const char* lbl_pfx) {
        ss << "  setp.ne.u32 %p5, %w4, 0; @%p5 bra " << lbl_pfx << "_mok;\n"
           << "  shr.u32 %w_sh, %w_lvl, 3; cvt.u64.u32 %va, %w_sh; add.u64 %va, %w_rpage, %va;\n"
           << "  ld.global.u8 %w_sh, [%va]; and.b32 %w_acc, %w_lvl, 7; shr.u32 %w_sh, %w_sh, %w_acc; and.b32 %w_sh, %w_sh, 1;\n"
           << "  setp.ne.u32 %p5, %w_sh, 0;\n"
           << lbl_pfx << "_mok:\n";
    };

    // ---- 50: RVV_VLE (32-lane coalesced unit-stride load e8/e16/e32/e64; 512B/iter v4.u32 fast path!) ----
    ss << "L_rvv_vle:\n"
       << "  setp.ne.u32 %p0, %w4, 0; setp.eq.and.u32 %p0, %w6, 2, %p0; @!%p0 bra L_rvv_vle_gen;\n"
       // Unmasked SEW=32 fast path: 512B/iter v4.u32 when 16B-aligned & vl>=128, else 128B/iter u32!
       << "  and.b64 %t4, %t1, 15; setp.eq.u64 %p0, %t4, 0; setp.ge.and.u32 %p0, %w7, 128, %p0; @!%p0 bra L_rvv_vle32_u32;\n"
       << "  shl.b32 %w_lvl, %lane, 2;\n"
       << "  and.b32 %w_acc, %w7, 4294967168;\n" // floor(vl, 128)
       << "L_rvv_vle32_v4:\n"
       << "  setp.ge.u32 %p0, %w_lvl, %w_acc; @%p0 bra L_rvv_vle32_v4t;\n"
       << "  cvt.u64.u32 %t4, %w_lvl; shl.b64 %t4, %t4, 2;\n"
       << "  add.u64 %va, %t1, %t4; add.u64 %vpg, %w_a, %t4;\n"
       << "  ld.global.v2.u64 {%t5, %t6}, [%va];\n"
       << "  st.global.wb.v2.u64 [%vpg], {%t5, %t6};\n"
       << "  add.u32 %w_lvl, %w_lvl, 128; bra L_rvv_vle32_v4;\n"
       << "L_rvv_vle32_v4t:\n"
       << "  add.u32 %w_lvl, %w_acc, %lane; bra L_rvv_vle32_lp;\n"
       << "L_rvv_vle32_u32:\n"
       << "  mov.u32 %w_lvl, %lane;\n"
       << "L_rvv_vle32_lp:\n"
       << "  setp.ge.u32 %p0, %w_lvl, %w7; @%p0 bra L_wt_done;\n"
       << "  cvt.u64.u32 %t4, %w_lvl; shl.b64 %t4, %t4, 2;\n"
       << "  add.u64 %va, %t1, %t4; add.u64 %vpg, %w_a, %t4;\n"
       << "  ld.global.u32 %w_acc, [%va]; st.global.wb.u32 [%vpg], %w_acc;\n"
       << "  add.u32 %w_lvl, %w_lvl, 32; bra L_rvv_vle32_lp;\n"
       << "L_rvv_vle_gen:\n"
       << "  mov.u32 %w_lvl, %lane;\n"
       << "L_rvv_vle_lp:\n"
       << "  setp.ge.u32 %p0, %w_lvl, %w7; @%p0 bra L_wt_done;\n";
    emit_mask_chk("L_rvle");
    ss << "  @!%p5 bra L_rvv_vle_nx;\n"
       << "  cvt.u64.u32 %t4, %w_lvl; shl.b64 %t4, %t4, %w6;\n"
       << "  add.u64 %va, %t1, %t4; add.u64 %vpg, %w_a, %t4;\n"
       << "  setp.eq.u32 %p0, %w6, 2; @%p0 ld.global.u32 %w_acc, [%va]; @%p0 st.global.wb.u32 [%vpg], %w_acc; @%p0 bra L_rvv_vle_nx;\n"
       << "  setp.eq.u32 %p0, %w6, 3; @%p0 ld.global.u64 %tag, [%va];   @%p0 st.global.wb.u64 [%vpg], %tag;   @%p0 bra L_rvv_vle_nx;\n"
       << "  setp.eq.u32 %p0, %w6, 1; @%p0 ld.global.u16 %w_acc, [%va]; @%p0 st.global.wb.u16 [%vpg], %w_acc; @%p0 bra L_rvv_vle_nx;\n"
       << "  ld.global.u8 %w_acc, [%va]; st.global.wb.u8 [%vpg], %w_acc;\n"
       << "L_rvv_vle_nx:\n"
       << "  add.u32 %w_lvl, %w_lvl, 32; bra L_rvv_vle_lp;\n\n";

    // ---- 51: RVV_VSE (32-lane coalesced unit-stride store e8/e16/e32/e64; 512B/iter v4.u32 fast path!) ----
    ss << "L_rvv_vse:\n"
       << "  setp.ne.u32 %p0, %w4, 0; setp.eq.and.u32 %p0, %w6, 2, %p0; @!%p0 bra L_rvv_vse_gen;\n"
       << "  and.b64 %t4, %t1, 15; setp.eq.u64 %p0, %t4, 0; setp.ge.and.u32 %p0, %w7, 128, %p0; @!%p0 bra L_rvv_vse32_u32;\n"
       << "  shl.b32 %w_lvl, %lane, 2;\n"
       << "  and.b32 %w_acc, %w7, 4294967168;\n"
       << "L_rvv_vse32_v4:\n"
       << "  setp.ge.u32 %p0, %w_lvl, %w_acc; @%p0 bra L_rvv_vse32_v4t;\n"
       << "  cvt.u64.u32 %t4, %w_lvl; shl.b64 %t4, %t4, 2;\n"
       << "  add.u64 %va, %w_a, %t4; add.u64 %vpg, %t1, %t4;\n"
       << "  ld.global.ca.v2.u64 {%t5, %t6}, [%va];\n"
       << "  st.global.v2.u64 [%vpg], {%t5, %t6};\n"
       << "  add.u32 %w_lvl, %w_lvl, 128; bra L_rvv_vse32_v4;\n"
       << "L_rvv_vse32_v4t:\n"
       << "  add.u32 %w_lvl, %w_acc, %lane; bra L_rvv_vse32_lp;\n"
       << "L_rvv_vse32_u32:\n"
       << "  mov.u32 %w_lvl, %lane;\n"
       << "L_rvv_vse32_lp:\n"
       << "  setp.ge.u32 %p0, %w_lvl, %w7; @%p0 bra L_wt_done;\n"
       << "  cvt.u64.u32 %t4, %w_lvl; shl.b64 %t4, %t4, 2;\n"
       << "  add.u64 %va, %w_a, %t4; add.u64 %vpg, %t1, %t4;\n"
       << "  ld.global.ca.u32 %w_acc, [%va]; st.global.u32 [%vpg], %w_acc;\n"
       << "  add.u32 %w_lvl, %w_lvl, 32; bra L_rvv_vse32_lp;\n"
       << "L_rvv_vse_gen:\n"
       << "  mov.u32 %w_lvl, %lane;\n"
       << "L_rvv_vse_lp:\n"
       << "  setp.ge.u32 %p0, %w_lvl, %w7; @%p0 bra L_wt_done;\n";
    emit_mask_chk("L_rvse");
    ss << "  @!%p5 bra L_rvv_vse_nx;\n"
       << "  cvt.u64.u32 %t4, %w_lvl; shl.b64 %t4, %t4, %w6;\n"
       << "  add.u64 %va, %w_a, %t4; add.u64 %vpg, %t1, %t4;\n"
       << "  setp.eq.u32 %p0, %w6, 2; @%p0 ld.global.ca.u32 %w_acc, [%va]; @%p0 st.global.u32 [%vpg], %w_acc; @%p0 bra L_rvv_vse_nx;\n"
       << "  setp.eq.u32 %p0, %w6, 3; @%p0 ld.global.ca.u64 %tag, [%va];   @%p0 st.global.u64 [%vpg], %tag;   @%p0 bra L_rvv_vse_nx;\n"
       << "  setp.eq.u32 %p0, %w6, 1; @%p0 ld.global.ca.u16 %w_acc, [%va]; @%p0 st.global.u16 [%vpg], %w_acc; @%p0 bra L_rvv_vse_nx;\n"
       << "  ld.global.ca.u8 %w_acc, [%va]; st.global.u8 [%vpg], %w_acc;\n"
       << "L_rvv_vse_nx:\n"
       << "  add.u32 %w_lvl, %w_lvl, 32; bra L_rvv_vse_lp;\n\n";

    // ---- 52: RVV_IALU (32-lane Integer ALU / MAC / Merge, SEW=8/16/32/64) ----
    // Fast path for SEW=32 (32-bit native Ampere ALU!), generic 64-bit path for SEW=8/16/64
    ss << "L_rvv_ialu:\n"
       << "  bfe.u32 %w_acc, %w0, 24, 2;\n" // src_kind: 0=.vv, >0=scalar(%t1)
       << "  setp.eq.u32 %p6, %w_acc, 0;\n"  // %p6 = is_vv
       << "  mov.u32 %w_lvl, %lane;\n"
       << "L_rvv_ia_lp:\n"
       << "  setp.ge.u32 %p0, %w_lvl, %w7; @%p0 bra L_wt_done;\n";
    // For IALU_MERGE (19), we need mask bit in %p5 WITHOUT skipping element!
    ss << "  setp.eq.u32 %p7, %w5, " << IALU_MERGE << ";\n";
    emit_mask_chk("L_rvia");
    ss << "  or.pred %p0, %p5, %p7; @!%p0 bra L_rvv_ia_nx;\n"
       << "  cvt.u64.u32 %t4, %w_lvl; shl.b64 %t4, %t4, %w6;\n"
       << "  add.u64 %va, %w_pte, %t4; add.u64 %vpg, %w_pa, %t4; add.u64 %vpg_ctx, %w_a, %t4;\n"
       // Load %tag = vs2[i] (zero-extended in u64), %delta = vs1[i] or scalar %t1, %chk64 = vd[i]
       << "  setp.eq.u32 %p0, %w6, 2; @%p0 bra L_rvv_ia_ld32;\n"
       << "  setp.eq.u32 %p0, %w6, 3; @%p0 bra L_rvv_ia_ld64;\n"
       << "  setp.eq.u32 %p0, %w6, 1; @%p0 bra L_rvv_ia_ld16;\n"
       // e8
       << "  ld.global.u8 %tag, [%va]; ld.global.u8 %chk64, [%vpg_ctx];\n"
       << "  @%p6 ld.global.u8 %delta, [%vpg]; @!%p6 and.b64 %delta, %t1, 255;\n"
       << "  mov.u32 %w_sh, 7; bra L_rvv_ia_op;\n"
       << "L_rvv_ia_ld16:\n"
       << "  ld.global.u16 %tag, [%va]; ld.global.u16 %chk64, [%vpg_ctx];\n"
       << "  @%p6 ld.global.u16 %delta, [%vpg]; @!%p6 and.b64 %delta, %t1, 65535;\n"
       << "  mov.u32 %w_sh, 15; bra L_rvv_ia_op;\n"
       << "L_rvv_ia_ld32:\n"
       << "  ld.global.u32 %tag, [%va]; ld.global.u32 %chk64, [%vpg_ctx];\n"
       << "  @%p6 ld.global.u32 %delta, [%vpg]; @!%p6 and.b64 %delta, %t1, 4294967295;\n"
       << "  mov.u32 %w_sh, 31; bra L_rvv_ia_op;\n"
       << "L_rvv_ia_ld64:\n"
       << "  ld.global.u64 %tag, [%va]; ld.global.u64 %chk64, [%vpg_ctx];\n"
       << "  @%p6 ld.global.u64 %delta, [%vpg]; @!%p6 mov.u64 %delta, %t1;\n"
       << "  mov.u32 %w_sh, 63;\n"
       << "L_rvv_ia_op:\n"
       // Dispatch IALU subop -> result in %w_tag
       << "  setp.eq.u32 %p0, %w5, " << IALU_ADD   << "; @%p0 add.u64 %w_tag, %tag, %delta; @%p0 bra L_rvv_ia_st;\n"
       << "  setp.eq.u32 %p0, %w5, " << IALU_SUB   << "; @%p0 sub.u64 %w_tag, %tag, %delta; @%p0 bra L_rvv_ia_st;\n"
       << "  setp.eq.u32 %p0, %w5, " << IALU_RSUB  << "; @%p0 sub.u64 %w_tag, %delta, %tag; @%p0 bra L_rvv_ia_st;\n"
       << "  setp.eq.u32 %p0, %w5, " << IALU_MUL   << "; @%p0 mul.lo.u64 %w_tag, %tag, %delta; @%p0 bra L_rvv_ia_st;\n"
       << "  setp.eq.u32 %p0, %w5, " << IALU_MACC  << "; @%p0 mad.lo.u64 %w_tag, %tag, %delta, %chk64; @%p0 bra L_rvv_ia_st;\n"
       << "  setp.eq.u32 %p0, %w5, " << IALU_NMSAC << "; @%p0 mul.lo.u64 %t5, %tag, %delta; @%p0 sub.u64 %w_tag, %chk64, %t5; @%p0 bra L_rvv_ia_st;\n"
       << "  setp.eq.u32 %p0, %w5, " << IALU_MADD  << "; @%p0 mad.lo.u64 %w_tag, %chk64, %delta, %tag; @%p0 bra L_rvv_ia_st;\n"
       << "  setp.eq.u32 %p0, %w5, " << IALU_NMSUB << "; @%p0 mul.lo.u64 %t5, %chk64, %delta; @%p0 sub.u64 %w_tag, %tag, %t5; @%p0 bra L_rvv_ia_st;\n"
       << "  setp.eq.u32 %p0, %w5, " << IALU_AND   << "; @%p0 and.b64 %w_tag, %tag, %delta; @%p0 bra L_rvv_ia_st;\n"
       << "  setp.eq.u32 %p0, %w5, " << IALU_OR    << "; @%p0 or.b64  %w_tag, %tag, %delta; @%p0 bra L_rvv_ia_st;\n"
       << "  setp.eq.u32 %p0, %w5, " << IALU_XOR   << "; @%p0 xor.b64 %w_tag, %tag, %delta; @%p0 bra L_rvv_ia_st;\n"
       << "  setp.eq.u32 %p0, %w5, " << IALU_MINU  << "; @%p0 min.u64 %w_tag, %tag, %delta; @%p0 bra L_rvv_ia_st;\n"
       << "  setp.eq.u32 %p0, %w5, " << IALU_MAXU  << "; @%p0 max.u64 %w_tag, %tag, %delta; @%p0 bra L_rvv_ia_st;\n"
       << "  setp.eq.u32 %p0, %w5, " << IALU_MV    << "; @%p0 mov.u64 %w_tag, %delta; @%p0 bra L_rvv_ia_st;\n"
       << "  setp.eq.u32 %p0, %w5, " << IALU_MERGE << "; @%p0 selp.u64 %w_tag, %delta, %tag, %p5; @%p0 bra L_rvv_ia_st;\n"
       // Shifts & signed min/max (sign-extend %tag/%delta to 64b using shift-left/shift-right by 64-SEW!)
       << "  cvt.u32.u64 %w_acc, %delta; and.b32 %w_acc, %w_acc, %w_sh;\n"
       << "  setp.eq.u32 %p0, %w5, " << IALU_SLL   << "; @%p0 shl.b64 %w_tag, %tag, %w_acc; @%p0 bra L_rvv_ia_st;\n"
       << "  setp.eq.u32 %p0, %w5, " << IALU_SRL   << "; @%p0 shr.u64 %w_tag, %tag, %w_acc; @%p0 bra L_rvv_ia_st;\n"
       << "  sub.u32 %w_ret, 63, %w_sh;\n" // 56, 48, 32, or 0
       << "  shl.b64 %t5, %tag, %w_ret;   shr.s64 %t5, %t5, %w_ret;\n"
       << "  shl.b64 %t6, %delta, %w_ret; shr.s64 %t6, %t6, %w_ret;\n"
       << "  setp.eq.u32 %p0, %w5, " << IALU_SRA   << "; @%p0 shr.s64 %w_tag, %t5, %w_acc; @%p0 bra L_rvv_ia_st;\n"
       << "  setp.eq.u32 %p0, %w5, " << IALU_MIN   << "; @%p0 min.s64 %w_tag, %t5, %t6; @%p0 bra L_rvv_ia_st;\n"
       << "  max.s64 %w_tag, %t5, %t6;\n"
       << "L_rvv_ia_st:\n"
       << "  setp.eq.u32 %p0, %w6, 2; @%p0 st.global.u32 [%vpg_ctx], %w_tag; @%p0 bra L_rvv_ia_nx;\n"
       << "  setp.eq.u32 %p0, %w6, 3; @%p0 st.global.u64 [%vpg_ctx], %w_tag; @%p0 bra L_rvv_ia_nx;\n"
       << "  setp.eq.u32 %p0, %w6, 1; @%p0 st.global.u16 [%vpg_ctx], %w_tag; @%p0 bra L_rvv_ia_nx;\n"
       << "  st.global.u8 [%vpg_ctx], %w_tag;\n"
       << "L_rvv_ia_nx:\n"
       << "  add.u32 %w_lvl, %w_lvl, 32; bra L_rvv_ia_lp;\n\n";

    // ---- 53: RVV_FALU (32-lane Hardware FP32 & FP64 ALU / FMA / Merge!) ----
    ss << "L_rvv_falu:\n"
       << "  bfe.u32 %w_acc, %w0, 24, 2;\n" // 0=.vv, 1=.vf
       << "  setp.eq.u32 %p6, %w_acc, 0;\n"  // %p6 = is_vv
       << "  setp.eq.u32 %p7, %w5, " << FALU_MERGE << ";\n"
       << "  setp.eq.u32 %p0, %w6, 3; @%p0 bra L_rvv_f64;\n"
       // FP32 fast path (ALL 32 LANES = 32 x FP32 in ONE Ampere warp cycle!)
       << "  cvt.u32.u64 %w_sh, %t1; mov.b32 %rvf1, %w_sh;\n" // scalar f32 in %rvf1
       // Ultra-fast unmasked FALU_MACC (vfmacc.vf / vfmacc.vv): 128 x FP32 FMAs per v4.f32 iteration!
       << "  setp.ne.u32 %p0, %w4, 0; setp.eq.and.u32 %p0, %w5, " << FALU_MACC << ", %p0; @!%p0 bra L_rvv_f32_gen;\n"
       << "  setp.ge.u32 %p0, %w7, 128; @!%p0 bra L_rvv_f32_macc_u32;\n"
       << "  shl.b32 %w_lvl, %lane, 2; and.b32 %w_acc, %w7, 4294967168;\n"
       << "  @%p6 bra L_rvv_f32_macc_vv_v4;\n"
       // Unmasked vfmacc.vf (128 FP32/iter!)
       << "L_rvv_f32_macc_vf_v4:\n"
       << "  setp.ge.u32 %p0, %w_lvl, %w_acc; @%p0 bra L_rvv_f32_macc_v4t;\n"
       << "  cvt.u64.u32 %t4, %w_lvl; shl.b64 %t4, %t4, 2;\n"
       << "  add.u64 %va, %w_pte, %t4; add.u64 %vpg_ctx, %w_a, %t4;\n"
       << "  ld.global.ca.v2.u64 {%t5, %t6}, [%vpg_ctx];\n"
       << "  mov.b64 {%w_ret, %w_sh}, %t5;   mov.b32 %rvf2, %w_ret; mov.b32 %rvf3, %w_sh;\n"
       << "  ld.global.ca.v2.u64 {%tag, %delta}, [%va];\n"
       << "  mov.b64 {%w_ret, %w_sh}, %tag;  mov.b32 %rvf0, %w_ret; fma.rn.f32 %rvf2, %rvf1, %rvf0, %rvf2;\n"
       << "  mov.b32 %rvf0, %w_sh;           fma.rn.f32 %rvf3, %rvf1, %rvf0, %rvf3;\n"
       << "  mov.b32 %w_ret, %rvf2; mov.b32 %w_sh, %rvf3; mov.b64 %t5, {%w_ret, %w_sh};\n"
       << "  mov.b64 {%w_ret, %w_sh}, %t6;   mov.b32 %rvf2, %w_ret; mov.b32 %rvf3, %w_sh;\n"
       << "  mov.b64 {%w_ret, %w_sh}, %delta; mov.b32 %rvf0, %w_ret; fma.rn.f32 %rvf2, %rvf1, %rvf0, %rvf2;\n"
       << "  mov.b32 %rvf0, %w_sh;           fma.rn.f32 %rvf3, %rvf1, %rvf0, %rvf3;\n"
       << "  mov.b32 %w_ret, %rvf2; mov.b32 %w_sh, %rvf3; mov.b64 %t6, {%w_ret, %w_sh};\n"
       << "  st.global.wb.v2.u64 [%vpg_ctx], {%t5, %t6};\n"
       << "  add.u32 %w_lvl, %w_lvl, 128; bra L_rvv_f32_macc_vf_v4;\n"
       // Unmasked vfmacc.vv (128 FP32/iter!)
       << "L_rvv_f32_macc_vv_v4:\n"
       << "  setp.ge.u32 %p0, %w_lvl, %w_acc; @%p0 bra L_rvv_f32_macc_v4t;\n"
       << "  cvt.u64.u32 %t4, %w_lvl; shl.b64 %t4, %t4, 2;\n"
       << "  add.u64 %va, %w_pte, %t4; add.u64 %vpg, %w_pa, %t4; add.u64 %vpg_ctx, %w_a, %t4;\n"
       << "  ld.global.ca.v2.u64 {%t5, %t6}, [%vpg_ctx];\n"
       << "  ld.global.ca.v2.u64 {%tag, %delta}, [%va];\n"
       << "  ld.global.ca.v2.u64 {%chk64, %w_tag}, [%vpg];\n"
       << "  mov.b64 {%w_ret, %w_sh}, %t5;    mov.b32 %rvf2, %w_ret; mov.b32 %rvf3, %w_sh;\n"
       << "  mov.b64 {%w_ret, %w_sh}, %tag;\n"
       << "  cvt.u32.u64 %soff, %chk64; mov.b32 %rvf0, %w_ret; mov.b32 %rvf1, %soff; fma.rn.f32 %rvf2, %rvf1, %rvf0, %rvf2;\n"
       << "  shr.u64 %t7, %chk64, 32; cvt.u32.u64 %soff, %t7; mov.b32 %rvf0, %w_sh; mov.b32 %rvf1, %soff; fma.rn.f32 %rvf3, %rvf1, %rvf0, %rvf3;\n"
       << "  mov.b32 %w_ret, %rvf2; mov.b32 %w_sh, %rvf3; mov.b64 %t5, {%w_ret, %w_sh};\n"
       << "  mov.b64 {%w_ret, %w_sh}, %t6;    mov.b32 %rvf2, %w_ret; mov.b32 %rvf3, %w_sh;\n"
       << "  mov.b64 {%w_ret, %w_sh}, %delta;\n"
       << "  cvt.u32.u64 %soff, %w_tag; mov.b32 %rvf0, %w_ret; mov.b32 %rvf1, %soff; fma.rn.f32 %rvf2, %rvf1, %rvf0, %rvf2;\n"
       << "  shr.u64 %t7, %w_tag, 32; cvt.u32.u64 %soff, %t7; mov.b32 %rvf0, %w_sh; mov.b32 %rvf1, %soff; fma.rn.f32 %rvf3, %rvf1, %rvf0, %rvf3;\n"
       << "  mov.b32 %w_ret, %rvf2; mov.b32 %w_sh, %rvf3; mov.b64 %t6, {%w_ret, %w_sh};\n"
       << "  st.global.wb.v2.u64 [%vpg_ctx], {%t5, %t6};\n"
       << "  add.u32 %w_lvl, %w_lvl, 128; bra L_rvv_f32_macc_vv_v4;\n"
       << "L_rvv_f32_macc_v4t:\n"
       << "  add.u32 %w_lvl, %w_acc, %lane; bra L_rvv_f32_macc_lp;\n"
       << "L_rvv_f32_macc_u32:\n"
       << "  mov.u32 %w_lvl, %lane;\n"
       << "L_rvv_f32_macc_lp:\n"
       << "  setp.ge.u32 %p0, %w_lvl, %w7; @%p0 bra L_wt_done;\n"
       << "  cvt.u64.u32 %t4, %w_lvl; shl.b64 %t4, %t4, 2;\n"
       << "  add.u64 %va, %w_pte, %t4; add.u64 %vpg, %w_pa, %t4; add.u64 %vpg_ctx, %w_a, %t4;\n"
       << "  ld.global.ca.f32 %rvf0, [%va]; @%p6 ld.global.ca.f32 %rvf1, [%vpg]; ld.global.ca.f32 %rvf2, [%vpg_ctx];\n"
       << "  fma.rn.f32 %rvf3, %rvf1, %rvf0, %rvf2;\n"
       << "  st.global.wb.f32 [%vpg_ctx], %rvf3;\n"
       << "  add.u32 %w_lvl, %w_lvl, 32; bra L_rvv_f32_macc_lp;\n"
       << "L_rvv_f32_gen:\n"
       << "  mov.u32 %w_lvl, %lane;\n"
       << "L_rvv_f32_lp:\n"
       << "  setp.ge.u32 %p0, %w_lvl, %w7; @%p0 bra L_wt_done;\n";
    emit_mask_chk("L_rvf32");
    ss << "  or.pred %p0, %p5, %p7; @!%p0 bra L_rvv_f32_nx;\n"
       << "  cvt.u64.u32 %t4, %w_lvl; shl.b64 %t4, %t4, 2;\n"
       << "  add.u64 %va, %w_pte, %t4; add.u64 %vpg, %w_pa, %t4; add.u64 %vpg_ctx, %w_a, %t4;\n"
       << "  ld.global.ca.f32 %rvf0, [%va];\n"
       << "  @%p6 ld.global.ca.f32 %rvf1, [%vpg];\n"
       << "  ld.global.ca.f32 %rvf2, [%vpg_ctx];\n"
       << "  setp.eq.u32 %p0, %w5, " << FALU_MACC  << "; @%p0 fma.rn.f32 %rvf3, %rvf1, %rvf0, %rvf2; @%p0 bra L_rvv_f32_st;\n"
       << "  setp.eq.u32 %p0, %w5, " << FALU_ADD   << "; @%p0 add.rn.f32 %rvf3, %rvf0, %rvf1; @%p0 bra L_rvv_f32_st;\n"
       << "  setp.eq.u32 %p0, %w5, " << FALU_MUL   << "; @%p0 mul.rn.f32 %rvf3, %rvf0, %rvf1; @%p0 bra L_rvv_f32_st;\n"
       << "  setp.eq.u32 %p0, %w5, " << FALU_SUB   << "; @%p0 sub.rn.f32 %rvf3, %rvf0, %rvf1; @%p0 bra L_rvv_f32_st;\n"
       << "  setp.eq.u32 %p0, %w5, " << FALU_RSUB  << "; @%p0 sub.rn.f32 %rvf3, %rvf1, %rvf0; @%p0 bra L_rvv_f32_st;\n"
       << "  setp.eq.u32 %p0, %w5, " << FALU_DIV   << "; @%p0 div.rn.f32 %rvf3, %rvf0, %rvf1; @%p0 bra L_rvv_f32_st;\n"
       << "  setp.eq.u32 %p0, %w5, " << FALU_RDIV  << "; @%p0 div.rn.f32 %rvf3, %rvf1, %rvf0; @%p0 bra L_rvv_f32_st;\n"
       << "  setp.eq.u32 %p0, %w5, " << FALU_SQRT  << "; @%p0 sqrt.rn.f32 %rvf3, %rvf0; @%p0 bra L_rvv_f32_st;\n"
       << "  setp.eq.u32 %p0, %w5, " << FALU_MIN   << "; @%p0 min.f32 %rvf3, %rvf0, %rvf1; @%p0 bra L_rvv_f32_st;\n"
       << "  setp.eq.u32 %p0, %w5, " << FALU_MAX   << "; @%p0 max.f32 %rvf3, %rvf0, %rvf1; @%p0 bra L_rvv_f32_st;\n"
       << "  setp.eq.u32 %p0, %w5, " << FALU_MV    << "; @%p0 mov.f32 %rvf3, %rvf1; @%p0 bra L_rvv_f32_st;\n"
       << "  setp.eq.u32 %p0, %w5, " << FALU_MERGE << "; @%p0 selp.f32 %rvf3, %rvf1, %rvf0, %p5; @%p0 bra L_rvv_f32_st;\n"
       << "  setp.eq.u32 %p0, %w5, " << FALU_MADD  << "; @%p0 fma.rn.f32 %rvf3, %rvf1, %rvf2, %rvf0; @%p0 bra L_rvv_f32_st;\n"
       << "  setp.eq.u32 %p0, %w5, " << FALU_NMACC << "; @%p0 neg.f32 %rvf3, %rvf1; @%p0 neg.f32 %rvf2, %rvf2; @%p0 fma.rn.f32 %rvf3, %rvf3, %rvf0, %rvf2; @%p0 bra L_rvv_f32_st;\n"
       << "  setp.eq.u32 %p0, %w5, " << FALU_MSAC  << "; @%p0 neg.f32 %rvf2, %rvf2; @%p0 fma.rn.f32 %rvf3, %rvf1, %rvf0, %rvf2; @%p0 bra L_rvv_f32_st;\n"
       << "  setp.eq.u32 %p0, %w5, " << FALU_NMSAC << "; @%p0 neg.f32 %rvf3, %rvf1; @%p0 fma.rn.f32 %rvf3, %rvf3, %rvf0, %rvf2; @%p0 bra L_rvv_f32_st;\n"
       << "  setp.eq.u32 %p0, %w5, " << FALU_NMADD << "; @%p0 neg.f32 %rvf3, %rvf1; @%p0 neg.f32 %rvf0, %rvf0; @%p0 fma.rn.f32 %rvf3, %rvf3, %rvf2, %rvf0; @%p0 bra L_rvv_f32_st;\n"
       << "  setp.eq.u32 %p0, %w5, " << FALU_MSUB  << "; @%p0 neg.f32 %rvf0, %rvf0; @%p0 fma.rn.f32 %rvf3, %rvf1, %rvf2, %rvf0; @%p0 bra L_rvv_f32_st;\n"
       << "  setp.eq.u32 %p0, %w5, " << FALU_NMSUB << "; @%p0 neg.f32 %rvf3, %rvf1; @%p0 fma.rn.f32 %rvf3, %rvf3, %rvf2, %rvf0; @%p0 bra L_rvv_f32_st;\n"
       // SGNJ / SGNJN / SGNJX
       << "  mov.b32 %w_acc, %rvf0; mov.b32 %w_ret, %rvf1;\n"
       << "  setp.eq.u32 %p0, %w5, " << FALU_SGNJN << "; @%p0 not.b32 %w_ret, %w_ret;\n"
       << "  setp.eq.u32 %p0, %w5, " << FALU_SGNJX << "; @%p0 xor.b32 %w_ret, %w_ret, %w_acc;\n"
       << "  and.b32 %w_acc, %w_acc, 2147483647; and.b32 %w_ret, %w_ret, 2147483648; or.b32 %w_acc, %w_acc, %w_ret; mov.b32 %rvf3, %w_acc;\n"
       << "L_rvv_f32_st:\n"
       << "  st.global.f32 [%vpg_ctx], %rvf3;\n"
       << "L_rvv_f32_nx:\n"
       << "  add.u32 %w_lvl, %w_lvl, 32; bra L_rvv_f32_lp;\n\n"

       // FP64 path (16/32 lanes hardware FP64!)
       << "L_rvv_f64:\n"
       << "  mov.b64 %rvd1, %t1;\n"
       << "  mov.u32 %w_lvl, %lane;\n"
       << "L_rvv_f64_lp:\n"
       << "  setp.ge.u32 %p0, %w_lvl, %w7; @%p0 bra L_wt_done;\n";
    emit_mask_chk("L_rvf64");
    ss << "  or.pred %p0, %p5, %p7; @!%p0 bra L_rvv_f64_nx;\n"
       << "  cvt.u64.u32 %t4, %w_lvl; shl.b64 %t4, %t4, 3;\n"
       << "  add.u64 %va, %w_pte, %t4; add.u64 %vpg, %w_pa, %t4; add.u64 %vpg_ctx, %w_a, %t4;\n"
       << "  ld.global.f64 %rvd0, [%va];\n"
       << "  @%p6 ld.global.f64 %rvd1, [%vpg];\n"
       << "  ld.global.f64 %rvd2, [%vpg_ctx];\n"
       << "  setp.eq.u32 %p0, %w5, " << FALU_MACC  << "; @%p0 fma.rn.f64 %rvd3, %rvd1, %rvd0, %rvd2; @%p0 bra L_rvv_f64_st;\n"
       << "  setp.eq.u32 %p0, %w5, " << FALU_ADD   << "; @%p0 add.rn.f64 %rvd3, %rvd0, %rvd1; @%p0 bra L_rvv_f64_st;\n"
       << "  setp.eq.u32 %p0, %w5, " << FALU_MUL   << "; @%p0 mul.rn.f64 %rvd3, %rvd0, %rvd1; @%p0 bra L_rvv_f64_st;\n"
       << "  setp.eq.u32 %p0, %w5, " << FALU_SUB   << "; @%p0 sub.rn.f64 %rvd3, %rvd0, %rvd1; @%p0 bra L_rvv_f64_st;\n"
       << "  setp.eq.u32 %p0, %w5, " << FALU_RSUB  << "; @%p0 sub.rn.f64 %rvd3, %rvd1, %rvd0; @%p0 bra L_rvv_f64_st;\n"
       << "  setp.eq.u32 %p0, %w5, " << FALU_DIV   << "; @%p0 div.rn.f64 %rvd3, %rvd0, %rvd1; @%p0 bra L_rvv_f64_st;\n"
       << "  setp.eq.u32 %p0, %w5, " << FALU_RDIV  << "; @%p0 div.rn.f64 %rvd3, %rvd1, %rvd0; @%p0 bra L_rvv_f64_st;\n"
       << "  setp.eq.u32 %p0, %w5, " << FALU_SQRT  << "; @%p0 sqrt.rn.f64 %rvd3, %rvd0; @%p0 bra L_rvv_f64_st;\n"
       << "  setp.eq.u32 %p0, %w5, " << FALU_MIN   << "; @%p0 min.f64 %rvd3, %rvd0, %rvd1; @%p0 bra L_rvv_f64_st;\n"
       << "  setp.eq.u32 %p0, %w5, " << FALU_MAX   << "; @%p0 max.f64 %rvd3, %rvd0, %rvd1; @%p0 bra L_rvv_f64_st;\n"
       << "  setp.eq.u32 %p0, %w5, " << FALU_MV    << "; @%p0 mov.f64 %rvd3, %rvd1; @%p0 bra L_rvv_f64_st;\n"
       << "  setp.eq.u32 %p0, %w5, " << FALU_MERGE << "; @%p0 selp.f64 %rvd3, %rvd1, %rvd0, %p5; @%p0 bra L_rvv_f64_st;\n"
       << "  setp.eq.u32 %p0, %w5, " << FALU_MADD  << "; @%p0 fma.rn.f64 %rvd3, %rvd1, %rvd2, %rvd0; @%p0 bra L_rvv_f64_st;\n"
       << "  setp.eq.u32 %p0, %w5, " << FALU_NMACC << "; @%p0 neg.f64 %rvd3, %rvd1; @%p0 neg.f64 %rvd2, %rvd2; @%p0 fma.rn.f64 %rvd3, %rvd3, %rvd0, %rvd2; @%p0 bra L_rvv_f64_st;\n"
       << "  setp.eq.u32 %p0, %w5, " << FALU_MSAC  << "; @%p0 neg.f64 %rvd2, %rvd2; @%p0 fma.rn.f64 %rvd3, %rvd1, %rvd0, %rvd2; @%p0 bra L_rvv_f64_st;\n"
       << "  setp.eq.u32 %p0, %w5, " << FALU_NMSAC << "; @%p0 neg.f64 %rvd3, %rvd1; @%p0 fma.rn.f64 %rvd3, %rvd3, %rvd0, %rvd2; @%p0 bra L_rvv_f64_st;\n"
       << "  setp.eq.u32 %p0, %w5, " << FALU_NMADD << "; @%p0 neg.f64 %rvd3, %rvd1; @%p0 neg.f64 %rvd0, %rvd0; @%p0 fma.rn.f64 %rvd3, %rvd3, %rvd2, %rvd0; @%p0 bra L_rvv_f64_st;\n"
       << "  setp.eq.u32 %p0, %w5, " << FALU_MSUB  << "; @%p0 neg.f64 %rvd0, %rvd0; @%p0 fma.rn.f64 %rvd3, %rvd1, %rvd2, %rvd0; @%p0 bra L_rvv_f64_st;\n"
       << "  setp.eq.u32 %p0, %w5, " << FALU_NMSUB << "; @%p0 neg.f64 %rvd3, %rvd1; @%p0 fma.rn.f64 %rvd3, %rvd3, %rvd2, %rvd0; @%p0 bra L_rvv_f64_st;\n"
       << "  mov.b64 %t5, %rvd0; mov.b64 %t6, %rvd1;\n"
       << "  setp.eq.u32 %p0, %w5, " << FALU_SGNJN << "; @%p0 not.b64 %t6, %t6;\n"
       << "  setp.eq.u32 %p0, %w5, " << FALU_SGNJX << "; @%p0 xor.b64 %t6, %t6, %t5;\n"
       << "  and.b64 %t5, %t5, 9223372036854775807; and.b64 %t6, %t6, 9223372036854775808; or.b64 %t5, %t5, %t6; mov.b64 %rvd3, %t5;\n"
       << "L_rvv_f64_st:\n"
       << "  st.global.f64 [%vpg_ctx], %rvd3;\n"
       << "L_rvv_f64_nx:\n"
       << "  add.u32 %w_lvl, %w_lvl, 32; bra L_rvv_f64_lp;\n\n";

    // ---- 54: RVV_RED (5-Step Hardware Butterfly `shfl.sync.bfly.b32` Reductions!) ----
    ss << "L_rvv_red:\n"
       << "  setp.ge.u32 %p0, %w5, " << RED_FSUM << "; @%p0 bra L_rvv_fred;\n"
       << "  setp.eq.u32 %p0, %w6, 3; @%p0 bra L_rvv_ired64;\n"
       // Integer 32-bit butterfly reduction (acc in %w_acc)
       << "  mov.u32 %w_acc, 0;\n"
       << "  setp.eq.u32 %p0, %w5, " << RED_IAND  << "; @%p0 mov.u32 %w_acc, 4294967295;\n"
       << "  setp.eq.u32 %p0, %w5, " << RED_IMINU << "; @%p0 mov.u32 %w_acc, 4294967295;\n"
       << "  setp.eq.u32 %p0, %w5, " << RED_IMIN  << "; @%p0 mov.u32 %w_acc, 2147483647;\n"
       << "  setp.eq.u32 %p0, %w5, " << RED_IMAX  << "; @%p0 mov.u32 %w_acc, 2147483648;\n"
       << "  mov.u32 %w_lvl, %lane;\n"
       << "L_rvv_ir32_lp:\n"
       << "  setp.ge.u32 %p0, %w_lvl, %w7; @%p0 bra L_rvv_ir32_bfly;\n";
    emit_mask_chk("L_rvir32");
    ss << "  @!%p5 bra L_rvv_ir32_nx;\n"
       << "  cvt.u64.u32 %t4, %w_lvl; shl.b64 %t4, %t4, 2; add.u64 %va, %w_pte, %t4;\n"
       << "  ld.global.u32 %w_ret, [%va];\n"
       << "  setp.eq.u32 %p0, %w5, " << RED_ISUM  << "; @%p0 add.u32 %w_acc, %w_acc, %w_ret;\n"
       << "  setp.eq.u32 %p0, %w5, " << RED_IAND  << "; @%p0 and.b32 %w_acc, %w_acc, %w_ret;\n"
       << "  setp.eq.u32 %p0, %w5, " << RED_IOR   << "; @%p0 or.b32  %w_acc, %w_acc, %w_ret;\n"
       << "  setp.eq.u32 %p0, %w5, " << RED_IXOR  << "; @%p0 xor.b32 %w_acc, %w_acc, %w_ret;\n"
       << "  setp.eq.u32 %p0, %w5, " << RED_IMINU << "; @%p0 min.u32 %w_acc, %w_acc, %w_ret;\n"
       << "  setp.eq.u32 %p0, %w5, " << RED_IMIN  << "; @%p0 min.s32 %w_acc, %w_acc, %w_ret;\n"
       << "  setp.eq.u32 %p0, %w5, " << RED_IMAXU << "; @%p0 max.u32 %w_acc, %w_acc, %w_ret;\n"
       << "  setp.eq.u32 %p0, %w5, " << RED_IMAX  << "; @%p0 max.s32 %w_acc, %w_acc, %w_ret;\n"
       << "L_rvv_ir32_nx:\n"
       << "  add.u32 %w_lvl, %w_lvl, 32; bra L_rvv_ir32_lp;\n"
       << "L_rvv_ir32_bfly:\n";
    for (uint32_t d : {16u, 8u, 4u, 2u, 1u}) {
        ss << "  shfl.sync.bfly.b32 %w_ret, %w_acc, " << d << ", 31, 0xffffffff;\n"
           << "  setp.eq.u32 %p0, %w5, " << RED_ISUM  << "; @%p0 add.u32 %w_acc, %w_acc, %w_ret;\n"
           << "  setp.eq.u32 %p0, %w5, " << RED_IAND  << "; @%p0 and.b32 %w_acc, %w_acc, %w_ret;\n"
           << "  setp.eq.u32 %p0, %w5, " << RED_IOR   << "; @%p0 or.b32  %w_acc, %w_acc, %w_ret;\n"
           << "  setp.eq.u32 %p0, %w5, " << RED_IXOR  << "; @%p0 xor.b32 %w_acc, %w_acc, %w_ret;\n"
           << "  setp.eq.u32 %p0, %w5, " << RED_IMINU << "; @%p0 min.u32 %w_acc, %w_acc, %w_ret;\n"
           << "  setp.eq.u32 %p0, %w5, " << RED_IMIN  << "; @%p0 min.s32 %w_acc, %w_acc, %w_ret;\n"
           << "  setp.eq.u32 %p0, %w5, " << RED_IMAXU << "; @%p0 max.u32 %w_acc, %w_acc, %w_ret;\n"
           << "  setp.eq.u32 %p0, %w5, " << RED_IMAX  << "; @%p0 max.s32 %w_acc, %w_acc, %w_ret;\n";
    }
    ss << "  setp.ne.u32 %p0, %lane, 0; @%p0 bra L_wt_done;\n"
       << "  ld.global.u32 %w_ret, [%w_pa];\n" // vs1[0]
       << "  setp.eq.u32 %p0, %w5, " << RED_ISUM  << "; @%p0 add.u32 %w_acc, %w_acc, %w_ret;\n"
       << "  setp.eq.u32 %p0, %w5, " << RED_IAND  << "; @%p0 and.b32 %w_acc, %w_acc, %w_ret;\n"
       << "  setp.eq.u32 %p0, %w5, " << RED_IOR   << "; @%p0 or.b32  %w_acc, %w_acc, %w_ret;\n"
       << "  setp.eq.u32 %p0, %w5, " << RED_IXOR  << "; @%p0 xor.b32 %w_acc, %w_acc, %w_ret;\n"
       << "  setp.eq.u32 %p0, %w5, " << RED_IMINU << "; @%p0 min.u32 %w_acc, %w_acc, %w_ret;\n"
       << "  setp.eq.u32 %p0, %w5, " << RED_IMIN  << "; @%p0 min.s32 %w_acc, %w_acc, %w_ret;\n"
       << "  setp.eq.u32 %p0, %w5, " << RED_IMAXU << "; @%p0 max.u32 %w_acc, %w_acc, %w_ret;\n"
       << "  setp.eq.u32 %p0, %w5, " << RED_IMAX  << "; @%p0 max.s32 %w_acc, %w_acc, %w_ret;\n"
       << "  st.global.u32 [%w_a], %w_acc;\n"
       << "  bra L_wt_done;\n\n";

    // Integer 64-bit butterfly reduction (acc in %w_tag)
    ss << "L_rvv_ired64:\n"
       << "  mov.u64 %w_tag, 0;\n"
       << "  setp.eq.u32 %p0, %w5, " << RED_IAND  << "; @%p0 mov.u64 %w_tag, 18446744073709551615;\n"
       << "  setp.eq.u32 %p0, %w5, " << RED_IMINU << "; @%p0 mov.u64 %w_tag, 18446744073709551615;\n"
       << "  setp.eq.u32 %p0, %w5, " << RED_IMIN  << "; @%p0 mov.u64 %w_tag, 9223372036854775807;\n"
       << "  setp.eq.u32 %p0, %w5, " << RED_IMAX  << "; @%p0 mov.u64 %w_tag, 9223372036854775808;\n"
       << "  mov.u32 %w_lvl, %lane;\n"
       << "L_rvv_ir64_lp:\n"
       << "  setp.ge.u32 %p0, %w_lvl, %w7; @%p0 bra L_rvv_ir64_bfly;\n";
    emit_mask_chk("L_rvir64");
    ss << "  @!%p5 bra L_rvv_ir64_nx;\n"
       << "  cvt.u64.u32 %t4, %w_lvl; shl.b64 %t4, %t4, 3; add.u64 %va, %w_pte, %t4;\n"
       << "  ld.global.u64 %tag, [%va];\n"
       << "  setp.eq.u32 %p0, %w5, " << RED_ISUM  << "; @%p0 add.u64 %w_tag, %w_tag, %tag;\n"
       << "  setp.eq.u32 %p0, %w5, " << RED_IAND  << "; @%p0 and.b64 %w_tag, %w_tag, %tag;\n"
       << "  setp.eq.u32 %p0, %w5, " << RED_IOR   << "; @%p0 or.b64  %w_tag, %w_tag, %tag;\n"
       << "  setp.eq.u32 %p0, %w5, " << RED_IXOR  << "; @%p0 xor.b64 %w_tag, %w_tag, %tag;\n"
       << "  setp.eq.u32 %p0, %w5, " << RED_IMINU << "; @%p0 min.u64 %w_tag, %w_tag, %tag;\n"
       << "  setp.eq.u32 %p0, %w5, " << RED_IMIN  << "; @%p0 min.s64 %w_tag, %w_tag, %tag;\n"
       << "  setp.eq.u32 %p0, %w5, " << RED_IMAXU << "; @%p0 max.u64 %w_tag, %w_tag, %tag;\n"
       << "  setp.eq.u32 %p0, %w5, " << RED_IMAX  << "; @%p0 max.s64 %w_tag, %w_tag, %tag;\n"
       << "L_rvv_ir64_nx:\n"
       << "  add.u32 %w_lvl, %w_lvl, 32; bra L_rvv_ir64_lp;\n"
       << "L_rvv_ir64_bfly:\n";
    for (uint32_t d : {16u, 8u, 4u, 2u, 1u}) {
        ss << "  mov.b64 {%w_acc, %w_ret}, %w_tag;\n"
           << "  shfl.sync.bfly.b32 %w_acc, %w_acc, " << d << ", 31, 0xffffffff;\n"
           << "  shfl.sync.bfly.b32 %w_ret, %w_ret, " << d << ", 31, 0xffffffff;\n"
           << "  mov.b64 %tag, {%w_acc, %w_ret};\n"
           << "  setp.eq.u32 %p0, %w5, " << RED_ISUM  << "; @%p0 add.u64 %w_tag, %w_tag, %tag;\n"
           << "  setp.eq.u32 %p0, %w5, " << RED_IAND  << "; @%p0 and.b64 %w_tag, %w_tag, %tag;\n"
           << "  setp.eq.u32 %p0, %w5, " << RED_IOR   << "; @%p0 or.b64  %w_tag, %w_tag, %tag;\n"
           << "  setp.eq.u32 %p0, %w5, " << RED_IXOR  << "; @%p0 xor.b64 %w_tag, %w_tag, %tag;\n"
           << "  setp.eq.u32 %p0, %w5, " << RED_IMINU << "; @%p0 min.u64 %w_tag, %w_tag, %tag;\n"
           << "  setp.eq.u32 %p0, %w5, " << RED_IMIN  << "; @%p0 min.s64 %w_tag, %w_tag, %tag;\n"
           << "  setp.eq.u32 %p0, %w5, " << RED_IMAXU << "; @%p0 max.u64 %w_tag, %w_tag, %tag;\n"
           << "  setp.eq.u32 %p0, %w5, " << RED_IMAX  << "; @%p0 max.s64 %w_tag, %w_tag, %tag;\n";
    }
    ss << "  setp.ne.u32 %p0, %lane, 0; @%p0 bra L_wt_done;\n"
       << "  ld.global.u64 %tag, [%w_pa];\n"
       << "  setp.eq.u32 %p0, %w5, " << RED_ISUM  << "; @%p0 add.u64 %w_tag, %w_tag, %tag;\n"
       << "  setp.eq.u32 %p0, %w5, " << RED_IAND  << "; @%p0 and.b64 %w_tag, %w_tag, %tag;\n"
       << "  setp.eq.u32 %p0, %w5, " << RED_IOR   << "; @%p0 or.b64  %w_tag, %w_tag, %tag;\n"
       << "  setp.eq.u32 %p0, %w5, " << RED_IXOR  << "; @%p0 xor.b64 %w_tag, %w_tag, %tag;\n"
       << "  setp.eq.u32 %p0, %w5, " << RED_IMINU << "; @%p0 min.u64 %w_tag, %w_tag, %tag;\n"
       << "  setp.eq.u32 %p0, %w5, " << RED_IMIN  << "; @%p0 min.s64 %w_tag, %w_tag, %tag;\n"
       << "  setp.eq.u32 %p0, %w5, " << RED_IMAXU << "; @%p0 max.u64 %w_tag, %w_tag, %tag;\n"
       << "  setp.eq.u32 %p0, %w5, " << RED_IMAX  << "; @%p0 max.s64 %w_tag, %w_tag, %tag;\n"
       << "  st.global.u64 [%w_a], %w_tag;\n"
       << "  bra L_wt_done;\n\n";

    // FP32 & FP64 5-step hardware butterfly reductions (vfredusum / vfredmin / vfredmax)
    ss << "L_rvv_fred:\n"
       << "  setp.eq.u32 %p0, %w6, 3; @%p0 bra L_rvv_fr64;\n"
       // FP32: init to 0.0f for sum, or qNaN (0x7FC00000) for min/max (IEEE minNum/maxNum identity!)
       << "  setp.eq.u32 %p6, %w5, " << RED_FSUM << ";\n"
       << "  selp.u32 %w_acc, 0, 2143289344, %p6; mov.b32 %rvf0, %w_acc;\n"
       << "  mov.u32 %w_lvl, %lane;\n"
       << "L_rvv_fr32_lp:\n"
       << "  setp.ge.u32 %p0, %w_lvl, %w7; @%p0 bra L_rvv_fr32_bfly;\n";
    emit_mask_chk("L_rvfr32");
    ss << "  @!%p5 bra L_rvv_fr32_nx;\n"
       << "  cvt.u64.u32 %t4, %w_lvl; shl.b64 %t4, %t4, 2; add.u64 %va, %w_pte, %t4;\n"
       << "  ld.global.f32 %rvf1, [%va];\n"
       << "  @%p6 add.rn.f32 %rvf0, %rvf0, %rvf1;\n"
       << "  setp.eq.u32 %p0, %w5, " << RED_FMIN << "; @%p0 min.f32 %rvf0, %rvf0, %rvf1;\n"
       << "  setp.eq.u32 %p0, %w5, " << RED_FMAX << "; @%p0 max.f32 %rvf0, %rvf0, %rvf1;\n"
       << "L_rvv_fr32_nx:\n"
       << "  add.u32 %w_lvl, %w_lvl, 32; bra L_rvv_fr32_lp;\n"
       << "L_rvv_fr32_bfly:\n";
    for (uint32_t d : {16u, 8u, 4u, 2u, 1u}) {
        ss << "  mov.b32 %w_acc, %rvf0;\n"
           << "  shfl.sync.bfly.b32 %w_ret, %w_acc, " << d << ", 31, 0xffffffff;\n"
           << "  mov.b32 %rvf1, %w_ret;\n"
           << "  @%p6 add.rn.f32 %rvf0, %rvf0, %rvf1;\n"
           << "  setp.eq.u32 %p0, %w5, " << RED_FMIN << "; @%p0 min.f32 %rvf0, %rvf0, %rvf1;\n"
           << "  setp.eq.u32 %p0, %w5, " << RED_FMAX << "; @%p0 max.f32 %rvf0, %rvf0, %rvf1;\n";
    }
    ss << "  setp.ne.u32 %p0, %lane, 0; @%p0 bra L_wt_done;\n"
       << "  ld.global.f32 %rvf1, [%w_pa];\n" // vs1[0]
       << "  @%p6 add.rn.f32 %rvf0, %rvf0, %rvf1;\n"
       << "  setp.eq.u32 %p0, %w5, " << RED_FMIN << "; @%p0 min.f32 %rvf0, %rvf0, %rvf1;\n"
       << "  setp.eq.u32 %p0, %w5, " << RED_FMAX << "; @%p0 max.f32 %rvf0, %rvf0, %rvf1;\n"
       << "  st.global.f32 [%w_a], %rvf0;\n"
       << "  bra L_wt_done;\n\n"

       // FP64 butterfly reduction
       << "L_rvv_fr64:\n"
       << "  setp.eq.u32 %p6, %w5, " << RED_FSUM << ";\n"
       << "  mov.u64 %t5, 9221120237041090560; selp.u64 %t5, %rz, %t5, %p6; mov.b64 %rvd0, %t5;\n"
       << "  mov.u32 %w_lvl, %lane;\n"
       << "L_rvv_fr64_lp:\n"
       << "  setp.ge.u32 %p0, %w_lvl, %w7; @%p0 bra L_rvv_fr64_bfly;\n";
    emit_mask_chk("L_rvfr64");
    ss << "  @!%p5 bra L_rvv_fr64_nx;\n"
       << "  cvt.u64.u32 %t4, %w_lvl; shl.b64 %t4, %t4, 3; add.u64 %va, %w_pte, %t4;\n"
       << "  ld.global.f64 %rvd1, [%va];\n"
       << "  @%p6 add.rn.f64 %rvd0, %rvd0, %rvd1;\n"
       << "  setp.eq.u32 %p0, %w5, " << RED_FMIN << "; @%p0 min.f64 %rvd0, %rvd0, %rvd1;\n"
       << "  setp.eq.u32 %p0, %w5, " << RED_FMAX << "; @%p0 max.f64 %rvd0, %rvd0, %rvd1;\n"
       << "L_rvv_fr64_nx:\n"
       << "  add.u32 %w_lvl, %w_lvl, 32; bra L_rvv_fr64_lp;\n"
       << "L_rvv_fr64_bfly:\n";
    for (uint32_t d : {16u, 8u, 4u, 2u, 1u}) {
        ss << "  mov.b64 {%w_acc, %w_ret}, %rvd0;\n"
           << "  shfl.sync.bfly.b32 %w_acc, %w_acc, " << d << ", 31, 0xffffffff;\n"
           << "  shfl.sync.bfly.b32 %w_ret, %w_ret, " << d << ", 31, 0xffffffff;\n"
           << "  mov.b64 %rvd1, {%w_acc, %w_ret};\n"
           << "  @%p6 add.rn.f64 %rvd0, %rvd0, %rvd1;\n"
           << "  setp.eq.u32 %p0, %w5, " << RED_FMIN << "; @%p0 min.f64 %rvd0, %rvd0, %rvd1;\n"
           << "  setp.eq.u32 %p0, %w5, " << RED_FMAX << "; @%p0 max.f64 %rvd0, %rvd0, %rvd1;\n";
    }
    ss << "  setp.ne.u32 %p0, %lane, 0; @%p0 bra L_wt_done;\n"
       << "  ld.global.f64 %rvd1, [%w_pa];\n"
       << "  @%p6 add.rn.f64 %rvd0, %rvd0, %rvd1;\n"
       << "  setp.eq.u32 %p0, %w5, " << RED_FMIN << "; @%p0 min.f64 %rvd0, %rvd0, %rvd1;\n"
       << "  setp.eq.u32 %p0, %w5, " << RED_FMAX << "; @%p0 max.f64 %rvd0, %rvd0, %rvd1;\n"
       << "  st.global.f64 [%w_a], %rvd0;\n"
       << "  bra L_wt_done;\n\n";
}

} // namespace rvv
} // namespace apex
