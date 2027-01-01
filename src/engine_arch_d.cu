#include "common.cuh"
#include "rv64_exec.cuh"

#include <cuda.h>
#include <nvPTXCompiler.h>
#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <mutex>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

namespace gpuvm {

// ============================================================================
// Architecture D — Zero-Stack (0B STACK) Inline RV64GC Tier-1 Fallback Engine
//
// Dual-Tier Fallback (100% Full-System Linux 6.12.6 + RV64GC + Sv39/Sv48):
//   - V2 (`kernel_fallback_v2_ptx`, DEFAULT in MIMD mode; opt-out via
//     `GPUVM_NO_V2_FALLBACK=1`):
//       * Compiled ONCE asynchronously at VM init (~100ms overlapped with load)
//       * 0B stack frame, 0B spills, direct-threaded `brx.idx`
//       * Inline on-miss RVC (16b) + RV64GC (32b) fetch/decode -> `uop_cache`
//       * Inline `tlb_epoch` refresh, Sv39/Sv48 walker, SMC 4KB check
//       * Inline FP32/FP64 loads/stores/ALU/FMA, RV64A LR/SC/AMO, FENCE,
//         ECALL/SRET, rdcycle/rdtime/rdinstret, sstatus/sie/stimecmp/S-CSRs
//       * Immediate `tot_insns >= 1` JIT re-entry!
//       * Runs FIRST without unconditional `slow_bridge`; only invokes
//         `kernel_arch_d_slow_bridge` for harts setting `cpu->fb_need_bridge`!
//   - V1 (`kernel_arch_d_fallback`):
//       * Used for SIMT mode (>2048 active cores) and brief <100ms init window
//       * Immediate `step >= 1` JIT re-entry + inline FP/AMO/CSR/FENCE support
// ============================================================================

__device__ __forceinline__ void jit_profile_pc(VmState* vm, uint64_t phys_pc) {
    if (!vm->prof_counts || !vm->jit_enabled) return;
    uint32_t jmask = vm->jit_hash_mask ? vm->jit_hash_mask : JIT_HASH_MASK;
    uint32_t hidx = (uint32_t)((phys_pc >> 1) & jmask);
    uint32_t cnt = atomicAdd(&vm->prof_counts[hidx], 1u) + 1u;
    if (cnt == vm->jit_hot_thresh || (cnt > vm->jit_hot_thresh && (cnt & 4095u) == 0u)) {
        HostBridge* b = vm->bridge;
        uint32_t tail = sys_atomic_add32(&b->hot_queue_tail, 1u);
        uint32_t head = sys_load32(&b->hot_queue_head);
        if ((tail - head) < HOT_QUEUE_SIZE - 1) {
            sys_store64(&b->hot_queue_pcs[tail & (HOT_QUEUE_SIZE - 1)], phys_pc);
            __threadfence_system();
        }
    }
}

__device__ __forceinline__ bool jit_has_block(const VmState* vm, uint64_t phys_pc, uint32_t jep) {
    if (!vm->jit_table || !vm->jit_enabled) return false;
    uint32_t jmask = vm->jit_hash_mask ? vm->jit_hash_mask : JIT_HASH_MASK;
    uint32_t hidx = (uint32_t)((phys_pc >> 1) & jmask);
    JitSlot s = vm->jit_table[hidx];
    return (s.phys_pc == phys_pc && s.epoch == jep && s.block_id > 0);
}

// ============================================================================
// Compact 16-Byte Pre-Decoded FastUop (Reuses existing PredecUop[UOP_CACHE_SIZE]!)
// ============================================================================
enum FastUopId : uint8_t {
    FU_SLOW = 0,
    // ALU-Imm (1..13)
    FU_ADDI, FU_SLTI, FU_SLTIU, FU_XORI, FU_ORI, FU_ANDI,
    FU_SLLI, FU_SRLI, FU_SRAI, FU_ADDIW, FU_SLLIW, FU_SRLIW, FU_SRAIW,
    // ALU-Reg 64 (14..23): f7==0x00 is f3=0..7 contiguous!
    FU_ADD, FU_SLL, FU_SLT, FU_SLTU, FU_XOR, FU_SRL, FU_OR, FU_AND,
    FU_SUB, FU_SRA,
    // ALU-Reg 32 (24..28)
    FU_ADDW, FU_SUBW, FU_SLLW, FU_SRLW, FU_SRAW,
    // RV64M (29..41): f7==0x01 is f3=0..7 contiguous!
    FU_MUL, FU_MULH, FU_MULHSU, FU_MULHU, FU_DIV, FU_DIVU, FU_REM, FU_REMU,
    FU_MULW, FU_DIVW, FU_DIVUW, FU_REMW, FU_REMUW,
    // Upper & Jumps (42..45)
    FU_LUI, FU_AUIPC, FU_JAL, FU_JALR,
    // Branches (46..51)
    FU_BEQ, FU_BNE, FU_BLT, FU_BGE, FU_BLTU, FU_BGEU,
    // Read Memory Group (52..61) — contiguous for L_ld_ret!
    FU_LB, FU_LH, FU_LW, FU_LD, FU_LBU, FU_LHU, FU_LWU,
    FU_FLW, FU_FLD, FU_AMO_LR,
    // Write Memory Group (62..68) — contiguous for L_st_ret!
    FU_SB, FU_SH, FU_SW, FU_SD,
    FU_FSW, FU_FSD, FU_AMO_RW,
    // Fused Super-Uops (69..74)
    FU_LI32, FU_AUIPC_ADDI, FU_SLLI_ADDI, FU_SLLI_ADD, FU_ANDI_BEQZ, FU_ANDI_BNEZ,
    // Fast Supervisor Traps, CSRs, Fence & FP ALU/FMA (75..80)
    FU_ECALL, FU_SRET, FU_FAST_CSR, FU_FENCE, FU_FP_OP, FU_FP_FMA,
    FU_COUNT
};

static __device__ __forceinline__ uint32_t pack_uop_meta(
    uint32_t uid, uint32_t rd, uint32_t rs1, uint32_t rs2,
    uint32_t ilen, bool is_ctrl, bool is_fused, bool h1, bool h2)
{
    return (uid & 0xFFu) | ((rd & 31u) << 8) | ((rs1 & 31u) << 13) | ((rs2 & 31u) << 18) |
           ((ilen & 15u) << 23) | ((uint32_t)is_ctrl << 27) | ((uint32_t)is_fused << 28) |
           ((uint32_t)h1 << 29) | ((uint32_t)h2 << 30);
}

static __device__ __forceinline__ bool decode_single_insn(
    uint32_t insn, uint32_t& uid, uint32_t& rd, uint32_t& rs1, uint32_t& rs2,
    int32_t& imm, uint32_t& aux, bool& is_ctrl, bool& h1, bool& h2)
{
    uint32_t op = insn & 0x7Fu;
    rd  = (insn >> 7)  & 31u;
    uint32_t f3 = (insn >> 12) & 7u;
    rs1 = (insn >> 15) & 31u;
    rs2 = (insn >> 20) & 31u;
    uint32_t f7 = (insn >> 25) & 0x7Fu;
    imm = 0; aux = insn; is_ctrl = false; h1 = false; h2 = false; uid = FU_SLOW;

    switch (op) {
        case 0x13:
            h1 = (rs1 != 0);
            if (f3 == 0)      { uid = FU_ADDI;  imm = (int32_t)rv_imm_i(insn); }
            else if (f3 == 2) { uid = FU_SLTI;  imm = (int32_t)rv_imm_i(insn); }
            else if (f3 == 3) { uid = FU_SLTIU; imm = (int32_t)rv_imm_i(insn); }
            else if (f3 == 4) { uid = FU_XORI;  imm = (int32_t)rv_imm_i(insn); }
            else if (f3 == 6) { uid = FU_ORI;   imm = (int32_t)rv_imm_i(insn); }
            else if (f3 == 7) { uid = FU_ANDI;  imm = (int32_t)rv_imm_i(insn); }
            else if (f3 == 1 && (insn >> 26) == 0) { uid = FU_SLLI; imm = (int32_t)((insn >> 20) & 63u); }
            else if (f3 == 5 && (insn >> 26) == 0) { uid = FU_SRLI; imm = (int32_t)((insn >> 20) & 63u); }
            else if (f3 == 5 && (insn >> 26) == 0x10) { uid = FU_SRAI; imm = (int32_t)((insn >> 20) & 63u); }
            else return false;
            return true;
        case 0x1B:
            h1 = (rs1 != 0);
            if (f3 == 0) { uid = FU_ADDIW; imm = (int32_t)rv_imm_i(insn); }
            else if (f3 == 1 && f7 == 0) { uid = FU_SLLIW; imm = (int32_t)(rs2 & 31u); }
            else if (f3 == 5 && f7 == 0) { uid = FU_SRLIW; imm = (int32_t)(rs2 & 31u); }
            else if (f3 == 5 && f7 == 0x20) { uid = FU_SRAIW; imm = (int32_t)(rs2 & 31u); }
            else return false;
            return true;
        case 0x33:
            h1 = (rs1 != 0); h2 = (rs2 != 0);
            if (f7 == 0x00) {
                uid = FU_ADD + f3; return true;
            } else if (f7 == 0x20) {
                if (f3 == 0) { uid = FU_SUB; return true; }
                if (f3 == 5) { uid = FU_SRA; return true; }
                return false;
            } else if (f7 == 0x01) {
                uid = FU_MUL + f3; return true;
            }
            return false;
        case 0x3B:
            h1 = (rs1 != 0); h2 = (rs2 != 0);
            if (f7 == 0x00) {
                if (f3 == 0) { uid = FU_ADDW; return true; }
                if (f3 == 1) { uid = FU_SLLW; return true; }
                if (f3 == 5) { uid = FU_SRLW; return true; }
                return false;
            } else if (f7 == 0x20) {
                if (f3 == 0) { uid = FU_SUBW; return true; }
                if (f3 == 5) { uid = FU_SRAW; return true; }
                return false;
            } else if (f7 == 0x01) {
                if (f3 == 0) { uid = FU_MULW; return true; }
                if (f3 == 4) { uid = FU_DIVW; return true; }
                if (f3 == 5) { uid = FU_DIVUW; return true; }
                if (f3 == 6) { uid = FU_REMW; return true; }
                if (f3 == 7) { uid = FU_REMUW; return true; }
                return false;
            }
            return false;
        case 0x37: uid = FU_LUI;   imm = (int32_t)rv_imm_u(insn); return true;
        case 0x17: uid = FU_AUIPC; imm = (int32_t)rv_imm_u(insn); return true;
        case 0x6F: uid = FU_JAL;   imm = (int32_t)rv_imm_j(insn); is_ctrl = true; return true;
        case 0x67:
            if (f3 != 0) return false;
            uid = FU_JALR; imm = (int32_t)rv_imm_i(insn); is_ctrl = true; h1 = (rs1 != 0); return true;
        case 0x63: {
            if (f3 == 2 || f3 == 3) return false;
            static const uint8_t bm[8] = {FU_BEQ, FU_BNE, 0, 0, FU_BLT, FU_BGE, FU_BLTU, FU_BGEU};
            uid = bm[f3]; imm = (int32_t)rv_imm_b(insn); rd = 0; is_ctrl = true;
            h1 = (rs1 != 0); h2 = (rs2 != 0); return true;
        }
        case 0x03: {
            if (f3 > 6) return false;
            uid = FU_LB + f3; imm = (int32_t)rv_imm_i(insn); h1 = (rs1 != 0); return true;
        }
        case 0x23: {
            if (f3 > 3) return false;
            uid = FU_SB + f3; imm = (int32_t)rv_imm_s(insn); rd = 0;
            h1 = (rs1 != 0); h2 = (rs2 != 0); return true;
        }
        case 0x07: {
            if (f3 != 2 && f3 != 3) return false;
            uid = (f3 == 2) ? FU_FLW : FU_FLD;
            imm = (int32_t)rv_imm_i(insn); h1 = (rs1 != 0); return true;
        }
        case 0x27: {
            if (f3 != 2 && f3 != 3) return false;
            uid = (f3 == 2) ? FU_FSW : FU_FSD;
            imm = (int32_t)rv_imm_s(insn); rd = 0; h1 = (rs1 != 0); return true;
        }
        case 0x0F: {
            if (f3 == 0) { uid = FU_FENCE; rd = 0; return true; }
            return false;
        }
        case 0x2F: {
            if (f3 != 2 && f3 != 3) return false;
            uint32_t f5 = f7 >> 2;
            if (f5 == 0x02) {
                if (rs2 != 0) return false;
                uid = FU_AMO_LR; imm = (f3 == 2) ? 4 : 8; h1 = (rs1 != 0); return true;
            }
            if (f5 == 0x00 || f5 == 0x01 || f5 == 0x03 || f5 == 0x04 ||
                f5 == 0x08 || f5 == 0x0C || f5 == 0x10 || f5 == 0x14 ||
                f5 == 0x18 || f5 == 0x1C) {
                uid = FU_AMO_RW; imm = (int32_t)(f5 | (f3 << 5));
                h1 = (rs1 != 0); h2 = (rs2 != 0); return true;
            }
            return false;
        }
        case 0x43: case 0x47: case 0x4B: case 0x4F: {
            uint32_t fmt = f7 & 3u;
            if (fmt > 1u) return false;
            uid = FU_FP_FMA; imm = (int32_t)((op >> 2) & 3u); return true;
        }
        case 0x53: {
            uid = FU_FP_OP; imm = (int32_t)f7;
            h1 = (rs1 != 0) && (f7 == 0x68 || f7 == 0x69 || f7 == 0x78 || f7 == 0x79);
            return true;
        }
        case 0x73: {
            if (insn == 0x00000073u) { uid = FU_ECALL; rd = 0; is_ctrl = true; return true; }
            if (insn == 0x10200073u) { uid = FU_SRET;  rd = 0; is_ctrl = true; return true; }
            if (f3 >= 1 && f3 <= 7 && f3 != 4) {
                uint32_t csr = (insn >> 20) & 0xFFFu;
                if (csr == 0x100 || csr == 0x104 || csr == 0x105 ||
                    csr == 0x140 || csr == 0x141 || csr == 0x142 ||
                    csr == 0x143 || csr == 0x14D ||
                    csr == 0xC00 || csr == 0xC01 || csr == 0xC02) {
                    uid = FU_FAST_CSR;
                    imm = (int32_t)csr;
                    aux = f3 | (rs1 << 3);
                    h1  = (f3 < 5 && rs1 != 0);
                    return true;
                }
            }
            return false;
        }
        default: return false;
    }
}

static __device__ __noinline__ uint4 fast_predecode_batch(
    const uint8_t* ram, uint64_t ram_off, uint32_t gen_hi,
    uint4* uops, uint32_t uop_mask, uint32_t enable_fusion, int max_batch)
{
    uint4 first_u = {0, 0, 0, 0};
    uint64_t page_end = (ram_off & ~0xFFFULL) + 4092ULL;
    uint64_t cur = ram_off;
    if (!uops) max_batch = 1;

    for (int k = 0; k < max_batch && cur <= page_end; ++k) {
        uint32_t exp_tag = gen_hi | (uint32_t)((cur >> 21) & 0xFFFFu);
        uint32_t uidx    = (uint32_t)((cur >> 1) & uop_mask);
        if (k > 0 && uops && uops[uidx].x == exp_tag) break;

        uint16_t hw = *(const uint16_t*)(ram + cur);
        uint32_t ilen = ((hw & 3u) != 3u) ? 2u : 4u;
        uint32_t raw  = hw;
        if (ilen == 4u) {
            uint16_t hi = *(const uint16_t*)(ram + cur + 2u);
            raw |= ((uint32_t)hi << 16);
        }
        uint32_t insn = (ilen == 2u) ? rv64_expand_rvc(hw) : raw;

        uint32_t uid = FU_SLOW, rd = 0, rs1 = 0, rs2 = 0, aux = insn;
        int32_t  imm = 0;
        bool is_ctrl = false, h1 = false, h2 = false;
        bool ok = (insn != 0) && decode_single_insn(insn, uid, rd, rs1, rs2, imm, aux, is_ctrl, h1, h2);
        bool is_fused = false;

        if (enable_fusion && ok && !is_ctrl && rd != 0 &&
            (uid == FU_LUI || uid == FU_AUIPC || uid == FU_SLLI || uid == FU_ANDI) &&
            (cur + ilen) <= page_end) {
            uint16_t nhw = *(const uint16_t*)(ram + cur + ilen);
            uint32_t nilen = ((nhw & 3u) != 3u) ? 2u : 4u;
            uint32_t nraw = nhw;
            if (nilen == 4u) {
                uint16_t nhi = *(const uint16_t*)(ram + cur + ilen + 2u);
                nraw |= ((uint32_t)nhi << 16);
            }
            uint32_t ninsn = (nilen == 2u) ? rv64_expand_rvc(nhw) : nraw;
            uint32_t nuid = FU_SLOW, nrd = 0, nrs1 = 0, nrs2 = 0, naux = 0;
            int32_t  nimm = 0;
            bool nctrl = false, nh1 = false, nh2 = false;
            if (ninsn != 0 && decode_single_insn(ninsn, nuid, nrd, nrs1, nrs2, nimm, naux, nctrl, nh1, nh2)) {
                if ((uid == FU_LUI || uid == FU_AUIPC) && nuid == FU_ADDI && nrd == rd && nrs1 == rd) {
                    int64_t comb = (int64_t)imm + (int64_t)nimm;
                    if (comb >= INT32_MIN && comb <= INT32_MAX) {
                        uid = (uid == FU_LUI) ? FU_LI32 : FU_AUIPC_ADDI;
                        imm = (int32_t)comb; ilen += nilen; is_fused = true;
                    }
                } else if (uid == FU_SLLI && nuid == FU_ADDI && nrd == rd && nrs1 == rd) {
                    aux = (uint32_t)imm; imm = nimm; uid = FU_SLLI_ADDI; ilen += nilen; is_fused = true;
                } else if (uid == FU_SLLI && nuid == FU_ADD && nrd == rd && (nrs1 == rd || nrs2 == rd)) {
                    uint32_t other = (nrs1 == rd) ? nrs2 : nrs1;
                    if (other != rd) {
                        aux = (uint32_t)imm; rs2 = other; h2 = (other != 0);
                        uid = FU_SLLI_ADD; ilen += nilen; is_fused = true;
                    }
                } else if (uid == FU_ANDI && (nuid == FU_BEQ || nuid == FU_BNE) &&
                           ((nrs1 == rd && nrs2 == 0) || (nrs2 == rd && nrs1 == 0))) {
                    int64_t br_off = (int64_t)ilen + (int64_t)nimm;
                    if (br_off >= INT32_MIN && br_off <= INT32_MAX) {
                        aux = (uint32_t)imm; imm = (int32_t)br_off;
                        uid = (nuid == FU_BEQ) ? FU_ANDI_BEQZ : FU_ANDI_BNEZ;
                        ilen += nilen; is_ctrl = true; is_fused = true;
                    }
                }
            }
        }

        uint4 u;
        u.x = exp_tag;
        u.y = pack_uop_meta(ok ? uid : FU_SLOW, rd, rs1, rs2, ilen, is_ctrl, is_fused, h1, h2);
        u.z = (uint32_t)imm;
        u.w = aux;

        if (uops) uops[uidx] = u;
        if (k == 0) first_u = u;
        if (!ok || is_ctrl) break;
        cur += ilen;
    }
    return first_u;
}

static __device__ __noinline__ uint32_t fast_slow_step_nostack(
    VmState* vm, CpuState* cpu, CpuTlb* tlb,
    uint64_t* s_x, uint32_t slot, uint64_t cur_pc, uint64_t add_insns)
{
    uint32_t raw = 0, ilen = 4;
    uint64_t phys_pc = 0, cause = 0, tval = 0;
    uint32_t fl = EXEC_OK;
    cpu->pc       = cur_pc;
    cpu->instret += add_insns;
    cpu->cycles  += add_insns;

    if (!vm_fetch_insn(vm, cpu, tlb, cpu->pc, raw, ilen, phys_pc, cause, tval)) {
        #pragma unroll 4
        for (uint32_t r = 1; r < 32; ++r) cpu->x[r] = s_x[r * 33u + slot];
        cpu_take_trap(vm, cpu, cause, tval, false);
        #pragma unroll 4
        for (uint32_t r = 1; r < 32; ++r) s_x[r * 33u + slot] = cpu->x[r];
        return EXEC_TRAP;
    }

    uint32_t insn32 = (ilen == 2) ? rv64_expand_rvc((uint16_t)raw) : raw;
    uint32_t op = insn32 & 0x7Fu;
    uint32_t f7 = (insn32 >> 25) & 0x7Fu;
    bool pure_fp = (op == 0x43 || op == 0x47 || op == 0x4B || op == 0x4F) ||
                   (op == 0x53 && f7 != 0x50 && f7 != 0x51 && f7 != 0x60 && f7 != 0x61 &&
                                  f7 != 0x68 && f7 != 0x69 && f7 != 0x70 && f7 != 0x71 &&
                                  f7 != 0x78 && f7 != 0x79);
    bool fp_ls = (op == 0x07 || op == 0x27);
    if (pure_fp) {
        return rv64_exec_insn32(vm, cpu, tlb, insn32, raw, ilen);
    }
    if (fp_ls) {
        uint32_t rs1 = (insn32 >> 15) & 31u;
        if (rs1) cpu->x[rs1] = s_x[rs1 * 33u + slot];
        return rv64_exec_insn32(vm, cpu, tlb, insn32, raw, ilen);
    }

    #pragma unroll 4
    for (uint32_t r = 1; r < 32; ++r) cpu->x[r] = s_x[r * 33u + slot];
    fl = rv64_exec_insn32(vm, cpu, tlb, insn32, raw, ilen);
    #pragma unroll 4
    for (uint32_t r = 1; r < 32; ++r) s_x[r * 33u + slot] = cpu->x[r];
    return fl;
}

static __device__ __noinline__ bool fast_v1_amo_nostack(
    VmState* vm, CpuState* cpu, CpuTlb* tlb, uint32_t uid, uint32_t uz,
    uint64_t va, uint64_t vb, uint64_t& out_res)
{
    uint64_t pa = 0, cause = 0;
    bool is_ram = false;
    if (uid == FU_AMO_LR) {
        uint32_t sz = uz;
        if ((va & (uint64_t)(sz - 1u)) != 0) return false;
        if (!mmu_translate_sw(vm, cpu, tlb, va, ACC_LOAD, pa, cause, is_ram) || !is_ram) return false;
        uint8_t* p = vm->ram + (pa - PHYS_RAM_BASE);
        __threadfence();
        uint64_t val = (sz == 4u) ? (uint64_t)*(const uint32_t*)p : *(const uint64_t*)p;
        cpu->lr_addr = pa;
        cpu->lr_val  = val;
        cpu->lr_size = sz;
        out_res = (sz == 4u) ? (uint64_t)(int64_t)(int32_t)(uint32_t)val : val;
        return true;
    }
    uint32_t f5 = uz & 31u;
    uint32_t sz = ((uz >> 5) == 2u) ? 4u : 8u;
    if ((va & (uint64_t)(sz - 1u)) != 0) return false;
    if (!mmu_translate_sw(vm, cpu, tlb, va, ACC_STORE, pa, cause, is_ram) || !is_ram) return false;
    uint8_t* p = vm->ram + (pa - PHYS_RAM_BASE);
    if (f5 == 0x03) {
        uint32_t prev_sz = cpu->lr_size;
        cpu->lr_size = 0;
        if (prev_sz != sz || cpu->lr_addr != pa) { out_res = 1ULL; return true; }
        bool ok = false;
        if (sz == 4u) ok = (atomicCAS((uint32_t*)p, (uint32_t)cpu->lr_val, (uint32_t)vb) == (uint32_t)cpu->lr_val);
        else          ok = (atomicCAS((unsigned long long*)p, (unsigned long long)cpu->lr_val, (unsigned long long)vb) == (unsigned long long)cpu->lr_val);
        __threadfence();
        out_res = ok ? 0ULL : 1ULL;
        return true;
    }
    __threadfence();
    if (sz == 4u) {
        uint32_t old = 0, v32 = (uint32_t)vb;
        if (f5 == 0x00)      old = atomicAdd((uint32_t*)p, v32);
        else if (f5 == 0x01) old = atomicExch((uint32_t*)p, v32);
        else if (f5 == 0x08) old = atomicOr((uint32_t*)p, v32);
        else if (f5 == 0x0C) old = atomicAnd((uint32_t*)p, v32);
        else return false;
        out_res = (uint64_t)(int64_t)(int32_t)old;
    } else {
        unsigned long long old = 0, v64 = (unsigned long long)vb;
        if (f5 == 0x00)      old = atomicAdd((unsigned long long*)p, v64);
        else if (f5 == 0x01) old = atomicExch((unsigned long long*)p, v64);
        else if (f5 == 0x08) old = atomicOr((unsigned long long*)p, v64);
        else if (f5 == 0x0C) old = atomicAnd((unsigned long long*)p, v64);
        else return false;
        out_res = (uint64_t)old;
    }
    __threadfence();
    return true;
}

static __device__ __noinline__ uint32_t fast_v1_csr_nostack(
    VmState* vm, CpuState* cpu, uint32_t hart, uint32_t csr, uint32_t uw,
    uint64_t va, uint64_t tot_insns, uint64_t& out_res)
{
    uint32_t f3  = uw & 7u;
    uint32_t r1  = (uw >> 3) & 31u;
    uint32_t op2 = f3 & 3u;
    bool do_w = (op2 == 1u || r1 != 0u);
    if (csr == 0xC00 || csr == 0xC01 || csr == 0xC02) {
        if (do_w) return 0u;
        if (cpu->priv == PRIV_U && !(cpu->scounteren & (1ULL << (csr - 0xC00)))) return 0u;
        out_res = (csr == 0xC01) ? vm_get_time(vm) : (cpu->instret + tot_insns);
        return 1u;
    }
    if (cpu->priv == PRIV_U) return 0u;
    uint64_t oldv = 0;
    if (csr == 0x100) {
        oldv = (cpu->sstatus & (SSTATUS_WRITE_MASK | MSTATUS_UXL_64)) | MSTATUS_UXL_64;
        if ((oldv & MSTATUS_FS_MASK) == MSTATUS_FS_MASK || (oldv & MSTATUS_VS_MASK) == MSTATUS_VS_MASK) oldv |= MSTATUS_SD;
    } else if (csr == 0x104) {
        oldv = cpu->sie & (IRQ_BIT_SEIP | IRQ_BIT_STIP | IRQ_BIT_SSIP);
    } else {
        uint64_t* cp = (csr == 0x140) ? &cpu->sscratch :
                       (csr == 0x141) ? &cpu->sepc :
                       (csr == 0x142) ? &cpu->scause :
                       (csr == 0x143) ? &cpu->stval :
                       (csr == 0x14D) ? &cpu->stimecmp : &cpu->stvec;
        oldv = *cp;
    }
    uint32_t flags = 1u;
    if (do_w) {
        uint64_t src = (f3 >= 5u) ? (uint64_t)r1 : va;
        uint64_t nv  = (op2 == 1u) ? src : ((op2 == 2u) ? (oldv | src) : (oldv & ~src));
        if (csr == 0x100) {
            uint64_t sst = (cpu->sstatus & ~SSTATUS_WRITE_MASK) | (nv & SSTATUS_WRITE_MASK) | MSTATUS_UXL_64;
            if ((sst & MSTATUS_FS_MASK) == MSTATUS_FS_MASK || (sst & MSTATUS_VS_MASK) == MSTATUS_VS_MASK) sst |= MSTATUS_SD; else sst &= ~MSTATUS_SD;
            cpu->sstatus = sst;
            flags |= 2u; // refresh tlb_hi
            if ((sst & MSTATUS_SIE) && cpu->sie) flags |= 4u; // trigger next_chk
        } else if (csr == 0x104) {
            cpu->sie = nv & (IRQ_BIT_SEIP | IRQ_BIT_STIP | IRQ_BIT_SSIP);
            if ((cpu->sstatus & MSTATUS_SIE) && cpu->sie) flags |= 4u;
        } else if (csr == 0x14D) {
            cpu->stimecmp = nv;
            atomicAnd(&vm->cpus[hart].pending_sip, ~(uint32_t)IRQ_BIT_STIP);
        } else {
            uint64_t* cp = (csr == 0x140) ? &cpu->sscratch :
                           (csr == 0x141) ? &cpu->sepc :
                           (csr == 0x142) ? &cpu->scause :
                           (csr == 0x143) ? &cpu->stval : &cpu->stvec;
            if (csr == 0x141) nv &= ~1ULL;
            else if (csr == 0x105) nv &= ~2ULL;
            *cp = nv;
        }
    }
    out_res = oldv;
    return flags;
}

static __device__ __noinline__ uint32_t fast_periodic_nostack(
    VmState* vm, CpuState* cpu, CpuTlb* tlb, uint32_t hart,
    uint64_t* s_x, uint32_t slot, uint64_t cur_pc, uint64_t add_insns, uint32_t step)
{
    if (hart == 0 && (step & 4095u) == 0) vm_poll_host_irqs(vm);
    if (vm->stop_gpu) return 0u;
    if (vm->bridge && sys_load32(&vm->bridge->jit_swap_ready) != 0) return 0u;
    sw_tlb_check_epoch(vm, cpu, tlb);
    if (cpu->state != HART_RUNNING) return 0u;
    if (cpu->priv != PRIV_M) {
        bool sie_on = (cpu->priv == PRIV_U) || ((cpu->sstatus & MSTATUS_SIE) != 0);
        if (sie_on && cpu->sie != 0 && (cpu_get_mip(vm, cpu) & cpu->sie) != 0) {
            for (uint32_t r = 1; r < 32; ++r) cpu->x[r] = s_x[r * 33u + slot];
            cpu->pc = cur_pc;
            cpu->instret += add_insns; cpu->cycles += add_insns;
            cpu_check_interrupts(vm, cpu);
            return (cpu->state == HART_RUNNING) ? 2u : 0u;
        }
    }
    return 1u;
}

static __device__ __forceinline__ uint64_t compute_tlb_hi(const CpuState* cpu) {
    uint64_t priv = (uint64_t)(cpu->priv & 3u);
    uint64_t sum  = (cpu->sstatus & MSTATUS_SUM) ? 1ULL : 0ULL;
    uint64_t mxr  = (cpu->sstatus & MSTATUS_MXR) ? 1ULL : 0ULL;
    uint64_t asid = (cpu->satp >> 44) & 0xFFFFULL;
    uint64_t pgon = ((cpu->satp >> 60) != 0 && cpu->priv != PRIV_M) ? 1ULL : 0ULL;
    return (1ULL << 63) | (pgon << 60) | (asid << 44) | (mxr << 43) | (sum << 42) | (priv << 40);
}

// ============================================================================
// V1: Fast Pure-CUDA Tier-1 Fallback (SIMT >2048c + brief <100ms V2 init!)
// ============================================================================
__global__ void __launch_bounds__(64) kernel_arch_d_fallback(
    VmState* vm, uint32_t max_steps, uint32_t simt_mode)
{
    __shared__ uint64_t s_x[32 * 33];

    if (blockIdx.x == 0 && threadIdx.x == 0) vm_poll_host_irqs(vm);

    uint32_t hart, slot;
    if (simt_mode) {
        uint32_t gslot = blockIdx.x * blockDim.x + threadIdx.x;
        if (gslot >= vm->hive_active_cnt) return;
        hart = vm->hive_order[gslot];
        slot = threadIdx.x & 31u;
    } else {
        if ((threadIdx.x & 31u) != 0) return;
        slot = (threadIdx.x >> 5) & 31u;
        hart = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
        if (hart >= vm->num_cpus) return;
    }

    CpuState* cpu = &vm->cpus[hart];
    CpuTlb*   tlb = &vm->tlbs[hart];
    if (cpu->state == HART_STOPPED || cpu->state == HART_HALTED) return;
    if (cpu->state == HART_WFI) {
        if ((cpu_get_mip(vm, cpu) & cpu->sie) != 0) atomicExch(&cpu->state, HART_RUNNING);
        else return;
    }

    sw_tlb_check_epoch(vm, cpu, tlb);

    s_x[slot] = 0ULL;
    #pragma unroll 4
    for (uint32_t r = 1; r < 32; ++r) s_x[r * 33u + slot] = cpu->x[r];

    const uint8_t* const ram      = vm->ram;
    const uint64_t       ram_size = vm->ram_size;
    uint4* const         uops     = reinterpret_cast<uint4*>(vm->uop_cache);
    const uint32_t       jit_en   = vm->jit_enabled;

    uint64_t pc        = cpu->pc;
    uint64_t tot_insns = 0;
    uint32_t step      = 0;
    uint32_t next_chk  = 0;
    uint32_t jep       = vm->jit_epoch;
    uint32_t gen_hi    = (1u << 31) | ((jep & 0x7FFFu) << 16);
    uint64_t tlb_hi    = compute_tlb_hi(cpu);

    uint64_t l0_i_vpg = 1ULL, l0_i_rpage = 0ULL, i_roff = 0ULL;
    uint64_t l0_r_vpg = 1ULL, l0_r_delta = 0ULL;
    uint64_t l0_w_vpg = 1ULL, l0_w_delta = 0ULL;

    uint32_t last_rd  = 0;
    uint64_t last_val = 0;
    bool     cold_hit = false;

    uint4    u = {0, 0, 0, 0}, pf_uop = {0, 0, 0, 0};
    bool     has_pf = false;
    uint32_t ilen   = 0;

    auto rf_read = [&](uint32_t r) -> uint64_t {
        if (r == 0) return 0ULL;
        if (r == last_rd) return last_val;
        return s_x[r * 33u + slot];
    };

    auto translate_r = [&](uint64_t addr, uint32_t align_m, const uint8_t*& out_ptr) -> bool {
        if (__builtin_expect((addr & align_m) != 0, 0)) return false;
        uint64_t vpg = addr & ~0xFFFULL;
        if (__builtin_expect(vpg != l0_r_vpg, 0)) {
            uint64_t vpn = (addr >> 12) & 0xFFFFFFFFFFULL;
            uint64_t want = tlb_hi | vpn;
            uint32_t tidx = (uint32_t)(vpn & SW_TLB_MASK);
            if (tlb->rtag[tidx] == want) {
                l0_r_vpg   = vpg;
                l0_r_delta = (uint64_t)(ram + tlb->rpa[tidx]) - vpg;
            } else if ((tlb_hi & (1ULL << 60)) == 0 && addr >= PHYS_RAM_BASE && (addr - PHYS_RAM_BASE) < ram_size) {
                uint64_t rp = (addr - PHYS_RAM_BASE) & ~0xFFFULL;
                tlb->rtag[tidx] = want; tlb->rpa[tidx] = rp;
                l0_r_vpg = vpg; l0_r_delta = (uint64_t)(ram + rp) - vpg;
            } else {
                uint64_t pa = 0, cause = 0; bool is_ram = false;
                if (!mmu_translate_sw(vm, cpu, tlb, addr, ACC_LOAD, pa, cause, is_ram) || !is_ram) return false;
                uint64_t rp = (pa - PHYS_RAM_BASE) & ~0xFFFULL;
                l0_r_vpg = vpg; l0_r_delta = (uint64_t)(ram + rp) - vpg;
            }
        }
        out_ptr = (const uint8_t*)(addr + l0_r_delta);
        return true;
    };

    auto translate_w = [&](uint64_t addr, uint32_t align_m, uint8_t*& out_ptr) -> bool {
        if (__builtin_expect((addr & align_m) != 0, 0)) return false;
        uint64_t vpg = addr & ~0xFFFULL;
        if (__builtin_expect(vpg != l0_w_vpg, 0)) {
            uint64_t vpn = (addr >> 12) & 0xFFFFFFFFFFULL;
            uint64_t want = tlb_hi | vpn;
            uint32_t tidx = (uint32_t)(vpn & SW_TLB_MASK);
            if (tlb->wtag[tidx] == want) {
                uint64_t rp = tlb->wpa[tidx];
                if (__builtin_expect(vm_page_has_jit(vm, rp), 0)) {
                    tlb->wtag[tidx] = 0;
                    return false;
                }
                l0_w_vpg = vpg; l0_w_delta = (uint64_t)(ram + rp) - vpg;
            } else if ((tlb_hi & (1ULL << 60)) == 0 && addr >= PHYS_RAM_BASE && (addr - PHYS_RAM_BASE) < ram_size) {
                uint64_t rp = (addr - PHYS_RAM_BASE) & ~0xFFFULL;
                if (__builtin_expect(vm_page_has_jit(vm, rp), 0)) return false;
                tlb->wtag[tidx] = want; tlb->wpa[tidx] = rp;
                l0_w_vpg = vpg; l0_w_delta = (uint64_t)(ram + rp) - vpg;
            } else {
                uint64_t pa = 0, cause = 0; bool is_ram = false;
                if (!mmu_translate_sw(vm, cpu, tlb, addr, ACC_STORE, pa, cause, is_ram) || !is_ram) return false;
                uint64_t rp = (pa - PHYS_RAM_BASE) & ~0xFFFULL;
                if (__builtin_expect(vm_page_has_jit(vm, rp), 0)) return false;
                l0_w_vpg = vpg; l0_w_delta = (uint64_t)(ram + rp) - vpg;
            }
        }
        out_ptr = (uint8_t*)(addr + l0_w_delta);
        return true;
    };

    goto L_branch_target;

L_do_slow: {
    uint32_t fl = fast_slow_step_nostack(vm, cpu, tlb, s_x, slot, pc, tot_insns);
    pc        = cpu->pc;
    tot_insns = 0;
    step++;
    last_rd   = 0;
    has_pf    = false;
    tlb_hi    = compute_tlb_hi(cpu);
    l0_i_vpg  = l0_r_vpg = l0_w_vpg = 1ULL;
    uint32_t njep = vm->jit_epoch;
    if (__builtin_expect(njep != jep, 0)) {
        jep = njep;
        gen_hi = (1u << 31) | ((jep & 0x7FFFu) << 16);
    }
    if ((fl & EXEC_WFI) || cpu->state != HART_RUNNING) goto L_exit;
    if ((cpu->priv == PRIV_U || (cpu->priv == PRIV_S && (cpu->sstatus & MSTATUS_SIE) != 0)) &&
        ((cpu->pending_sip & cpu->sie) != 0 || (cpu->sie & IRQ_BIT_STIP) != 0)) {
        next_chk = step;
    }
}

L_branch_target:
    if (step >= max_steps) goto L_exit;
    if (__builtin_expect(step >= next_chk, 0)) {
        next_chk = step + 256u;
        uint32_t old_tgen = cpu->tlb_gen;
        uint32_t rc = fast_periodic_nostack(vm, cpu, tlb, hart, s_x, slot, pc, tot_insns, step);
        if (rc == 0u) goto L_exit;
        if (rc == 2u) { pc = cpu->pc; tot_insns = 0; last_rd = 0; }
        uint32_t njep = vm->jit_epoch;
        if (njep != jep || cpu->tlb_gen != old_tgen || rc == 2u) {
            jep = njep; gen_hi = (1u << 31) | ((jep & 0x7FFFu) << 16);
            tlb_hi = compute_tlb_hi(cpu);
            l0_i_vpg = l0_r_vpg = l0_w_vpg = 1ULL;
        }
    }
    {
        uint64_t cur_vpg = pc & ~0xFFFULL;
        if (__builtin_expect(cur_vpg != l0_i_vpg, 0)) {
            uint64_t vpn = (pc >> 12) & 0xFFFFFFFFFFULL;
            uint64_t want = tlb_hi | vpn;
            uint32_t tidx = (uint32_t)(vpn & SW_TLB_MASK);
            if (tlb->itag[tidx] == want) {
                l0_i_vpg = cur_vpg; l0_i_rpage = tlb->ipa[tidx];
            } else if ((tlb_hi & (1ULL << 60)) == 0 && pc >= PHYS_RAM_BASE && (pc - PHYS_RAM_BASE) < ram_size) {
                uint64_t rp = (pc - PHYS_RAM_BASE) & ~0xFFFULL;
                tlb->itag[tidx] = want; tlb->ipa[tidx] = rp;
                l0_i_vpg = cur_vpg; l0_i_rpage = rp;
            } else {
                uint64_t pa = 0, cause = 0; bool is_ram = false;
                if (!mmu_translate_sw(vm, cpu, tlb, pc, ACC_FETCH, pa, cause, is_ram) || !is_ram) goto L_do_slow;
                l0_i_vpg = cur_vpg; l0_i_rpage = (pa - PHYS_RAM_BASE) & ~0xFFFULL;
            }
        }
        uint32_t poff = (uint32_t)(pc & 0xFFFu);
        if (__builtin_expect(poff > 4092u, 0)) goto L_do_slow;
        i_roff = l0_i_rpage + poff;

        if (__builtin_expect(jit_en != 0, 0)) {
            uint64_t phys_pc = PHYS_RAM_BASE + i_roff;
            if (jit_has_block(vm, phys_pc, jep)) {
                if (step >= 1 && (!cold_hit || step >= 128)) goto L_exit;
            } else {
                cold_hit = true;
                jit_profile_pc(vm, phys_pc);
            }
        }

        const uint32_t umask = vm->uop_cache_mask ? vm->uop_cache_mask : UOP_CACHE_MASK;
        if (uops) {
            uint32_t uidx = (uint32_t)((i_roff >> 1) & umask);
            u = __ldg(&uops[uidx]);
        } else {
            u.x = 0;
        }
        goto L_have_uop;
    }

L_seq_next:
    pc     += ilen;
    i_roff += ilen;
    if (__builtin_expect(!has_pf, 0)) goto L_branch_target;
    u = pf_uop;

L_have_uop: {
    const uint32_t umask = vm->uop_cache_mask ? vm->uop_cache_mask : UOP_CACHE_MASK;
    uint32_t exp_tag = gen_hi | (uint32_t)((i_roff >> 21) & 0xFFFFu);
    if (__builtin_expect(u.x != exp_tag, 0)) {
        u = fast_predecode_batch(ram, i_roff, gen_hi, uops, umask, 1u, 16);
    }

    uint32_t meta = u.y;
    uint32_t uid  = meta & 0xFFu;
    if (__builtin_expect(uid == FU_SLOW, 0)) goto L_do_slow;

    uint32_t rd      = (meta >> 8)  & 31u;
    uint32_t rs1     = (meta >> 13) & 31u;
    uint32_t rs2     = (meta >> 18) & 31u;
    ilen             = (meta >> 23) & 15u;
    bool     is_ctrl = ((meta >> 27) & 1u) != 0;
    uint32_t icnt    = 1u + ((meta >> 28) & 1u);
    bool     has1    = ((meta >> 29) & 1u) != 0;
    bool     has2    = ((meta >> 30) & 1u) != 0;
    int64_t  imm     = (int64_t)(int32_t)u.z;

    uint64_t n_roff = i_roff + ilen;
    has_pf = (!is_ctrl) && (uops != nullptr) && ((n_roff & 0xFFFULL) <= 4092ULL) &&
             ((n_roff & ~0xFFFULL) == l0_i_rpage);
    if (has_pf) {
        uint32_t nuidx = (uint32_t)((n_roff >> 1) & umask);
        pf_uop = __ldg(&uops[nuidx]);
    }

    uint64_t va = has1 ? rf_read(rs1) : 0ULL;
    uint64_t vb = has2 ? rf_read(rs2) : 0ULL;
    uint64_t res = 0;

    switch (uid) {
        case FU_ADDI:  res = va + (uint64_t)imm; break;
        case FU_SLTI:  res = ((int64_t)va < imm) ? 1ULL : 0ULL; break;
        case FU_SLTIU: res = (va < (uint64_t)imm) ? 1ULL : 0ULL; break;
        case FU_XORI:  res = va ^ (uint64_t)imm; break;
        case FU_ORI:   res = va | (uint64_t)imm; break;
        case FU_ANDI:  res = va & (uint64_t)imm; break;
        case FU_SLLI:  res = va << (u.z & 63u); break;
        case FU_SRLI:  res = va >> (u.z & 63u); break;
        case FU_SRAI:  res = (uint64_t)((int64_t)va >> (u.z & 63u)); break;
        case FU_ADDIW: res = (uint64_t)(int64_t)(int32_t)((uint32_t)va + u.z); break;
        case FU_SLLIW: res = (uint64_t)(int64_t)(int32_t)((uint32_t)va << (u.z & 31u)); break;
        case FU_SRLIW: res = (uint64_t)(int64_t)(int32_t)((uint32_t)va >> (u.z & 31u)); break;
        case FU_SRAIW: res = (uint64_t)(int64_t)((int32_t)(uint32_t)va >> (u.z & 31u)); break;

        case FU_ADD:  res = va + vb; break;
        case FU_SUB:  res = va - vb; break;
        case FU_SLL:  res = va << (vb & 63u); break;
        case FU_SLT:  res = ((int64_t)va < (int64_t)vb) ? 1ULL : 0ULL; break;
        case FU_SLTU: res = (va < vb) ? 1ULL : 0ULL; break;
        case FU_XOR:  res = va ^ vb; break;
        case FU_SRL:  res = va >> (vb & 63u); break;
        case FU_SRA:  res = (uint64_t)((int64_t)va >> (vb & 63u)); break;
        case FU_OR:   res = va | vb; break;
        case FU_AND:  res = va & vb; break;
        case FU_ADDW: res = (uint64_t)(int64_t)(int32_t)((uint32_t)va + (uint32_t)vb); break;
        case FU_SUBW: res = (uint64_t)(int64_t)(int32_t)((uint32_t)va - (uint32_t)vb); break;
        case FU_SLLW: res = (uint64_t)(int64_t)(int32_t)((uint32_t)va << (vb & 31u)); break;
        case FU_SRLW: res = (uint64_t)(int64_t)(int32_t)((uint32_t)va >> (vb & 31u)); break;
        case FU_SRAW: res = (uint64_t)(int64_t)((int32_t)(uint32_t)va >> (vb & 31u)); break;

        case FU_MUL:    res = va * vb; break;
        case FU_MULH:   res = (uint64_t)__mul64hi((long long)va, (long long)vb); break;
        case FU_MULHSU: { uint64_t hi = __umul64hi(va, vb); if ((int64_t)va < 0) hi -= vb; res = hi; break; }
        case FU_MULHU:  res = __umul64hi(va, vb); break;
        case FU_DIV:    res = (vb == 0) ? ~0ULL : (((int64_t)va == INT64_MIN && (int64_t)vb == -1) ? (uint64_t)INT64_MIN : (uint64_t)((int64_t)va / (int64_t)vb)); break;
        case FU_DIVU:   res = (vb == 0) ? ~0ULL : (va / vb); break;
        case FU_REM:    res = (vb == 0) ? va : (((int64_t)va == INT64_MIN && (int64_t)vb == -1) ? 0ULL : (uint64_t)((int64_t)va % (int64_t)vb)); break;
        case FU_REMU:   res = (vb == 0) ? va : (va % vb); break;
        case FU_MULW:   res = (uint64_t)(int64_t)(int32_t)((uint32_t)va * (uint32_t)vb); break;
        case FU_DIVW: { int32_t a = (int32_t)va, b = (int32_t)vb; res = (b == 0) ? ~0ULL : ((a == INT32_MIN && b == -1) ? (uint64_t)(int64_t)INT32_MIN : (uint64_t)(int64_t)(a / b)); break; }
        case FU_DIVUW:  res = ((uint32_t)vb == 0) ? ~0ULL : (uint64_t)(int64_t)(int32_t)((uint32_t)va / (uint32_t)vb); break;
        case FU_REMW: { int32_t a = (int32_t)va, b = (int32_t)vb; res = (b == 0) ? (uint64_t)(int64_t)a : ((a == INT32_MIN && b == -1) ? 0ULL : (uint64_t)(int64_t)(a % b)); break; }
        case FU_REMUW:  res = ((uint32_t)vb == 0) ? (uint64_t)(int64_t)(int32_t)va : (uint64_t)(int64_t)(int32_t)((uint32_t)va % (uint32_t)vb); break;

        case FU_LUI:        res = (uint64_t)imm; break;
        case FU_AUIPC:      res = pc + (uint64_t)imm; break;
        case FU_LI32:       res = (uint64_t)imm; break;
        case FU_AUIPC_ADDI: res = pc + (uint64_t)imm; break;
        case FU_SLLI_ADDI:  res = (va << (u.w & 63u)) + (uint64_t)imm; break;
        case FU_SLLI_ADD:   res = (va << (u.w & 63u)) + vb; break;

        case FU_JAL:
            if (rd) { last_rd = rd; last_val = pc + ilen; s_x[rd * 33u + slot] = last_val; }
            pc += (uint64_t)imm; tot_insns += 1; step += 1;
            goto L_branch_target;
        case FU_JALR:
            if (rd) { last_rd = rd; last_val = pc + ilen; s_x[rd * 33u + slot] = last_val; }
            pc = (va + (uint64_t)imm) & ~1ULL; tot_insns += 1; step += 1;
            goto L_branch_target;

        case FU_BEQ:  pc += (va == vb) ? (uint64_t)imm : (uint64_t)ilen; tot_insns += 1; step += 1; goto L_branch_target;
        case FU_BNE:  pc += (va != vb) ? (uint64_t)imm : (uint64_t)ilen; tot_insns += 1; step += 1; goto L_branch_target;
        case FU_BLT:  pc += ((int64_t)va < (int64_t)vb) ? (uint64_t)imm : (uint64_t)ilen; tot_insns += 1; step += 1; goto L_branch_target;
        case FU_BGE:  pc += ((int64_t)va >= (int64_t)vb) ? (uint64_t)imm : (uint64_t)ilen; tot_insns += 1; step += 1; goto L_branch_target;
        case FU_BLTU: pc += (va < vb) ? (uint64_t)imm : (uint64_t)ilen; tot_insns += 1; step += 1; goto L_branch_target;
        case FU_BGEU: pc += (va >= vb) ? (uint64_t)imm : (uint64_t)ilen; tot_insns += 1; step += 1; goto L_branch_target;

        case FU_ANDI_BEQZ:
            res = va & (uint64_t)(int64_t)(int32_t)u.w;
            if (rd) { last_rd = rd; last_val = res; s_x[rd * 33u + slot] = res; }
            pc += (res == 0) ? (uint64_t)imm : (uint64_t)ilen; tot_insns += 2; step += 2;
            goto L_branch_target;
        case FU_ANDI_BNEZ:
            res = va & (uint64_t)(int64_t)(int32_t)u.w;
            if (rd) { last_rd = rd; last_val = res; s_x[rd * 33u + slot] = res; }
            pc += (res != 0) ? (uint64_t)imm : (uint64_t)ilen; tot_insns += 2; step += 2;
            goto L_branch_target;

        case FU_LD:  { const uint8_t* p; if (!translate_r(va + (uint64_t)imm, 7u, p)) goto L_do_slow; res = *(const uint64_t*)p; break; }
        case FU_LW:  { const uint8_t* p; if (!translate_r(va + (uint64_t)imm, 3u, p)) goto L_do_slow; res = (uint64_t)(int64_t)*(const int32_t*)p; break; }
        case FU_LWU: { const uint8_t* p; if (!translate_r(va + (uint64_t)imm, 3u, p)) goto L_do_slow; res = (uint64_t)*(const uint32_t*)p; break; }
        case FU_LH:  { const uint8_t* p; if (!translate_r(va + (uint64_t)imm, 1u, p)) goto L_do_slow; res = (uint64_t)(int64_t)*(const int16_t*)p; break; }
        case FU_LHU: { const uint8_t* p; if (!translate_r(va + (uint64_t)imm, 1u, p)) goto L_do_slow; res = (uint64_t)*(const uint16_t*)p; break; }
        case FU_LB:  { const uint8_t* p; if (!translate_r(va + (uint64_t)imm, 0u, p)) goto L_do_slow; res = (uint64_t)(int64_t)*(const int8_t*)p; break; }
        case FU_LBU: { const uint8_t* p; if (!translate_r(va + (uint64_t)imm, 0u, p)) goto L_do_slow; res = (uint64_t)*(const uint8_t*)p; break; }

        case FU_FLW: {
            if ((cpu->sstatus & MSTATUS_FS_MASK) == 0) goto L_do_slow;
            const uint8_t* p; if (!translate_r(va + (uint64_t)imm, 3u, p)) goto L_do_slow;
            cpu->f[rd] = fp_box_f32(*(const uint32_t*)p);
            fp_mark_dirty(cpu);
            tot_insns += 1; step += 1; goto L_seq_next;
        }
        case FU_FLD: {
            if ((cpu->sstatus & MSTATUS_FS_MASK) == 0) goto L_do_slow;
            const uint8_t* p; if (!translate_r(va + (uint64_t)imm, 7u, p)) goto L_do_slow;
            cpu->f[rd] = *(const uint64_t*)p;
            fp_mark_dirty(cpu);
            tot_insns += 1; step += 1; goto L_seq_next;
        }
        case FU_FSW: {
            if ((cpu->sstatus & MSTATUS_FS_MASK) == 0) goto L_do_slow;
            uint8_t* p; if (!translate_w(va + (uint64_t)imm, 3u, p)) goto L_do_slow;
            *(uint32_t*)p = (uint32_t)cpu->f[rs2];
            tot_insns += 1; step += 1; goto L_seq_next;
        }
        case FU_FSD: {
            if ((cpu->sstatus & MSTATUS_FS_MASK) == 0) goto L_do_slow;
            uint8_t* p; if (!translate_w(va + (uint64_t)imm, 7u, p)) goto L_do_slow;
            *(uint64_t*)p = cpu->f[rs2];
            tot_insns += 1; step += 1; goto L_seq_next;
        }
        case FU_FENCE:
            __threadfence();
            tot_insns += 1; step += 1; goto L_seq_next;

        case FU_AMO_LR:
        case FU_AMO_RW:
            if (!fast_v1_amo_nostack(vm, cpu, tlb, uid, u.z, va, vb, res)) goto L_do_slow;
            break;

        case FU_SD:  { uint8_t* p; if (!translate_w(va + (uint64_t)imm, 7u, p)) goto L_do_slow; *(uint64_t*)p = vb; tot_insns += 1; step += 1; goto L_seq_next; }
        case FU_SW:  { uint8_t* p; if (!translate_w(va + (uint64_t)imm, 3u, p)) goto L_do_slow; *(uint32_t*)p = (uint32_t)vb; tot_insns += 1; step += 1; goto L_seq_next; }
        case FU_SH:  { uint8_t* p; if (!translate_w(va + (uint64_t)imm, 1u, p)) goto L_do_slow; *(uint16_t*)p = (uint16_t)vb; tot_insns += 1; step += 1; goto L_seq_next; }
        case FU_SB:  { uint8_t* p; if (!translate_w(va + (uint64_t)imm, 0u, p)) goto L_do_slow; *(uint8_t*)p  = (uint8_t)vb;  tot_insns += 1; step += 1; goto L_seq_next; }

        case FU_ECALL: {
            if (cpu->priv != PRIV_U || (!vm->linux_sbi_mode && ((cpu->medeleg & (1ULL << 8)) == 0))) goto L_do_slow;
            cpu->traps++;
            cpu->lr_size = 0;
            cpu->sepc   = pc;
            cpu->scause = CAUSE_ECALL_U;
            cpu->stval  = 0;
            uint64_t sst = cpu->sstatus;
            uint64_t spie = (sst & MSTATUS_SIE) ? MSTATUS_SPIE : 0ULL;
            sst = (sst & ~(MSTATUS_SIE | MSTATUS_SPIE | MSTATUS_SPP)) | spie;
            cpu->sstatus = sst;
            cpu->priv    = PRIV_S;
            tlb_hi = (tlb_hi & ~(3ULL << 40)) | (1ULL << 40);
            l0_i_vpg = l0_r_vpg = l0_w_vpg = 1ULL;
            pc = cpu->stvec & ~3ULL;
            tot_insns += 1; step += 1;
            goto L_branch_target;
        }
        case FU_SRET: {
            if (cpu->priv == PRIV_U || (cpu->sstatus & (1ULL << 22))) goto L_do_slow;
            uint64_t sst = cpu->sstatus;
            uint32_t np = (sst & MSTATUS_SPP) ? PRIV_S : PRIV_U;
            uint64_t sie = (sst & MSTATUS_SPIE) ? MSTATUS_SIE : 0ULL;
            sst = (sst & ~(MSTATUS_SIE | MSTATUS_SPIE | MSTATUS_SPP)) | sie | MSTATUS_SPIE;
            cpu->sstatus = sst;
            cpu->priv    = np;
            cpu->lr_size = 0;
            tlb_hi = (tlb_hi & ~(3ULL << 40)) | ((uint64_t)np << 40);
            l0_i_vpg = l0_r_vpg = l0_w_vpg = 1ULL;
            pc = cpu->sepc;
            tot_insns += 1; step += 1;
            if ((np == PRIV_U || (sst & MSTATUS_SIE) != 0) && (cpu->pending_sip & cpu->sie) != 0) {
                next_chk = step;
            }
            goto L_branch_target;
        }
        case FU_FAST_CSR: {
            uint32_t cf = fast_v1_csr_nostack(vm, cpu, hart, u.z, u.w, va, tot_insns, res);
            if (!cf) goto L_do_slow;
            if (cf & 2u) { tlb_hi = compute_tlb_hi(cpu); l0_i_vpg = l0_r_vpg = l0_w_vpg = 1ULL; }
            if (cf & 4u) { next_chk = step + 1u; }
            break;
        }
        default:
            goto L_do_slow;
    }

    if (rd != 0) {
        last_rd  = rd;
        last_val = res;
        s_x[rd * 33u + slot] = res;
    }
    tot_insns += icnt;
    step      += icnt;
    goto L_seq_next;
}

L_exit:
    #pragma unroll 4
    for (uint32_t r = 1; r < 32; ++r) cpu->x[r] = s_x[r * 33u + slot];
    cpu->pc       = pc;
    cpu->instret += tot_insns;
    cpu->cycles  += tot_insns;
}

// ============================================================================
// V2 Slow Bridge: ONLY executes for harts that set `cpu->fb_need_bridge = 1`
// (or hart 0 when `vm->jit_irq_wake != 0`)!
// ============================================================================
__global__ void kernel_arch_d_slow_bridge(VmState* vm) {
    if ((threadIdx.x & 31u) != 0) return;
    uint32_t hart = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    if (hart >= vm->num_cpus) return;

    CpuState* cpu = &vm->cpus[hart];
    uint32_t need = cpu->fb_need_bridge;
    if (hart == 0 && (need != 0 || vm->jit_irq_wake != 0)) {
        vm_poll_host_irqs(vm);
    }
    if (need == 0) {
        if (cpu->state == HART_WFI && (cpu_get_mip(vm, cpu) & cpu->sie) != 0) {
            atomicExch(&cpu->state, HART_RUNNING);
        }
        return;
    }
    cpu->fb_need_bridge = 0u;

    CpuTlb* tlb = &vm->tlbs[hart];
    if (cpu->state == HART_STOPPED || cpu->state == HART_HALTED) return;
    if (cpu->state == HART_WFI) {
        if ((cpu_get_mip(vm, cpu) & cpu->sie) != 0) atomicExch(&cpu->state, HART_RUNNING);
        else return;
    }

    sw_tlb_check_epoch(vm, cpu, tlb);
    if (cpu_check_interrupts(vm, cpu)) {
        return;
    }

    uint32_t raw = 0, ilen = 4;
    uint64_t phys_pc = 0, cause = 0, tval = 0;
    if (!vm_fetch_insn(vm, cpu, tlb, cpu->pc, raw, ilen, phys_pc, cause, tval)) {
        cpu_take_trap(vm, cpu, cause, tval, false);
        return;
    }

    if (vm->jit_enabled) jit_profile_pc(vm, phys_pc);

    uint32_t insn32 = (ilen == 2) ? rv64_expand_rvc((uint16_t)raw) : raw;
    rv64_exec_insn32(vm, cpu, tlb, insn32, raw, ilen);
}

// ============================================================================
// V2: Direct-Threaded Zero-Stack (0B STACK, 0B Spills) Pure-PTX Tier-1 Fallback
// ============================================================================
static std::string build_v2_ptx_fallback(int sm_major, int sm_minor) {
    std::ostringstream ss;
    ss << ".version 8.0\n.target sm_" << sm_major << sm_minor << "\n.address_size 64\n\n"
       << ".visible .entry kernel_fallback_v2_ptx(\n"
       << "  .param .u64 p_vm,\n"
       << "  .param .u32 p_max_steps\n"
       << ")\n{\n"
       << "  .shared .align 16 .b64 s_x[64];\n"
       << "  .shared .align 16 .b16 s_prof[1024];\n"
       << "  .reg .pred %p<8>, %p_pf, %p_cold;\n"
       << "  .reg .u32  %w<8>, %hart, %ncpu, %slot, %rem, %jep, %uep, %tep, %gen_hi, %uop_mask, %uop_base, %uop_tsh, %ci, %sbase, %pbase, %priv, %w_acc, %w_mode;\n"
       << "  .reg .u32  %jit_en, %jit_blks, %hot_th, %bchk;\n"
       << "  .reg .u32  %uw<4>, %nw<4>, %uid, %rd, %rs1, %rs2, %ilen, %has1, %has2, %last_rd, %exp_tag;\n"
       << "  .reg .u64  %vm, %ram, %rsz, %cpu, %tlb, %uops, %jtbl, %prof, %bridge, %rz;\n"
       << "  .reg .u64  %pc, %tlb_hi, %satp_root, %sst, %tot_insns;\n"
       << "  .reg .u64  %i_vpg, %i_rpage, %i_roff, %n_roff, %uptr, %nuptr;\n"
       << "  .reg .u64  %l0_r_vpg, %l0_r_delta, %l0_w_vpg, %l0_w_delta;\n"
       << "  .reg .u64  %va, %vb, %vres, %vimm, %last_val, %addr, %gptr, %t<8>;\n"
       << "  .reg .f32  %fs<4>;\n"
       << "  .reg .f64  %fd<4>;\n\n";

    // Prologue: cooperatively zero per-warp 512-entry SMEM profiler filter BEFORE lane-0 filter!
    // Total SMEM = 512B (s_x for 2 warps) + 2048B (s_prof for 2 warps) = 2560B/block -> 10 blocks/SM = 20 cores/SM!
    ss << "  mov.u64 %rz, 0;\n"
       << "  ld.param.u64 %vm,  [p_vm];\n"
       << "  ld.param.u32 %rem, [p_max_steps];\n"
       << "  mov.u32 %w0, %ctaid.x; mov.u32 %w1, %ntid.x; mov.u32 %w2, %tid.x;\n"
       << "  shr.u32 %slot, %w2, 5; and.b32 %slot, %slot, 1;\n"
       << "  mov.u32 %pbase, s_prof; shl.b32 %w5, %slot, 10; add.u32 %pbase, %pbase, %w5;\n"
       << "  and.b32 %w3, %w2, 31; shl.b32 %ci, %w3, 3;\n"
       << "L_zp:\n"
       << "  add.u32 %w5, %pbase, %ci; st.shared.u64 [%w5], %rz;\n"
       << "  add.u32 %ci, %ci, 256; setp.lt.u32 %p0, %ci, 1024; @%p0 bra L_zp;\n"
       << "  bar.warp.sync 4294967295;\n"
       << "  setp.ne.u32 %p0, %w3, 0; @%p0 ret;\n"
       << "  mad.lo.u32 %w4, %w0, %w1, %w2; shr.u32 %hart, %w4, 5;\n"
       << "  ld.global.u32 %ncpu, [%vm + " << offsetof(VmState, num_cpus) << "];\n"
       << "  setp.ge.u32 %p0, %hart, %ncpu; @%p0 ret;\n"
       << "  ld.global.u64 %ram,    [%vm + " << offsetof(VmState, ram) << "];\n"
       << "  ld.global.u64 %rsz,    [%vm + " << offsetof(VmState, ram_size) << "];\n"
       << "  ld.global.u64 %uops,   [%vm + " << offsetof(VmState, uop_cache) << "];\n"
       << "  setp.eq.u64 %p0, %uops, 0; @%p0 ret;\n"
       << "  ld.global.u64 %jtbl,   [%vm + " << offsetof(VmState, jit_table) << "];\n"
       << "  ld.global.u64 %prof,   [%vm + " << offsetof(VmState, prof_counts) << "];\n"
       << "  ld.global.u64 %bridge, [%vm + " << offsetof(VmState, bridge) << "];\n"
       << "  ld.global.u32 %jit_en, [%vm + " << offsetof(VmState, jit_enabled) << "];\n"
       << "  ld.global.u32 %jit_blks,[%vm + " << offsetof(VmState, jit_active_blocks) << "];\n"
       << "  ld.global.u32 %hot_th, [%vm + " << offsetof(VmState, jit_hot_thresh) << "];\n"
       << "  ld.global.u64 %t0,     [%vm + " << offsetof(VmState, cpus) << "];\n"
       << "  mul.wide.u32  %t1, %hart, " << sizeof(CpuState) << "; add.u64 %cpu, %t0, %t1;\n"
       << "  ld.global.u64 %t0,     [%vm + " << offsetof(VmState, tlbs) << "];\n"
       << "  mul.wide.u32  %t1, %hart, " << sizeof(CpuTlb) << "; add.u64 %tlb, %t0, %t1;\n"
       << "  ld.global.u32 %w0, [%cpu + " << offsetof(CpuState, state) << "];\n"
       << "  setp.eq.u32 %p0, %w0, " << HART_RUNNING << "; @%p0 bra L_state_run;\n"
       << "  setp.ne.u32 %p0, %w0, " << HART_WFI << "; @%p0 ret;\n"
       // WFI wakeup check right in V2 prologue!
       << "  ld.global.u64 %t1, [%cpu + " << offsetof(CpuState, sie) << "];\n"
       << "  ld.global.u32 %w1, [%cpu + " << offsetof(CpuState, pending_sip) << "]; cvt.u64.u32 %t2, %w1;\n"
       << "  ld.global.u64 %t3, [%cpu + " << offsetof(CpuState, stimecmp) << "];\n"
       << "  mov.u64 %t4, %globaltimer; ld.global.u64 %t5, [%vm + " << offsetof(VmState, boot_globaltimer_ns) << "];\n"
       << "  sub.u64 %t4, %t4, %t5; ld.global.u32 %w2, [%vm + " << offsetof(VmState, time_shift) << "]; shr.u64 %t4, %t4, %w2;\n"
       << "  ld.global.u64 %t5, [%vm + " << offsetof(VmState, time_warp_ticks) << "]; add.u64 %t4, %t4, %t5;\n"
       << "  setp.ge.u64 %p0, %t4, %t3; @%p0 or.b64 %t2, %t2, " << IRQ_BIT_STIP << ";\n"
       << "  and.b64 %t2, %t2, %t1; setp.eq.u64 %p0, %t2, 0; @%p0 ret;\n"
       << "  add.u64 %t0, %cpu, " << offsetof(CpuState, state) << "; atom.global.exch.b32 %w0, [%t0], " << HART_RUNNING << ";\n"
       << "L_state_run:\n"
       // Inline tlb_epoch != cpu->tlb_gen flush (ZERO slow_bridge exit on epoch change!)
       << "  ld.global.u32 %tep, [%vm + " << offsetof(VmState, tlb_epoch) << "];\n"
       << "  ld.global.u32 %w1,  [%cpu + " << offsetof(CpuState, tlb_gen) << "];\n"
       << "  setp.eq.u32 %p0, %tep, %w1; @%p0 bra L_tlb_ok;\n"
       << "  mov.u32 %ci, 0;\n"
       << "L_init_fl_tlb:\n"
       << "  mul.wide.u32 %t0, %ci, 16; add.u64 %t1, %tlb, %t0;\n"
       << "  st.global.v2.u64 [%t1 + " << offsetof(CpuTlb, itag) << "], {%rz, %rz};\n"
       << "  st.global.v2.u64 [%t1 + " << offsetof(CpuTlb, rtag) << "], {%rz, %rz};\n"
       << "  st.global.v2.u64 [%t1 + " << offsetof(CpuTlb, wtag) << "], {%rz, %rz};\n"
       << "  add.u32 %ci, %ci, 1; setp.lt.u32 %p0, %ci, 128; @%p0 bra L_init_fl_tlb;\n"
       << "  st.global.u32 [%cpu + " << offsetof(CpuState, tlb_gen) << "], %tep;\n"
       << "L_tlb_ok:\n"
       << "  ld.global.u32 %jep, [%vm + " << offsetof(VmState, jit_epoch) << "];\n"
       << "  ld.global.u32 %uep, [%vm + " << offsetof(VmState, uop_epoch) << "];\n"
       << "  add.u32 %w0, %jep, %uep;\n"
       << "  and.b32 %gen_hi, %w0, 1023; shl.b32 %gen_hi, %gen_hi, 21; or.b32 %gen_hi, %gen_hi, 2147483648;\n"
       << "  ld.global.u32 %uop_mask, [%vm + " << offsetof(VmState, uop_part_mask) << "];\n"
       << "  ld.global.u32 %w0,       [%vm + " << offsetof(VmState, uop_part_shift) << "];\n"
       << "  ld.global.u32 %uop_tsh,  [%vm + " << offsetof(VmState, uop_tag_shift) << "];\n"
       << "  setp.eq.u32 %p0, %uop_mask, 0; @%p0 mov.u32 %uop_mask, " << UOP_CACHE_MASK << ";\n"
       << "  setp.eq.u32 %p0, %uop_tsh,  0; @%p0 mov.u32 %uop_tsh, 13;\n"
       << "  setp.eq.u32 %p0, %w0, 0; shl.b32 %uop_base, %hart, %w0; @%p0 mov.u32 %uop_base, 0;\n"
       << "L_v2_uop_ok:\n"
       << "  ld.global.u64 %pc,   [%cpu + " << offsetof(CpuState, pc) << "];\n"
       << "  ld.global.u32 %priv, [%cpu + " << offsetof(CpuState, priv) << "];\n"
       << "  ld.global.u64 %sst,  [%cpu + " << offsetof(CpuState, sstatus) << "];\n"
       << "  ld.global.u64 %t3,   [%cpu + " << offsetof(CpuState, satp) << "];\n"
       << "  and.b64 %satp_root, %t3, 17592186044415; shl.b64 %satp_root, %satp_root, 12;\n"
       << "  and.b32 %w0, %priv, 3; cvt.u64.u32 %t0, %w0; shl.b64 %tlb_hi, %t0, 40;\n"
       << "  and.b64 %t2, %sst, " << MSTATUS_SUM << "; setp.ne.u64 %p0, %t2, 0; selp.u64 %t2, " << (1ULL << 42) << ", 0, %p0; or.b64 %tlb_hi, %tlb_hi, %t2;\n"
       << "  and.b64 %t2, %sst, " << MSTATUS_MXR << "; setp.ne.u64 %p0, %t2, 0; selp.u64 %t2, " << (1ULL << 43) << ", 0, %p0; or.b64 %tlb_hi, %tlb_hi, %t2;\n"
       << "  shr.u64 %t2, %t3, 44; and.b64 %t2, %t2, 65535; shl.b64 %t2, %t2, 44; or.b64 %tlb_hi, %tlb_hi, %t2;\n"
       << "  shr.u64 %t2, %t3, 60; cvt.u32.u64 %w_mode, %t2;\n"
       << "  setp.eq.u32 %p0, %w0, " << PRIV_M << "; @%p0 mov.u32 %w_mode, 0;\n"
       << "  setp.ne.u32 %p1, %w_mode, 0; setp.ne.and.u32 %p1, %w_mode, 8, %p1; setp.ne.and.u32 %p1, %w_mode, 9, %p1; @%p1 bra L_early_bridge;\n"
       << "  setp.ne.u32 %p0, %w_mode, 0; selp.u64 %t2, " << (1ULL << 60) << ", 0, %p0; or.b64 %tlb_hi, %tlb_hi, %t2;\n"
       << "  or.b64 %tlb_hi, %tlb_hi, 9223372036854775808;\n"
       << "  mov.u64 %tot_insns, 0; mov.u64 %i_vpg, 1; mov.u64 %i_rpage, 0; mov.u32 %bchk, 4294967295; setp.ne.u32 %p_cold, 0, 0;\n"
       << "  mov.u64 %l0_r_vpg, 1; mov.u64 %l0_w_vpg, 1; mov.u32 %last_rd, 0; mov.u64 %last_val, 0;\n";

    ss << "  mov.u32 %sbase, s_x; shl.b32 %w0, %slot, 8; add.u32 %sbase, %sbase, %w0;\n"
       << "  st.shared.u64 [%sbase], %rz;\n"
       << "  mov.u32 %ci, 1;\n"
       << "L_ldrf:\n"
       << "  mul.wide.u32 %t0, %ci, 8; add.u64 %t1, %cpu, %t0; ld.global.u64 %t2, [%t1];\n"
       << "  shl.b32 %w1, %ci, 3; add.u32 %w1, %sbase, %w1; st.shared.u64 [%w1], %t2;\n"
       << "  add.u32 %ci, %ci, 1; setp.lt.u32 %p0, %ci, 32; @%p0 bra L_ldrf;\n"
       << "  bra L_branch_target;\n"
       << "L_early_bridge:\n"
       << "  st.global.u32 [%cpu + " << offsetof(CpuState, fb_need_bridge) << "], 1;\n"
       << "  setp.ne.u64 %p0, %bridge, 0; @%p0 st.global.wt.u32 [%bridge + " << offsetof(HostBridge, fb_need_bridge) << "], 1;\n"
       << "  ret;\n\n";

    // Branch target + periodic checks + inline TLB epoch refresh + immediate JIT re-entry
    ss << "L_branch_target:\n"
       << "  setp.le.s32 %p0, %rem, 0; @%p0 bra L_exit;\n"
       << "  add.u32 %bchk, %bchk, 1; and.b32 %w0, %bchk, 255; setp.ne.u32 %p0, %w0, 0; @%p0 bra L_bt_go;\n"
       << "  ld.global.u32 %w0, [%vm + " << offsetof(VmState, stop_gpu) << "];\n"
       << "  setp.ne.u32 %p0, %w0, 0; @%p0 bra L_exit;\n"
       << "  and.b32 %w0, %bchk, 4095; setp.ne.u32 %p0, %w0, 0; @%p0 bra L_bt_nob;\n"
       << "  setp.eq.u64 %p0, %bridge, 0; @%p0 bra L_bt_nob;\n"
       << "  ld.global.cv.u32 %w0, [%bridge + " << offsetof(HostBridge, force_exit) << "];\n"
       << "  ld.global.cv.u32 %w1, [%bridge + " << offsetof(HostBridge, shutdown_flag) << "]; or.b32 %w0, %w0, %w1;\n"
       << "  setp.ne.u32 %p0, %w0, 0; @%p0 bra L_exit;\n"
       << "  ld.global.cv.u32 %w0, [%bridge + " << offsetof(HostBridge, jit_swap_ready) << "];\n"
       << "  setp.gt.u64 %p1, %tot_insns, 0; setp.ne.and.u32 %p0, %w0, 0, %p1; @%p0 bra L_exit;\n"
       << "L_bt_nob:\n"
       << "  ld.global.u32 %w0, [%vm + " << offsetof(VmState, jit_irq_wake) << "];\n"
       << "  setp.ne.u32 %p0, %w0, 0; @%p0 bra L_slow_exit;\n"
       << "  ld.global.u32 %w0, [%vm + " << offsetof(VmState, jit_epoch) << "]; setp.ne.u32 %p0, %w0, %jep; @%p0 bra L_exit;\n"
       << "  ld.global.u32 %w0, [%vm + " << offsetof(VmState, uop_epoch) << "]; setp.eq.u32 %p0, %w0, %uep; @%p0 bra L_v2_uep_ok;\n"
       << "  mov.u32 %uep, %w0; add.u32 %w0, %jep, %uep;\n"
       << "  and.b32 %gen_hi, %w0, 1023; shl.b32 %gen_hi, %gen_hi, 21; or.b32 %gen_hi, %gen_hi, 2147483648;\n"
       << "  mov.u64 %i_vpg, 1;\n"
       << "L_v2_uep_ok:\n"
       // Mid-slice inline TLB epoch refresh
       << "  ld.global.u32 %w0, [%vm + " << offsetof(VmState, tlb_epoch) << "]; setp.eq.u32 %p0, %w0, %tep; @%p0 bra L_bt_irq;\n"
       << "  mov.u32 %tep, %w0; mov.u32 %ci, 0;\n"
       << "L_mid_fl_tlb:\n"
       << "  mul.wide.u32 %t0, %ci, 16; add.u64 %t1, %tlb, %t0;\n"
       << "  st.global.v2.u64 [%t1 + " << offsetof(CpuTlb, itag) << "], {%rz, %rz};\n"
       << "  st.global.v2.u64 [%t1 + " << offsetof(CpuTlb, rtag) << "], {%rz, %rz};\n"
       << "  st.global.v2.u64 [%t1 + " << offsetof(CpuTlb, wtag) << "], {%rz, %rz};\n"
       << "  add.u32 %ci, %ci, 1; setp.lt.u32 %p0, %ci, 128; @%p0 bra L_mid_fl_tlb;\n"
       << "  st.global.u32 [%cpu + " << offsetof(CpuState, tlb_gen) << "], %tep;\n"
       << "  mov.u64 %i_vpg, 1; mov.u64 %l0_r_vpg, 1; mov.u64 %l0_w_vpg, 1;\n"
       // Periodic RISC-V S/U interrupt & timer check!
       << "L_bt_irq:\n"
       << "  setp.ne.u32 %p0, %hart, 0; @%p0 bra L_bt_irq2;\n"
       << "  and.b32 %w0, %bchk, 8191; setp.ne.u32 %p0, %w0, 0; @%p0 bra L_bt_irq2;\n"
       << "  setp.eq.u64 %p0, %bridge, 0; @%p0 bra L_bt_irq2;\n";
    static const uint32_t kPollIrqs[6] = {1u, 2u, 3u, 4u, 5u, 10u};
    for (uint32_t irq : kPollIrqs) {
        ss << "  ld.global.cv.u32 %w0, [%bridge + " << (offsetof(HostBridge, host_irq_seq) + irq * 4u) << "];\n"
           << "  ld.global.u32 %w1, [%vm + " << (offsetof(VmState, seen_irq_seq) + irq * 4u) << "];\n"
           << "  setp.ne.u32 %p0, %w0, %w1; @%p0 bra L_slow_exit;\n";
    }
    ss << "L_bt_irq2:\n"
       << "  setp.eq.u32 %p0, %priv, " << PRIV_M << "; @%p0 bra L_bt_go;\n"
       << "  and.b64 %t0, %sst, " << MSTATUS_SIE << "; setp.ne.u64 %p0, %t0, 0;\n"
       << "  setp.eq.or.u32 %p0, %priv, 0, %p0; @!%p0 bra L_bt_go;\n"
       << "  ld.global.u64 %t1, [%cpu + " << offsetof(CpuState, sie) << "]; setp.eq.u64 %p0, %t1, 0; @%p0 bra L_bt_go;\n"
       << "  ld.global.u32 %w0, [%cpu + " << offsetof(CpuState, pending_sip) << "]; cvt.u64.u32 %t2, %w0;\n"
       << "  and.b64 %t2, %t2, %t1; setp.ne.u64 %p0, %t2, 0; @%p0 bra L_slow_exit;\n"
       << "  and.b64 %t2, %t1, " << IRQ_BIT_STIP << "; setp.eq.u64 %p0, %t2, 0; @%p0 bra L_bt_go;\n"
       << "  ld.global.u64 %t3, [%cpu + " << offsetof(CpuState, stimecmp) << "];\n"
       << "  mov.u64 %t4, %globaltimer; ld.global.u64 %t5, [%vm + " << offsetof(VmState, boot_globaltimer_ns) << "];\n"
       << "  sub.u64 %t4, %t4, %t5; ld.global.u32 %w0, [%vm + " << offsetof(VmState, time_shift) << "]; shr.u64 %t4, %t4, %w0;\n"
       << "  ld.global.u64 %t5, [%vm + " << offsetof(VmState, time_warp_ticks) << "]; add.u64 %t4, %t4, %t5;\n"
       << "  setp.ge.u64 %p0, %t4, %t3; @%p0 bra L_slow_exit;\n"
       << "L_bt_go:\n"
       << "  and.b64 %t0, %pc, 18446744073709547520;\n"
       << "  setp.eq.u64 %p0, %t0, %i_vpg; @%p0 bra L_same_ipg;\n"
       << "  shr.u64 %t1, %pc, 12; and.b64 %t2, %t1, 1099511627775; or.b64 %t2, %t2, %tlb_hi;\n"
       << "  and.b64 %t3, %t1, " << SW_TLB_MASK << "; shl.b64 %t3, %t3, 3; add.u64 %t3, %tlb, %t3;\n"
       << "  ld.global.u64 %t4, [%t3 + " << offsetof(CpuTlb, itag) << "];\n"
       << "  setp.eq.u64 %p0, %t4, %t2; @%p0 bra L_itlb_hit;\n"
       << "  and.b64 %t5, %tlb_hi, " << (1ULL << 60) << "; setp.ne.u64 %p0, %t5, 0; @%p0 mov.u64 %addr, %pc; @%p0 mov.u32 %w_acc, 0; @%p0 bra L_sv39_walk;\n"
       << "  setp.lt.u64 %p0, %pc, " << PHYS_RAM_BASE << "; @%p0 bra L_slow_exit;\n"
       << "  sub.u64 %t4, %pc, " << PHYS_RAM_BASE << "; setp.ge.u64 %p0, %t4, %rsz; @%p0 bra L_slow_exit;\n"
       << "  and.b64 %i_rpage, %t4, 18446744073709547520;\n"
       << "  st.global.u64 [%t3 + " << offsetof(CpuTlb, itag) << "], %t2;\n"
       << "  st.global.u64 [%t3 + " << offsetof(CpuTlb, ipa)  << "], %i_rpage;\n"
       << "  mov.u64 %i_vpg, %t0;\n"
       << "  shr.u64 %t1, %i_rpage, %uop_tsh; cvt.u32.u64 %w0, %t1; and.b32 %w0, %w0, 2097151; or.b32 %exp_tag, %gen_hi, %w0;\n"
       << "  bra L_same_ipg;\n"
       << "L_itlb_hit:\n"
       << "  ld.global.u64 %i_rpage, [%t3 + " << offsetof(CpuTlb, ipa) << "];\n"
       << "  mov.u64 %i_vpg, %t0;\n"
       << "  shr.u64 %t1, %i_rpage, %uop_tsh; cvt.u32.u64 %w0, %t1; and.b32 %w0, %w0, 2097151; or.b32 %exp_tag, %gen_hi, %w0;\n"
       << "L_same_ipg:\n"
       << "  and.b64 %t0, %pc, 1; setp.ne.u64 %p0, %t0, 0; @%p0 bra L_slow_exit;\n"
       << "  and.b64 %t0, %pc, 4095;\n"
       << "  add.u64 %i_roff, %i_rpage, %t0;\n"
       // Overlap 128-bit coherent per-hart uop_cache fetch with JIT lookup & profiling!
       << "  shr.u64 %t1, %i_roff, 1; cvt.u32.u64 %w0, %t1; and.b32 %w0, %w0, %uop_mask; or.b32 %w0, %w0, %uop_base;\n"
       << "  mul.wide.u32 %t1, %w0, 16; add.u64 %uptr, %uops, %t1;\n"
       << "  ld.global.v4.u32 {%uw0, %uw1, %uw2, %uw3}, [%uptr];\n"
       // Anti-ping-pong JIT re-entry (skipped completely when jit_blks==0!) + SMEM-filtered hot-PC profiling!
       << "  setp.eq.u32 %p0, %jit_en, 0; @%p0 bra L_have_uop;\n"
       << "  add.u64 %t5, %i_roff, " << PHYS_RAM_BASE << ";\n"
       << "  ld.global.u32 %w0, [%vm + " << offsetof(VmState, jit_hash_mask) << "]; cvt.u64.u32 %t7, %w0;\n"
       << "  shr.u64 %t6, %t5, 1; and.b64 %t6, %t6, %t7;\n"
       << "  setp.eq.u32 %p0, %jit_blks, 0; setp.eq.or.u64 %p0, %jtbl, 0, %p0; @%p0 bra L_do_prof;\n"
       << "  shl.b64 %t7, %t6, 4; add.u64 %t7, %jtbl, %t7;\n"
       << "  ld.global.u64 %t4, [%t7 + 0];\n"
       << "  setp.ne.u64 %p0, %t4, %t5; @%p0 bra L_do_prof;\n"
       << "  ld.global.u32 %w0, [%t7 + 8]; ld.global.u32 %w1, [%t7 + 12];\n"
       << "  setp.gt.u32 %p0, %w0, 0; setp.eq.and.u32 %p0, %w1, %jep, %p0;\n"
       << "  @!%p0 bra L_do_prof;\n"
       // Immediate exit at tot_insns >= 1 if we haven't been running cold uncompiled blocks,
       // or once tot_insns >= 128 if returning from cold uncompiled functions (prevents 19-insn ping-pong)!
       << "  setp.ge.u64 %p1, %tot_insns, 1; @!%p1 bra L_have_uop;\n"
       << "  @!%p_cold bra L_exit;\n"
       << "  setp.ge.u64 %p1, %tot_insns, 128; @%p1 bra L_exit;\n"
       << "  bra L_have_uop;\n"
       << "L_do_prof:\n"
       << "  setp.eq.u32 %p_cold, 0, 0;\n"
       << "  setp.eq.u64 %p0, %prof, 0; @%p0 bra L_have_uop;\n"
       // Exact L1-cached profiling when <=16 harts are active (0 hash collisions, 0 lost counts across IPI/HSM slices!),
       // and 512-entry SMEM profiler filter (+8 on 1st, 9th, 17th... hit) when >16 harts run concurrently!
       << "  ld.global.u32 %w6, [%vm + " << offsetof(VmState, last_active_harts) << "];\n"
       << "  setp.le.u32 %p0, %w6, 16; @%p0 bra L_prof_direct;\n"
       << "  cvt.u32.u64 %w2, %t6; and.b32 %w2, %w2, 511; shl.b32 %w2, %w2, 1; add.u32 %w2, %pbase, %w2;\n"
       << "  ld.shared.u16 %w3, [%w2]; add.u32 %w3, %w3, 1; st.shared.u16 [%w2], %w3;\n"
       << "  and.b32 %w4, %w3, 7; setp.ne.u32 %p0, %w4, 1; @%p0 bra L_have_uop;\n"
       << "  mov.u32 %w5, 8; shl.b64 %t7, %t6, 2; add.u64 %t7, %prof, %t7; bra L_prof_atom;\n"
       << "L_prof_direct:\n"
       << "  mov.u32 %w5, 1; shl.b64 %t7, %t6, 2; add.u64 %t7, %prof, %t7;\n"
       << "  setp.eq.u32 %p0, %ncpu, 1; @!%p0 bra L_prof_atom;\n"
       << "  ld.global.u32 %w0, [%t7]; add.u32 %w1, %w0, 1; st.global.u32 [%t7], %w1; bra L_prof_chk;\n"
       << "L_prof_atom:\n"
       << "  atom.global.add.u32 %w0, [%t7], %w5; add.u32 %w1, %w0, %w5;\n"
       << "L_prof_chk:\n"
       << "  setp.lt.u32 %p0, %w0, %hot_th; setp.ge.and.u32 %p0, %w1, %hot_th, %p0;\n"
       << "  and.b32 %w4, %w1, 4095; setp.gt.u32 %p1, %w1, %hot_th; setp.lt.and.u32 %p1, %w4, %w5, %p1;\n"
       << "  or.pred %p0, %p0, %p1; @!%p0 bra L_have_uop;\n"
       << "  add.u64 %t7, %bridge, " << offsetof(HostBridge, hot_queue_tail) << ";\n"
       << "  atom.sys.global.add.u32 %w1, [%t7], 1;\n"
       << "  ld.global.cv.u32 %w2, [%bridge + " << offsetof(HostBridge, hot_queue_head) << "];\n"
       << "  sub.u32 %w3, %w1, %w2; setp.ge.u32 %p0, %w3, " << (HOT_QUEUE_SIZE - 1u) << "; @%p0 bra L_have_uop;\n"
       << "  and.b32 %w1, %w1, " << (HOT_QUEUE_SIZE - 1u) << "; mul.wide.u32 %t7, %w1, 8;\n"
       << "  add.u64 %t7, %bridge, %t7; st.global.wt.u64 [%t7 + " << offsetof(HostBridge, hot_queue_pcs) << "], %t5;\n"
       << "  membar.sys;\n"
       << "  bra L_have_uop;\n\n";

    ss << "L_seq_next:\n"
       << "  cvt.u64.u32 %t0, %ilen; add.u64 %pc, %pc, %t0; add.u64 %i_roff, %i_roff, %t0;\n"
       << "  @!%p_pf bra L_branch_target;\n"
       << "  mov.u32 %uw0, %nw0; mov.u32 %uw1, %nw1; mov.u32 %uw2, %nw2; mov.u32 %uw3, %nw3;\n";

    ss << "L_have_uop:\n"
       << "  setp.ne.u32 %p0, %uw0, %exp_tag; @%p0 bra L_uop_miss;\n"
       << "L_have_uop_ok:\n"
       << "  and.b32 %uid,   %uw1, 255;\n"
       << "  setp.eq.u32 %p0, %uid, 0; @%p0 bra L_slow_exit;\n"
       << "  bfe.u32 %rd,    %uw1, 8, 5;\n"
       << "  bfe.u32 %rs1,   %uw1, 13, 5;\n"
       << "  bfe.u32 %rs2,   %uw1, 18, 5;\n"
       << "  bfe.u32 %ilen,  %uw1, 23, 4;\n"
       << "  bfe.u32 %w2,    %uw1, 27, 1;\n"
       << "  bfe.u32 %w0,    %uw1, 28, 1;\n"
       << "  bfe.u32 %has1,  %uw1, 29, 1;\n"
       << "  bfe.u32 %has2,  %uw1, 30, 1;\n"
       << "  cvt.u64.u32 %t0, %ilen; add.u64 %n_roff, %i_roff, %t0;\n"
       << "  and.b64 %t1, %n_roff, 4095; setp.eq.u32 %p_pf, %w2, 0; setp.le.and.u64 %p_pf, %t1, 4092, %p_pf;\n"
       << "  and.b64 %t2, %n_roff, 18446744073709547520; setp.eq.and.u64 %p_pf, %t2, %i_rpage, %p_pf;\n"
       << "  shr.u64 %t3, %n_roff, 1; cvt.u32.u64 %w4, %t3; and.b32 %w4, %w4, %uop_mask; or.b32 %w4, %w4, %uop_base;\n"
       << "  mul.wide.u32 %t3, %w4, 16; add.u64 %nuptr, %uops, %t3;\n"
       << "  @%p_pf ld.global.v4.u32 {%nw0, %nw1, %nw2, %nw3}, [%nuptr];\n"
       << "  setp.ne.u32 %p0, %has1, 0; setp.eq.and.u32 %p1, %rs1, %last_rd, %p0; setp.ne.and.u32 %p2, %rs1, %last_rd, %p0;\n"
       << "  mov.u64 %va, 0; @%p1 mov.u64 %va, %last_val;\n"
       << "  shl.b32 %w4, %rs1, 3; add.u32 %w4, %sbase, %w4; @%p2 ld.shared.u64 %va, [%w4];\n"
       << "  setp.ne.u32 %p3, %has2, 0; setp.eq.and.u32 %p4, %rs2, %last_rd, %p3; setp.ne.and.u32 %p5, %rs2, %last_rd, %p3;\n"
       << "  mov.u64 %vb, 0; @%p4 mov.u64 %vb, %last_val;\n"
       << "  shl.b32 %w5, %rs2, 3; add.u32 %w5, %sbase, %w5; @%p5 ld.shared.u64 %vb, [%w5];\n"
       << "  add.u32 %w1, %w0, 1; cvt.u64.u32 %t0, %w1; add.u64 %tot_insns, %tot_insns, %t0; sub.u32 %rem, %rem, %w1;\n"
       << "  cvt.s64.s32 %vimm, %uw2;\n"
       << "L_jt: .branchtargets\n"
       << "  L_undo_exit,\n"
       << "  L_ADDI, L_SLTI, L_SLTIU, L_XORI, L_ORI, L_ANDI,\n"
       << "  L_SLLI, L_SRLI, L_SRAI, L_ADDIW, L_SLLIW, L_SRLIW, L_SRAIW,\n"
       << "  L_ADD, L_SLL, L_SLT, L_SLTU, L_XOR, L_SRL, L_OR, L_AND, L_SUB, L_SRA,\n"
       << "  L_ADDW, L_SUBW, L_SLLW, L_SRLW, L_SRAW,\n"
       << "  L_MUL, L_MULH, L_MULHSU, L_MULHU, L_DIV, L_DIVU, L_REM, L_REMU,\n"
       << "  L_MULW, L_DIVW, L_DIVUW, L_REMW, L_REMUW,\n"
       << "  L_LUI, L_AUIPC, L_JAL, L_JALR,\n"
       << "  L_BEQ, L_BNE, L_BLT, L_BGE, L_BLTU, L_BGEU,\n"
       << "  L_LB, L_LH, L_LW, L_LD, L_LBU, L_LHU, L_LWU, L_FLW, L_FLD, L_AMO_LR,\n"
       << "  L_SB, L_SH, L_SW, L_SD, L_FSW, L_FSD, L_AMO_RW,\n"
       << "  L_LI32, L_AUIPC_ADDI, L_SLLI_ADDI, L_SLLI_ADD, L_ANDI_BEQZ, L_ANDI_BNEZ,\n"
       << "  L_ECALL, L_SRET, L_FAST_CSR, L_FENCE, L_FP_OP, L_FP_FMA;\n"
       << "  brx.idx %uid, L_jt;\n\n";

    ss << "L_wb_seq:\n"
       << "  setp.eq.u32 %p0, %rd, 0; @%p0 bra L_seq_next;\n"
       << "  mov.u32 %last_rd, %rd; mov.u64 %last_val, %vres;\n"
       << "  shl.b32 %w4, %rd, 3; add.u32 %w4, %sbase, %w4; st.shared.u64 [%w4], %vres;\n"
       << "  bra L_seq_next;\n\n";

    auto emit_wb_br = [&]() {
        ss << "  setp.ne.u32 %p0, %rd, 0; @%p0 mov.u32 %last_rd, %rd; @%p0 mov.u64 %last_val, %vres;\n"
           << "  shl.b32 %w4, %rd, 3; add.u32 %w4, %sbase, %w4; @%p0 st.shared.u64 [%w4], %vres;\n";
    };

    ss << "L_ADDI:  add.u64 %vres, %va, %vimm; bra L_wb_seq;\n"
       << "L_SLTI:  setp.lt.s64 %p0, %va, %vimm; selp.u64 %vres, 1, 0, %p0; bra L_wb_seq;\n"
       << "L_SLTIU: setp.lt.u64 %p0, %va, %vimm; selp.u64 %vres, 1, 0, %p0; bra L_wb_seq;\n"
       << "L_XORI:  xor.b64 %vres, %va, %vimm; bra L_wb_seq;\n"
       << "L_ORI:   or.b64  %vres, %va, %vimm; bra L_wb_seq;\n"
       << "L_ANDI:  and.b64 %vres, %va, %vimm; bra L_wb_seq;\n"
       << "L_SLLI:  shl.b64 %vres, %va, %uw2;  bra L_wb_seq;\n"
       << "L_SRLI:  shr.u64 %vres, %va, %uw2;  bra L_wb_seq;\n"
       << "L_SRAI:  shr.s64 %vres, %va, %uw2;  bra L_wb_seq;\n"
       << "L_ADDIW: cvt.u32.u64 %w0, %va; add.u32 %w0, %w0, %uw2; cvt.s64.s32 %vres, %w0; bra L_wb_seq;\n"
       << "L_SLLIW: cvt.u32.u64 %w0, %va; shl.b32 %w0, %w0, %uw2; cvt.s64.s32 %vres, %w0; bra L_wb_seq;\n"
       << "L_SRLIW: cvt.u32.u64 %w0, %va; shr.u32 %w0, %w0, %uw2; cvt.s64.s32 %vres, %w0; bra L_wb_seq;\n"
       << "L_SRAIW: cvt.u32.u64 %w0, %va; shr.s32 %w0, %w0, %uw2; cvt.s64.s32 %vres, %w0; bra L_wb_seq;\n";

    ss << "L_ADD:  add.u64 %vres, %va, %vb; bra L_wb_seq;\n"
       << "L_SUB:  sub.u64 %vres, %va, %vb; bra L_wb_seq;\n"
       << "L_SLL:  cvt.u32.u64 %w0, %vb; and.b32 %w0, %w0, 63; shl.b64 %vres, %va, %w0; bra L_wb_seq;\n"
       << "L_SLT:  setp.lt.s64 %p0, %va, %vb; selp.u64 %vres, 1, 0, %p0; bra L_wb_seq;\n"
       << "L_SLTU: setp.lt.u64 %p0, %va, %vb; selp.u64 %vres, 1, 0, %p0; bra L_wb_seq;\n"
       << "L_XOR:  xor.b64 %vres, %va, %vb; bra L_wb_seq;\n"
       << "L_SRL:  cvt.u32.u64 %w0, %vb; and.b32 %w0, %w0, 63; shr.u64 %vres, %va, %w0; bra L_wb_seq;\n"
       << "L_SRA:  cvt.u32.u64 %w0, %vb; and.b32 %w0, %w0, 63; shr.s64 %vres, %va, %w0; bra L_wb_seq;\n"
       << "L_OR:   or.b64  %vres, %va, %vb; bra L_wb_seq;\n"
       << "L_AND:  and.b64 %vres, %va, %vb; bra L_wb_seq;\n"
       << "L_ADDW: cvt.u32.u64 %w0, %va; cvt.u32.u64 %w1, %vb; add.u32 %w0, %w0, %w1; cvt.s64.s32 %vres, %w0; bra L_wb_seq;\n"
       << "L_SUBW: cvt.u32.u64 %w0, %va; cvt.u32.u64 %w1, %vb; sub.u32 %w0, %w0, %w1; cvt.s64.s32 %vres, %w0; bra L_wb_seq;\n"
       << "L_SLLW: cvt.u32.u64 %w0, %va; cvt.u32.u64 %w1, %vb; and.b32 %w1, %w1, 31; shl.b32 %w0, %w0, %w1; cvt.s64.s32 %vres, %w0; bra L_wb_seq;\n"
       << "L_SRLW: cvt.u32.u64 %w0, %va; cvt.u32.u64 %w1, %vb; and.b32 %w1, %w1, 31; shr.u32 %w0, %w0, %w1; cvt.s64.s32 %vres, %w0; bra L_wb_seq;\n"
       << "L_SRAW: cvt.u32.u64 %w0, %va; cvt.u32.u64 %w1, %vb; and.b32 %w1, %w1, 31; shr.s32 %w0, %w0, %w1; cvt.s64.s32 %vres, %w0; bra L_wb_seq;\n";

    ss << "L_MUL:    mul.lo.u64 %vres, %va, %vb; bra L_wb_seq;\n"
       << "L_MULH:   mul.hi.s64 %vres, %va, %vb; bra L_wb_seq;\n"
       << "L_MULHSU: mul.hi.u64 %t0, %va, %vb; setp.lt.s64 %p0, %va, 0; sub.u64 %t1, %t0, %vb; selp.u64 %vres, %t1, %t0, %p0; bra L_wb_seq;\n"
       << "L_MULHU:  mul.hi.u64 %vres, %va, %vb; bra L_wb_seq;\n"
       << "L_DIV:    setp.eq.u64 %p0, %vb, 0; setp.eq.u64 %p1, %va, 9223372036854775808; setp.eq.and.u64 %p1, %vb, 18446744073709551615, %p1; or.pred %p2, %p0, %p1; selp.u64 %t1, 1, %vb, %p2; div.s64 %t0, %va, %t1; selp.u64 %t0, 9223372036854775808, %t0, %p1; selp.u64 %vres, 18446744073709551615, %t0, %p0; bra L_wb_seq;\n"
       << "L_DIVU:   setp.eq.u64 %p0, %vb, 0; selp.u64 %t1, 1, %vb, %p0; div.u64 %t0, %va, %t1; selp.u64 %vres, 18446744073709551615, %t0, %p0; bra L_wb_seq;\n"
       << "L_REM:    setp.eq.u64 %p0, %vb, 0; setp.eq.u64 %p1, %va, 9223372036854775808; setp.eq.and.u64 %p1, %vb, 18446744073709551615, %p1; or.pred %p2, %p0, %p1; selp.u64 %t1, 1, %vb, %p2; rem.s64 %t0, %va, %t1; selp.u64 %t0, 0, %t0, %p1; selp.u64 %vres, %va, %t0, %p0; bra L_wb_seq;\n"
       << "L_REMU:   setp.eq.u64 %p0, %vb, 0; selp.u64 %t1, 1, %vb, %p0; rem.u64 %t0, %va, %t1; selp.u64 %vres, %va, %t0, %p0; bra L_wb_seq;\n"
       << "L_MULW:   cvt.u32.u64 %w0, %va; cvt.u32.u64 %w1, %vb; mul.lo.u32 %w0, %w0, %w1; cvt.s64.s32 %vres, %w0; bra L_wb_seq;\n"
       << "L_DIVW:   cvt.u32.u64 %w0, %va; cvt.u32.u64 %w1, %vb; setp.eq.u32 %p0, %w1, 0; setp.eq.u32 %p1, %w0, 2147483648; setp.eq.and.u32 %p1, %w1, 4294967295, %p1; or.pred %p2, %p0, %p1; selp.u32 %w2, 1, %w1, %p2; div.s32 %w0, %w0, %w2; selp.u32 %w0, 2147483648, %w0, %p1; selp.u32 %w0, 4294967295, %w0, %p0; cvt.s64.s32 %vres, %w0; bra L_wb_seq;\n"
       << "L_DIVUW:  cvt.u32.u64 %w0, %va; cvt.u32.u64 %w1, %vb; setp.eq.u32 %p0, %w1, 0; selp.u32 %w2, 1, %w1, %p0; div.u32 %w0, %w0, %w2; selp.u32 %w0, 4294967295, %w0, %p0; cvt.s64.s32 %vres, %w0; bra L_wb_seq;\n"
       << "L_REMW:   cvt.u32.u64 %w0, %va; cvt.u32.u64 %w1, %vb; setp.eq.u32 %p0, %w1, 0; setp.eq.u32 %p1, %w0, 2147483648; setp.eq.and.u32 %p1, %w1, 4294967295, %p1; or.pred %p2, %p0, %p1; selp.u32 %w2, 1, %w1, %p2; rem.s32 %w2, %w0, %w2; selp.u32 %w2, 0, %w2, %p1; selp.u32 %w0, %w0, %w2, %p0; cvt.s64.s32 %vres, %w0; bra L_wb_seq;\n"
       << "L_REMUW:  cvt.u32.u64 %w0, %va; cvt.u32.u64 %w1, %vb; setp.eq.u32 %p0, %w1, 0; selp.u32 %w2, 1, %w1, %p0; rem.u32 %w2, %w0, %w2; selp.u32 %w0, %w0, %w2, %p0; cvt.s64.s32 %vres, %w0; bra L_wb_seq;\n";

    ss << "L_LUI:        mov.u64 %vres, %vimm; bra L_wb_seq;\n"
       << "L_AUIPC:      add.u64 %vres, %pc, %vimm; bra L_wb_seq;\n"
       << "L_LI32:       mov.u64 %vres, %vimm; bra L_wb_seq;\n"
       << "L_AUIPC_ADDI: add.u64 %vres, %pc, %vimm; bra L_wb_seq;\n"
       << "L_SLLI_ADDI:  shl.b64 %t0, %va, %uw3; add.u64 %vres, %t0, %vimm; bra L_wb_seq;\n"
       << "L_SLLI_ADD:   shl.b64 %t0, %va, %uw3; add.u64 %vres, %t0, %vb;   bra L_wb_seq;\n"
       << "L_FENCE:      membar.gl; bra L_seq_next;\n"
       << "L_JAL:  cvt.u64.u32 %t0, %ilen; add.u64 %vres, %pc, %t0; add.u64 %pc, %pc, %vimm;\n";
    emit_wb_br();
    ss << "  bra L_branch_target;\n"
       << "L_JALR: cvt.u64.u32 %t0, %ilen; add.u64 %vres, %pc, %t0; add.u64 %t1, %va, %vimm; and.b64 %pc, %t1, 18446744073709551614;\n";
    emit_wb_br();
    ss << "  bra L_branch_target;\n";

    auto emit_br = [&](const char* nm, const char* cmp) {
        ss << "L_" << nm << ": setp." << cmp << " %p0, %va, %vb; @%p0 add.u64 %pc, %pc, %vimm; @%p0 bra L_branch_target; cvt.u64.u32 %t0, %ilen; add.u64 %pc, %pc, %t0; bra L_branch_target;\n";
    };
    emit_br("BEQ", "eq.u64"); emit_br("BNE", "ne.u64"); emit_br("BLT", "lt.s64");
    emit_br("BGE", "ge.s64"); emit_br("BLTU", "lt.u64"); emit_br("BGEU", "ge.u64");

    ss << "L_ANDI_BEQZ: cvt.s64.s32 %t0, %uw3; and.b64 %vres, %va, %t0;\n";
    emit_wb_br();
    ss << "  setp.eq.u64 %p0, %vres, 0; @%p0 add.u64 %pc, %pc, %vimm; @%p0 bra L_branch_target; cvt.u64.u32 %t0, %ilen; add.u64 %pc, %pc, %t0; bra L_branch_target;\n"
       << "L_ANDI_BNEZ: cvt.s64.s32 %t0, %uw3; and.b64 %vres, %va, %t0;\n";
    emit_wb_br();
    ss << "  setp.ne.u64 %p0, %vres, 0; @%p0 add.u64 %pc, %pc, %vimm; @%p0 bra L_branch_target; cvt.u64.u32 %t0, %ilen; add.u64 %pc, %pc, %t0; bra L_branch_target;\n\n";

    // ECALL / SRET / Expanded Fast CSRs
    ss << "L_ECALL:\n"
       << "  setp.ne.u32 %p0, %priv, 0; @%p0 bra L_undo_exit;\n"
       << "  ld.global.u32 %w0, [%vm + " << offsetof(VmState, linux_sbi_mode) << "];\n"
       << "  ld.global.u64 %t0, [%cpu + " << offsetof(CpuState, medeleg) << "]; and.b64 %t0, %t0, 256;\n"
       << "  setp.eq.u32 %p0, %w0, 0; setp.eq.and.u64 %p0, %t0, 0, %p0; @%p0 bra L_undo_exit;\n"
       << "  ld.global.u64 %t0, [%cpu + " << offsetof(CpuState, traps) << "]; add.u64 %t0, %t0, 1; st.global.u64 [%cpu + " << offsetof(CpuState, traps) << "], %t0;\n"
       << "  st.global.u32 [%cpu + " << offsetof(CpuState, lr_size) << "], 0;\n"
       << "  st.global.u64 [%cpu + " << offsetof(CpuState, sepc) << "], %pc;\n"
       << "  st.global.u64 [%cpu + " << offsetof(CpuState, scause) << "], 8;\n"
       << "  st.global.u64 [%cpu + " << offsetof(CpuState, stval) << "], 0;\n"
       << "  and.b64 %t1, %sst, " << MSTATUS_SIE << "; shl.b64 %t1, %t1, 4;\n"
       << "  and.b64 %sst, %sst, " << ~(MSTATUS_SIE | MSTATUS_SPIE | MSTATUS_SPP) << "; or.b64 %sst, %sst, %t1;\n"
       << "  st.global.u64 [%cpu + " << offsetof(CpuState, sstatus) << "], %sst;\n"
       << "  mov.u32 %priv, 1; st.global.u32 [%cpu + " << offsetof(CpuState, priv) << "], 1;\n"
       << "  and.b64 %tlb_hi, %tlb_hi, " << ~(3ULL << 40) << "; or.b64 %tlb_hi, %tlb_hi, " << (1ULL << 40) << ";\n"
       << "  mov.u64 %i_vpg, 1; mov.u64 %l0_r_vpg, 1; mov.u64 %l0_w_vpg, 1;\n"
       << "  ld.global.u64 %t2, [%cpu + " << offsetof(CpuState, stvec) << "]; and.b64 %pc, %t2, 18446744073709551612;\n"
       << "  bra L_branch_target;\n\n";

    ss << "L_SRET:\n"
       << "  setp.ne.u32 %p0, %priv, 1; @%p0 bra L_undo_exit;\n"
       << "  and.b64 %t1, %sst, " << (1ULL << 22) << "; setp.ne.u64 %p0, %t1, 0; @%p0 bra L_undo_exit;\n"
       << "  shr.u64 %t1, %sst, 8; and.b64 %t1, %t1, 1; cvt.u32.u64 %priv, %t1;\n"
       << "  st.global.u32 [%cpu + " << offsetof(CpuState, priv) << "], %priv;\n"
       << "  st.global.u32 [%cpu + " << offsetof(CpuState, lr_size) << "], 0;\n"
       << "  and.b64 %t2, %sst, " << MSTATUS_SPIE << "; shr.u64 %t2, %t2, 4;\n"
       << "  and.b64 %sst, %sst, " << ~(MSTATUS_SIE | MSTATUS_SPIE | MSTATUS_SPP) << "; or.b64 %sst, %sst, %t2; or.b64 %sst, %sst, " << MSTATUS_SPIE << ";\n"
       << "  st.global.u64 [%cpu + " << offsetof(CpuState, sstatus) << "], %sst;\n"
       << "  shl.b64 %t1, %t1, 40; and.b64 %tlb_hi, %tlb_hi, " << ~(3ULL << 40) << "; or.b64 %tlb_hi, %tlb_hi, %t1;\n"
       << "  mov.u64 %i_vpg, 1; mov.u64 %l0_r_vpg, 1; mov.u64 %l0_w_vpg, 1;\n"
       << "  ld.global.u64 %pc, [%cpu + " << offsetof(CpuState, sepc) << "];\n"
       << "  mov.u32 %bchk, 255;\n"
       << "  bra L_branch_target;\n\n";

    ss << "L_FAST_CSR:\n"
       << "  and.b32 %w0, %uw3, 7; and.b32 %w1, %w0, 3; bfe.u32 %w2, %uw3, 3, 5;\n"
       << "  setp.eq.u32 %p6, %w1, 1; setp.ne.or.u32 %p6, %w2, 0, %p6;\n" // %p6 = do_write
       // Unprivileged counters: 0xC00 (3072), 0xC01 (3073), 0xC02 (3074)
       << "  setp.ge.u32 %p0, %uw2, 3072; @!%p0 bra L_csr_priv;\n"
       << "  @%p6 bra L_undo_exit;\n"
       << "  setp.ne.u32 %p0, %priv, 0; @%p0 bra L_csr_cnt_ok;\n"
       << "  sub.u32 %w3, %uw2, 3072; mov.u64 %t0, 1; shl.b64 %t0, %t0, %w3;\n"
       << "  ld.global.u64 %t1, [%cpu + " << offsetof(CpuState, scounteren) << "];\n"
       << "  and.b64 %t1, %t1, %t0; setp.eq.u64 %p0, %t1, 0; @%p0 bra L_undo_exit;\n"
       << "L_csr_cnt_ok:\n"
       << "  setp.eq.u32 %p0, %uw2, 3073; @%p0 bra L_csr_time;\n"
       << "  ld.global.u64 %t0, [%cpu + " << offsetof(CpuState, instret) << "];\n"
       << "  add.u64 %t0, %t0, %tot_insns; sub.u64 %vres, %t0, 1; bra L_wb_seq;\n"
       << "L_csr_time:\n"
       << "  mov.u64 %t0, %globaltimer; ld.global.u64 %t1, [%vm + " << offsetof(VmState, boot_globaltimer_ns) << "];\n"
       << "  sub.u64 %t0, %t0, %t1; ld.global.u32 %w3, [%vm + " << offsetof(VmState, time_shift) << "]; shr.u64 %t0, %t0, %w3;\n"
       << "  ld.global.u64 %t1, [%vm + " << offsetof(VmState, time_warp_ticks) << "]; add.u64 %vres, %t0, %t1; bra L_wb_seq;\n"
       << "L_csr_priv:\n"
       << "  setp.eq.u32 %p0, %priv, 0; @%p0 bra L_undo_exit;\n"
       << "  setp.eq.u32 %p0, %uw2, 256; @%p0 bra L_csr_sstatus;\n"
       << "  mov.u64 %t0, " << offsetof(CpuState, stvec) << ";\n"
       << "  setp.eq.u32 %p0, %uw2, 260; @%p0 mov.u64 %t0, " << offsetof(CpuState, sie) << ";\n"
       << "  setp.eq.u32 %p0, %uw2, 320; @%p0 mov.u64 %t0, " << offsetof(CpuState, sscratch) << ";\n"
       << "  setp.eq.u32 %p0, %uw2, 321; @%p0 mov.u64 %t0, " << offsetof(CpuState, sepc) << ";\n"
       << "  setp.eq.u32 %p0, %uw2, 322; @%p0 mov.u64 %t0, " << offsetof(CpuState, scause) << ";\n"
       << "  setp.eq.u32 %p0, %uw2, 323; @%p0 mov.u64 %t0, " << offsetof(CpuState, stval) << ";\n"
       << "  setp.eq.u32 %p0, %uw2, 333; @%p0 mov.u64 %t0, " << offsetof(CpuState, stimecmp) << ";\n"
       << "  add.u64 %t1, %cpu, %t0;\n"
       << "  ld.global.u64 %vres, [%t1];\n"
       << "  setp.eq.u32 %p0, %uw2, 260; @%p0 and.b64 %vres, %vres, " << (IRQ_BIT_SEIP | IRQ_BIT_STIP | IRQ_BIT_SSIP) << ";\n"
       << "  @!%p6 bra L_wb_seq;\n"
       << "  setp.ge.u32 %p1, %w0, 5; cvt.u64.u32 %t2, %w2; selp.u64 %t2, %t2, %va, %p1;\n"
       << "  or.b64 %t3, %vres, %t2; not.b64 %t4, %t2; and.b64 %t4, %vres, %t4;\n"
       << "  setp.eq.u32 %p2, %w1, 1; setp.eq.u32 %p3, %w1, 2;\n"
       << "  selp.u64 %t5, %t3, %t4, %p3; selp.u64 %t5, %t2, %t5, %p2;\n"
       << "  setp.eq.u32 %p4, %uw2, 260; @%p4 and.b64 %t5, %t5, " << (IRQ_BIT_SEIP | IRQ_BIT_STIP | IRQ_BIT_SSIP) << ";\n"
       << "  setp.eq.u32 %p4, %uw2, 321; @%p4 and.b64 %t5, %t5, 18446744073709551614;\n"
       << "  setp.eq.u32 %p4, %uw2, 261; @%p4 and.b64 %t5, %t5, 18446744073709551613;\n"
       << "  st.global.u64 [%t1], %t5;\n"
       << "  setp.eq.u32 %p4, %uw2, 333; @!%p4 bra L_csr_not_stcmp;\n"
       << "  add.u64 %t2, %cpu, " << offsetof(CpuState, pending_sip) << ";\n"
       << "  atom.global.and.b32 %w3, [%t2], " << ~(uint32_t)IRQ_BIT_STIP << ";\n"
       << "L_csr_not_stcmp:\n"
       << "  setp.eq.u32 %p4, %uw2, 260; @%p4 mov.u32 %bchk, 255; @%p4 setp.ne.u32 %p_pf, 0, 0;\n"
       << "  bra L_wb_seq;\n"
       << "L_csr_sstatus:\n"
       << "  and.b64 %vres, %sst, " << (SSTATUS_WRITE_MASK | MSTATUS_UXL_64) << ";\n"
       << "  or.b64 %vres, %vres, " << MSTATUS_UXL_64 << ";\n"
       << "  and.b64 %t0, %vres, " << MSTATUS_FS_MASK << "; setp.eq.u64 %p0, %t0, " << MSTATUS_FS_MASK << ";\n"
       << "  and.b64 %t1, %vres, " << MSTATUS_VS_MASK << "; setp.eq.or.u64 %p0, %t1, " << MSTATUS_VS_MASK << ", %p0;\n"
       << "  or.b64 %t1, %vres, " << MSTATUS_SD << "; selp.u64 %vres, %t1, %vres, %p0;\n"
       << "  @!%p6 bra L_wb_seq;\n"
       << "  setp.ge.u32 %p1, %w0, 5; cvt.u64.u32 %t2, %w2; selp.u64 %t2, %t2, %va, %p1;\n"
       << "  or.b64 %t3, %vres, %t2; not.b64 %t4, %t2; and.b64 %t4, %vres, %t4;\n"
       << "  setp.eq.u32 %p2, %w1, 1; setp.eq.u32 %p3, %w1, 2;\n"
       << "  selp.u64 %t5, %t3, %t4, %p3; selp.u64 %t5, %t2, %t5, %p2;\n"
       << "  and.b64 %t3, %sst, " << ~SSTATUS_WRITE_MASK << "; and.b64 %t5, %t5, " << SSTATUS_WRITE_MASK << ";\n"
       << "  or.b64 %sst, %t3, %t5; or.b64 %sst, %sst, " << MSTATUS_UXL_64 << ";\n"
       << "  and.b64 %t3, %sst, " << MSTATUS_FS_MASK << "; setp.eq.u64 %p0, %t3, " << MSTATUS_FS_MASK << ";\n"
       << "  and.b64 %t4, %sst, " << MSTATUS_VS_MASK << "; setp.eq.or.u64 %p0, %t4, " << MSTATUS_VS_MASK << ", %p0;\n"
       << "  or.b64 %t4, %sst, " << MSTATUS_SD << "; and.b64 %t5, %sst, " << ~MSTATUS_SD << "; selp.u64 %sst, %t4, %t5, %p0;\n"
       << "  st.global.u64 [%cpu + " << offsetof(CpuState, sstatus) << "], %sst;\n"
       << "  and.b64 %tlb_hi, %tlb_hi, " << ~((1ULL << 42) | (1ULL << 43)) << ";\n"
       << "  and.b64 %t3, %sst, " << MSTATUS_SUM << "; setp.ne.u64 %p0, %t3, 0; selp.u64 %t3, " << (1ULL << 42) << ", 0, %p0; or.b64 %tlb_hi, %tlb_hi, %t3;\n"
       << "  and.b64 %t3, %sst, " << MSTATUS_MXR << "; setp.ne.u64 %p0, %t3, 0; selp.u64 %t3, " << (1ULL << 43) << ", 0, %p0; or.b64 %tlb_hi, %tlb_hi, %t3;\n"
       << "  mov.u64 %i_vpg, 1; mov.u64 %l0_r_vpg, 1; mov.u64 %l0_w_vpg, 1; mov.u32 %bchk, 255; setp.ne.u32 %p_pf, 0, 0;\n"
       << "  bra L_wb_seq;\n\n";

    // Loads (LB..LWU, FLW, FLD, AMO_LR — contiguous indices 0..9!)
    auto emit_ld = [&](const char* nm, uint32_t sz, const char* ldop, int rid) {
        ss << "L_" << nm << ":\n  add.u64 %addr, %va, %vimm;\n";
        if (sz > 1) ss << "  and.b64 %t0, %addr, " << (sz - 1) << "; setp.ne.u64 %p0, %t0, 0; @%p0 bra L_undo_exit;\n";
        ss << "  and.b64 %t0, %addr, 18446744073709547520; setp.ne.u64 %p0, %t0, %l0_r_vpg; @%p0 bra L_rtlb_miss;\n"
           << "L_ld_go_" << rid << ":\n  add.u64 %gptr, %addr, %l0_r_delta;\n  " << ldop << " %vres, [%gptr]; bra L_wb_seq;\n";
    };
    emit_ld("LB", 1, "ld.global.s8", 0); emit_ld("LH", 2, "ld.global.s16", 1); emit_ld("LW", 4, "ld.global.s32", 2);
    emit_ld("LD", 8, "ld.global.u64", 3); emit_ld("LBU", 1, "ld.global.u8", 4); emit_ld("LHU", 2, "ld.global.u16", 5);
    emit_ld("LWU", 4, "ld.global.u32", 6);

    ss << "L_FLW:\n"
       << "  and.b64 %t0, %sst, " << MSTATUS_FS_MASK << "; setp.eq.u64 %p0, %t0, 0; @%p0 bra L_undo_exit;\n"
       << "  add.u64 %addr, %va, %vimm;\n"
       << "  and.b64 %t0, %addr, 3; setp.ne.u64 %p0, %t0, 0; @%p0 bra L_undo_exit;\n"
       << "  and.b64 %t0, %addr, 18446744073709547520; setp.ne.u64 %p0, %t0, %l0_r_vpg; @%p0 bra L_rtlb_miss;\n"
       << "L_ld_go_7:\n"
       << "  add.u64 %gptr, %addr, %l0_r_delta;\n"
       << "  ld.global.u32 %w0, [%gptr]; cvt.u64.u32 %t0, %w0; or.b64 %t0, %t0, 18446744069414584320;\n"
       << "  bra L_fp_wb;\n"
       << "L_FLD:\n"
       << "  and.b64 %t0, %sst, " << MSTATUS_FS_MASK << "; setp.eq.u64 %p0, %t0, 0; @%p0 bra L_undo_exit;\n"
       << "  add.u64 %addr, %va, %vimm;\n"
       << "  and.b64 %t0, %addr, 7; setp.ne.u64 %p0, %t0, 0; @%p0 bra L_undo_exit;\n"
       << "  and.b64 %t0, %addr, 18446744073709547520; setp.ne.u64 %p0, %t0, %l0_r_vpg; @%p0 bra L_rtlb_miss;\n"
       << "L_ld_go_8:\n"
       << "  add.u64 %gptr, %addr, %l0_r_delta;\n"
       << "  ld.global.u64 %t0, [%gptr];\n"
       << "L_fp_wb:\n"
       << "  mul.wide.u32 %t1, %rd, 8; add.u64 %t1, %cpu, %t1; st.global.u64 [%t1 + 256], %t0;\n"
       << "  and.b64 %t2, %sst, " << MSTATUS_FS_MASK << "; setp.eq.u64 %p0, %t2, " << MSTATUS_FS_MASK << "; @%p0 bra L_seq_next;\n"
       << "  or.b64 %sst, %sst, " << ((3ULL << MSTATUS_FS_SHIFT) | MSTATUS_SD) << ";\n"
       << "  st.global.u64 [%cpu + " << offsetof(CpuState, sstatus) << "], %sst;\n"
       << "  bra L_seq_next;\n\n";

    // LR.W / LR.D
    ss << "L_AMO_LR:\n"
       << "  mov.u64 %addr, %va;\n"
       << "  sub.u32 %w0, %uw2, 1; cvt.u64.u32 %t1, %w0;\n"
       << "  and.b64 %t0, %addr, %t1; setp.ne.u64 %p0, %t0, 0; @%p0 bra L_undo_exit;\n"
       << "  and.b64 %t0, %addr, 18446744073709547520; setp.ne.u64 %p0, %t0, %l0_r_vpg; @%p0 bra L_rtlb_miss;\n"
       << "L_ld_go_9:\n"
       << "  add.u64 %gptr, %addr, %l0_r_delta;\n"
       << "  membar.gl;\n"
       << "  setp.eq.u32 %p0, %uw2, 4; @%p0 bra L_lr_w;\n"
       << "  ld.global.u64 %t0, [%gptr]; mov.u64 %vres, %t0; bra L_lr_rec;\n"
       << "L_lr_w:\n"
       << "  ld.global.u32 %w0, [%gptr]; cvt.u64.u32 %t0, %w0; cvt.s64.s32 %vres, %w0;\n"
       << "L_lr_rec:\n"
       << "  sub.u64 %t1, %gptr, %ram; add.u64 %t1, %t1, " << PHYS_RAM_BASE << ";\n"
       << "  st.global.u64 [%cpu + " << offsetof(CpuState, lr_addr) << "], %t1;\n"
       << "  st.global.u64 [%cpu + " << offsetof(CpuState, lr_val)  << "], %t0;\n"
       << "  st.global.u32 [%cpu + " << offsetof(CpuState, lr_size) << "], %uw2;\n"
       << "  bra L_wb_seq;\n\n";

    // Stores (SB..SD, FSW, FSD, AMO_RW — contiguous indices 0..6!)
    auto emit_st = [&](const char* nm, uint32_t sz, const char* stop, int sid) {
        ss << "L_" << nm << ":\n  add.u64 %addr, %va, %vimm;\n";
        if (sz > 1) ss << "  and.b64 %t0, %addr, " << (sz - 1) << "; setp.ne.u64 %p0, %t0, 0; @%p0 bra L_undo_exit;\n";
        ss << "  and.b64 %t0, %addr, 18446744073709547520; setp.ne.u64 %p0, %t0, %l0_w_vpg; @%p0 bra L_wtlb_miss;\n"
           << "L_st_go_" << sid << ":\n  add.u64 %gptr, %addr, %l0_w_delta;\n  " << stop << " [%gptr], %vb; bra L_seq_next;\n";
    };
    emit_st("SB", 1, "st.global.u8", 0); emit_st("SH", 2, "st.global.u16", 1);
    emit_st("SW", 4, "st.global.u32", 2); emit_st("SD", 8, "st.global.u64", 3);

    ss << "L_FSW:\n"
       << "  and.b64 %t0, %sst, " << MSTATUS_FS_MASK << "; setp.eq.u64 %p0, %t0, 0; @%p0 bra L_undo_exit;\n"
       << "  add.u64 %addr, %va, %vimm;\n"
       << "  and.b64 %t0, %addr, 3; setp.ne.u64 %p0, %t0, 0; @%p0 bra L_undo_exit;\n"
       << "  and.b64 %t0, %addr, 18446744073709547520; setp.ne.u64 %p0, %t0, %l0_w_vpg; @%p0 bra L_wtlb_miss;\n"
       << "L_st_go_4:\n"
       << "  add.u64 %gptr, %addr, %l0_w_delta;\n"
       << "  mul.wide.u32 %t1, %rs2, 8; add.u64 %t1, %cpu, %t1; ld.global.u32 %w0, [%t1 + 256];\n"
       << "  st.global.u32 [%gptr], %w0; bra L_seq_next;\n"
       << "L_FSD:\n"
       << "  and.b64 %t0, %sst, " << MSTATUS_FS_MASK << "; setp.eq.u64 %p0, %t0, 0; @%p0 bra L_undo_exit;\n"
       << "  add.u64 %addr, %va, %vimm;\n"
       << "  and.b64 %t0, %addr, 7; setp.ne.u64 %p0, %t0, 0; @%p0 bra L_undo_exit;\n"
       << "  and.b64 %t0, %addr, 18446744073709547520; setp.ne.u64 %p0, %t0, %l0_w_vpg; @%p0 bra L_wtlb_miss;\n"
       << "L_st_go_5:\n"
       << "  add.u64 %gptr, %addr, %l0_w_delta;\n"
       << "  mul.wide.u32 %t1, %rs2, 8; add.u64 %t1, %cpu, %t1; ld.global.u64 %t0, [%t1 + 256];\n"
       << "  st.global.u64 [%gptr], %t0; bra L_seq_next;\n\n";

    // SC.W/D & AMO*.W/D
    ss << "L_AMO_RW:\n"
       << "  mov.u64 %addr, %va;\n"
       << "  shr.u32 %w0, %uw2, 5; setp.eq.u32 %p0, %w0, 2; selp.u64 %t1, 3, 7, %p0;\n"
       << "  and.b64 %t0, %addr, %t1; setp.ne.u64 %p0, %t0, 0; @%p0 bra L_undo_exit;\n"
       << "  and.b64 %t0, %addr, 18446744073709547520; setp.ne.u64 %p0, %t0, %l0_w_vpg; @%p0 bra L_wtlb_miss;\n"
       << "L_st_go_6:\n"
       << "  add.u64 %gptr, %addr, %l0_w_delta;\n"
       << "  and.b32 %w1, %uw2, 31; shr.u32 %w2, %uw2, 5;\n"
       << "  setp.eq.u32 %p0, %w1, 3; @%p0 bra L_amo_sc;\n"
       << "  membar.gl;\n"
       << "  setp.eq.u32 %p0, %w2, 2; @%p0 bra L_amo32;\n"
       // 64-bit AMOs
       << "  setp.eq.u32 %p0, %w1, 0;  @%p0 atom.global.add.u64  %vres, [%gptr], %vb; @%p0 bra L_amo_done;\n"
       << "  setp.eq.u32 %p0, %w1, 1;  @%p0 atom.global.exch.b64 %vres, [%gptr], %vb; @%p0 bra L_amo_done;\n"
       << "  setp.eq.u32 %p0, %w1, 4;  @%p0 atom.global.xor.b64  %vres, [%gptr], %vb; @%p0 bra L_amo_done;\n"
       << "  setp.eq.u32 %p0, %w1, 8;  @%p0 atom.global.or.b64   %vres, [%gptr], %vb; @%p0 bra L_amo_done;\n"
       << "  setp.eq.u32 %p0, %w1, 12; @%p0 atom.global.and.b64  %vres, [%gptr], %vb; @%p0 bra L_amo_done;\n"
       << "  setp.eq.u32 %p0, %w1, 16; @%p0 atom.global.min.s64  %vres, [%gptr], %vb; @%p0 bra L_amo_done;\n"
       << "  setp.eq.u32 %p0, %w1, 20; @%p0 atom.global.max.s64  %vres, [%gptr], %vb; @%p0 bra L_amo_done;\n"
       << "  setp.eq.u32 %p0, %w1, 24; @%p0 atom.global.min.u64  %vres, [%gptr], %vb; @%p0 bra L_amo_done;\n"
       << "  atom.global.max.u64 %vres, [%gptr], %vb; bra L_amo_done;\n"
       << "L_amo32:\n"
       << "  cvt.u32.u64 %w3, %vb;\n"
       << "  setp.eq.u32 %p0, %w1, 0;  @%p0 atom.global.add.u32  %w4, [%gptr], %w3; @%p0 bra L_amo32_d;\n"
       << "  setp.eq.u32 %p0, %w1, 1;  @%p0 atom.global.exch.b32 %w4, [%gptr], %w3; @%p0 bra L_amo32_d;\n"
       << "  setp.eq.u32 %p0, %w1, 4;  @%p0 atom.global.xor.b32  %w4, [%gptr], %w3; @%p0 bra L_amo32_d;\n"
       << "  setp.eq.u32 %p0, %w1, 8;  @%p0 atom.global.or.b32   %w4, [%gptr], %w3; @%p0 bra L_amo32_d;\n"
       << "  setp.eq.u32 %p0, %w1, 12; @%p0 atom.global.and.b32  %w4, [%gptr], %w3; @%p0 bra L_amo32_d;\n"
       << "  setp.eq.u32 %p0, %w1, 16; @%p0 atom.global.min.s32  %w4, [%gptr], %w3; @%p0 bra L_amo32_d;\n"
       << "  setp.eq.u32 %p0, %w1, 20; @%p0 atom.global.max.s32  %w4, [%gptr], %w3; @%p0 bra L_amo32_d;\n"
       << "  setp.eq.u32 %p0, %w1, 24; @%p0 atom.global.min.u32  %w4, [%gptr], %w3; @%p0 bra L_amo32_d;\n"
       << "  atom.global.max.u32 %w4, [%gptr], %w3;\n"
       << "L_amo32_d:\n"
       << "  cvt.s64.s32 %vres, %w4;\n"
       << "L_amo_done:\n"
       << "  membar.gl; bra L_wb_seq;\n"
       << "L_amo_sc:\n"
       << "  ld.global.u32 %w0, [%cpu + " << offsetof(CpuState, lr_size) << "];\n"
       << "  st.global.u32 [%cpu + " << offsetof(CpuState, lr_size) << "], 0;\n"
       << "  setp.eq.u32 %p1, %w2, 2; selp.u32 %w3, 4, 8, %p1;\n"
       << "  setp.ne.u32 %p0, %w0, %w3; @%p0 mov.u64 %vres, 1; @%p0 bra L_wb_seq;\n"
       << "  sub.u64 %t1, %gptr, %ram; add.u64 %t1, %t1, " << PHYS_RAM_BASE << ";\n"
       << "  ld.global.u64 %t2, [%cpu + " << offsetof(CpuState, lr_addr) << "];\n"
       << "  setp.ne.u64 %p0, %t1, %t2; @%p0 mov.u64 %vres, 1; @%p0 bra L_wb_seq;\n"
       << "  ld.global.u64 %t0, [%cpu + " << offsetof(CpuState, lr_val) << "];\n"
       << "  @%p1 bra L_sc32;\n"
       << "  atom.global.cas.b64 %t1, [%gptr], %t0, %vb; membar.gl;\n"
       << "  setp.eq.u64 %p0, %t1, %t0; selp.u64 %vres, 0, 1, %p0; bra L_wb_seq;\n"
       << "L_sc32:\n"
       << "  cvt.u32.u64 %w4, %t0; cvt.u32.u64 %w5, %vb;\n"
       << "  atom.global.cas.b32 %w6, [%gptr], %w4, %w5; membar.gl;\n"
       << "  setp.eq.u32 %p0, %w6, %w4; selp.u64 %vres, 0, 1, %p0; bra L_wb_seq;\n\n";

    // Inline FP32 / FP64 FMA (op = 0x43, 0x47, 0x4B, 0x4F)
    ss << "L_FP_FMA:\n"
       << "  and.b64 %t0, %sst, " << MSTATUS_FS_MASK << "; setp.eq.u64 %p0, %t0, 0; @%p0 bra L_undo_exit;\n"
       << "  bfe.u32 %w0, %uw3, 12, 3;\n" // rm
       << "  setp.ne.u32 %p0, %w0, 7; @%p0 bra L_fma_rmok;\n"
       << "  ld.global.u32 %w0, [%cpu + " << offsetof(CpuState, fcsr) << "]; bfe.u32 %w0, %w0, 5, 3;\n"
       << "L_fma_rmok:\n"
       << "  setp.ne.u32 %p0, %w0, 0; @%p0 bra L_undo_exit;\n" // Fast-path RNE (99.99% of FP)
       << "  bfe.u32 %w1, %uw3, 25, 2;\n" // fmt: 0=f32, 1=f64
       << "  bfe.u32 %w2, %uw3, 27, 5;\n" // rs3
       << "  mul.wide.u32 %t0, %rs1, 8; add.u64 %t0, %cpu, %t0; ld.global.u64 %t3, [%t0 + 256];\n"
       << "  mul.wide.u32 %t0, %rs2, 8; add.u64 %t0, %cpu, %t0; ld.global.u64 %t4, [%t0 + 256];\n"
       << "  mul.wide.u32 %t0, %w2,  8; add.u64 %t0, %cpu, %t0; ld.global.u64 %t5, [%t0 + 256];\n"
       << "  setp.eq.u32 %p0, %w1, 1; @%p0 bra L_fma_d;\n"
       // f32 unbox with NaN-boxing check
       << "  shr.u64 %t1, %t3, 32; cvt.u32.u64 %w3, %t3; setp.ne.u64 %p0, %t1, 4294967295; selp.u32 %w3, 2143289344, %w3, %p0; mov.b32 %fs0, %w3;\n"
       << "  shr.u64 %t1, %t4, 32; cvt.u32.u64 %w3, %t4; setp.ne.u64 %p0, %t1, 4294967295; selp.u32 %w3, 2143289344, %w3, %p0; mov.b32 %fs1, %w3;\n"
       << "  shr.u64 %t1, %t5, 32; cvt.u32.u64 %w3, %t5; setp.ne.u64 %p0, %t1, 4294967295; selp.u32 %w3, 2143289344, %w3, %p0; mov.b32 %fs2, %w3;\n"
       << "  setp.eq.u32 %p0, %uw2, 1; @%p0 neg.f32 %fs2, %fs2;\n"
       << "  setp.eq.u32 %p0, %uw2, 2; @%p0 neg.f32 %fs0, %fs0;\n"
       << "  setp.eq.u32 %p0, %uw2, 3; @%p0 neg.f32 %fs0, %fs0; @%p0 neg.f32 %fs2, %fs2;\n"
       << "  fma.rn.f32 %fs0, %fs0, %fs1, %fs2;\n"
       << "  testp.notanumber.f32 %p0, %fs0; mov.b32 %w0, %fs0; selp.u32 %w0, 2143289344, %w0, %p0;\n"
       << "  cvt.u64.u32 %t0, %w0; or.b64 %t0, %t0, 18446744069414584320; bra L_fp_wb;\n"
       << "L_fma_d:\n"
       << "  mov.b64 %fd0, %t3; mov.b64 %fd1, %t4; mov.b64 %fd2, %t5;\n"
       << "  setp.eq.u32 %p0, %uw2, 1; @%p0 neg.f64 %fd2, %fd2;\n"
       << "  setp.eq.u32 %p0, %uw2, 2; @%p0 neg.f64 %fd0, %fd0;\n"
       << "  setp.eq.u32 %p0, %uw2, 3; @%p0 neg.f64 %fd0, %fd0; @%p0 neg.f64 %fd2, %fd2;\n"
       << "  fma.rn.f64 %fd0, %fd0, %fd1, %fd2;\n"
       << "  testp.notanumber.f64 %p0, %fd0; mov.b64 %t0, %fd0; selp.u64 %t0, 9221120237041090560, %t0, %p0; bra L_fp_wb;\n\n";

    // Inline FP32 / FP64 OP-FP (op = 0x53)
    ss << "L_FP_OP:\n"
       << "  and.b64 %t0, %sst, " << MSTATUS_FS_MASK << "; setp.eq.u64 %p0, %t0, 0; @%p0 bra L_undo_exit;\n"
       << "  bfe.u32 %w0, %uw3, 12, 3;\n" // f3 / rm
       // Quick dispatch for FMV.W.X (0x78=120), FMV.D.X (0x79=121), FMV.X.W (0x70=112), FMV.X.D (0x71=113)
       << "  setp.eq.u32 %p0, %uw2, 120; @%p0 bra L_fp_mvwx;\n"
       << "  setp.eq.u32 %p0, %uw2, 121; @%p0 bra L_fp_mvdx;\n"
       << "  setp.eq.u32 %p0, %uw2, 112; @%p0 bra L_fp_mvxw;\n"
       << "  setp.eq.u32 %p0, %uw2, 113; @%p0 bra L_fp_mvxd;\n"
       // Load f[rs1], f[rs2]
       << "  mul.wide.u32 %t0, %rs1, 8; add.u64 %t0, %cpu, %t0; ld.global.u64 %t3, [%t0 + 256];\n"
       << "  mul.wide.u32 %t0, %rs2, 8; add.u64 %t0, %cpu, %t0; ld.global.u64 %t4, [%t0 + 256];\n"
       // FSGNJ.S (16) / FSGNJ.D (17)
       << "  setp.eq.u32 %p0, %uw2, 16; @%p0 bra L_fp_sgnjs;\n"
       << "  setp.eq.u32 %p0, %uw2, 17; @%p0 bra L_fp_sgnjd;\n"
       // FEQ/FLT/FLE.S (80) / D (81)
       << "  setp.eq.u32 %p0, %uw2, 80; @%p0 bra L_fp_cmps;\n"
       << "  setp.eq.u32 %p0, %uw2, 81; @%p0 bra L_fp_cmpd;\n"
       // FMIN/FMAX.S (20) / D (21)
       << "  setp.eq.u32 %p0, %uw2, 20; @%p0 bra L_fp_mms;\n"
       << "  setp.eq.u32 %p0, %uw2, 21; @%p0 bra L_fp_mmd;\n"
       // Resolve dynamic rm for remaining arithmetic/CVT ops
       << "  setp.ne.u32 %p0, %w0, 7; @%p0 bra L_fp_rmok;\n"
       << "  ld.global.u32 %w0, [%cpu + " << offsetof(CpuState, fcsr) << "]; bfe.u32 %w0, %w0, 5, 3;\n"
       << "L_fp_rmok:\n"
       // FCVT.W/WU/L/LU.S (96) / D (97) — support rm=0 (RNE) and rm=1 (RTZ)
       << "  setp.eq.u32 %p0, %uw2, 96; @%p0 bra L_fp_f2is;\n"
       << "  setp.eq.u32 %p0, %uw2, 97; @%p0 bra L_fp_f2id;\n"
       // Remaining ops require rm == 0 (RNE)
       << "  setp.ne.u32 %p0, %w0, 0; @%p0 bra L_undo_exit;\n"
       // FCVT.S/D.W/WU/L/LU (104/105), FCVT.S.D (32), FCVT.D.S (33)
       << "  setp.eq.u32 %p0, %uw2, 104; @%p0 bra L_fp_i2fs;\n"
       << "  setp.eq.u32 %p0, %uw2, 105; @%p0 bra L_fp_i2fd;\n"
       << "  setp.eq.u32 %p0, %uw2, 32;  @%p0 bra L_fp_d2s;\n"
       << "  setp.eq.u32 %p0, %uw2, 33;  @%p0 bra L_fp_s2d;\n"
       // FADD/FSUB/FMUL/FDIV/FSQRT .S (0,4,8,12,44) and .D (1,5,9,13,45)
       << "  and.b32 %w1, %uw2, 1; setp.ne.u32 %p0, %w1, 0; @%p0 bra L_fp_arith_d;\n"
       << "  shr.u64 %t1, %t3, 32; cvt.u32.u64 %w3, %t3; setp.ne.u64 %p0, %t1, 4294967295; selp.u32 %w3, 2143289344, %w3, %p0; mov.b32 %fs0, %w3;\n"
       << "  shr.u64 %t1, %t4, 32; cvt.u32.u64 %w3, %t4; setp.ne.u64 %p0, %t1, 4294967295; selp.u32 %w3, 2143289344, %w3, %p0; mov.b32 %fs1, %w3;\n"
       << "  setp.eq.u32 %p0, %uw2, 0;  @%p0 add.rn.f32  %fs0, %fs0, %fs1; @%p0 bra L_fp_box_s;\n"
       << "  setp.eq.u32 %p0, %uw2, 4;  @%p0 sub.rn.f32  %fs0, %fs0, %fs1; @%p0 bra L_fp_box_s;\n"
       << "  setp.eq.u32 %p0, %uw2, 8;  @%p0 mul.rn.f32  %fs0, %fs0, %fs1; @%p0 bra L_fp_box_s;\n"
       << "  setp.eq.u32 %p0, %uw2, 12; @%p0 div.rn.f32  %fs0, %fs0, %fs1; @%p0 bra L_fp_box_s;\n"
       << "  setp.eq.u32 %p0, %uw2, 44; @%p0 sqrt.rn.f32 %fs0, %fs0;       @%p0 bra L_fp_box_s;\n"
       << "  bra L_undo_exit;\n"
       << "L_fp_box_s:\n"
       << "  testp.notanumber.f32 %p0, %fs0; mov.b32 %w0, %fs0; selp.u32 %w0, 2143289344, %w0, %p0;\n"
       << "  cvt.u64.u32 %t0, %w0; or.b64 %t0, %t0, 18446744069414584320; bra L_fp_wb;\n"
       << "L_fp_arith_d:\n"
       << "  mov.b64 %fd0, %t3; mov.b64 %fd1, %t4;\n"
       << "  setp.eq.u32 %p0, %uw2, 1;  @%p0 add.rn.f64  %fd0, %fd0, %fd1; @%p0 bra L_fp_box_d;\n"
       << "  setp.eq.u32 %p0, %uw2, 5;  @%p0 sub.rn.f64  %fd0, %fd0, %fd1; @%p0 bra L_fp_box_d;\n"
       << "  setp.eq.u32 %p0, %uw2, 9;  @%p0 mul.rn.f64  %fd0, %fd0, %fd1; @%p0 bra L_fp_box_d;\n"
       << "  setp.eq.u32 %p0, %uw2, 13; @%p0 div.rn.f64  %fd0, %fd0, %fd1; @%p0 bra L_fp_box_d;\n"
       << "  setp.eq.u32 %p0, %uw2, 45; @%p0 sqrt.rn.f64 %fd0, %fd0;       @%p0 bra L_fp_box_d;\n"
       << "  bra L_undo_exit;\n"
       << "L_fp_box_d:\n"
       << "  testp.notanumber.f64 %p0, %fd0; mov.b64 %t0, %fd0; selp.u64 %t0, 9221120237041090560, %t0, %p0; bra L_fp_wb;\n"
       << "L_fp_mvwx:\n"
       << "  setp.ne.u32 %p0, %w0, 0; @%p0 bra L_undo_exit;\n"
       << "  cvt.u32.u64 %w1, %va; cvt.u64.u32 %t0, %w1; or.b64 %t0, %t0, 18446744069414584320; bra L_fp_wb;\n"
       << "L_fp_mvdx:\n"
       << "  setp.ne.u32 %p0, %w0, 0; @%p0 bra L_undo_exit;\n"
       << "  mov.u64 %t0, %va; bra L_fp_wb;\n"
       << "L_fp_mvxw:\n"
       << "  setp.ne.u32 %p0, %w0, 0; @%p0 bra L_undo_exit;\n"
       << "  mul.wide.u32 %t0, %rs1, 8; add.u64 %t0, %cpu, %t0; ld.global.s32 %vres, [%t0 + 256]; bra L_wb_seq;\n"
       << "L_fp_mvxd:\n"
       << "  setp.ne.u32 %p0, %w0, 0; @%p0 bra L_undo_exit;\n"
       << "  mul.wide.u32 %t0, %rs1, 8; add.u64 %t0, %cpu, %t0; ld.global.u64 %vres, [%t0 + 256]; bra L_wb_seq;\n"
       << "L_fp_sgnjs:\n"
       << "  setp.gt.u32 %p0, %w0, 2; @%p0 bra L_undo_exit;\n"
       << "  shr.u64 %t1, %t3, 32; cvt.u32.u64 %w2, %t3; setp.ne.u64 %p0, %t1, 4294967295; selp.u32 %w2, 2143289344, %w2, %p0;\n"
       << "  shr.u64 %t1, %t4, 32; cvt.u32.u64 %w3, %t4; setp.ne.u64 %p0, %t1, 4294967295; selp.u32 %w3, 2143289344, %w3, %p0;\n"
       << "  and.b32 %w4, %w2, 2147483647; and.b32 %w5, %w3, 2147483648;\n"
       << "  setp.eq.u32 %p0, %w0, 0; @%p0 or.b32 %w2, %w4, %w5;\n"
       << "  setp.eq.u32 %p0, %w0, 1; @%p0 xor.b32 %w5, %w5, 2147483648; @%p0 or.b32 %w2, %w4, %w5;\n"
       << "  setp.eq.u32 %p0, %w0, 2; @%p0 xor.b32 %w2, %w2, %w5;\n"
       << "  cvt.u64.u32 %t0, %w2; or.b64 %t0, %t0, 18446744069414584320; bra L_fp_wb;\n"
       << "L_fp_sgnjd:\n"
       << "  setp.gt.u32 %p0, %w0, 2; @%p0 bra L_undo_exit;\n"
       << "  and.b64 %t0, %t3, 9223372036854775807; and.b64 %t1, %t4, 9223372036854775808;\n"
       << "  setp.eq.u32 %p0, %w0, 0; @%p0 or.b64 %t0, %t0, %t1;\n"
       << "  setp.eq.u32 %p0, %w0, 1; @%p0 xor.b64 %t1, %t1, 9223372036854775808; @%p0 or.b64 %t0, %t0, %t1;\n"
       << "  setp.eq.u32 %p0, %w0, 2; @%p0 xor.b64 %t0, %t3, %t1;\n"
       << "  bra L_fp_wb;\n"
       << "L_fp_cmps:\n"
       << "  setp.gt.u32 %p0, %w0, 2; @%p0 bra L_undo_exit;\n"
       << "  shr.u64 %t1, %t3, 32; cvt.u32.u64 %w2, %t3; setp.ne.u64 %p0, %t1, 4294967295; selp.u32 %w2, 2143289344, %w2, %p0; mov.b32 %fs0, %w2;\n"
       << "  shr.u64 %t1, %t4, 32; cvt.u32.u64 %w3, %t4; setp.ne.u64 %p0, %t1, 4294967295; selp.u32 %w3, 2143289344, %w3, %p0; mov.b32 %fs1, %w3;\n"
       << "  setp.eq.f32 %p1, %fs0, %fs1; setp.lt.f32 %p2, %fs0, %fs1; setp.le.f32 %p3, %fs0, %fs1;\n"
       << "  setp.eq.u32 %p4, %w0, 2; setp.eq.u32 %p5, %w0, 1;\n"
       << "  selp.u64 %t0, 1, 0, %p1; selp.u64 %t1, 1, 0, %p2; selp.u64 %t2, 1, 0, %p3;\n"
       << "  selp.u64 %vres, %t1, %t2, %p5; selp.u64 %vres, %t0, %vres, %p4; bra L_wb_seq;\n"
       << "L_fp_cmpd:\n"
       << "  setp.gt.u32 %p0, %w0, 2; @%p0 bra L_undo_exit;\n"
       << "  mov.b64 %fd0, %t3; mov.b64 %fd1, %t4;\n"
       << "  setp.eq.f64 %p1, %fd0, %fd1; setp.lt.f64 %p2, %fd0, %fd1; setp.le.f64 %p3, %fd0, %fd1;\n"
       << "  setp.eq.u32 %p4, %w0, 2; setp.eq.u32 %p5, %w0, 1;\n"
       << "  selp.u64 %t0, 1, 0, %p1; selp.u64 %t1, 1, 0, %p2; selp.u64 %t2, 1, 0, %p3;\n"
       << "  selp.u64 %vres, %t1, %t2, %p5; selp.u64 %vres, %t0, %vres, %p4; bra L_wb_seq;\n"
       << "L_fp_mms:\n"
       << "  setp.gt.u32 %p0, %w0, 1; @%p0 bra L_undo_exit;\n"
       << "  shr.u64 %t1, %t3, 32; cvt.u32.u64 %w2, %t3; setp.ne.u64 %p0, %t1, 4294967295; selp.u32 %w2, 2143289344, %w2, %p0; mov.b32 %fs0, %w2;\n"
       << "  shr.u64 %t1, %t4, 32; cvt.u32.u64 %w3, %t4; setp.ne.u64 %p0, %t1, 4294967295; selp.u32 %w3, 2143289344, %w3, %p0; mov.b32 %fs1, %w3;\n"
       << "  setp.eq.u32 %p4, %w0, 0;\n"
       << "  min.NaN.f32 %fs2, %fs0, %fs1; max.NaN.f32 %fs3, %fs0, %fs1; selp.f32 %fs2, %fs2, %fs3, %p4;\n"
       << "  testp.notanumber.f32 %p0, %fs0; testp.notanumber.f32 %p1, %fs1;\n"
       << "  selp.f32 %fs2, %fs1, %fs2, %p0; selp.f32 %fs2, %fs0, %fs2, %p1;\n"
       << "  and.pred %p2, %p0, %p1; mov.b32 %w1, %fs2; selp.u32 %w1, 2143289344, %w1, %p2;\n"
       << "  cvt.u64.u32 %t0, %w1; or.b64 %t0, %t0, 18446744069414584320; bra L_fp_wb;\n"
       << "L_fp_mmd:\n"
       << "  setp.gt.u32 %p0, %w0, 1; @%p0 bra L_undo_exit;\n"
       << "  mov.b64 %fd0, %t3; mov.b64 %fd1, %t4; setp.eq.u32 %p4, %w0, 0;\n"
       << "  min.f64 %fd2, %fd0, %fd1; max.f64 %fd3, %fd0, %fd1; selp.f64 %fd2, %fd2, %fd3, %p4;\n"
       << "  testp.notanumber.f64 %p0, %fd0; testp.notanumber.f64 %p1, %fd1;\n"
       << "  selp.f64 %fd2, %fd1, %fd2, %p0; selp.f64 %fd2, %fd0, %fd2, %p1;\n"
       << "  and.pred %p2, %p0, %p1; mov.b64 %t0, %fd2; selp.u64 %t0, 9221120237041090560, %t0, %p2; bra L_fp_wb;\n"
       << "L_fp_d2s:\n"
       << "  mov.b64 %fd0, %t3; cvt.rn.f32.f64 %fs0, %fd0; bra L_fp_box_s;\n"
       << "L_fp_s2d:\n"
       << "  shr.u64 %t1, %t3, 32; cvt.u32.u64 %w2, %t3; setp.ne.u64 %p0, %t1, 4294967295; selp.u32 %w2, 2143289344, %w2, %p0; mov.b32 %fs0, %w2;\n"
       << "  cvt.f64.f32 %fd0, %fs0; bra L_fp_box_d;\n"
       << "L_fp_i2fs:\n"
       << "  setp.gt.u32 %p0, %rs2, 3; @%p0 bra L_undo_exit;\n"
       << "  cvt.u32.u64 %w2, %va;\n"
       << "  setp.eq.u32 %p0, %rs2, 0; @%p0 cvt.rn.f32.s32 %fs0, %w2; @%p0 bra L_fp_box_s;\n"
       << "  setp.eq.u32 %p0, %rs2, 1; @%p0 cvt.rn.f32.u32 %fs0, %w2; @%p0 bra L_fp_box_s;\n"
       << "  setp.eq.u32 %p0, %rs2, 2; @%p0 cvt.rn.f32.s64 %fs0, %va; @%p0 bra L_fp_box_s;\n"
       << "  cvt.rn.f32.u64 %fs0, %va; bra L_fp_box_s;\n"
       << "L_fp_i2fd:\n"
       << "  setp.gt.u32 %p0, %rs2, 3; @%p0 bra L_undo_exit;\n"
       << "  cvt.u32.u64 %w2, %va;\n"
       << "  setp.eq.u32 %p0, %rs2, 0; @%p0 cvt.rn.f64.s32 %fd0, %w2; @%p0 bra L_fp_box_d;\n"
       << "  setp.eq.u32 %p0, %rs2, 1; @%p0 cvt.rn.f64.u32 %fd0, %w2; @%p0 bra L_fp_box_d;\n"
       << "  setp.eq.u32 %p0, %rs2, 2; @%p0 cvt.rn.f64.s64 %fd0, %va; @%p0 bra L_fp_box_d;\n"
       << "  cvt.rn.f64.u64 %fd0, %va; bra L_fp_box_d;\n"
       << "L_fp_f2is:\n"
       << "  setp.gt.u32 %p0, %w0, 1; setp.gt.or.u32 %p0, %rs2, 3, %p0; @%p0 bra L_undo_exit;\n"
       << "  shr.u64 %t1, %t3, 32; cvt.u32.u64 %w2, %t3; setp.ne.u64 %p0, %t1, 4294967295; selp.u32 %w2, 2143289344, %w2, %p0; mov.b32 %fs0, %w2;\n"
       << "  testp.notanumber.f32 %p1, %fs0; setp.eq.u32 %p2, %w0, 1;\n"
       << "  setp.eq.u32 %p0, %rs2, 0; @!%p0 bra L_f2is_1;\n"
       << "  cvt.rni.s32.f32 %w3, %fs0; cvt.rzi.s32.f32 %w4, %fs0; selp.u32 %w3, %w4, %w3, %p2; selp.u32 %w3, 2147483647, %w3, %p1; cvt.s64.s32 %vres, %w3; bra L_wb_seq;\n"
       << "L_f2is_1:\n"
       << "  setp.eq.u32 %p0, %rs2, 1; @!%p0 bra L_f2is_2;\n"
       << "  cvt.rni.u32.f32 %w3, %fs0; cvt.rzi.u32.f32 %w4, %fs0; selp.u32 %w3, %w4, %w3, %p2; selp.u32 %w3, 4294967295, %w3, %p1; cvt.s64.s32 %vres, %w3; bra L_wb_seq;\n"
       << "L_f2is_2:\n"
       << "  setp.eq.u32 %p0, %rs2, 2; @!%p0 bra L_f2is_3;\n"
       << "  cvt.rni.s64.f32 %t0, %fs0; cvt.rzi.s64.f32 %t1, %fs0; selp.u64 %t0, %t1, %t0, %p2; selp.u64 %vres, 9223372036854775807, %t0, %p1; bra L_wb_seq;\n"
       << "L_f2is_3:\n"
       << "  cvt.rni.u64.f32 %t0, %fs0; cvt.rzi.u64.f32 %t1, %fs0; selp.u64 %t0, %t1, %t0, %p2; selp.u64 %vres, 18446744073709551615, %t0, %p1; bra L_wb_seq;\n"
       << "L_fp_f2id:\n"
       << "  setp.gt.u32 %p0, %w0, 1; setp.gt.or.u32 %p0, %rs2, 3, %p0; @%p0 bra L_undo_exit;\n"
       << "  mov.b64 %fd0, %t3; testp.notanumber.f64 %p1, %fd0; setp.eq.u32 %p2, %w0, 1;\n"
       << "  setp.eq.u32 %p0, %rs2, 0; @!%p0 bra L_f2id_1;\n"
       << "  cvt.rni.s32.f64 %w3, %fd0; cvt.rzi.s32.f64 %w4, %fd0; selp.u32 %w3, %w4, %w3, %p2; selp.u32 %w3, 2147483647, %w3, %p1; cvt.s64.s32 %vres, %w3; bra L_wb_seq;\n"
       << "L_f2id_1:\n"
       << "  setp.eq.u32 %p0, %rs2, 1; @!%p0 bra L_f2id_2;\n"
       << "  cvt.rni.u32.f64 %w3, %fd0; cvt.rzi.u32.f64 %w4, %fd0; selp.u32 %w3, %w4, %w3, %p2; selp.u32 %w3, 4294967295, %w3, %p1; cvt.s64.s32 %vres, %w3; bra L_wb_seq;\n"
       << "L_f2id_2:\n"
       << "  setp.eq.u32 %p0, %rs2, 2; @!%p0 bra L_f2id_3;\n"
       << "  cvt.rni.s64.f64 %t0, %fd0; cvt.rzi.s64.f64 %t1, %fd0; selp.u64 %t0, %t1, %t0, %p2; selp.u64 %vres, 9223372036854775807, %t0, %p1; bra L_wb_seq;\n"
       << "L_f2id_3:\n"
       << "  cvt.rni.u64.f64 %t0, %fd0; cvt.rzi.u64.f64 %t1, %fd0; selp.u64 %t0, %t1, %t0, %p2; selp.u64 %vres, 18446744073709551615, %t0, %p1; bra L_wb_seq;\n\n";

    // L1 Read & Write TLB miss + SMC check
    ss << "L_rtlb_miss:\n"
       << "  shr.u64 %t1, %addr, 12; and.b64 %t2, %t1, 1099511627775; or.b64 %t2, %t2, %tlb_hi;\n"
       << "  and.b64 %t3, %t1, " << SW_TLB_MASK << "; shl.b64 %t3, %t3, 3; add.u64 %t3, %tlb, %t3;\n"
       << "  ld.global.u64 %t4, [%t3 + " << offsetof(CpuTlb, rtag) << "];\n"
       << "  setp.eq.u64 %p0, %t4, %t2; @%p0 bra L_rtlb_l1hit;\n"
       << "  and.b64 %t5, %tlb_hi, " << (1ULL << 60) << "; setp.ne.u64 %p0, %t5, 0; @%p0 mov.u32 %w_acc, 1; @%p0 bra L_sv39_walk;\n"
       << "  setp.lt.u64 %p0, %addr, " << PHYS_RAM_BASE << "; @%p0 bra L_undo_exit;\n"
       << "  sub.u64 %t4, %addr, " << PHYS_RAM_BASE << "; setp.ge.u64 %p0, %t4, %rsz; @%p0 bra L_undo_exit;\n"
       << "  and.b64 %t4, %t4, 18446744073709547520;\n"
       << "  st.global.u64 [%t3 + " << offsetof(CpuTlb, rtag) << "], %t2;\n"
       << "  st.global.u64 [%t3 + " << offsetof(CpuTlb, rpa)  << "], %t4; bra L_rtlb_set;\n"
       << "L_rtlb_l1hit:\n"
       << "  ld.global.u64 %t4, [%t3 + " << offsetof(CpuTlb, rpa) << "];\n"
       << "L_rtlb_set:\n"
       << "  and.b64 %t0, %addr, 18446744073709547520;\n"
       << "  mov.u64 %l0_r_vpg, %t0; add.u64 %t5, %ram, %t4; sub.u64 %l0_r_delta, %t5, %t0;\n"
       << "  sub.u32 %w0, %uid, " << (uint32_t)FU_LB << ";\n"
       << "L_ld_ret: .branchtargets L_ld_go_0, L_ld_go_1, L_ld_go_2, L_ld_go_3, L_ld_go_4, L_ld_go_5, L_ld_go_6, L_ld_go_7, L_ld_go_8, L_ld_go_9;\n"
       << "  brx.idx %w0, L_ld_ret;\n\n";

    ss << "L_wtlb_miss:\n"
       << "  shr.u64 %t1, %addr, 12; and.b64 %t2, %t1, 1099511627775; or.b64 %t2, %t2, %tlb_hi;\n"
       << "  and.b64 %t3, %t1, " << SW_TLB_MASK << "; shl.b64 %t3, %t3, 3; add.u64 %t3, %tlb, %t3;\n"
       << "  ld.global.u64 %t4, [%t3 + " << offsetof(CpuTlb, wtag) << "];\n"
       << "  setp.eq.u64 %p0, %t4, %t2; @%p0 bra L_wtlb_l1hit;\n"
       << "  and.b64 %t5, %tlb_hi, " << (1ULL << 60) << "; setp.ne.u64 %p0, %t5, 0; @%p0 mov.u32 %w_acc, 2; @%p0 bra L_sv39_walk;\n"
       << "  setp.lt.u64 %p0, %addr, " << PHYS_RAM_BASE << "; @%p0 bra L_undo_exit;\n"
       << "  sub.u64 %t4, %addr, " << PHYS_RAM_BASE << "; setp.ge.u64 %p0, %t4, %rsz; @%p0 bra L_undo_exit;\n"
       << "  and.b64 %t4, %t4, 18446744073709547520; bra L_wtlb_smc;\n"
       << "L_wtlb_l1hit:\n"
       << "  ld.global.u64 %t4, [%t3 + " << offsetof(CpuTlb, wpa) << "];\n"
       << "L_wtlb_smc:\n"
       // Framebuffer TLB hits store (fb - ram + fb_off) in wpa (outside [0, ram_size)):
       // NEVER index jit_page_bitmap with an FB delta!
       << "  setp.ge.u64 %p0, %t4, %rsz;\n"
       << "  @%p0 st.global.u32 [%vm + " << offsetof(VmState, fb_dirty_gpu) << "], 1;\n"
       << "  @%p0 bra L_wtlb_set;\n"
       << "  ld.global.u64 %t5, [%vm + " << offsetof(VmState, jit_page_bitmap) << "];\n"
       << "  setp.eq.u64 %p0, %t5, 0; @%p0 bra L_wtlb_set;\n"
       << "  shr.u64 %t6, %t4, 12; shr.u64 %t7, %t6, 5; shl.b64 %t7, %t7, 2; add.u64 %t7, %t5, %t7;\n"
       << "  ld.global.u32 %w1, [%t7]; cvt.u32.u64 %w2, %t6; and.b32 %w2, %w2, 31;\n"
       << "  shr.u32 %w1, %w1, %w2; and.b32 %w1, %w1, 1; setp.ne.u32 %p0, %w1, 0;\n"
       << "  @%p0 st.global.u64 [%t3 + " << offsetof(CpuTlb, wtag) << "], %rz;\n"
       << "  @%p0 bra L_undo_exit;\n"
       << "L_wtlb_set:\n"
       << "  st.global.u64 [%t3 + " << offsetof(CpuTlb, wtag) << "], %t2;\n"
       << "  st.global.u64 [%t3 + " << offsetof(CpuTlb, wpa)  << "], %t4;\n"
       << "  and.b64 %t0, %addr, 18446744073709547520;\n"
       << "  mov.u64 %l0_w_vpg, %t0; add.u64 %t5, %ram, %t4; sub.u64 %l0_w_delta, %t5, %t0;\n"
       << "  sub.u32 %w0, %uid, " << (uint32_t)FU_SB << ";\n"
       << "L_st_ret: .branchtargets L_st_go_0, L_st_go_1, L_st_go_2, L_st_go_3, L_st_go_4, L_st_go_5, L_st_go_6;\n"
       << "  brx.idx %w0, L_st_ret;\n\n";

    // Inline Sv39 / Sv48 page-table walker
    ss << "L_sv39_walk:\n"
       << "  mov.u64 %t6, %satp_root;\n"
       << "  setp.eq.u32 %p0, %w_mode, 9; @%p0 bra L_sv48_l3;\n"
       << "  shl.b64 %t0, %addr, 25; shr.s64 %t0, %t0, 25; setp.ne.u64 %p0, %t0, %addr; @%p0 bra L_wk_fail;\n"
       << "  bra L_sv_l2;\n"
       << "L_sv48_l3:\n"
       << "  shl.b64 %t0, %addr, 16; shr.s64 %t0, %t0, 16; setp.ne.u64 %p0, %t0, %addr; @%p0 bra L_wk_fail;\n"
       << "  shr.u64 %t0, %addr, 39; and.b64 %t0, %t0, 511; shl.b64 %t0, %t0, 3;\n"
       << "  add.u64 %t1, %t6, %t0; setp.lt.u64 %p0, %t1, " << PHYS_RAM_BASE << "; @%p0 bra L_wk_fail;\n"
       << "  sub.u64 %t2, %t1, " << PHYS_RAM_BASE << "; setp.ge.u64 %p0, %t2, %rsz; @%p0 bra L_wk_fail;\n"
       << "  add.u64 %t2, %ram, %t2; ld.global.u64 %t7, [%t2];\n"
       << "  and.b64 %t0, %t7, 1; setp.eq.u64 %p0, %t0, 0; @%p0 bra L_wk_fail;\n"
       << "  and.b64 %t0, %t7, 14; setp.ne.u64 %p0, %t0, 0; @%p0 bra L_wk_fail;\n"
       << "  shr.u64 %t6, %t7, 10; and.b64 %t6, %t6, 17592186044415; shl.b64 %t6, %t6, 12;\n"
       << "L_sv_l2:\n"
       << "  shr.u64 %t0, %addr, 30; and.b64 %t0, %t0, 511; shl.b64 %t0, %t0, 3;\n"
       << "  add.u64 %t1, %t6, %t0; setp.lt.u64 %p0, %t1, " << PHYS_RAM_BASE << "; @%p0 bra L_wk_fail;\n"
       << "  sub.u64 %t2, %t1, " << PHYS_RAM_BASE << "; setp.ge.u64 %p0, %t2, %rsz; @%p0 bra L_wk_fail;\n"
       << "  add.u64 %t2, %ram, %t2; ld.global.u64 %t7, [%t2];\n"
       << "  and.b64 %t0, %t7, 1; setp.eq.u64 %p0, %t0, 0; @%p0 bra L_wk_fail;\n"
       << "  and.b64 %t0, %t7, 14; setp.ne.u64 %p0, %t0, 0; @%p0 bra L_wk_lf2;\n"
       << "  shr.u64 %t6, %t7, 10; and.b64 %t6, %t6, 17592186044415; shl.b64 %t6, %t6, 12;\n"
       << "  shr.u64 %t0, %addr, 21; and.b64 %t0, %t0, 511; shl.b64 %t0, %t0, 3;\n"
       << "  add.u64 %t1, %t6, %t0; sub.u64 %t2, %t1, " << PHYS_RAM_BASE << "; setp.ge.u64 %p0, %t2, %rsz; @%p0 bra L_wk_fail;\n"
       << "  add.u64 %t2, %ram, %t2; ld.global.u64 %t7, [%t2];\n"
       << "  and.b64 %t0, %t7, 1; setp.eq.u64 %p0, %t0, 0; @%p0 bra L_wk_fail;\n"
       << "  and.b64 %t0, %t7, 14; setp.ne.u64 %p0, %t0, 0; @%p0 bra L_wk_lf1;\n"
       << "  shr.u64 %t6, %t7, 10; and.b64 %t6, %t6, 17592186044415; shl.b64 %t6, %t6, 12;\n"
       << "  shr.u64 %t0, %addr, 12; and.b64 %t0, %t0, 511; shl.b64 %t0, %t0, 3;\n"
       << "  add.u64 %t1, %t6, %t0; sub.u64 %t2, %t1, " << PHYS_RAM_BASE << "; setp.ge.u64 %p0, %t2, %rsz; @%p0 bra L_wk_fail;\n"
       << "  add.u64 %t2, %ram, %t2; ld.global.u64 %t7, [%t2];\n"
       << "  and.b64 %t0, %t7, 1; setp.eq.u64 %p0, %t0, 0; @%p0 bra L_wk_fail;\n"
       << "  and.b64 %t0, %t7, 14; setp.eq.u64 %p0, %t0, 0; @%p0 bra L_wk_fail;\n"
       << "  shr.u64 %t4, %t7, 10; and.b64 %t4, %t4, 17592186044415; shl.b64 %t4, %t4, 12; bra L_wk_perm;\n"
       << "L_wk_lf2:\n"
       << "  shr.u64 %t1, %t7, 10; and.b64 %t1, %t1, 17592186044415; and.b64 %t2, %t1, 262143; setp.ne.u64 %p0, %t2, 0; @%p0 bra L_wk_fail;\n"
       << "  shl.b64 %t4, %t1, 12; and.b64 %t2, %addr, 1073737728; or.b64 %t4, %t4, %t2; bra L_wk_perm;\n"
       << "L_wk_lf1:\n"
       << "  shr.u64 %t1, %t7, 10; and.b64 %t1, %t1, 17592186044415; and.b64 %t2, %t1, 511; setp.ne.u64 %p0, %t2, 0; @%p0 bra L_wk_fail;\n"
       << "  shl.b64 %t4, %t1, 12; and.b64 %t2, %addr, 2093056; or.b64 %t4, %t4, %t2;\n"
       << "L_wk_perm:\n"
       << "  and.b64 %t0, %t7, 64; setp.eq.u64 %p0, %t0, 0; @%p0 bra L_wk_fail;\n"
       << "  and.b64 %t0, %t7, 16; setp.eq.u32 %p0, %priv, 0; setp.eq.and.u64 %p0, %t0, 0, %p0; @%p0 bra L_wk_fail;\n"
       << "  setp.eq.u32 %p0, %priv, 1; setp.ne.and.u64 %p0, %t0, 0, %p0; @%p0 bra L_wk_chk_sum;\n"
       << "  bra L_wk_acc;\n"
       << "L_wk_chk_sum:\n"
       << "  setp.eq.u32 %p0, %w_acc, 0; @%p0 bra L_wk_fail;\n"
       << "  and.b64 %t0, %sst, " << MSTATUS_SUM << "; setp.eq.u64 %p0, %t0, 0; @%p0 bra L_wk_fail;\n"
       << "L_wk_acc:\n"
       << "  setp.eq.u32 %p0, %w_acc, 2; @%p0 bra L_wk_w;\n"
       << "  setp.eq.u32 %p0, %w_acc, 0; @%p0 bra L_wk_x;\n"
       << "  and.b64 %t1, %sst, " << MSTATUS_MXR << "; setp.ne.u64 %p0, %t1, 0; selp.u64 %t1, 10, 2, %p0;\n"
       << "  and.b64 %t0, %t7, %t1; setp.eq.u64 %p0, %t0, 0; @%p0 bra L_wk_fail; bra L_wk_ram;\n"
       << "L_wk_x: and.b64 %t0, %t7, 8; setp.eq.u64 %p0, %t0, 0; @%p0 bra L_wk_fail; bra L_wk_ram;\n"
       << "L_wk_w: and.b64 %t0, %t7, 132; setp.ne.u64 %p0, %t0, 132; @%p0 bra L_wk_fail;\n"
       << "L_wk_ram:\n"
       << "  setp.lt.u64 %p0, %t4, " << PHYS_RAM_BASE << "; @%p0 bra L_wk_fail;\n"
       << "  sub.u64 %t4, %t4, " << PHYS_RAM_BASE << "; setp.ge.u64 %p0, %t4, %rsz; @%p0 bra L_wk_fail;\n"
       << "  shr.u64 %t1, %addr, 12; and.b64 %t2, %t1, 1099511627775; or.b64 %t2, %t2, %tlb_hi;\n"
       << "  and.b64 %t3, %t1, " << SW_TLB_MASK << "; shl.b64 %t3, %t3, 3; add.u64 %t3, %tlb, %t3;\n"
       << "  setp.eq.u32 %p0, %w_acc, 0; @%p0 bra L_wk_sti;\n"
       << "  setp.eq.u32 %p0, %w_acc, 1; @%p0 bra L_wk_str;\n"
       << "  bra L_wtlb_smc;\n"
       << "L_wk_str:\n"
       << "  st.global.u64 [%t3 + " << offsetof(CpuTlb, rtag) << "], %t2; st.global.u64 [%t3 + " << offsetof(CpuTlb, rpa) << "], %t4; bra L_rtlb_set;\n"
       << "L_wk_sti:\n"
       << "  st.global.u64 [%t3 + " << offsetof(CpuTlb, itag) << "], %t2; st.global.u64 [%t3 + " << offsetof(CpuTlb, ipa) << "], %t4;\n"
       << "  and.b64 %i_vpg, %pc, 18446744073709547520; mov.u64 %i_rpage, %t4;\n"
       << "  shr.u64 %t1, %i_rpage, %uop_tsh; cvt.u32.u64 %w0, %t1; and.b32 %w0, %w0, 2097151; or.b32 %exp_tag, %gen_hi, %w0;\n"
       << "  bra L_same_ipg;\n"
       << "L_wk_fail:\n"
       << "  setp.eq.u32 %p0, %w_acc, 0; @%p0 bra L_slow_exit;\n"
       << "  bra L_undo_exit;\n\n";

    // ========================================================================
    // Zero-Stack Inline On-Miss RVC (16-bit) + RV64GC (32-bit) Decoder!
    // Populates `uop_cache` directly on miss — ZERO kernel exits on cold pages!
    // ========================================================================
    ss << "L_uop_miss:\n"
       << "  add.u64 %t0, %ram, %i_roff;\n"
       << "  ld.global.u16 %w0, [%t0];\n"
       << "  and.b32 %w1, %w0, 3;\n"
       << "  setp.ne.u32 %p0, %w1, 3; @%p0 bra L_rvc_exp;\n"
       << "  and.b64 %t1, %i_roff, 4095; setp.gt.u64 %p0, %t1, 4092;\n"
       << "  @!%p0 bra L_fetch_hi;\n"
       << "  setp.ne.u32 %p1, %w_mode, 0; @%p1 bra L_slow_exit;\n"
       << "  add.u64 %t2, %i_roff, 4; setp.gt.u64 %p1, %t2, %rsz; @%p1 bra L_slow_exit;\n"
       << "L_fetch_hi:\n"
       << "  ld.global.u16 %w2, [%t0 + 2]; shl.b32 %w2, %w2, 16; or.b32 %w7, %w0, %w2;\n"
       << "  mov.u32 %ilen, 4; bra L_dec32;\n"
       << "L_rvc_exp:\n"
       << "  mov.u32 %ilen, 2; mov.u32 %w7, 0;\n"
       << "  bfe.u32 %w2, %w0, 13, 3;\n" // f3
       << "  setp.eq.u32 %p0, %w1, 1; @%p0 bra L_rvc_q1;\n"
       << "  setp.eq.u32 %p0, %w1, 2; @%p0 bra L_rvc_q2;\n"
       // ---- RVC Quadrant 0 ----
       << "  bfe.u32 %w3, %w0, 2, 3; add.u32 %w3, %w3, 8;\n" // rdp
       << "  bfe.u32 %w4, %w0, 7, 3; add.u32 %w4, %w4, 8;\n" // rs1p
       << "  setp.ne.u32 %p0, %w2, 0; @%p0 bra L_q0_n0;\n"
       << "  bfe.u32 %w5, %w0, 6, 1; shl.b32 %w5, %w5, 2;\n"
       << "  bfe.u32 %w6, %w0, 5, 1; shl.b32 %w6, %w6, 3; or.b32 %w5, %w5, %w6;\n"
       << "  bfe.u32 %w6, %w0, 11, 2; shl.b32 %w6, %w6, 4; or.b32 %w5, %w5, %w6;\n"
       << "  bfe.u32 %w6, %w0, 7, 4; shl.b32 %w6, %w6, 6; or.b32 %w5, %w5, %w6;\n"
       << "  setp.eq.u32 %p0, %w5, 0; @%p0 bra L_dec32;\n"
       << "  shl.b32 %w5, %w5, 20; shl.b32 %w3, %w3, 7; or.b32 %w7, %w5, %w3; or.b32 %w7, %w7, 65555; bra L_dec32;\n" // enc_i(0x13,rdp,0,2,nz)
       << "L_q0_n0:\n"
       << "  setp.eq.u32 %p0, %w2, 4; @%p0 bra L_dec32;\n"
       << "  setp.eq.u32 %p0, %w2, 2; setp.eq.or.u32 %p0, %w2, 6, %p0; @%p0 bra L_q0_w;\n"
       // f3 in {1(FLD), 3(LD), 5(FSD), 7(SD)}: uimm = ((c>>10)&7)<<3 | ((c>>5)&3)<<6
       << "  bfe.u32 %w5, %w0, 10, 3; shl.b32 %w5, %w5, 3;\n"
       << "  bfe.u32 %w6, %w0, 5, 2; shl.b32 %w6, %w6, 6; or.b32 %w5, %w5, %w6;\n"
       << "  setp.ge.u32 %p0, %w2, 5; @%p0 bra L_q0_st64;\n"
       << "  setp.eq.u32 %p1, %w2, 1; selp.u32 %w6, 7, 3, %p1;\n" // op=0x07 or 0x03
       << "  shl.b32 %w5, %w5, 20; shl.b32 %w4, %w4, 15; shl.b32 %w3, %w3, 7; or.b32 %w7, %w5, %w4; or.b32 %w7, %w7, %w3; or.b32 %w7, %w7, %w6; or.b32 %w7, %w7, 12288; bra L_dec32;\n"
       << "L_q0_st64:\n"
       << "  setp.eq.u32 %p1, %w2, 5; selp.u32 %w6, 39, 35, %p1;\n" // op=0x27 or 0x23
       << "  bfe.u32 %w1, %w5, 5, 7; shl.b32 %w1, %w1, 25; and.b32 %w5, %w5, 31; shl.b32 %w5, %w5, 7;\n"
       << "  shl.b32 %w3, %w3, 20; shl.b32 %w4, %w4, 15; or.b32 %w7, %w1, %w3; or.b32 %w7, %w7, %w4; or.b32 %w7, %w7, %w5; or.b32 %w7, %w7, %w6; or.b32 %w7, %w7, 12288; bra L_dec32;\n"
       << "L_q0_w:\n"
       // f3 in {2(LW), 6(SW)}: uimm = ((c>>6)&1)<<2 | ((c>>10)&7)<<3 | ((c>>5)&1)<<6
       << "  bfe.u32 %w5, %w0, 6, 1; shl.b32 %w5, %w5, 2;\n"
       << "  bfe.u32 %w6, %w0, 10, 3; shl.b32 %w6, %w6, 3; or.b32 %w5, %w5, %w6;\n"
       << "  bfe.u32 %w6, %w0, 5, 1; shl.b32 %w6, %w6, 6; or.b32 %w5, %w5, %w6;\n"
       << "  setp.eq.u32 %p0, %w2, 6; @%p0 bra L_q0_sw;\n"
       << "  shl.b32 %w5, %w5, 20; shl.b32 %w4, %w4, 15; shl.b32 %w3, %w3, 7; or.b32 %w7, %w5, %w4; or.b32 %w7, %w7, %w3; or.b32 %w7, %w7, 8195; bra L_dec32;\n"
       << "L_q0_sw:\n"
       << "  bfe.u32 %w1, %w5, 5, 7; shl.b32 %w1, %w1, 25; and.b32 %w5, %w5, 31; shl.b32 %w5, %w5, 7;\n"
       << "  shl.b32 %w3, %w3, 20; shl.b32 %w4, %w4, 15; or.b32 %w7, %w1, %w3; or.b32 %w7, %w7, %w4; or.b32 %w7, %w7, %w5; or.b32 %w7, %w7, 8227; bra L_dec32;\n"
       // ---- RVC Quadrant 1 ----
       << "L_rvc_q1:\n"
       << "  bfe.u32 %w3, %w0, 7, 5;\n" // rd
       << "  bfe.u32 %w4, %w0, 12, 1; shl.b32 %w4, %w4, 5; bfe.u32 %w5, %w0, 2, 5; or.b32 %w4, %w4, %w5;\n"
       << "  shl.b32 %w4, %w4, 26; shr.s32 %w4, %w4, 26;\n" // sext imm6
       << "  setp.ne.u32 %p0, %w2, 0; @%p0 bra L_q1_n0;\n"
       << "  and.b32 %w4, %w4, 4095; shl.b32 %w4, %w4, 20; shl.b32 %w5, %w3, 15; shl.b32 %w3, %w3, 7; or.b32 %w7, %w4, %w5; or.b32 %w7, %w7, %w3; or.b32 %w7, %w7, 19; bra L_dec32;\n"
       << "L_q1_n0:\n"
       << "  setp.ne.u32 %p0, %w2, 1; @%p0 bra L_q1_n1;\n"
       << "  setp.eq.u32 %p0, %w3, 0; @%p0 bra L_dec32;\n"
       << "  and.b32 %w4, %w4, 4095; shl.b32 %w4, %w4, 20; shl.b32 %w5, %w3, 15; shl.b32 %w3, %w3, 7; or.b32 %w7, %w4, %w5; or.b32 %w7, %w7, %w3; or.b32 %w7, %w7, 27; bra L_dec32;\n"
       << "L_q1_n1:\n"
       << "  setp.ne.u32 %p0, %w2, 2; @%p0 bra L_q1_n2;\n"
       << "  and.b32 %w4, %w4, 4095; shl.b32 %w4, %w4, 20; shl.b32 %w3, %w3, 7; or.b32 %w7, %w4, %w3; or.b32 %w7, %w7, 19; bra L_dec32;\n"
       << "L_q1_n2:\n"
       << "  setp.ne.u32 %p0, %w2, 3; @%p0 bra L_q1_n3;\n"
       << "  setp.eq.u32 %p0, %w3, 2; @%p0 bra L_q1_sp;\n"
       << "  setp.eq.u32 %p0, %w4, 0; @%p0 bra L_dec32;\n"
       << "  shl.b32 %w4, %w4, 12; shl.b32 %w3, %w3, 7; or.b32 %w7, %w4, %w3; or.b32 %w7, %w7, 55; bra L_dec32;\n"
       << "L_q1_sp:\n"
       << "  bfe.u32 %w5, %w0, 6, 1; shl.b32 %w5, %w5, 4;\n"
       << "  bfe.u32 %w6, %w0, 2, 1; shl.b32 %w6, %w6, 5; or.b32 %w5, %w5, %w6;\n"
       << "  bfe.u32 %w6, %w0, 5, 1; shl.b32 %w6, %w6, 6; or.b32 %w5, %w5, %w6;\n"
       << "  bfe.u32 %w6, %w0, 3, 2; shl.b32 %w6, %w6, 7; or.b32 %w5, %w5, %w6;\n"
       << "  bfe.u32 %w6, %w0, 12, 1; shl.b32 %w6, %w6, 9; or.b32 %w5, %w5, %w6;\n"
       << "  setp.eq.u32 %p0, %w5, 0; @%p0 bra L_dec32;\n"
       << "  shl.b32 %w5, %w5, 22; shr.s32 %w5, %w5, 22; and.b32 %w5, %w5, 4095; shl.b32 %w5, %w5, 20; or.b32 %w7, %w5, 65811; bra L_dec32;\n"
       << "L_q1_n3:\n"
       << "  setp.ne.u32 %p0, %w2, 4; @%p0 bra L_q1_n4;\n"
       << "  bfe.u32 %w5, %w0, 10, 2;\n" // sub
       << "  bfe.u32 %w3, %w0, 7, 3; add.u32 %w3, %w3, 8;\n" // rdp
       << "  bfe.u32 %w6, %w0, 2, 3; add.u32 %w6, %w6, 8;\n" // rs2p
       << "  setp.eq.u32 %p0, %w5, 3; @%p0 bra L_q1_alu;\n"
       << "  setp.eq.u32 %p0, %w5, 2; @%p0 bra L_q1_andi;\n"
       << "  and.b32 %w1, %w4, 63; setp.eq.u32 %p0, %w5, 1; @%p0 or.b32 %w1, %w1, 1024;\n"
       << "  shl.b32 %w1, %w1, 20; shl.b32 %w6, %w3, 15; shl.b32 %w3, %w3, 7; or.b32 %w7, %w1, %w6; or.b32 %w7, %w7, %w3; or.b32 %w7, %w7, 20499; bra L_dec32;\n"
       << "L_q1_andi:\n"
       << "  and.b32 %w4, %w4, 4095; shl.b32 %w4, %w4, 20; shl.b32 %w6, %w3, 15; shl.b32 %w3, %w3, 7; or.b32 %w7, %w4, %w6; or.b32 %w7, %w7, %w3; or.b32 %w7, %w7, 28691; bra L_dec32;\n"
       << "L_q1_alu:\n"
       << "  bfe.u32 %w1, %w0, 12, 1; bfe.u32 %w2, %w0, 5, 2;\n" // b12, f2
       << "  setp.ne.u32 %p0, %w1, 0; @%p0 bra L_q1_aluw;\n"
       << "  setp.eq.u32 %p0, %w2, 0; @%p0 mov.u32 %w4, 1073741875;\n" // f7=0x20,f3=0,op=0x33
       << "  setp.eq.u32 %p0, %w2, 1; @%p0 mov.u32 %w4, 16435;\n"      // f3=4,op=0x33
       << "  setp.eq.u32 %p0, %w2, 2; @%p0 mov.u32 %w4, 24627;\n"      // f3=6,op=0x33
       << "  setp.eq.u32 %p0, %w2, 3; @%p0 mov.u32 %w4, 28723;\n"      // f3=7,op=0x33
       << "  shl.b32 %w6, %w6, 20; shl.b32 %w5, %w3, 15; shl.b32 %w3, %w3, 7; or.b32 %w7, %w4, %w6; or.b32 %w7, %w7, %w5; or.b32 %w7, %w7, %w3; bra L_dec32;\n"
       << "L_q1_aluw:\n"
       << "  setp.gt.u32 %p0, %w2, 1; @%p0 bra L_dec32;\n"
       << "  setp.eq.u32 %p0, %w2, 0; selp.u32 %w4, 1073741883, 59, %p0;\n" // f7=0x20|0, op=0x3B
       << "  shl.b32 %w6, %w6, 20; shl.b32 %w5, %w3, 15; shl.b32 %w3, %w3, 7; or.b32 %w7, %w4, %w6; or.b32 %w7, %w7, %w5; or.b32 %w7, %w7, %w3; bra L_dec32;\n"
       << "L_q1_n4:\n"
       << "  setp.ne.u32 %p0, %w2, 5; @%p0 bra L_q1_br;\n"
       // C.J
       << "  bfe.u32 %w5, %w0, 3, 3; shl.b32 %w5, %w5, 1;\n"
       << "  bfe.u32 %w6, %w0, 11, 1; shl.b32 %w6, %w6, 4; or.b32 %w5, %w5, %w6;\n"
       << "  bfe.u32 %w6, %w0, 2, 1; shl.b32 %w6, %w6, 5; or.b32 %w5, %w5, %w6;\n"
       << "  bfe.u32 %w6, %w0, 7, 1; shl.b32 %w6, %w6, 6; or.b32 %w5, %w5, %w6;\n"
       << "  bfe.u32 %w6, %w0, 6, 1; shl.b32 %w6, %w6, 7; or.b32 %w5, %w5, %w6;\n"
       << "  bfe.u32 %w6, %w0, 9, 2; shl.b32 %w6, %w6, 8; or.b32 %w5, %w5, %w6;\n"
       << "  bfe.u32 %w6, %w0, 8, 1; shl.b32 %w6, %w6, 10; or.b32 %w5, %w5, %w6;\n"
       << "  bfe.u32 %w6, %w0, 12, 1; shl.b32 %w6, %w6, 11; or.b32 %w5, %w5, %w6;\n"
       << "  shl.b32 %w5, %w5, 20; shr.s32 %w5, %w5, 20;\n"
       // enc_j(0, off)
       << "  bfe.u32 %w1, %w5, 20, 1; shl.b32 %w1, %w1, 31;\n"
       << "  bfe.u32 %w2, %w5, 1, 10; shl.b32 %w2, %w2, 21; or.b32 %w1, %w1, %w2;\n"
       << "  bfe.u32 %w2, %w5, 11, 1; shl.b32 %w2, %w2, 20; or.b32 %w1, %w1, %w2;\n"
       << "  bfe.u32 %w2, %w5, 12, 8; shl.b32 %w2, %w2, 12; or.b32 %w1, %w1, %w2;\n"
       << "  or.b32 %w7, %w1, 111; bra L_dec32;\n"
       << "L_q1_br:\n"
       // C.BEQZ (f3==6) / C.BNEZ (f3==7)
       << "  bfe.u32 %w3, %w0, 7, 3; add.u32 %w3, %w3, 8;\n" // rs1p
       << "  bfe.u32 %w5, %w0, 3, 2; shl.b32 %w5, %w5, 1;\n"
       << "  bfe.u32 %w6, %w0, 10, 2; shl.b32 %w6, %w6, 3; or.b32 %w5, %w5, %w6;\n"
       << "  bfe.u32 %w6, %w0, 2, 1; shl.b32 %w6, %w6, 5; or.b32 %w5, %w5, %w6;\n"
       << "  bfe.u32 %w6, %w0, 5, 2; shl.b32 %w6, %w6, 6; or.b32 %w5, %w5, %w6;\n"
       << "  bfe.u32 %w6, %w0, 12, 1; shl.b32 %w6, %w6, 8; or.b32 %w5, %w5, %w6;\n"
       << "  shl.b32 %w5, %w5, 23; shr.s32 %w5, %w5, 23;\n"
       << "  bfe.u32 %w1, %w5, 12, 1; shl.b32 %w1, %w1, 31;\n"
       << "  bfe.u32 %w4, %w5, 5, 6; shl.b32 %w4, %w4, 25; or.b32 %w1, %w1, %w4;\n"
       << "  bfe.u32 %w4, %w5, 1, 4; shl.b32 %w4, %w4, 8;  or.b32 %w1, %w1, %w4;\n"
       << "  bfe.u32 %w4, %w5, 11, 1; shl.b32 %w4, %w4, 7; or.b32 %w1, %w1, %w4;\n"
       << "  shl.b32 %w3, %w3, 15; sub.u32 %w2, %w2, 6; shl.b32 %w2, %w2, 12;\n"
       << "  or.b32 %w7, %w1, %w3; or.b32 %w7, %w7, %w2; or.b32 %w7, %w7, 99; bra L_dec32;\n"
       // ---- RVC Quadrant 2 ----
       << "L_rvc_q2:\n"
       << "  bfe.u32 %w3, %w0, 7, 5;\n" // rd
       << "  bfe.u32 %w4, %w0, 2, 5;\n" // rs2
       << "  setp.ne.u32 %p0, %w2, 0; @%p0 bra L_q2_n0;\n"
       << "  bfe.u32 %w5, %w0, 12, 1; shl.b32 %w5, %w5, 5; or.b32 %w5, %w5, %w4;\n"
       << "  shl.b32 %w5, %w5, 20; shl.b32 %w6, %w3, 15; shl.b32 %w3, %w3, 7; or.b32 %w7, %w5, %w6; or.b32 %w7, %w7, %w3; or.b32 %w7, %w7, 4115; bra L_dec32;\n"
       << "L_q2_n0:\n"
       << "  setp.eq.u32 %p0, %w2, 4; @%p0 bra L_q2_f4;\n"
       << "  setp.ge.u32 %p0, %w2, 5; @%p0 bra L_q2_spst;\n"
       // f3 in {1(FLDSP), 2(LWSP), 3(LDSP)}
       << "  setp.eq.u32 %p0, %w2, 2; @%p0 bra L_q2_lwsp;\n"
       << "  setp.eq.u32 %p0, %w2, 3; setp.eq.and.u32 %p0, %w3, 0, %p0; @%p0 bra L_dec32;\n"
       << "  bfe.u32 %w5, %w0, 5, 2; shl.b32 %w5, %w5, 3;\n"
       << "  bfe.u32 %w6, %w0, 12, 1; shl.b32 %w6, %w6, 5; or.b32 %w5, %w5, %w6;\n"
       << "  bfe.u32 %w6, %w0, 2, 3; shl.b32 %w6, %w6, 6; or.b32 %w5, %w5, %w6;\n"
       << "  setp.eq.u32 %p1, %w2, 1; selp.u32 %w6, 77831, 77827, %p1;\n" // rs1=2,f3=3,op=0x07|0x03
       << "  shl.b32 %w5, %w5, 20; shl.b32 %w3, %w3, 7; or.b32 %w7, %w5, %w3; or.b32 %w7, %w7, %w6; bra L_dec32;\n"
       << "L_q2_lwsp:\n"
       << "  setp.eq.u32 %p0, %w3, 0; @%p0 bra L_dec32;\n"
       << "  bfe.u32 %w5, %w0, 4, 3; shl.b32 %w5, %w5, 2;\n"
       << "  bfe.u32 %w6, %w0, 12, 1; shl.b32 %w6, %w6, 5; or.b32 %w5, %w5, %w6;\n"
       << "  bfe.u32 %w6, %w0, 2, 2; shl.b32 %w6, %w6, 6; or.b32 %w5, %w5, %w6;\n"
       << "  shl.b32 %w5, %w5, 20; shl.b32 %w3, %w3, 7; or.b32 %w7, %w5, %w3; or.b32 %w7, %w7, 73731; bra L_dec32;\n"
       << "L_q2_f4:\n"
       << "  bfe.u32 %w5, %w0, 12, 1;\n" // b12
       << "  setp.ne.u32 %p0, %w5, 0; @%p0 bra L_q2_f4_1;\n"
       << "  setp.ne.u32 %p0, %w4, 0; @%p0 bra L_q2_mv;\n"
       << "  setp.eq.u32 %p0, %w3, 0; @%p0 bra L_dec32;\n"
       << "  shl.b32 %w3, %w3, 15; or.b32 %w7, %w3, 103; bra L_dec32;\n" // C.JR
       << "L_q2_mv:\n"
       << "  shl.b32 %w4, %w4, 20; shl.b32 %w3, %w3, 7; or.b32 %w7, %w4, %w3; or.b32 %w7, %w7, 51; bra L_dec32;\n" // C.MV
       << "L_q2_f4_1:\n"
       << "  setp.ne.u32 %p0, %w4, 0; @%p0 bra L_q2_add;\n"
       << "  setp.eq.u32 %p0, %w3, 0; @%p0 mov.u32 %w7, 1048691; @%p0 bra L_dec32;\n" // C.EBREAK
       << "  shl.b32 %w3, %w3, 15; or.b32 %w7, %w3, 231; bra L_dec32;\n" // C.JALR
       << "L_q2_add:\n"
       << "  shl.b32 %w4, %w4, 20; shl.b32 %w5, %w3, 15; shl.b32 %w3, %w3, 7; or.b32 %w7, %w4, %w5; or.b32 %w7, %w7, %w3; or.b32 %w7, %w7, 51; bra L_dec32;\n"
       << "L_q2_spst:\n"
       // f3 in {5(FSDSP), 6(SWSP), 7(SDSP)}
       << "  setp.eq.u32 %p0, %w2, 6; @%p0 bra L_q2_swsp;\n"
       << "  bfe.u32 %w5, %w0, 10, 3; shl.b32 %w5, %w5, 3; bfe.u32 %w6, %w0, 7, 3; shl.b32 %w6, %w6, 6; or.b32 %w5, %w5, %w6;\n"
       << "  setp.eq.u32 %p1, %w2, 5; selp.u32 %w6, 77863, 77859, %p1;\n" // rs1=2,f3=3,op=0x27|0x23
       << "  bfe.u32 %w1, %w5, 5, 7; shl.b32 %w1, %w1, 25; and.b32 %w5, %w5, 31; shl.b32 %w5, %w5, 7;\n"
       << "  shl.b32 %w4, %w4, 20; or.b32 %w7, %w1, %w4; or.b32 %w7, %w7, %w5; or.b32 %w7, %w7, %w6; bra L_dec32;\n"
       << "L_q2_swsp:\n"
       << "  bfe.u32 %w5, %w0, 9, 4; shl.b32 %w5, %w5, 2; bfe.u32 %w6, %w0, 7, 2; shl.b32 %w6, %w6, 6; or.b32 %w5, %w5, %w6;\n"
       << "  bfe.u32 %w1, %w5, 5, 7; shl.b32 %w1, %w1, 25; and.b32 %w5, %w5, 31; shl.b32 %w5, %w5, 7;\n"
       << "  shl.b32 %w4, %w4, 20; or.b32 %w7, %w1, %w4; or.b32 %w7, %w7, %w5; or.b32 %w7, %w7, 73763;\n"

       // ---- 32-bit RV64GC Decoder (%w7 = canonical 32b insn, %ilen = 2 or 4) ----
       << "L_dec32:\n"
       << "  mov.u32 %uid, 0; mov.u32 %uw2, 0; mov.u32 %uw3, %w7; mov.u32 %w3, 0; mov.u32 %has1, 0; mov.u32 %has2, 0;\n"
       << "  bfe.u32 %rd,  %w7, 7, 5;\n"
       << "  bfe.u32 %rs1, %w7, 15, 5;\n"
       << "  bfe.u32 %rs2, %w7, 20, 5;\n"
       << "  setp.eq.u32 %p0, %w7, 0; @%p0 bra L_dec_store;\n"
       << "  and.b32 %w0, %w7, 127;\n"    // op
       << "  bfe.u32 %w1, %w7, 12, 3;\n"  // f3
       << "  bfe.u32 %w2, %w7, 25, 7;\n"  // f7
       // op == 0x13 (19) OP-IMM
       << "  setp.ne.u32 %p0, %w0, 19; @%p0 bra L_d_n13;\n"
       << "  setp.ne.u32 %p1, %rs1, 0; selp.u32 %has1, 1, 0, %p1;\n"
       << "  shr.s32 %uw2, %w7, 20;\n"
       << "  setp.eq.u32 %p0, %w1, 0; @%p0 mov.u32 %uid, " << (uint32_t)FU_ADDI  << "; @%p0 bra L_dec_store;\n"
       << "  setp.eq.u32 %p0, %w1, 2; @%p0 mov.u32 %uid, " << (uint32_t)FU_SLTI  << "; @%p0 bra L_dec_store;\n"
       << "  setp.eq.u32 %p0, %w1, 3; @%p0 mov.u32 %uid, " << (uint32_t)FU_SLTIU << "; @%p0 bra L_dec_store;\n"
       << "  setp.eq.u32 %p0, %w1, 4; @%p0 mov.u32 %uid, " << (uint32_t)FU_XORI  << "; @%p0 bra L_dec_store;\n"
       << "  setp.eq.u32 %p0, %w1, 6; @%p0 mov.u32 %uid, " << (uint32_t)FU_ORI   << "; @%p0 bra L_dec_store;\n"
       << "  setp.eq.u32 %p0, %w1, 7; @%p0 mov.u32 %uid, " << (uint32_t)FU_ANDI  << "; @%p0 bra L_dec_store;\n"
       << "  shr.u32 %w4, %w7, 26; bfe.u32 %uw2, %w7, 20, 6;\n"
       << "  setp.eq.u32 %p0, %w1, 1; setp.eq.and.u32 %p0, %w4, 0, %p0; @%p0 mov.u32 %uid, " << (uint32_t)FU_SLLI << "; @%p0 bra L_dec_store;\n"
       << "  setp.eq.u32 %p0, %w1, 5; setp.eq.and.u32 %p0, %w4, 0, %p0; @%p0 mov.u32 %uid, " << (uint32_t)FU_SRLI << "; @%p0 bra L_dec_store;\n"
       << "  setp.eq.u32 %p0, %w1, 5; setp.eq.and.u32 %p0, %w4, 16, %p0; @%p0 mov.u32 %uid, " << (uint32_t)FU_SRAI << "; bra L_dec_store;\n"
       // op == 0x33 (51) OP
       << "L_d_n13:\n"
       << "  setp.ne.u32 %p0, %w0, 51; @%p0 bra L_d_n33;\n"
       << "  setp.ne.u32 %p1, %rs1, 0; selp.u32 %has1, 1, 0, %p1;\n"
       << "  setp.ne.u32 %p1, %rs2, 0; selp.u32 %has2, 1, 0, %p1;\n"
       << "  setp.eq.u32 %p0, %w2, 0; @%p0 add.u32 %uid, %w1, " << (uint32_t)FU_ADD << "; @%p0 bra L_dec_store;\n"
       << "  setp.eq.u32 %p0, %w2, 1; @%p0 add.u32 %uid, %w1, " << (uint32_t)FU_MUL << "; @%p0 bra L_dec_store;\n"
       << "  setp.ne.u32 %p0, %w2, 32; @%p0 bra L_dec_store;\n"
       << "  setp.eq.u32 %p0, %w1, 0; @%p0 mov.u32 %uid, " << (uint32_t)FU_SUB << ";\n"
       << "  setp.eq.u32 %p0, %w1, 5; @%p0 mov.u32 %uid, " << (uint32_t)FU_SRA << "; bra L_dec_store;\n"
       // op == 0x03 (3) LOAD
       << "L_d_n33:\n"
       << "  setp.ne.u32 %p0, %w0, 3; @%p0 bra L_d_n03;\n"
       << "  setp.gt.u32 %p0, %w1, 6; @%p0 bra L_dec_store;\n"
       << "  add.u32 %uid, %w1, " << (uint32_t)FU_LB << "; shr.s32 %uw2, %w7, 20;\n"
       << "  setp.ne.u32 %p1, %rs1, 0; selp.u32 %has1, 1, 0, %p1; bra L_dec_store;\n"
       // op == 0x23 (35) STORE
       << "L_d_n03:\n"
       << "  setp.ne.u32 %p0, %w0, 35; @%p0 bra L_d_n23;\n"
       << "  setp.gt.u32 %p0, %w1, 3; @%p0 bra L_dec_store;\n"
       << "  add.u32 %uid, %w1, " << (uint32_t)FU_SB << "; mov.u32 %rd, 0;\n"
       << "  and.b32 %w4, %w7, 4261412864; shr.s32 %w4, %w4, 20; bfe.u32 %w5, %w7, 7, 5; or.b32 %uw2, %w4, %w5;\n"
       << "  setp.ne.u32 %p1, %rs1, 0; selp.u32 %has1, 1, 0, %p1;\n"
       << "  setp.ne.u32 %p1, %rs2, 0; selp.u32 %has2, 1, 0, %p1; bra L_dec_store;\n"
       // op == 0x63 (99) BRANCH
       << "L_d_n23:\n"
       << "  setp.ne.u32 %p0, %w0, 99; @%p0 bra L_d_n63;\n"
       << "  setp.eq.u32 %p0, %w1, 2; setp.eq.or.u32 %p0, %w1, 3, %p0; @%p0 bra L_dec_store;\n"
       << "  setp.eq.u32 %p0, %w1, 0; @%p0 mov.u32 %uid, " << (uint32_t)FU_BEQ << ";\n"
       << "  setp.eq.u32 %p0, %w1, 1; @%p0 mov.u32 %uid, " << (uint32_t)FU_BNE << ";\n"
       << "  setp.eq.u32 %p0, %w1, 4; @%p0 mov.u32 %uid, " << (uint32_t)FU_BLT << ";\n"
       << "  setp.eq.u32 %p0, %w1, 5; @%p0 mov.u32 %uid, " << (uint32_t)FU_BGE << ";\n"
       << "  setp.eq.u32 %p0, %w1, 6; @%p0 mov.u32 %uid, " << (uint32_t)FU_BLTU << ";\n"
       << "  setp.eq.u32 %p0, %w1, 7; @%p0 mov.u32 %uid, " << (uint32_t)FU_BGEU << ";\n"
       << "  bfe.u32 %w4, %w7, 31, 1; shl.b32 %w4, %w4, 12;\n"
       << "  bfe.u32 %w5, %w7, 7, 1;  shl.b32 %w5, %w5, 11; or.b32 %w4, %w4, %w5;\n"
       << "  bfe.u32 %w5, %w7, 25, 6; shl.b32 %w5, %w5, 5;  or.b32 %w4, %w4, %w5;\n"
       << "  bfe.u32 %w5, %w7, 8, 4;  shl.b32 %w5, %w5, 1;  or.b32 %w4, %w4, %w5;\n"
       << "  shl.b32 %w4, %w4, 19; shr.s32 %uw2, %w4, 19; mov.u32 %rd, 0; mov.u32 %w3, 1;\n"
       << "  setp.ne.u32 %p1, %rs1, 0; selp.u32 %has1, 1, 0, %p1;\n"
       << "  setp.ne.u32 %p1, %rs2, 0; selp.u32 %has2, 1, 0, %p1; bra L_dec_store;\n"
       // op == 0x1B (27) OP-IMM-32
       << "L_d_n63:\n"
       << "  setp.ne.u32 %p0, %w0, 27; @%p0 bra L_d_n1b;\n"
       << "  setp.ne.u32 %p1, %rs1, 0; selp.u32 %has1, 1, 0, %p1;\n"
       << "  setp.eq.u32 %p0, %w1, 0; @%p0 mov.u32 %uid, " << (uint32_t)FU_ADDIW << "; @%p0 shr.s32 %uw2, %w7, 20; @%p0 bra L_dec_store;\n"
       << "  mov.u32 %uw2, %rs2;\n"
       << "  setp.eq.u32 %p0, %w1, 1; setp.eq.and.u32 %p0, %w2, 0, %p0; @%p0 mov.u32 %uid, " << (uint32_t)FU_SLLIW << "; @%p0 bra L_dec_store;\n"
       << "  setp.eq.u32 %p0, %w1, 5; setp.eq.and.u32 %p0, %w2, 0, %p0; @%p0 mov.u32 %uid, " << (uint32_t)FU_SRLIW << "; @%p0 bra L_dec_store;\n"
       << "  setp.eq.u32 %p0, %w1, 5; setp.eq.and.u32 %p0, %w2, 32, %p0; @%p0 mov.u32 %uid, " << (uint32_t)FU_SRAIW << "; bra L_dec_store;\n"
       // op == 0x3B (59) OP-32
       << "L_d_n1b:\n"
       << "  setp.ne.u32 %p0, %w0, 59; @%p0 bra L_d_n3b;\n"
       << "  setp.ne.u32 %p1, %rs1, 0; selp.u32 %has1, 1, 0, %p1;\n"
       << "  setp.ne.u32 %p1, %rs2, 0; selp.u32 %has2, 1, 0, %p1;\n"
       << "  setp.ne.u32 %p0, %w2, 0; @%p0 bra L_d3b_n0;\n"
       << "  setp.eq.u32 %p0, %w1, 0; @%p0 mov.u32 %uid, " << (uint32_t)FU_ADDW << ";\n"
       << "  setp.eq.u32 %p0, %w1, 1; @%p0 mov.u32 %uid, " << (uint32_t)FU_SLLW << ";\n"
       << "  setp.eq.u32 %p0, %w1, 5; @%p0 mov.u32 %uid, " << (uint32_t)FU_SRLW << "; bra L_dec_store;\n"
       << "L_d3b_n0:\n"
       << "  setp.ne.u32 %p0, %w2, 32; @%p0 bra L_d3b_m;\n"
       << "  setp.eq.u32 %p0, %w1, 0; @%p0 mov.u32 %uid, " << (uint32_t)FU_SUBW << ";\n"
       << "  setp.eq.u32 %p0, %w1, 5; @%p0 mov.u32 %uid, " << (uint32_t)FU_SRAW << "; bra L_dec_store;\n"
       << "L_d3b_m:\n"
       << "  setp.ne.u32 %p0, %w2, 1; @%p0 bra L_dec_store;\n"
       << "  setp.eq.u32 %p0, %w1, 0; @%p0 mov.u32 %uid, " << (uint32_t)FU_MULW  << ";\n"
       << "  setp.eq.u32 %p0, %w1, 4; @%p0 mov.u32 %uid, " << (uint32_t)FU_DIVW  << ";\n"
       << "  setp.eq.u32 %p0, %w1, 5; @%p0 mov.u32 %uid, " << (uint32_t)FU_DIVUW << ";\n"
       << "  setp.eq.u32 %p0, %w1, 6; @%p0 mov.u32 %uid, " << (uint32_t)FU_REMW  << ";\n"
       << "  setp.eq.u32 %p0, %w1, 7; @%p0 mov.u32 %uid, " << (uint32_t)FU_REMUW << "; bra L_dec_store;\n"
       // LUI (0x37=55), AUIPC (0x17=23), JAL (0x6F=111), JALR (0x67=103)
       << "L_d_n3b:\n"
       << "  setp.eq.u32 %p0, %w0, 55; @%p0 mov.u32 %uid, " << (uint32_t)FU_LUI   << "; @%p0 and.b32 %uw2, %w7, 4294963200; @%p0 bra L_dec_store;\n"
       << "  setp.eq.u32 %p0, %w0, 23; @%p0 mov.u32 %uid, " << (uint32_t)FU_AUIPC << "; @%p0 and.b32 %uw2, %w7, 4294963200; @%p0 bra L_dec_store;\n"
       << "  setp.ne.u32 %p0, %w0, 111; @%p0 bra L_d_n6f;\n"
       << "  mov.u32 %uid, " << (uint32_t)FU_JAL << "; mov.u32 %w3, 1;\n"
       << "  bfe.u32 %w4, %w7, 31, 1; shl.b32 %w4, %w4, 20;\n"
       << "  bfe.u32 %w5, %w7, 12, 8; shl.b32 %w5, %w5, 12; or.b32 %w4, %w4, %w5;\n"
       << "  bfe.u32 %w5, %w7, 20, 1; shl.b32 %w5, %w5, 11; or.b32 %w4, %w4, %w5;\n"
       << "  bfe.u32 %w5, %w7, 21, 10; shl.b32 %w5, %w5, 1; or.b32 %w4, %w4, %w5;\n"
       << "  shl.b32 %w4, %w4, 11; shr.s32 %uw2, %w4, 11; bra L_dec_store;\n"
       << "L_d_n6f:\n"
       << "  setp.ne.u32 %p0, %w0, 103; @%p0 bra L_d_n67;\n"
       << "  setp.ne.u32 %p0, %w1, 0; @%p0 bra L_dec_store;\n"
       << "  mov.u32 %uid, " << (uint32_t)FU_JALR << "; mov.u32 %w3, 1; shr.s32 %uw2, %w7, 20;\n"
       << "  setp.ne.u32 %p1, %rs1, 0; selp.u32 %has1, 1, 0, %p1; bra L_dec_store;\n"
       // FP LOAD (0x07=7) & FP STORE (0x27=39)
       << "L_d_n67:\n"
       << "  setp.ne.u32 %p0, %w0, 7; @%p0 bra L_d_n07;\n"
       << "  setp.eq.u32 %p0, %w1, 2; @%p0 mov.u32 %uid, " << (uint32_t)FU_FLW << ";\n"
       << "  setp.eq.u32 %p0, %w1, 3; @%p0 mov.u32 %uid, " << (uint32_t)FU_FLD << ";\n"
       << "  shr.s32 %uw2, %w7, 20; setp.ne.u32 %p1, %rs1, 0; selp.u32 %has1, 1, 0, %p1; bra L_dec_store;\n"
       << "L_d_n07:\n"
       << "  setp.ne.u32 %p0, %w0, 39; @%p0 bra L_d_n27;\n"
       << "  setp.eq.u32 %p0, %w1, 2; @%p0 mov.u32 %uid, " << (uint32_t)FU_FSW << ";\n"
       << "  setp.eq.u32 %p0, %w1, 3; @%p0 mov.u32 %uid, " << (uint32_t)FU_FSD << ";\n"
       << "  mov.u32 %rd, 0; and.b32 %w4, %w7, 4261412864; shr.s32 %w4, %w4, 20; bfe.u32 %w5, %w7, 7, 5; or.b32 %uw2, %w4, %w5;\n"
       << "  setp.ne.u32 %p1, %rs1, 0; selp.u32 %has1, 1, 0, %p1; bra L_dec_store;\n"
       // FENCE (0x0F=15, f3==0)
       << "L_d_n27:\n"
       << "  setp.eq.u32 %p0, %w0, 15; setp.eq.and.u32 %p0, %w1, 0, %p0; @%p0 mov.u32 %uid, " << (uint32_t)FU_FENCE << "; @%p0 mov.u32 %rd, 0; @%p0 bra L_dec_store;\n"
       // RV64A AMO (0x2F=47)
       << "  setp.ne.u32 %p0, %w0, 47; @%p0 bra L_d_n2f;\n"
       << "  setp.ne.u32 %p0, %w1, 2; setp.ne.and.u32 %p0, %w1, 3, %p0; @%p0 bra L_dec_store;\n"
       << "  shr.u32 %w4, %w2, 2;\n" // f5
       << "  setp.ne.u32 %p0, %w4, 2; @%p0 bra L_d_amorw;\n"
       << "  setp.ne.u32 %p0, %rs2, 0; @%p0 bra L_dec_store;\n"
       << "  mov.u32 %uid, " << (uint32_t)FU_AMO_LR << "; setp.eq.u32 %p1, %w1, 2; selp.u32 %uw2, 4, 8, %p1;\n"
       << "  setp.ne.u32 %p1, %rs1, 0; selp.u32 %has1, 1, 0, %p1; bra L_dec_store;\n"
       << "L_d_amorw:\n"
       << "  setp.eq.u32 %p0, %w4, 0; setp.eq.or.u32 %p0, %w4, 1, %p0; setp.eq.or.u32 %p0, %w4, 3, %p0;\n"
       << "  setp.eq.or.u32 %p0, %w4, 4, %p0; setp.eq.or.u32 %p0, %w4, 8, %p0; setp.eq.or.u32 %p0, %w4, 12, %p0;\n"
       << "  setp.eq.or.u32 %p0, %w4, 16, %p0; setp.eq.or.u32 %p0, %w4, 20, %p0; setp.eq.or.u32 %p0, %w4, 24, %p0;\n"
       << "  setp.eq.or.u32 %p0, %w4, 28, %p0; @!%p0 bra L_dec_store;\n"
       << "  mov.u32 %uid, " << (uint32_t)FU_AMO_RW << "; shl.b32 %w5, %w1, 5; or.b32 %uw2, %w4, %w5;\n"
       << "  setp.ne.u32 %p1, %rs1, 0; selp.u32 %has1, 1, 0, %p1;\n"
       << "  setp.ne.u32 %p1, %rs2, 0; selp.u32 %has2, 1, 0, %p1; bra L_dec_store;\n"
       // FP FMA (0x43=67, 0x47=71, 0x4B=75, 0x4F=79) & FP OP (0x53=83)
       << "L_d_n2f:\n"
       << "  and.b32 %w4, %w0, 115; setp.ne.u32 %p0, %w4, 67; @%p0 bra L_d_n43;\n"
       << "  and.b32 %w5, %w2, 3; setp.gt.u32 %p0, %w5, 1; @%p0 bra L_dec_store;\n"
       << "  mov.u32 %uid, " << (uint32_t)FU_FP_FMA << "; bfe.u32 %uw2, %w0, 2, 2; bra L_dec_store;\n"
       << "L_d_n43:\n"
       << "  setp.ne.u32 %p0, %w0, 83; @%p0 bra L_d_n53;\n"
       << "  mov.u32 %uid, " << (uint32_t)FU_FP_OP << "; mov.u32 %uw2, %w2;\n"
       << "  setp.eq.u32 %p1, %w2, 104; setp.eq.or.u32 %p1, %w2, 105, %p1;\n"
       << "  setp.eq.or.u32 %p1, %w2, 120, %p1; setp.eq.or.u32 %p1, %w2, 121, %p1;\n"
       << "  setp.ne.and.u32 %p1, %rs1, 0, %p1; selp.u32 %has1, 1, 0, %p1; bra L_dec_store;\n"
       // SYSTEM (0x73=115): ECALL, SRET, Fast CSRs
       << "L_d_n53:\n"
       << "  setp.ne.u32 %p0, %w0, 115; @%p0 bra L_dec_store;\n"
       << "  setp.eq.u32 %p0, %w7, 115;       @%p0 mov.u32 %uid, " << (uint32_t)FU_ECALL << "; @%p0 mov.u32 %rd, 0; @%p0 mov.u32 %w3, 1; @%p0 bra L_dec_store;\n"
       << "  setp.eq.u32 %p0, %w7, 270532723; @%p0 mov.u32 %uid, " << (uint32_t)FU_SRET  << "; @%p0 mov.u32 %rd, 0; @%p0 mov.u32 %w3, 1; @%p0 bra L_dec_store;\n"
       << "  setp.eq.u32 %p0, %w1, 0; setp.eq.or.u32 %p0, %w1, 4, %p0; @%p0 bra L_dec_store;\n"
       << "  bfe.u32 %w4, %w7, 20, 12;\n" // csr
       << "  setp.eq.u32 %p0, %w4, 256;\n"  // sstatus
       << "  setp.eq.or.u32 %p0, %w4, 260, %p0;\n"  // sie
       << "  setp.eq.or.u32 %p0, %w4, 261, %p0;\n"  // stvec
       << "  setp.eq.or.u32 %p0, %w4, 320, %p0;\n"  // sscratch
       << "  setp.eq.or.u32 %p0, %w4, 321, %p0;\n"  // sepc
       << "  setp.eq.or.u32 %p0, %w4, 322, %p0;\n"  // scause
       << "  setp.eq.or.u32 %p0, %w4, 323, %p0;\n"  // stval
       << "  setp.eq.or.u32 %p0, %w4, 333, %p0;\n"  // stimecmp
       << "  setp.eq.or.u32 %p0, %w4, 3072, %p0;\n" // cycle
       << "  setp.eq.or.u32 %p0, %w4, 3073, %p0;\n" // time
       << "  setp.eq.or.u32 %p0, %w4, 3074, %p0;\n" // instret
       << "  @!%p0 bra L_dec_store;\n"
       << "  mov.u32 %uid, " << (uint32_t)FU_FAST_CSR << "; mov.u32 %uw2, %w4;\n"
       << "  shl.b32 %w5, %rs1, 3; or.b32 %uw3, %w1, %w5;\n"
       << "  setp.lt.u32 %p1, %w1, 5; setp.ne.and.u32 %p1, %rs1, 0, %p1; selp.u32 %has1, 1, 0, %p1;\n"

       // Inline Macro-Op Fusion on miss (LUI/AUIPC/SLLI + ADDI, ANDI + C.BEQZ/BNEZ!) + Pack & write uop_cache!
       << "L_dec_store:\n"
       << "  mov.u32 %w6, 0;\n" // is_fused
       << "  setp.eq.u32 %p0, %rd, 0; @%p0 bra L_dec_pack;\n"
       << "  and.b64 %t0, %i_roff, 4095; cvt.u64.u32 %t1, %ilen; add.u64 %t0, %t0, %t1;\n"
       << "  setp.gt.u64 %p0, %t0, 4092; @%p0 bra L_dec_pack;\n" // ensure next insn fits inside same 4KB page
       << "  setp.eq.u32 %p0, %uid, " << (uint32_t)FU_ANDI << "; @%p0 bra L_fuse_andi;\n"
       << "  setp.eq.u32 %p0, %uid, " << (uint32_t)FU_LUI  << "; setp.eq.or.u32 %p0, %uid, " << (uint32_t)FU_AUIPC << ", %p0;\n"
       << "  setp.eq.or.u32 %p0, %uid, " << (uint32_t)FU_SLLI << ", %p0; @!%p0 bra L_dec_pack;\n"
       // Check if next insn is 32-bit ADDI rd, rd, imm
       << "  add.u64 %t2, %ram, %i_roff; add.u64 %t2, %t2, %t1;\n"
       << "  ld.global.u16 %w0, [%t2]; and.b32 %w1, %w0, 3; setp.ne.u32 %p0, %w1, 3; @%p0 bra L_dec_pack;\n"
       << "  ld.global.u16 %w2, [%t2 + 2]; shl.b32 %w2, %w2, 16; or.b32 %w0, %w0, %w2;\n"
       << "  and.b32 %w1, %w0, 127; setp.ne.u32 %p0, %w1, 19; @%p0 bra L_dec_pack;\n"
       << "  bfe.u32 %w1, %w0, 12, 3; setp.ne.u32 %p0, %w1, 0; @%p0 bra L_dec_pack;\n"
       << "  bfe.u32 %w1, %w0, 7, 5; bfe.u32 %w2, %w0, 15, 5;\n"
       << "  setp.ne.u32 %p0, %w1, %rd; setp.ne.or.u32 %p0, %w2, %rd, %p0; @%p0 bra L_dec_pack;\n"
       << "  shr.s32 %w4, %w0, 20;\n" // nimm
       << "  setp.ne.u32 %p0, %uid, " << (uint32_t)FU_SLLI << "; @%p0 bra L_fuse_la;\n"
       << "  mov.u32 %uw3, %uw2; mov.u32 %uw2, %w4; mov.u32 %uid, " << (uint32_t)FU_SLLI_ADDI << "; add.u32 %ilen, %ilen, 4; mov.u32 %w6, 1; bra L_dec_pack;\n"
       << "L_fuse_la:\n"
       << "  cvt.s64.s32 %t3, %uw2; cvt.s64.s32 %t4, %w4; add.s64 %t3, %t3, %t4;\n"
       << "  cvt.s64.s32 %t4, %t3; setp.ne.s64 %p0, %t3, %t4; @%p0 bra L_dec_pack;\n"
       << "  cvt.u32.u64 %uw2, %t3; setp.eq.u32 %p1, %uid, " << (uint32_t)FU_LUI << ";\n"
       << "  selp.u32 %uid, " << (uint32_t)FU_LI32 << ", " << (uint32_t)FU_AUIPC_ADDI << ", %p1;\n"
       << "  add.u32 %ilen, %ilen, 4; mov.u32 %w6, 1; bra L_dec_pack;\n"
       << "L_fuse_andi:\n"
       // Check if next insn is 16-bit C.BEQZ (f3==6) or C.BNEZ (f3==7) on %rd
       << "  add.u64 %t2, %ram, %i_roff; add.u64 %t2, %t2, %t1;\n"
       << "  ld.global.u16 %w0, [%t2]; and.b32 %w1, %w0, 3; setp.ne.u32 %p0, %w1, 1; @%p0 bra L_dec_pack;\n"
       << "  bfe.u32 %w2, %w0, 13, 3; setp.lt.u32 %p0, %w2, 6; @%p0 bra L_dec_pack;\n"
       << "  bfe.u32 %w1, %w0, 7, 3; add.u32 %w1, %w1, 8; setp.ne.u32 %p0, %w1, %rd; @%p0 bra L_dec_pack;\n"
       << "  bfe.u32 %w5, %w0, 3, 2; shl.b32 %w5, %w5, 1;\n"
       << "  bfe.u32 %w4, %w0, 10, 2; shl.b32 %w4, %w4, 3; or.b32 %w5, %w5, %w4;\n"
       << "  bfe.u32 %w4, %w0, 2, 1; shl.b32 %w4, %w4, 5; or.b32 %w5, %w5, %w4;\n"
       << "  bfe.u32 %w4, %w0, 5, 2; shl.b32 %w4, %w4, 6; or.b32 %w5, %w5, %w4;\n"
       << "  bfe.u32 %w4, %w0, 12, 1; shl.b32 %w4, %w4, 8; or.b32 %w5, %w5, %w4;\n"
       << "  shl.b32 %w5, %w5, 23; shr.s32 %w5, %w5, 23;\n"
       << "  mov.u32 %uw3, %uw2; add.u32 %uw2, %w5, %ilen; add.u32 %ilen, %ilen, 2;\n"
       << "  setp.eq.u32 %p1, %w2, 6; selp.u32 %uid, " << (uint32_t)FU_ANDI_BEQZ << ", " << (uint32_t)FU_ANDI_BNEZ << ", %p1;\n"
       << "  mov.u32 %w3, 1; mov.u32 %w6, 1;\n"
       << "L_dec_pack:\n"
       << "  mov.u32 %uw0, %exp_tag;\n"
       << "  shl.b32 %w4, %rd, 8;    or.b32 %uw1, %uid, %w4;\n"
       << "  shl.b32 %w4, %rs1, 13;  or.b32 %uw1, %uw1, %w4;\n"
       << "  shl.b32 %w4, %rs2, 18;  or.b32 %uw1, %uw1, %w4;\n"
       << "  shl.b32 %w4, %ilen, 23; or.b32 %uw1, %uw1, %w4;\n"
       << "  shl.b32 %w4, %w3, 27;   or.b32 %uw1, %uw1, %w4;\n"
       << "  shl.b32 %w4, %w6, 28;   or.b32 %uw1, %uw1, %w4;\n"
       << "  shl.b32 %w4, %has1, 29; or.b32 %uw1, %uw1, %w4;\n"
       << "  shl.b32 %w4, %has2, 30; or.b32 %uw1, %uw1, %w4;\n"
       // Do NOT cache 4-byte page-straddling Bare-mode insn at poff==4094 (keeps hot path free of poff check!)
       << "  and.b64 %t0, %i_roff, 4095; setp.gt.u64 %p0, %t0, 4092; setp.gt.and.u32 %p0, %ilen, 2, %p0; @%p0 bra L_have_uop_ok;\n"
       << "  shr.u64 %t1, %i_roff, 1; cvt.u32.u64 %w4, %t1; and.b32 %w4, %w4, %uop_mask; or.b32 %w4, %w4, %uop_base;\n"
       << "  mul.wide.u32 %t1, %w4, 16; add.u64 %uptr, %uops, %t1;\n"
       << "  st.global.u32 [%uptr], 0; membar.gl;\n"
       << "  st.global.u32 [%uptr + 4], %uw1; st.global.v2.u32 [%uptr + 8], {%uw2, %uw3}; membar.gl;\n"
       << "  st.global.u32 [%uptr], %uw0;\n"
       << "  bra L_have_uop_ok;\n\n";

    // Exits: L_undo_exit / L_slow_exit set fb_need_bridge = 1; L_exit does NOT!
    ss << "L_undo_exit:\n"
       << "  sub.u64 %tot_insns, %tot_insns, 1;\n"
       << "L_slow_exit:\n"
       << "  st.global.u32 [%cpu + " << offsetof(CpuState, fb_need_bridge) << "], 1;\n"
       << "  setp.ne.u64 %p0, %bridge, 0; @%p0 st.global.wt.u32 [%bridge + " << offsetof(HostBridge, fb_need_bridge) << "], 1;\n"
       << "L_exit:\n"
       << "  mov.u32 %ci, 1;\n"
       << "L_strf:\n"
       << "  shl.b32 %w1, %ci, 3; add.u32 %w1, %sbase, %w1; ld.shared.u64 %t2, [%w1];\n"
       << "  mul.wide.u32 %t0, %ci, 8; add.u64 %t1, %cpu, %t0; st.global.u64 [%t1], %t2;\n"
       << "  add.u32 %ci, %ci, 1; setp.lt.u32 %p0, %ci, 32; @%p0 bra L_strf;\n"
       << "  st.global.u64 [%cpu + " << offsetof(CpuState, pc) << "], %pc;\n"
       << "  ld.global.u64 %t0, [%cpu + " << offsetof(CpuState, instret) << "]; add.u64 %t0, %t0, %tot_insns; st.global.u64 [%cpu + " << offsetof(CpuState, instret) << "], %t0;\n"
       << "  ld.global.u64 %t0, [%cpu + " << offsetof(CpuState, cycles)  << "]; add.u64 %t0, %t0, %tot_insns; st.global.u64 [%cpu + " << offsetof(CpuState, cycles)  << "], %t0;\n"
       << "  ret;\n}\n";
    return ss.str();
}

// Async background compiler for V2 Zero-Stack Direct-PTX Fallback (DEFAULT ON in MIMD!)
struct V2FallbackState {
    std::mutex            mtx;
    std::atomic<bool>     started{false};
    std::atomic<bool>     cubin_ready{false};
    std::atomic<bool>     failed{false};
    std::vector<uint8_t>  cubin;
    CUmodule              mod = nullptr;
    CUfunction            fn  = nullptr;
    std::atomic<CUfunction> fn_atomic{nullptr};
    bool                  disabled = false;

    void maybe_start_async() {
        if (started.exchange(true, std::memory_order_acq_rel)) return;
        if (std::getenv("GPUVM_NO_V2_FALLBACK")) {
            disabled = true;
            failed.store(true, std::memory_order_release);
            return;
        }
        std::thread([this]() {
            cudaDeviceProp prop{};
            int sm_maj = 8, sm_min = 6;
            if (cudaGetDeviceProperties(&prop, 0) == cudaSuccess && prop.major > 0) {
                sm_maj = prop.major;
                sm_min = prop.minor;
            }
            std::string gpu_name_opt = "--gpu-name=sm_" + std::to_string(sm_maj) + std::to_string(sm_min);
            std::string ptx = build_v2_ptx_fallback(sm_maj, sm_min);
            nvPTXCompilerHandle comp = nullptr;
            if (nvPTXCompilerCreate(&comp, ptx.size(), ptx.c_str()) != NVPTXCOMPILE_SUCCESS) {
                failed.store(true, std::memory_order_release);
                return;
            }
            bool verbose = (std::getenv("GPUVM_V2_LOG") != nullptr);
            const char* opt_env = std::getenv("GPUVM_V2_OPT");
            std::string opt_flag = (opt_env && opt_env[0]) ? (std::string("--opt-level=") + opt_env) : "--opt-level=1";
            const char* opts_q[] = {gpu_name_opt.c_str(), opt_flag.c_str()};
            const char* opts_v[] = {gpu_name_opt.c_str(), opt_flag.c_str(), "--verbose"};
            nvPTXCompileResult cr = nvPTXCompilerCompile(comp, verbose ? 3 : 2, verbose ? opts_v : opts_q);
            if (cr != NVPTXCOMPILE_SUCCESS) {
                size_t esz = 0; nvPTXCompilerGetErrorLogSize(comp, &esz);
                if (esz > 0) {
                    std::string err(esz, '\0');
                    nvPTXCompilerGetErrorLog(comp, &err[0]);
                    fprintf(stderr, "[FallbackV2] PTX compile error:\n%s\n", err.c_str());
                }
                nvPTXCompilerDestroy(&comp);
                failed.store(true, std::memory_order_release);
                return;
            }
            if (verbose) {
                size_t isz = 0; nvPTXCompilerGetInfoLogSize(comp, &isz);
                if (isz > 0) {
                    std::string info(isz, '\0');
                    nvPTXCompilerGetInfoLog(comp, &info[0]);
                    fprintf(stderr, "[FallbackV2] ptxas info:\n%s\n", info.c_str());
                }
            }
            size_t csz = 0;
            nvPTXCompilerGetCompiledProgramSize(comp, &csz);
            {
                std::lock_guard<std::mutex> lk(mtx);
                cubin.resize(csz);
                nvPTXCompilerGetCompiledProgram(comp, cubin.data());
            }
            nvPTXCompilerDestroy(&comp);
            cubin_ready.store(true, std::memory_order_release);
        }).detach();
    }

    CUfunction get_fn() {
        CUfunction cached = fn_atomic.load(std::memory_order_acquire);
        if (cached) return cached;
        if (failed.load(std::memory_order_acquire)) return nullptr;
        maybe_start_async();
        if (!cubin_ready.load(std::memory_order_acquire)) return nullptr;
        std::lock_guard<std::mutex> lk(mtx);
        if (fn) return fn;
        if (!mod && !cubin.empty()) {
            if (cuModuleLoadData(&mod, cubin.data()) == CUDA_SUCCESS && mod) {
                if (cuModuleGetFunction(&fn, mod, "kernel_fallback_v2_ptx") != CUDA_SUCCESS) {
                    cuModuleUnload(mod); mod = nullptr; fn = nullptr;
                    failed.store(true, std::memory_order_release);
                } else {
                    fn_atomic.store(fn, std::memory_order_release);
                }
            } else {
                failed.store(true, std::memory_order_release);
            }
        }
        return fn;
    }
};

static V2FallbackState g_v2_fb;

// Host wrapper defined in engine_arch_c.cu for SIMT Hive-Mind PC compaction
void launch_hive_compact(VmState* d_vm, cudaStream_t stream);

void init_arch_d_fallback_async() {
    g_v2_fb.maybe_start_async();
}

bool is_arch_d_v2_ready() {
    return g_v2_fb.get_fn() != nullptr;
}

void launch_arch_d_compact(VmState* d_vm, cudaStream_t stream) {
    launch_hive_compact(d_vm, stream);
}

void launch_arch_d_slow_bridge(VmState* d_vm, uint32_t num_cpus, cudaStream_t stream) {
    uint32_t wpb = (num_cpus > 328) ? 2u : 1u;
    uint32_t blocks = (num_cpus + wpb - 1u) / wpb;
    uint32_t threads = wpb * 32u;
    kernel_arch_d_slow_bridge<<<blocks, threads, 0, stream>>>(d_vm);
}

void launch_arch_d_fallback(VmState* d_vm, uint32_t num_cpus, uint32_t max_steps,
                            bool simt_mode, cudaStream_t stream, bool run_inline_bridge) {
    if (simt_mode) {
        uint32_t threads = 32;
        uint32_t blocks = (num_cpus + threads - 1u) / threads;
        kernel_arch_d_fallback<<<blocks, threads, 0, stream>>>(d_vm, max_steps, 1u);
    } else {
        uint32_t wpb = (num_cpus > 328) ? 2u : 1u;
        uint32_t blocks = (num_cpus + wpb - 1u) / wpb;
        uint32_t threads = wpb * 32u;
        CUfunction v2 = g_v2_fb.get_fn();
        if (v2) {
            void* params[2] = { (void*)&d_vm, (void*)&max_steps };
            cuLaunchKernel(v2, blocks, 1, 1, threads, 1, 1, 0, (CUstream)stream, params, nullptr);
            if (run_inline_bridge) {
                kernel_arch_d_slow_bridge<<<blocks, threads, 0, stream>>>(d_vm);
            }
        } else {
            kernel_arch_d_fallback<<<blocks, threads, 0, stream>>>(d_vm, max_steps, 0u);
        }
    }
}

} // namespace gpuvm
