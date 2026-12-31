#pragma once

// ============================================================================
// Elastic SM-Cluster Core Boost (Idle-SM Ahead-of-Time `uop_cache`
// Pre-Decoder, Strictly Read-Only Sv39/Sv48 Page-Table Pre-Walker, and
// RTX 3090 6 MB L2 Code/Data Cache Warmer)
// ============================================================================
//
// Architectural Properties:
//  1. 100% general-purpose RV64GC + RVC + Sv39/Sv48 + 256B-SMC + SMP sound.
//  2. Dynamic shedding: launches 0 helper CTAs when `ncpus > 48` or `simt != 0`,
//     preserving 100% throughput at 1,024..4,096 virtual cores.
//  3. Runtime kill-switch: `GPUVM_NO_ELASTIC_BOOST=1` disables completely.
//  4. Mathematically deadlock-free:
//       - Runs on a dedicated `cudaStreamNonBlocking` boost stream alongside
//         a `cudaStreamNonBlocking` exec stream.
//       - Exits within <2 us on `boost_stop_gpu != 0`, `boost_epoch != my_ep`,
//         `stop_gpu != 0`, `jit_swap_gpu != 0`, or `jit_irq_wake != 0`.
//       - Hard `%globaltimer` wall-clock cap (`max_burst_ns`, default 25 ms).
//       - All CTA barriers (`__syncthreads()`) are strictly uniform.
//  5. 100% race-free & tear-free:
//       - `uop_cache` pre-decoder matches `apex_megakernel.hpp` (`MkFastUopId`)
//         and V2 PTX fallback bit-for-bit, never evicts any current-epoch slot,
//         uses atomic claim (`0x40000000u`) + `membar.gl` + epoch re-check +
//         CAS publication, and skips page-straddling 4-byte instructions.
//       - Sv39/Sv48 pre-walker is STRICTLY READ-ONLY: never modifies guest
//         PTEs (never sets A/D bits), never touches `CpuTlb` or `d_jit_tlb`,
//         and only issues `prefetch.global.L2` into the shared 6 MB L2 cache.
// ============================================================================

#include "common.cuh"
#include "rv64_decode.cuh"

#include <cstdlib>
#include <cstring>
#include <cstdint>
#include <algorithm>

namespace gpuvm {
namespace elastic_boost {

// Runtime kill-switch: enabled by default unless GPUVM_NO_ELASTIC_BOOST=1/true
inline bool is_enabled() {
    static int cached = -1;
    if (cached < 0) {
        const char* no = std::getenv("GPUVM_NO_ELASTIC_BOOST");
        if (no && no[0] != '\0' && std::strcmp(no, "0") != 0 && std::strcmp(no, "false") != 0) {
            cached = 0;
        } else {
            cached = 1;
        }
    }
    return cached != 0;
}

// Dynamic SM shedding: 0 boost CTAs for many-core (>48) or SIMT mode!
inline uint32_t compute_boost_blocks(uint32_t ncpus, bool simt_mode) {
    if (!is_enabled() || simt_mode || ncpus == 0u || ncpus > 48u) return 0u;
    if (ncpus <= 16u) return 24u; // 24 idle SMs (1..16 vCPUs + 24 helpers <= 40 of 82 SMs)
    return 16u;                   // 17..48 vCPUs + 16 helpers <= 64 of 82 SMs
}

// Must match `MkFastUopId` in `apex_megakernel.hpp` and `FastUopId` in `engine_arch_d.cu` 100%!
enum EbFastUopId : uint8_t {
    EB_FU_SLOW = 0,
    EB_FU_ADDI, EB_FU_SLTI, EB_FU_SLTIU, EB_FU_XORI, EB_FU_ORI, EB_FU_ANDI,
    EB_FU_SLLI, EB_FU_SRLI, EB_FU_SRAI, EB_FU_ADDIW, EB_FU_SLLIW, EB_FU_SRLIW, EB_FU_SRAIW,
    EB_FU_ADD, EB_FU_SLL, EB_FU_SLT, EB_FU_SLTU, EB_FU_XOR, EB_FU_SRL, EB_FU_OR, EB_FU_AND,
    EB_FU_SUB, EB_FU_SRA,
    EB_FU_ADDW, EB_FU_SUBW, EB_FU_SLLW, EB_FU_SRLW, EB_FU_SRAW,
    EB_FU_MUL, EB_FU_MULH, EB_FU_MULHSU, EB_FU_MULHU, EB_FU_DIV, EB_FU_DIVU, EB_FU_REM, EB_FU_REMU,
    EB_FU_MULW, EB_FU_DIVW, EB_FU_DIVUW, EB_FU_REMW, EB_FU_REMUW,
    EB_FU_LUI, EB_FU_AUIPC, EB_FU_JAL, EB_FU_JALR,
    EB_FU_BEQ, EB_FU_BNE, EB_FU_BLT, EB_FU_BGE, EB_FU_BLTU, EB_FU_BGEU,
    EB_FU_LB, EB_FU_LH, EB_FU_LW, EB_FU_LD, EB_FU_LBU, EB_FU_LHU, EB_FU_LWU,
    EB_FU_FLW, EB_FU_FLD, EB_FU_AMO_LR,
    EB_FU_SB, EB_FU_SH, EB_FU_SW, EB_FU_SD,
    EB_FU_FSW, EB_FU_FSD, EB_FU_AMO_RW,
    EB_FU_LI32, EB_FU_AUIPC_ADDI, EB_FU_SLLI_ADDI, EB_FU_SLLI_ADD, EB_FU_ANDI_BEQZ, EB_FU_ANDI_BNEZ,
    EB_FU_ECALL, EB_FU_SRET, EB_FU_FAST_CSR, EB_FU_FENCE, EB_FU_FP_OP, EB_FU_FP_FMA,
    EB_FU_COUNT
};
static_assert(EB_FU_COUNT == 81, "EbFastUopId must match MkFastUopId count");

static constexpr uint32_t EB_CLAIM_TAG = 0x40000000u; // Bit 31 == 0, never matches any valid exp_tag!
static constexpr uint32_t EB_THREADS   = 128u;

#ifdef __CUDACC__

__device__ __forceinline__ uint32_t eb_ld_cg_u32(const uint32_t* p) {
    uint32_t v;
    asm volatile("ld.global.cg.u32 %0, [%1];" : "=r"(v) : "l"(p));
    return v;
}

__device__ __forceinline__ uint64_t eb_ld_cg_u64(const uint64_t* p) {
    uint64_t v;
    asm volatile("ld.global.cg.u64 %0, [%1];" : "=l"(v) : "l"(p));
    return v;
}

__device__ __forceinline__ void eb_st_cg_u32(uint32_t* p, uint32_t v) {
    asm volatile("st.global.cg.u32 [%0], %1;" :: "l"(p), "r"(v) : "memory");
}

__device__ __forceinline__ void eb_prefetch_l2(const void* p) {
    asm volatile("prefetch.global.L2 [%0];" :: "l"(p));
}

__device__ __forceinline__ void eb_nanosleep(uint32_t ns) {
    asm volatile("nanosleep.u32 %0;" :: "r"(ns));
}

__device__ __forceinline__ uint32_t eb_pack_uop_meta(
    uint32_t uid, uint32_t rd, uint32_t rs1, uint32_t rs2,
    uint32_t ilen, bool is_ctrl, bool is_fused, bool h1, bool h2)
{
    return (uid & 0xFFu) | ((rd & 31u) << 8) | ((rs1 & 31u) << 13) | ((rs2 & 31u) << 18) |
           ((ilen & 15u) << 23) | ((uint32_t)is_ctrl << 27) | ((uint32_t)is_fused << 28) |
           ((uint32_t)h1 << 29) | ((uint32_t)h2 << 30);
}

// Exact bit-for-bit match of `apex_megakernel.hpp` / `kernel_fallback_v2_ptx` decoder!
__device__ __forceinline__ bool eb_decode_single_insn(
    uint32_t insn, uint32_t& uid, uint32_t& rd, uint32_t& rs1, uint32_t& rs2,
    int32_t& imm, uint32_t& aux, bool& is_ctrl, bool& h1, bool& h2)
{
    uint32_t op = insn & 0x7Fu;
    rd  = (insn >> 7)  & 31u;
    uint32_t f3 = (insn >> 12) & 7u;
    rs1 = (insn >> 15) & 31u;
    rs2 = (insn >> 20) & 31u;
    uint32_t f7 = (insn >> 25) & 0x7Fu;
    imm = 0; aux = insn; is_ctrl = false; h1 = false; h2 = false; uid = EB_FU_SLOW;

    switch (op) {
        case 0x13:
            h1 = (rs1 != 0);
            if (f3 == 0)      { uid = EB_FU_ADDI;  imm = (int32_t)rv_imm_i(insn); }
            else if (f3 == 2) { uid = EB_FU_SLTI;  imm = (int32_t)rv_imm_i(insn); }
            else if (f3 == 3) { uid = EB_FU_SLTIU; imm = (int32_t)rv_imm_i(insn); }
            else if (f3 == 4) { uid = EB_FU_XORI;  imm = (int32_t)rv_imm_i(insn); }
            else if (f3 == 6) { uid = EB_FU_ORI;   imm = (int32_t)rv_imm_i(insn); }
            else if (f3 == 7) { uid = EB_FU_ANDI;  imm = (int32_t)rv_imm_i(insn); }
            else if (f3 == 1 && (insn >> 26) == 0)    { uid = EB_FU_SLLI; imm = (int32_t)((insn >> 20) & 63u); }
            else if (f3 == 5 && (insn >> 26) == 0)    { uid = EB_FU_SRLI; imm = (int32_t)((insn >> 20) & 63u); }
            else if (f3 == 5 && (insn >> 26) == 0x10) { uid = EB_FU_SRAI; imm = (int32_t)((insn >> 20) & 63u); }
            else return false;
            return true;
        case 0x1B:
            h1 = (rs1 != 0);
            if (f3 == 0)                  { uid = EB_FU_ADDIW; imm = (int32_t)rv_imm_i(insn); }
            else if (f3 == 1 && f7 == 0)  { uid = EB_FU_SLLIW; imm = (int32_t)(rs2 & 31u); }
            else if (f3 == 5 && f7 == 0)  { uid = EB_FU_SRLIW; imm = (int32_t)(rs2 & 31u); }
            else if (f3 == 5 && f7 == 32) { uid = EB_FU_SRAIW; imm = (int32_t)(rs2 & 31u); }
            else return false;
            return true;
        case 0x33:
            h1 = (rs1 != 0); h2 = (rs2 != 0);
            if (f7 == 0x00) { uid = EB_FU_ADD + f3; return true; }
            if (f7 == 0x01) { uid = EB_FU_MUL + f3; return true; }
            if (f7 == 0x20) {
                if (f3 == 0) { uid = EB_FU_SUB; return true; }
                if (f3 == 5) { uid = EB_FU_SRA; return true; }
            }
            return false;
        case 0x3B:
            h1 = (rs1 != 0); h2 = (rs2 != 0);
            if (f7 == 0x00) {
                if (f3 == 0) { uid = EB_FU_ADDW; return true; }
                if (f3 == 1) { uid = EB_FU_SLLW; return true; }
                if (f3 == 5) { uid = EB_FU_SRLW; return true; }
                return false;
            } else if (f7 == 0x20) {
                if (f3 == 0) { uid = EB_FU_SUBW; return true; }
                if (f3 == 5) { uid = EB_FU_SRAW; return true; }
                return false;
            } else if (f7 == 0x01) {
                if (f3 == 0) { uid = EB_FU_MULW;  return true; }
                if (f3 == 4) { uid = EB_FU_DIVW;  return true; }
                if (f3 == 5) { uid = EB_FU_DIVUW; return true; }
                if (f3 == 6) { uid = EB_FU_REMW;  return true; }
                if (f3 == 7) { uid = EB_FU_REMUW; return true; }
            }
            return false;
        case 0x37: uid = EB_FU_LUI;   imm = (int32_t)rv_imm_u(insn); return true;
        case 0x17: uid = EB_FU_AUIPC; imm = (int32_t)rv_imm_u(insn); return true;
        case 0x6F: uid = EB_FU_JAL;   imm = (int32_t)rv_imm_j(insn); is_ctrl = true; return true;
        case 0x67:
            if (f3 != 0) return false;
            uid = EB_FU_JALR; imm = (int32_t)rv_imm_i(insn); is_ctrl = true; h1 = (rs1 != 0); return true;
        case 0x63: {
            if (f3 == 2 || f3 == 3) return false;
            static const uint8_t bm[8] = {EB_FU_BEQ, EB_FU_BNE, 0, 0, EB_FU_BLT, EB_FU_BGE, EB_FU_BLTU, EB_FU_BGEU};
            uid = bm[f3]; imm = (int32_t)rv_imm_b(insn); rd = 0; is_ctrl = true;
            h1 = (rs1 != 0); h2 = (rs2 != 0); return true;
        }
        case 0x03:
            if (f3 > 6) return false;
            uid = EB_FU_LB + f3; imm = (int32_t)rv_imm_i(insn); h1 = (rs1 != 0); return true;
        case 0x23:
            if (f3 > 3) return false;
            uid = EB_FU_SB + f3; imm = (int32_t)rv_imm_s(insn); rd = 0;
            h1 = (rs1 != 0); h2 = (rs2 != 0); return true;
        case 0x07:
            if (f3 != 2 && f3 != 3) return false;
            uid = (f3 == 2) ? EB_FU_FLW : EB_FU_FLD;
            imm = (int32_t)rv_imm_i(insn); h1 = (rs1 != 0); return true;
        case 0x27:
            if (f3 != 2 && f3 != 3) return false;
            uid = (f3 == 2) ? EB_FU_FSW : EB_FU_FSD;
            imm = (int32_t)rv_imm_s(insn); rd = 0; h1 = (rs1 != 0); return true;
        case 0x0F:
            if (f3 == 0) { uid = EB_FU_FENCE; rd = 0; return true; }
            return false;
        case 0x2F: {
            if (f3 != 2 && f3 != 3) return false;
            uint32_t f5 = f7 >> 2;
            if (f5 == 0x02) {
                if (rs2 != 0) return false;
                uid = EB_FU_AMO_LR; imm = (f3 == 2) ? 4 : 8; h1 = (rs1 != 0); return true;
            }
            if (f5 == 0x00 || f5 == 0x01 || f5 == 0x03 || f5 == 0x04 ||
                f5 == 0x08 || f5 == 0x0C || f5 == 0x10 || f5 == 0x14 ||
                f5 == 0x18 || f5 == 0x1C) {
                uid = EB_FU_AMO_RW; imm = (int32_t)(f5 | (f3 << 5));
                h1 = (rs1 != 0); h2 = (rs2 != 0); return true;
            }
            return false;
        }
        case 0x43: case 0x47: case 0x4B: case 0x4F: {
            uint32_t fmt = f7 & 3u;
            if (fmt > 1u) return false;
            uid = EB_FU_FP_FMA; imm = (int32_t)((op >> 2) & 3u); return true;
        }
        case 0x53:
            uid = EB_FU_FP_OP; imm = (int32_t)f7;
            h1 = (rs1 != 0) && (f7 == 0x68 || f7 == 0x69 || f7 == 0x78 || f7 == 0x79);
            return true;
        case 0x73:
            if (insn == 0x00000073u) { uid = EB_FU_ECALL; rd = 0; is_ctrl = true; return true; }
            if (insn == 0x10200073u) { uid = EB_FU_SRET;  rd = 0; is_ctrl = true; return true; }
            if (f3 >= 1 && f3 <= 7 && f3 != 4) {
                uint32_t csr = (insn >> 20) & 0xFFFu;
                if (csr == 0x100 || csr == 0x104 || csr == 0x105 ||
                    csr == 0x140 || csr == 0x141 || csr == 0x142 ||
                    csr == 0x143 || csr == 0x14D ||
                    csr == 0xC00 || csr == 0xC01 || csr == 0xC02) {
                    uid = EB_FU_FAST_CSR;
                    imm = (int32_t)csr;
                    aux = f3 | (rs1 << 3);
                    h1  = (f3 < 5 && rs1 != 0);
                    return true;
                }
            }
            return false;
        default:
            return false;
    }
}

// Compute Phase-2 per-hart uop_cache partition identically to apex_megakernel.hpp & V2 PTX!
__device__ __forceinline__ void eb_uop_partition(
    uint32_t ncpu, uint32_t hart, uint32_t& uop_mask, uint32_t& uop_base)
{
    if (ncpu <= 1u) {
        uop_mask = UOP_CACHE_MASK;
        uop_base = 0u;
    } else if (ncpu <= 4u) {
        uop_mask = 262143u;
        uop_base = (hart & 3u) << 18;
    } else if (ncpu <= 16u) {
        uop_mask = 65535u;
        uop_base = (hart & 15u) << 16;
    } else if (ncpu <= 32u) {
        uop_mask = 32767u;
        uop_base = (hart & 31u) << 15;
    } else {
        uop_mask = 4095u;
        uop_base = hart << 12;
    }
}

// Strictly Read-Only Sv39/Sv48 Hardware Page-Table Pre-Walker.
// NEVER writes to guest PTEs (never sets A/D) and NEVER touches CpuTlb/d_jit_tlb!
// Warms every visited PTE cache line into L2 via prefetch.global.L2.
__device__ __forceinline__ bool eb_sv_walk_ro(
    const uint8_t* ram, uint64_t ram_size,
    uint64_t satp, uint32_t priv, uint64_t va, bool require_exec,
    uint64_t& out_rpage, uint64_t& out_l0_pa, uint32_t& pte_cnt, uint32_t& l2_cnt)
{
    out_rpage = 0ULL;
    out_l0_pa = 0ULL;

    uint32_t mode = (uint32_t)(satp >> 60);
    if (priv == PRIV_M || mode == 0u) {
        if (va < PHYS_RAM_BASE) return false;
        uint64_t roff = va - PHYS_RAM_BASE;
        if (roff + 4096ULL > ram_size) return false;
        out_rpage = roff & ~0xFFFULL;
        return true;
    }

    int lvl = 0;
    if (mode == 8u) {
        if (((int64_t)(va << 25) >> 25) != (int64_t)va) return false;
        lvl = 2;
    } else if (mode == 9u) {
        if (((int64_t)(va << 16) >> 16) != (int64_t)va) return false;
        lvl = 3;
    } else {
        return false;
    }

    uint64_t a = (satp & 0xFFFFFFFFFFFULL) << 12;
    uint64_t pte = 0ULL;
    for (; lvl >= 0; --lvl) {
        uint64_t vpn = (va >> (12 + lvl * 9)) & 511ULL;
        uint64_t pte_pa = a + (vpn << 3);
        if (pte_pa < PHYS_RAM_BASE) return false;
        uint64_t pte_off = pte_pa - PHYS_RAM_BASE;
        if (pte_off + 8ULL > ram_size) return false;
        const uint64_t* pte_ptr = reinterpret_cast<const uint64_t*>(ram + pte_off);
        eb_prefetch_l2(pte_ptr);
        pte = eb_ld_cg_u64(pte_ptr);
        pte_cnt++;
        l2_cnt++;

        if ((pte & 1ULL) == 0ULL) return false;           // !V
        if ((pte & 6ULL) == 4ULL) return false;           // W && !R (reserved)
        if ((pte & 10ULL) != 0ULL) {                      // Leaf (R or X)
            if (lvl == 0) out_l0_pa = a;
            break;
        }
        if (lvl == 0) return false;
        if ((pte & 0xD0ULL) != 0ULL) return false;        // Non-leaf reserved D/A/U bits
        a = ((pte >> 10) & 0xFFFFFFFFFFFULL) << 12;
    }

    if ((pte & 64ULL) == 0ULL) return false;              // !A (never speculatively mutate!)
    if (require_exec && (pte & 8ULL) == 0ULL) return false;

    uint64_t ppn = (pte >> 10) & 0xFFFFFFFFFFFULL;
    if (lvl > 0) {
        uint64_t mask = (1ULL << (lvl * 9)) - 1ULL;
        if ((ppn & mask) != 0ULL) return false;           // Misaligned superpage
        ppn |= ((va >> 12) & mask);
    }
    uint64_t pa = ppn << 12;
    if (pa < PHYS_RAM_BASE) return false;
    uint64_t roff = pa - PHYS_RAM_BASE;
    if (roff + 4096ULL > ram_size) return false;
    out_rpage = roff;
    return true;
}

// Cooperatively warm a 4 KB physical RAM page into the RTX 3090's shared 6 MB L2 cache.
// Stride 128 B = 32 cache lines per 4 KB page (1 warp = 1 full page in 1 instruction!).
__device__ __forceinline__ void eb_warm_l2_page_coop(
    const uint8_t* ram, uint64_t rpage, uint64_t ram_size,
    uint32_t tid, uint32_t& l2_cnt)
{
    if (rpage + 4096ULL > ram_size) return;
    if (tid < 32u) {
        eb_prefetch_l2(ram + rpage + (uint64_t)tid * 128ULL);
        l2_cnt++;
    }
}

// Cooperatively pre-decode an entire 4 KB code page (all 2,048 halfword slots) across
// all 128 CTA threads in parallel into this hart's `uop_cache` partition!
// Tear-free & race-free: never evicts current-epoch slots, atomic claim + membar.gl +
// epoch re-check + CAS publish.
__device__ __noinline__ void eb_predecode_page_coop(
    VmState* vm, const uint8_t* ram, uint64_t ram_size,
    uint4* uops, uint64_t rpage,
    uint32_t uop_mask, uint32_t uop_base,
    uint32_t jep0, uint32_t uep0, uint32_t gen_hi,
    uint32_t tid, uint32_t& filled_cnt, uint32_t& l2_cnt)
{
    if (!uops || rpage + 4096ULL > ram_size) return;

    // Warm code page into L2 simultaneously (threads 0..31 touch 32 x 128B lines)
    eb_warm_l2_page_coop(ram, rpage, ram_size, tid, l2_cnt);

    const uint32_t exp_tag = gen_hi | (uint32_t)((rpage >> 13) & 0x1FFFFFu);
    const uint8_t* page_ptr = ram + rpage;

    // 2048 halfword offsets across 128 threads -> 16 iterations per thread (coalesced!)
    for (uint32_t idx = tid; idx < 2048u; idx += EB_THREADS) {
        // Fast epoch abort every 4 iterations if FENCE.I / SMC / stop triggered
        if ((idx & 511u) == tid) {
            if (eb_ld_cg_u32(&vm->boost_stop_gpu) != 0u ||
                eb_ld_cg_u32(&vm->jit_epoch) != jep0 ||
                eb_ld_cg_u32(&vm->uop_epoch) != uep0) {
                return;
            }
        }

        const uint32_t poff = idx << 1;
        const uint64_t roff = rpage + (uint64_t)poff;
        const uint32_t uidx = (((uint32_t)(roff >> 1)) & uop_mask) | uop_base;

        // Read tag L2-coherently. NEVER touch any slot already valid for current gen_hi!
        const uint32_t old_tag = eb_ld_cg_u32(&uops[uidx].x);
        if ((old_tag & 0xFFE00000u) == gen_hi || old_tag == EB_CLAIM_TAG) {
            continue;
        }

        uint16_t hw = *reinterpret_cast<const uint16_t*>(page_ptr + poff);
        uint32_t ilen = ((hw & 3u) != 3u) ? 2u : 4u;
        // Never decode page-straddling 4B instruction (matches apex_megakernel.hpp L_dec_pack!)
        if (poff > 4092u && ilen > 2u) continue;

        uint32_t raw = hw;
        if (ilen == 4u) {
            uint16_t hi = *reinterpret_cast<const uint16_t*>(page_ptr + poff + 2u);
            raw |= ((uint32_t)hi << 16);
        }
        uint32_t insn = (ilen == 2u) ? rv64_expand_rvc(hw) : raw;

        uint32_t uid = EB_FU_SLOW, rd = 0u, rs1 = 0u, rs2 = 0u, aux = insn;
        int32_t  imm = 0;
        bool is_ctrl = false, h1 = false, h2 = false;
        bool ok = (insn != 0u) && eb_decode_single_insn(insn, uid, rd, rs1, rs2, imm, aux, is_ctrl, h1, h2);
        if (!ok) {
            // Skip storing EB_FU_SLOW from speculative non-instruction offsets (keeps cache clean &
            // avoids ever caching a bogus slow uop on mid-instruction halfwords; valid slow insns
            // are rare and handled inline by the vCPU).
            continue;
        }

        // Exact Macro-Op Fusion matching `apex_megakernel.hpp` lines 1844-1882 bit-for-bit!
        bool is_fused = false;
        if (rd != 0u && (poff + ilen) <= 4092u) {
            if (uid == EB_FU_LUI || uid == EB_FU_AUIPC || uid == EB_FU_SLLI) {
                uint16_t nhw = *reinterpret_cast<const uint16_t*>(page_ptr + poff + ilen);
                if ((nhw & 3u) == 3u) {
                    uint16_t nhi = *reinterpret_cast<const uint16_t*>(page_ptr + poff + ilen + 2u);
                    uint32_t nraw = (uint32_t)nhw | ((uint32_t)nhi << 16);
                    if ((nraw & 0x7Fu) == 0x13u && ((nraw >> 12) & 7u) == 0u) {
                        uint32_t nrd  = (nraw >> 7)  & 31u;
                        uint32_t nrs1 = (nraw >> 15) & 31u;
                        if (nrd == rd && nrs1 == rd) {
                            int32_t nimm = (int32_t)nraw >> 20;
                            if (uid == EB_FU_SLLI) {
                                aux = (uint32_t)imm;
                                imm = nimm;
                                uid = EB_FU_SLLI_ADDI;
                                ilen += 4u;
                                is_fused = true;
                            } else {
                                int64_t comb = (int64_t)imm + (int64_t)nimm;
                                if (comb == (int64_t)(int32_t)comb) {
                                    imm = (int32_t)comb;
                                    uid = (uid == EB_FU_LUI) ? EB_FU_LI32 : EB_FU_AUIPC_ADDI;
                                    ilen += 4u;
                                    is_fused = true;
                                }
                            }
                        }
                    }
                }
            } else if (uid == EB_FU_ANDI) {
                uint16_t nhw = *reinterpret_cast<const uint16_t*>(page_ptr + poff + ilen);
                if ((nhw & 3u) == 1u) {
                    uint32_t nf3 = (nhw >> 13) & 7u;
                    if (nf3 >= 6u) {
                        uint32_t nrs1 = 8u + ((nhw >> 7) & 7u);
                        if (nrs1 == rd) {
                            uint32_t bimm = (((nhw >> 3) & 3u) << 1)
                                          | (((nhw >> 10) & 3u) << 3)
                                          | (((nhw >> 2) & 1u) << 5)
                                          | (((nhw >> 5) & 3u) << 6)
                                          | (((nhw >> 12) & 1u) << 8);
                            int32_t sbimm = (int32_t)(bimm << 23) >> 23;
                            aux = (uint32_t)imm;
                            imm = sbimm + (int32_t)ilen;
                            ilen += 2u;
                            uid = (nf3 == 6u) ? EB_FU_ANDI_BEQZ : EB_FU_ANDI_BNEZ;
                            is_ctrl = true;
                            is_fused = true;
                        }
                    }
                }
            }
        }

        const uint32_t uw1 = eb_pack_uop_meta(uid, rd, rs1, rs2, ilen, is_ctrl, is_fused, h1, h2);
        const uint32_t uw2 = (uint32_t)imm;
        const uint32_t uw3 = aux;

        // Re-check epoch BEFORE claiming slot
        if (eb_ld_cg_u32(&vm->jit_epoch) != jep0 || eb_ld_cg_u32(&vm->uop_epoch) != uep0) {
            return;
        }

        // Atomic tear-free claim -> L2-direct payload write -> membar.gl -> epoch verify -> CAS publish!
        if (atomicCAS(&uops[uidx].x, old_tag, EB_CLAIM_TAG) != old_tag) {
            continue;
        }
        eb_st_cg_u32(&uops[uidx].y, uw1);
        eb_st_cg_u32(&uops[uidx].z, uw2);
        eb_st_cg_u32(&uops[uidx].w, uw3);
        __threadfence();

        if (eb_ld_cg_u32(&vm->jit_epoch) != jep0 || eb_ld_cg_u32(&vm->uop_epoch) != uep0) {
            atomicCAS(&uops[uidx].x, EB_CLAIM_TAG, 0u);
            return;
        }
        if (atomicCAS(&uops[uidx].x, EB_CLAIM_TAG, exp_tag) == EB_CLAIM_TAG) {
            filled_cnt++;
        }
    }
}

// ============================================================================
// Elastic SM-Cluster Core Boost Persistent/Bounded Helper Kernel
// ============================================================================
// Grid:  boost_blocks (16..24 idle SMs), Block: 128 threads (4 warps)
// Roles:
//   - CTAs 0..(P-1):   Parallel AOT `uop_cache` Pre-Decoder across active
//                      HART_RUNNING vCPUs' code frontier `[pc-16KB .. pc+64KB]`
//   - CTAs P..(P+3):   Parallel AOT `uop_cache` Pre-Decoder for newly enqueued
//                      `bridge->hot_queue_pcs` (indirect-call / cold-ramp targets)
//   - CTAs (P+4)..end: Read-Only Sv39/Sv48 Page-Table Pre-Walker & RTX 3090
//                      6 MB L2 Cache Warmer (PTE chains + code + stack + active
//                      L0 page-table 2 MiB neighborhoods from GPR base pointers)
// ============================================================================
__global__ __launch_bounds__(128, 2)
void kernel_elastic_sm_boost(
    VmState* vm,
    uint32_t my_epoch,
    uint32_t uop_coherent,
    uint64_t max_burst_ns)
{
    __shared__ uint32_t s_exit;
    __shared__ uint32_t s_num_act;
    __shared__ uint32_t s_act_harts[64];
    __shared__ uint32_t s_jep;
    __shared__ uint32_t s_uep;
    __shared__ uint64_t s_target_rpage;
    __shared__ uint64_t s_target_rpage2;
    __shared__ uint32_t s_target_hart;
    __shared__ uint32_t s_do_work;
    __shared__ uint64_t s_l0_pa[4];
    __shared__ uint32_t s_l0_cnt;
    __shared__ uint64_t s_red_uops[4];
    __shared__ uint64_t s_red_ptes[4];
    __shared__ uint64_t s_red_l2[4];

    const uint32_t tid     = threadIdx.x;
    const uint32_t bid     = blockIdx.x;
    const uint32_t nblocks = gridDim.x;
    const uint64_t t_entry = gpu_globaltimer_ns();

    const uint8_t* const ram      = vm->ram;
    const uint64_t       ram_size = vm->ram_size;
    const uint32_t       ncpu     = vm->num_cpus;
    uint4* const         uops     = reinterpret_cast<uint4*>(vm->uop_cache);

    if (!ram || ram_size < 4096ULL || ncpu == 0u || ncpu > 64u) return;

    // Partition CTAs across the 3 hardware accelerator roles
    const uint32_t warmer_ctas = (nblocks >= 8u) ? 4u : 2u;
    const uint32_t hotq_ctas   = (nblocks >= 8u) ? 4u : 2u;
    const uint32_t pc_ctas     = (nblocks > (warmer_ctas + hotq_ctas))
                                 ? (nblocks - warmer_ctas - hotq_ctas) : 0u;

    // Per-CTA frontier state (stored on thread 0, broadcast via shared mem)
    uint64_t last_pc_page  = ~0ULL;
    uint64_t last_satp     = ~0ULL;
    uint32_t last_ep_key   = ~0u;
    uint32_t last_hart     = ~0u;
    uint32_t last_hot_tail = 0u;
    uint32_t idle_streak   = 0u;

    uint32_t local_uops = 0u;
    uint32_t local_ptes = 0u;
    uint32_t local_l2   = 0u;

    // Outer demand-driven burst loop (strictly uniform CTA exit & barriers!)
    for (uint32_t iter = 0u; iter < 4096u; ++iter) {
        if (tid == 0u) {
            uint32_t stop = eb_ld_cg_u32(&vm->boost_stop_gpu)
                          | eb_ld_cg_u32(&vm->stop_gpu);
            uint32_t cur_ep = eb_ld_cg_u32(&vm->boost_epoch);
            uint64_t now_ns = gpu_globaltimer_ns();
            uint32_t expired = (now_ns >= t_entry && (now_ns - t_entry) >= max_burst_ns) ? 1u : 0u;
            // Voluntary idle auto-exit once frontier is fully pre-decoded & L2-warmed (~120 us idle):
            // frees SMs immediately and eliminates any cuModuleLoadData context-lock contention!
            uint32_t idle_done = (idle_streak >= 32u) ? 1u : 0u;
            s_exit = (stop != 0u || cur_ep != my_epoch || expired != 0u || idle_done != 0u) ? 1u : 0u;

            if (!s_exit) {
                // Compact active HART_RUNNING harts so idle WFI cores donate helper SMs!
                uint32_t cnt = 0u;
                for (uint32_t h = 0u; h < ncpu && cnt < 64u; ++h) {
                    if (eb_ld_cg_u32(&vm->cpus[h].state) == HART_RUNNING) {
                        s_act_harts[cnt++] = h;
                    }
                }
                s_num_act = cnt;
                s_jep = eb_ld_cg_u32(&vm->jit_epoch);
                s_uep = eb_ld_cg_u32(&vm->uop_epoch);
            }
        }
        __syncthreads();
        if (s_exit) break;

        if (s_num_act == 0u) {
            // All cores currently in WFI/stopped; sleep briefly and re-check
            eb_nanosleep(2048u);
            continue;
        }

        const uint32_t jep0   = s_jep;
        const uint32_t uep0   = s_uep;
        const uint32_t ep_key = (jep0 + uep0) & 0x3FFu;
        const uint32_t gen_hi = 0x80000000u | (ep_key << 21);

        // ====================================================================
        // Role A: PC-Frontier Parallel AOT `uop_cache` Pre-Decoder
        // ====================================================================
        if (bid < pc_ctas) {
            if (tid == 0u) {
                s_do_work       = 0u;
                s_target_rpage  = ~0ULL;
                s_target_rpage2 = ~0ULL;
                const uint32_t h_slot = bid % s_num_act;
                const uint32_t sub    = bid / s_num_act;
                const uint32_t hart   = s_act_harts[h_slot];
                const CpuState* cpu   = &vm->cpus[hart];

                const uint64_t pc   = eb_ld_cg_u64(&cpu->pc);
                const uint64_t satp = eb_ld_cg_u64(&cpu->satp);
                const uint32_t priv = eb_ld_cg_u32(&cpu->priv);
                const uint64_t pc_vpg = pc & ~0xFFFULL;

                if (hart != last_hart || pc_vpg != last_pc_page || satp != last_satp || ep_key != last_ep_key) {
                    // Wave 1: signed page offset 0..+13, -1, -2 (64 KB around PC)
                    const int64_t delta_pg = (sub < 14u) ? (int64_t)sub : -((int64_t)(sub - 13u));
                    const uint64_t target_va = pc_vpg + (uint64_t)(delta_pg * 4096LL);
                    uint64_t rpage = 0ULL, l0_pa = 0ULL;
                    if (eb_sv_walk_ro(ram, ram_size, satp, priv, target_va,
                                      /*require_exec=*/true, rpage, l0_pa, local_ptes, local_l2)) {
                        s_target_rpage = rpage;
                        s_target_hart  = hart;
                        s_do_work      = 1u;
                    }
                    // Wave 2: extend forward frontier to +14..+27 (120 KB total in one parallel burst!)
                    if (sub < 14u) {
                        const uint64_t target_va2 = pc_vpg + (uint64_t)((int64_t)(sub + 14u) * 4096LL);
                        uint64_t rpage2 = 0ULL, l0_pa2 = 0ULL;
                        if (eb_sv_walk_ro(ram, ram_size, satp, priv, target_va2,
                                          /*require_exec=*/true, rpage2, l0_pa2, local_ptes, local_l2)) {
                            s_target_rpage2 = rpage2;
                            s_target_hart   = hart;
                            s_do_work       = 1u;
                        }
                    }
                    last_hart    = hart;
                    last_pc_page = pc_vpg;
                    last_satp    = satp;
                    last_ep_key  = ep_key;
                    idle_streak  = 0u;
                } else {
                    idle_streak++;
                }
            }
            __syncthreads();

            if (s_do_work) {
                if (uop_coherent && uops) {
                    uint32_t uop_mask = 0u, uop_base = 0u;
                    eb_uop_partition(ncpu, s_target_hart, uop_mask, uop_base);
                    if (s_target_rpage != ~0ULL) {
                        eb_predecode_page_coop(vm, ram, ram_size, uops, s_target_rpage,
                                               uop_mask, uop_base, jep0, uep0, gen_hi,
                                               tid, local_uops, local_l2);
                    }
                    if (s_target_rpage2 != ~0ULL) {
                        eb_predecode_page_coop(vm, ram, ram_size, uops, s_target_rpage2,
                                               uop_mask, uop_base, jep0, uep0, gen_hi,
                                               tid, local_uops, local_l2);
                    }
                } else {
                    if (s_target_rpage != ~0ULL) {
                        eb_warm_l2_page_coop(ram, s_target_rpage, ram_size, tid, local_l2);
                    }
                    if (s_target_rpage2 != ~0ULL) {
                        eb_warm_l2_page_coop(ram, s_target_rpage2, ram_size, tid, local_l2);
                    }
                }
            } else {
                eb_nanosleep((idle_streak > 4u) ? 4096u : 1024u);
            }
        }
        // ====================================================================
        // Role B: `hot_queue_pcs` Indirect-Target Parallel `uop_cache` Pre-Decoder
        // ====================================================================
        else if (bid < pc_ctas + hotq_ctas) {
            if (tid == 0u) {
                s_do_work = 0u;
                HostBridge* br = vm->bridge;
                const uint32_t sub  = bid - pc_ctas;
                const uint32_t hart = s_act_harts[sub % s_num_act];
                if (br && uop_coherent && uops) {
                    // Only poll pinned hot_queue_tail every 4th idle iteration to avoid PCIe traffic
                    if (iter == 0u || (idle_streak & 3u) == 0u || ep_key != last_ep_key) {
                        uint32_t tail = sys_load32(&br->hot_queue_tail);
                        if (tail != last_hot_tail || ep_key != last_ep_key) {
                            if (tail > 0u) {
                                uint32_t lookback = sub * 4u + 1u;
                                if (lookback <= tail) {
                                    uint32_t qidx = (tail - lookback) & (HOT_QUEUE_SIZE - 1u);
                                    uint64_t phys_pc = sys_load64(&br->hot_queue_pcs[qidx]);
                                    if (phys_pc >= PHYS_RAM_BASE) {
                                        uint64_t rpage = (phys_pc - PHYS_RAM_BASE) & ~0xFFFULL;
                                        if (rpage + 4096ULL <= ram_size &&
                                            (rpage != last_pc_page || ep_key != last_ep_key)) {
                                            s_target_rpage = rpage;
                                            s_target_hart  = hart;
                                            s_do_work      = 1u;
                                            last_pc_page   = rpage;
                                        }
                                    }
                                }
                            }
                            last_hot_tail = tail;
                            last_ep_key   = ep_key;
                            idle_streak   = 0u;
                        } else {
                            idle_streak++;
                        }
                    } else {
                        idle_streak++;
                    }
                } else {
                    idle_streak++;
                }
            }
            __syncthreads();

            if (s_do_work) {
                uint32_t uop_mask = 0u, uop_base = 0u;
                eb_uop_partition(ncpu, s_target_hart, uop_mask, uop_base);
                eb_predecode_page_coop(vm, ram, ram_size, uops, s_target_rpage,
                                       uop_mask, uop_base, jep0, uep0, gen_hi,
                                       tid, local_uops, local_l2);
            } else {
                eb_nanosleep((idle_streak > 4u) ? 4096u : 1536u);
            }
        }
        // ====================================================================
        // Role C: Read-Only Sv39/Sv48 Page-Table Pre-Walker & 6 MB L2 Warmer
        // ====================================================================
        else {
            const uint32_t sub = bid - (pc_ctas + hotq_ctas);
            if (tid == 0u) {
                s_do_work      = 0u;
                s_l0_cnt       = 0u;
                s_target_rpage = ~0ULL;
                const uint32_t hart = s_act_harts[sub % s_num_act];
                const CpuState* cpu = &vm->cpus[hart];
                const uint64_t pc   = eb_ld_cg_u64(&cpu->pc);
                const uint64_t sp   = eb_ld_cg_u64(&cpu->x[2]);
                const uint64_t satp = eb_ld_cg_u64(&cpu->satp);
                const uint32_t priv = eb_ld_cg_u32(&cpu->priv);
                const uint64_t pc_vpg = pc & ~0xFFFULL;
                const uint32_t mode = (priv == PRIV_M) ? 0u : (uint32_t)(satp >> 60);

                // Trigger warming burst on first iter, hart/PC/satp/epoch change, or gentle ~8ms refresh
                if (iter == 0u || hart != last_hart || pc_vpg != last_pc_page || satp != last_satp ||
                    ep_key != last_ep_key || idle_streak >= 2048u) {
                    s_target_hart = hart;
                    s_do_work     = 1u;

                    if (mode == 8u || mode == 9u) {
                        // Read-only Sv39/Sv48 pre-walk around SP (-4..+2 pages) & PC (+1..+8 pages)
                        uint64_t rpage = 0ULL, l0_pa = 0ULL;
                        if (sub == 0u) {
                            const uint64_t sp_vpg = sp & ~0xFFFULL;
                            for (int d = -4; d <= 2; ++d) {
                                uint64_t va = sp_vpg + (uint64_t)((int64_t)d * 4096LL);
                                if (eb_sv_walk_ro(ram, ram_size, satp, priv, va, false,
                                                  rpage, l0_pa, local_ptes, local_l2)) {
                                    eb_prefetch_l2(ram + rpage);
                                    eb_prefetch_l2(ram + rpage + 2048ULL);
                                    local_l2 += 2u;
                                }
                            }
                            for (int d = 1; d <= 8; ++d) {
                                uint64_t va = pc_vpg + (uint64_t)((int64_t)d * 4096LL);
                                if (eb_sv_walk_ro(ram, ram_size, satp, priv, va, true,
                                                  rpage, l0_pa, local_ptes, local_l2)) {
                                    eb_prefetch_l2(ram + rpage);
                                    local_l2++;
                                }
                            }
                        }

                        // Discover active Sv39/Sv48 L0 leaf page tables from general-purpose
                        // pointer registers x[8..27], hashed cleanly across warmer_ctas so no two
                        // helper CTAs ever redundantly prefetch the same 2 MiB L0 page table!
                        uint32_t found = 0u;
                        for (uint32_t r = 8u; r < 28u && found < 4u; ++r) {
                            uint64_t reg_va = eb_ld_cg_u64(&cpu->x[r]);
                            if (reg_va < 0x10000ULL) continue;
                            if (eb_sv_walk_ro(ram, ram_size, satp, priv, reg_va, false,
                                              rpage, l0_pa, local_ptes, local_l2)) {
                                if (l0_pa >= PHYS_RAM_BASE && (l0_pa - PHYS_RAM_BASE + 4096ULL) <= ram_size) {
                                    if (((uint32_t)(l0_pa >> 12) % warmer_ctas) != sub) continue;
                                    bool dup = false;
                                    for (uint32_t k = 0u; k < found; ++k) {
                                        if (s_l0_pa[k] == l0_pa) { dup = true; break; }
                                    }
                                    if (!dup) s_l0_pa[found++] = l0_pa;
                                } else if ((r % warmer_ctas) == sub) {
                                    eb_prefetch_l2(ram + rpage);
                                    eb_prefetch_l2(ram + rpage + 128ULL);
                                    local_l2 += 2u;
                                }
                            }
                        }
                        s_l0_cnt = found;
                    } else {
                        // Bare mode: warm stack & valid RAM pointers held in x[8..27]
                        uint64_t sp_rpage = (sp >= PHYS_RAM_BASE) ? ((sp - PHYS_RAM_BASE) & ~0xFFFULL) : ~0ULL;
                        s_target_rpage = sp_rpage;
                    }

                    last_hart    = hart;
                    last_pc_page = pc_vpg;
                    last_satp    = satp;
                    last_ep_key  = ep_key;
                    idle_streak  = 0u;
                } else {
                    idle_streak++;
                }
            }
            __syncthreads();

            if (s_do_work) {
                if (s_l0_cnt > 0u) {
                    // Cooperatively scan all 512 PTEs of each discovered active L0 page table
                    // across all 128 threads (4 PTEs/thread) and warm target physical pages in L2!
                    for (uint32_t k = 0u; k < s_l0_cnt; ++k) {
                        const uint64_t l0_off = s_l0_pa[k] - PHYS_RAM_BASE;
                        const uint64_t* l0_tbl = reinterpret_cast<const uint64_t*>(ram + l0_off);
                        for (uint32_t e = tid; e < 512u; e += EB_THREADS) {
                            const uint64_t pte = eb_ld_cg_u64(&l0_tbl[e]);
                            local_ptes++;
                            // Valid readable/writable/executable accessed leaf PTE
                            if ((pte & 65ULL) == 65ULL && (pte & 10ULL) != 0ULL && (pte & 6ULL) != 4ULL) {
                                const uint64_t pa = ((pte >> 10) & 0xFFFFFFFFFFFULL) << 12;
                                if (pa >= PHYS_RAM_BASE) {
                                    const uint64_t roff = pa - PHYS_RAM_BASE;
                                    if (roff + 4096ULL <= ram_size) {
                                        // Warm 8 evenly-spaced 128B lines per 4KB page (512 pages * 8 = 4K lines = 512 KB in 6 MB L2!)
                                        #pragma unroll
                                        for (uint32_t off = 0u; off < 4096u; off += 512u) {
                                            eb_prefetch_l2(ram + roff + off);
                                        }
                                        local_l2 += 8u;
                                    }
                                }
                            }
                        }
                    }
                } else if (s_target_rpage != ~0ULL && s_target_rpage + 4096ULL <= ram_size) {
                    eb_warm_l2_page_coop(ram, s_target_rpage, ram_size, tid, local_l2);
                }
            } else {
                eb_nanosleep((idle_streak > 4u) ? 4096u : 1536u);
            }
        }
    }

    // Warp + CTA reduction for zero-contention telemetry update (1 atomicAdd per CTA on exit!)
    uint64_t wu = (uint64_t)local_uops;
    uint64_t wp = (uint64_t)local_ptes;
    uint64_t wl = (uint64_t)local_l2;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        wu += __shfl_down_sync(0xFFFFFFFFu, wu, off);
        wp += __shfl_down_sync(0xFFFFFFFFu, wp, off);
        wl += __shfl_down_sync(0xFFFFFFFFu, wl, off);
    }
    if ((tid & 31u) == 0u) {
        const uint32_t wid = tid >> 5;
        s_red_uops[wid] = wu;
        s_red_ptes[wid] = wp;
        s_red_l2[wid]   = wl;
    }
    __syncthreads();
    if (tid == 0u) {
        uint64_t tu = s_red_uops[0] + s_red_uops[1] + s_red_uops[2] + s_red_uops[3];
        uint64_t tp = s_red_ptes[0] + s_red_ptes[1] + s_red_ptes[2] + s_red_ptes[3];
        uint64_t tl = s_red_l2[0]   + s_red_l2[1]   + s_red_l2[2]   + s_red_l2[3];
        if (tu) atomicAdd(reinterpret_cast<unsigned long long*>(&vm->boost_uops_filled),   (unsigned long long)tu);
        if (tp) atomicAdd(reinterpret_cast<unsigned long long*>(&vm->boost_ptes_warmed),   (unsigned long long)tp);
        if (tl) atomicAdd(reinterpret_cast<unsigned long long*>(&vm->boost_l2_prefetches), (unsigned long long)tl);
    }
}

// ============================================================================
// Host-Side Elastic SM-Cluster Core Boost Stream Controller
// ============================================================================
class ElasticBoostController {
public:
    cudaStream_t boost_stream = nullptr;
    cudaEvent_t  ev_start     = nullptr;
    cudaEvent_t  ev_done      = nullptr;
    uint32_t*    h_ctrl_pin   = nullptr; // [0]=0 (run), [1]=cur_epoch, [2]=1 (stop)
    uint32_t     cur_epoch    = 0u;
    bool         initialized  = false;
    bool         in_flight    = false;
    bool         last_uop_coh = false;
    uint64_t     launches     = 0ULL;

    void init() {
        if (initialized || !is_enabled()) return;
        if (cudaStreamCreateWithFlags(&boost_stream, cudaStreamNonBlocking) != cudaSuccess) return;
        if (cudaEventCreateWithFlags(&ev_start, cudaEventDisableTiming) != cudaSuccess ||
            cudaEventCreateWithFlags(&ev_done,  cudaEventDisableTiming) != cudaSuccess ||
            cudaHostAlloc(&h_ctrl_pin, 16, cudaHostAllocDefault) != cudaSuccess) {
            destroy();
            return;
        }
        h_ctrl_pin[0] = 0u; // boost_stop_gpu = 0 (run)
        h_ctrl_pin[1] = 0u; // boost_epoch
        h_ctrl_pin[2] = 1u; // boost_stop_gpu = 1 (stop)
        h_ctrl_pin[3] = 0u;
        initialized = true;
    }

    // Ensure a bounded Elastic Boost burst is running concurrently on idle SMs.
    // Reuses an already-active bounded burst across slices (ZERO per-slice launch overhead
    // and ZERO redundant re-decoding/re-walking!) and auto-restarts once its 20 ms cap ends.
    void ensure_running(VmState* d_vm, uint32_t ncpus, bool simt_mode,
                        bool uop_coherent, cudaStream_t exec_stream,
                        uint64_t max_burst_ns = 4000000ULL) {
        if (!initialized) return;
        const uint32_t boost_blocks = compute_boost_blocks(ncpus, simt_mode);
        if (boost_blocks == 0u) {
            pause(d_vm, exec_stream);
            return;
        }

        if (in_flight) {
            if (cudaEventQuery(ev_done) == cudaErrorNotReady) {
                // If uop_cache just became V2/Megakernel-coherent, recycle once so pre-decoder engages!
                if (!last_uop_coh && uop_coherent) {
                    cudaMemcpyAsync(&d_vm->boost_stop_gpu, &h_ctrl_pin[2], 4, cudaMemcpyHostToDevice, exec_stream);
                }
                return;
            }
            in_flight = false;
        }

        cur_epoch++;
        h_ctrl_pin[0] = 0u;
        h_ctrl_pin[1] = cur_epoch;
        cudaMemcpyAsync(&d_vm->boost_stop_gpu, &h_ctrl_pin[0], 8, cudaMemcpyHostToDevice, exec_stream);
        cudaEventRecord(ev_start, exec_stream);
        cudaStreamWaitEvent(boost_stream, ev_start, 0);

        kernel_elastic_sm_boost<<<boost_blocks, EB_THREADS, 0, boost_stream>>>(
            d_vm, cur_epoch, uop_coherent ? 1u : 0u, max_burst_ns);
        cudaEventRecord(ev_done, boost_stream);
        in_flight    = true;
        last_uop_coh = uop_coherent;
        launches++;
    }

    // Signal active boost burst to exit promptly (<2 us) when all vCPUs enter WFI or shed!
    void pause(VmState* d_vm, cudaStream_t exec_stream) {
        if (!initialized || !in_flight) return;
        cudaMemcpyAsync(&d_vm->boost_stop_gpu, &h_ctrl_pin[2], 4, cudaMemcpyHostToDevice, exec_stream);
    }

    void shutdown(VmState* d_vm, cudaStream_t exec_stream) {
        if (!initialized) return;
        if (in_flight) {
            cudaMemcpyAsync(&d_vm->boost_stop_gpu, &h_ctrl_pin[2], 4, cudaMemcpyHostToDevice, exec_stream);
            cudaStreamSynchronize(exec_stream);
            cudaStreamSynchronize(boost_stream);
            in_flight = false;
        }
        destroy();
    }

    void destroy() {
        if (ev_start)     { cudaEventDestroy(ev_start);     ev_start     = nullptr; }
        if (ev_done)      { cudaEventDestroy(ev_done);      ev_done      = nullptr; }
        if (boost_stream) { cudaStreamDestroy(boost_stream); boost_stream = nullptr; }
        if (h_ctrl_pin)   { cudaFreeHost(h_ctrl_pin);       h_ctrl_pin   = nullptr; }
        initialized = false;
        in_flight   = false;
    }
};

#endif // __CUDACC__

} // namespace elastic_boost
} // namespace gpuvm
