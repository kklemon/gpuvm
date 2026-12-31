#pragma once
// ============================================================================
// Sub-Warp Dual-Path Branch Speculation &
//         Non-Faulting Memory-Hyperblock If-Conversion
// ============================================================================
// 100% General-Purpose RV64GC + Sv39/Sv48 + 256B-SMC + SMP (1..4,096 cores).
// Runtime Kill-Switch: `GPUVM_NO_SUBWARP_SPEC=1` disables all transforms.
//
// Coordination Contract (Warp-Turbo Mailbox at L_wt_worker_park):
//   IDs   1..49  : Warp-Turbo 1.0/2.0 (bulk memset/memcpy/strlen)
//   IDs  50..99  : RVV 1.0 vector workers
//   IDs 100..119 : Warp D-TLB
//   IDs 200..219 : Sub-Warp Eager Dual-Path / Multi-Arm Branch Speculation
//
// CUDA/PTX Legality Guarantee:
//   - NEVER emits `bar.warp.sync` or `shfl.sync` inside `.func` Macro-Shards
//     (lanes 1..31 are parked at call depth 0 in the Dispatcher).
//   - Cross-lane `bar.warp.sync` / `shfl.sync` is ONLY emitted at call depth 0
//     in `R3-FLAT` / `FLAT` `.entry` kernels when `%simt == 0` (`%p_wt_en`).
//   - ZERO speculative global stores, ZERO speculative MMIO accesses, and
//     ZERO overhead in `SIMT-32` (`%simt != 0`).
// ============================================================================

#include "apex_cfg.hpp"
#include "rv64_decode.cuh"

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <sstream>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace apex {
namespace subwarp {

// Reserved Warp-Turbo command IDs for Sub-Warp Branch Speculation
static constexpr uint32_t P3B_WT_CMD_BASE  = 200u;
static constexpr uint32_t P3B_WT_CMD_MAX   = 219u;
static constexpr uint32_t P3B_MAX_SW_SITES = (P3B_WT_CMD_MAX - P3B_WT_CMD_BASE + 1u); // 20 sites

// Hyperblock memory-arm limits
static constexpr uint32_t HB_MAX_ARM_INSNS = 10u;
static constexpr uint32_t HB_MAX_ARM_LOADS = 2u;

inline bool subwarp_spec_enabled() {
    static const bool en = (std::getenv("GPUVM_NO_SUBWARP_SPEC") == nullptr);
    return en;
}

inline uint32_t subwarp_min_total_ops() {
    static const uint32_t v = []() -> uint32_t {
        if (const char* s = std::getenv("GPUVM_SUBWARP_MIN_OPS")) {
            int x = std::atoi(s);
            if (x >= 2 && x <= 64) return (uint32_t)x;
        }
        return 24u; // Heavy hammocks where parallel lanes beat inline branchless selp!
    }();
    return v;
}

// ============================================================================
// RV64 Instruction Classifiers for Non-Faulting Memory-Hyperblocks & Sub-Warp
// ============================================================================
inline bool is_hb_int_alu(uint32_t in) {
    uint32_t op = in & 0x7Fu, rd = (in >> 7) & 31u;
    uint32_t f3 = (in >> 12) & 7u, f7 = (in >> 25) & 0x7Fu;
    if (rd == 2u) return false; // Never speculatively touch SP (x2)
    if (op == 0x37u || op == 0x17u || op == 0x13u || op == 0x1Bu) return true;
    if (op == 0x33u && (f7 == 0x00u || f7 == 0x20u || (f7 == 0x01u && f3 <= 3u))) return true;
    if (op == 0x3Bu && (f7 == 0x00u || f7 == 0x20u || (f7 == 0x01u && f3 == 0u))) return true;
    return false;
}

inline bool is_hb_load(uint32_t in, bool allow_fp32) {
    uint32_t op = in & 0x7Fu, rd = (in >> 7) & 31u, f3 = (in >> 12) & 7u;
    if (op == 0x03u) {
        if (rd == 2u) return false; // Never speculatively overwrite SP
        return (f3 <= 6u); // LB/LH/LW/LD/LBU/LHU/LWU
    }
    if (op == 0x07u && allow_fp32) {
        return (f3 == 2u); // FLW (FP32)
    }
    return false;
}

inline bool is_hb_fp32_alu(uint32_t in, bool fp32_native) {
    if (!fp32_native) return false;
    uint32_t op = in & 0x7Fu, rd = (in >> 7) & 31u, f3 = (in >> 12) & 7u, f7 = (in >> 25) & 0x7Fu;
    if (op == 0x43u || op == 0x47u || op == 0x4Bu || op == 0x4Fu) {
        return ((in >> 25) & 3u) == 0u; // FMADD.S / FMSUB.S / FNMSUB.S / FNMADD.S
    }
    if (op == 0x53u) {
        // Pure non-trapping FP32 ops (FADD/FSUB/FMUL/FSGNJ/FMV/FEQ/FLT/FLE/FCVT.S.W/WU)
        if (f7 == 0x00u || f7 == 0x04u || f7 == 0x08u) return true; // FADD/FSUB/FMUL.S
        if (f7 == 0x10u && f3 <= 2u) return true;                   // FSGNJ/JN/JX.S
        if (f7 == 0x50u && f3 <= 2u && rd != 2u) return true;       // FLE/FLT/FEQ.S
        if (f7 == 0x78u && f3 == 0u && ((in >> 20) & 31u) == 0u) return true; // FMV.W.X
        if (f7 == 0x70u && f3 == 0u && ((in >> 20) & 31u) == 0u && rd != 2u) return true; // FMV.X.W
    }
    return false;
}

inline void hb_insn_reg_rw(uint32_t in, uint32_t& gr, uint32_t& gw, uint32_t& fr, uint32_t& fw) {
    gr = gw = fr = fw = 0u;
    uint32_t op = in & 0x7Fu, rd = (in >> 7) & 31u, f3 = (in >> 12) & 7u;
    uint32_t rs1 = (in >> 15) & 31u, rs2 = (in >> 20) & 31u, rs3 = (in >> 27) & 31u;
    uint32_t f7 = (in >> 25) & 0x7Fu;
    auto rg = [&](uint32_t r) { if (r) gr |= (1u << r); };
    auto wg = [&](uint32_t r) { if (r) gw |= (1u << r); };
    auto rf = [&](uint32_t r) { fr |= (1u << r); };
    auto wf = [&](uint32_t r) { fw |= (1u << r); };

    switch (op) {
        case 0x37u: case 0x17u: wg(rd); break;
        case 0x13u: case 0x1Bu: rg(rs1); wg(rd); break;
        case 0x33u: case 0x3Bu: rg(rs1); rg(rs2); wg(rd); break;
        case 0x03u: rg(rs1); wg(rd); break;
        case 0x07u: rg(rs1); wf(rd); break;
        case 0x63u: rg(rs1); rg(rs2); break;
        case 0x43u: case 0x47u: case 0x4Bu: case 0x4Fu: rf(rs1); rf(rs2); rf(rs3); wf(rd); break;
        case 0x53u:
            if (f7 == 0x50u) { rf(rs1); rf(rs2); wg(rd); }
            else if (f7 == 0x70u && f3 == 0u) { rf(rs1); wg(rd); }
            else if (f7 == 0x78u && f3 == 0u) { rg(rs1); wf(rd); }
            else { rf(rs1); rf(rs2); wf(rd); }
            break;
        default: break;
    }
}

inline const char* rv_br_f3_ptx_cmp(uint32_t f3) {
    switch (f3) {
        case 0u: return "eq.u64";
        case 1u: return "ne.u64";
        case 4u: return "lt.s64";
        case 5u: return "ge.s64";
        case 6u: return "lt.u64";
        case 7u: return "ge.u64";
        default: return "eq.u64";
    }
}

// ============================================================================
// Pure RV64 Integer ALU Emitter (Shared by Hyperblocks & Sub-Warp Workers)
//   - NEVER clobbers %p6, %p7, %w5, %w6, %w7, or %w_a..%w_delta!
//   - Uses only %w0, %w1, %t0, %t1, %p0 as scratch.
// ============================================================================
inline void emit_hb_int_alu_ptx(
    std::ostringstream& ss,
    const DecInsn& d,
    uint64_t hdr_start_pc)
{
    auto rname = [](uint32_t r) -> std::string {
        return (r == 0u) ? "%rz" : ("%gx" + std::to_string(r));
    };
    uint32_t in = d.insn, op = in & 0x7Fu, rd = (in >> 7) & 31u;
    uint32_t f3 = (in >> 12) & 7u, rs1 = (in >> 15) & 31u, rs2 = (in >> 20) & 31u, f7 = (in >> 25) & 0x7Fu;
    if (!rd) return;
    switch (op) {
        case 0x37u: ss << "  mov.u64 " << rname(rd) << ", " << (uint64_t)rv_imm_u(in) << ";\n"; break;
        case 0x17u: ss << "  add.u64 " << rname(rd) << ", %pc, " << (uint64_t)((int64_t)(d.phys_pc - hdr_start_pc) + rv_imm_u(in)) << ";\n"; break;
        case 0x13u: {
            int64_t imm = rv_imm_i(in);
            switch (f3) {
                case 0u:
                    if (rs1 == 0u) ss << "  mov.u64 " << rname(rd) << ", " << (uint64_t)imm << ";\n";
                    else if (imm == 0) ss << "  mov.u64 " << rname(rd) << ", " << rname(rs1) << ";\n";
                    else ss << "  add.u64 " << rname(rd) << ", " << rname(rs1) << ", " << (uint64_t)imm << ";\n";
                    break;
                case 2u: ss << "  setp.lt.s64 %p0, " << rname(rs1) << ", " << (uint64_t)imm << "; selp.u64 " << rname(rd) << ", 1, 0, %p0;\n"; break;
                case 3u: ss << "  setp.lt.u64 %p0, " << rname(rs1) << ", " << (uint64_t)imm << "; selp.u64 " << rname(rd) << ", 1, 0, %p0;\n"; break;
                case 4u: ss << "  xor.b64 " << rname(rd) << ", " << rname(rs1) << ", " << (uint64_t)imm << ";\n"; break;
                case 6u: ss << "  or.b64  " << rname(rd) << ", " << rname(rs1) << ", " << (uint64_t)imm << ";\n"; break;
                case 7u: ss << "  and.b64 " << rname(rd) << ", " << rname(rs1) << ", " << (uint64_t)imm << ";\n"; break;
                case 1u: ss << "  shl.b64 " << rname(rd) << ", " << rname(rs1) << ", " << ((in >> 20) & 63u) << ";\n"; break;
                case 5u:
                    if ((in >> 26) == 0u) ss << "  shr.u64 " << rname(rd) << ", " << rname(rs1) << ", " << ((in >> 20) & 63u) << ";\n";
                    else                  ss << "  shr.s64 " << rname(rd) << ", " << rname(rs1) << ", " << ((in >> 20) & 63u) << ";\n";
                    break;
            }
            break;
        }
        case 0x1Bu: {
            int32_t imm = (int32_t)rv_imm_i(in);
            ss << "  cvt.u32.u64 %w0, " << rname(rs1) << ";\n";
            if (f3 == 0u)      ss << "  add.u32 %w0, %w0, " << (uint32_t)imm << ";\n";
            else if (f3 == 1u) ss << "  shl.b32 %w0, %w0, " << (rs2 & 31u) << ";\n";
            else if (f7 == 0u) ss << "  shr.u32 %w0, %w0, " << (rs2 & 31u) << ";\n";
            else               ss << "  shr.s32 %w0, %w0, " << (rs2 & 31u) << ";\n";
            ss << "  cvt.s64.s32 " << rname(rd) << ", %w0;\n";
            break;
        }
        case 0x33u: {
            if (f7 == 0x01u) {
                switch (f3) {
                    case 0u: ss << "  mul.lo.u64 " << rname(rd) << ", " << rname(rs1) << ", " << rname(rs2) << ";\n"; break;
                    case 1u: ss << "  mul.hi.s64 " << rname(rd) << ", " << rname(rs1) << ", " << rname(rs2) << ";\n"; break;
                    case 2u: ss << "  mul.hi.u64 %t0, " << rname(rs1) << ", " << rname(rs2) << "; setp.lt.s64 %p0, " << rname(rs1) << ", 0; sub.u64 %t1, %t0, " << rname(rs2) << "; selp.u64 " << rname(rd) << ", %t1, %t0, %p0;\n"; break;
                    case 3u: ss << "  mul.hi.u64 " << rname(rd) << ", " << rname(rs1) << ", " << rname(rs2) << ";\n"; break;
                }
            } else if (f7 == 0x20u) {
                if (f3 == 0u) ss << "  sub.u64 " << rname(rd) << ", " << rname(rs1) << ", " << rname(rs2) << ";\n";
                else ss << "  cvt.u32.u64 %w0, " << rname(rs2) << "; and.b32 %w0, %w0, 63; shr.s64 " << rname(rd) << ", " << rname(rs1) << ", %w0;\n";
            } else {
                switch (f3) {
                    case 0u: ss << "  add.u64 " << rname(rd) << ", " << rname(rs1) << ", " << rname(rs2) << ";\n"; break;
                    case 1u: ss << "  cvt.u32.u64 %w0, " << rname(rs2) << "; and.b32 %w0, %w0, 63; shl.b64 " << rname(rd) << ", " << rname(rs1) << ", %w0;\n"; break;
                    case 2u: ss << "  setp.lt.s64 %p0, " << rname(rs1) << ", " << rname(rs2) << "; selp.u64 " << rname(rd) << ", 1, 0, %p0;\n"; break;
                    case 3u: ss << "  setp.lt.u64 %p0, " << rname(rs1) << ", " << rname(rs2) << "; selp.u64 " << rname(rd) << ", 1, 0, %p0;\n"; break;
                    case 4u: ss << "  xor.b64 " << rname(rd) << ", " << rname(rs1) << ", " << rname(rs2) << ";\n"; break;
                    case 5u: ss << "  cvt.u32.u64 %w0, " << rname(rs2) << "; and.b32 %w0, %w0, 63; shr.u64 " << rname(rd) << ", " << rname(rs1) << ", %w0;\n"; break;
                    case 6u: ss << "  or.b64  " << rname(rd) << ", " << rname(rs1) << ", " << rname(rs2) << ";\n"; break;
                    case 7u: ss << "  and.b64 " << rname(rd) << ", " << rname(rs1) << ", " << rname(rs2) << ";\n"; break;
                }
            }
            break;
        }
        case 0x3Bu: {
            ss << "  cvt.u32.u64 %w0, " << rname(rs1) << "; cvt.u32.u64 %w1, " << rname(rs2) << ";\n";
            if (f7 == 0x01u)      ss << "  mul.lo.u32 %w0, %w0, %w1;\n";
            else if (f7 == 0x20u) {
                if (f3 == 0u) ss << "  sub.u32 %w0, %w0, %w1;\n";
                else          ss << "  and.b32 %w1, %w1, 31; shr.s32 %w0, %w0, %w1;\n";
            } else {
                if (f3 == 0u)      ss << "  add.u32 %w0, %w0, %w1;\n";
                else if (f3 == 1u) ss << "  and.b32 %w1, %w1, 31; shl.b32 %w0, %w0, %w1;\n";
                else               ss << "  and.b32 %w1, %w1, 31; shr.u32 %w0, %w0, %w1;\n";
            }
            ss << "  cvt.s64.s32 " << rname(rd) << ", %w0;\n";
            break;
        }
        default: break;
    }
}

// ============================================================================
// Ultra-Lean Non-Faulting Predicated RAM-Load Translation & Load Emitters
//   - Used by BOTH `apex_macro_shard.hpp` AND `apex_r3_opt.hpp` (`OooBlock` & Templates)!
//   - Hot path is ONLY ~7-10 PTX instructions (ZERO SMEM `s_tlb` instructions in hot path!).
//   - Sv39 `s_tlb` probe is placed out-of-line in `cold_ss` (`sv_lbl`) and ONLY
//     entered when (`pred_reg == TRUE` && Bare-RAM/L0-R missed!).
//   - Guarantees:
//     1. When `pred_reg == FALSE` (untaken arm):
//          * ZERO taken branches, ZERO SMEM probes, ZERO `ld.global` reads!
//     2. When `pred_reg == TRUE` AND Bare-RAM or L0-R hits:
//          * ZERO taken branches, straight-line predicated `ld.global.<type>`!
//     3. When `pred_reg == TRUE` AND Sv39 `s_tlb` hits:
//          * Probed in `sv_lbl`, updates L0-R, jumps back to `go_lbl` (0 page-table walks!).
//     4. When `pred_reg == TRUE` AND `s_tlb` misses / misaligned / MMIO / page-fault:
//          * Branches to `miss_label` (exact cold slow path!).
//   - Supports BOTH single loads AND coalesced same-(base, pred) load groups (`span <= 128`)!
// ============================================================================
inline void emit_pred_ram_translate_ptx(
    std::ostringstream& ss,
    std::ostringstream& cold_ss,
    const std::string& base_expr,
    int64_t min_off,
    uint32_t span,
    uint32_t align,
    const std::string& out_ptr_reg,
    const std::string& pred_reg,
    bool use_l0_r,
    bool has_rsz_guard,
    const std::string& uid_tag,
    const std::string& miss_label)
{
    std::string lsv = "L_pld_sv_" + uid_tag;
    std::string lgo = "L_pld_go_" + uid_tag;

    if (min_off == 0) ss << "  mov.u64 %va, " << base_expr << ";\n";
    else              ss << "  add.u64 %va, " << base_expr << ", " << (uint64_t)min_off << ";\n";

    // Overflow-free Bare-RAM check (va in [PHYS_RAM_BASE, PHYS_RAM_BASE + rsz - span])
    ss << "  sub.u64 %t1, %va, " << PHYS_RAM_BASE << ";\n";
    if (has_rsz_guard && span <= 128u) {
        ss << "  setp.lt.and.u64 %p0, %t1, %rsz_guard, %p_bare;\n";
    } else {
        ss << "  sub.u64 %t2, %rsz, " << span << ";\n"
           << "  setp.le.and.u64 %p0, %t1, %t2, %p_bare;\n";
    }
    ss << "  mov.u64 %delta, %ram_bias;\n";
    if (use_l0_r) {
        ss << "  and.b64 %vpg, %va, 18446744073709547520;\n"
           << "  not.pred %p1, %p0; setp.eq.and.u64 %p1, %vpg, %l0_rtag, %p1;\n"
           << "  @%p1 mov.u64 %delta, %l0_rdelta; or.pred %p0, %p0, %p1;\n";
    }
    if (align > 1u || span > align) {
        ss << "  cvt.u32.u64 %w0, %va;\n";
        if (align > 1u)    ss << "  and.b32 %w1, %w0, " << (align - 1u) << "; setp.eq.and.u32 %p0, %w1, 0, %p0;\n";
        if (span > align)  ss << "  and.b32 %w1, %w0, 4095; setp.le.and.u32 %p0, %w1, " << (4096u - span) << ", %p0;\n";
    }
    // Hop out-of-line to Sv39 s_tlb probe ONLY when (pred_reg && !hit)!
    ss << "  not.pred %p1, %p0; and.pred %p1, %p1, " << pred_reg << ";\n"
       << "  @%p1 bra " << lsv << ";\n"
       << lgo << ":\n"
       << "  @" << pred_reg << " add.u64 " << out_ptr_reg << ", %va, %delta;\n";

    // Out-of-line Sv39 s_tlb probe (0 hot-path cycles in Bare mode or when !pred_reg!)
    cold_ss << lsv << ":\n";
    if (!use_l0_r) cold_ss << "  and.b64 %vpg, %va, 18446744073709547520;\n";
    if (align <= 1u && span <= align) cold_ss << "  cvt.u32.u64 %w0, %va;\n";
    if (align > 1u)    cold_ss << "  and.b32 %w1, %w0, " << (align - 1u) << "; setp.ne.u32 %p0, %w1, 0; @%p0 bra " << miss_label << ";\n";
    if (span > align)  cold_ss << "  and.b32 %w1, %w0, 4095; setp.gt.u32 %p0, %w1, " << (4096u - span) << "; @%p0 bra " << miss_label << ";\n";
    cold_ss << "  @%p_bare bra " << miss_label << ";\n"
            << "  shr.u32 %w1, %w0, 12; shr.u32 %w2, %w1, 11; xor.b32 %w1, %w1, %w2; and.b32 %w1, %w1, %tlb_mask;\n"
            << "  shl.b32 %soff, %w1, 4; add.u32 %soff, %tlb_sbase, %soff;\n"
            << "  ld.shared.v2.u64 {%tag, %delta}, [%soff];\n"
            << "  or.b64 %vpg_ctx, %vpg, %tlb_ctx; and.b64 %chk64, %tag, 18446744073709551612;\n"
            << "  setp.ne.u64 %p0, %chk64, %vpg_ctx; @%p0 bra " << miss_label << ";\n";
    if (use_l0_r) {
        cold_ss << "  mov.u64 %l0_rtag, %vpg; mov.u64 %l0_rdelta, %delta;\n";
    }
    cold_ss << "  bra " << lgo << ";\n";
}

inline void emit_pred_ram_load_from_ptr_ptx(
    std::ostringstream& ss,
    const std::string& addr_expr,
    uint32_t f3,
    bool is_fp32,
    bool fp32_native,
    bool narrow_u32,
    bool init_dst_zero,
    const std::string& dst_reg,
    const std::string& pred_reg)
{
    if (init_dst_zero && !dst_reg.empty()) {
        if (is_fp32)         ss << "  mov.f32 " << dst_reg << ", 0f00000000;\n";
        else if (narrow_u32) ss << "  mov.u32 " << dst_reg << ", 0;\n";
        else                 ss << "  mov.u64 " << dst_reg << ", 0;\n";
    }
    if (is_fp32) {
        if (fp32_native) {
            ss << "  @" << pred_reg << " ld.global.f32 " << dst_reg << ", " << addr_expr << ";\n";
        } else {
            ss << "  @" << pred_reg << " ld.global.u32 %w0, " << addr_expr << ";\n"
               << "  @" << pred_reg << " cvt.u64.u32 %t0, %w0;\n"
               << "  @" << pred_reg << " or.b64 " << dst_reg << ", %t0, 18446744069414584320;\n";
        }
        ss << "  @" << pred_reg << " mov.u32 %fp_dirty, 1;\n";
    } else if (dst_reg.empty()) {
        ss << "  @" << pred_reg << " ld.global.u8 %w0, " << addr_expr << ";\n";
    } else {
        static const char* kLoadOps[7] = {"s8", "s16", "s32", "u64", "u8", "u16", "u32"};
        ss << "  @" << pred_reg << " ld.global." << kLoadOps[f3] << " " << dst_reg << ", " << addr_expr << ";\n";
    }
}

inline void emit_pred_ram_load_ptx(
    std::ostringstream& ss,
    std::ostringstream& cold_ss,
    const std::string& base_expr,
    int64_t imm,
    uint32_t f3,
    bool is_fp32,
    bool fp32_native,
    bool narrow_u32,
    bool init_dst_zero,
    const std::string& dst_reg,
    const std::string& pred_reg,
    bool use_l0_r,
    bool has_rsz_guard,
    const std::string& uid_tag,
    const std::string& miss_label)
{
    const uint32_t sz = is_fp32 ? 4u : (1u << (f3 & 3u));
    emit_pred_ram_translate_ptx(ss, cold_ss, base_expr, imm, sz, sz, "%gptr",
                                pred_reg, use_l0_r, has_rsz_guard, uid_tag, miss_label);
    emit_pred_ram_load_from_ptr_ptx(ss, "[%gptr]", f3, is_fp32, fp32_native,
                                    narrow_u32, init_dst_zero, dst_reg, pred_reg);
}

// ============================================================================
// Non-Faulting Worker-Lane RAM-Load PTX Emitter (for MIMD Sub-Warp Lanes 1..M)
//   - NEVER branches out of lockstep!
//   - If Bare-RAM + SMEM `s_tlb` + alignment hits -> executes `ld.global.<type>`
//   - If miss / misaligned / MMIO -> sets `%w6 = 1` (sw_miss) and skips load!
//   - Preserves %w5, %w6, %w7.
// ============================================================================
inline void emit_sw_worker_ram_load_ptx(
    std::ostringstream& ss,
    const std::string& base_expr,
    int64_t imm,
    uint32_t f3,
    const std::string& dst_reg,
    bool has_rsz_guard)
{
    const uint32_t sz = 1u << (f3 & 3u);
    if (imm == 0) ss << "  mov.u64 %va, " << base_expr << ";\n";
    else          ss << "  add.u64 %va, " << base_expr << ", " << (uint64_t)imm << ";\n";

    ss << "  sub.u64 %t1, %va, " << PHYS_RAM_BASE << ";\n";
    if (has_rsz_guard) {
        ss << "  setp.lt.and.u64 %p0, %t1, %rsz_guard, %p_bare;\n";
    } else {
        ss << "  sub.u64 %t2, %rsz, " << sz << ";\n"
           << "  setp.le.and.u64 %p0, %t1, %t2, %p_bare;\n";
    }
    ss << "  mov.u64 %delta, %ram_bias;\n"
       << "  and.b64 %vpg, %va, 18446744073709547520;\n"
       << "  @!%p0 cvt.u32.u64 %w0, %va;\n"
       << "  @!%p0 shr.u32 %w1, %w0, 12; @!%p0 shr.u32 %w2, %w1, 11; @!%p0 xor.b32 %w1, %w1, %w2; @!%p0 and.b32 %w1, %w1, %tlb_mask;\n"
       << "  @!%p0 shl.b32 %soff, %w1, 4; @!%p0 add.u32 %soff, %tlb_sbase, %soff;\n"
       << "  @!%p0 ld.shared.v2.u64 {%tag, %delta}, [%soff];\n"
       << "  @!%p0 or.b64 %vpg_ctx, %vpg, %tlb_ctx; @!%p0 and.b64 %chk64, %tag, 18446744073709551612;\n"
       << "  @!%p0 setp.eq.u64 %p0, %chk64, %vpg_ctx;\n";
    if (sz > 1u) {
        ss << "  cvt.u32.u64 %w0, %va; and.b32 %w1, %w0, " << (sz - 1u) << "; setp.eq.and.u32 %p0, %w1, 0, %p0;\n";
    }
    // If previous load already missed (%w6 != 0), keep %w6 = 1 and don't touch memory
    ss << "  setp.eq.and.u32 %p0, %w6, 0, %p0;\n"
       << "  @!%p0 mov.u32 %w6, 1;\n"
       << "  @%p0 add.u64 %gptr, %va, %delta;\n";
    if (dst_reg.empty()) {
        ss << "  @%p0 ld.global.u8 %w0, [%gptr];\n";
    } else {
        static const char* kLoadOps[7] = {"s8", "s16", "s32", "u64", "u8", "u16", "u32"};
        ss << "  @%p0 ld.global." << kLoadOps[f3] << " " << dst_reg << ", [%gptr];\n";
    }
}

// ============================================================================
// Sub-Warp Eager Dual-Path / Multi-Arm Branch Speculation (MIMD Call Depth 0)
//   - Dispatches 2..4 arms across lanes 1..M in parallel while lane 0 evaluates
//     branch condition(s), then shuffles winning lane's modified GPRs + exact
//     instret delta back to lane 0 via `shfl.sync.idx.b32 0xffffffff`!
//   - ONLY enabled at call depth 0 in `R3-FLAT` and `FLAT` `.entry` kernels.
//   - Uses reserved Warp-Turbo command IDs `200..219`.
// ============================================================================
struct SwArm {
    uint32_t bid        = 0;
    uint64_t start_pc   = 0;
    uint32_t insn_cnt   = 0; // Total RV64 insns in arm (incl. trailing JAL x0)
    uint32_t exec_cnt   = 0; // Insns excluding trailing JAL x0
    uint32_t gr_mask    = 0;
    uint32_t gw_mask    = 0;
    uint32_t num_loads  = 0;
    bool     has_auipc  = false;
    // Any setup constants (e.g. `li a4, 1` from intermediate dispatch blocks along path to this arm)
    std::vector<std::pair<uint32_t, uint64_t>> pre_const_sets;
    uint32_t disp_ic_extra = 0; // Extra insns executed in intermediate dispatch blocks to reach this arm
};

struct SwCondStep {
    uint32_t bid = 0;
    uint32_t rs1 = 0, rs2 = 0, f3 = 0;
    bool     has_imm_setup = false;
    uint32_t setup_rd      = 0;
    uint64_t setup_imm     = 0;
    uint32_t blk_insns     = 0;
    int32_t  taken_arm     = -1; // >=0: arm index, -1: next cond step
    int32_t  fall_arm      = -1; // >=0: arm index, -1: next cond step
};

struct SubWarpSite {
    uint32_t site_id        = 0; // 0..19 -> cmd = 200 + site_id
    uint32_t hdr_bid        = 0;
    uint64_t hdr_pc         = 0;
    uint32_t hdr_insns      = 0;
    uint32_t join_bid       = 0;
    uint64_t join_pc        = 0;
    std::vector<SwArm>      arms;  // 2..4 arms -> lanes 1..M
    std::vector<SwCondStep> conds; // 1..3 branch conditions -> lane 0
    uint32_t all_in_gprs    = 0;   // Broadcast from lane 0 to lanes 1..M
    uint32_t all_out_gprs   = 0;   // Shuffled back from winner lane to lane 0
    bool     any_loads      = false;
    bool     any_auipc      = false;
    uint32_t total_arm_insns = 0;
};

struct SubWarpRegionPlan {
    std::vector<SubWarpSite>                sites;
    std::unordered_map<uint32_t, uint32_t>  hdr_bid_to_site; // hdr_bid -> site index
    bool has_subwarp() const { return !sites.empty(); }
};

inline SubWarpRegionPlan analyze_subwarp_sites(
    const RegionInfo& reg,
    const std::unordered_set<uint32_t>* skip_bids = nullptr)
{
    SubWarpRegionPlan plan;
    if (!subwarp_spec_enabled()) return plan;

    const uint32_t min_tot = subwarp_min_total_ops();
    std::unordered_set<uint32_t> used_bids;

    auto analyze_arm = [&](uint32_t bid, uint64_t page0, SwArm& out, uint64_t& join_pc) -> bool {
        if (used_bids.count(bid)) return false;
        if (skip_bids && skip_bids->count(bid)) return false;
        const auto& bb = reg.blocks[bid];
        if (bb.insns.empty() || bb.insns.size() > 20u || bb.crosses_page_insn || bb.page_base != page0) return false;
        if (bb.has_back_loop) return false;

        size_t ncheck = bb.insns.size();
        if (bb.term == TermKind::FALLTHROUGH) {
            join_pc = bb.end_pc;
        } else if (bb.term == TermKind::JAL && ((bb.insns.back().insn >> 7) & 31u) == 0u) {
            join_pc = bb.target_pc;
            ncheck  = bb.insns.size() - 1u;
        } else {
            return false;
        }
        if (ncheck == 0u) return false;

        out = SwArm{};
        out.bid      = bid;
        out.start_pc = bb.start_pc;
        out.insn_cnt = (uint32_t)bb.insns.size();
        out.exec_cnt = (uint32_t)ncheck;

        for (size_t k = 0; k < ncheck; ++k) {
            uint32_t in = bb.insns[k].insn;
            if (is_hb_int_alu(in)) {
                if ((in & 0x7Fu) == 0x17u) out.has_auipc = true;
            } else if (is_hb_load(in, false)) { // Integer loads only for Sub-Warp workers (no FP regs needed!)
                out.num_loads++;
                if (out.num_loads > HB_MAX_ARM_LOADS) return false;
            } else {
                return false;
            }
            uint32_t gr, gw, fr, fw;
            hb_insn_reg_rw(in, gr, gw, fr, fw);
            if (fr || fw) return false;
            out.gr_mask |= gr;
            out.gw_mask |= gw;
        }
        return true;
    };

    // Check if block `bid` is a pure 1- or 2-insn intermediate switch dispatch block:
    //   optional `li rd, imm` (ADDI rd, x0, imm) + `Bcc rs1, rs2, tgt`
    auto parse_disp_blk = [&](uint32_t bid, uint64_t page0, SwCondStep& cs, uint64_t& t_pc, uint64_t& f_pc) -> bool {
        if (used_bids.count(bid)) return false;
        if (skip_bids && skip_bids->count(bid)) return false;
        const auto& bb = reg.blocks[bid];
        if (bb.term != TermKind::BRANCH || bb.crosses_page_insn || bb.page_base != page0 || bb.has_back_loop) return false;
        if (bb.insns.empty() || bb.insns.size() > 2u) return false;
        cs = SwCondStep{};
        cs.bid = bid;
        cs.blk_insns = (uint32_t)bb.insns.size();
        if (bb.insns.size() == 2u) {
            uint32_t in0 = bb.insns[0].insn;
            uint32_t op0 = in0 & 0x7Fu, f30 = (in0 >> 12) & 7u, rd0 = (in0 >> 7) & 31u, rs10 = (in0 >> 15) & 31u;
            if (op0 == 0x13u && f30 == 0u && rs10 == 0u && rd0 != 0u && rd0 != 2u) {
                cs.has_imm_setup = true;
                cs.setup_rd      = rd0;
                cs.setup_imm     = (uint64_t)rv_imm_i(in0);
            } else {
                return false;
            }
        }
        uint32_t bin = bb.insns.back().insn;
        if ((bin & 0x7Fu) != 0x63u) return false;
        cs.f3  = (bin >> 12) & 7u;
        cs.rs1 = (bin >> 15) & 31u;
        cs.rs2 = (bin >> 20) & 31u;
        t_pc = bb.target_pc;
        f_pc = bb.end_pc;
        return true;
    };

    for (uint32_t bid = 0; bid < reg.blocks.size() && plan.sites.size() < P3B_MAX_SW_SITES; ++bid) {
        if (used_bids.count(bid)) continue;
        if (skip_bids && skip_bids->count(bid)) continue;
        const auto& bb = reg.blocks[bid];
        if (bb.term != TermKind::BRANCH || bb.insns.empty() || bb.has_back_loop || bb.crosses_page_insn) continue;
        uint32_t bin = bb.insns.back().insn;
        if ((bin & 0x7Fu) != 0x63u) continue;
        if (rv_imm_b(bin) <= 0) continue; // Forward branches only

        uint64_t pg = bb.page_base;
        auto it_t = reg.pc_to_bid.find(bb.target_pc);
        auto it_f = reg.pc_to_bid.find(bb.end_pc);
        if (it_t == reg.pc_to_bid.end() || it_f == reg.pc_to_bid.end()) continue;
        uint32_t tid = it_t->second, fid = it_f->second;
        if (tid == fid || tid == bid || fid == bid) continue;

        SubWarpSite site;
        site.hdr_bid   = bid;
        site.hdr_pc    = bb.start_pc;
        site.hdr_insns = (uint32_t)bb.insns.size();

        SwCondStep c0;
        c0.bid       = bid;
        c0.f3        = (bin >> 12) & 7u;
        c0.rs1       = (bin >> 15) & 31u;
        c0.rs2       = (bin >> 20) & 31u;
        c0.blk_insns = (uint32_t)bb.insns.size();

        SwArm a_t, a_f;
        uint64_t jt = 0, jf = 0;
        bool ok_t = analyze_arm(tid, pg, a_t, jt);
        bool ok_f = analyze_arm(fid, pg, a_f, jf);

        bool matched = false;
        // Pattern 1: Balanced 2-way Diamond (`tid` and `fid` both arms -> `join`)
        if (ok_t && ok_f && jt == jf) {
            auto it_j = reg.pc_to_bid.find(jt);
            if (it_j != reg.pc_to_bid.end() && reg.blocks[it_j->second].page_base == pg &&
                it_j->second != bid && it_j->second != tid && it_j->second != fid) {
                c0.taken_arm = 0;
                c0.fall_arm  = 1;
                site.conds.push_back(c0);
                site.arms.push_back(a_t);
                site.arms.push_back(a_f);
                site.join_bid = it_j->second;
                site.join_pc  = jt;
                matched = true;
            }
        }
        // Pattern 2: 3-way or 4-way Cascaded Switch Tree (`fid` is Arm0 -> join, `tid` is disp1 -> ...)
        else if (ok_f && !ok_t) {
            auto it_j = reg.pc_to_bid.find(jf);
            if (it_j != reg.pc_to_bid.end() && reg.blocks[it_j->second].page_base == pg &&
                it_j->second != bid && it_j->second != fid) {
                uint64_t join_pc = jf;
                uint32_t join_bid = it_j->second;
                SwCondStep c1; uint64_t t1 = 0, f1 = 0;
                if (parse_disp_blk(tid, pg, c1, t1, f1)) {
                    auto it_t1 = reg.pc_to_bid.find(t1), it_f1 = reg.pc_to_bid.find(f1);
                    if (it_t1 != reg.pc_to_bid.end() && it_f1 != reg.pc_to_bid.end()) {
                        SwArm a1, a2, a3; uint64_t j1 = 0, j2 = 0, j3 = 0;
                        bool ok1 = analyze_arm(it_t1->second, pg, a1, j1);
                        if (ok1 && j1 == join_pc) {
                            // 3-way check: f1 is Arm2 -> join
                            bool ok2 = analyze_arm(it_f1->second, pg, a2, j2);
                            if (ok2 && j2 == join_pc) {
                                c0.fall_arm = 0; c0.taken_arm = -1;
                                c1.taken_arm = 1; c1.fall_arm = 2;
                                a1.disp_ic_extra = c1.blk_insns;
                                a2.disp_ic_extra = c1.blk_insns;
                                if (c1.has_imm_setup) {
                                    a1.pre_const_sets.push_back({c1.setup_rd, c1.setup_imm});
                                    a2.pre_const_sets.push_back({c1.setup_rd, c1.setup_imm});
                                    a1.gw_mask |= (1u << c1.setup_rd);
                                    a2.gw_mask |= (1u << c1.setup_rd);
                                }
                                site.conds = {c0, c1};
                                site.arms  = {a_f, a1, a2};
                                site.join_bid = join_bid; site.join_pc = join_pc;
                                matched = true;
                            } else {
                                // 4-way check: f1 is disp2 -> (t2 = Arm2, f2 = Arm3)
                                SwCondStep c2; uint64_t t2 = 0, f2 = 0;
                                if (parse_disp_blk(it_f1->second, pg, c2, t2, f2)) {
                                    auto it_t2 = reg.pc_to_bid.find(t2), it_f2 = reg.pc_to_bid.find(f2);
                                    if (it_t2 != reg.pc_to_bid.end() && it_f2 != reg.pc_to_bid.end() &&
                                        analyze_arm(it_t2->second, pg, a2, j2) && j2 == join_pc &&
                                        analyze_arm(it_f2->second, pg, a3, j3) && j3 == join_pc) {
                                        c0.fall_arm = 0; c0.taken_arm = -1;
                                        c1.taken_arm = 1; c1.fall_arm = -1;
                                        c2.taken_arm = 2; c2.fall_arm = 3;
                                        a1.disp_ic_extra = c1.blk_insns;
                                        a2.disp_ic_extra = c1.blk_insns + c2.blk_insns;
                                        a3.disp_ic_extra = c1.blk_insns + c2.blk_insns;
                                        if (c1.has_imm_setup) {
                                            a1.pre_const_sets.push_back({c1.setup_rd, c1.setup_imm});
                                            a1.gw_mask |= (1u << c1.setup_rd);
                                        }
                                        if (c2.has_imm_setup) {
                                            a2.pre_const_sets.push_back({c2.setup_rd, c2.setup_imm});
                                            a3.pre_const_sets.push_back({c2.setup_rd, c2.setup_imm});
                                            a2.gw_mask |= (1u << c2.setup_rd);
                                            a3.gw_mask |= (1u << c2.setup_rd);
                                        } else if (c1.has_imm_setup) {
                                            a2.pre_const_sets.push_back({c1.setup_rd, c1.setup_imm});
                                            a3.pre_const_sets.push_back({c1.setup_rd, c1.setup_imm});
                                            a2.gw_mask |= (1u << c1.setup_rd);
                                            a3.gw_mask |= (1u << c1.setup_rd);
                                        }
                                        site.conds = {c0, c1, c2};
                                        site.arms  = {a_f, a1, a2, a3};
                                        site.join_bid = join_bid; site.join_pc = join_pc;
                                        matched = true;
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }

        if (!matched) continue;

        uint32_t in_g = 0, out_g = 0, tot_insns = 0, max_arm = 0;
        bool any_ld = false, any_au = false;
        for (const auto& a : site.arms) {
            in_g  |= a.gr_mask;
            out_g |= a.gw_mask;
            tot_insns += a.exec_cnt;
            max_arm = std::max(max_arm, a.exec_cnt);
            if (a.num_loads > 0u) any_ld = true;
            if (a.has_auipc) any_au = true;
        }
        // Every output GPR must also be broadcast as input so unmodified lanes preserve lane 0's value!
        in_g |= out_g;

        // Enforce compact register shuffle budget & latency profitability threshold:
        // Small pure-ALU arms (max_arm < 8) are faster via inline branchless selp; reserve
        // Sub-Warp parallel lanes (bar.warp.sync + shfl.sync) for heavy / load-heavy arms!
        const uint32_t min_arm = (min_tot <= 16u) ? 4u : 8u;
        if (__builtin_popcount(out_g) > 4 || __builtin_popcount(in_g) > 6) continue;
        if (max_arm < min_arm && !(any_ld && max_arm >= 6u && tot_insns >= 16u)) continue;
        if (tot_insns < min_tot && !(any_ld && tot_insns >= 16u)) continue;

        site.site_id         = (uint32_t)plan.sites.size();
        site.all_in_gprs     = in_g;
        site.all_out_gprs    = out_g;
        site.any_loads       = any_ld;
        site.any_auipc       = any_au;
        site.total_arm_insns = tot_insns;

        plan.hdr_bid_to_site[bid] = site.site_id;
        used_bids.insert(bid);
        for (const auto& a : site.arms) used_bids.insert(a.bid);
        for (const auto& c : site.conds) used_bids.insert(c.bid);
        plan.sites.push_back(std::move(site));
    }
    return plan;
}

// ============================================================================
// Emit Site Entry Call in `hdr_bid` (Call Depth 0, R3-FLAT / FLAT)
//   - SIMT-32 (`!%p_wt_en`): jumps straight to `simt_label` (0% overhead!).
//   - MIMD (`%p_wt_en`): wakes parked lanes 1..31 with cmd = 200 + site_id,
//     joins `L_sw_exec_<k>`, receives winner lane's exact GPRs & instret!
//   - On winning-arm s_tlb miss (`%w4 != 0`): falls back to `simt_label` with
//     100% untouched architectural state for exact page-table walk / MMIO / trap!
// ============================================================================
inline void emit_subwarp_site_call_ptx(
    std::ostringstream& ss,
    const SubWarpSite& site,
    const std::string& join_lbl,
    const std::string& simt_lbl)
{
    const uint32_t k = site.site_id;
    const uint64_t cmd = (uint64_t)(P3B_WT_CMD_BASE + k);
    ss << "  @!%p_wt_en bra " << simt_lbl << ";\n"
       << "  mov.u64 %t0, " << cmd << ";\n"
       << "  st.shared.u64 [%wtbase + 0], %t0;\n"
       << "  bar.warp.sync 0xffffffff;\n"
       << "  bra L_sw_exec_" << k << ";\n"
       << "L_sw_ret_" << k << ":\n"
       << "  setp.ne.u32 %p0, %w4, 0; @%p0 bra " << simt_lbl << ";\n"
       << "  add.u32 %w_insns, %w_insns, %w3;\n";
    int64_t pc_delta = (int64_t)(site.join_pc - site.hdr_pc);
    if (pc_delta != 0) ss << "  add.u64 %pc, %pc, " << (uint64_t)pc_delta << ";\n";
    ss << "  bra " << join_lbl << ";\n"
       << simt_lbl << ":\n";
}

// ============================================================================
// Emit Sub-Warp Multi-Arm Speculation Worker Engine (`L_p3b_sw_dispatch`)
//   - Emitted ONCE at call depth 0 right after `L_wt_worker_park`!
//   - Handles command IDs `200..219`.
//   - Every `shfl.sync.idx.b32 ... 0xffffffff` executes with ALL 32 lanes
//     uniformly converged -> 100% Ampere ITS deadlock-free!
// ============================================================================
inline void emit_subwarp_worker_engine_ptx(
    std::ostringstream& ss,
    const RegionInfo& reg,
    const SubWarpRegionPlan& plan,
    bool has_rsz_guard,
    bool emit_standalone_park)
{
    if (plan.sites.empty()) return;

    auto rname = [](uint32_t r) -> std::string {
        return (r == 0u) ? "%rz" : ("%gx" + std::to_string(r));
    };

    if (emit_standalone_park) {
        ss << "L_wt_worker_park:\n"
           << "  bar.warp.sync 0xffffffff;\n"
           << "  ld.shared.u64 %t0, [%wtbase + 0];\n"
           << "  setp.eq.u64 %p0, %t0, 0; @%p0 ret;\n";
    }

    ss << "L_p3b_sw_dispatch:\n"
       << "  cvt.u32.u64 %w0, %t0; sub.u32 %w0, %w0, " << P3B_WT_CMD_BASE << ";\n";
    for (uint32_t k = 0; k < plan.sites.size(); ++k) {
        if (k + 1u == plan.sites.size()) {
            ss << "  bra L_sw_exec_" << k << ";\n";
        } else {
            ss << "  setp.eq.u32 %p0, %w0, " << k << "; @%p0 bra L_sw_exec_" << k << ";\n";
        }
    }
    ss << "\n";

    for (const auto& site : plan.sites) {
        const uint32_t k = site.site_id;
        ss << "L_sw_exec_" << k << ":\n";

        // 1. Register-to-Register Input Broadcast from Lane 0 via shfl.sync (ZERO SMEM!)
        for (uint32_t r = 1u; r < 32u; ++r) {
            if (!(site.all_in_gprs & (1u << r))) continue;
            ss << "  mov.u32 %w0, 0; mov.u32 %w1, 0; setp.eq.u32 %p0, %lane, 0;\n"
               << "  @%p0 mov.b64 {%w0, %w1}, %gx" << r << ";\n"
               << "  shfl.sync.idx.b32 %w0, %w0, 0, 31, 0xffffffff;\n"
               << "  shfl.sync.idx.b32 %w1, %w1, 0, 31, 0xffffffff;\n"
               << "  @!%p0 mov.b64 %gx" << r << ", {%w0, %w1};\n";
        }
        if (site.any_loads) {
            // Pack dynamic (%p_bare << 31) | (%tlb_ctx & 0xFF) from lane 0 so Sv39/Bare changes are 100% exact!
            ss << "  mov.u32 %w2, 0; setp.eq.u32 %p0, %lane, 0;\n"
               << "  @%p0 cvt.u32.u64 %w2, %tlb_ctx; @%p0 selp.u32 %w0, 2147483648, 0, %p_bare; @%p0 or.b32 %w2, %w2, %w0;\n"
               << "  shfl.sync.idx.b32 %w2, %w2, 0, 31, 0xffffffff;\n"
               << "  setp.ne.u32 %p1, %lane, 0;\n"
               << "  and.b32 %w0, %w2, 2147483648; setp.ne.u32 %p0, %w0, 0;\n"
               << "  @%p1 mov.pred %p_bare, %p0;\n"
               << "  and.b32 %w0, %w2, 255; @%p1 cvt.u64.u32 %tlb_ctx, %w0;\n";
        }
        if (site.any_auipc) {
            ss << "  mov.u32 %w0, 0; mov.u32 %w1, 0; setp.eq.u32 %p0, %lane, 0;\n"
               << "  @%p0 mov.b64 {%w0, %w1}, %pc;\n"
               << "  shfl.sync.idx.b32 %w0, %w0, 0, 31, 0xffffffff;\n"
               << "  shfl.sync.idx.b32 %w1, %w1, 0, 31, 0xffffffff;\n"
               << "  @!%p0 mov.b64 %pc, {%w0, %w1};\n";
        }

        ss << "  mov.u32 %w5, 1; mov.u32 %w6, 0; mov.u32 %w7, 0;\n"
           << "  setp.eq.u32 %p0, %lane, 0; @%p0 bra L_sw_l0_" << k << ";\n";
        for (uint32_t m = 0; m < site.arms.size(); ++m) {
            ss << "  setp.eq.u32 %p0, %lane, " << (m + 1u) << "; @%p0 bra L_sw_a_" << k << "_" << m << ";\n";
        }
        ss << "  bra L_sw_join_" << k << ";\n";

        // 2. Lane 0: Evaluates branch condition(s) in parallel -> %w5 = winning lane (1..M), %w7 = hdr_insns + disp_ic
        ss << "L_sw_l0_" << k << ":\n";
        if (site.conds.size() == 1u) {
            const auto& c = site.conds[0];
            ss << "  setp." << rv_br_f3_ptx_cmp(c.f3) << " %p0, " << rname(c.rs1) << ", " << rname(c.rs2) << ";\n"
               << "  selp.u32 %w5, " << (uint32_t)(c.taken_arm + 1) << ", " << (uint32_t)(c.fall_arm + 1) << ", %p0;\n"
               << "  mov.u32 %w7, " << site.hdr_insns << ";\n"
               << "  bra L_sw_join_" << k << ";\n";
        } else {
            // 3-way or 4-way cascade: evaluate c0, c1, [c2] without modifying lane 0 architectural GPRs!
            const auto& c0 = site.conds[0];
            ss << "  setp." << rv_br_f3_ptx_cmp(c0.f3) << " %p1, " << rname(c0.rs1) << ", " << rname(c0.rs2) << ";\n";
            // c1
            const auto& c1 = site.conds[1];
            bool c1_i1 = (c1.has_imm_setup && c1.rs1 == c1.setup_rd);
            bool c1_i2 = (c1.has_imm_setup && c1.rs2 == c1.setup_rd);
            std::string c1_s1 = c1_i1 ? std::to_string(c1.setup_imm) : rname(c1.rs1);
            std::string c1_s2 = c1_i2 ? std::to_string(c1.setup_imm) : rname(c1.rs2);
            if (c1_i1 && c1_i2) { ss << "  mov.u64 %t0, " << c1_s1 << ";\n"; c1_s1 = "%t0"; }
            ss << "  setp." << rv_br_f3_ptx_cmp(c1.f3) << " %p2, " << c1_s1 << ", " << c1_s2 << ";\n";
            if (site.conds.size() == 2u) {
                // !p1 -> arm0 (lane 1); p1 & p2 -> arm1 (lane 2); p1 & !p2 -> arm2 (lane 3)
                ss << "  selp.u32 %w5, 2, 3, %p2;\n"
                   << "  selp.u32 %w5, %w5, 1, %p1;\n"
                   << "  selp.u32 %w7, " << (site.hdr_insns + c1.blk_insns) << ", " << site.hdr_insns << ", %p1;\n"
                   << "  bra L_sw_join_" << k << ";\n";
            } else {
                const auto& c2 = site.conds[2];
                auto resolve_c2 = [&](uint32_t r, bool& is_imm) -> std::string {
                    if (c2.has_imm_setup && r == c2.setup_rd) { is_imm = true; return std::to_string(c2.setup_imm); }
                    if (c1.has_imm_setup && r == c1.setup_rd) { is_imm = true; return std::to_string(c1.setup_imm); }
                    is_imm = false; return rname(r);
                };
                bool c2_i1 = false, c2_i2 = false;
                std::string c2_s1 = resolve_c2(c2.rs1, c2_i1);
                std::string c2_s2 = resolve_c2(c2.rs2, c2_i2);
                if (c2_i1 && c2_i2) { ss << "  mov.u64 %t0, " << c2_s1 << ";\n"; c2_s1 = "%t0"; }
                ss << "  setp." << rv_br_f3_ptx_cmp(c2.f3) << " %p3, " << c2_s1 << ", " << c2_s2 << ";\n"
                   << "  selp.u32 %w5, 3, 4, %p3;\n"
                   << "  selp.u32 %w5, 2, %w5, %p2;\n"
                   << "  selp.u32 %w5, %w5, 1, %p1;\n"
                   << "  selp.u32 %w7, " << (site.hdr_insns + c1.blk_insns) << ", " << (site.hdr_insns + c1.blk_insns + c2.blk_insns) << ", %p2;\n"
                   << "  selp.u32 %w7, %w7, " << site.hdr_insns << ", %p1;\n"
                   << "  bra L_sw_join_" << k << ";\n";
            }
        }

        // 3. Worker Lanes 1..M: Speculatively execute Arms 0..M-1 in parallel!
        for (uint32_t m = 0; m < site.arms.size(); ++m) {
            const auto& arm = site.arms[m];
            const auto& ab  = reg.blocks[arm.bid];
            ss << "L_sw_a_" << k << "_" << m << ":\n";
            for (const auto& kv : arm.pre_const_sets) {
                ss << "  mov.u64 %gx" << kv.first << ", " << kv.second << ";\n";
            }
            for (uint32_t i = 0; i < arm.exec_cnt; ++i) {
                const auto& d = ab.insns[i];
                uint32_t in = d.insn, op = in & 0x7Fu;
                if (op == 0x03u) {
                    uint32_t rd  = (in >> 7) & 31u;
                    uint32_t f3  = (in >> 12) & 7u;
                    uint32_t rs1 = (in >> 15) & 31u;
                    int64_t  imm = rv_imm_i(in);
                    std::string dst = rd ? rname(rd) : std::string();
                    emit_sw_worker_ram_load_ptx(ss, rname(rs1), imm, f3, dst, has_rsz_guard);
                } else {
                    emit_hb_int_alu_ptx(ss, d, site.hdr_pc);
                }
            }
            ss << "  mov.u32 %w7, " << arm.insn_cnt << ";\n"
               << "  bra L_sw_join_" << k << ";\n";
        }

        // 4. All 32 Lanes Reconverge -> Shuffle winning lane's miss flag, instret & GPRs back to Lane 0!
        ss << "L_sw_join_" << k << ":\n"
           << "  shfl.sync.idx.b32 %w5, %w5, 0, 31, 0xffffffff;\n"
           << "  shfl.sync.idx.b32 %w4, %w6, %w5, 31, 0xffffffff;\n"
           << "  shfl.sync.idx.b32 %w3, %w7, %w5, 31, 0xffffffff;\n"
           << "  add.u32 %w3, %w3, %w7;\n"; // On lane 0: %w3 = win_arm_ic + hdr_insns + disp_ic!

        for (uint32_t r = 1u; r < 32u; ++r) {
            if (!(site.all_out_gprs & (1u << r))) continue;
            ss << "  mov.b64 {%w0, %w1}, %gx" << r << ";\n"
               << "  shfl.sync.idx.b32 %w0, %w0, %w5, 31, 0xffffffff;\n"
               << "  shfl.sync.idx.b32 %w1, %w1, %w5, 31, 0xffffffff;\n"
               << "  setp.eq.u32 %p0, %lane, 0; setp.eq.and.u32 %p0, %w4, 0, %p0;\n"
               << "  @%p0 mov.b64 %gx" << r << ", {%w0, %w1};\n";
        }
        ss << "  setp.ne.u32 %p0, %lane, 0; @%p0 bra L_wt_worker_park;\n"
           << "  bra L_sw_ret_" << k << ";\n\n";
    }
}

} // namespace subwarp
} // namespace apex
