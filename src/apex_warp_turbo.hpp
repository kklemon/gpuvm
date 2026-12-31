#pragma once

#include "apex_cfg.hpp"
#include "apex_rvv.hpp"
#include <algorithm>
#include <cstdint>
#include <sstream>
#include <string>
#include <unordered_map>
#include <vector>

namespace apex {

using namespace gpuvm;

// ============================================================================
// Apex-PTX Warp-Turbo 2.0 Linux Memop Intrinsics (Production Mainline Drop-In)
//
// Command ID Allocation (Coordination Contract):
//   0      : Worker exit (`ret;`)
//   1..49  : Warp-Turbo 1.0 / 2.0 bulk memops & SIMD string/mem scans:
//              1  = MEMSET          (single-page 512B/iter v2.u64)
//              2  = MEMCPY64        (single-page 512B/iter v2.u64)
//              3  = MEMCPY32        (single-page 512B/128B/iter)
//              4  = STRLEN64        (256B/iter SWAR zero-byte scan)
//              5  = MEMCMP_BYTE     (32-wide vote.sync.ballot.b32 memcmp)
//              6  = STRCMP_BYTE     (32-wide vote.sync.ballot.b32 strcmp/strncmp)
//              7  = MEMCHR_BYTE     (32-wide vote.sync.ballot.b32 memchr)
//              11 = MP_MEMSET       (Multi-Page Parallel-TLB memset up to 128 KB!)
//              12 = MP_MEMCPY64     (Multi-Page Parallel-TLB memcpy64 up to 128 KB!)
//              13 = MP_MEMCPY32     (Multi-Page Parallel-TLB memcpy32 up to 128 KB!)
//   50..99 : Native RVV 1.0 32-lane SIMT Vector Engine (`apex_rvv.hpp`)
//   100..119: Reserved for P3-A
//   200..219: Reserved for P3-B
//
// Opt-out: `GPUVM_NO_WT=1` (disables all WT), `GPUVM_NO_WT2=1` (WT 1.0 only).
// ============================================================================

static constexpr uint32_t WT_MAILBOX_BYTES = 80u;       // 80B per vCPU warp mailbox (0..63 WT/RVV, 64..79 WDTLB; 16B-aligned!)
static constexpr uint32_t WT_REQ_BIT       = 1u << 30;  // Macro-Shard out_res bit 30
static constexpr uint64_t WT2_MAX_BURST    = 131072ULL; // 128 KB max multi-page burst/call

enum class WtMemopKind : uint32_t {
    NONE            = 0,
    MEMSET          = 1,
    MEMCPY          = 2,
    STRLEN_SWAR64   = 3,
    STRLEN_BYTE_2BB = 4, // BB_A: lbu c, 0(p); beqz c, exit  ->  BB_B: addi p, p, 1; j BB_A
    STRLEN_BYTE_1BB = 5, // BB_A: lbu c, 0(p); addi p, p, 1; bnez c, BB_A
    MEMCMP_BYTE_2BB = 6, // 32-wide SIMD memcmp (ptr-end or countdown)
    STRCMP_BYTE     = 7, // 32-wide SIMD strcmp / strncmp (2-BB or 3-BB)
    MEMCHR_BYTE_2BB = 8, // 32-wide SIMD memchr (ptr-end or countdown)
};

enum class WtBranchKind : uint32_t {
    BLTU     = 0, // ptr < end
    BNE      = 1, // ptr != end
    BGEU     = 2, // lim >= ptr (inclusive last chunk!)
    BNEZ_CNT = 3, // countdown register: addi cnt, cnt, -cnt_dec; bnez cnt, hdr (Pixman 2D blits!)
    UNBOUND  = 4, // unbounded string loop (strcmp)
};

struct WtMemop {
    WtMemopKind  kind        = WtMemopKind::NONE;
    WtBranchKind br_kind     = WtBranchKind::BLTU;
    uint32_t     wt_id       = 0;      // 0..M-1 index in region
    uint32_t     hdr_bid     = 0;      // Global BasicBlock id of loop header
    uint32_t     body2_bid   = 0;      // Second BB id (for 2-BB / 3-BB loops)
    uint64_t     hdr_pc      = 0;      // Physical PC of loop header
    uint64_t     exit_pc     = 0;      // Physical PC of loop exit
    uint32_t     dst_reg     = 0;      // ptr / dst / p1 register
    uint32_t     src_reg     = 0;      // src / p2 register (MEMCPY / MEMCMP / STRCMP)
    uint32_t     val_reg     = 0;      // fill value (MEMSET), target byte (MEMCHR), or char/word (STRLEN)
    uint32_t     end_reg     = 0;      // end / lim / cnt register
    bool         cmp_is_src  = false;  // MEMCPY/MEMCMP: true if branch compares src_reg vs end_reg
    uint32_t     elem_sz     = 0;      // 1, 2, 4, or 8 bytes
    uint32_t     stride      = 0;      // bytes per scalar loop iteration (power-of-2)
    uint32_t     cnt_dec     = 1;      // countdown decrement per iteration (power-of-2)
    uint32_t     loop_insns  = 0;      // RV64 instructions per scalar loop iteration
    // STRLEN_SWAR64 extra registers
    uint32_t     prev_reg    = 0;
    uint32_t     msk_reg     = 0;
    uint32_t     m1_reg      = 0;
    uint32_t     m2_reg      = 0;
    int64_t      ld_off      = 0;
};

struct WtRegionAnalysis {
    bool has_warp_turbo = false;
    std::vector<WtMemop> memops;
    std::unordered_map<uint32_t, uint32_t> bid_to_wt_idx; // global bid -> index in memops
};

// ============================================================================
// Structural Loop Pattern Matchers on Non-Overlapping apex::BasicBlock CFG
// ============================================================================

static inline bool wt_match_memset(const BasicBlock& bb, WtMemop& out, bool enable_wt2) {
    if (!bb.has_back_loop || bb.term != TermKind::BRANCH || bb.insns.size() < 2) return false;
    const size_t e = bb.insns.size() - 1;
    uint32_t br  = bb.insns[e].insn;
    if ((br & 0x7Fu) != 0x63u) return false;
    uint32_t f3  = (br >> 12) & 7u;
    uint32_t rs1 = (br >> 15) & 31u, rs2 = (br >> 20) & 31u;

    WtBranchKind bk;
    uint32_t ptr_reg = 0, end_reg = 0;
    bool is_cnt = false;
    if (f3 == 6u)      { bk = WtBranchKind::BLTU; ptr_reg = rs1; end_reg = rs2; }
    else if (f3 == 1u && rs1 != 0 && rs2 != 0) { bk = WtBranchKind::BNE;  ptr_reg = rs1; end_reg = rs2; }
    else if (f3 == 7u) { bk = WtBranchKind::BGEU; ptr_reg = rs2; end_reg = rs1; }
    else if (enable_wt2 && f3 == 1u && ((rs1 != 0 && rs2 == 0) || (rs1 == 0 && rs2 != 0))) {
        bk = WtBranchKind::BNEZ_CNT;
        end_reg = (rs1 != 0) ? rs1 : rs2;
        is_cnt = true;
    } else return false;

    if (is_cnt) {
        for (size_t i = 0; i < e; ++i) {
            if ((bb.insns[i].insn & 0x7Fu) == 0x23u) {
                ptr_reg = (bb.insns[i].insn >> 15) & 31u;
                break;
            }
        }
    }
    if (ptr_reg == 0 || end_reg == 0 || ptr_reg == end_reg) return false;

    int64_t  ptr_delta = 0, cnt_delta = 0;
    int      addi_cnt  = 0, cnt_addis = 0;
    uint32_t elem_sz   = 0;
    uint32_t val_reg   = 0xFFu;
    std::vector<int64_t> offs;
    offs.reserve(e);

    for (size_t i = 0; i < e; ++i) {
        uint32_t insn = bb.insns[i].insn;
        uint32_t op   = insn & 0x7Fu;
        uint32_t rd   = (insn >> 7) & 31u;
        uint32_t bf3  = (insn >> 12) & 7u;
        uint32_t brs1 = (insn >> 15) & 31u;
        uint32_t brs2 = (insn >> 20) & 31u;
        if (op == 0x23u && bf3 <= 3u) {
            if (brs1 != ptr_reg) return false;
            uint32_t sz = 1u << bf3;
            if (elem_sz == 0) elem_sz = sz;
            else if (elem_sz != sz) return false;
            if (val_reg == 0xFFu) val_reg = brs2;
            else if (val_reg != brs2) return false;
            offs.push_back(ptr_delta + rv_imm_s(insn));
        } else if (op == 0x13u && bf3 == 0u && rd == ptr_reg && brs1 == ptr_reg) {
            int64_t imm = rv_imm_i(insn);
            if (imm <= 0) return false;
            ptr_delta += imm;
            addi_cnt++;
        } else if (is_cnt && (op == 0x13u || op == 0x1Bu) && bf3 == 0u && rd == end_reg && brs1 == end_reg) {
            int64_t imm = rv_imm_i(insn);
            if (imm >= 0) return false;
            cnt_delta += -imm;
            cnt_addis++;
        } else {
            return false;
        }
    }
    if (addi_cnt != 1 || offs.empty() || elem_sz == 0) return false;
    if (is_cnt && (cnt_addis != 1 || cnt_delta <= 0 || (cnt_delta & (cnt_delta - 1)) != 0 || cnt_delta > 1024)) return false;
    if (val_reg == ptr_reg || val_reg == end_reg) return false;
    if (ptr_delta != (int64_t)(offs.size() * elem_sz)) return false;
    if ((ptr_delta & (ptr_delta - 1)) != 0 || ptr_delta > 1024) return false;

    std::sort(offs.begin(), offs.end());
    for (size_t k = 0; k < offs.size(); ++k) {
        if (offs[k] != (int64_t)(k * elem_sz)) return false;
    }

    out.kind       = WtMemopKind::MEMSET;
    out.br_kind    = bk;
    out.hdr_bid    = bb.id;
    out.hdr_pc     = bb.start_pc;
    out.exit_pc    = bb.end_pc;
    out.dst_reg    = ptr_reg;
    out.val_reg    = val_reg;
    out.end_reg    = end_reg;
    out.elem_sz    = elem_sz;
    out.stride     = (uint32_t)ptr_delta;
    out.cnt_dec    = is_cnt ? (uint32_t)cnt_delta : 1u;
    out.loop_insns = (uint32_t)bb.insns.size();
    return true;
}

static inline bool wt_match_memcpy(const BasicBlock& bb, WtMemop& out, bool enable_wt2) {
    if (!bb.has_back_loop || bb.term != TermKind::BRANCH || bb.insns.size() < 4) return false;
    const size_t e = bb.insns.size() - 1;
    uint32_t br  = bb.insns[e].insn;
    if ((br & 0x7Fu) != 0x63u) return false;
    uint32_t f3  = (br >> 12) & 7u;
    uint32_t rs1 = (br >> 15) & 31u, rs2 = (br >> 20) & 31u;

    WtBranchKind bk;
    uint32_t cmp_reg = 0, end_reg = 0;
    bool is_cnt = false;
    if (f3 == 6u)      { bk = WtBranchKind::BLTU; cmp_reg = rs1; end_reg = rs2; }
    else if (f3 == 1u && rs1 != 0 && rs2 != 0) { bk = WtBranchKind::BNE;  cmp_reg = rs1; end_reg = rs2; }
    else if (f3 == 7u) { bk = WtBranchKind::BGEU; cmp_reg = rs2; end_reg = rs1; }
    else if (enable_wt2 && f3 == 1u && ((rs1 != 0 && rs2 == 0) || (rs1 == 0 && rs2 != 0))) {
        bk = WtBranchKind::BNEZ_CNT;
        end_reg = (rs1 != 0) ? rs1 : rs2;
        is_cnt = true;
    } else return false;
    if (!is_cnt && (cmp_reg == 0 || end_reg == 0 || cmp_reg == end_reg)) return false;

    uint32_t src_reg = 0, dst_reg = 0;
    for (size_t i = 0; i < e; ++i) {
        uint32_t op = bb.insns[i].insn & 0x7Fu;
        uint32_t r1 = (bb.insns[i].insn >> 15) & 31u;
        if (op == 0x03u && src_reg == 0) src_reg = r1;
        if (op == 0x23u && dst_reg == 0) dst_reg = r1;
    }
    if (src_reg == 0 || dst_reg == 0 || src_reg == dst_reg) return false;
    if (!is_cnt && (cmp_reg != src_reg && cmp_reg != dst_reg)) return false;
    if (end_reg == src_reg || end_reg == dst_reg) return false;

    int64_t  src_delta = 0, dst_delta = 0, cnt_delta = 0;
    int      src_addis = 0, dst_addis = 0, cnt_addis = 0;
    uint32_t elem_sz   = 0;
    int64_t  reg_off[32];
    uint32_t reg_sz[32];
    bool     reg_valid[32] = {};
    std::vector<int64_t> st_offs;
    st_offs.reserve(e / 2);

    for (size_t i = 0; i < e; ++i) {
        uint32_t insn = bb.insns[i].insn;
        uint32_t op   = insn & 0x7Fu;
        uint32_t rd   = (insn >> 7) & 31u;
        uint32_t bf3  = (insn >> 12) & 7u;
        uint32_t brs1 = (insn >> 15) & 31u;
        uint32_t brs2 = (insn >> 20) & 31u;
        if (op == 0x03u && bf3 <= 6u) {
            if (brs1 != src_reg || rd == 0 || rd == src_reg || rd == dst_reg || rd == end_reg) return false;
            uint32_t sz = 1u << (bf3 & 3u);
            if (elem_sz == 0) elem_sz = sz;
            else if (elem_sz != sz) return false;
            reg_off[rd]   = src_delta + rv_imm_i(insn);
            reg_sz[rd]    = sz;
            reg_valid[rd] = true;
        } else if (op == 0x23u && bf3 <= 3u) {
            if (brs1 != dst_reg || !reg_valid[brs2]) return false;
            uint32_t sz = 1u << bf3;
            if (sz != reg_sz[brs2]) return false;
            int64_t eff_dst_off = dst_delta + rv_imm_s(insn);
            if (eff_dst_off != reg_off[brs2]) return false;
            st_offs.push_back(eff_dst_off);
        } else if (op == 0x13u && bf3 == 0u && rd == brs1) {
            int64_t imm = rv_imm_i(insn);
            if (rd == src_reg)      { if (imm <= 0) return false; src_delta += imm; src_addis++; }
            else if (rd == dst_reg) { if (imm <= 0) return false; dst_delta += imm; dst_addis++; }
            else if (is_cnt && rd == end_reg) { if (imm >= 0) return false; cnt_delta += -imm; cnt_addis++; }
            else return false;
        } else if (is_cnt && op == 0x1Bu && bf3 == 0u && rd == end_reg && brs1 == end_reg) {
            int64_t imm = rv_imm_i(insn);
            if (imm >= 0) return false;
            cnt_delta += -imm;
            cnt_addis++;
        } else {
            return false;
        }
    }
    if (src_addis != 1 || dst_addis != 1 || src_delta != dst_delta || st_offs.empty()) return false;
    if (is_cnt && (cnt_addis != 1 || cnt_delta <= 0 || (cnt_delta & (cnt_delta - 1)) != 0 || cnt_delta > 1024)) return false;
    if (src_delta != (int64_t)(st_offs.size() * elem_sz)) return false;
    if ((src_delta & (src_delta - 1)) != 0 || src_delta > 1024) return false;

    std::sort(st_offs.begin(), st_offs.end());
    for (size_t k = 0; k < st_offs.size(); ++k) {
        if (st_offs[k] != (int64_t)(k * elem_sz)) return false;
    }

    out.kind       = WtMemopKind::MEMCPY;
    out.br_kind    = bk;
    out.hdr_bid    = bb.id;
    out.hdr_pc     = bb.start_pc;
    out.exit_pc    = bb.end_pc;
    out.dst_reg    = dst_reg;
    out.src_reg    = src_reg;
    out.end_reg    = end_reg;
    out.cmp_is_src = (!is_cnt && cmp_reg == src_reg);
    out.elem_sz    = elem_sz;
    out.stride     = (uint32_t)src_delta;
    out.cnt_dec    = is_cnt ? (uint32_t)cnt_delta : 1u;
    out.loop_insns = (uint32_t)bb.insns.size();
    return true;
}

static inline bool wt_match_strlen_swar64(const BasicBlock& bb, WtMemop& out) {
    if (!bb.has_back_loop || bb.term != TermKind::BRANCH || bb.insns.size() != 8) return false;
    uint32_t i0 = bb.insns[0].insn, i1 = bb.insns[1].insn, i2 = bb.insns[2].insn, i3 = bb.insns[3].insn;
    uint32_t i4 = bb.insns[4].insn, i5 = bb.insns[5].insn, i6 = bb.insns[6].insn, i7 = bb.insns[7].insn;
    if ((i0 & 0x707Fu) != 0x3003u) return false;
    uint32_t w = (i0 >> 7) & 31u, p = (i0 >> 15) & 31u;
    int64_t ldoff = rv_imm_i(i0);
    if (ldoff != 8 || w == 0 || p == 0 || w == p) return false;
    uint32_t prev = 0;
    if ((i1 & 0x707Fu) == 0x0013u && ((i1 >> 15) & 31u) == p && rv_imm_i(i1) == 0) {
        prev = (i1 >> 7) & 31u;
    } else if ((i1 & 0xFE00707Fu) == 0x00000033u) {
        uint32_t r1a = (i1 >> 15) & 31u, r1b = (i1 >> 20) & 31u;
        if ((r1a == 0 && r1b == p) || (r1a == p && r1b == 0)) prev = (i1 >> 7) & 31u;
        else return false;
    } else return false;
    if ((i2 & 0x707Fu) != 0x0013u || ((i2 >> 7) & 31u) != p || ((i2 >> 15) & 31u) != p || rv_imm_i(i2) != 8) return false;
    if ((i3 & 0xFE00707Fu) != 0x00000033u) return false;
    uint32_t msk = (i3 >> 7) & 31u, r3a = (i3 >> 15) & 31u, r3b = (i3 >> 20) & 31u;
    uint32_t m1 = (r3a == w) ? r3b : ((r3b == w) ? r3a : 0);
    if (m1 == 0 || msk == 0) return false;
    if ((i4 & 0x707Fu) != 0x4013u || ((i4 >> 7) & 31u) != w || ((i4 >> 15) & 31u) != w || rv_imm_i(i4) != -1) return false;
    if ((i5 & 0xFE00707Fu) != 0x00007033u || ((i5 >> 7) & 31u) != w) return false;
    uint32_t r5a = (i5 >> 15) & 31u, r5b = (i5 >> 20) & 31u;
    if (!((r5a == w && r5b == msk) || (r5a == msk && r5b == w))) return false;
    if ((i6 & 0xFE00707Fu) != 0x00007033u || ((i6 >> 7) & 31u) != msk) return false;
    uint32_t r6a = (i6 >> 15) & 31u, r6b = (i6 >> 20) & 31u;
    uint32_t m2 = (r6a == w) ? r6b : ((r6b == w) ? r6a : 0);
    if (m2 == 0) return false;
    if ((i7 & 0x707Fu) != 0x0063u) return false;
    uint32_t b1 = (i7 >> 15) & 31u, b2 = (i7 >> 20) & 31u;
    if (!((b1 == msk && b2 == 0) || (b1 == 0 && b2 == msk))) return false;

    out.kind       = WtMemopKind::STRLEN_SWAR64;
    out.hdr_bid    = bb.id;
    out.hdr_pc     = bb.start_pc;
    out.exit_pc    = bb.end_pc;
    out.dst_reg    = p;
    out.val_reg    = w;
    out.prev_reg   = prev;
    out.msk_reg    = msk;
    out.m1_reg     = m1;
    out.m2_reg     = m2;
    out.ld_off     = ldoff;
    out.elem_sz    = 8;
    out.stride     = 8;
    out.loop_insns = 8;
    return true;
}

static inline bool wt_match_strlen_byte_2bb(const RegionInfo& reg, const BasicBlock& bbA, WtMemop& out) {
    if (bbA.term != TermKind::BRANCH || bbA.insns.size() != 2) return false;
    uint32_t i0 = bbA.insns[0].insn, i1 = bbA.insns[1].insn;
    if ((i0 & 0x7Fu) != 0x03u) return false;
    uint32_t f3_0 = (i0 >> 12) & 7u;
    if ((f3_0 != 0u && f3_0 != 4u) || rv_imm_i(i0) != 0) return false;
    uint32_t c = (i0 >> 7) & 31u, p = (i0 >> 15) & 31u;
    if (c == 0 || p == 0 || c == p) return false;
    if ((i1 & 0x707Fu) != 0x0063u) return false;
    uint32_t b1 = (i1 >> 15) & 31u, b2 = (i1 >> 20) & 31u;
    if (!((b1 == c && b2 == 0) || (b1 == 0 && b2 == c))) return false;

    auto it = reg.pc_to_bid.find(bbA.end_pc);
    if (it == reg.pc_to_bid.end()) return false;
    const auto& bbB = reg.blocks[it->second];
    if (bbB.page_base != bbA.page_base) return false;
    if (bbB.term != TermKind::JAL || bbB.target_pc != bbA.start_pc || bbB.insns.size() != 2) return false;
    uint32_t j0 = bbB.insns[0].insn, j1 = bbB.insns[1].insn;
    if ((j0 & 0x707Fu) != 0x0013u || ((j0 >> 7) & 31u) != p || ((j0 >> 15) & 31u) != p || rv_imm_i(j0) != 1) return false;
    if ((j1 & 0x7Fu) != 0x6Fu || ((j1 >> 7) & 31u) != 0) return false;

    out.kind       = WtMemopKind::STRLEN_BYTE_2BB;
    out.hdr_bid    = bbA.id;
    out.body2_bid  = bbB.id;
    out.hdr_pc     = bbA.start_pc;
    out.exit_pc    = bbA.target_pc;
    out.dst_reg    = p;
    out.val_reg    = c;
    out.elem_sz    = 1;
    out.stride     = 1;
    out.loop_insns = 4;
    return true;
}

static inline bool wt_match_strlen_byte_1bb(const BasicBlock& bb, WtMemop& out) {
    if (!bb.has_back_loop || bb.term != TermKind::BRANCH || bb.insns.size() != 3) return false;
    uint32_t i0 = bb.insns[0].insn, i1 = bb.insns[1].insn, i2 = bb.insns[2].insn;
    if ((i0 & 0x7Fu) != 0x03u) return false;
    uint32_t f3_0 = (i0 >> 12) & 7u;
    if ((f3_0 != 0u && f3_0 != 4u) || rv_imm_i(i0) != 0) return false;
    uint32_t c = (i0 >> 7) & 31u, p = (i0 >> 15) & 31u;
    if (c == 0 || p == 0 || c == p) return false;
    if ((i1 & 0x707Fu) != 0x0013u || ((i1 >> 7) & 31u) != p || ((i1 >> 15) & 31u) != p || rv_imm_i(i1) != 1) return false;
    if ((i2 & 0x707Fu) != 0x1063u) return false;
    uint32_t b1 = (i2 >> 15) & 31u, b2 = (i2 >> 20) & 31u;
    if (!((b1 == c && b2 == 0) || (b1 == 0 && b2 == c))) return false;

    out.kind       = WtMemopKind::STRLEN_BYTE_1BB;
    out.hdr_bid    = bb.id;
    out.hdr_pc     = bb.start_pc;
    out.exit_pc    = bb.end_pc;
    out.dst_reg    = p;
    out.val_reg    = c;
    out.elem_sz    = 1;
    out.stride     = 1;
    out.loop_insns = 3;
    return true;
}

// 2-BB Byte MEMCMP Recognizer (both forward BB_A->BB_B AND gcc -O2 rotated BB_B->BB_A!):
//   Form 1 (forward): BB_A: lbu c1,0(p1); lbu c2,0(p2); bne c1,c2,exit  ->  BB_B: addi p1,1; addi p2,1; bne/bltu/bnez BB_A
//   Form 2 (rotated): BB_B: beq p1/p2, end, exit_eq  (falls through)  ->  BB_A: lbu c1,0(p1); lbu c2,0(p2); addi p1,1; addi p2,1; beq c1,c2,BB_B
static inline bool wt_match_memcmp_byte_2bb(const RegionInfo& reg, const BasicBlock& bbA, WtMemop& out) {
    auto is_lb0 = [](uint32_t insn, uint32_t& rd, uint32_t& base) -> bool {
        if ((insn & 0x7Fu) != 0x03u) return false;
        uint32_t f3 = (insn >> 12) & 7u;
        if ((f3 != 0u && f3 != 4u) || rv_imm_i(insn) != 0) return false;
        rd = (insn >> 7) & 31u; base = (insn >> 15) & 31u;
        return rd != 0 && base != 0 && rd != base;
    };
    if (bbA.term != TermKind::BRANCH) return false;

    // Form 2 (gcc -O2 rotated): BB_A has 5 insns (lbu c1; lbu c2; addi p1,1; addi p2,1; beq c1,c2,BB_B)
    if (bbA.insns.size() == 5) {
        uint32_t c1 = 0, p1 = 0, c2 = 0, p2 = 0;
        if (is_lb0(bbA.insns[0].insn, c1, p1) && is_lb0(bbA.insns[1].insn, c2, p2) &&
            p1 != p2 && c1 != c2 && c1 != p2 && c2 != p1) {
            int p1i = 0, p2i = 0;
            for (size_t k = 2; k < 4; ++k) {
                uint32_t in = bbA.insns[k].insn;
                if ((in & 0x707Fu) == 0x0013u && rv_imm_i(in) == 1) {
                    uint32_t r = (in >> 7) & 31u;
                    if (((in >> 15) & 31u) == r) { if (r == p1) p1i++; else if (r == p2) p2i++; }
                }
            }
            uint32_t br = bbA.insns[4].insn;
            uint32_t br1 = (br >> 15) & 31u, br2 = (br >> 20) & 31u;
            if (p1i == 1 && p2i == 1 && (br & 0x707Fu) == 0x0063u &&
                ((br1 == c1 && br2 == c2) || (br1 == c2 && br2 == c1))) {
                auto itB = reg.pc_to_bid.find(bbA.target_pc);
                if (itB != reg.pc_to_bid.end()) {
                    const auto& bbB = reg.blocks[itB->second];
                    if (bbB.page_base == bbA.page_base && bbB.end_pc == bbA.start_pc &&
                        bbB.term == TermKind::BRANCH && bbB.insns.size() == 1) {
                        uint32_t bbr = bbB.insns[0].insn;
                        uint32_t bf3 = (bbr >> 12) & 7u, bs1 = (bbr >> 15) & 31u, bs2 = (bbr >> 20) & 31u;
                        // beq ptr, end, exit_eq  (or bgeu ptr, end, exit_eq)
                        if ((bf3 == 0u || bf3 == 7u) && bs1 != 0 && bs2 != 0) {
                            uint32_t end_reg = 0; bool cmp_is_p2 = false;
                            if (bs1 == p1)      { end_reg = bs2; cmp_is_p2 = false; }
                            else if (bs2 == p1 && bf3 == 0u) { end_reg = bs1; cmp_is_p2 = false; }
                            else if (bs1 == p2) { end_reg = bs2; cmp_is_p2 = true; }
                            else if (bs2 == p2 && bf3 == 0u) { end_reg = bs1; cmp_is_p2 = true; }
                            if (end_reg != 0 && end_reg != p1 && end_reg != p2 && end_reg != c1 && end_reg != c2) {
                                out.kind = WtMemopKind::MEMCMP_BYTE_2BB;
                                out.br_kind = (bf3 == 7u) ? WtBranchKind::BLTU : WtBranchKind::BNE;
                                out.hdr_bid = bbA.id; out.body2_bid = bbB.id;
                                out.hdr_pc = bbA.start_pc; out.exit_pc = bbA.end_pc;
                                out.dst_reg = p1; out.src_reg = p2; out.end_reg = end_reg;
                                out.cmp_is_src = cmp_is_p2; out.elem_sz = 1; out.stride = 1; out.cnt_dec = 1;
                                out.loop_insns = 6;
                                return true;
                            }
                        }
                    }
                }
            }
        }
    }

    if (bbA.insns.size() != 3) return false;
    uint32_t i0 = bbA.insns[0].insn, i1 = bbA.insns[1].insn, i2 = bbA.insns[2].insn;
    uint32_t c1 = 0, p1 = 0, c2 = 0, p2 = 0;
    if (!is_lb0(i0, c1, p1) || !is_lb0(i1, c2, p2)) return false;
    if (p1 == p2 || c1 == c2 || c1 == p2 || c2 == p1) return false;
    // bne c1, c2, exit
    if ((i2 & 0x707Fu) != 0x1063u) return false;
    uint32_t br1 = (i2 >> 15) & 31u, br2 = (i2 >> 20) & 31u;
    if (!((br1 == c1 && br2 == c2) || (br1 == c2 && br2 == c1))) return false;

    auto it = reg.pc_to_bid.find(bbA.end_pc);
    if (it == reg.pc_to_bid.end()) return false;
    const auto& bbB = reg.blocks[it->second];
    if (bbB.page_base != bbA.page_base || bbB.term != TermKind::BRANCH || bbB.target_pc != bbA.start_pc) return false;
    if (bbB.insns.size() < 3 || bbB.insns.size() > 4) return false;

    const size_t be = bbB.insns.size() - 1;
    uint32_t bbr = bbB.insns[be].insn;
    if ((bbr & 0x7Fu) != 0x63u) return false;
    uint32_t bf3 = (bbr >> 12) & 7u, brs1 = (bbr >> 15) & 31u, brs2 = (bbr >> 20) & 31u;

    WtBranchKind bk;
    uint32_t end_reg = 0;
    bool cmp_is_p2 = false, is_cnt = false;
    if (bf3 == 6u || (bf3 == 1u && brs1 != 0 && brs2 != 0)) {
        bk = (bf3 == 6u) ? WtBranchKind::BLTU : WtBranchKind::BNE;
        if (brs1 == p1)      { end_reg = brs2; cmp_is_p2 = false; }
        else if (brs1 == p2) { end_reg = brs2; cmp_is_p2 = true; }
        else return false;
    } else if (bf3 == 1u && ((brs1 != 0 && brs2 == 0) || (brs1 == 0 && brs2 != 0))) {
        bk = WtBranchKind::BNEZ_CNT;
        end_reg = (brs1 != 0) ? brs1 : brs2;
        is_cnt = true;
    } else return false;
    if (end_reg == 0 || end_reg == p1 || end_reg == p2 || end_reg == c1 || end_reg == c2) return false;

    int p1_inc = 0, p2_inc = 0, cnt_dec = 0;
    for (size_t k = 0; k < be; ++k) {
        uint32_t insn = bbB.insns[k].insn;
        uint32_t op = insn & 0x7Fu, f3 = (insn >> 12) & 7u;
        uint32_t rd = (insn >> 7) & 31u, rs1 = (insn >> 15) & 31u;
        if (op == 0x13u && f3 == 0u && rd == rs1) {
            int64_t imm = rv_imm_i(insn);
            if (rd == p1 && imm == 1) p1_inc++;
            else if (rd == p2 && imm == 1) p2_inc++;
            else if (is_cnt && rd == end_reg && imm == -1) cnt_dec++;
            else return false;
        } else return false;
    }
    if (p1_inc != 1 || p2_inc != 1 || (is_cnt ? (cnt_dec != 1) : (cnt_dec != 0))) return false;

    out.kind       = WtMemopKind::MEMCMP_BYTE_2BB;
    out.br_kind    = bk;
    out.hdr_bid    = bbA.id;
    out.body2_bid  = bbB.id;
    out.hdr_pc     = bbA.start_pc;
    out.exit_pc    = bbA.target_pc;
    out.dst_reg    = p1;
    out.src_reg    = p2;
    out.end_reg    = end_reg;
    out.cmp_is_src = cmp_is_p2;
    out.elem_sz    = 1;
    out.stride     = 1;
    out.cnt_dec    = 1;
    out.loop_insns = (uint32_t)(bbA.insns.size() + bbB.insns.size());
    return true;
}

// 2-BB / 3-BB Byte STRCMP / STRNCMP Recognizer:
//   Form A (2-BB): BB_A: lbu c1,0(p1); lbu c2,0(p2); beqz c1, exit_eq  ->  BB_B: addi p1,1; addi p2,1; beq c1,c2,BB_A
//   Form B (3-BB): BB_A: lbu c1,0(p1); lbu c2,0(p2); bne c1,c2, exit   ->  BB_B: beqz c1, exit -> BB_C: addi p1,1; addi p2,1; (j BB_A | addi n,-1; bnez n, BB_A)
static inline bool wt_match_strcmp_byte(const RegionInfo& reg, const BasicBlock& bbA, WtMemop& out) {
    if (bbA.term != TermKind::BRANCH || bbA.insns.size() != 3) return false;
    uint32_t i0 = bbA.insns[0].insn, i1 = bbA.insns[1].insn, i2 = bbA.insns[2].insn;
    auto is_lb0 = [](uint32_t insn, uint32_t& rd, uint32_t& base) -> bool {
        if ((insn & 0x7Fu) != 0x03u) return false;
        uint32_t f3 = (insn >> 12) & 7u;
        if ((f3 != 0u && f3 != 4u) || rv_imm_i(insn) != 0) return false;
        rd = (insn >> 7) & 31u; base = (insn >> 15) & 31u;
        return rd != 0 && base != 0 && rd != base;
    };
    uint32_t c1 = 0, p1 = 0, c2 = 0, p2 = 0;
    if (!is_lb0(i0, c1, p1) || !is_lb0(i1, c2, p2)) return false;
    if (p1 == p2 || c1 == c2 || c1 == p2 || c2 == p1) return false;

    uint32_t bf3 = (i2 >> 12) & 7u, br1 = (i2 >> 15) & 31u, br2 = (i2 >> 20) & 31u;
    bool a_is_beqz_c = (bf3 == 0u) && ((br1 == c1 && br2 == 0) || (br1 == 0 && br2 == c1) || (br1 == c2 && br2 == 0) || (br1 == 0 && br2 == c2));
    bool a_is_bne_cc = (bf3 == 1u) && ((br1 == c1 && br2 == c2) || (br1 == c2 && br2 == c1));
    bool a_is_beq_cc = (bf3 == 0u) && ((br1 == c1 && br2 == c2) || (br1 == c2 && br2 == c1));

    // Form C (gcc -O2 rotated 2-BB): BB_B: addi p1,1; addi p2,1; beqz c1/c2, exit (falls through to BB_A)
    //                                BB_A: lbu c1,0(p1); lbu c2,0(p2); beq c1,c2,BB_B
    if (a_is_beq_cc) {
        auto itRot = reg.pc_to_bid.find(bbA.target_pc);
        if (itRot != reg.pc_to_bid.end()) {
            const auto& bbB = reg.blocks[itRot->second];
            if (bbB.page_base == bbA.page_base && bbB.end_pc == bbA.start_pc &&
                bbB.term == TermKind::BRANCH && bbB.insns.size() == 3) {
                int p1i = 0, p2i = 0;
                for (size_t k = 0; k < 2; ++k) {
                    uint32_t in = bbB.insns[k].insn;
                    if ((in & 0x707Fu) == 0x0013u && rv_imm_i(in) == 1) {
                        uint32_t r = (in >> 7) & 31u;
                        if (((in >> 15) & 31u) == r) { if (r == p1) p1i++; else if (r == p2) p2i++; }
                    }
                }
                uint32_t j2 = bbB.insns[2].insn;
                uint32_t q1 = (j2 >> 15) & 31u, q2 = (j2 >> 20) & 31u;
                bool b_beqz = ((j2 & 0x707Fu) == 0x0063u) &&
                    ((q1 == c1 && q2 == 0) || (q1 == 0 && q2 == c1) || (q1 == c2 && q2 == 0) || (q1 == 0 && q2 == c2));
                if (p1i == 1 && p2i == 1 && b_beqz) {
                    out.kind = WtMemopKind::STRCMP_BYTE;
                    out.br_kind = WtBranchKind::UNBOUND;
                    out.hdr_bid = bbA.id; out.body2_bid = bbB.id;
                    out.hdr_pc = bbA.start_pc; out.exit_pc = bbA.end_pc;
                    out.dst_reg = p1; out.src_reg = p2;
                    out.elem_sz = 1; out.stride = 1; out.loop_insns = 6;
                    return true;
                }
            }
        }
        return false;
    }
    if (!a_is_beqz_c && !a_is_bne_cc) return false;

    auto itB = reg.pc_to_bid.find(bbA.end_pc);
    if (itB == reg.pc_to_bid.end()) return false;
    const auto& bbB = reg.blocks[itB->second];
    if (bbB.page_base != bbA.page_base) return false;

    // Form A (2-BB): BB_A checks beqz c1 -> BB_B: addi p1,1; addi p2,1; beq c1, c2, BB_A
    if (a_is_beqz_c && bbB.term == TermKind::BRANCH && bbB.target_pc == bbA.start_pc && bbB.insns.size() == 3) {
        int p1i = 0, p2i = 0;
        for (size_t k = 0; k < 2; ++k) {
            uint32_t in = bbB.insns[k].insn;
            if ((in & 0x707Fu) != 0x0013u || rv_imm_i(in) != 1) return false;
            uint32_t r = (in >> 7) & 31u;
            if (((in >> 15) & 31u) != r) return false;
            if (r == p1) p1i++; else if (r == p2) p2i++; else return false;
        }
        uint32_t j2 = bbB.insns[2].insn;
        if (p1i == 1 && p2i == 1 && (j2 & 0x707Fu) == 0x0063u) {
            uint32_t q1 = (j2 >> 15) & 31u, q2 = (j2 >> 20) & 31u;
            if ((q1 == c1 && q2 == c2) || (q1 == c2 && q2 == c1)) {
                out.kind = WtMemopKind::STRCMP_BYTE;
                out.br_kind = WtBranchKind::UNBOUND;
                out.hdr_bid = bbA.id; out.body2_bid = bbB.id;
                out.hdr_pc = bbA.start_pc; out.exit_pc = bbA.target_pc;
                out.dst_reg = p1; out.src_reg = p2;
                out.elem_sz = 1; out.stride = 1; out.loop_insns = 6;
                return true;
            }
        }
    }

    // Form B (3-BB): BB_A checks bne c1,c2 (or beqz c1), BB_B checks the other, BB_C increments & loops
    if (bbB.term == TermKind::BRANCH && bbB.insns.size() == 1) {
        uint32_t b1 = bbB.insns[0].insn;
        uint32_t f3b = (b1 >> 12) & 7u, x1 = (b1 >> 15) & 31u, x2 = (b1 >> 20) & 31u;
        bool b_ok = a_is_bne_cc
            ? (f3b == 0u && ((x1 == c1 && x2 == 0) || (x1 == 0 && x2 == c1) || (x1 == c2 && x2 == 0) || (x1 == 0 && x2 == c2)))
            : (f3b == 1u && ((x1 == c1 && x2 == c2) || (x1 == c2 && x2 == c1)));
        if (!b_ok) return false;
        auto itC = reg.pc_to_bid.find(bbB.end_pc);
        if (itC == reg.pc_to_bid.end()) return false;
        const auto& bbC = reg.blocks[itC->second];
        if (bbC.page_base != bbA.page_base) return false;

        if (bbC.term == TermKind::JAL && bbC.target_pc == bbA.start_pc && bbC.insns.size() == 3) {
            int p1i = 0, p2i = 0;
            for (size_t k = 0; k < 2; ++k) {
                uint32_t in = bbC.insns[k].insn;
                if ((in & 0x707Fu) != 0x0013u || rv_imm_i(in) != 1) return false;
                uint32_t r = (in >> 7) & 31u;
                if (((in >> 15) & 31u) != r) return false;
                if (r == p1) p1i++; else if (r == p2) p2i++; else return false;
            }
            if (p1i == 1 && p2i == 1 && ((bbC.insns[2].insn >> 7) & 31u) == 0) {
                out.kind = WtMemopKind::STRCMP_BYTE;
                out.br_kind = WtBranchKind::UNBOUND;
                out.hdr_bid = bbA.id; out.body2_bid = bbB.id;
                out.hdr_pc = bbA.start_pc; out.exit_pc = bbA.target_pc;
                out.dst_reg = p1; out.src_reg = p2;
                out.elem_sz = 1; out.stride = 1; out.loop_insns = 7;
                return true;
            }
        }
        // strncmp variant: BB_C ends with bnez cnt, BB_A or bne/bltu p1, end, BB_A
        if (bbC.term == TermKind::BRANCH && bbC.target_pc == bbA.start_pc && (bbC.insns.size() == 3 || bbC.insns.size() == 4)) {
            const size_t ce = bbC.insns.size() - 1;
            uint32_t cbr = bbC.insns[ce].insn;
            uint32_t cf3 = (cbr >> 12) & 7u, cs1 = (cbr >> 15) & 31u, cs2 = (cbr >> 20) & 31u;
            WtBranchKind bk;
            uint32_t end_reg = 0;
            bool cmp_is_p2 = false, is_cnt = false;
            if (cf3 == 6u || (cf3 == 1u && cs1 != 0 && cs2 != 0)) {
                bk = (cf3 == 6u) ? WtBranchKind::BLTU : WtBranchKind::BNE;
                if (cs1 == p1) { end_reg = cs2; cmp_is_p2 = false; }
                else if (cs1 == p2) { end_reg = cs2; cmp_is_p2 = true; }
                else return false;
            } else if (cf3 == 1u && ((cs1 != 0 && cs2 == 0) || (cs1 == 0 && cs2 != 0))) {
                bk = WtBranchKind::BNEZ_CNT;
                end_reg = (cs1 != 0) ? cs1 : cs2;
                is_cnt = true;
            } else return false;
            if (end_reg == 0 || end_reg == p1 || end_reg == p2 || end_reg == c1 || end_reg == c2) return false;
            int p1i = 0, p2i = 0, cntd = 0;
            for (size_t k = 0; k < ce; ++k) {
                uint32_t in = bbC.insns[k].insn;
                if ((in & 0x707Fu) != 0x0013u) return false;
                uint32_t r = (in >> 7) & 31u;
                if (((in >> 15) & 31u) != r) return false;
                int64_t imm = rv_imm_i(in);
                if (r == p1 && imm == 1) p1i++;
                else if (r == p2 && imm == 1) p2i++;
                else if (is_cnt && r == end_reg && imm == -1) cntd++;
                else return false;
            }
            if (p1i == 1 && p2i == 1 && (is_cnt ? (cntd == 1) : (cntd == 0))) {
                out.kind = WtMemopKind::STRCMP_BYTE;
                out.br_kind = bk;
                out.hdr_bid = bbA.id; out.body2_bid = bbB.id;
                out.hdr_pc = bbA.start_pc; out.exit_pc = bbA.target_pc;
                out.dst_reg = p1; out.src_reg = p2; out.end_reg = end_reg;
                out.cmp_is_src = cmp_is_p2;
                out.elem_sz = 1; out.stride = 1; out.cnt_dec = 1;
                out.loop_insns = (uint32_t)(4 + bbC.insns.size());
                return true;
            }
        }
    }
    return false;
}

// 2-BB Byte MEMCHR Recognizer:
//   BB_A: lbu c, 0(p); beq c, target, exit_found
//   BB_B: addi p, p, 1; [addi cnt, -1]; (bne/bltu p, end, BB_A | bnez cnt, BB_A)
static inline bool wt_match_memchr_byte_2bb(const RegionInfo& reg, const BasicBlock& bbA, WtMemop& out) {
    if (bbA.term != TermKind::BRANCH || bbA.insns.size() != 2) return false;
    uint32_t i0 = bbA.insns[0].insn, i1 = bbA.insns[1].insn;
    if ((i0 & 0x7Fu) != 0x03u) return false;
    uint32_t f3_0 = (i0 >> 12) & 7u;
    if (f3_0 != 4u || rv_imm_i(i0) != 0) return false; // lbu c, 0(p)
    uint32_t c = (i0 >> 7) & 31u, p = (i0 >> 15) & 31u;
    if (c == 0 || p == 0 || c == p) return false;
    uint32_t b1 = (i1 >> 15) & 31u, b2 = (i1 >> 20) & 31u;
    uint32_t tgt = (b1 == c) ? b2 : ((b2 == c) ? b1 : 0xFFu);
    if (tgt == 0xFFu || tgt == p) return false;

    // Form 2 (gcc -O2 rotated 2-BB): BB_B: addi p,p,1; beq end,p,exit  (falls through to BB_A)
    //                                BB_A: lbu c,0(p); bne c,target,BB_B
    if ((i1 & 0x707Fu) == 0x1063u) { // bne c, target, BB_B
        auto itRot = reg.pc_to_bid.find(bbA.target_pc);
        if (itRot == reg.pc_to_bid.end()) return false;
        const auto& bbB = reg.blocks[itRot->second];
        if (bbB.page_base != bbA.page_base || bbB.end_pc != bbA.start_pc ||
            bbB.term != TermKind::BRANCH || bbB.insns.size() != 2) return false;
        uint32_t j0 = bbB.insns[0].insn, j1 = bbB.insns[1].insn;
        if ((j0 & 0x707Fu) != 0x0013u || ((j0 >> 7) & 31u) != p || ((j0 >> 15) & 31u) != p || rv_imm_i(j0) != 1) return false;
        uint32_t jf3 = (j1 >> 12) & 7u, js1 = (j1 >> 15) & 31u, js2 = (j1 >> 20) & 31u;
        if (jf3 != 0u && jf3 != 7u) return false; // beq end,p or bgeu p,end
        uint32_t end_reg = 0;
        if (js1 == p) end_reg = js2;
        else if (js2 == p && jf3 == 0u) end_reg = js1;
        else return false;
        if (end_reg == 0 || end_reg == p || end_reg == c || end_reg == tgt) return false;
        out.kind = WtMemopKind::MEMCHR_BYTE_2BB;
        out.br_kind = (jf3 == 7u) ? WtBranchKind::BLTU : WtBranchKind::BNE;
        out.hdr_bid = bbA.id; out.body2_bid = bbB.id;
        out.hdr_pc = bbA.start_pc; out.exit_pc = bbA.end_pc;
        out.dst_reg = p; out.val_reg = tgt; out.end_reg = end_reg;
        out.elem_sz = 1; out.stride = 1; out.cnt_dec = 1; out.loop_insns = 4;
        return true;
    }

    if ((i1 & 0x707Fu) != 0x0063u) return false; // beq c, target, exit

    auto it = reg.pc_to_bid.find(bbA.end_pc);
    if (it == reg.pc_to_bid.end()) return false;
    const auto& bbB = reg.blocks[it->second];
    if (bbB.page_base != bbA.page_base || bbB.term != TermKind::BRANCH || bbB.target_pc != bbA.start_pc) return false;
    if (bbB.insns.size() < 2 || bbB.insns.size() > 3) return false;

    const size_t be = bbB.insns.size() - 1;
    uint32_t bbr = bbB.insns[be].insn;
    if ((bbr & 0x7Fu) != 0x63u) return false;
    uint32_t bf3 = (bbr >> 12) & 7u, brs1 = (bbr >> 15) & 31u, brs2 = (bbr >> 20) & 31u;
    WtBranchKind bk;
    uint32_t end_reg = 0;
    bool is_cnt = false;
    if ((bf3 == 6u || (bf3 == 1u && brs2 != 0)) && brs1 == p) {
        bk = (bf3 == 6u) ? WtBranchKind::BLTU : WtBranchKind::BNE;
        end_reg = brs2;
    } else if (bf3 == 1u && ((brs1 != 0 && brs2 == 0) || (brs1 == 0 && brs2 != 0))) {
        bk = WtBranchKind::BNEZ_CNT;
        end_reg = (brs1 != 0) ? brs1 : brs2;
        is_cnt = true;
    } else return false;
    if (end_reg == 0 || end_reg == p || end_reg == c || end_reg == tgt) return false;

    int pi = 0, cd = 0;
    for (size_t k = 0; k < be; ++k) {
        uint32_t in = bbB.insns[k].insn;
        if ((in & 0x707Fu) != 0x0013u) return false;
        uint32_t r = (in >> 7) & 31u;
        if (((in >> 15) & 31u) != r) return false;
        int64_t imm = rv_imm_i(in);
        if (r == p && imm == 1) pi++;
        else if (is_cnt && r == end_reg && imm == -1) cd++;
        else return false;
    }
    if (pi != 1 || (is_cnt ? (cd != 1) : (cd != 0))) return false;

    out.kind       = WtMemopKind::MEMCHR_BYTE_2BB;
    out.br_kind    = bk;
    out.hdr_bid    = bbA.id;
    out.body2_bid  = bbB.id;
    out.hdr_pc     = bbA.start_pc;
    out.exit_pc    = bbA.target_pc;
    out.dst_reg    = p;
    out.val_reg    = tgt;
    out.end_reg    = end_reg;
    out.elem_sz    = 1;
    out.stride     = 1;
    out.cnt_dec    = 1;
    out.loop_insns = (uint32_t)(bbA.insns.size() + bbB.insns.size());
    return true;
}

// Run full-region transparent Warp-Turbo 1.0 + 2.0 pattern recognition
inline WtRegionAnalysis analyze_warp_turbo(const RegionInfo& reg, bool enable_wt2 = true) {
    WtRegionAnalysis res;
    for (const auto& bb : reg.blocks) {
        WtMemop m;
        bool matched =
            wt_match_memset(bb, m, enable_wt2) ||
            wt_match_memcpy(bb, m, enable_wt2) ||
            wt_match_strlen_swar64(bb, m) ||
            wt_match_strlen_byte_2bb(reg, bb, m) ||
            wt_match_strlen_byte_1bb(bb, m) ||
            (enable_wt2 && (wt_match_memcmp_byte_2bb(reg, bb, m) ||
                            wt_match_strcmp_byte(reg, bb, m) ||
                            wt_match_memchr_byte_2bb(reg, bb, m)));
        if (matched) {
            m.wt_id = (uint32_t)res.memops.size();
            res.bid_to_wt_idx[bb.id] = m.wt_id;
            res.memops.push_back(m);
        }
    }
    res.has_warp_turbo = !res.memops.empty();
    return res;
}

// ============================================================================
// Shared PTX Emitters for Flat, R3-Flat, & Macro-Shard Kernels
// ============================================================================

static inline void emit_wt_page_translate(
    std::ostringstream& ss,
    std::ostringstream& cold_ss,
    const std::string& va_reg,
    bool is_write,
    const std::string& out_host_reg,
    const std::string& lsc,
    const std::string& lpfx,
    uint32_t wret_id,
    const char* walk_label,
    const char* wret_pfx)
{
    std::string lok  = lpfx + "_ok";
    std::string lmis = lpfx + "_mis";

    ss << "  mov.u64 %va, " << va_reg << ";\n"
       << "  and.b64 %vpg, %va, 18446744073709547520;\n"
       << "  cvt.u32.u64 %w0, %va; shr.u32 %w1, %w0, 12; shr.u32 %w2, %w1, 11; xor.b32 %w1, %w1, %w2; and.b32 %w1, %w1, %tlb_mask;\n"
       << "  shl.b32 %soff, %w1, 4; add.u32 %soff, %tlb_sbase, %soff;\n"
       << "  ld.shared.v2.u64 {%tag, %delta}, [%soff];\n"
       << "  or.b64 %vpg_ctx, %vpg, %tlb_ctx;\n"
       << "  and.b64 %chk64, %tag, " << (is_write ? "18446744073709551549" : "18446744073709551612") << ";\n"
       << "  setp.ne.u64 %p0, %chk64, %vpg_ctx; @%p0 bra " << lmis << ";\n"
       << "  add.u64 " << out_host_reg << ", %va, %delta;\n"
       << lok << ":\n";

    cold_ss << lmis << ":\n"
            << "  mov.u32 %w_acc, " << (is_write ? 2 : 1) << ";\n"
            << "  mov.u32 %w_ret, " << wret_id << ";\n"
            << "  bra " << walk_label << ";\n"
            << wret_pfx << wret_id << ":\n"
            << "  setp.eq.u64 %p0, %w_tag, 2048; @%p0 bra " << lsc << ";\n";
    if (is_write) {
        cold_ss << "  and.b64 %t6, %w_tag, 1; setp.ne.u64 %p0, %t6, 0; @%p0 bra " << lsc << ";\n";
    }
    cold_ss << "  add.u64 " << out_host_reg << ", %va, %w_delta;\n"
            << "  bra " << lok << ";\n";
}

static inline void emit_wt_fb_dirty_check(std::ostringstream& ss, const std::string& host_ptr_reg) {
    ss << "  sub.u64 %t6, " << host_ptr_reg << ", %ram;\n"
       << "  setp.ge.u64 %p0, %t6, %rsz; @%p0 st.global.u32 [%vm + " << offsetof(VmState, fb_dirty_gpu) << "], 1;\n";
}

// Compute total remaining bytes into %t0 for BLTU/BNE/BGEU/BNEZ_CNT, branching to `lsc` if invalid!
static inline void emit_wt_calc_total_bytes(
    std::ostringstream& ss, const WtMemop& m,
    const std::string& rc_s, const std::string& re_s, const std::string& lsc)
{
    if (m.br_kind == WtBranchKind::BLTU) {
        ss << "  setp.ge.u64 %p0, " << rc_s << ", " << re_s << "; @%p0 bra " << lsc << ";\n"
           << "  sub.u64 %t0, " << re_s << ", " << rc_s << ";\n";
        if (m.stride > 1) {
            ss << "  add.u64 %t0, %t0, " << (m.stride - 1) << "; and.b64 %t0, %t0, " << (~(uint64_t)(m.stride - 1)) << ";\n";
        }
    } else if (m.br_kind == WtBranchKind::BNE) {
        ss << "  setp.ge.u64 %p0, " << rc_s << ", " << re_s << "; @%p0 bra " << lsc << ";\n"
           << "  sub.u64 %t0, " << re_s << ", " << rc_s << ";\n";
        if (m.stride > 1) {
            ss << "  and.b64 %t1, %t0, " << (m.stride - 1) << "; setp.ne.u64 %p0, %t1, 0; @%p0 bra " << lsc << ";\n";
        }
    } else if (m.br_kind == WtBranchKind::BGEU) {
        ss << "  setp.gt.u64 %p0, " << rc_s << ", " << re_s << "; @%p0 bra " << lsc << ";\n"
           << "  sub.u64 %t0, " << re_s << ", " << rc_s << ";\n"
           << "  and.b64 %t0, %t0, " << (~(uint64_t)(m.stride - 1)) << "; add.u64 %t0, %t0, " << m.stride << ";\n";
    } else if (m.br_kind == WtBranchKind::BNEZ_CNT) {
        uint32_t dec_sh = __builtin_ctz(m.cnt_dec);
        uint32_t str_sh = __builtin_ctz(m.stride);
        ss << "  setp.eq.u64 %p0, " << re_s << ", 0; @%p0 bra " << lsc << ";\n"
           << "  setp.gt.u64 %p0, " << re_s << ", 4294967296; @%p0 bra " << lsc << ";\n";
        if (m.cnt_dec > 1) {
            ss << "  and.b64 %t1, " << re_s << ", " << (m.cnt_dec - 1) << "; setp.ne.u64 %p0, %t1, 0; @%p0 bra " << lsc << ";\n";
        }
        ss << "  mov.u64 %t0, " << re_s << ";\n";
        if (dec_sh > 0) ss << "  shr.u64 %t0, %t0, " << dec_sh << ";\n";
        if (str_sh > 0) ss << "  shl.b64 %t0, %t0, " << str_sh << ";\n";
    }
}

inline void emit_wt_block_prologue(
    std::ostringstream& ss,
    std::ostringstream& cold_ss,
    const WtMemop& m,
    uint32_t wt_local_idx,
    bool is_macro,
    uint32_t commit_packed_slot,
    uint32_t& next_wret_id,
    const char* walk_label,
    const char* wret_pfx,
    bool enable_wt2 = true)
{
    auto rname = [](uint32_t r) -> std::string {
        return (r == 0) ? "%rz" : ("%gx" + std::to_string(r));
    };
    std::string lsc   = "L_wt_sc_" + std::to_string(m.wt_id);
    std::string lpfx1 = "L_wt_t1_" + std::to_string(m.wt_id);
    std::string lpfx2 = "L_wt_t2_" + std::to_string(m.wt_id);

    auto mb = [&](uint32_t off) -> std::string {
        if (is_macro) return "[%sregs + " + std::to_string(368u + off) + "]";
        return (off == 0) ? "[%wtbase]" : ("[%wtbase + " + std::to_string(off) + "]");
    };

    auto emit_fire = [&]() {
        if (!is_macro) {
            ss << "  mov.u32 %wt_ret, " << wt_local_idx << ";\n"
               << "  bra L_wt_exec;\n";
        } else {
            ss << "  mov.u32 %next_slot, " << commit_packed_slot << ";\n"
               << "  mov.u32 %bail_flag, " << WT_REQ_BIT << ";\n"
               << "  bra L_sh_ret;\n";
        }
    };

    ss << "  @!%p_wt_en bra " << lsc << ";\n";

    if (m.kind == WtMemopKind::MEMSET) {
        std::string rd_s = rname(m.dst_reg), rv_s = rname(m.val_reg), re_s = rname(m.end_reg);
        emit_wt_calc_total_bytes(ss, m, rd_s, re_s, lsc);

        uint64_t chunk_align = std::max<uint64_t>(m.stride, 8ULL);
        ss << "  and.b64 %t3, " << rd_s << ", 7; setp.ne.u64 %p0, %t3, 0; @%p0 bra " << lsc << ";\n"
           << "  and.b64 %t1, " << rd_s << ", 4095; sub.u64 %t1, 4096, %t1;\n";

        if (enable_wt2) {
            // Allow multi-page burst up to WT2_MAX_BURST (128 KB)!
            ss << "  min.u64 %t2, %t0, " << WT2_MAX_BURST << ";\n"
               << "  and.b64 %t2, %t2, " << (~(chunk_align - 1)) << ";\n"
               << "  setp.lt.u64 %p0, %t2, 64; @%p0 bra " << lsc << ";\n"
               // Verify first-page chunk is >= chunk_align (else fall back to scalar on partial tail page)
               << "  min.u64 %t3, %t2, %t1; and.b64 %t3, %t3, " << (~(chunk_align - 1)) << ";\n"
               << "  setp.eq.u64 %p0, %t3, 0; @%p0 bra " << lsc << ";\n"
               << "  setp.eq.u64 %p0, %t2, %t0; selp.u32 %w1, 1, 0, %p0;\n"
               << "  st.shared.u32 " << mb(48) << ", %w1;\n"
               << "  st.shared.u64 " << mb(24) << ", %t2;\n";
        } else {
            ss << "  min.u64 %t2, %t0, %t1;\n"
               << "  and.b64 %t2, %t2, " << (~(chunk_align - 1)) << ";\n"
               << "  setp.lt.u64 %p0, %t2, 64; @%p0 bra " << lsc << ";\n"
               << "  setp.eq.u64 %p0, %t2, %t0; selp.u32 %w1, 1, 0, %p0;\n"
               << "  st.shared.u32 " << mb(48) << ", %w1;\n"
               << "  st.shared.u64 " << mb(24) << ", %t2;\n";
        }

        // Translate first DST page for write (populates s_tlb via inline walker if cold!)
        uint32_t wid = next_wret_id++;
        emit_wt_page_translate(ss, cold_ss, rd_s, true, "%gptr", lsc, lpfx1, wid, walk_label, wret_pfx);
        emit_wt_fb_dirty_check(ss, "%gptr");

        // Reload burst length (%t2) & replicate fill value into %t4
        ss << "  ld.shared.u64 %t2, " << mb(24) << ";\n";
        if (m.elem_sz == 8)      ss << "  mov.u64 %t4, " << rv_s << ";\n";
        else if (m.elem_sz == 4) ss << "  and.b64 %t4, " << rv_s << ", 4294967295; shl.b64 %t5, %t4, 32; or.b64 %t4, %t4, %t5;\n";
        else if (m.elem_sz == 2) ss << "  and.b64 %t4, " << rv_s << ", 65535; mul.lo.u64 %t4, %t4, 281479271743489;\n";
        else                     ss << "  and.b64 %t4, " << rv_s << ", 255; mul.lo.u64 %t4, %t4, 72340172838076673;\n";

        if (enable_wt2) {
            // Single-page fast path (op=1) if %t2 <= page_rem, else Multi-Page Parallel-TLB (op=11)!
            std::string lmp = "L_wt_mpms_" + std::to_string(m.wt_id);
            std::string lgo = "L_wt_goms_" + std::to_string(m.wt_id);
            ss << "  and.b64 %t1, " << rd_s << ", 4095; sub.u64 %t1, 4096, %t1;\n"
               << "  setp.gt.u64 %p0, %t2, %t1; @%p0 bra " << lmp << ";\n"
               << "  mov.u64 %t5, 1;\n"
               << "  st.shared.u64 " << mb(0)  << ", %t5;\n"
               << "  st.shared.u64 " << mb(8)  << ", %gptr;\n"
               << "  st.shared.u64 " << mb(16) << ", %t4;\n"
               << "  st.shared.u64 " << mb(32) << ", %t2;\n"
               << "  bra " << lgo << ";\n"
               << lmp << ":\n"
               << "  mov.u64 %t5, 11;\n"
               << "  st.shared.u64 " << mb(0)  << ", %t5;\n"
               << "  st.shared.u64 " << mb(8)  << ", " << rd_s << ";\n"
               << "  st.shared.u64 " << mb(16) << ", %t4;\n"
               << "  selp.u64 %t3, 9223372036854775808, 0, %p_bare; or.b64 %t3, %t3, %tlb_ctx;\n"
               << "  st.shared.u64 " << mb(32) << ", %t3;\n"
               << "  mov.u64 %t3, " << chunk_align << "; st.shared.u64 " << mb(40) << ", %t3;\n"
               << lgo << ":\n";
        } else {
            ss << "  mov.u64 %t5, 1;\n"
               << "  st.shared.u64 " << mb(0)  << ", %t5;\n"
               << "  st.shared.u64 " << mb(8)  << ", %gptr;\n"
               << "  st.shared.u64 " << mb(16) << ", %t4;\n"
               << "  st.shared.u64 " << mb(32) << ", %t2;\n";
        }
        emit_fire();
        ss << lsc << ":\n";

    } else if (m.kind == WtMemopKind::MEMCPY) {
        std::string rd_s = rname(m.dst_reg), rs_s = rname(m.src_reg), re_s = rname(m.end_reg);
        std::string rc_s = m.cmp_is_src ? rs_s : rd_s;
        emit_wt_calc_total_bytes(ss, m, rc_s, re_s, lsc);

        uint32_t req_align   = (m.elem_sz == 4) ? 4u : 8u;
        uint64_t chunk_align = std::max<uint64_t>(m.stride, req_align);
        uint64_t wt_op_sp    = (m.elem_sz == 4) ? 3ULL : 2ULL;
        uint64_t wt_op_mp    = (m.elem_sz == 4) ? 13ULL : 12ULL;

        // ALWAYS leave the final 1 scalar iteration so clobbered temp regs match bit-for-bit!
        ss << "  setp.le.u64 %p0, %t0, " << m.stride << "; @%p0 bra " << lsc << ";\n"
           << "  sub.u64 %t0, %t0, " << m.stride << ";\n"
           << "  or.b64 %t3, " << rd_s << ", " << rs_s << ";\n"
           << "  and.b64 %t3, %t3, " << (req_align - 1) << "; setp.ne.u64 %p0, %t3, 0; @%p0 bra " << lsc << ";\n"
           << "  and.b64 %t1, " << rd_s << ", 4095; sub.u64 %t1, 4096, %t1;\n"
           << "  and.b64 %t3, " << rs_s << ", 4095; sub.u64 %t3, 4096, %t3;\n"
           << "  min.u64 %t1, %t1, %t3;\n";

        if (enable_wt2) {
            ss << "  min.u64 %t2, %t0, " << WT2_MAX_BURST << ";\n"
               << "  and.b64 %t2, %t2, " << (~(chunk_align - 1)) << ";\n"
               << "  setp.lt.u64 %p0, %t2, 64; @%p0 bra " << lsc << ";\n"
               // Verify first-page chunk is >= chunk_align
               << "  min.u64 %t3, %t2, %t1; and.b64 %t3, %t3, " << (~(chunk_align - 1)) << ";\n"
               << "  setp.eq.u64 %p0, %t3, 0; @%p0 bra " << lsc << ";\n";
        } else {
            ss << "  min.u64 %t2, %t0, %t1;\n"
               << "  and.b64 %t2, %t2, " << (~(chunk_align - 1)) << ";\n"
               << "  setp.lt.u64 %p0, %t2, 64; @%p0 bra " << lsc << ";\n";
        }

        ss << "  st.shared.u64 " << mb(24) << ", %t2;\n";
        uint32_t wid1 = next_wret_id++;
        emit_wt_page_translate(ss, cold_ss, rd_s, true, "%gptr", lsc, lpfx1, wid1, walk_label, wret_pfx);
        ss << "  st.shared.u64 " << mb(8) << ", %gptr;\n";
        uint32_t wid2 = next_wret_id++;
        emit_wt_page_translate(ss, cold_ss, rs_s, false, "%gptr", lsc, lpfx2, wid2, walk_label, wret_pfx);

        // Reload first-page dst_host (%t4) and burst len (%t2)
        ss << "  ld.shared.u64 %t4, " << mb(8) << ";\n"
           << "  ld.shared.u64 %t2, " << mb(24) << ";\n"
           << "  and.b64 %t1, " << rd_s << ", 4095; sub.u64 %t1, 4096, %t1;\n"
           << "  and.b64 %t3, " << rs_s << ", 4095; sub.u64 %t3, 4096, %t3;\n"
           << "  min.u64 %t1, %t1, %t3;\n"
           << "  min.u64 %t5, %t2, %t1;\n" // first-page span for overlap check
           << "  sub.u64 %t3, %t4, %gptr; setp.lt.u64 %p0, %t3, %t5; @%p0 bra " << lsc << ";\n"
           << "  sub.u64 %t3, %gptr, %t4; setp.lt.u64 %p0, %t3, %t5; @%p0 bra " << lsc << ";\n";
        emit_wt_fb_dirty_check(ss, "%t4");

        if (enable_wt2) {
            std::string lmp = "L_wt_mpmc_" + std::to_string(m.wt_id);
            std::string lgo = "L_wt_gomc_" + std::to_string(m.wt_id);
            ss << "  setp.gt.u64 %p0, %t2, %t1; @%p0 bra " << lmp << ";\n"
               << "  mov.u64 %t3, " << wt_op_sp << ";\n"
               << "  st.shared.u64 " << mb(0)  << ", %t3;\n"
               << "  st.shared.u64 " << mb(16) << ", %gptr;\n"
               << "  st.shared.u64 " << mb(32) << ", %t2;\n"
               << "  st.shared.u32 " << mb(48) << ", 0;\n"
               << "  bra " << lgo << ";\n"
               << lmp << ":\n"
               << "  mov.u64 %t3, " << wt_op_mp << ";\n"
               << "  st.shared.u64 " << mb(0)  << ", %t3;\n"
               << "  st.shared.u64 " << mb(8)  << ", " << rd_s << ";\n"
               << "  st.shared.u64 " << mb(16) << ", " << rs_s << ";\n"
               << "  selp.u64 %t3, 9223372036854775808, 0, %p_bare; or.b64 %t3, %t3, %tlb_ctx;\n"
               << "  st.shared.u64 " << mb(32) << ", %t3;\n"
               << "  mov.u64 %t3, " << chunk_align << "; st.shared.u64 " << mb(40) << ", %t3;\n"
               << "  st.shared.u32 " << mb(48) << ", 0;\n"
               << lgo << ":\n";
        } else {
            ss << "  mov.u64 %t3, " << wt_op_sp << ";\n"
               << "  st.shared.u64 " << mb(0)  << ", %t3;\n"
               << "  st.shared.u64 " << mb(16) << ", %gptr;\n"
               << "  st.shared.u64 " << mb(32) << ", %t2;\n"
               << "  st.shared.u32 " << mb(48) << ", 0;\n";
        }
        emit_fire();
        ss << lsc << ":\n";

    } else if (m.kind == WtMemopKind::STRLEN_SWAR64) {
        std::string rp = rname(m.dst_reg), rm1 = rname(m.m1_reg), rm2 = rname(m.m2_reg);
        ss << "  mov.u64 %t0, 18374403900871474943; setp.ne.u64 %p0, " << rm1 << ", %t0; @%p0 bra " << lsc << ";\n"
           << "  mov.u64 %t0, 9259542123273814144;  setp.ne.u64 %p0, " << rm2 << ", %t0; @%p0 bra " << lsc << ";\n"
           << "  add.u64 %t7, " << rp << ", 8;\n"
           << "  and.b64 %t0, %t7, 7; setp.ne.u64 %p0, %t0, 0; @%p0 bra " << lsc << ";\n"
           << "  and.b64 %t1, %t7, 4095; sub.u64 %t2, 4096, %t1;\n"
           << "  setp.lt.u64 %p0, %t2, 64; @%p0 bra " << lsc << ";\n"
           << "  st.shared.u64 " << mb(24) << ", %t2;\n";
        uint32_t wid = next_wret_id++;
        emit_wt_page_translate(ss, cold_ss, "%t7", false, "%gptr", lsc, lpfx1, wid, walk_label, wret_pfx);
        ss << "  mov.u64 %t3, 4;\n"
           << "  st.shared.u64 " << mb(0)  << ", %t3;\n"
           << "  st.shared.u64 " << mb(8)  << ", %gptr;\n"
           << "  st.shared.u64 " << mb(16) << ", %rz;\n";
        emit_fire();
        ss << lsc << ":\n";

    } else if (m.kind == WtMemopKind::STRLEN_BYTE_2BB || m.kind == WtMemopKind::STRLEN_BYTE_1BB) {
        std::string rp = rname(m.dst_reg);
        ss << "  and.b64 %t0, " << rp << ", 7; setp.ne.u64 %p0, %t0, 0; @%p0 bra " << lsc << ";\n"
           << "  and.b64 %t1, " << rp << ", 4095; sub.u64 %t2, 4096, %t1;\n"
           << "  setp.lt.u64 %p0, %t2, 64; @%p0 bra " << lsc << ";\n"
           << "  st.shared.u64 " << mb(24) << ", %t2;\n";
        uint32_t wid = next_wret_id++;
        emit_wt_page_translate(ss, cold_ss, rp, false, "%gptr", lsc, lpfx1, wid, walk_label, wret_pfx);
        ss << "  mov.u64 %t3, 4;\n"
           << "  st.shared.u64 " << mb(0)  << ", %t3;\n"
           << "  st.shared.u64 " << mb(8)  << ", %gptr;\n"
           << "  st.shared.u64 " << mb(16) << ", %rz;\n";
        emit_fire();
        ss << lsc << ":\n";

    } else if (m.kind == WtMemopKind::MEMCMP_BYTE_2BB) {
        std::string rp1 = rname(m.dst_reg), rp2 = rname(m.src_reg), re_s = rname(m.end_reg);
        std::string rc_s = m.cmp_is_src ? rp2 : rp1;
        emit_wt_calc_total_bytes(ss, m, rc_s, re_s, lsc);
        // Leave >= 1 byte for scalar so exact mismatch/end registers match bit-for-bit!
        ss << "  setp.le.u64 %p0, %t0, 32; @%p0 bra " << lsc << ";\n"
           << "  sub.u64 %t0, %t0, 1;\n"
           << "  and.b64 %t1, " << rp1 << ", 4095; sub.u64 %t1, 4096, %t1;\n"
           << "  and.b64 %t3, " << rp2 << ", 4095; sub.u64 %t3, 4096, %t3;\n"
           << "  min.u64 %t1, %t1, %t3; min.u64 %t2, %t0, %t1;\n"
           << "  setp.lt.u64 %p0, %t2, 32; @%p0 bra " << lsc << ";\n"
           << "  st.shared.u64 " << mb(24) << ", %t2;\n";
        uint32_t wid1 = next_wret_id++;
        emit_wt_page_translate(ss, cold_ss, rp1, false, "%gptr", lsc, lpfx1, wid1, walk_label, wret_pfx);
        ss << "  st.shared.u64 " << mb(8) << ", %gptr;\n";
        uint32_t wid2 = next_wret_id++;
        emit_wt_page_translate(ss, cold_ss, rp2, false, "%gptr", lsc, lpfx2, wid2, walk_label, wret_pfx);
        ss << "  mov.u64 %t3, 5;\n"
           << "  st.shared.u64 " << mb(0)  << ", %t3;\n"
           << "  st.shared.u64 " << mb(16) << ", %gptr;\n";
        emit_fire();
        ss << lsc << ":\n";

    } else if (m.kind == WtMemopKind::STRCMP_BYTE) {
        std::string rp1 = rname(m.dst_reg), rp2 = rname(m.src_reg);
        if (m.br_kind != WtBranchKind::UNBOUND) {
            std::string rc_s = m.cmp_is_src ? rp2 : rp1;
            emit_wt_calc_total_bytes(ss, m, rc_s, rname(m.end_reg), lsc);
            ss << "  setp.le.u64 %p0, %t0, 32; @%p0 bra " << lsc << ";\n"
               << "  sub.u64 %t0, %t0, 1;\n";
        } else {
            ss << "  mov.u64 %t0, 4096;\n";
        }
        ss << "  and.b64 %t1, " << rp1 << ", 4095; sub.u64 %t1, 4096, %t1;\n"
           << "  and.b64 %t3, " << rp2 << ", 4095; sub.u64 %t3, 4096, %t3;\n"
           << "  min.u64 %t1, %t1, %t3; min.u64 %t2, %t0, %t1;\n"
           << "  setp.lt.u64 %p0, %t2, 32; @%p0 bra " << lsc << ";\n"
           << "  st.shared.u64 " << mb(24) << ", %t2;\n";
        uint32_t wid1 = next_wret_id++;
        emit_wt_page_translate(ss, cold_ss, rp1, false, "%gptr", lsc, lpfx1, wid1, walk_label, wret_pfx);
        ss << "  st.shared.u64 " << mb(8) << ", %gptr;\n";
        uint32_t wid2 = next_wret_id++;
        emit_wt_page_translate(ss, cold_ss, rp2, false, "%gptr", lsc, lpfx2, wid2, walk_label, wret_pfx);
        ss << "  mov.u64 %t3, 6;\n"
           << "  st.shared.u64 " << mb(0)  << ", %t3;\n"
           << "  st.shared.u64 " << mb(16) << ", %gptr;\n";
        emit_fire();
        ss << lsc << ":\n";

    } else if (m.kind == WtMemopKind::MEMCHR_BYTE_2BB) {
        std::string rp = rname(m.dst_reg), rv = rname(m.val_reg), re_s = rname(m.end_reg);
        emit_wt_calc_total_bytes(ss, m, rp, re_s, lsc);
        ss << "  setp.le.u64 %p0, %t0, 32; @%p0 bra " << lsc << ";\n"
           << "  sub.u64 %t0, %t0, 1;\n"
           << "  and.b64 %t1, " << rp << ", 4095; sub.u64 %t1, 4096, %t1;\n"
           << "  min.u64 %t2, %t0, %t1;\n"
           << "  setp.lt.u64 %p0, %t2, 32; @%p0 bra " << lsc << ";\n"
           << "  st.shared.u64 " << mb(24) << ", %t2;\n";
        uint32_t wid = next_wret_id++;
        emit_wt_page_translate(ss, cold_ss, rp, false, "%gptr", lsc, lpfx1, wid, walk_label, wret_pfx);
        ss << "  mov.u64 %t3, 7;\n"
           << "  st.shared.u64 " << mb(0)  << ", %t3;\n"
           << "  st.shared.u64 " << mb(8)  << ", %gptr;\n"
           << "  and.b64 %t4, " << rv << ", 255; st.shared.u64 " << mb(16) << ", %t4;\n";
        emit_fire();
        ss << lsc << ":\n";
    }
}

template <typename JumpFn>
inline void emit_wt_commit_block(
    std::ostringstream& ss,
    const WtMemop& m,
    const std::string& commit_label,
    bool is_macro,
    const char* exit_or_ret_label,
    JumpFn&& emit_jump_to_pc)
{
    auto rname = [](uint32_t r) -> std::string {
        return (r == 0) ? "%rz" : ("%gx" + std::to_string(r));
    };
    auto mb = [&](uint32_t off) -> std::string {
        if (is_macro) return "[%sregs + " + std::to_string(368u + off) + "]";
        return "[%wtbase + " + std::to_string(off) + "]";
    };
    std::string lsc = "L_wt_sc_" + std::to_string(m.wt_id);

    ss << commit_label << ":\n";
    std::string r_res   = is_macro ? "%t6" : "%wt_res";
    std::string r_word  = is_macro ? "%t7" : "%wt_word";
    std::string r_found = is_macro ? "%w6" : "%wt_found";
    if (is_macro) {
        ss << "  ld.shared.u64 " << r_res   << ", " << mb(32) << ";\n"
           << "  ld.shared.u64 " << r_word  << ", " << mb(40) << ";\n"
           << "  ld.shared.u32 " << r_found << ", " << mb(48) << ";\n";
    }

    int64_t exit_delta = (int64_t)m.exit_pc - (int64_t)m.hdr_pc;

    if (m.kind == WtMemopKind::MEMSET) {
        std::string rd_s = rname(m.dst_reg);
        std::string lmore = "L_wt_cmore_" + std::to_string(m.wt_id);
        uint32_t shift_s = __builtin_ctz(m.stride);
        ss << "  setp.eq.u64 %p0, " << r_res << ", 0; @%p0 bra " << lsc << ";\n"
           << "  add.u64 " << rd_s << ", " << rd_s << ", " << r_res << ";\n"
           << "  shr.u64 %t3, " << r_res << ", " << shift_s << ";\n";
        if (m.br_kind == WtBranchKind::BNEZ_CNT) {
            uint32_t dec_sh = __builtin_ctz(m.cnt_dec);
            if (dec_sh > 0) ss << "  shl.b64 %t2, %t3, " << dec_sh << "; sub.u64 " << rname(m.end_reg) << ", " << rname(m.end_reg) << ", %t2;\n";
            else            ss << "  sub.u64 " << rname(m.end_reg) << ", " << rname(m.end_reg) << ", %t3;\n";
        }
        ss << "  cvt.u32.u64 %w0, %t3; mad.lo.u32 %w_insns, %w0, " << m.loop_insns << ", %w_insns;\n"
           << "  setp.eq.u32 %p0, " << r_found << ", 0; @%p0 bra " << lmore << ";\n";
        emit_jump_to_pc(m.exit_pc, exit_delta, false);
        ss << lmore << ":\n"
           << "  setp.ge.u32 %p7, %w_insns, %rem; @%p7 bra " << exit_or_ret_label << ";\n";
        emit_jump_to_pc(m.hdr_pc, 0, true);

    } else if (m.kind == WtMemopKind::MEMCPY) {
        std::string rd_s = rname(m.dst_reg), rs_s = rname(m.src_reg);
        uint32_t shift_s = __builtin_ctz(m.stride);
        ss << "  setp.eq.u64 %p0, " << r_res << ", 0; @%p0 bra " << lsc << ";\n"
           << "  add.u64 " << rd_s << ", " << rd_s << ", " << r_res << ";\n"
           << "  add.u64 " << rs_s << ", " << rs_s << ", " << r_res << ";\n"
           << "  shr.u64 %t3, " << r_res << ", " << shift_s << ";\n";
        if (m.br_kind == WtBranchKind::BNEZ_CNT) {
            uint32_t dec_sh = __builtin_ctz(m.cnt_dec);
            if (dec_sh > 0) ss << "  shl.b64 %t2, %t3, " << dec_sh << "; sub.u64 " << rname(m.end_reg) << ", " << rname(m.end_reg) << ", %t2;\n";
            else            ss << "  sub.u64 " << rname(m.end_reg) << ", " << rname(m.end_reg) << ", %t3;\n";
        }
        ss << "  cvt.u32.u64 %w0, %t3; mad.lo.u32 %w_insns, %w0, " << m.loop_insns << ", %w_insns;\n"
           << "  setp.ge.u32 %p7, %w_insns, %rem; @%p7 bra " << exit_or_ret_label << ";\n";
        emit_jump_to_pc(m.hdr_pc, 0, true);

    } else if (m.kind == WtMemopKind::STRLEN_SWAR64) {
        std::string rp = rname(m.dst_reg), rprev = rname(m.prev_reg);
        std::string rw = rname(m.val_reg), rmsk  = rname(m.msk_reg);
        std::string rm1 = rname(m.m1_reg), rm2   = rname(m.m2_reg);
        std::string lnf = "L_wt_cnf_" + std::to_string(m.wt_id);
        ss << "  setp.eq.u32 %p0, " << r_found << ", 0; @%p0 bra " << lnf << ";\n"
           << "  add.u64 " << rprev << ", " << rp << ", " << r_res << ";\n"
           << "  add.u64 " << rp << ", " << rprev << ", 8;\n"
           << "  add.u64 %t0, " << r_word << ", " << rm1 << ";\n"
           << "  not.b64 %t1, " << r_word << ";\n"
           << "  and.b64 " << rw << ", %t1, %t0;\n"
           << "  and.b64 " << rmsk << ", " << rw << ", " << rm2 << ";\n"
           << "  shr.u64 %t2, " << r_res << ", 3; cvt.u32.u64 %w0, %t2; add.u32 %w0, %w0, 1;\n"
           << "  mad.lo.u32 %w_insns, %w0, 8, %w_insns;\n";
        emit_jump_to_pc(m.exit_pc, exit_delta, false);
        ss << lnf << ":\n"
           << "  add.u64 " << rp << ", " << rp << ", " << r_res << ";\n"
           << "  shr.u64 %t2, " << r_res << ", 3; cvt.u32.u64 %w0, %t2;\n"
           << "  mad.lo.u32 %w_insns, %w0, 8, %w_insns;\n"
           << "  setp.ge.u32 %p7, %w_insns, %rem; @%p7 bra " << exit_or_ret_label << ";\n";
        emit_jump_to_pc(m.hdr_pc, 0, true);

    } else if (m.kind == WtMemopKind::STRLEN_BYTE_2BB || m.kind == WtMemopKind::STRLEN_BYTE_1BB) {
        std::string rp = rname(m.dst_reg), rc = rname(m.val_reg);
        std::string lnf = "L_wt_cnf_" + std::to_string(m.wt_id);
        bool post_inc = (m.kind == WtMemopKind::STRLEN_BYTE_1BB);
        uint32_t insns_per_byte = post_inc ? 3u : 4u;
        uint32_t tail_insns     = post_inc ? 3u : 2u;
        ss << "  setp.eq.u32 %p0, " << r_found << ", 0; @%p0 bra " << lnf << ";\n"
           << "  mov.u64 %t0, 18374403900871474943; add.u64 %t0, " << r_word << ", %t0;\n"
           << "  not.b64 %t1, " << r_word << "; and.b64 %t0, %t0, %t1;\n"
           << "  mov.u64 %t1, 9259542123273814144; and.b64 %t0, %t0, %t1;\n"
           << "  brev.b64 %t0, %t0; clz.b64 %w0, %t0; shr.u32 %w0, %w0, 3;\n"
           << "  cvt.u64.u32 %t1, %w0; add.u64 %t2, " << r_res << ", %t1;\n";
        if (post_inc) ss << "  add.u64 %t3, %t2, 1; add.u64 " << rp << ", " << rp << ", %t3;\n";
        else          ss << "  add.u64 " << rp << ", " << rp << ", %t2;\n";
        ss << "  mov.u64 " << rc << ", 0;\n"
           << "  cvt.u32.u64 %w1, %t2; mad.lo.u32 %w_insns, %w1, " << insns_per_byte << ", %w_insns; add.u32 %w_insns, %w_insns, " << tail_insns << ";\n";
        emit_jump_to_pc(m.exit_pc, exit_delta, false);
        ss << lnf << ":\n"
           << "  add.u64 " << rp << ", " << rp << ", " << r_res << ";\n"
           << "  cvt.u32.u64 %w1, " << r_res << "; mad.lo.u32 %w_insns, %w1, " << insns_per_byte << ", %w_insns;\n"
           << "  setp.ge.u32 %p7, %w_insns, %rem; @%p7 bra " << exit_or_ret_label << ";\n";
        emit_jump_to_pc(m.hdr_pc, 0, true);

    } else if (m.kind == WtMemopKind::MEMCMP_BYTE_2BB || m.kind == WtMemopKind::STRCMP_BYTE) {
        std::string rp1 = rname(m.dst_reg), rp2 = rname(m.src_reg);
        ss << "  add.u64 " << rp1 << ", " << rp1 << ", " << r_res << ";\n"
           << "  add.u64 " << rp2 << ", " << rp2 << ", " << r_res << ";\n";
        if (m.br_kind == WtBranchKind::BNEZ_CNT) {
            ss << "  sub.u64 " << rname(m.end_reg) << ", " << rname(m.end_reg) << ", " << r_res << ";\n";
        }
        ss << "  cvt.u32.u64 %w1, " << r_res << "; mad.lo.u32 %w_insns, %w1, " << m.loop_insns << ", %w_insns;\n"
           // If mismatch/NUL found (or adv==0), jump straight to scalar body L_wt_sc_<id> for 100% exact live-out!
           << "  setp.ne.u32 %p0, " << r_found << ", 0; @%p0 bra " << lsc << ";\n"
           << "  setp.eq.u64 %p0, " << r_res << ", 0; @%p0 bra " << lsc << ";\n"
           << "  setp.ge.u32 %p7, %w_insns, %rem; @%p7 bra " << exit_or_ret_label << ";\n";
        emit_jump_to_pc(m.hdr_pc, 0, true);

    } else if (m.kind == WtMemopKind::MEMCHR_BYTE_2BB) {
        std::string rp = rname(m.dst_reg);
        ss << "  add.u64 " << rp << ", " << rp << ", " << r_res << ";\n";
        if (m.br_kind == WtBranchKind::BNEZ_CNT) {
            ss << "  sub.u64 " << rname(m.end_reg) << ", " << rname(m.end_reg) << ", " << r_res << ";\n";
        }
        ss << "  cvt.u32.u64 %w1, " << r_res << "; mad.lo.u32 %w_insns, %w1, " << m.loop_insns << ", %w_insns;\n"
           << "  setp.ne.u32 %p0, " << r_found << ", 0; @%p0 bra " << lsc << ";\n"
           << "  setp.eq.u64 %p0, " << r_res << ", 0; @%p0 bra " << lsc << ";\n"
           << "  setp.ge.u32 %p7, %w_insns, %rem; @%p7 bra " << exit_or_ret_label << ";\n";
        emit_jump_to_pc(m.hdr_pc, 0, true);
    }
    ss << "\n";
}

// ============================================================================
// Emit 32-Wide Ampere ITS Parked-Lane Warp-Turbo 2.0 + RVV 1.0 Worker Engine
//   - ALWAYS emitted inside `.entry kernel_apex_jit` (call depth 0!)
//   - `flat_ret_labels`: for Flat/R3-Flat, exact list of all brx.idx return labels
//     (first `L_wt_commit_0..M-1`, then `L_rvv_ret_0..K-1` if RVV is present!)
// ============================================================================
inline void emit_standalone_worker_park_dispatch_ptx(
    std::ostringstream& ss,
    bool enable_wdtlb,
    bool enable_subwarp)
{
    ss << "L_wt_worker_park:\n"
       << "L_wt_exec:\n"
       << "  bar.warp.sync 0xffffffff;\n"
       << "  ld.shared.u64 %t0, [%wtbase + 0];\n"
       << "  setp.eq.u64 %p0, %t0, 0; @%p0 ret;\n";
    if (enable_subwarp) {
        // Reserved command IDs 200..219: Sub-Warp Dual-Path / Multi-Arm Speculation
        ss << "  setp.ge.u64 %p0, %t0, 200; @%p0 bra L_p3b_sw_dispatch;\n";
    }
    if (enable_wdtlb) {
        // Reserved command IDs 100..119: Warp-Register Victim D-TLB
        ss << "  setp.ge.u64 %p0, %t0, 100; setp.le.and.u64 %p0, %t0, 119, %p0; @%p0 bra L_wdtlb_dispatch;\n";
    }
    ss << "  bra L_wt_worker_park;\n\n";
}

inline void emit_wt_worker_engine_ptx(
    std::ostringstream& ss,
    bool is_macro,
    uint32_t num_flat_commits,
    bool enable_wt2 = true,
    bool enable_rvv = false,
    const std::vector<std::string>* extra_rvv_ret_labels = nullptr,
    bool enable_wdtlb = false,
    bool enable_subwarp = false)
{
    ss << "L_wt_worker_park:\n"
       << "L_wt_exec:\n"
       << "  bar.warp.sync 0xffffffff;\n"
       << "  ld.shared.u64 %t0, [%wtbase + 0];\n"
       << "  setp.eq.u64 %p0, %t0, 0; @%p0 ret;\n";
    if (enable_subwarp && !is_macro) {
        // Reserved command IDs 200..219: Sub-Warp Dual-Path / Multi-Arm Speculation
        ss << "  setp.ge.u64 %p0, %t0, 200; @%p0 bra L_p3b_sw_dispatch;\n";
    }
    if (enable_wdtlb && !is_macro) {
        // Reserved command IDs 100..119: Warp-Register Victim D-TLB
        ss << "  setp.ge.u64 %p0, %t0, 100; setp.le.and.u64 %p0, %t0, 119, %p0; @%p0 bra L_wdtlb_dispatch;\n";
    }
    ss << "  ld.shared.u64 %t1, [%wtbase + 8];\n"
       << "  ld.shared.u64 %t2, [%wtbase + 16];\n"
       << "  ld.shared.u64 %t3, [%wtbase + 24];\n";
    if (enable_rvv) {
        // Reserved command IDs 50..99: Native RVV 1.0 Warp-JIT
        ss << "  setp.ge.u64 %p0, %t0, 50; setp.lt.and.u64 %p0, %t0, 100, %p0; @%p0 bra L_rvv_dispatch;\n";
    }
    ss << "  setp.eq.u64 %p0, %t0, 1; @%p0 bra L_wt_memset;\n"
       << "  setp.eq.u64 %p0, %t0, 2; @%p0 bra L_wt_memcpy64;\n"
       << "  setp.eq.u64 %p0, %t0, 3; @%p0 bra L_wt_memcpy32;\n"
       << "  setp.eq.u64 %p0, %t0, 4; @%p0 bra L_wt_strlen64;\n";
    if (enable_wt2) {
        ss << "  setp.eq.u64 %p0, %t0, 5;  @%p0 bra L_wt_memcmp;\n"
           << "  setp.eq.u64 %p0, %t0, 6;  @%p0 bra L_wt_strcmp;\n"
           << "  setp.eq.u64 %p0, %t0, 7;  @%p0 bra L_wt_memchr;\n"
           << "  setp.eq.u64 %p0, %t0, 11; @%p0 bra L_wt_mp_memset;\n"
           << "  setp.eq.u64 %p0, %t0, 12; @%p0 bra L_wt_mp_memcpy;\n"
           << "  setp.eq.u64 %p0, %t0, 13; @%p0 bra L_wt_mp_memcpy;\n";
    }
    ss << "  bra L_wt_done;\n\n";

    // op=1: Single-page 512B/iter v2.u64 MEMSET
    ss << "L_wt_memset:\n"
       << "  and.b64 %t4, %t1, 15; setp.ne.u64 %p0, %t4, 0; @%p0 bra L_wt_ms_u64;\n"
       << "  cvt.u64.u32 %t4, %lane; shl.b64 %t4, %t4, 4;\n"
       << "  and.b64 %t5, %t3, 18446744073709551104;\n"
       << "L_wt_ms_v2_lp:\n"
       << "  setp.ge.u64 %p0, %t4, %t5; @%p0 bra L_wt_ms_v2_tail;\n"
       << "  add.u64 %va, %t1, %t4; st.global.v2.u64 [%va], {%t2, %t2};\n"
       << "  add.u64 %t4, %t4, 512; bra L_wt_ms_v2_lp;\n"
       << "L_wt_ms_v2_tail:\n"
       << "  add.u64 %t1, %t1, %t5; sub.u64 %t3, %t3, %t5;\n"
       << "L_wt_ms_u64:\n"
       << "  cvt.u64.u32 %t4, %lane; shl.b64 %t4, %t4, 3;\n"
       << "L_wt_ms_u64_lp:\n"
       << "  setp.ge.u64 %p0, %t4, %t3; @%p0 bra L_wt_done;\n"
       << "  add.u64 %va, %t1, %t4; st.global.u64 [%va], %t2;\n"
       << "  add.u64 %t4, %t4, 256; bra L_wt_ms_u64_lp;\n\n";

    // op=2: Single-page 512B/iter v2.u64 MEMCPY64
    ss << "L_wt_memcpy64:\n"
       << "  or.b64 %t4, %t1, %t2; and.b64 %t4, %t4, 15; setp.ne.u64 %p0, %t4, 0; @%p0 bra L_wt_mc_u64;\n"
       << "  cvt.u64.u32 %t4, %lane; shl.b64 %t4, %t4, 4;\n"
       << "  and.b64 %t5, %t3, 18446744073709551104;\n"
       << "L_wt_mc_v2_lp:\n"
       << "  setp.ge.u64 %p0, %t4, %t5; @%p0 bra L_wt_mc_v2_tail;\n"
       << "  add.u64 %va, %t2, %t4; ld.global.v2.u64 {%vpg, %tag}, [%va];\n"
       << "  add.u64 %va, %t1, %t4; st.global.v2.u64 [%va], {%vpg, %tag};\n"
       << "  add.u64 %t4, %t4, 512; bra L_wt_mc_v2_lp;\n"
       << "L_wt_mc_v2_tail:\n"
       << "  add.u64 %t1, %t1, %t5; add.u64 %t2, %t2, %t5; sub.u64 %t3, %t3, %t5;\n"
       << "L_wt_mc_u64:\n"
       << "  cvt.u64.u32 %t4, %lane; shl.b64 %t4, %t4, 3;\n"
       << "L_wt_mc_u64_lp:\n"
       << "  setp.ge.u64 %p0, %t4, %t3; @%p0 bra L_wt_done;\n"
       << "  add.u64 %va, %t2, %t4; ld.global.u64 %vpg, [%va];\n"
       << "  add.u64 %va, %t1, %t4; st.global.u64 [%va], %vpg;\n"
       << "  add.u64 %t4, %t4, 256; bra L_wt_mc_u64_lp;\n\n";

    // op=3: Single-page 512B/128B/iter MEMCPY32
    ss << "L_wt_memcpy32:\n"
       << "  or.b64 %t4, %t1, %t2; and.b64 %t4, %t4, 15; setp.ne.u64 %p0, %t4, 0; @%p0 bra L_wt_mc32_scalar;\n"
       << "  cvt.u64.u32 %t4, %lane; shl.b64 %t4, %t4, 4;\n"
       << "  and.b64 %t5, %t3, 18446744073709551104;\n"
       << "L_wt_mc32_v2_lp:\n"
       << "  setp.ge.u64 %p0, %t4, %t5; @%p0 bra L_wt_mc32_v2_tail;\n"
       << "  add.u64 %va, %t2, %t4; ld.global.v2.u64 {%vpg, %tag}, [%va];\n"
       << "  add.u64 %va, %t1, %t4; st.global.v2.u64 [%va], {%vpg, %tag};\n"
       << "  add.u64 %t4, %t4, 512; bra L_wt_mc32_v2_lp;\n"
       << "L_wt_mc32_v2_tail:\n"
       << "  add.u64 %t1, %t1, %t5; add.u64 %t2, %t2, %t5; sub.u64 %t3, %t3, %t5;\n"
       << "L_wt_mc32_scalar:\n"
       << "  cvt.u64.u32 %t4, %lane; shl.b64 %t4, %t4, 2;\n"
       << "L_wt_mc_u32_lp:\n"
       << "  setp.ge.u64 %p0, %t4, %t3; @%p0 bra L_wt_done;\n"
       << "  add.u64 %va, %t2, %t4; ld.global.u32 %w0, [%va];\n"
       << "  add.u64 %va, %t1, %t4; st.global.u32 [%va], %w0;\n"
       << "  add.u64 %t4, %t4, 128; bra L_wt_mc_u32_lp;\n\n";

    // op=4: 256B/iter SWAR zero-byte scan (STRLEN64)
    ss << "L_wt_strlen64:\n"
       << "  mov.u64 %t4, 0;\n"
       << "  mov.u64 %vpg, 18374403900871474943;\n"
       << "  mov.u64 %chk64, 9259542123273814144;\n"
       << "L_wt_sl_lp:\n"
       << "  setp.ge.u64 %p0, %t4, %t3; @%p0 bra L_wt_sl_notfound;\n"
       << "  cvt.u64.u32 %t5, %lane; shl.b64 %t5, %t5, 3; add.u64 %t5, %t4, %t5;\n"
       << "  setp.lt.u64 %p1, %t5, %t3;\n"
       << "  mov.u64 %tag, 72340172838076673;\n"
       << "  add.u64 %va, %t1, %t5;\n"
       << "  @%p1 ld.global.u64 %tag, [%va];\n"
       << "  add.u64 %delta, %tag, %vpg; not.b64 %va, %tag; and.b64 %delta, %delta, %va; and.b64 %delta, %delta, %chk64;\n"
       << "  setp.ne.u64 %p2, %delta, 0;\n"
       << "  vote.sync.ballot.b32 %w0, %p2, 0xffffffff;\n"
       << "  setp.ne.u32 %p3, %w0, 0; @%p3 bra L_wt_sl_found;\n"
       << "  add.u64 %t4, %t4, 256; bra L_wt_sl_lp;\n"
       << "L_wt_sl_found:\n"
       << "  brev.b32 %w1, %w0; clz.b32 %w2, %w1;\n"
       << "  setp.eq.u32 %p0, %lane, %w2;\n"
       << "  @%p0 st.shared.u64 [%wtbase + 32], %t5;\n"
       << "  @%p0 st.shared.u64 [%wtbase + 40], %tag;\n"
       << "  @%p0 st.shared.u32 [%wtbase + 48], 1;\n"
       << "  bra L_wt_done;\n"
       << "L_wt_sl_notfound:\n"
       << "  setp.eq.u32 %p0, %lane, 0;\n"
       << "  @%p0 st.shared.u64 [%wtbase + 32], %t3;\n"
       << "  @%p0 st.shared.u32 [%wtbase + 48], 0;\n"
       << "  bra L_wt_done;\n\n";

    if (enable_wt2) {
        // op=5: 32-Wide SIMD MEMCMP_BYTE (`vote.sync.ballot.b32` + `brev`/`clz`)
        ss << "L_wt_memcmp:\n"
           << "  mov.u64 %t4, 0;\n"
           << "L_wt_mcmp_lp:\n"
           << "  setp.ge.u64 %p0, %t4, %t3; @%p0 bra L_wt_scan_nf;\n"
           << "  cvt.u64.u32 %t5, %lane; add.u64 %t5, %t4, %t5;\n"
           << "  setp.lt.u64 %p1, %t5, %t3;\n"
           << "  mov.u32 %w1, 0; mov.u32 %w2, 0;\n"
           << "  add.u64 %va, %t1, %t5; @%p1 ld.global.u8 %w1, [%va];\n"
           << "  add.u64 %va, %t2, %t5; @%p1 ld.global.u8 %w2, [%va];\n"
           << "  setp.ne.and.u32 %p2, %w1, %w2, %p1;\n"
           << "  vote.sync.ballot.b32 %w0, %p2, 0xffffffff;\n"
           << "  setp.ne.u32 %p3, %w0, 0; @%p3 bra L_wt_scan_hit;\n"
           << "  add.u64 %t4, %t4, 32; bra L_wt_mcmp_lp;\n\n";

        // op=6: 32-Wide SIMD STRCMP_BYTE (`b1 != b2 || b1 == 0`)
        ss << "L_wt_strcmp:\n"
           << "  mov.u64 %t4, 0;\n"
           << "L_wt_scmp_lp:\n"
           << "  setp.ge.u64 %p0, %t4, %t3; @%p0 bra L_wt_scan_nf;\n"
           << "  cvt.u64.u32 %t5, %lane; add.u64 %t5, %t4, %t5;\n"
           << "  setp.lt.u64 %p1, %t5, %t3;\n"
           << "  mov.u32 %w1, 1; mov.u32 %w2, 1;\n"
           << "  add.u64 %va, %t1, %t5; @%p1 ld.global.u8 %w1, [%va];\n"
           << "  add.u64 %va, %t2, %t5; @%p1 ld.global.u8 %w2, [%va];\n"
           << "  setp.ne.u32 %p2, %w1, %w2; setp.eq.or.u32 %p2, %w1, 0, %p2;\n"
           << "  and.pred %p2, %p2, %p1;\n"
           << "  vote.sync.ballot.b32 %w0, %p2, 0xffffffff;\n"
           << "  setp.ne.u32 %p3, %w0, 0; @%p3 bra L_wt_scan_hit;\n"
           << "  add.u64 %t4, %t4, 32; bra L_wt_scmp_lp;\n\n";

        // op=7: 32-Wide SIMD MEMCHR_BYTE (`b == target`)
        ss << "L_wt_memchr:\n"
           << "  cvt.u32.u64 %w3, %t2; and.b32 %w3, %w3, 255;\n"
           << "  mov.u64 %t4, 0;\n"
           << "L_wt_mchr_lp:\n"
           << "  setp.ge.u64 %p0, %t4, %t3; @%p0 bra L_wt_scan_nf;\n"
           << "  cvt.u64.u32 %t5, %lane; add.u64 %t5, %t4, %t5;\n"
           << "  setp.lt.u64 %p1, %t5, %t3;\n"
           << "  xor.b32 %w1, %w3, 1;\n"
           << "  add.u64 %va, %t1, %t5; @%p1 ld.global.u8 %w1, [%va];\n"
           << "  setp.eq.and.u32 %p2, %w1, %w3, %p1;\n"
           << "  vote.sync.ballot.b32 %w0, %p2, 0xffffffff;\n"
           << "  setp.ne.u32 %p3, %w0, 0; @%p3 bra L_wt_scan_hit;\n"
           << "  add.u64 %t4, %t4, 32; bra L_wt_mchr_lp;\n\n"
           << "L_wt_scan_hit:\n"
           << "  brev.b32 %w1, %w0; clz.b32 %w2, %w1;\n"
           << "  setp.eq.u32 %p0, %lane, 0;\n"
           << "  cvt.u64.u32 %t5, %w2; add.u64 %t5, %t4, %t5;\n"
           << "  @%p0 st.shared.u64 [%wtbase + 32], %t5;\n"
           << "  @%p0 st.shared.u32 [%wtbase + 48], 1;\n"
           << "  bra L_wt_done;\n"
           << "L_wt_scan_nf:\n"
           << "  setp.eq.u32 %p0, %lane, 0;\n"
           << "  @%p0 st.shared.u64 [%wtbase + 32], %t3;\n"
           << "  @%p0 st.shared.u32 [%wtbase + 48], 0;\n"
           << "  bra L_wt_done;\n\n";

        // op=11: Multi-Page Parallel-TLB MEMSET (up to 128 KB across 4 KB pages!)
        //   %t1 = dst_va, %t2 = fill64, %t3 = max_len
        //   %w_a = ctx_bare, %w_pte = chunk_align, %w7 = exact_flag, %w_pa = done
        ss << "L_wt_mp_memset:\n"
           << "  ld.shared.u64 %w_a,   [%wtbase + 32];\n"
           << "  ld.shared.u64 %w_pte, [%wtbase + 40];\n"
           << "  ld.shared.u32 %w7,    [%wtbase + 48];\n"
           << "  sub.u64 %w_delta, %w_pte, 1; not.b64 %w_delta, %w_delta;\n" // align mask
           << "  mov.u64 %w_pa, 0;\n"
           << "L_wt_mpms_lp:\n"
           << "  setp.ge.u64 %p0, %w_pa, %t3; @%p0 bra L_wt_mp_fin;\n"
           << "  add.u64 %va, %t1, %w_pa;\n"
           << "  and.b64 %t4, %va, 4095; sub.u64 %t4, 4096, %t4;\n"
           << "  sub.u64 %t5, %t3, %w_pa; min.u64 %w_tag, %t4, %t5;\n"
           << "  and.b64 %w_tag, %w_tag, %w_delta;\n"
           << "  setp.eq.u64 %p0, %w_tag, 0; @%p0 bra L_wt_mp_fin;\n"
           // Probe s_tlb for write (tag & 1 == 0 -> writable & 0 JIT subpages!)
           << "  and.b64 %vpg, %va, 18446744073709547520;\n"
           << "  cvt.u32.u64 %w0, %va; shr.u32 %w1, %w0, 12; shr.u32 %w2, %w1, 11; xor.b32 %w1, %w1, %w2; and.b32 %w1, %w1, %tlb_mask;\n"
           << "  shl.b32 %soff, %w1, 4; add.u32 %soff, %tlb_sbase, %soff;\n"
           << "  ld.shared.v2.u64 {%tag, %delta}, [%soff];\n"
           << "  and.b64 %t6, %w_a, 63; or.b64 %chk64, %vpg, %t6;\n"
           << "  and.b64 %t7, %tag, 18446744073709551549;\n"
           << "  setp.eq.u64 %p0, %t7, %chk64; @%p0 add.u64 %vpg_ctx, %va, %delta; @%p0 bra L_wt_mpms_go;\n"
           // Bare-RAM fast check (with 256B SMC bitmap check!)
           << "  setp.ge.s64 %p0, %w_a, 0; @%p0 bra L_wt_mp_fin;\n"
           << "  setp.lt.u64 %p0, %va, " << PHYS_RAM_BASE << "; @%p0 bra L_wt_mp_fin;\n"
           << "  sub.u64 %t6, %va, " << PHYS_RAM_BASE << "; add.u64 %t7, %t6, %w_tag;\n"
           << "  setp.gt.u64 %p0, %t7, %rsz; @%p0 bra L_wt_mp_fin;\n"
           << "  setp.eq.u64 %p0, %bmap, 0; @%p0 bra L_wt_mpms_b0;\n"
           << "  shr.u64 %t6, %t6, 12; shl.b64 %t6, %t6, 1; add.u64 %t6, %bmap, %t6;\n"
           << "  ld.global.u16 %w0, [%t6]; setp.ne.u32 %p0, %w0, 0; @%p0 bra L_wt_mp_fin;\n"
           << "L_wt_mpms_b0:\n"
           << "  add.u64 %vpg_ctx, %va, %ram_bias;\n"
           << "L_wt_mpms_go:\n"
           // FB dirty check (lane 0)
           << "  sub.u64 %t6, %vpg_ctx, %ram; setp.ge.u64 %p0, %t6, %rsz;\n"
           << "  setp.eq.and.u32 %p0, %lane, 0, %p0; @%p0 st.global.u32 [%vm + " << offsetof(VmState, fb_dirty_gpu) << "], 1;\n"
           // Blast %w_tag bytes to %vpg_ctx!
           << "  and.b64 %t4, %vpg_ctx, 15; setp.ne.u64 %p0, %t4, 0; @%p0 bra L_wt_mpms_u64;\n"
           << "  cvt.u64.u32 %t4, %lane; shl.b64 %t4, %t4, 4;\n"
           << "  and.b64 %t5, %w_tag, 18446744073709551104;\n"
           << "L_wt_mpms_v2:\n"
           << "  setp.ge.u64 %p0, %t4, %t5; @%p0 bra L_wt_mpms_v2t;\n"
           << "  add.u64 %va, %vpg_ctx, %t4; st.global.v2.u64 [%va], {%t2, %t2};\n"
           << "  add.u64 %t4, %t4, 512; bra L_wt_mpms_v2;\n"
           << "L_wt_mpms_v2t:\n"
           << "  add.u64 %vpg_ctx, %vpg_ctx, %t5; sub.u64 %t5, %w_tag, %t5; bra L_wt_mpms_u64_go;\n"
           << "L_wt_mpms_u64:\n"
           << "  mov.u64 %t5, %w_tag;\n"
           << "L_wt_mpms_u64_go:\n"
           << "  cvt.u64.u32 %t4, %lane; shl.b64 %t4, %t4, 3;\n"
           << "L_wt_mpms_u64_lp:\n"
           << "  setp.ge.u64 %p0, %t4, %t5; @%p0 bra L_wt_mpms_nx;\n"
           << "  add.u64 %va, %vpg_ctx, %t4; st.global.u64 [%va], %t2;\n"
           << "  add.u64 %t4, %t4, 256; bra L_wt_mpms_u64_lp;\n"
           << "L_wt_mpms_nx:\n"
           << "  add.u64 %w_pa, %w_pa, %w_tag; bra L_wt_mpms_lp;\n\n";

        // op=12/13: Multi-Page Parallel-TLB MEMCPY64 / MEMCPY32 (up to 128 KB across 4 KB pages!)
        //   %t0 = 12 (u64) or 13 (u32), %t1 = dst_va, %t2 = src_va, %t3 = max_len
        ss << "L_wt_mp_memcpy:\n"
           << "  ld.shared.u64 %w_a,   [%wtbase + 32];\n"
           << "  ld.shared.u64 %w_pte, [%wtbase + 40];\n"
           << "  mov.u32 %w7, 0;\n"
           << "  sub.u64 %w_delta, %w_pte, 1; not.b64 %w_delta, %w_delta;\n"
           << "  mov.u64 %w_pa, 0;\n"
           << "L_wt_mpmc_lp:\n"
           << "  setp.ge.u64 %p0, %w_pa, %t3; @%p0 bra L_wt_mp_fin;\n"
           << "  add.u64 %va, %t1, %w_pa; add.u64 %t6, %t2, %w_pa;\n"
           << "  and.b64 %t4, %va, 4095; sub.u64 %t4, 4096, %t4;\n"
           << "  and.b64 %t5, %t6, 4095; sub.u64 %t5, 4096, %t5; min.u64 %t4, %t4, %t5;\n"
           << "  sub.u64 %t5, %t3, %w_pa; min.u64 %w_tag, %t4, %t5;\n"
           << "  and.b64 %w_tag, %w_tag, %w_delta;\n"
           << "  setp.eq.u64 %p0, %w_tag, 0; @%p0 bra L_wt_mp_fin;\n"
           // Translate DST (write) into %vpg_ctx
           << "  and.b64 %vpg, %va, 18446744073709547520;\n"
           << "  cvt.u32.u64 %w0, %va; shr.u32 %w1, %w0, 12; shr.u32 %w2, %w1, 11; xor.b32 %w1, %w1, %w2; and.b32 %w1, %w1, %tlb_mask;\n"
           << "  shl.b32 %soff, %w1, 4; add.u32 %soff, %tlb_sbase, %soff;\n"
           << "  ld.shared.v2.u64 {%tag, %delta}, [%soff];\n"
           << "  and.b64 %t7, %w_a, 63; or.b64 %chk64, %vpg, %t7;\n"
           << "  and.b64 %t7, %tag, 18446744073709551549;\n"
           << "  setp.eq.u64 %p0, %t7, %chk64; @%p0 add.u64 %vpg_ctx, %va, %delta; @%p0 bra L_wt_mpmc_s;\n"
           << "  setp.ge.s64 %p0, %w_a, 0; @%p0 bra L_wt_mp_fin;\n"
           << "  setp.lt.u64 %p0, %va, " << PHYS_RAM_BASE << "; @%p0 bra L_wt_mp_fin;\n"
           << "  sub.u64 %t7, %va, " << PHYS_RAM_BASE << "; add.u64 %t4, %t7, %w_tag;\n"
           << "  setp.gt.u64 %p0, %t4, %rsz; @%p0 bra L_wt_mp_fin;\n"
           << "  setp.eq.u64 %p0, %bmap, 0; @%p0 bra L_wt_mpmc_b0;\n"
           << "  shr.u64 %t7, %t7, 12; shl.b64 %t7, %t7, 1; add.u64 %t7, %bmap, %t7;\n"
           << "  ld.global.u16 %w0, [%t7]; setp.ne.u32 %p0, %w0, 0; @%p0 bra L_wt_mp_fin;\n"
           << "L_wt_mpmc_b0:\n"
           << "  add.u64 %vpg_ctx, %va, %ram_bias;\n"
           // Translate SRC (read) from %t6 into %w_rpage
           << "L_wt_mpmc_s:\n"
           << "  and.b64 %vpg, %t6, 18446744073709547520;\n"
           << "  cvt.u32.u64 %w0, %t6; shr.u32 %w1, %w0, 12; shr.u32 %w2, %w1, 11; xor.b32 %w1, %w1, %w2; and.b32 %w1, %w1, %tlb_mask;\n"
           << "  shl.b32 %soff, %w1, 4; add.u32 %soff, %tlb_sbase, %soff;\n"
           << "  ld.shared.v2.u64 {%tag, %delta}, [%soff];\n"
           << "  and.b64 %t7, %w_a, 63; or.b64 %chk64, %vpg, %t7;\n"
           << "  and.b64 %t7, %tag, 18446744073709551612;\n"
           << "  setp.eq.u64 %p0, %t7, %chk64; @%p0 add.u64 %w_rpage, %t6, %delta; @%p0 bra L_wt_mpmc_go;\n"
           << "  setp.ge.s64 %p0, %w_a, 0; @%p0 bra L_wt_mp_fin;\n"
           << "  setp.lt.u64 %p0, %t6, " << PHYS_RAM_BASE << "; @%p0 bra L_wt_mp_fin;\n"
           << "  sub.u64 %t7, %t6, " << PHYS_RAM_BASE << "; add.u64 %t4, %t7, %w_tag;\n"
           << "  setp.gt.u64 %p0, %t4, %rsz; @%p0 bra L_wt_mp_fin;\n"
           << "  add.u64 %w_rpage, %t6, %ram_bias;\n"
           // Bidirectional physical overlap check + FB dirty check
           << "L_wt_mpmc_go:\n"
           << "  sub.u64 %t4, %vpg_ctx, %w_rpage; setp.lt.u64 %p0, %t4, %w_tag; @%p0 bra L_wt_mp_fin;\n"
           << "  sub.u64 %t4, %w_rpage, %vpg_ctx; setp.lt.u64 %p0, %t4, %w_tag; @%p0 bra L_wt_mp_fin;\n"
           << "  sub.u64 %t6, %vpg_ctx, %ram; setp.ge.u64 %p0, %t6, %rsz;\n"
           << "  setp.eq.and.u32 %p0, %lane, 0, %p0; @%p0 st.global.u32 [%vm + " << offsetof(VmState, fb_dirty_gpu) << "], 1;\n"
           // Blast %w_tag bytes: 16B v2.u64 -> u64 (op=12) or u32 (op=13)
           << "  or.b64 %t4, %vpg_ctx, %w_rpage; and.b64 %t4, %t4, 15; setp.ne.u64 %p0, %t4, 0; @%p0 bra L_wt_mpmc_tail0;\n"
           << "  cvt.u64.u32 %t4, %lane; shl.b64 %t4, %t4, 4;\n"
           << "  and.b64 %t5, %w_tag, 18446744073709551104;\n"
           << "L_wt_mpmc_v2:\n"
           << "  setp.ge.u64 %p0, %t4, %t5; @%p0 bra L_wt_mpmc_v2t;\n"
           << "  add.u64 %va, %w_rpage, %t4; ld.global.v2.u64 {%vpg, %tag}, [%va];\n"
           << "  add.u64 %va, %vpg_ctx, %t4; st.global.v2.u64 [%va], {%vpg, %tag};\n"
           << "  add.u64 %t4, %t4, 512; bra L_wt_mpmc_v2;\n"
           << "L_wt_mpmc_v2t:\n"
           << "  add.u64 %vpg_ctx, %vpg_ctx, %t5; add.u64 %w_rpage, %w_rpage, %t5; sub.u64 %t5, %w_tag, %t5; bra L_wt_mpmc_tail;\n"
           << "L_wt_mpmc_tail0:\n"
           << "  mov.u64 %t5, %w_tag;\n"
           << "L_wt_mpmc_tail:\n"
           << "  setp.eq.u64 %p0, %t0, 13; @%p0 bra L_wt_mpmc_u32;\n"
           << "  cvt.u64.u32 %t4, %lane; shl.b64 %t4, %t4, 3;\n"
           << "L_wt_mpmc_u64_lp:\n"
           << "  setp.ge.u64 %p0, %t4, %t5; @%p0 bra L_wt_mpmc_nx;\n"
           << "  add.u64 %va, %w_rpage, %t4; ld.global.u64 %vpg, [%va];\n"
           << "  add.u64 %va, %vpg_ctx, %t4; st.global.u64 [%va], %vpg;\n"
           << "  add.u64 %t4, %t4, 256; bra L_wt_mpmc_u64_lp;\n"
           << "L_wt_mpmc_u32:\n"
           << "  cvt.u64.u32 %t4, %lane; shl.b64 %t4, %t4, 2;\n"
           << "L_wt_mpmc_u32_lp:\n"
           << "  setp.ge.u64 %p0, %t4, %t5; @%p0 bra L_wt_mpmc_nx;\n"
           << "  add.u64 %va, %w_rpage, %t4; ld.global.u32 %w0, [%va];\n"
           << "  add.u64 %va, %vpg_ctx, %t4; st.global.u32 [%va], %w0;\n"
           << "  add.u64 %t4, %t4, 128; bra L_wt_mpmc_u32_lp;\n"
           << "L_wt_mpmc_nx:\n"
           << "  bar.warp.sync 0xffffffff;\n"
           << "  add.u64 %w_pa, %w_pa, %w_tag; bra L_wt_mpmc_lp;\n\n"

           << "L_wt_mp_fin:\n"
           << "  setp.eq.u32 %p0, %lane, 0;\n"
           << "  @%p0 st.shared.u64 [%wtbase + 32], %w_pa;\n"
           << "  setp.eq.u64 %p1, %w_pa, %t3; selp.u32 %w0, %w7, 0, %p1;\n"
           << "  @%p0 st.shared.u32 [%wtbase + 48], %w0;\n"
           << "  bra L_wt_done;\n\n";
    }

    // RVV 1.0 32-lane Ampere SIMT worker engine (cmd IDs 50..54, ONLY when enable_rvv == true!)
    if (enable_rvv) {
        rvv::emit_rvv_worker_engine_ptx(ss);
    }

    ss << "L_wt_done:\n"
       << "  bar.warp.sync 0xffffffff;\n"
       << "  setp.ne.u32 %p0, %lane, 0; @%p0 bra L_wt_worker_park;\n";

    if (!is_macro) {
        ss << "  ld.shared.u64 %wt_res,   [%wtbase + 32];\n"
           << "  ld.shared.u64 %wt_word,  [%wtbase + 40];\n"
           << "  ld.shared.u32 %wt_found, [%wtbase + 48];\n";
        const uint32_t n_rvv = extra_rvv_ret_labels ? (uint32_t)extra_rvv_ret_labels->size() : 0u;
        if (num_flat_commits + n_rvv == 0u) {
            ss << "  bra L_exit;\n\n";
        } else {
            ss << "L_wt_ret_jt: .branchtargets ";
            bool first = true;
            for (uint32_t k = 0; k < num_flat_commits; ++k) {
                if (!first) ss << ", ";
                first = false;
                ss << "L_wt_commit_" << k;
            }
            if (extra_rvv_ret_labels) {
                for (const auto& lbl : *extra_rvv_ret_labels) {
                    if (!first) ss << ", ";
                    first = false;
                    ss << lbl;
                }
            }
            ss << ";\n  brx.idx %wt_ret, L_wt_ret_jt;\n\n";
        }
    } else {
        ss << "  bra L_d_wt_resume;\n\n";
    }
}

} // namespace apex
