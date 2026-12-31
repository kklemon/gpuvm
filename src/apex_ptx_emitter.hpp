#pragma once

#include "apex_cfg.hpp"
#include "apex_loop_opt.hpp"
#include "apex_warp_turbo.hpp"
#include "apex_warp_dtlb.hpp"
#include "apex_jit_cache.hpp"
#include "apex_narrow_ssa.hpp"
#include "apex_megakernel.hpp"
#include "apex_subwarp_spec.hpp"
#include <cuda.h>
#include <nvPTXCompiler.h>
#include <sstream>
#include <string>
#include <vector>
#include <unordered_map>
#include <chrono>
#include <cstdio>
#include <cerrno>
#include <fcntl.h>
#include <spawn.h>
#include <sys/stat.h>
#include <sys/wait.h>
#include <unistd.h>

extern char** environ;

namespace apex {

using namespace gpuvm;

static constexpr uint32_t SMEM_HT_SIZE = 2048; // 2048 * 8B = 16 KB SMEM
static constexpr uint32_t SMEM_HT_MASK = SMEM_HT_SIZE - 1;

// Per-MIMD-vCPU Static SMEM Predictor Layout (16-Entry RAS + 4-Way PIC-4/BTB)
// Total static SMEM = 4 * 400 = 1,600 bytes (keeps even 4,096c SIMT Macro <= 64,640B <= 65,536B!)
static constexpr uint32_t PRED_MAX_SLOTS   = 4u;
static constexpr uint32_t PRED_SLOT_BYTES  = 400u; // 16B hdr + 128B RAS(16x8B) + 256B BTB(32x8B or 16x16B)
static constexpr uint32_t PRED_TOTAL_BYTES = PRED_MAX_SLOTS * PRED_SLOT_BYTES;
static constexpr uint32_t PRED_RAS_OFF     = 16u;
static constexpr uint32_t PRED_BTB_OFF     = 144u;
static constexpr uint32_t PRED_BTB_BYTES   = 256u;

enum class TlbMissMode {
    AUTO_OPTIMAL      = 0, // <=96 coalesced mem groups: INLINE_BRX; >96: SMEM inline + zero-backedge walk
    INLINE_BRX_RETURN = 1, // Always inline L_tlb_walk with brx.idx return
    ZERO_BACKEDGE     = 2  // Always SMEM inline + zero-backedge miss exit (fastest ptxas compile!)
};

struct ApexEmitConfig {
    int  sm_major          = 8;
    int  sm_minor          = 6;
    int  ptx_opt_level     = 1;     // 1 = fast compile + good SASS
    bool disable_opt_const = true;  // --disable-optimizer-constants
    bool use_ras           = true;  // 4-deep HW-register Return Address Stack
    bool use_smem_ht       = true;  // 16 KB SMEM compact PC->jt_idx hash table
    bool use_stlf          = true;  // Intra-block RVWMO Store-to-Load Forwarding
    bool use_coalesce      = true;  // Intra-block Same-Base Group Coalescing + %sp_vpg shadow stack!
    bool use_helper_warp   = true;  // Companion Helper Warp in CTA 0 (Persistent mode!)
    bool use_warp_turbo    = true;  // 32-Wide Parked-Lane Warp-Turbo Linux Memops!
    bool use_warp_turbo2   = true;  // Multi-Page Parallel-TLB + 32-wide memcmp/strcmp/memchr!
    bool use_rvv_jit       = true;  // [RVV 1.0] 32-Lane Hardware Ampere SIMT Vector Acceleration!
    bool use_megakernel    = false; // Link precompiled __apex_megakernel_fallback!
    bool smp_coherent      = false; // [SMP-L2] When num_cpus > 1, emit LDG/STG.STRONG.GPU (-dlcm=cg -dscm=cg) for cross-SM L2 coherence!
    uint32_t smem_tlb_bytes    = 32768; // 32 KB (2048 entries)
    uint32_t auto_brx_thresh   = 32;    // Max coalesced mem groups for inline brx return (keeps FP compile <130ms!)
    TlbMissMode tlb_miss_mode  = TlbMissMode::AUTO_OPTIMAL;
};

struct ApexCompileStats {
    double emit_ms      = 0.0;
    double compile_ms   = 0.0;
    double load_ms      = 0.0;
    size_t ptx_bytes    = 0;
    size_t cubin_bytes  = 0;
    uint32_t mem_groups = 0;
    uint32_t jt_size    = 0;
    int    regs_used    = 0;
    int    spill_stores = 0;
    int    spill_loads  = 0;
    int    smem_bytes   = 0;
    bool   cache_hit    = false;
    std::string ptxas_log;
};

// ============================================================================
// Shared Persistent VRAM L2 `host_delta` TLB PTX Helpers
// (Used across Flat, R3-Flat, and Macro-Shard emitters!)
// ============================================================================
static inline void emit_coop_l2_tlb_init_ptx(
    std::ostringstream& ss, uint32_t smem_tlb_bytes, const char* pfx)
{
    auto L = [&](const char* s) { return std::string(pfx) + s; };
    const uint32_t smem_tlb_entries = smem_tlb_bytes / 16u;
    ss << "  setp.ne.u32 %p0, %simt, 0; @%p0 bra " << L("zall") << ";\n"
       << "  ld.global.u64 %t0, [%vm + " << offsetof(VmState, jit_tlb) << "];\n"
       << "  ld.global.u64 %t1, [%vm + " << offsetof(VmState, jit_tlb_epoch) << "];\n"
       << "  setp.eq.u64 %p0, %t0, 0; setp.eq.or.u64 %p0, %t1, 0, %p0; @%p0 bra " << L("zall") << ";\n"
       << "  ld.global.u32 %w0, [%vm + " << offsetof(VmState, jit_tlb_entries) << "];\n"
       << "  div.u32 %w1, " << smem_tlb_entries << ", %vpcta;\n"
       << "  setp.gt.u32 %p0, %w1, %w0; @%p0 bra " << L("zall") << ";\n"
       << "  shr.u32 %vslot, %rtid, 5; and.b32 %lane, %rtid, 31;\n"
       << "  setp.ge.u32 %p0, %vslot, %vpcta; @%p0 bra " << L("done") << ";\n"
       << "  mad.lo.u32 %hart, %rctaid, %vpcta, %vslot;\n"
       << "  ld.global.u32 %ncpu, [%vm + " << offsetof(VmState, num_cpus) << "];\n"
       << "  setp.ge.u32 %p0, %hart, %ncpu; @%p0 bra " << L("done") << ";\n"
       << "  sub.u32 %w2, %w1, 1; shl.b32 %tlb_bytes, %w1, 4;\n"
       << "  mov.u32 %w3, s_dyn; mad.lo.u32 %tlb_sbase, %vslot, %tlb_bytes, %w3;\n"
       << "  mul.wide.u32 %t2, %hart, %w0; shl.b64 %t2, %t2, 4; add.u64 %t2, %t0, %t2;\n"
       << "  mul.wide.u32 %t3, %hart, 16; add.u64 %t3, %t1, %t3;\n"
       << "  ld.global.u64 %t6, [%vm + " << offsetof(VmState, cpus) << "];\n"
       << "  mul.wide.u32 %t7, %hart, " << sizeof(CpuState) << "; add.u64 %t6, %t6, %t7;\n"
       << "  ld.global.u64 %t4, [%t6 + " << offsetof(CpuState, satp) << "];\n"
       << "  ld.global.u32 %w3, [%vm + " << offsetof(VmState, tlb_epoch) << "];\n"
       << "  ld.global.u32 %w4, [%vm + " << offsetof(VmState, jit_epoch) << "];\n"
       << "  cvt.u64.u32 %t5, %w3; shl.b64 %t5, %t5, 32;\n"
       << "  and.b32 %w4, %w4, 1048575; cvt.u64.u32 %t6, %w4; shl.b64 %t6, %t6, 12; or.b64 %t5, %t5, %t6;\n"
       << "  and.b32 %w2, %w2, 4095; cvt.u64.u32 %t6, %w2; or.b64 %t5, %t5, %t6;\n"
       << "  ld.global.v2.u64 {%t6, %t7}, [%t3];\n"
       << "  setp.eq.u64 %p0, %t6, %t4; setp.eq.and.u64 %p0, %t7, %t5, %p0;\n"
       << "  shl.b32 %ci, %lane, 4;\n"
       << "  @!%p0 bra " << L("clrb") << ";\n"
       << L("ldl2") << ":\n"
       << "  setp.ge.u32 %p0, %ci, %tlb_bytes; @%p0 bra " << L("done") << ";\n"
       << "  cvt.u64.u32 %t6, %ci; add.u64 %t6, %t2, %t6;\n"
       << "  ld.global.v2.u64 {%t0, %t1}, [%t6];\n"
       << "  add.u32 %soff, %tlb_sbase, %ci;\n"
       << "  st.shared.v2.u64 [%soff], {%t0, %t1};\n"
       << "  add.u32 %ci, %ci, 512; bra " << L("ldl2") << ";\n"
       << L("clrb") << ":\n"
       << "  setp.ge.u32 %p0, %ci, %tlb_bytes; @%p0 bra " << L("clrep") << ";\n"
       << "  cvt.u64.u32 %t6, %ci; add.u64 %t6, %t2, %t6;\n"
       << "  st.global.v2.u64 [%t6], {%inv_tag, %rz};\n"
       << "  add.u32 %soff, %tlb_sbase, %ci;\n"
       << "  st.shared.v2.u64 [%soff], {%inv_tag, %rz};\n"
       << "  add.u32 %ci, %ci, 512; bra " << L("clrb") << ";\n"
       << L("clrep") << ":\n"
       << "  setp.eq.u32 %p0, %lane, 0;\n"
       << "  @%p0 st.global.v2.u64 [%t3], {%t4, %t5};\n"
       << "  bra " << L("done") << ";\n"
       << L("zall") << ":\n"
       << "  mov.u32 %w0, s_dyn; shl.b32 %ci, %rtid, 4;\n"
       << L("zlp") << ":\n"
       << "  setp.ge.u32 %p0, %ci, " << smem_tlb_bytes << "; @%p0 bra " << L("done") << ";\n"
       << "  add.u32 %soff, %w0, %ci; st.shared.v2.u64 [%soff], {%inv_tag, %rz};\n"
       << "  shl.b32 %w1, %rntid, 4; add.u32 %ci, %ci, %w1; bra " << L("zlp") << ";\n"
       << L("done") << ":\n";
}

// Write-through newly walked {w_tag, w_delta} at index %w0 into persistent VRAM L2 jit_tlb
static inline void emit_l2_tlb_write_through_ptx(
    std::ostringstream& ss, const std::string& skip_lbl)
{
    ss << "  setp.eq.u32 %p0, %tlb_mask, 63; @%p0 bra " << skip_lbl << ";\n"
       << "  ld.global.u64 %t0, [%vm + " << offsetof(VmState, jit_tlb) << "];\n"
       << "  setp.eq.u64 %p0, %t0, 0; @%p0 bra " << skip_lbl << ";\n"
       << "  ld.global.u32 %w1, [%vm + " << offsetof(VmState, jit_tlb_entries) << "];\n"
       << "  setp.ge.u32 %p0, %w0, %w1; @%p0 bra " << skip_lbl << ";\n"
       << "  ld.global.u32 %w2, [%cpu + " << offsetof(CpuState, hart_id) << "];\n"
       << "  mul.wide.u32 %t1, %w2, %w1; cvt.u64.u32 %t2, %w0; add.u64 %t1, %t1, %t2;\n"
       << "  shl.b64 %t1, %t1, 4; add.u64 %t0, %t0, %t1;\n"
       << "  st.global.v2.u64 [%t0], {%w_tag, %w_delta};\n"
       << skip_lbl << ":\n";
}

// Invalidate this hart's persistent VRAM L2 TLB epoch stamp on sfence.vma / csrw satp
static inline void emit_l2_tlb_inval_ptx(
    std::ostringstream& ss, const std::string& skip_lbl)
{
    ss << "  ld.global.u64 %t0, [%vm + " << offsetof(VmState, jit_tlb_epoch) << "];\n"
       << "  setp.eq.u64 %p0, %t0, 0; @%p0 bra " << skip_lbl << ";\n"
       << "  ld.global.u32 %w2, [%cpu + " << offsetof(CpuState, hart_id) << "];\n"
       << "  mul.wide.u32 %t1, %w2, 16; add.u64 %t0, %t0, %t1;\n"
       << "  st.global.u64 [%t0 + 8], %rz;\n"
       << skip_lbl << ":\n";
}

static inline const char* ptx_fp_rm(uint32_t f3) {
    switch (f3) {
        case 1: return "rz";
        case 2: return "rm";
        case 3: return "rp";
        default: return "rn";
    }
}

static inline const char* ptx_f2i_rm(uint32_t f3) {
    switch (f3) {
        case 1: return "rzi";
        case 2: return "rmi";
        case 3: return "rpi";
        default: return "rni";
    }
}

// Cooperatively zero static SMEM predictor table (s_pred[1600]) before bar.sync 0
static inline void emit_coop_pred_init_ptx(std::ostringstream& ss, const char* pfx) {
    auto L = [&](const char* s) { return std::string(pfx) + s; };
    ss << "  mov.u32 %w0, s_pred; shl.b32 %ci, %rtid, 4;\n"
       << L("lp") << ":\n"
       << "  setp.ge.u32 %p0, %ci, " << PRED_TOTAL_BYTES << "; @%p0 bra " << L("dn") << ";\n"
       << "  add.u32 %soff, %w0, %ci; st.shared.v2.u64 [%soff], {%rz, %rz};\n"
       << "  shl.b32 %w1, %rntid, 4; add.u32 %ci, %ci, %w1; bra " << L("lp") << ";\n"
       << L("dn") << ":\n";
}

// Invalidate per-hart prediction state (RAS + Reg-PIC + 4-way SMEM BTB)
// Call on sfence.vma, csrw satp, ecall, sret, or Megakernel RELOAD_CTX_RESUME_JIT!
static inline void emit_spred_inval_ptx(
    std::ostringstream& ss, const std::string& lbl_pfx,
    bool has_reg_ras, bool has_reg_pic, bool is_macro_shard)
{
    if (has_reg_ras) {
        ss << "  mov.u32 %ras_slot0, 0; mov.u32 %ras_cnt, 0;\n";
    }
    if (has_reg_pic) {
        ss << "  mov.u64 %pic_va0, 1; mov.u32 %pic_slot0, 0;\n";
    }
    std::string lclr = lbl_pfx + "_bclr";
    std::string ldn  = lbl_pfx + "_bdn";
    ss << "  @!%p_pred bra " << ldn << ";\n";
    if (is_macro_shard) {
        ss << "  st.shared.u64 [%spred + 0], %rz;\n";
    }
    ss << "  mov.u32 %w0, 0;\n"
       << lclr << ":\n"
       << "  add.u32 %soff, %spred, %w0; st.shared.v2.u64 [%soff + " << PRED_BTB_OFF << "], {%rz, %rz};\n"
       << "  add.u32 %w0, %w0, 16; setp.lt.u32 %p0, %w0, " << PRED_BTB_BYTES << "; @%p0 bra " << lclr << ";\n"
       << ldn << ":\n";
}

// Sv39/Sv48 Virtual-VPN Guarded Direct Cross-Page Chaining (0 new labels!)
// Verifies s_tlb exec permission tag (mask ~0x41) AND physical target address match (%pc + %delta - %ram_bias == tgt_phys).
static inline void emit_sv39_xpage_chain_ptx(
    std::ostringstream& ss, uint64_t tgt_phys,
    const std::string& target_lbl, const char* fallback_lbl)
{
    if (std::getenv("GPUVM_NO_XPAGE")) {
        ss << "  @%p_bare bra " << target_lbl << ";\n"
           << "  bra " << fallback_lbl << ";\n";
        return;
    }
    ss << "  @%p_bare bra " << target_lbl << ";\n"
       << "  and.b64 %vpg, %pc, 18446744073709547520; or.b64 %vpg_ctx, %vpg, %tlb_ctx;\n"
       << "  cvt.u32.u64 %w0, %pc; shr.u32 %w0, %w0, 12; shr.u32 %w1, %w0, 11; xor.b32 %w0, %w0, %w1; and.b32 %w0, %w0, %tlb_mask;\n"
       << "  shl.b32 %soff, %w0, 4; add.u32 %soff, %tlb_sbase, %soff;\n"
       << "  ld.shared.v2.u64 {%tag, %delta}, [%soff];\n"
       << "  and.b64 %chk64, %tag, 18446744073709551550; setp.eq.u64 %p0, %chk64, %vpg_ctx;\n"
       << "  add.u64 %t0, %pc, %delta; sub.u64 %t0, %t0, %ram_bias;\n"
       << "  setp.eq.and.u64 %p0, %t0, " << tgt_phys << ", %p0;\n"
       << "  @%p0 bra " << target_lbl << ";\n"
       << "  bra " << fallback_lbl << ";\n";
}

// Build host-side SMEM indirect hash table image (2048 x uint64_t = 16 KB, 2-way linear probing!)
// Entry format: ((phys_pc - PHYS_RAM_BASE) << 16) | (jt_idx + 1)
inline std::vector<uint64_t> build_smem_ht_image(const RegionInfo& reg) {
    std::vector<uint64_t> ht(SMEM_HT_SIZE, 0ULL);
    for (int pass = 0; pass < 2; ++pass) {
        for (const auto& bb : reg.blocks) {
            if (bb.jt_idx < 0) continue;
            bool is_ind = bb.is_indirect_entry || bb.is_seed;
            if ((pass == 0 && !is_ind) || (pass == 1 && is_ind)) continue;
            uint64_t off = bb.start_pc - PHYS_RAM_BASE;
            uint64_t val = (off << 16) | (uint64_t)((uint32_t)bb.jt_idx + 1u);
            uint32_t h = (uint32_t)(((off >> 1) ^ (off >> 12)) & SMEM_HT_MASK);
            if (ht[h] == 0ULL) {
                ht[h] = val;
            } else if (ht[(h + 1u) & SMEM_HT_MASK] == 0ULL) {
                ht[(h + 1u) & SMEM_HT_MASK] = val;
            }
        }
    }
    return ht;
}

// Helper: analyze intra-block Same-Base Memory Groups (100% general-purpose!)
struct MemGroup {
    uint32_t first_idx = 0;
    uint32_t rs1       = 0;
    int64_t  min_off   = 0;
    int64_t  max_end   = 0; // max(off + sz)
    uint32_t max_align = 1;
    bool     has_write = false;
    bool     is_sp     = false;
    uint32_t count     = 0;
};

static inline bool insn_writes_gpr(uint32_t insn, uint32_t& rd_out) {
    uint32_t op = insn & 0x7Fu;
    uint32_t rd = (insn >> 7) & 31u;
    uint32_t f7 = (insn >> 25) & 0x7Fu;
    rd_out = rd;
    if (rd == 0) return false;
    switch (op) {
        case 0x37: case 0x17: case 0x6F: case 0x67:
        case 0x03: case 0x13: case 0x1B: case 0x33: case 0x3B: case 0x2F:
            return true;
        case 0x53:
            return (f7 == 0x50 || f7 == 0x51 || f7 == 0x60 || f7 == 0x61 || f7 == 0x70 || f7 == 0x71);
        case 0x57: {
            uint32_t f3 = (insn >> 12) & 7u;
            uint32_t f6 = (insn >> 26) & 63u;
            return (f3 == 7u) || (f3 == 2u && f6 == 0x10u);
        }
        case 0x73:
            return (insn != 0x00000073u && insn != 0x10200073u && !is_sfence_vma(insn));
        default: return false;
    }
}

static inline bool is_plain_mem_op(uint32_t insn, uint32_t& rs1, int64_t& imm, uint32_t& sz, bool& is_write) {
    uint32_t op = insn & 0x7Fu;
    uint32_t f3 = (insn >> 12) & 7u;
    rs1 = (insn >> 15) & 31u;
    if (op == 0x03) { imm = rv_imm_i(insn); sz = 1u << (f3 & 3u); is_write = false; return true; }
    if (op == 0x23) { imm = rv_imm_s(insn); sz = 1u << f3;        is_write = true;  return true; }
    if (op == 0x07 && (f3 == 2u || f3 == 3u)) { imm = rv_imm_i(insn); sz = (f3 == 2) ? 4u : 8u; is_write = false; return true; }
    if (op == 0x27 && (f3 == 2u || f3 == 3u)) { imm = rv_imm_s(insn); sz = (f3 == 2) ? 4u : 8u; is_write = true;  return true; }
    return false;
}

// Compute Same-Base Memory Groups for one BasicBlock:
// Maps each instruction index -> group index (or -1 if not a plain mem op).
// Multiple mem ops sharing the same rs1 (with no intervening write to rs1 or fence/csr)
// and offset span <= 128 bytes share ONE single translation check -> %grp_host!
static inline void analyze_block_mem_groups(
    const BasicBlock& bb, bool enable_coalesce,
    std::vector<MemGroup>& groups, std::vector<int>& insn_to_grp)
{
    groups.clear();
    insn_to_grp.assign(bb.insns.size(), -1);
    if (bb.insns.empty()) return;

    // Active open group per base register (max 1 active %grp_host at a time in PTX -> group runs consecutively!)
    // Actually we can only keep ONE live %grp_host register at a time without extra regs,
    // OR 2 registers (%sp_host for rs1==2, plus %grp_host for the active non-sp base!).
    int cur_sp_grp  = -1;
    int cur_gen_grp = -1;

    for (size_t i = 0; i < bb.insns.size(); ++i) {
        uint32_t insn = bb.insns[i].insn;
        uint32_t op   = insn & 0x7Fu;
        uint32_t rs1 = 0, sz = 0;
        int64_t  imm = 0;
        bool     is_w = false;

        if (op == 0x0F || op == 0x2F || op == 0x73 || rvv::is_rvv_insn(insn)) {
            cur_sp_grp = -1; cur_gen_grp = -1;
            continue;
        }

        if (is_plain_mem_op(insn, rs1, imm, sz, is_w)) {
            if (enable_coalesce && !bb.has_back_loop) {
                int& active = (rs1 == 2) ? cur_sp_grp : cur_gen_grp;
                bool can_join = false;
                if (active >= 0 && groups[active].rs1 == rs1) {
                    int64_t nmin = std::min(groups[active].min_off, imm);
                    int64_t nmax = std::max(groups[active].max_end, imm + (int64_t)sz);
                    // Keep span <= 128B and only join if write-mode compatible (or sp which is always writable!)
                    // Wait: for non-sp, don't upgrade a read group into write unless we check W at group start!
                    // Since we analyze the WHOLE block BEFORE emitting PTX, upgrading has_write=true at group start
                    // is 100% valid if the store is guaranteed to execute (no branches mid-block!) AND no intervening
                    // read could fault differently — wait: to be 100% exception-exact, only merge R+R or W+W or sp!
                    bool rw_ok = (rs1 == 2) || (groups[active].has_write == is_w);
                    bool align_ok = (((imm - nmin) % (int64_t)sz) == 0) &&
                                    (((groups[active].min_off - nmin) % (int64_t)groups[active].max_align) == 0);
                    if (rw_ok && align_ok && (nmax - nmin) <= 128) {
                        groups[active].min_off   = nmin;
                        groups[active].max_end   = nmax;
                        groups[active].max_align = std::max(groups[active].max_align, sz);
                        groups[active].has_write = groups[active].has_write || is_w;
                        groups[active].count++;
                        insn_to_grp[i] = active;
                        can_join = true;
                    }
                }
                if (!can_join) {
                    MemGroup g;
                    g.first_idx = (uint32_t)i;
                    g.rs1       = rs1;
                    g.min_off   = imm;
                    g.max_end   = imm + (int64_t)sz;
                    g.max_align = sz;
                    g.has_write = is_w;
                    g.is_sp     = (rs1 == 2);
                    g.count     = 1;
                    int gid = (int)groups.size();
                    groups.push_back(g);
                    insn_to_grp[i] = gid;
                    active = gid;
                }
            } else {
                MemGroup g;
                g.first_idx = (uint32_t)i;
                g.rs1       = rs1;
                g.min_off   = imm;
                g.max_end   = imm + (int64_t)sz;
                g.max_align = sz;
                g.has_write = is_w;
                g.is_sp     = (rs1 == 2);
                g.count     = 1;
                int gid = (int)groups.size();
                groups.push_back(g);
                insn_to_grp[i] = gid;
            }
        }

        // If this instruction writes rs1 of an active group, close that group!
        uint32_t rd = 0;
        if (insn_writes_gpr(insn, rd)) {
            if (cur_sp_grp  >= 0 && groups[cur_sp_grp].rs1  == rd) cur_sp_grp  = -1;
            if (cur_gen_grp >= 0 && groups[cur_gen_grp].rs1 == rd) cur_gen_grp = -1;
        }
    }
}

// ============================================================================
// Multi-Warp (%vpcta = 1..32) Sleeping/Stopped CTA Early-Cull BEFORE 56 KB SMEM Init!
// Eliminates 28.7 MB/launch of wasted VRAM->SMEM copies across 256-512 idle CTAs at 1024/2048 vCPUs!
// ============================================================================
inline void emit_cta_early_cull_ptx(std::ostringstream& ss, bool use_mk) {
    ss << "  setp.eq.u32 %p0, %simt, 0; setp.gt.and.u32 %p0, %rctaid, 0, %p0; setp.le.and.u32 %p0, %vpcta, 32, %p0; @!%p0 bra L_cta_active;\n"
       << "  setp.lt.u32 %p0, %rtid, 32; @!%p0 bra L_cull_wait;\n"
       << "  setp.ne.u32 %p1, 0, 0;\n"
       << "  ld.global.u32 %ncpu, [%vm + " << offsetof(VmState, num_cpus) << "];\n"
       << "  mad.lo.u32 %w0, %rctaid, %vpcta, %rtid;\n"
       << "  setp.lt.u32 %p2, %rtid, %vpcta; setp.lt.and.u32 %p2, %w0, %ncpu, %p2;\n"
       << "  @!%p2 bra L_cull_vote;\n"
       << "  ld.global.u64 %t0, [%vm + " << offsetof(VmState, cpus) << "];\n"
       << "  mul.wide.u32 %t1, %w0, " << sizeof(CpuState) << "; add.u64 %t0, %t0, %t1;\n"
       << "  ld.global.u32 %w1, [%t0 + " << offsetof(CpuState, state) << "];\n"
       << "  setp.eq.u32 %p1, %w1, " << HART_RUNNING << ";\n";
    if (use_mk) {
        ss << "  @%p1 bra L_cull_vote;\n"
           << "  setp.ne.u32 %p2, %w1, " << HART_WFI << "; @%p2 bra L_cull_vote;\n"
           << "  ld.global.u64 %t2, [%t0 + " << offsetof(CpuState, sie) << "];\n"
           << "  setp.eq.u64 %p2, %t2, 0; @%p2 bra L_cull_vote;\n"
           << "  ld.global.u32 %w2, [%t0 + " << offsetof(CpuState, pending_sip) << "]; cvt.u64.u32 %t3, %w2;\n"
           << "  ld.global.u64 %t4, [%t0 + " << offsetof(CpuState, stimecmp) << "];\n"
           << "  mov.u64 %t5, %globaltimer; ld.global.u64 %t1, [%vm + " << offsetof(VmState, boot_globaltimer_ns) << "];\n"
           << "  sub.u64 %t5, %t5, %t1; ld.global.u32 %w2, [%vm + " << offsetof(VmState, time_shift) << "]; shr.u64 %t5, %t5, %w2;\n"
           << "  ld.global.u64 %t1, [%vm + " << offsetof(VmState, time_warp_ticks) << "]; add.u64 %t5, %t5, %t1;\n"
           << "  setp.ge.u64 %p2, %t5, %t4; @%p2 or.b64 %t3, %t3, " << IRQ_BIT_STIP << ";\n"
           << "  and.b64 %t3, %t3, %t2; setp.ne.u64 %p1, %t3, 0;\n";
    }
    ss << "L_cull_vote:\n"
       << "  vote.sync.any.pred %p0, %p1, 4294967295;\n"
       << "  selp.u32 %w0, 1, 0, %p0;\n"
       << "  mov.u32 %w1, s_dyn; setp.eq.u32 %p2, %rtid, 0; @%p2 st.shared.u32 [%w1], %w0;\n"
       << "L_cull_wait:\n"
       << "  bar.sync 0;\n"
       << "  mov.u32 %w1, s_dyn; ld.shared.u32 %w0, [%w1];\n"
       << "  setp.eq.u32 %p0, %w0, 0; @%p0 ret;\n"
       << "  bar.sync 0;\n"
       << "L_cta_active:\n";
}

// ============================================================================
// Emit ONE Unified Flat Zero-ABI Hardware-Register-Resident PTX Kernel
// ============================================================================
inline std::string emit_apex_flat_ptx(
    const RegionInfo& reg, const ApexEmitConfig& cfg, uint32_t* out_mem_groups = nullptr)
{
    const bool use_fp      = reg.has_fp;
    const bool fp32_native = use_fp && !reg.has_fp64_arith;
    const uint32_t smem_tlb_entries = cfg.smem_tlb_bytes / 16u;

    // Pre-analyze coalesced memory groups across ALL blocks to count total mem translation sites!
    std::vector<std::vector<MemGroup>> all_groups(reg.blocks.size());
    std::vector<std::vector<int>>      all_i2g(reg.blocks.size());
    uint32_t total_mem_groups = 0;
    for (size_t b = 0; b < reg.blocks.size(); ++b) {
        analyze_block_mem_groups(reg.blocks[b], cfg.use_coalesce, all_groups[b], all_i2g[b]);
        total_mem_groups += (uint32_t)all_groups[b].size();
        // Also count atomics (op == 0x2F)
        for (const auto& d : reg.blocks[b].insns) {
            if ((d.insn & 0x7Fu) == 0x2Fu) total_mem_groups++;
        }
    }
    if (out_mem_groups) *out_mem_groups = total_mem_groups;

    bool use_inline_brx_walk = false;
    uint32_t eff_brx_thresh = reg.has_fp ? std::min<uint32_t>(cfg.auto_brx_thresh, 20u) : cfg.auto_brx_thresh;
    if (cfg.tlb_miss_mode == TlbMissMode::INLINE_BRX_RETURN) use_inline_brx_walk = true;
    else if (cfg.tlb_miss_mode == TlbMissMode::ZERO_BACKEDGE) use_inline_brx_walk = false;
    else use_inline_brx_walk = (total_mem_groups <= eff_brx_thresh);

    auto rname = [](uint32_t r) -> std::string {
        return (r == 0) ? "%rz" : ("%gx" + std::to_string(r));
    };
    auto fname = [](uint32_t r) -> std::string {
        return "%gf" + std::to_string(r);
    };

    // Transparent structural recognition of Linux/glibc/pixman bulk loops + RVV 1.0 Warp-JIT
    const WtRegionAnalysis wt = cfg.use_warp_turbo ? analyze_warp_turbo(reg, cfg.use_warp_turbo2) : WtRegionAnalysis{};
    const bool enable_rvv          = cfg.use_rvv_jit && reg.has_rvv_warp;
    const bool enable_wt           = wt.has_warp_turbo || enable_rvv;
    const bool enable_runahead     = apex::warp_dtlb::is_runahead_enabled();
    uint32_t next_wdt_fret         = 0;

    std::vector<uint8_t> is_loop_hdr(reg.blocks.size(), 0);
    bool loop_has_non_sp_mem = false;
    for (size_t b = 0; b < reg.blocks.size(); ++b) {
        const auto& rb = reg.blocks[b];
        if (rb.has_back_loop) is_loop_hdr[b] = 1;
        if (rb.term == TermKind::BRANCH || rb.term == TermKind::JAL) {
            if (rb.target_pc <= rb.end_pc) {
                auto it = reg.pc_to_bid.find(rb.target_pc);
                if (it != reg.pc_to_bid.end()) is_loop_hdr[it->second] = 1;
            }
        }
    }
    for (size_t b = 0; b < reg.blocks.size() && !loop_has_non_sp_mem; ++b) {
        if (!is_loop_hdr[b]) continue;
        for (const auto& d : reg.blocks[b].insns) {
            uint32_t op = d.insn & 0x7Fu, rs1 = (d.insn >> 15) & 31u;
            if ((op == 0x03 || op == 0x23 || op == 0x07 || op == 0x27) && rs1 != 2) {
                loop_has_non_sp_mem = true; break;
            }
        }
    }
    const bool enable_skewed_smem  = apex::warp_dtlb::is_warp_dtlb_enabled();
    const bool enable_wdtlb        = enable_skewed_smem && (loop_has_non_sp_mem || total_mem_groups >= 4u);
    const uint32_t wdtlb_ways      = apex::warp_dtlb::wdtlb_ways_for_kernel(use_fp, cfg.use_megakernel);

    // Persistent Megakernel hook (MIMD only; SIMT falls through to L_exit!)
    const bool use_mk         = cfg.use_megakernel;
    const char* bail_lbl      = use_mk ? "L_mk_call" : "L_exit";

    // Analyze hot single-block self-loops & 2-block/diamond-latch tight loops!
    std::unordered_set<uint32_t> loop_skip_bids;
    if (enable_wt) {
        for (const auto& kv : wt.bid_to_wt_idx) loop_skip_bids.insert(kv.first);
    }
    for (const auto& bb : reg.blocks) {
        if (bb.has_rvv) loop_skip_bids.insert(bb.id);
    }
    const apex::loop_opt::LoopRegionPlan loop_plan =
        apex::loop_opt::analyze_loop_region(reg, fp32_native, nullptr, nullptr, &loop_skip_bids);
    // Analyze MIMD Call-Depth-0 Sub-Warp Multi-Arm Speculation sites (cmds 200..219)!
    std::unordered_set<uint32_t> sw_skip_bids = loop_skip_bids;
    for (const auto& kv : loop_plan.self_loops)     sw_skip_bids.insert(kv.first);
    for (const auto& kv : loop_plan.diamond_by_hdr) {
        sw_skip_bids.insert(kv.first);
        sw_skip_bids.insert(kv.second.latch_bid);
    }
    for (const auto& kv : loop_plan.side_to_hdr)    sw_skip_bids.insert(kv.first);
    const apex::subwarp::SubWarpRegionPlan sw_plan = apex::subwarp::analyze_subwarp_sites(reg, &sw_skip_bids);
    const bool enable_subwarp      = sw_plan.has_subwarp();
    const bool enable_warp_workers = enable_wt || enable_wdtlb || enable_subwarp;
    apex::loop_opt::EmitTargetEnv loop_env{};
    loop_env.is_macro_shard  = false;
    loop_env.has_l0_cache    = true;
    loop_env.fp32_native     = fp32_native;
    loop_env.exit_budget_lbl = "L_exit";
    loop_env.exit_irq_lbl    = bail_lbl;
    uint32_t lp_uid = 0;

    const uint32_t s_ht_off   = cfg.smem_tlb_bytes;
    const uint32_t s_wt_off   = cfg.smem_tlb_bytes + (cfg.use_smem_ht ? SMEM_HT_SIZE * 8u : 0u);
    const uint32_t s_fb_off   = s_wt_off + (enable_warp_workers ? 8u * WT_MAILBOX_BYTES : 0u);
    const uint32_t s_done_off = s_fb_off + (use_mk ? 4u * 256u : 0u);

    std::ostringstream ss;
    ss << ".version 8.0\n"
       << ".target sm_" << cfg.sm_major << cfg.sm_minor << "\n"
       << ".address_size 64\n\n"
       << ".extern .shared .align 16 .b8 s_dyn[];\n"
       << ".shared .align 16 .b8 s_pred[" << PRED_TOTAL_BYTES << "];\n\n";
    if (use_mk) {
        ss << ".extern .func (.param .u64 out_info) __apex_megakernel_fallback(\n"
           << "  .param .u64 p_vm, .param .u64 p_cpu, .param .u32 p_sregs,\n"
           << "  .param .u32 p_tlb_base, .param .u32 p_tlb_mask, .param .u64 p_pc, .param .u32 p_rem);\n\n";
    }
    ss << ".visible .entry kernel_apex_jit(\n"
       << "  .param .u64 p_vm,\n"
       << "  .param .u64 p_smem_ht,\n"
       << "  .param .u64 p_subbmap,\n"
       << "  .param .u32 p_max_steps,\n"
       << "  .param .u32 p_simt_mode,\n"
       << "  .param .u32 p_vcpus_per_cta,\n"
       << "  .param .u32 p_use_helper\n"
       << ")\n{\n";

    // Register declarations — ALL used RV64 GPRs live in Ampere hardware registers!
    ss << "  .reg .pred %p<8>, %p_bare;\n"
       << "  .reg .u32  %w<8>, %nw<4>, %rtid, %rctaid, %rntid, %lane, %hart, %ncpu, %simt, %vpcta, %use_hlp, %vslot;\n"
       << "  .reg .u32  %rem, %jep, %jpub, %tep, %priv, %fp_dirty, %chk, %bid, %ci, %soff, %tlb_sbase, %tlb_mask, %tlb_bytes, %s_dyn_base, %s_ht_base, %w_insns, %w_rjt;\n"
       << "  .reg .u32  %w_acc, %w_ret, %w_lvl, %w_sh, %w_mode;\n"
       << "  .reg .u64  %vm, %ram, %rsz, %ram_bias, %bmap, %cpus_base, %cpu, %jtbl, %sht_ptr, %bridge;\n"
       << "  .reg .u64  %pc, %ret_pc, %tot_insns, %satp, %satp_root, %sst, %tlb_ctx, %inv_tag, %rz;\n"
       << "  .reg .u64  %l0_rtag, %l0_rdelta, %l0_wtag, %l0_wdelta, %sp_vpg, %sp_delta, %sp_host, %grp_host;\n"
       << "  .reg .u64  %va, %vpg, %vpg_ctx, %gptr, %tag, %delta, %chk64, %t<8>;\n"
       << "  .reg .u64  %w_a, %w_pte, %w_pa, %w_rpage, %w_tag, %w_delta;\n";
    // 1-reg TOS + 16-entry SMEM RAS + Hybrid Reg-PIC + 4-way SMEM PIC-4/BTB
    ss << "  .reg .pred %p_pred;\n"
       << "  .reg .u32  %spred, %pic_slot0;\n"
       << "  .reg .u64  %pic_va0;\n";
    if (cfg.use_ras) {
        ss << "  .reg .u32  %ras_slot0, %ras_sp, %ras_cnt;\n"
           << "  .reg .u64  %ras_pc0;\n";
    }
    if (enable_warp_workers) {
        ss << "  .reg .pred %p_wt_en;\n"
           << "  .reg .u32  %wtbase";
        if (enable_wt) ss << ", %wt_ret, %wt_found";
        ss << ";\n";
        if (enable_wt) ss << "  .reg .u64  %wt_res, %wt_word;\n";
        if (enable_wdtlb) apex::warp_dtlb::emit_wdtlb_reg_decls(ss, wdtlb_ways);
    }
    if (enable_rvv) {
        ss << "  .reg .f32  %rvf<4>;\n"
           << "  .reg .f64  %rvd<4>;\n";
    }
    apex::loop_opt::emit_loop_opt_reg_decls(ss, loop_plan);
    uint32_t gpr_mask = reg.gpr_used_mask | (1u << 2) | (cfg.use_ras ? (1u << 1) : 0u); // sp (+ ra if RAS)
    for (uint32_t r = 1; r < 32; ++r) {
        if (gpr_mask & (1u << r)) ss << "  .reg .u64 %gx" << r << ";\n";
    }
    if (use_fp) {
        if (fp32_native) {
            ss << "  .reg .f32 %gf<32>;\n"
               << "  .reg .f32 %fs<4>;\n";
        } else {
            ss << "  .reg .u64 %gf<32>;\n"
               << "  .reg .f32 %fs<4>;\n"
               << "  .reg .f64 %fd<4>;\n";
        }
    }

    // Kernel prologue: cooperative SMEM TLB + SMEM HT init!
    ss << "\n  mov.u64 %rz, 0; mov.u64 %inv_tag, 2048;\n"
       << "  ld.param.u64 %vm,      [p_vm];\n"
       << "  ld.param.u64 %sht_ptr, [p_smem_ht];\n"
       << "  ld.param.u64 %bmap,    [p_subbmap];\n"
       << "  ld.param.u32 %rem,     [p_max_steps];\n"
       << "  ld.param.u32 %simt,    [p_simt_mode];\n"
       << "  ld.param.u32 %vpcta,   [p_vcpus_per_cta];\n"
       << "  ld.param.u32 %use_hlp, [p_use_helper];\n"
       << "  mov.u32 %rtid, %tid.x; mov.u32 %rctaid, %ctaid.x; mov.u32 %rntid, %ntid.x;\n";
    emit_cta_early_cull_ptx(ss, use_mk);
    ss << "  mov.u32 %w0, s_dyn; add.u32 %w1, %w0, " << s_done_off << ";\n"
       << "  setp.eq.u32 %p0, %rtid, 0; @%p0 st.shared.u32 [%w1], 0;\n";

    emit_coop_l2_tlb_init_ptx(ss, cfg.smem_tlb_bytes, "L_init_tlb_");
    emit_coop_pred_init_ptx(ss, "L_init_pred_");

    if (cfg.use_smem_ht) {
        ss << "  mov.u32 %w0, s_dyn; add.u32 %w0, %w0, " << s_ht_off << ";\n"
           << "  mov.u32 %ci, %rtid;\n"
           << "L_init_ht:\n"
           << "  setp.ge.u32 %p0, %ci, " << SMEM_HT_SIZE << "; @%p0 bra L_init_ht_done;\n"
           << "  mul.wide.u32 %t0, %ci, 8; add.u64 %t1, %sht_ptr, %t0;\n"
           << "  ld.global.u64 %t2, [%t1];\n"
           << "  shl.b32 %w1, %ci, 3; add.u32 %soff, %w0, %w1;\n"
           << "  st.shared.u64 [%soff], %t2;\n"
           << "  add.u32 %ci, %ci, %rntid;\n"
           << "  bra L_init_ht;\n"
           << "L_init_ht_done:\n";
    }
    ss << "  bar.sync 0;\n";

    // Converged CTA-Uniform Datapath Prologue (100% warp-converged BEFORE helper/SIMT/lane divergence!)
    // Allows ptxas on sm_86 to promote VM pointers, masks & SMEM bases into Ampere Uniform Registers (UR0..UR63)!
    ss << "  div.u32 %w0, " << smem_tlb_entries << ", %vpcta;\n"
       << "  sub.u32 %tlb_mask, %w0, 1;\n"
       << "  shl.b32 %tlb_bytes, %w0, 4;\n"
       << "  mov.u32 %s_dyn_base, s_dyn;\n"
       << "  add.u32 %s_ht_base, %s_dyn_base, " << s_ht_off << ";\n"
       << "  ld.global.u64 %ram,       [%vm + " << offsetof(VmState, ram) << "];\n"
       << "  ld.global.u64 %rsz,       [%vm + " << offsetof(VmState, ram_size) << "];\n"
       << "  ld.global.u64 %jtbl,      [%vm + " << offsetof(VmState, jit_table) << "];\n"
       << "  ld.global.u64 %cpus_base, [%vm + " << offsetof(VmState, cpus) << "];\n"
       << "  ld.global.u32 %jep,       [%vm + " << offsetof(VmState, jit_epoch) << "];\n"
       << "  ld.global.u32 %jpub,      [%vm + " << offsetof(VmState, jit_pub_epoch) << "];\n"
       << "  ld.global.u32 %tep,       [%vm + " << offsetof(VmState, tlb_epoch) << "];\n"
       << "  ld.global.u32 %ncpu,      [%vm + " << offsetof(VmState, num_cpus) << "];\n"
       << "  sub.u64 %ram_bias, %ram, " << PHYS_RAM_BASE << ";\n";

    // Companion Helper Warp (in CTA 0, Warp == %vpcta when p_use_helper == 1 and simt == 0!)
    if (cfg.use_helper_warp) {
        ss << "  setp.ne.u32 %p0, %use_hlp, 0;\n"
           << "  setp.eq.and.u32 %p0, %rctaid, 0, %p0;\n"
           << "  setp.eq.and.u32 %p0, %simt, 0, %p0;\n"
           << "  @!%p0 bra L_not_helper;\n"
           << "  shl.b32 %w0, %vpcta, 5;\n"
           << "  setp.ge.u32 %p1, %rtid, %w0;\n"
           << "  @!%p1 bra L_not_helper;\n"
           << "  setp.ne.u32 %p2, %rtid, %w0; @%p2 ret;\n"
           << "  ld.global.u64 %bridge, [%vm + " << offsetof(VmState, bridge) << "];\n"
           << "  setp.eq.u64 %p0, %bridge, 0; @%p0 ret;\n"
           << "  mov.u32 %w3, s_dyn; add.u32 %w3, %w3, " << s_done_off << ";\n"
           << "L_hlp_loop:\n"
           << "  ld.volatile.shared.u32 %w0, [%w3]; setp.ge.u32 %p0, %w0, %vpcta; @%p0 ret;\n"
           << "  ld.global.cv.u32 %w1, [%bridge + " << offsetof(HostBridge, force_exit) << "];\n"
           << "  ld.global.cv.u32 %w2, [%bridge + " << offsetof(HostBridge, shutdown_flag) << "];\n"
           << "  or.b32 %w1, %w1, %w2;\n"
           << "  setp.ne.u32 %p0, %w1, 0; @%p0 st.global.u32 [%vm + " << offsetof(VmState, stop_gpu) << "], 1;\n"
           << "  @%p0 ret;\n";
        // Poll Host->GPU VirtIO (1..5) and UART (10) IRQ sequence counters so persistent JIT wakes in <4us!
        static const uint32_t kPollIrqs[6] = {1u, 2u, 3u, 4u, 5u, 10u};
        for (uint32_t irq : kPollIrqs) {
            ss << "  ld.global.cv.u32 %w1, [%bridge + " << (offsetof(HostBridge, host_irq_seq) + irq * 4u) << "];\n"
               << "  ld.global.u32 %w2, [%vm + " << (offsetof(VmState, seen_irq_seq) + irq * 4u) << "];\n"
               << "  setp.ne.u32 %p0, %w1, %w2; @%p0 st.global.u32 [%vm + " << offsetof(VmState, jit_irq_wake) << "], 1;\n";
            if (use_mk) {
                ss << "  @%p0 st.global.wt.u32 [%bridge + " << offsetof(HostBridge, fb_need_bridge) << "], 1;\n";
            }
        }
        if (use_mk) {
            ss << "  ld.global.cv.u32 %w1, [%bridge + " << offsetof(HostBridge, jit_swap_ready) << "];\n"
               << "  setp.ne.u32 %p0, %w1, 0; @%p0 st.global.u32 [%vm + " << offsetof(VmState, jit_swap_gpu) << "], 1;\n";
        }
        ss << "  nanosleep.u32 4096;\n"
           << "  bra L_hlp_loop;\n"
           << "L_not_helper:\n";
    }

    // Converged Thread -> Hart ID + private SMEM TLB slice
    // All 32 lanes of MIMD warps stay converged through uniform setup & early-exit checks!
    ss << "  and.b32 %lane, %rtid, 31;\n"
       << "  setp.ne.u32 %p0, %simt, 0; @%p0 bra L_mode_simt;\n"
       << "  shr.u32 %vslot, %rtid, 5;\n"
       << "  setp.ge.u32 %p1, %vslot, %vpcta; @%p1 ret;\n"
       << "  mad.lo.u32 %hart, %rctaid, %vpcta, %vslot;\n"
       << "  setp.ge.u32 %p1, %hart, %ncpu; @%p1 bra L_early_ret;\n";
    if (enable_warp_workers) {
        ss << "  add.u32 %w0, %s_dyn_base, " << s_wt_off << ";\n"
           << "  mad.lo.u32 %wtbase, %vslot, " << WT_MAILBOX_BYTES << ", %w0;\n"
           << "  setp.eq.u32 %p_wt_en, %simt, 0;\n";
    }
    ss << "  bra L_hart_ready;\n"
       << "L_mode_simt:\n"
       << "  mov.u32 %vslot, %rtid;\n"
       << "  mad.lo.u32 %hart, %rctaid, %rntid, %rtid;\n"
       << "  setp.ge.u32 %p1, %hart, %ncpu; @%p1 ret;\n";
    if (enable_warp_workers) {
        ss << "  setp.ne.u32 %p_wt_en, 0, 0;\n";
    }

    ss << "L_hart_ready:\n"
       << "  mad.lo.u32 %tlb_sbase, %vslot, %tlb_bytes, %s_dyn_base;\n"
       << "  setp.ne.u32 %p0, %jep, %jpub; @%p0 bra L_early_ret;\n"
       << "  mul.wide.u32 %t1, %hart, " << sizeof(CpuState) << "; add.u64 %cpu, %cpus_base, %t1;\n"
       << "  ld.global.u32 %w0, [%cpu + " << offsetof(CpuState, state) << "];\n";
    if (use_mk) {
        // Inline WFI wakeup check in megakernel prologue (MIMD lanes still converged here per!)
        ss << "  setp.eq.u32 %p0, %w0, " << HART_RUNNING << "; @%p0 bra L_state_run;\n"
           << "  setp.ne.u32 %p0, %w0, " << HART_WFI << "; @%p0 bra L_early_ret;\n"
           << "  ld.global.u64 %t1, [%cpu + " << offsetof(CpuState, sie) << "];\n"
           << "  ld.global.u32 %w1, [%cpu + " << offsetof(CpuState, pending_sip) << "]; cvt.u64.u32 %t2, %w1;\n"
           << "  ld.global.u64 %t3, [%cpu + " << offsetof(CpuState, stimecmp) << "];\n"
           << "  mov.u64 %t4, %globaltimer; ld.global.u64 %t5, [%vm + " << offsetof(VmState, boot_globaltimer_ns) << "];\n"
           << "  sub.u64 %t4, %t4, %t5; ld.global.u32 %w2, [%vm + " << offsetof(VmState, time_shift) << "]; shr.u64 %t4, %t4, %w2;\n"
           << "  ld.global.u64 %t5, [%vm + " << offsetof(VmState, time_warp_ticks) << "]; add.u64 %t4, %t4, %t5;\n"
           << "  setp.ge.u64 %p0, %t4, %t3; @%p0 or.b64 %t2, %t2, " << IRQ_BIT_STIP << ";\n"
           << "  and.b64 %t2, %t2, %t1; setp.eq.u64 %p0, %t2, 0; @%p0 bra L_early_ret;\n"
           << "  add.u64 %t0, %cpu, " << offsetof(CpuState, state) << ";\n"
           << "  setp.eq.u32 %p1, %lane, 0; setp.ne.or.u32 %p1, %simt, 0, %p1; @%p1 atom.global.exch.b32 %w0, [%t0], " << HART_RUNNING << ";\n"
           << "L_state_run:\n";
    } else {
        ss << "  setp.ne.u32 %p0, %w0, " << HART_RUNNING << "; @%p0 bra L_early_ret;\n";
    }
    // Park MIMD lanes 1..31 after converged uniform prologue!
    if (!enable_warp_workers) {
        ss << "  setp.eq.u32 %p1, %simt, 0; setp.ne.and.u32 %p1, %lane, 0, %p1; @%p1 ret;\n";
    }
    ss << "  ld.global.u64 %pc,   [%cpu + " << offsetof(CpuState, pc) << "];\n"
       << "  ld.global.u32 %priv, [%cpu + " << offsetof(CpuState, priv) << "];\n"
       << "  ld.global.u64 %satp, [%cpu + " << offsetof(CpuState, satp) << "];\n"
       << "  ld.global.u64 %sst,  [%cpu + " << offsetof(CpuState, sstatus) << "];\n"
       << "  shr.u64 %t0, %satp, 60; cvt.u32.u64 %w_mode, %t0;\n"
       << "  and.b64 %satp_root, %satp, 17592186044415; shl.b64 %satp_root, %satp_root, 12;\n"
       << "  setp.eq.u32 %p_bare, %w_mode, 0;\n"
       << "  setp.eq.or.u32 %p_bare, %priv, " << PRIV_M << ", %p_bare;\n"
       << "  and.b32 %w0, %priv, 3; cvt.u64.u32 %tlb_ctx, %w0; shl.b64 %tlb_ctx, %tlb_ctx, 2;\n"
       << "  and.b64 %t0, %sst, " << MSTATUS_SUM << "; setp.ne.u64 %p0, %t0, 0; selp.u64 %t0, 16, 0, %p0; or.b64 %tlb_ctx, %tlb_ctx, %t0;\n"
       << "  and.b64 %t0, %sst, " << MSTATUS_MXR << "; setp.ne.u64 %p0, %t0, 0; selp.u64 %t0, 32, 0, %p0; or.b64 %tlb_ctx, %tlb_ctx, %t0;\n"
       << "  mov.u64 %l0_rtag, 18446744073709551615; mov.u64 %l0_wtag, 18446744073709551615;\n"
       << "  mov.u64 %l0_rdelta, 0; mov.u64 %l0_wdelta, 0;\n"
       << "  mov.u64 %sp_vpg, 18446744073709551615; mov.u64 %sp_delta, 0;\n"
       << "  mov.u64 %tot_insns, 0; mov.u32 %w_insns, 0; mov.u32 %chk, 0; mov.u32 %fp_dirty, 0;\n";
    ss << "  setp.eq.u32 %p_pred, %simt, 0; setp.lt.and.u32 %p_pred, %vslot, " << PRED_MAX_SLOTS << ", %p_pred;\n"
       << "  mov.u32 %w0, s_pred; mad.lo.u32 %spred, %vslot, " << PRED_SLOT_BYTES << ", %w0;\n"
       << "  mov.u64 %pic_va0, 1; mov.u32 %pic_slot0, 0;\n";
    if (cfg.use_ras) {
        ss << "  mov.u64 %ras_pc0, 0; mov.u32 %ras_slot0, 0; mov.u32 %ras_sp, 0; mov.u32 %ras_cnt, 0;\n";
    }

    for (uint32_t r = 1; r < 32; ++r) {
        if (gpr_mask & (1u << r)) {
            ss << "  ld.global.u64 %gx" << r << ", [%cpu + " << (r * 8) << "];\n";
        }
    }

    // Safely pre-seed %sp_vpg / %sp_delta in prologue for (sp - 16) page (stack grows downward!)
    // Handles BOTH Bare RAM and Sv39/Sv48 (via warm persistent SMEM TLB!)
    ss << "  sub.u64 %t3, %gx2, 16;\n"
       << "  @!%p_bare bra L_sp_seed_sv;\n"
       << "  sub.u64 %t0, %t3, " << PHYS_RAM_BASE << ";\n"
       << "  setp.ge.u64 %p0, %t0, %rsz; @%p0 bra L_skip_sp_seed;\n"
       << "  setp.eq.u64 %p0, %bmap, 0; @%p0 bra L_do_sp_seed;\n"
       << "  shr.u64 %t1, %t0, 12; shr.u64 %t2, %t1, 1; shl.b64 %t2, %t2, 2; add.u64 %t2, %bmap, %t2;\n"
       << "  ld.global.u32 %w0, [%t2]; cvt.u32.u64 %w1, %t1; and.b32 %w1, %w1, 1; shl.b32 %w1, %w1, 4;\n"
       << "  shr.u32 %w0, %w0, %w1; and.b32 %w0, %w0, 65535; setp.ne.u32 %p0, %w0, 0; @%p0 bra L_skip_sp_seed;\n"
       << "L_do_sp_seed:\n"
       << "  and.b64 %sp_vpg, %t3, 18446744073709547520; mov.u64 %sp_delta, %ram_bias;\n"
       << "  mov.u64 %l0_wtag, %sp_vpg; mov.u64 %l0_wdelta, %ram_bias;\n"
       << "  bra L_skip_sp_seed;\n"
       << "L_sp_seed_sv:\n"
       << "  cvt.u32.u64 %w0, %t3; shr.u32 %w1, %w0, 12; shr.u32 %w2, %w1, 11; xor.b32 %w1, %w1, %w2; and.b32 %w1, %w1, %tlb_mask;\n"
       << "  shl.b32 %soff, %w1, 4; add.u32 %soff, %tlb_sbase, %soff; ld.shared.v2.u64 {%tag, %delta}, [%soff];\n"
       << "  and.b64 %vpg, %t3, 18446744073709547520; or.b64 %vpg_ctx, %vpg, %tlb_ctx;\n"
       << "  and.b64 %chk64, %tag, 18446744073709551549; setp.ne.u64 %p0, %chk64, %vpg_ctx; @%p0 bra L_skip_sp_seed;\n"
       << "  mov.u64 %sp_vpg, %vpg; mov.u64 %sp_delta, %delta;\n"
       << "  mov.u64 %l0_wtag, %vpg; mov.u64 %l0_wdelta, %delta;\n"
       << "L_skip_sp_seed:\n";

    if (use_fp) {
        const char* fp_bail = use_mk ? "L_early_ret_bridge" : "L_early_ret";
        ss << "  and.b64 %t0, %sst, " << MSTATUS_FS_MASK << "; setp.eq.u64 %p0, %t0, 0; @%p0 bra " << fp_bail << ";\n";
        if (reg.has_dyn_rm) {
            ss << "  ld.global.u32 %w0, [%cpu + " << offsetof(CpuState, fcsr) << "];\n"
               << "  and.b32 %w0, %w0, 224; setp.ne.u32 %p0, %w0, 0; @%p0 bra " << fp_bail << ";\n";
        }
    }
    // Exit or park lanes 1..31 AFTER all warp-uniform early-exit checks!
    if (enable_warp_workers) {
        if (enable_wdtlb) apex::warp_dtlb::emit_wdtlb_reg_init(ss, wdtlb_ways);
        ss << "  setp.ne.and.u32 %p0, %lane, 0, %p_wt_en; @%p0 bra L_wt_worker_park;\n";
    } else {
        ss << "  setp.eq.u32 %p0, %simt, 0; setp.ne.and.u32 %p0, %lane, 0, %p0; @%p0 ret;\n";
    }
    if (use_fp) {
        for (uint32_t r = 0; r < 32; ++r) {
            if (fp32_native) ss << "  ld.global.f32 %gf" << r << ", [%cpu + " << (256 + r * 8) << "];\n";
            else             ss << "  ld.global.u64 %gf" << r << ", [%cpu + " << (256 + r * 8) << "];\n";
        }
    }

    // ========================================================================
    // Top-Level Compact Indirect Dispatch Loop (ONLY indirect-reachable targets!)
    // ========================================================================
    ss << "\nL_dispatch:\n"
       << "  add.u32 %chk, %chk, 1; and.b32 %w0, %chk, 4095; setp.ne.u32 %p0, %w0, 0; @%p0 bra L_disp_go;\n"
       << "  ld.global.u32 %w0, [%vm + " << offsetof(VmState, stop_gpu) << "];\n";
    if (use_mk) {
        ss << "  ld.global.u32 %w1, [%vm + " << offsetof(VmState, jit_swap_gpu) << "]; or.b32 %w0, %w0, %w1;\n"
           << "  setp.ne.u32 %p0, %w0, 0; @%p0 bra L_exit;\n"
           << "  ld.global.u32 %w0, [%vm + " << offsetof(VmState, jit_irq_wake) << "]; setp.ne.u32 %p0, %w0, 0; @%p0 bra " << bail_lbl << ";\n";
    } else {
        ss << "  ld.global.u32 %w1, [%vm + " << offsetof(VmState, jit_irq_wake) << "]; or.b32 %w0, %w0, %w1;\n"
           << "  setp.ne.u32 %p0, %w0, 0; @%p0 bra L_exit;\n";
    }
    ss << "  ld.global.u32 %w0, [%vm + " << offsetof(VmState, tlb_epoch) << "]; setp.ne.u32 %p0, %w0, %tep; @%p0 bra " << bail_lbl << ";\n"
       << "  ld.global.u32 %w0, [%vm + " << offsetof(VmState, jit_epoch) << "]; setp.ne.u32 %p0, %w0, %jep; @%p0 bra L_exit;\n"
       // Periodic RISC-V S-mode / U-mode interrupt & timer check!
       << "  setp.eq.u32 %p0, %priv, " << PRIV_M << "; @%p0 bra L_disp_go;\n"
       << "  and.b64 %t0, %sst, " << MSTATUS_SIE << "; setp.ne.u64 %p0, %t0, 0;\n"
       << "  setp.eq.or.u32 %p0, %priv, 0, %p0; @!%p0 bra L_disp_go;\n"
       << "  ld.global.u64 %t1, [%cpu + " << offsetof(CpuState, sie) << "]; setp.eq.u64 %p0, %t1, 0; @%p0 bra L_disp_go;\n"
       << "  ld.global.u32 %w0, [%cpu + " << offsetof(CpuState, pending_sip) << "]; cvt.u64.u32 %t2, %w0;\n"
       << "  and.b64 %t2, %t2, %t1; setp.ne.u64 %p0, %t2, 0; @%p0 bra " << bail_lbl << ";\n"
       << "  and.b64 %t2, %t1, " << IRQ_BIT_STIP << "; setp.eq.u64 %p0, %t2, 0; @%p0 bra L_disp_go;\n"
       << "  ld.global.u64 %t3, [%cpu + " << offsetof(CpuState, stimecmp) << "];\n"
       << "  mov.u64 %t4, %globaltimer; ld.global.u64 %t5, [%vm + " << offsetof(VmState, boot_globaltimer_ns) << "];\n"
       << "  sub.u64 %t4, %t4, %t5; ld.global.u32 %w0, [%vm + " << offsetof(VmState, time_shift) << "]; shr.u64 %t4, %t4, %w0;\n"
       << "  ld.global.u64 %t5, [%vm + " << offsetof(VmState, time_warp_ticks) << "]; add.u64 %t4, %t4, %t5;\n"
       << "  setp.ge.u64 %p0, %t4, %t3; @%p0 bra " << bail_lbl << ";\n"
       << "L_disp_go:\n"
       << "  @%p_bare mov.u64 %t4, %pc; @%p_bare bra L_disp_hash;\n"
       << "  and.b64 %vpg, %pc, 18446744073709547520; or.b64 %vpg_ctx, %vpg, %tlb_ctx;\n"
       << "  cvt.u32.u64 %w0, %pc; shr.u32 %w0, %w0, 12; shr.u32 %w1, %w0, 11; xor.b32 %w0, %w0, %w1; and.b32 %w0, %w0, %tlb_mask;\n"
       << "  shl.b32 %soff, %w0, 4; add.u32 %soff, %tlb_sbase, %soff;\n"
       << "  ld.shared.v2.u64 {%tag, %delta}, [%soff];\n"
       << "  and.b64 %chk64, %tag, 18446744073709551550; setp.ne.u64 %p0, %chk64, %vpg_ctx; @%p0 bra L_itlb_miss;\n"
       << "  add.u64 %t4, %pc, %delta; sub.u64 %t4, %t4, %ram_bias;\n"
       << "  bra L_disp_hash;\n"
       << "L_itlb_miss:\n"
       << "  mov.u64 %va, %pc; mov.u32 %w_acc, 0; mov.u32 %w_ret, 0; bra L_tlb_walk;\n"
       << "L_wret_0:\n"
       << "  setp.eq.u64 %p0, %w_tag, 2048; @%p0 bra " << bail_lbl << ";\n"
       << "  add.u64 %t4, %pc, %w_delta; sub.u64 %t4, %t4, %ram_bias;\n"
       << "L_disp_hash:\n";

    if (cfg.use_smem_ht) {
        // 2-way linear-probing SMEM s_ht (h and (h+1)&MASK) + Bare victim SMEM BTB!
        ss << "  sub.u64 %t0, %t4, " << PHYS_RAM_BASE << ";\n"
           << "  shr.u64 %t1, %t0, 1; shr.u64 %t2, %t0, 12; xor.b64 %t1, %t1, %t2;\n"
           << "  cvt.u32.u64 %w0, %t1; and.b32 %w0, %w0, " << SMEM_HT_MASK << ";\n"
           << "  shl.b32 %soff, %w0, 3; add.u32 %soff, %s_ht_base, %soff;\n"
           << "  ld.shared.u64 %t3, [%soff];\n"
           << "  shr.u64 %t5, %t3, 16; setp.eq.u64 %p0, %t5, %t0; @%p0 bra L_disp_ht_hit;\n"
           << "  add.u32 %w0, %w0, 1; and.b32 %w0, %w0, " << SMEM_HT_MASK << ";\n"
           << "  shl.b32 %soff, %w0, 3; add.u32 %soff, %s_ht_base, %soff;\n"
           << "  ld.shared.u64 %t3, [%soff];\n"
           << "  shr.u64 %t5, %t3, 16; setp.ne.u64 %p0, %t5, %t0; @%p0 bra L_disp_bare_vic;\n"
           << "L_disp_ht_hit:\n"
           << "  cvt.u32.u64 %w2, %t3; and.b32 %w2, %w2, 65535;\n"
           << "  setp.eq.u32 %p0, %w2, 0; @%p0 bra L_disp_bare_vic;\n"
           << "  mov.u64 %pic_va0, %pc; mov.u32 %pic_slot0, %w2;\n"
           << "  sub.u32 %bid, %w2, 1;\n"
           << "  @%p_bare bra L_jt_go;\n"
           << "  @!%p_pred bra L_jt_go;\n"
           << "  bra L_disp_btb_ins;\n"
           << "L_disp_bare_vic:\n"
           << "  and.pred %p0, %p_bare, %p_pred; @!%p0 bra L_disp_vram_ht;\n"
           << "  cvt.u32.u64 %w0, %pc; shr.u32 %w1, %w0, 2; shr.u32 %w2, %w0, 10; xor.b32 %w1, %w1, %w2; and.b32 %w1, %w1, 7;\n"
           << "  shl.b32 %soff, %w1, 5; add.u32 %soff, %soff, %spred;\n"
           << "  ld.shared.v2.u64 {%t0, %t1}, [%soff + " << PRED_BTB_OFF << "];\n"
           << "  ld.shared.v2.u64 {%t2, %t3}, [%soff + " << (PRED_BTB_OFF + 16u) << "];\n"
           << "  shr.s64 %t5, %t0, 16; setp.eq.u64 %p0, %t5, %pc; @%p0 mov.u64 %t6, %t0; @%p0 bra L_disp_vic_hit;\n"
           << "  shr.s64 %t5, %t1, 16; setp.eq.u64 %p0, %t5, %pc; @%p0 mov.u64 %t6, %t1; @%p0 bra L_disp_vic_hit;\n"
           << "  shr.s64 %t5, %t2, 16; setp.eq.u64 %p0, %t5, %pc; @%p0 mov.u64 %t6, %t2; @%p0 bra L_disp_vic_hit;\n"
           << "  shr.s64 %t5, %t3, 16; setp.ne.u64 %p0, %t5, %pc; @%p0 bra L_disp_vram_ht;\n"
           << "  mov.u64 %t6, %t3;\n"
           << "L_disp_vic_hit:\n"
           << "  cvt.u32.u64 %w2, %t6; and.b32 %w2, %w2, 65535; setp.eq.u32 %p0, %w2, 0; @%p0 bra L_disp_vram_ht;\n"
           << "  mov.u64 %pic_va0, %pc; mov.u32 %pic_slot0, %w2;\n"
           << "  sub.u32 %bid, %w2, 1; bra L_jt_go;\n"
           << "L_disp_vram_ht:\n";
    }
    ss << "  ld.global.u32 %w0, [%vm + " << offsetof(VmState, jit_hash_mask) << "]; cvt.u64.u32 %t1, %w0;\n"
       << "  shr.u64 %t0, %t4, 1; and.b64 %t0, %t0, %t1;\n"
       << "  mul.lo.u64 %t0, %t0, " << sizeof(JitSlot) << "; add.u64 %t0, %jtbl, %t0;\n"
       << "  ld.global.u64 %t1, [%t0 + " << offsetof(JitSlot, phys_pc) << "]; setp.ne.u64 %p0, %t1, %t4; @%p0 bra " << bail_lbl << ";\n"
       << "  ld.global.u32 %w0, [%t0 + " << offsetof(JitSlot, epoch) << "]; setp.ne.u32 %p0, %w0, %jep; @%p0 bra L_exit;\n"
       << "  ld.global.u32 %w2, [%t0 + " << offsetof(JitSlot, block_id) << "]; setp.eq.u32 %p0, %w2, 0; @%p0 bra " << bail_lbl << ";\n"
       << "  sub.u32 %bid, %w2, 1;\n"
       << "  setp.ge.u32 %p0, %bid, " << reg.jt_blocks.size() << "; @%p0 bra " << bail_lbl << ";\n"
       << "  mov.u64 %pic_va0, %pc; mov.u32 %pic_slot0, %w2;\n"
       << "  @!%p_pred bra L_jt_go;\n"
       << "L_disp_btb_ins:\n"
       << "  cvt.u32.u64 %w0, %pc; shr.u32 %w1, %w0, 2; shr.u32 %w3, %w0, 10; xor.b32 %w1, %w1, %w3; and.b32 %w1, %w1, 7;\n"
       << "  and.b32 %w3, %chk, 3; shl.b32 %soff, %w1, 5; shl.b32 %w3, %w3, 3; add.u32 %soff, %soff, %w3; add.u32 %soff, %soff, %spred;\n"
       << "  shl.b64 %t0, %pc, 16; cvt.u64.u32 %t1, %w2; or.b64 %t0, %t0, %t1;\n"
       << "  st.shared.u64 [%soff + " << PRED_BTB_OFF << "], %t0;\n";

    ss << "L_jt_go:\n"
       << "L_jt: .branchtargets ";
    for (size_t i = 0; i < reg.jt_blocks.size(); ++i) {
        if (i > 0) ss << ", ";
        ss << "L_blk_" << reg.jt_blocks[i];
    }
    ss << ";\n  brx.idx %bid, L_jt;\n\n";

    // ========================================================================
    // Emit ALL Non-Overlapping Basic Blocks
    // ========================================================================
    uint32_t next_wret_id = 1;
    uint32_t zb_wret_id   = (!use_inline_brx_walk) ? (next_wret_id++) : 0u;
    uint32_t rvv_uid      = 0;
    std::vector<std::string> rvv_ret_labels;
    std::ostringstream cold_mem_ss;

    for (size_t bi = 0; bi < reg.blocks.size(); ++bi) {
        const auto& bb     = reg.blocks[bi];
        const auto& groups = all_groups[bi];
        const auto& i2g    = all_i2g[bi];
        uint32_t bid       = bb.id;

        ss << "L_blk_" << bid << ":\n";
        if (bb.crosses_page_insn) {
            ss << "  @!%p_bare bra " << bail_lbl << ";\n";
        }
        // Emit Warp-Turbo fast-path guard at head of detected bulk memop loops!
        if (wt.has_warp_turbo) {
            auto wtit = wt.bid_to_wt_idx.find(bid);
            if (wtit != wt.bid_to_wt_idx.end()) {
                uint32_t widx = wtit->second;
                emit_wt_block_prologue(ss, cold_mem_ss, wt.memops[widx], widx, false, 0,
                                       next_wret_id, "L_tlb_walk", "L_wret_", cfg.use_warp_turbo2);
            }
        }
        // Self-Loop Unroll/Algebraic Burst OR Diamond-Latch Header Prologue!
        if (!enable_wt || !wt.bid_to_wt_idx.count(bid)) {
            if (loop_plan.self_loops.count(bid)) {
                auto fit = reg.pc_to_bid.find(bb.end_pc);
                bool fall_in = (fit != reg.pc_to_bid.end());
                std::string fall_lbl = fall_in ? ("L_blk_" + std::to_string(fit->second)) : "L_dispatch";
                bool fall_sp = fall_in && ((bb.start_pc & ~0xFFFULL) == (bb.end_pc & ~0xFFFULL));
                std::string epi_lbl = "L_lp_epi_" + std::to_string(bid);
                if (apex::loop_opt::emit_self_loop_burst(ss, cold_mem_ss, loop_plan, bid, loop_env,
                                                         epi_lbl, fall_lbl, (int64_t)(bb.end_pc - bb.start_pc),
                                                         fall_sp, lp_uid)) {
                    ss << epi_lbl << ":\n";
                }
            } else if (loop_plan.diamond_by_hdr.count(bid)) {
                apex::loop_opt::emit_diamond_hdr_prologue(ss, loop_plan, bid, "L_dl_fast_" + std::to_string(bid));
            }
        }

        auto lbl = [&](const char* kind, uint32_t idx) {
            return "L_b" + std::to_string(bid) + "_" + kind + "_" + std::to_string(idx);
        };

        auto emit_static_jump = [&](uint64_t tgt_phys, int64_t pc_delta, uint32_t cnt,
                                    bool is_back, bool count_already_added, int64_t fallthrough_next_bid) {
            auto it = reg.pc_to_bid.find(tgt_phys);
            if (!count_already_added) {
                ss << "  add.u32 %w_insns, %w_insns, " << cnt << ";\n";
            }
            ss << "  add.u64 %pc, %pc, " << (uint64_t)pc_delta << ";\n";
            if (it != reg.pc_to_bid.end()) {
                uint32_t tgt_bid = it->second;
                bool same_page = ((bb.start_pc & ~0xFFFULL) == (tgt_phys & ~0xFFFULL));
                if (is_back) {
                    ss << "  setp.ge.u32 %p7, %w_insns, %rem; @%p7 bra L_exit;\n";
                    // Route cold backedge IRQ check directly to target block when non-spin same-page!
                    bool direct_cold_tgt = (!bb.is_spin_wait && same_page);
                    std::string lchk  = lbl("bchk", tgt_bid);
                    std::string lcont = direct_cold_tgt ? ("L_blk_" + std::to_string(tgt_bid)) : lbl("bcont", tgt_bid);
                    ss << "  add.u32 %chk, %chk, 1; and.b32 %w7, %chk, 4095; setp.eq.u32 %p7, %w7, 0; @%p7 bra " << lchk << ";\n";
                    if (!direct_cold_tgt) ss << lcont << ":\n";
                    cold_mem_ss << lchk << ":\n"
                                << "  ld.global.u32 %w7, [%vm + " << offsetof(VmState, stop_gpu) << "];\n";
                    if (use_mk) {
                        cold_mem_ss << "  ld.global.u32 %w6, [%vm + " << offsetof(VmState, jit_swap_gpu) << "]; or.b32 %w7, %w7, %w6;\n"
                                    << "  setp.ne.u32 %p7, %w7, 0; @%p7 bra L_exit;\n"
                                    << "  ld.global.u32 %w7, [%vm + " << offsetof(VmState, jit_irq_wake) << "]; setp.ne.u32 %p7, %w7, 0; @%p7 bra " << bail_lbl << ";\n";
                    } else {
                        cold_mem_ss << "  ld.global.u32 %w6, [%vm + " << offsetof(VmState, jit_irq_wake) << "]; or.b32 %w7, %w7, %w6;\n"
                                    << "  setp.ne.u32 %p7, %w7, 0; @%p7 bra L_exit;\n";
                    }
                    cold_mem_ss << "  ld.global.u32 %w7, [%vm + " << offsetof(VmState, tlb_epoch) << "]; setp.ne.u32 %p7, %w7, %tep; @%p7 bra " << bail_lbl << ";\n";
                    if (bb.has_back_loop) {
                        cold_mem_ss << "  setp.eq.u32 %p7, %priv, " << PRIV_M << "; @%p7 bra " << lcont << ";\n"
                                    << "  and.b64 %t0, %sst, " << MSTATUS_SIE << "; setp.ne.u64 %p7, %t0, 0; setp.eq.or.u32 %p7, %priv, 0, %p7; @!%p7 bra " << lcont << ";\n"
                                    << "  ld.global.u64 %t1, [%cpu + " << offsetof(CpuState, sie) << "]; setp.eq.u64 %p7, %t1, 0; @%p7 bra " << lcont << ";\n"
                                    << "  ld.global.u32 %w7, [%cpu + " << offsetof(CpuState, pending_sip) << "]; cvt.u64.u32 %t2, %w7; and.b64 %t2, %t2, %t1; setp.ne.u64 %p7, %t2, 0; @%p7 bra " << bail_lbl << ";\n"
                                    << "  and.b64 %t2, %t1, " << IRQ_BIT_STIP << "; setp.eq.u64 %p7, %t2, 0; @%p7 bra " << lcont << ";\n"
                                    << "  ld.global.u64 %t3, [%cpu + " << offsetof(CpuState, stimecmp) << "];\n"
                                    << "  mov.u64 %t4, %globaltimer; ld.global.u64 %t5, [%vm + " << offsetof(VmState, boot_globaltimer_ns) << "];\n"
                                    << "  sub.u64 %t4, %t4, %t5; ld.global.u32 %w7, [%vm + " << offsetof(VmState, time_shift) << "]; shr.u64 %t4, %t4, %w7;\n"
                                    << "  ld.global.u64 %t5, [%vm + " << offsetof(VmState, time_warp_ticks) << "]; add.u64 %t4, %t4, %t5;\n"
                                    << "  setp.ge.u64 %p7, %t4, %t3; @%p7 bra " << bail_lbl << ";\n";
                    }
                    cold_mem_ss << "  bra " << lcont << ";\n";
                    if (bb.is_spin_wait) {
                        // Tight SMP spin-wait loop: yield cleanly via nanosleep AND after ~8192 spins exit
                        // gracefully so another hart in fallback can never deadlock a barrier!
                        ss << "  nanosleep.u32 64;\n"
                           << "  add.u32 %chk, %chk, 1; setp.ge.u32 %p7, %chk, 8192; @%p7 bra L_exit;\n";
                    }
                }
                if (same_page) {
                    if (!is_back && (int64_t)tgt_bid == fallthrough_next_bid) {
                        // Fall through directly into next block — 0 instructions!
                    } else {
                        ss << "  bra L_blk_" << tgt_bid << ";\n";
                    }
                } else {
                    emit_sv39_xpage_chain_ptx(ss, tgt_phys, "L_blk_" + std::to_string(tgt_bid), "L_dispatch");
                }
            } else {
                ss << "  bra L_dispatch;\n";
            }
        };

        // Helper: emit ZERO-LABEL-BLOAT Memory Translation for a MemGroup!
        //   - When !use_inline_brx_walk (large regions >96 memgrps):
        //     ZERO `lmis`, ZERO `lgo`, ZERO `lbail` labels!!
        //     Uses Predicated `LDS.128` (`@!%p0 ld.shared.v2.u64`) for non-sp groups (works in BOTH Bare & Sv39!)
        //     and direct `@!%p0 add %pc; @!%p0 bra L_exit;` -> shrinks PTX basic blocks by 3x-4x!
        //   - When use_inline_brx_walk (<=96 memgrps, e.g. mmu_sv39 / fp_bvh / syscall_trap):
        //     For Sv39-heavy direct SMEM path + inline L_tlb_walk return via compact L_wret_jt (0 kernel exits!).
        auto emit_group_translate = [&](uint32_t tag_idx, uint32_t insn_off, uint32_t insns_before,
                                        uint32_t rs1, int64_t min_off, int64_t span,
                                        uint32_t align, bool is_write, bool is_sp_grp,
                                        const char* out_ptr_reg) {
            if (min_off == 0) ss << "  mov.u64 %va, " << rname(rs1) << ";\n";
            else              ss << "  add.u64 %va, " << rname(rs1) << ", " << (uint64_t)min_off << ";\n";
            ss << "  and.b64 %vpg, %va, 18446744073709547520;\n";

            if (!use_inline_brx_walk) {
                // =================================================================
                // ZERO-BACKEDGE PREDICATED PATH + 1-EDGE L_zb_fill TRAMPOLINE!
                // Populates SMEM + persistent L2 d_jit_tlb on Sv39 miss -> NEVER infinite-bails!
                // =================================================================
                const char* zb_tgt = (is_sp_grp || is_write) ? "L_zb_fill_w" : "L_zb_fill_r";
                if (is_sp_grp) {
                    ss << "  setp.eq.u64 %p0, %vpg, %sp_vpg;\n"
                       << "  mov.u64 %delta, %sp_delta;\n"
                       << "  cvt.u32.u64 %w0, %va;\n"
                       << "  @!%p0 shr.u32 %w1, %w0, 12; @!%p0 shr.u32 %w2, %w1, 11; @!%p0 xor.b32 %w1, %w1, %w2; @!%p0 and.b32 %w1, %w1, %tlb_mask;\n"
                       << "  @!%p0 shl.b32 %soff, %w1, 4; @!%p0 add.u32 %soff, %tlb_sbase, %soff;\n"
                       << "  @!%p0 ld.shared.v2.u64 {%tag, %delta}, [%soff];\n"
                       << "  @!%p0 or.b64 %vpg_ctx, %vpg, %tlb_ctx;\n"
                       << "  @!%p0 and.b64 %chk64, %tag, 18446744073709551549;\n"
                       << "  @!%p0 setp.eq.u64 %p0, %chk64, %vpg_ctx;\n"
                       << "  @%p0 mov.u64 %sp_vpg, %vpg; @%p0 mov.u64 %sp_delta, %delta;\n"
                       << "  setp.eq.u32 %p2, 0, 0;\n";
                    if (align > 1) ss << "  and.b32 %w1, %w0, " << (align - 1) << "; setp.eq.and.u32 %p2, %w1, 0, %p2;\n";
                    if (span > align) ss << "  and.b32 %w1, %w0, 4095; setp.le.and.u32 %p2, %w1, " << (4096 - span) << ", %p2;\n";
                    ss << "  and.pred %p0, %p0, %p2;\n";
                    if (insn_off > 0)     ss << "  @!%p0 add.u64 %pc, %pc, " << insn_off << ";\n";
                    if (insns_before > 0) ss << "  @!%p0 add.u32 %w_insns, %w_insns, " << insns_before << ";\n";
                    ss << "  @!%p0 mov.u32 %w_rjt, " << (insn_off == 0 ? 1u : 0u) << ";\n"
                       << "  @!%p2 bra " << bail_lbl << ";\n"
                       << "  @!%p0 bra " << zb_tgt << ";\n"
                       << "  add.u64 " << out_ptr_reg << ", %va, %delta;\n";
                } else if (!is_write) {
                    ss << "  setp.eq.u64 %p0, %vpg, %l0_rtag;\n"
                       << "  cvt.u32.u64 %w0, %va;\n"
                       << "  selp.u64 %delta, %l0_rdelta, %ram_bias, %p0;\n"
                       << "  sub.u64 %t1, %va, " << PHYS_RAM_BASE << "; add.u64 %t2, %t1, " << span << ";\n"
                       << "  setp.le.and.u64 %p1, %t2, %rsz, %p_bare; setp.ge.and.u64 %p1, %va, " << PHYS_RAM_BASE << ", %p1;\n"
                       << "  or.pred %p0, %p0, %p1;\n"
                       << "  @!%p0 shr.u32 %w1, %w0, 12; @!%p0 shr.u32 %w2, %w1, 11; @!%p0 xor.b32 %w1, %w1, %w2; @!%p0 and.b32 %w1, %w1, %tlb_mask;\n"
                       << "  @!%p0 shl.b32 %soff, %w1, 4; @!%p0 add.u32 %soff, %tlb_sbase, %soff;\n"
                       << "  @!%p0 ld.shared.v2.u64 {%tag, %delta}, [%soff];\n"
                       << "  @!%p0 or.b64 %vpg_ctx, %vpg, %tlb_ctx;\n"
                       << "  @!%p0 and.b64 %chk64, %tag, 18446744073709551612;\n"
                       << "  @!%p0 setp.eq.u64 %p0, %chk64, %vpg_ctx;\n"
                       << "  setp.eq.u32 %p2, 0, 0;\n";
                    if (span > align) ss << "  @!%p1 and.b32 %w1, %w0, 4095; @!%p1 setp.le.and.u32 %p2, %w1, " << (4096 - span) << ", %p2;\n";
                    if (align > 1) ss << "  and.b32 %w1, %w0, " << (align - 1) << "; setp.eq.and.u32 %p2, %w1, 0, %p2;\n";
                    ss << "  and.pred %p0, %p0, %p2;\n";
                    if (insn_off > 0)     ss << "  @!%p0 add.u64 %pc, %pc, " << insn_off << ";\n";
                    if (insns_before > 0) ss << "  @!%p0 add.u32 %w_insns, %w_insns, " << insns_before << ";\n";
                    ss << "  @!%p0 mov.u32 %w_rjt, " << (insn_off == 0 ? 1u : 0u) << ";\n"
                       << "  @!%p2 bra " << bail_lbl << ";\n"
                       << "  @!%p0 bra " << zb_tgt << ";\n"
                       << "  add.u64 " << out_ptr_reg << ", %va, %delta;\n";
                } else {
                    ss << "  setp.eq.u64 %p0, %vpg, %l0_wtag;\n"
                       << "  mov.u64 %delta, %l0_wdelta;\n"
                       << "  cvt.u32.u64 %w0, %va;\n"
                       << "  @!%p0 shr.u32 %w1, %w0, 12; @!%p0 shr.u32 %w2, %w1, 11; @!%p0 xor.b32 %w1, %w1, %w2; @!%p0 and.b32 %w1, %w1, %tlb_mask;\n"
                       << "  @!%p0 shl.b32 %soff, %w1, 4; @!%p0 add.u32 %soff, %tlb_sbase, %soff;\n"
                       << "  @!%p0 ld.shared.v2.u64 {%tag, %delta}, [%soff];\n"
                       << "  @!%p0 or.b64 %vpg_ctx, %vpg, %tlb_ctx;\n"
                       << "  @!%p0 and.b64 %chk64, %tag, 18446744073709551549;\n"
                       << "  @!%p0 setp.eq.u64 %p0, %chk64, %vpg_ctx;\n"
                       << "  setp.eq.u32 %p2, 0, 0;\n";
                    if (align > 1) ss << "  and.b32 %w1, %w0, " << (align - 1) << "; setp.eq.and.u32 %p2, %w1, 0, %p2;\n";
                    if (span > align) ss << "  and.b32 %w1, %w0, 4095; setp.le.and.u32 %p2, %w1, " << (4096 - span) << ", %p2;\n";
                    ss << "  and.pred %p0, %p0, %p2;\n";
                    if (insn_off > 0)     ss << "  @!%p0 add.u64 %pc, %pc, " << insn_off << ";\n";
                    if (insns_before > 0) ss << "  @!%p0 add.u32 %w_insns, %w_insns, " << insns_before << ";\n";
                    ss << "  @!%p0 mov.u32 %w_rjt, " << (insn_off == 0 ? 1u : 0u) << ";\n"
                       << "  @!%p2 bra " << bail_lbl << ";\n"
                       << "  @!%p0 bra " << zb_tgt << ";\n"
                       << "  add.u64 " << out_ptr_reg << ", %va, %delta;\n";
                }
                return;
            }

            // =================================================================
            // COMPACT INLINE_BRX_WALK PATH (<=96 memgrps: mmu_sv39, fp_bvh, syscall_trap!)
            // Direct Predicated (L0/Bare -> SMEM-2048 LDS.128) in HOT PATH!
            // -> ZERO taken branch on SMEM-2048 hits in Sv39 (doubles bench_mmu_sv39 MIPS!)
            // -> Inline L_tlb_walk ONLY on true SMEM miss (0.03% of hops)!
            // =================================================================
            std::string lgo   = lbl("tgo", tag_idx);
            std::string lwalk = lbl("twk", tag_idx);
            uint32_t wret_id  = next_wret_id++;

            ss << "  cvt.u32.u64 %w0, %va;\n";
            if (is_sp_grp) {
                ss << "  setp.eq.u64 %p0, %vpg, %sp_vpg; mov.u64 %delta, %sp_delta;\n";
            } else if (!is_write) {
                ss << "  setp.eq.u64 %p0, %vpg, %l0_rtag;\n"
                   << "  selp.u64 %delta, %l0_rdelta, %ram_bias, %p0;\n"
                   << "  sub.u64 %t1, %va, " << PHYS_RAM_BASE << "; add.u64 %t2, %t1, " << span << ";\n"
                   << "  setp.le.and.u64 %p1, %t2, %rsz, %p_bare; setp.ge.and.u64 %p1, %va, " << PHYS_RAM_BASE << ", %p1;\n"
                   << "  or.pred %p0, %p0, %p1;\n";
            } else {
                ss << "  setp.eq.u64 %p0, %vpg, %l0_wtag; mov.u64 %delta, %l0_wdelta;\n";
            }
            // Predicated SMEM-2048 LDS.128 right in the straight-line hot path!
            // On Sv39 pointer-chase (bench_mmu_sv39): ZERO taken branches on SMEM hit!!
            ss << "  @!%p0 shr.u32 %w1, %w0, 12; @!%p0 shr.u32 %w2, %w1, 11; @!%p0 xor.b32 %w1, %w1, %w2; @!%p0 and.b32 %w1, %w1, %tlb_mask;\n"
               << "  @!%p0 shl.b32 %soff, %w1, 4; @!%p0 add.u32 %soff, %tlb_sbase, %soff;\n"
               << "  @!%p0 ld.shared.v2.u64 {%tag, %delta}, [%soff];\n"
               << "  @!%p0 or.b64 %vpg_ctx, %vpg, %tlb_ctx;\n"
               << "  @!%p0 and.b64 %chk64, %tag, " << (is_write ? "18446744073709551549" : "18446744073709551612") << ";\n"
               << "  @!%p0 setp.eq.u64 %p0, %chk64, %vpg_ctx;\n";
            if (align > 1) ss << "  and.b32 %w1, %w0, " << (align - 1) << "; setp.eq.and.u32 %p0, %w1, 0, %p0;\n";
            if (span > align) {
                if (!is_write && !is_sp_grp) ss << "  @!%p1 and.b32 %w1, %w0, 4095; @!%p1 setp.le.and.u32 %p0, %w1, " << (4096 - span) << ", %p0;\n";
                else                         ss << "  and.b32 %w1, %w0, 4095; setp.le.and.u32 %p0, %w1, " << (4096 - span) << ", %p0;\n";
            }
            ss << "  @!%p0 bra " << lwalk << ";\n"
               << "  add.u64 " << out_ptr_reg << ", %va, %delta;\n"
               << lgo << ":\n";

            // Cold walker stub (ONLY 1 cold block, ZERO lbail label!)
            cold_mem_ss << lwalk << ":\n";
            if (align > 1) {
                cold_mem_ss << "  cvt.u32.u64 %w0, %va; and.b32 %w1, %w0, " << (align - 1) << "; setp.ne.u32 %p0, %w1, 0;\n";
                if (insn_off > 0)     cold_mem_ss << "  @%p0 add.u64 %pc, %pc, " << insn_off << ";\n";
                if (insns_before > 0) cold_mem_ss << "  @%p0 add.u32 %w_insns, %w_insns, " << insns_before << ";\n";
                cold_mem_ss << "  @%p0 bra " << bail_lbl << ";\n";
            }
            if (span > align) {
                cold_mem_ss << "  cvt.u32.u64 %w0, %va; and.b32 %w1, %w0, 4095; setp.gt.u32 %p0, %w1, " << (4096 - span) << ";\n";
                if (insn_off > 0)     cold_mem_ss << "  @%p0 add.u64 %pc, %pc, " << insn_off << ";\n";
                if (insns_before > 0) cold_mem_ss << "  @%p0 add.u32 %w_insns, %w_insns, " << insns_before << ";\n";
                cold_mem_ss << "  @%p0 bra " << bail_lbl << ";\n";
            }
            cold_mem_ss << "  mov.u32 %w_acc, " << (is_write ? 2 : 1) << ";\n"
                        << "  mov.u32 %w_ret, " << wret_id << ";\n"
                        << "  bra L_tlb_walk;\n"
                        << "L_wret_" << wret_id << ":\n"
                        << "  setp.eq.u64 %p0, %w_tag, 2048;\n";
            if (insn_off > 0)     cold_mem_ss << "  @%p0 add.u64 %pc, %pc, " << insn_off << ";\n";
            if (insns_before > 0) cold_mem_ss << "  @%p0 add.u32 %w_insns, %w_insns, " << insns_before << ";\n";
            cold_mem_ss << "  @%p0 bra " << bail_lbl << ";\n";
            if (is_sp_grp) {
                cold_mem_ss << "  and.b64 %t0, %w_tag, 1; setp.eq.u64 %p0, %t0, 0; @%p0 mov.u64 %sp_vpg, %vpg; @%p0 mov.u64 %sp_delta, %w_delta;\n";
            } else if (!is_write) {
                cold_mem_ss << "  mov.u64 %l0_rtag, %vpg; mov.u64 %l0_rdelta, %w_delta;\n";
            } else {
                cold_mem_ss << "  and.b64 %t0, %w_tag, 1; setp.eq.u64 %p0, %t0, 0; @%p0 mov.u64 %l0_wtag, %vpg; @%p0 mov.u64 %l0_wdelta, %w_delta;\n";
            }
            cold_mem_ss << "  add.u64 " << out_ptr_reg << ", %va, %w_delta; bra " << lgo << ";\n";
        };

        // Track emitted groups in this block
        std::vector<bool> grp_emitted(groups.size(), false);
        apex::narrow::BlockNarrowTracker nw; // Intra-block narrow 32-bit shadow promoter
        const apex::warp_dtlb::BbPrefetchHint bb_pf = enable_runahead
            ? apex::warp_dtlb::analyze_bb_pointer_chase(bb, bb.has_back_loop || (bid < is_loop_hdr.size() && is_loop_hdr[bid] != 0))
            : apex::warp_dtlb::BbPrefetchHint{};

        // RVWMO Intra-Block Store-to-Load Forwarding (STLF)
        struct StlfSlot { bool valid = false; uint32_t base = 0; int64_t off = 0; uint32_t sz = 0; uint32_t val_reg = 0; };
        StlfSlot stlf[2];
        auto stlf_clear = [&]() { stlf[0].valid = false; stlf[1].valid = false; };
        auto stlf_kill  = [&](uint32_t r) {
            if (!r) return;
            for (int k = 0; k < 2; ++k)
                if (stlf[k].valid && (stlf[k].base == r || stlf[k].val_reg == r)) stlf[k].valid = false;
        };

        auto ensure_mem_ptr = [&](size_t i, uint32_t off, int64_t imm, std::string& addr_expr) {
            int gid = i2g[i];
            const auto& g = groups[gid];
            const char* base_reg = g.is_sp ? "%sp_host" : "%grp_host";
            if (!grp_emitted[gid]) {
                nw.flush_all(ss); // Materialize deferred shadows before potentially-faulting translation!
                emit_group_translate((uint32_t)i, off, (uint32_t)i, g.rs1, g.min_off,
                                     g.max_end - g.min_off, g.max_align, g.has_write, g.is_sp, base_reg);
                grp_emitted[gid] = true;
            }
            int64_t delta_off = imm - g.min_off;
            if (delta_off == 0) addr_expr = std::string("[") + base_reg + "]";
            else                addr_expr = std::string("[") + base_reg + " + " + std::to_string(delta_off) + "]";
        };

        bool emitted_term = false;
        for (size_t i = 0; i < bb.insns.size(); ++i) {
            uint32_t off  = bb.insns[i].off;
            uint32_t ilen = bb.insns[i].ilen;
            uint32_t insn = bb.insns[i].insn;
            uint32_t op   = insn & 0x7Fu;
            uint32_t rd   = (insn >> 7) & 31u;
            uint32_t f3   = (insn >> 12) & 7u;
            uint32_t rs1  = (insn >> 15) & 31u;
            uint32_t rs2  = (insn >> 20) & 31u;
            uint32_t rs3  = (insn >> 27) & 31u;
            uint32_t f7   = (insn >> 25) & 0x7Fu;

            switch (op) {
                case 0x37: // LUI
                    if (rd) { stlf_kill(rd); nw.emit_lui(ss, rd, rv_imm_u(insn)); }
                    break;
                case 0x17: // AUIPC
                    if (rd) { stlf_kill(rd); ss << "  add.u64 " << rname(rd) << ", %pc, " << (uint64_t)((int64_t)off + rv_imm_u(insn)) << ";\n"; nw.kill(rd); }
                    break;
                case 0x0F: // FENCE
                    stlf_clear();
                    nw.flush_all(ss);
                    ss << "  membar.gl;\n";
                    if (f3 == 1) {
                        ss << "  atom.global.add.u32 %w0, [%vm + " << offsetof(VmState, uop_epoch) << "], 1;\n";
                    }
                    break;
                case 0x2F: { // RV64A Atomics
                    stlf_clear();
                    nw.flush_all(ss);
                    uint32_t sz = (f3 == 2) ? 4u : 8u;
                    uint32_t f5 = f7 >> 2;
                    emit_group_translate((uint32_t)i, off, (uint32_t)i, rs1, 0, sz, sz, (f5 != 0x02), false, "%gptr");
                    if (f5 == 0x02) {
                        ss << "  membar.gl;\n";
                        if (sz == 4) {
                            ss << "  ld.volatile.global.u32 %w0, [%gptr]; cvt.u64.u32 %t0, %w0;\n";
                            if (rd) ss << "  cvt.s64.s32 " << rname(rd) << ", %w0;\n";
                        } else {
                            ss << "  ld.volatile.global.u64 %t0, [%gptr];\n";
                            if (rd) ss << "  mov.u64 " << rname(rd) << ", %t0;\n";
                        }
                        ss << "  sub.u64 %t1, %gptr, %ram; add.u64 %t1, %t1, " << PHYS_RAM_BASE << ";\n"
                           << "  st.global.u64 [%cpu + " << offsetof(CpuState, lr_addr) << "], %t1;\n"
                           << "  st.global.u64 [%cpu + " << offsetof(CpuState, lr_val)  << "], %t0;\n"
                           << "  st.global.u32 [%cpu + " << offsetof(CpuState, lr_size) << "], " << sz << ";\n";
                    } else if (f5 == 0x03) {
                        std::string lfail = lbl("scfail", (uint32_t)i);
                        std::string ldone = lbl("scdone", (uint32_t)i);
                        ss << "  ld.global.u32 %w0, [%cpu + " << offsetof(CpuState, lr_size) << "];\n"
                           << "  st.global.u32 [%cpu + " << offsetof(CpuState, lr_size) << "], 0;\n"
                           << "  setp.ne.u32 %p0, %w0, " << sz << "; @%p0 bra " << lfail << ";\n"
                           << "  sub.u64 %t1, %gptr, %ram; add.u64 %t1, %t1, " << PHYS_RAM_BASE << ";\n"
                           << "  ld.global.u64 %t2, [%cpu + " << offsetof(CpuState, lr_addr) << "];\n"
                           << "  setp.ne.u64 %p0, %t1, %t2; @%p0 bra " << lfail << ";\n"
                           << "  ld.global.u64 %t0, [%cpu + " << offsetof(CpuState, lr_val) << "];\n";
                        if (sz == 4) {
                            ss << "  cvt.u32.u64 %w0, %t0; cvt.u32.u64 %w1, " << rname(rs2) << ";\n"
                               << "  atom.global.cas.b32 %w2, [%gptr], %w0, %w1; membar.gl;\n"
                               << "  setp.ne.u32 %p0, %w2, %w0; @%p0 bra " << lfail << ";\n";
                        } else {
                            ss << "  atom.global.cas.b64 %t1, [%gptr], %t0, " << rname(rs2) << "; membar.gl;\n"
                               << "  setp.ne.u64 %p0, %t1, %t0; @%p0 bra " << lfail << ";\n";
                        }
                        if (rd) ss << "  mov.u64 " << rname(rd) << ", 0;\n";
                        ss << "  bra " << ldone << ";\n" << lfail << ":\n";
                        if (rd) ss << "  mov.u64 " << rname(rd) << ", 1;\n";
                        ss << ldone << ":\n";
                    } else {
                        const char* aop = (f5 == 0x00) ? "add" : (f5 == 0x01) ? "exch" :
                                          (f5 == 0x04) ? "xor" : (f5 == 0x08) ? "or" :
                                          (f5 == 0x0C) ? "and" : (f5 == 0x10 || f5 == 0x18) ? "min" : "max";
                        const char* typ32 = (f5 == 0x00 || f5 == 0x18 || f5 == 0x1C) ? "u32" :
                                            (f5 == 0x10 || f5 == 0x14) ? "s32" : "b32";
                        const char* typ64 = (f5 == 0x00 || f5 == 0x18 || f5 == 0x1C) ? "u64" :
                                            (f5 == 0x10 || f5 == 0x14) ? "s64" : "b64";
                        ss << "  membar.gl;\n";
                        if (sz == 4) {
                            ss << "  cvt.u32.u64 %w0, " << rname(rs2) << ";\n"
                               << "  atom.global." << aop << "." << typ32 << " %w1, [%gptr], %w0;\n";
                            if (rd) ss << "  cvt.s64.s32 " << rname(rd) << ", %w1;\n";
                        } else {
                            ss << "  atom.global." << aop << "." << typ64 << " %t0, [%gptr], " << rname(rs2) << ";\n";
                            if (rd) ss << "  mov.u64 " << rname(rd) << ", %t0;\n";
                        }
                        ss << "  membar.gl;\n";
                    }
                    if (rd) nw.kill(rd, (f5 == 0x03) ? apex::narrow::NK_BOTH32 : (sz == 4 ? apex::narrow::NK_SEXT32 : apex::narrow::NK_FULL64));
                    break;
                }
                case 0x13: { // OP-IMM
                    if (rd) { stlf_kill(rd); nw.emit_op_imm(ss, insn, rd, f3, rs1, rv_imm_i(insn)); }
                    break;
                }
                case 0x1B: { // OP-IMM-32
                    if (rd) { stlf_kill(rd); nw.emit_op_imm32(ss, rd, f3, rs1, rs2, f7, (int32_t)rv_imm_i(insn)); }
                    break;
                }
                case 0x33: { // OP
                    if (rd) { stlf_kill(rd); nw.emit_op_rr(ss, rd, f3, rs1, rs2, f7); }
                    break;
                }
                case 0x3B: { // OP-32
                    if (rd) { stlf_kill(rd); nw.emit_op_rr32(ss, rd, f3, rs1, rs2, f7); }
                    break;
                }
                case 0x03: { // LOAD
                    int64_t imm = rv_imm_i(insn);
                    int hit_k = -1;
                    if (cfg.use_stlf && f3 == 3 && !bb.has_back_loop) {
                        for (int k = 0; k < 2; ++k) {
                            if (stlf[k].valid && stlf[k].base == rs1 && stlf[k].off == imm && stlf[k].sz == 8) {
                                hit_k = k; break;
                            }
                        }
                    }
                    if (hit_k >= 0 && rd) {
                        uint32_t src_r = stlf[hit_k].val_reg;
                        nw.materialize(ss, src_r);
                        apex::narrow::NarrowKind sk = nw.kind_of(src_r);
                        stlf_kill(rd);
                        if (rd != src_r) { ss << "  mov.u64 " << rname(rd) << ", " << rname(src_r) << ";\n"; nw.kill(rd, sk); }
                    } else {
                        std::string addr;
                        ensure_mem_ptr(i, off, imm, addr);
                        const char* ld_mod = bb.is_spin_wait ? "ld.volatile.global." : "ld.global.";
                        if (rd) stlf_kill(rd);
                        nw.emit_load(ss, ld_mod, f3, rd, addr);
                        if (rd && bb_pf.after_insn_idx == (int)i) {
                            nw.materialize(ss, rd);
                            if (bb_pf.base_reg) nw.materialize(ss, bb_pf.base_reg);
                            apex::warp_dtlb::emit_bb_runahead_prefetch_ptx(ss, bb_pf, cfg.smp_coherent, true);
                        }
                    }
                    break;
                }
                case 0x23: { // STORE
                    int64_t imm = rv_imm_s(insn);
                    std::string addr;
                    ensure_mem_ptr(i, off, imm, addr);
                    nw.emit_store(ss, f3, rs2, addr);
                    if (cfg.use_stlf && f3 == 3 && !bb.has_back_loop) {
                        for (int k = 0; k < 2; ++k) {
                            if (stlf[k].valid && (stlf[k].base != rs1 || (stlf[k].off < imm + 8 && imm < stlf[k].off + 8)))
                                stlf[k].valid = false;
                        }
                        stlf[1] = stlf[0];
                        stlf[0] = {true, rs1, imm, 8, rs2};
                    } else {
                        stlf_clear();
                    }
                    break;
                }
                case 0x07: { // FLW / FLD + RVV Vector Loads
                    if (f3 != 2u && f3 != 3u) {
                        stlf_clear(); nw.flush_all(ss);
                        rvv::RvvJitDesc vd;
                        rvv::classify_rvv_jit(insn, vd);
                        uint32_t uid = rvv_uid++;
                        std::string rlbl = "L_rvv_ret_" + std::to_string(uid);
                        uint32_t ret_idx = (uint32_t)wt.memops.size() + (uint32_t)rvv_ret_labels.size();
                        if (vd.needs_warp) rvv_ret_labels.push_back(rlbl);
                        rvv::emit_rvv_insn_ptx(ss, cold_mem_ss, vd, uid, off, (uint32_t)i, false,
                                               ret_idx, 0, rlbl, next_wret_id, "L_tlb_walk", "L_wret_", bail_lbl);
                        break;
                    }
                    int64_t imm = rv_imm_i(insn);
                    std::string addr;
                    ensure_mem_ptr(i, off, imm, addr);
                    if (fp32_native) {
                        ss << "  ld.global.f32 " << fname(rd) << ", " << addr << ";\n";
                    } else {
                        if (f3 == 2) ss << "  ld.global.u32 %w0, " << addr << "; cvt.u64.u32 %t0, %w0; or.b64 " << fname(rd) << ", %t0, 18446744069414584320;\n";
                        else         ss << "  ld.global.u64 " << fname(rd) << ", " << addr << ";\n";
                    }
                    ss << "  mov.u32 %fp_dirty, 1;\n";
                    break;
                }
                case 0x27: { // FSW / FSD + RVV Vector Stores
                    stlf_clear();
                    if (f3 != 2u && f3 != 3u) {
                        nw.flush_all(ss);
                        rvv::RvvJitDesc vd;
                        rvv::classify_rvv_jit(insn, vd);
                        uint32_t uid = rvv_uid++;
                        std::string rlbl = "L_rvv_ret_" + std::to_string(uid);
                        uint32_t ret_idx = (uint32_t)wt.memops.size() + (uint32_t)rvv_ret_labels.size();
                        if (vd.needs_warp) rvv_ret_labels.push_back(rlbl);
                        rvv::emit_rvv_insn_ptx(ss, cold_mem_ss, vd, uid, off, (uint32_t)i, false,
                                               ret_idx, 0, rlbl, next_wret_id, "L_tlb_walk", "L_wret_", bail_lbl);
                        break;
                    }
                    int64_t imm = rv_imm_s(insn);
                    std::string addr;
                    ensure_mem_ptr(i, off, imm, addr);
                    if (fp32_native) {
                        if (f3 == 2) ss << "  st.global.f32 " << addr << ", " << fname(rs2) << ";\n";
                        else         ss << "  mov.b32 %w0, " << fname(rs2) << "; cvt.u64.u32 %t0, %w0; or.b64 %t0, %t0, 18446744069414584320; st.global.u64 " << addr << ", %t0;\n";
                    } else {
                        if (f3 == 2) ss << "  st.global.u32 " << addr << ", " << fname(rs2) << ";\n";
                        else         ss << "  st.global.u64 " << addr << ", " << fname(rs2) << ";\n";
                    }
                    break;
                }
                case 0x57: { // RVV 1.0 OP-V (inline vsetvli/vmv + 32-lane Ampere SIMT warp ops!)
                    stlf_clear(); nw.flush_all(ss);
                    rvv::RvvJitDesc vd;
                    rvv::classify_rvv_jit(insn, vd);
                    uint32_t uid = rvv_uid++;
                    std::string rlbl = "L_rvv_ret_" + std::to_string(uid);
                    uint32_t ret_idx = (uint32_t)wt.memops.size() + (uint32_t)rvv_ret_labels.size();
                    if (vd.needs_warp) rvv_ret_labels.push_back(rlbl);
                    rvv::emit_rvv_insn_ptx(ss, cold_mem_ss, vd, uid, off, (uint32_t)i, false,
                                           ret_idx, 0, rlbl, next_wret_id, "L_tlb_walk", "L_wret_", bail_lbl);
                    if (vd.vd != 0u && (vd.kind == rvv::RvvJitKind::VSETVLI || vd.kind == rvv::RvvJitKind::VSETIVLI || vd.kind == rvv::RvvJitKind::VMV_X_S)) {
                        nw.kill(vd.vd);
                    }
                    break;
                }
                case 0x43: case 0x47: case 0x4B: case 0x4F: {
                    uint32_t fmt = (insn >> 25) & 3u;
                    const char* rm = ptx_fp_rm(f3);
                    if (fp32_native) {
                        if (op == 0x43)      ss << "  fma." << rm << ".f32 " << fname(rd) << ", " << fname(rs1) << ", " << fname(rs2) << ", " << fname(rs3) << ";\n";
                        else if (op == 0x47) ss << "  neg.f32 %fs2, " << fname(rs3) << "; fma." << rm << ".f32 " << fname(rd) << ", " << fname(rs1) << ", " << fname(rs2) << ", %fs2;\n";
                        else if (op == 0x4B) ss << "  neg.f32 %fs0, " << fname(rs1) << "; fma." << rm << ".f32 " << fname(rd) << ", %fs0, " << fname(rs2) << ", " << fname(rs3) << ";\n";
                        else                 ss << "  neg.f32 %fs0, " << fname(rs1) << "; neg.f32 %fs2, " << fname(rs3) << "; fma." << rm << ".f32 " << fname(rd) << ", %fs0, " << fname(rs2) << ", %fs2;\n";
                    } else if (fmt == 0) {
                        ss << "  cvt.u32.u64 %w0, " << fname(rs1) << "; mov.b32 %fs0, %w0;\n"
                           << "  cvt.u32.u64 %w1, " << fname(rs2) << "; mov.b32 %fs1, %w1;\n"
                           << "  cvt.u32.u64 %w2, " << fname(rs3) << "; mov.b32 %fs2, %w2;\n";
                        if (op == 0x47) ss << "  neg.f32 %fs2, %fs2;\n";
                        else if (op == 0x4B) ss << "  neg.f32 %fs0, %fs0;\n";
                        else if (op == 0x4F) ss << "  neg.f32 %fs0, %fs0; neg.f32 %fs2, %fs2;\n";
                        ss << "  fma." << rm << ".f32 %fs0, %fs0, %fs1, %fs2; mov.b32 %w0, %fs0; cvt.u64.u32 %t0, %w0; or.b64 " << fname(rd) << ", %t0, 18446744069414584320;\n";
                    } else {
                        ss << "  mov.b64 %fd0, " << fname(rs1) << "; mov.b64 %fd1, " << fname(rs2) << "; mov.b64 %fd2, " << fname(rs3) << ";\n";
                        if (op == 0x47) ss << "  neg.f64 %fd2, %fd2;\n";
                        else if (op == 0x4B) ss << "  neg.f64 %fd0, %fd0;\n";
                        else if (op == 0x4F) ss << "  neg.f64 %fd0, %fd0; neg.f64 %fd2, %fd2;\n";
                        ss << "  fma." << rm << ".f64 %fd0, %fd0, %fd1, %fd2; mov.b64 " << fname(rd) << ", %fd0;\n";
                    }
                    ss << "  mov.u32 %fp_dirty, 1;\n";
                    break;
                }
                case 0x53: {
                    const char* rm  = ptx_fp_rm(f3);
                    const char* irm = ptx_f2i_rm(f3);
                    if (fp32_native) {
                        if (f7 == 0x00)      ss << "  add."  << rm << ".f32 " << fname(rd) << ", " << fname(rs1) << ", " << fname(rs2) << ";\n";
                        else if (f7 == 0x04) ss << "  sub."  << rm << ".f32 " << fname(rd) << ", " << fname(rs1) << ", " << fname(rs2) << ";\n";
                        else if (f7 == 0x08) ss << "  mul."  << rm << ".f32 " << fname(rd) << ", " << fname(rs1) << ", " << fname(rs2) << ";\n";
                        else if (f7 == 0x0C) ss << "  div."  << rm << ".f32 " << fname(rd) << ", " << fname(rs1) << ", " << fname(rs2) << ";\n";
                        else if (f7 == 0x2C) ss << "  sqrt." << rm << ".f32 " << fname(rd) << ", " << fname(rs1) << ";\n";
                        else if (f7 == 0x10) {
                            if (f3 == 0 && rs1 == rs2)      ss << "  mov.f32 " << fname(rd) << ", " << fname(rs1) << ";\n";
                            else if (f3 == 1 && rs1 == rs2) ss << "  neg.f32 " << fname(rd) << ", " << fname(rs1) << ";\n";
                            else if (f3 == 2 && rs1 == rs2) ss << "  abs.f32 " << fname(rd) << ", " << fname(rs1) << ";\n";
                            else {
                                ss << "  mov.b32 %w0, " << fname(rs1) << "; mov.b32 %w1, " << fname(rs2) << ";\n";
                                if (f3 == 0)      ss << "  and.b32 %w0, %w0, 2147483647; and.b32 %w1, %w1, 2147483648; or.b32 %w0, %w0, %w1;\n";
                                else if (f3 == 1) ss << "  and.b32 %w0, %w0, 2147483647; not.b32 %w1, %w1; and.b32 %w1, %w1, 2147483648; or.b32 %w0, %w0, %w1;\n";
                                else              ss << "  and.b32 %w1, %w1, 2147483648; xor.b32 %w0, %w0, %w1;\n";
                                ss << "  mov.b32 " << fname(rd) << ", %w0;\n";
                            }
                        } else if (f7 == 0x14) {
                            ss << "  " << (f3 == 0 ? "min" : "max") << ".NaN.f32 %fs2, " << fname(rs1) << ", " << fname(rs2) << ";\n"
                               << "  testp.notanumber.f32 %p0, " << fname(rs1) << "; testp.notanumber.f32 %p1, " << fname(rs2) << ";\n"
                               << "  selp.f32 %fs2, " << fname(rs2) << ", %fs2, %p0; selp.f32 %fs2, " << fname(rs1) << ", %fs2, %p1;\n"
                               << "  and.pred %p2, %p0, %p1; mov.b32 %w0, %fs2; selp.u32 %w0, 2143289344, %w0, %p2; mov.b32 " << fname(rd) << ", %w0;\n";
                        } else if (f7 == 0x50) {
                            if (rd) {
                                stlf_kill(rd);
                                const char* cmp = (f3 == 2) ? "eq" : ((f3 == 1) ? "lt" : "le");
                                int d_sl = nw.alloc_slot(ss, rd);
                                ss << "  setp." << cmp << ".f32 %p0, " << fname(rs1) << ", " << fname(rs2) << "; selp.u32 " << apex::narrow::BlockNarrowTracker::nw_name(d_sl) << ", 1, 0, %p0;\n";
                                nw.commit_slot(rd, d_sl, apex::narrow::NK_BOTH32);
                            }
                        } else if (f7 == 0x60) {
                            if (rd) {
                                stlf_kill(rd);
                                ss << "  testp.notanumber.f32 %p0, " << fname(rs1) << ";\n";
                                if (rs2 == 0) {
                                    int d_sl = nw.alloc_slot(ss, rd);
                                    ss << "  cvt." << irm << ".s32.f32 %w1, " << fname(rs1) << "; selp.u32 " << apex::narrow::BlockNarrowTracker::nw_name(d_sl) << ", 2147483647, %w1, %p0;\n";
                                    nw.commit_slot(rd, d_sl, apex::narrow::NK_SEXT32);
                                } else if (rs2 == 1) {
                                    int d_sl = nw.alloc_slot(ss, rd);
                                    ss << "  cvt." << irm << ".u32.f32 %w1, " << fname(rs1) << "; selp.u32 " << apex::narrow::BlockNarrowTracker::nw_name(d_sl) << ", 4294967295, %w1, %p0;\n";
                                    nw.commit_slot(rd, d_sl, apex::narrow::NK_SEXT32);
                                } else if (rs2 == 2) {
                                    ss << "  cvt." << irm << ".s64.f32 %t0, " << fname(rs1) << "; selp.u64 " << rname(rd) << ", 9223372036854775807, %t0, %p0;\n";
                                    nw.kill(rd);
                                } else {
                                    ss << "  cvt." << irm << ".u64.f32 %t0, " << fname(rs1) << "; selp.u64 " << rname(rd) << ", 18446744073709551615, %t0, %p0;\n";
                                    nw.kill(rd);
                                }
                            }
                        } else if (f7 == 0x68) {
                            if (rs2 == 0)      { std::string s1 = nw.get_src32_reg(ss, rs1, "%w0"); ss << "  cvt." << rm << ".f32.s32 " << fname(rd) << ", " << s1 << ";\n"; }
                            else if (rs2 == 1) { std::string s1 = nw.get_src32_reg(ss, rs1, "%w0"); ss << "  cvt." << rm << ".f32.u32 " << fname(rd) << ", " << s1 << ";\n"; }
                            else if (rs2 == 2) { nw.materialize(ss, rs1); ss << "  cvt." << rm << ".f32.s64 " << fname(rd) << ", " << rname(rs1) << ";\n"; }
                            else               { nw.materialize(ss, rs1); ss << "  cvt." << rm << ".f32.u64 " << fname(rd) << ", " << rname(rs1) << ";\n"; }
                        } else if (f7 == 0x70) {
                            if (rd) { stlf_kill(rd); int d_sl = nw.alloc_slot(ss, rd); ss << "  mov.b32 " << apex::narrow::BlockNarrowTracker::nw_name(d_sl) << ", " << fname(rs1) << ";\n"; nw.commit_slot(rd, d_sl, apex::narrow::NK_SEXT32); }
                        } else if (f7 == 0x78) {
                            std::string s1 = nw.get_src32_reg(ss, rs1, "%w0"); ss << "  mov.b32 " << fname(rd) << ", " << s1 << ";\n";
                        }
                    } else {
                        if (f7 == 0x00 || f7 == 0x04 || f7 == 0x08 || f7 == 0x0C || f7 == 0x2C) {
                            ss << "  cvt.u32.u64 %w0, " << fname(rs1) << "; mov.b32 %fs0, %w0;\n";
                            if (f7 != 0x2C) ss << "  cvt.u32.u64 %w1, " << fname(rs2) << "; mov.b32 %fs1, %w1;\n";
                            if (f7 == 0x00)      ss << "  add."  << rm << ".f32 %fs0, %fs0, %fs1;\n";
                            else if (f7 == 0x04) ss << "  sub."  << rm << ".f32 %fs0, %fs0, %fs1;\n";
                            else if (f7 == 0x08) ss << "  mul."  << rm << ".f32 %fs0, %fs0, %fs1;\n";
                            else if (f7 == 0x0C) ss << "  div."  << rm << ".f32 %fs0, %fs0, %fs1;\n";
                            else                 ss << "  sqrt." << rm << ".f32 %fs0, %fs0;\n";
                            ss << "  mov.b32 %w0, %fs0; cvt.u64.u32 %t0, %w0; or.b64 " << fname(rd) << ", %t0, 18446744069414584320;\n";
                        } else if (f7 == 0x01 || f7 == 0x05 || f7 == 0x09 || f7 == 0x0D || f7 == 0x2D) {
                            ss << "  mov.b64 %fd0, " << fname(rs1) << ";\n";
                            if (f7 != 0x2D) ss << "  mov.b64 %fd1, " << fname(rs2) << ";\n";
                            if (f7 == 0x01)      ss << "  add."  << rm << ".f64 %fd0, %fd0, %fd1;\n";
                            else if (f7 == 0x05) ss << "  sub."  << rm << ".f64 %fd0, %fd0, %fd1;\n";
                            else if (f7 == 0x09) ss << "  mul."  << rm << ".f64 %fd0, %fd0, %fd1;\n";
                            else if (f7 == 0x0D) ss << "  div."  << rm << ".f64 %fd0, %fd0, %fd1;\n";
                            else                 ss << "  sqrt." << rm << ".f64 %fd0, %fd0;\n";
                            ss << "  mov.b64 " << fname(rd) << ", %fd0;\n";
                        } else if (f7 == 0x10) {
                            ss << "  cvt.u32.u64 %w0, " << fname(rs1) << "; cvt.u32.u64 %w1, " << fname(rs2) << ";\n";
                            if (f3 == 0)      ss << "  and.b32 %w0, %w0, 2147483647; and.b32 %w1, %w1, 2147483648; or.b32 %w0, %w0, %w1;\n";
                            else if (f3 == 1) ss << "  and.b32 %w0, %w0, 2147483647; not.b32 %w1, %w1; and.b32 %w1, %w1, 2147483648; or.b32 %w0, %w0, %w1;\n";
                            else              ss << "  and.b32 %w1, %w1, 2147483648; xor.b32 %w0, %w0, %w1;\n";
                            ss << "  cvt.u64.u32 %t0, %w0; or.b64 " << fname(rd) << ", %t0, 18446744069414584320;\n";
                        } else if (f7 == 0x11) {
                            if (f3 == 0)      ss << "  and.b64 %t0, " << fname(rs1) << ", 9223372036854775807; and.b64 %t1, " << fname(rs2) << ", 9223372036854775808; or.b64 " << fname(rd) << ", %t0, %t1;\n";
                            else if (f3 == 1) ss << "  and.b64 %t0, " << fname(rs1) << ", 9223372036854775807; not.b64 %t1, " << fname(rs2) << "; and.b64 %t1, %t1, 9223372036854775808; or.b64 " << fname(rd) << ", %t0, %t1;\n";
                            else              ss << "  and.b64 %t1, " << fname(rs2) << ", 9223372036854775808; xor.b64 " << fname(rd) << ", " << fname(rs1) << ", %t1;\n";
                        } else if (f7 == 0x14) {
                            ss << "  cvt.u32.u64 %w0, " << fname(rs1) << "; mov.b32 %fs0, %w0; cvt.u32.u64 %w1, " << fname(rs2) << "; mov.b32 %fs1, %w1;\n"
                               << "  " << (f3 == 0 ? "min" : "max") << ".NaN.f32 %fs2, %fs0, %fs1;\n"
                               << "  testp.notanumber.f32 %p0, %fs0; testp.notanumber.f32 %p1, %fs1;\n"
                               << "  selp.f32 %fs2, %fs1, %fs2, %p0; selp.f32 %fs2, %fs0, %fs2, %p1;\n"
                               << "  and.pred %p2, %p0, %p1; mov.b32 %w0, %fs2; selp.u32 %w0, 2143289344, %w0, %p2;\n"
                               << "  cvt.u64.u32 %t0, %w0; or.b64 " << fname(rd) << ", %t0, 18446744069414584320;\n";
                        } else if (f7 == 0x15) {
                            ss << "  mov.b64 %fd0, " << fname(rs1) << "; mov.b64 %fd1, " << fname(rs2) << ";\n"
                               << "  " << (f3 == 0 ? "min" : "max") << ".NaN.f64 %fd2, %fd0, %fd1;\n"
                               << "  testp.notanumber.f64 %p0, %fd0; testp.notanumber.f64 %p1, %fd1;\n"
                               << "  selp.f64 %fd2, %fd1, %fd2, %p0; selp.f64 %fd2, %fd0, %fd2, %p1;\n"
                               << "  and.pred %p2, %p0, %p1; mov.b64 %t0, %fd2; selp.u64 " << fname(rd) << ", 9221120237041090560, %t0, %p2;\n";
                        } else if (f7 == 0x50) {
                            if (rd) {
                                stlf_kill(rd);
                                ss << "  cvt.u32.u64 %w0, " << fname(rs1) << "; mov.b32 %fs0, %w0; cvt.u32.u64 %w1, " << fname(rs2) << "; mov.b32 %fs1, %w1;\n";
                                const char* cmp = (f3 == 2) ? "eq" : ((f3 == 1) ? "lt" : "le");
                                int d_sl = nw.alloc_slot(ss, rd);
                                ss << "  setp." << cmp << ".f32 %p0, %fs0, %fs1; selp.u32 " << apex::narrow::BlockNarrowTracker::nw_name(d_sl) << ", 1, 0, %p0;\n";
                                nw.commit_slot(rd, d_sl, apex::narrow::NK_BOTH32);
                            }
                        } else if (f7 == 0x51) {
                            if (rd) {
                                stlf_kill(rd);
                                ss << "  mov.b64 %fd0, " << fname(rs1) << "; mov.b64 %fd1, " << fname(rs2) << ";\n";
                                const char* cmp = (f3 == 2) ? "eq" : ((f3 == 1) ? "lt" : "le");
                                int d_sl = nw.alloc_slot(ss, rd);
                                ss << "  setp." << cmp << ".f64 %p0, %fd0, %fd1; selp.u32 " << apex::narrow::BlockNarrowTracker::nw_name(d_sl) << ", 1, 0, %p0;\n";
                                nw.commit_slot(rd, d_sl, apex::narrow::NK_BOTH32);
                            }
                        } else if (f7 == 0x20) {
                            ss << "  mov.b64 %fd0, " << fname(rs1) << "; cvt." << rm << ".f32.f64 %fs0, %fd0; mov.b32 %w0, %fs0; cvt.u64.u32 %t0, %w0; or.b64 " << fname(rd) << ", %t0, 18446744069414584320;\n";
                        } else if (f7 == 0x21) {
                            ss << "  cvt.u32.u64 %w0, " << fname(rs1) << "; mov.b32 %fs0, %w0; cvt.f64.f32 %fd0, %fs0; mov.b64 " << fname(rd) << ", %fd0;\n";
                        } else if (f7 == 0x60) {
                            if (rd) {
                                stlf_kill(rd);
                                ss << "  cvt.u32.u64 %w0, " << fname(rs1) << "; mov.b32 %fs0, %w0; testp.notanumber.f32 %p0, %fs0;\n";
                                if (rs2 == 0)      { int d_sl = nw.alloc_slot(ss, rd); ss << "  cvt." << irm << ".s32.f32 %w1, %fs0; selp.u32 " << apex::narrow::BlockNarrowTracker::nw_name(d_sl) << ", 2147483647, %w1, %p0;\n"; nw.commit_slot(rd, d_sl, apex::narrow::NK_SEXT32); }
                                else if (rs2 == 1) { int d_sl = nw.alloc_slot(ss, rd); ss << "  cvt." << irm << ".u32.f32 %w1, %fs0; selp.u32 " << apex::narrow::BlockNarrowTracker::nw_name(d_sl) << ", 4294967295, %w1, %p0;\n"; nw.commit_slot(rd, d_sl, apex::narrow::NK_SEXT32); }
                                else if (rs2 == 2) { ss << "  cvt." << irm << ".s64.f32 %t0, %fs0; selp.u64 " << rname(rd) << ", 9223372036854775807, %t0, %p0;\n"; nw.kill(rd); }
                                else               { ss << "  cvt." << irm << ".u64.f32 %t0, %fs0; selp.u64 " << rname(rd) << ", 18446744073709551615, %t0, %p0;\n"; nw.kill(rd); }
                            }
                        } else if (f7 == 0x61) {
                            if (rd) {
                                stlf_kill(rd);
                                ss << "  mov.b64 %fd0, " << fname(rs1) << "; testp.notanumber.f64 %p0, %fd0;\n";
                                if (rs2 == 0)      { int d_sl = nw.alloc_slot(ss, rd); ss << "  cvt." << irm << ".s32.f64 %w1, %fd0; selp.u32 " << apex::narrow::BlockNarrowTracker::nw_name(d_sl) << ", 2147483647, %w1, %p0;\n"; nw.commit_slot(rd, d_sl, apex::narrow::NK_SEXT32); }
                                else if (rs2 == 1) { int d_sl = nw.alloc_slot(ss, rd); ss << "  cvt." << irm << ".u32.f64 %w1, %fd0; selp.u32 " << apex::narrow::BlockNarrowTracker::nw_name(d_sl) << ", 4294967295, %w1, %p0;\n"; nw.commit_slot(rd, d_sl, apex::narrow::NK_SEXT32); }
                                else if (rs2 == 2) { ss << "  cvt." << irm << ".s64.f64 %t0, %fd0; selp.u64 " << rname(rd) << ", 9223372036854775807, %t0, %p0;\n"; nw.kill(rd); }
                                else               { ss << "  cvt." << irm << ".u64.f64 %t0, %fd0; selp.u64 " << rname(rd) << ", 18446744073709551615, %t0, %p0;\n"; nw.kill(rd); }
                            }
                        } else if (f7 == 0x68) {
                            if (rs2 == 0)      { std::string s1 = nw.get_src32_reg(ss, rs1, "%w0"); ss << "  cvt." << rm << ".f32.s32 %fs0, " << s1 << ";\n"; }
                            else if (rs2 == 1) { std::string s1 = nw.get_src32_reg(ss, rs1, "%w0"); ss << "  cvt." << rm << ".f32.u32 %fs0, " << s1 << ";\n"; }
                            else if (rs2 == 2) { nw.materialize(ss, rs1); ss << "  cvt." << rm << ".f32.s64 %fs0, " << rname(rs1) << ";\n"; }
                            else               { nw.materialize(ss, rs1); ss << "  cvt." << rm << ".f32.u64 %fs0, " << rname(rs1) << ";\n"; }
                            ss << "  mov.b32 %w0, %fs0; cvt.u64.u32 %t0, %w0; or.b64 " << fname(rd) << ", %t0, 18446744069414584320;\n";
                        } else if (f7 == 0x69) {
                            if (rs2 == 0)      { std::string s1 = nw.get_src32_reg(ss, rs1, "%w0"); ss << "  cvt." << rm << ".f64.s32 %fd0, " << s1 << ";\n"; }
                            else if (rs2 == 1) { std::string s1 = nw.get_src32_reg(ss, rs1, "%w0"); ss << "  cvt." << rm << ".f64.u32 %fd0, " << s1 << ";\n"; }
                            else if (rs2 == 2) { nw.materialize(ss, rs1); ss << "  cvt." << rm << ".f64.s64 %fd0, " << rname(rs1) << ";\n"; }
                            else               { nw.materialize(ss, rs1); ss << "  cvt." << rm << ".f64.u64 %fd0, " << rname(rs1) << ";\n"; }
                            ss << "  mov.b64 " << fname(rd) << ", %fd0;\n";
                        } else if (f7 == 0x70) {
                            if (rd) { stlf_kill(rd); int d_sl = nw.alloc_slot(ss, rd); ss << "  cvt.u32.u64 " << apex::narrow::BlockNarrowTracker::nw_name(d_sl) << ", " << fname(rs1) << ";\n"; nw.commit_slot(rd, d_sl, apex::narrow::NK_SEXT32); }
                        } else if (f7 == 0x71) {
                            if (rd) { stlf_kill(rd); ss << "  mov.u64 " << rname(rd) << ", " << fname(rs1) << ";\n"; nw.kill(rd); }
                        } else if (f7 == 0x78) {
                            std::string s1 = nw.get_src32_reg(ss, rs1, "%w0"); ss << "  cvt.u64.u32 %t0, " << s1 << "; or.b64 " << fname(rd) << ", %t0, 18446744069414584320;\n";
                        } else if (f7 == 0x79) {
                            nw.materialize(ss, rs1); ss << "  mov.u64 " << fname(rd) << ", " << rname(rs1) << ";\n";
                        }
                    }
                    if (f7 != 0x50 && f7 != 0x51 && f7 != 0x60 && f7 != 0x61 && f7 != 0x70 && f7 != 0x71) {
                        ss << "  mov.u32 %fp_dirty, 1;\n";
                    }
                    break;
                }
                case 0x73: { // SYSTEM: ECALL, SRET, SFENCE.VMA, Fast S-CSRs (including SATP!)
                    stlf_clear();
                    nw.flush_all(ss);
                    if (insn == 0x00000073u) { // ECALL
                        std::string lbail = lbl("ecbail", (uint32_t)i);
                        ss << "  setp.ne.u32 %p0, %priv, 0; @%p0 bra " << lbail << ";\n"
                           << "  ld.global.u32 %w0, [%vm + " << offsetof(VmState, linux_sbi_mode) << "];\n"
                           << "  setp.eq.u32 %p0, %w0, 0; @%p0 bra " << lbail << ";\n"
                           << "  ld.global.u64 %t0, [%cpu + " << offsetof(CpuState, traps) << "]; add.u64 %t0, %t0, 1; st.global.u64 [%cpu + " << offsetof(CpuState, traps) << "], %t0;\n"
                           << "  st.global.u32 [%cpu + " << offsetof(CpuState, lr_size) << "], 0;\n"
                           << "  add.u64 %t1, %pc, " << off << ";\n"
                           << "  st.global.u64 [%cpu + " << offsetof(CpuState, sepc) << "], %t1;\n"
                           << "  st.global.u64 [%cpu + " << offsetof(CpuState, scause) << "], 8;\n"
                           << "  st.global.u64 [%cpu + " << offsetof(CpuState, stval) << "], 0;\n"
                           << "  and.b64 %t1, %sst, " << MSTATUS_SIE << "; shl.b64 %t1, %t1, 4;\n"
                           << "  and.b64 %sst, %sst, " << ~(MSTATUS_SIE | MSTATUS_SPIE | MSTATUS_SPP) << ";\n"
                           << "  or.b64 %sst, %sst, %t1;\n"
                           << "  st.global.u64 [%cpu + " << offsetof(CpuState, sstatus) << "], %sst;\n"
                           << "  mov.u32 %priv, 1; st.global.u32 [%cpu + " << offsetof(CpuState, priv) << "], 1;\n"
                           << "  and.b64 %tlb_ctx, %tlb_ctx, " << ~(3ULL << 2) << "; or.b64 %tlb_ctx, %tlb_ctx, 4;\n"
                           << "  mov.u64 %l0_rtag, 18446744073709551615; mov.u64 %l0_wtag, 18446744073709551615; mov.u64 %sp_vpg, 18446744073709551615;\n";
                        emit_spred_inval_ptx(ss, lbl("ecp", (uint32_t)i), cfg.use_ras, true, false);
                        ss << "  ld.global.u64 %t2, [%cpu + " << offsetof(CpuState, stvec) << "];\n"
                           << "  and.b64 %pc, %t2, 18446744073709551612;\n"
                           << "  add.u64 %tot_insns, %tot_insns, " << (i + 1) << ";\n"
                           << "  setp.le.u32 %p7, %rem, " << (i + 1) << "; @%p7 bra L_exit;\n"
                           << "  sub.u32 %rem, %rem, " << (i + 1) << ";\n"
                           << "  bra L_dispatch;\n";
                        cold_mem_ss << lbail << ":\n"
                                    << "  add.u64 %pc, %pc, " << off << ";\n"
                                    << "  add.u64 %tot_insns, %tot_insns, " << i << ";\n"
                                    << "  bra " << bail_lbl << ";\n";
                        emitted_term = true;
                    } else if (insn == 0x10200073u) { // SRET
                        std::string lbail = lbl("srbail", (uint32_t)i);
                        ss << "  setp.eq.u32 %p0, %priv, 0; @%p0 bra " << lbail << ";\n"
                           << "  and.b64 %t1, %sst, " << (1ULL << 22) << "; setp.ne.u64 %p0, %t1, 0; @%p0 bra " << lbail << ";\n"
                           << "  shr.u64 %t1, %sst, 8; and.b64 %t1, %t1, 1; cvt.u32.u64 %priv, %t1;\n"
                           << "  st.global.u32 [%cpu + " << offsetof(CpuState, priv) << "], %priv;\n"
                           << "  st.global.u32 [%cpu + " << offsetof(CpuState, lr_size) << "], 0;\n"
                           << "  and.b64 %t2, %sst, " << MSTATUS_SPIE << "; shr.u64 %t2, %t2, 4;\n"
                           << "  and.b64 %sst, %sst, " << ~(MSTATUS_SIE | MSTATUS_SPIE | MSTATUS_SPP) << ";\n"
                           << "  or.b64 %sst, %sst, %t2; or.b64 %sst, %sst, " << MSTATUS_SPIE << ";\n"
                           << "  st.global.u64 [%cpu + " << offsetof(CpuState, sstatus) << "], %sst;\n"
                           << "  shl.b64 %t1, %t1, 2; and.b64 %tlb_ctx, %tlb_ctx, " << ~(3ULL << 2) << "; or.b64 %tlb_ctx, %tlb_ctx, %t1;\n"
                           << "  mov.u64 %l0_rtag, 18446744073709551615; mov.u64 %l0_wtag, 18446744073709551615; mov.u64 %sp_vpg, 18446744073709551615;\n";
                        emit_spred_inval_ptx(ss, lbl("srp", (uint32_t)i), cfg.use_ras, true, false);
                        ss << "  ld.global.u64 %pc, [%cpu + " << offsetof(CpuState, sepc) << "];\n"
                           << "  add.u64 %tot_insns, %tot_insns, " << (i + 1) << ";\n"
                           << "  setp.le.u32 %p7, %rem, " << (i + 1) << "; @%p7 bra L_exit;\n"
                           << "  sub.u32 %rem, %rem, " << (i + 1) << ";\n"
                           << "  bra L_dispatch;\n";
                        cold_mem_ss << lbail << ":\n"
                                    << "  add.u64 %pc, %pc, " << off << ";\n"
                                    << "  add.u64 %tot_insns, %tot_insns, " << i << ";\n"
                                    << "  bra " << bail_lbl << ";\n";
                        emitted_term = true;
                    } else if (is_sfence_vma(insn)) {
                        std::string lbail = lbl("sfbail", (uint32_t)i);
                        std::string lclr  = lbl("sfclr",  (uint32_t)i);
                        ss << "  setp.eq.u32 %p0, %priv, 0; @%p0 bra " << lbail << ";\n"
                           << "  mov.u64 %l0_rtag, 18446744073709551615; mov.u64 %l0_wtag, 18446744073709551615; mov.u64 %sp_vpg, 18446744073709551615;\n";
                        emit_spred_inval_ptx(ss, lbl("sfp", (uint32_t)i), cfg.use_ras, true, false);
                        ss << "  atom.global.add.u32 %w0, [%vm + " << offsetof(VmState, tlb_epoch) << "], 1; add.u32 %tep, %w0, 1;\n";
                        emit_l2_tlb_inval_ptx(ss, lbl("sfinv", (uint32_t)i));
                        if (enable_wdtlb) apex::warp_dtlb::emit_wdtlb_flush_call(ss, next_wdt_fret);
                        ss << "  mov.u32 %ci, 0;\n"
                           << lclr << ":\n"
                           << "  add.u32 %soff, %tlb_sbase, %ci; st.shared.v2.u64 [%soff], {%inv_tag, %rz};\n"
                           << "  add.u32 %ci, %ci, 16; setp.lt.u32 %p0, %ci, %tlb_bytes; @%p0 bra " << lclr << ";\n"
                           << "  add.u64 %pc, %pc, " << (uint64_t)(off + ilen) << ";\n"
                           << "  add.u32 %w_insns, %w_insns, " << (i + 1) << ";\n"
                           << "  bra L_dispatch;\n";
                        cold_mem_ss << lbail << ":\n"
                                    << "  add.u64 %pc, %pc, " << off << ";\n"
                                    << "  add.u64 %tot_insns, %tot_insns, " << i << ";\n"
                                    << "  bra " << bail_lbl << ";\n";
                        emitted_term = true;
                    } else { // Fast S-CSR & Unprivileged Counters (rdcycle/rdtime/rdinstret)
                        uint32_t csr = (insn >> 20) & 0xFFFu;
                        bool is_imm  = (f3 >= 5);
                        uint32_t op2 = f3 & 3u;
                        bool do_write = (op2 == 1) || (rs1 != 0);
                        std::string lbail = lbl("csrbail", (uint32_t)i);
                        std::string lok   = lbl("csrok",   (uint32_t)i);
                        if (csr == 0xC00 || csr == 0xC01 || csr == 0xC02) {
                            // Read-only hardware counter (rdcycle/rdtime/rdinstret): allowed in S/M, or U if scounteren bit set!
                            if (do_write) {
                                ss << "  bra " << lbail << ";\n";
                            } else {
                                std::string lcnt_ok = lbl("cntok", (uint32_t)i);
                                ss << "  setp.ne.u32 %p0, %priv, 0; @%p0 bra " << lcnt_ok << ";\n"
                                   << "  ld.global.u64 %t1, [%cpu + " << offsetof(CpuState, scounteren) << "];\n"
                                   << "  and.b64 %t1, %t1, " << (1ULL << (csr - 0xC00)) << "; setp.eq.u64 %p0, %t1, 0; @%p0 bra " << lbail << ";\n"
                                   << lcnt_ok << ":\n";
                                if (csr == 0xC01) {
                                    ss << "  mov.u64 %t0, %globaltimer; ld.global.u64 %t1, [%vm + " << offsetof(VmState, boot_globaltimer_ns) << "];\n"
                                       << "  sub.u64 %t0, %t0, %t1; ld.global.u32 %w0, [%vm + " << offsetof(VmState, time_shift) << "]; shr.u64 %t0, %t0, %w0;\n"
                                       << "  ld.global.u64 %t1, [%vm + " << offsetof(VmState, time_warp_ticks) << "]; add.u64 %t0, %t0, %t1;\n";
                                } else {
                                    ss << "  ld.global.u64 %t0, [%cpu + " << offsetof(CpuState, instret) << "];\n"
                                       << "  cvt.u64.u32 %t1, %w_insns; add.u64 %t0, %t0, %tot_insns; add.u64 %t0, %t0, %t1; add.u64 %t0, %t0, " << i << ";\n";
                                }
                                if (rd) { stlf_kill(rd); ss << "  mov.u64 " << rname(rd) << ", %t0;\n"; nw.kill(rd); }
                            }
                            cold_mem_ss << lbail << ":\n"
                                        << "  add.u64 %pc, %pc, " << off << ";\n"
                                        << "  add.u64 %tot_insns, %tot_insns, " << i << ";\n"
                                        << "  bra L_exit;\n";
                            break;
                        }
                        if (csr == 0xC20 || csr == 0xC21 || csr == 0xC22) {
                            ss << "  and.b64 %t1, %sst, " << MSTATUS_VS_MASK << "; setp.eq.u64 %p0, %t1, 0; @%p0 bra " << lbail << ";\n";
                            if (csr == 0xC22)      ss << "  mov.u64 %t0, " << (uint64_t)RVV_VLENB << ";\n";
                            else if (csr == 0xC20) ss << "  ld.global.u64 %t0, [%cpu + " << offsetof(CpuState, vl) << "];\n";
                            else                   ss << "  ld.global.u64 %t0, [%cpu + " << offsetof(CpuState, vtype) << "];\n";
                            if (rd) { stlf_kill(rd); ss << "  mov.u64 " << rname(rd) << ", %t0;\n"; nw.kill(rd); }
                            cold_mem_ss << lbail << ":\n"
                                        << "  add.u64 %pc, %pc, " << off << ";\n"
                                        << "  add.u64 %tot_insns, %tot_insns, " << i << ";\n"
                                        << "  bra " << bail_lbl << ";\n";
                            break;
                        }
                        ss << "  setp.eq.u32 %p0, %priv, 0; @%p0 bra " << lbail << ";\n";
                        if (csr == 0x100) {
                            ss << "  and.b64 %t0, %sst, " << (SSTATUS_WRITE_MASK | MSTATUS_UXL_64) << ";\n"
                               << "  or.b64 %t0, %t0, " << MSTATUS_UXL_64 << ";\n"
                               << "  and.b64 %t1, %t0, " << MSTATUS_FS_MASK << "; setp.eq.u64 %p0, %t1, " << MSTATUS_FS_MASK << ";\n"
                               << "  and.b64 %t2, %t0, " << MSTATUS_VS_MASK << "; setp.eq.or.u64 %p0, %t2, " << MSTATUS_VS_MASK << ", %p0;\n"
                               << "  or.b64 %t2, %t0, " << MSTATUS_SD << "; selp.u64 %t0, %t2, %t0, %p0;\n";
                        } else if (csr == 0x180) {
                            ss << "  mov.u64 %t0, %satp;\n";
                        } else {
                            size_t csr_off =
                                (csr == 0x104) ? offsetof(CpuState, sie) :
                                (csr == 0x105) ? offsetof(CpuState, stvec) :
                                (csr == 0x140) ? offsetof(CpuState, sscratch) :
                                (csr == 0x141) ? offsetof(CpuState, sepc) :
                                (csr == 0x142) ? offsetof(CpuState, scause) :
                                (csr == 0x143) ? offsetof(CpuState, stval) :
                                                 offsetof(CpuState, stimecmp);
                            ss << "  ld.global.u64 %t0, [%cpu + " << csr_off << "];\n";
                            if (csr == 0x104) ss << "  and.b64 %t0, %t0, " << (IRQ_BIT_SEIP | IRQ_BIT_STIP | IRQ_BIT_SSIP) << ";\n";
                        }
                        if (do_write) {
                            if (is_imm) ss << "  mov.u64 %t1, " << (uint64_t)rs1 << ";\n";
                            else        ss << "  mov.u64 %t1, " << rname(rs1) << ";\n";
                            if (op2 == 1)      ss << "  mov.u64 %t2, %t1;\n";
                            else if (op2 == 2) ss << "  or.b64 %t2, %t0, %t1;\n";
                            else               ss << "  not.b64 %t1, %t1; and.b64 %t2, %t0, %t1;\n";

                            if (csr == 0x100) {
                                ss << "  and.b64 %t3, %sst, " << ~SSTATUS_WRITE_MASK << ";\n"
                                   << "  and.b64 %t2, %t2, " << SSTATUS_WRITE_MASK << ";\n"
                                   << "  or.b64 %sst, %t2, %t3; or.b64 %sst, %sst, " << MSTATUS_UXL_64 << ";\n"
                                   << "  and.b64 %t3, %sst, " << MSTATUS_FS_MASK << "; setp.eq.u64 %p0, %t3, " << MSTATUS_FS_MASK << ";\n"
                                   << "  and.b64 %t4, %sst, " << MSTATUS_VS_MASK << "; setp.eq.or.u64 %p0, %t4, " << MSTATUS_VS_MASK << ", %p0;\n"
                                   << "  or.b64 %t4, %sst, " << MSTATUS_SD << "; and.b64 %t5, %sst, " << ~MSTATUS_SD << ";\n"
                                   << "  selp.u64 %sst, %t4, %t5, %p0;\n"
                                   << "  st.global.u64 [%cpu + " << offsetof(CpuState, sstatus) << "], %sst;\n"
                                   << "  and.b64 %tlb_ctx, %tlb_ctx, " << ~((1ULL << 4) | (1ULL << 5)) << ";\n"
                                   << "  and.b64 %t3, %sst, " << MSTATUS_SUM << "; setp.ne.u64 %p0, %t3, 0; selp.u64 %t3, 16, 0, %p0; or.b64 %tlb_ctx, %tlb_ctx, %t3;\n"
                                   << "  and.b64 %t3, %sst, " << MSTATUS_MXR << "; setp.ne.u64 %p0, %t3, 0; selp.u64 %t3, 32, 0, %p0; or.b64 %tlb_ctx, %tlb_ctx, %t3;\n"
                                   << "  mov.u64 %l0_rtag, 18446744073709551615; mov.u64 %l0_wtag, 18446744073709551615; mov.u64 %sp_vpg, 18446744073709551615;\n";
                            } else if (csr == 0x180) {
                                std::string lclr = lbl("satpclr", (uint32_t)i);
                                ss << "  shr.u64 %t3, %t2, 60; cvt.u32.u64 %w0, %t3;\n"
                                   << "  setp.eq.u32 %p0, %w0, 0; setp.eq.or.u32 %p0, %w0, 8, %p0; setp.eq.or.u32 %p0, %w0, 9, %p0;\n"
                                   << "  @!%p0 bra " << lok << ";\n"
                                   << "  mov.u64 %satp, %t2; mov.u32 %w_mode, %w0;\n"
                                   << "  st.global.u64 [%cpu + " << offsetof(CpuState, satp) << "], %satp;\n"
                                   << "  and.b64 %satp_root, %satp, 17592186044415; shl.b64 %satp_root, %satp_root, 12;\n"
                                   << "  setp.eq.u32 %p_bare, %w_mode, 0; setp.eq.or.u32 %p_bare, %priv, " << PRIV_M << ", %p_bare;\n"
                                   << "  mov.u64 %l0_rtag, 18446744073709551615; mov.u64 %l0_wtag, 18446744073709551615; mov.u64 %sp_vpg, 18446744073709551615;\n";
                                emit_spred_inval_ptx(ss, lbl("satpp", (uint32_t)i), cfg.use_ras, true, false);
                                ss << "  atom.global.add.u32 %w0, [%vm + " << offsetof(VmState, tlb_epoch) << "], 1; add.u32 %tep, %w0, 1;\n";
                                if (rd) ss << "  mov.u64 %t6, %t0;\n";
                                emit_l2_tlb_inval_ptx(ss, lbl("satpinv", (uint32_t)i));
                                if (enable_wdtlb) apex::warp_dtlb::emit_wdtlb_flush_call(ss, next_wdt_fret);
                                if (rd) ss << "  mov.u64 %t0, %t6;\n";
                                ss << "  mov.u32 %ci, 0;\n"
                                   << lclr << ":\n"
                                   << "  add.u32 %soff, %tlb_sbase, %ci; st.shared.v2.u64 [%soff], {%inv_tag, %rz};\n"
                                   << "  add.u32 %ci, %ci, 16; setp.lt.u32 %p0, %ci, %tlb_bytes; @%p0 bra " << lclr << ";\n";
                            } else {
                                size_t csr_off =
                                    (csr == 0x104) ? offsetof(CpuState, sie) :
                                    (csr == 0x105) ? offsetof(CpuState, stvec) :
                                    (csr == 0x140) ? offsetof(CpuState, sscratch) :
                                    (csr == 0x141) ? offsetof(CpuState, sepc) :
                                    (csr == 0x142) ? offsetof(CpuState, scause) :
                                    (csr == 0x143) ? offsetof(CpuState, stval) :
                                                     offsetof(CpuState, stimecmp);
                                if (csr == 0x104) ss << "  and.b64 %t2, %t2, " << (IRQ_BIT_SEIP | IRQ_BIT_STIP | IRQ_BIT_SSIP) << ";\n";
                                else if (csr == 0x105) ss << "  and.b64 %t2, %t2, 18446744073709551613;\n";
                                else if (csr == 0x141) ss << "  and.b64 %t2, %t2, 18446744073709551614;\n";
                                ss << "  st.global.u64 [%cpu + " << csr_off << "], %t2;\n";
                            }
                        }
                        ss << lok << ":\n";
                        if (rd) { stlf_kill(rd); ss << "  mov.u64 " << rname(rd) << ", %t0;\n"; nw.kill(rd); }
                        if (do_write && (csr == 0x100 || csr == 0x104)) {
                            std::string lnoirq = lbl("csrn", (uint32_t)i);
                            ss << "  and.b64 %t3, %sst, " << MSTATUS_SIE << "; setp.eq.u64 %p0, %t3, 0; @%p0 bra " << lnoirq << ";\n"
                               << "  ld.global.u64 %t4, [%cpu + " << offsetof(CpuState, sie) << "]; setp.eq.u64 %p0, %t4, 0; @%p0 bra " << lnoirq << ";\n"
                               << "  ld.global.u32 %w0, [%cpu + " << offsetof(CpuState, pending_sip) << "]; cvt.u64.u32 %t5, %w0;\n"
                               << "  and.b64 %t5, %t5, %t4; setp.ne.u64 %p0, %t5, 0;\n"
                               << "  ld.global.u32 %w0, [%vm + " << offsetof(VmState, jit_irq_wake) << "]; setp.ne.or.u32 %p0, %w0, 0, %p0;\n"
                               << "  @%p0 add.u64 %pc, %pc, " << (off + ilen) << "; @%p0 add.u32 %w_insns, %w_insns, " << (i + 1) << "; @%p0 bra " << bail_lbl << ";\n"
                               << lnoirq << ":\n";
                        }
                        if (csr == 0x180) {
                            // MUST re-translate %pc via I-TLB after SATP write (e.g. Linux head.S relocate_enable_mmu)!
                            ss << "  add.u64 %pc, %pc, " << (uint64_t)(off + ilen) << ";\n"
                               << "  add.u32 %w_insns, %w_insns, " << (i + 1) << ";\n"
                               << "  bra L_dispatch;\n";
                            emitted_term = true;
                        }
                        cold_mem_ss << lbail << ":\n"
                                    << "  add.u64 %pc, %pc, " << off << ";\n"
                                    << "  add.u64 %tot_insns, %tot_insns, " << i << ";\n"
                                    << "  bra " << bail_lbl << ";\n";
                    }
                    break;
                }
                case 0x63: { // BRANCH + Sub-Warp Dual-Path / Multi-Arm Speculation!
                    if (enable_subwarp && i + 1 == bb.insns.size()) {
                        auto swit = sw_plan.hdr_bid_to_site.find(bid);
                        if (swit != sw_plan.hdr_bid_to_site.end()) {
                            nw.flush_all(ss);
                            const auto& sws = sw_plan.sites[swit->second];
                            apex::subwarp::emit_subwarp_site_call_ptx(
                                ss, sws, "L_blk_" + std::to_string(sws.join_bid),
                                "L_sw_simt_" + std::to_string(sws.site_id));
                        }
                    }
                    int64_t tgt_delta = (int64_t)off + rv_imm_b(insn);
                    uint64_t tgt_phys = (uint64_t)((int64_t)bb.start_pc + tgt_delta);
                    int64_t next_bid = (bi + 1 < reg.blocks.size()) ? (int64_t)reg.blocks[bi + 1].id : -1;
                    bool is_back = (tgt_delta <= (int64_t)off);
                    auto tit = reg.pc_to_bid.find(tgt_phys);
                    bool fast_fwd_taken = (!is_back && tit != reg.pc_to_bid.end() &&
                                           ((bb.start_pc & ~0xFFFULL) == (tgt_phys & ~0xFFFULL)));
                    ss << "  add.u32 %w_insns, %w_insns, " << (i + 1) << ";\n";
                    nw.emit_cmp_p0(ss, apex::narrow::rv_br_f3_to_cmp_op(f3), rs1, rs2);
                    nw.flush_all(ss);
                    // Diamond-Latch inline on Header's direct-to-Latch branch arm!
                    if (loop_plan.diamond_by_hdr.count(bid) &&
                        (tgt_phys == loop_plan.diamond_by_hdr.at(bid).latch_start || bb.end_pc == loop_plan.diamond_by_hdr.at(bid).latch_start)) {
                        const auto& dp = loop_plan.diamond_by_hdr.at(bid);
                        auto fit = reg.pc_to_bid.find(dp.latch_end);
                        bool fall_in = (fit != reg.pc_to_bid.end());
                        std::string fall_lbl = fall_in ? ("L_blk_" + std::to_string(fit->second)) : "L_dispatch";
                        bool fall_sp = fall_in && ((dp.hdr_start & ~0xFFFULL) == (dp.latch_end & ~0xFFFULL));
                        std::string hfast = "L_dl_fast_" + std::to_string(bid);
                        std::string lside = lbl("dlside", (uint32_t)i);
                        if (tgt_phys == dp.latch_start) {
                            ss << "  @!%p0 bra " << lside << ";\n";
                            apex::loop_opt::emit_diamond_inline_latch(ss, cold_mem_ss, dp, bb.start_pc, 0u, hfast, fall_lbl, fall_in, fall_sp, loop_env, lp_uid);
                            ss << lside << ":\n";
                            emit_static_jump(bb.end_pc, (int64_t)(off + ilen), (uint32_t)(i + 1), false, true, next_bid);
                        } else {
                            ss << "  @%p0 bra " << lside << ";\n";
                            apex::loop_opt::emit_diamond_inline_latch(ss, cold_mem_ss, dp, bb.start_pc, 0u, hfast, fall_lbl, fall_in, fall_sp, loop_env, lp_uid);
                            ss << lside << ":\n";
                            emit_static_jump(tgt_phys, tgt_delta, (uint32_t)(i + 1), is_back, true, next_bid);
                        }
                        emitted_term = true;
                        break;
                    }
                    if (fast_fwd_taken) {
                        ss << "  @%p0 add.u64 %pc, %pc, " << (uint64_t)tgt_delta << ";\n"
                           << "  @%p0 bra L_blk_" << tit->second << ";\n";
                        emit_static_jump(bb.end_pc, (int64_t)(off + ilen), (uint32_t)(i + 1), false, true, next_bid);
                    } else {
                        std::string lnt = lbl("bnt", (uint32_t)i);
                        ss << "  @!%p0 bra " << lnt << ";\n";
                        emit_static_jump(tgt_phys, tgt_delta, (uint32_t)(i + 1), is_back, true, -1);
                        ss << lnt << ":\n";
                        emit_static_jump(bb.end_pc, (int64_t)(off + ilen), (uint32_t)(i + 1), false, true, next_bid);
                    }
                    emitted_term = true;
                    break;
                }
                case 0x6F: { // JAL ( 16-entry Virtual-PC RAS push on rd=x1/x5! +)
                    nw.flush_all(ss);
                    int64_t tgt_delta = (int64_t)off + rv_imm_j(insn);
                    uint64_t tgt_phys = (uint64_t)((int64_t)bb.start_pc + tgt_delta);
                    if (rd) {
                        stlf_kill(rd);
                        ss << "  add.u64 " << rname(rd) << ", %pc, " << (uint64_t)(off + ilen) << ";\n";
                        if (cfg.use_ras && (rd == 1 || rd == 5)) {
                            auto rit = reg.pc_to_bid.find(bb.end_pc);
                            if (rit != reg.pc_to_bid.end() && reg.blocks[rit->second].jt_idx >= 0) {
                                uint32_t rjt = (uint32_t)reg.blocks[rit->second].jt_idx + 1u;
                                bool same_pg_ret = ((bb.start_pc & ~0xFFFULL) == (bb.end_pc & ~0xFFFULL));
                                if (same_pg_ret) {
                                    ss << "  setp.ne.and.u32 %p1, %ras_slot0, 0, %p_pred;\n"
                                       << "  @%p1 shl.b64 %t0, %ras_pc0, 16; @%p1 cvt.u64.u32 %t1, %ras_slot0; @%p1 or.b64 %t0, %t0, %t1;\n"
                                       << "  @%p1 shl.b32 %soff, %ras_sp, 3; @%p1 add.u32 %soff, %soff, %spred;\n"
                                       << "  @%p1 st.shared.u64 [%soff + " << PRED_RAS_OFF << "], %t0;\n"
                                       << "  @%p1 add.u32 %ras_sp, %ras_sp, 1; @%p1 and.b32 %ras_sp, %ras_sp, 15;\n"
                                       << "  @%p1 add.u32 %ras_cnt, %ras_cnt, 1; @%p1 min.u32 %ras_cnt, %ras_cnt, 16;\n"
                                       << "  mov.u64 %ras_pc0, " << rname(rd) << "; mov.u32 %ras_slot0, " << rjt << ";\n";
                                } else {
                                    ss << "  setp.ne.and.u32 %p1, %ras_slot0, 0, %p_pred; and.pred %p1, %p1, %p_bare;\n"
                                       << "  @%p1 shl.b64 %t0, %ras_pc0, 16; @%p1 cvt.u64.u32 %t1, %ras_slot0; @%p1 or.b64 %t0, %t0, %t1;\n"
                                       << "  @%p1 shl.b32 %soff, %ras_sp, 3; @%p1 add.u32 %soff, %soff, %spred;\n"
                                       << "  @%p1 st.shared.u64 [%soff + " << PRED_RAS_OFF << "], %t0;\n"
                                       << "  @%p1 add.u32 %ras_sp, %ras_sp, 1; @%p1 and.b32 %ras_sp, %ras_sp, 15;\n"
                                       << "  @%p1 add.u32 %ras_cnt, %ras_cnt, 1; @%p1 min.u32 %ras_cnt, %ras_cnt, 16;\n"
                                       << "  @%p_bare mov.u64 %ras_pc0, " << rname(rd) << "; @%p_bare mov.u32 %ras_slot0, " << rjt << ";\n";
                                }
                            }
                        }
                    }
                    int64_t next_bid = (bi + 1 < reg.blocks.size()) ? (int64_t)reg.blocks[bi + 1].id : -1;
                    emit_static_jump(tgt_phys, tgt_delta, (uint32_t)(i + 1), tgt_delta <= (int64_t)off, false, next_bid);
                    emitted_term = true;
                    break;
                }
                case 0x67: { // JALR ( 16-entry RAS + Hybrid Reg-PIC / 4-way SMEM PIC-4! +)
                    nw.flush_all(ss);
                    int64_t imm = rv_imm_i(insn);
                    if (imm == 0) ss << "  and.b64 %ret_pc, " << rname(rs1) << ", 18446744073709551614;\n";
                    else          ss << "  add.u64 %t0, " << rname(rs1) << ", " << (uint64_t)imm << "; and.b64 %ret_pc, %t0, 18446744073709551614;\n";
                    bool push_ras = false;
                    bool same_pg_ret = ((bb.start_pc & ~0xFFFULL) == (bb.end_pc & ~0xFFFULL));
                    uint32_t rjt = 0;
                    if (rd) {
                        stlf_kill(rd);
                        ss << "  add.u64 " << rname(rd) << ", %pc, " << (uint64_t)(off + ilen) << ";\n";
                        if (cfg.use_ras && (rd == 1 || rd == 5)) {
                            auto rit = reg.pc_to_bid.find(bb.end_pc);
                            if (rit != reg.pc_to_bid.end() && reg.blocks[rit->second].jt_idx >= 0) {
                                push_ras = true;
                                rjt = (uint32_t)reg.blocks[rit->second].jt_idx + 1u;
                            }
                        }
                    }
                    ss << "  mov.u64 %pc, %ret_pc;\n"
                       << "  add.u32 %w_insns, %w_insns, " << (i + 1) << ";\n";
                    if (push_ras) {
                        ss << "  mov.u64 %t7, " << rname(rd) << ";\n";
                        if (same_pg_ret) ss << "  mov.u32 %w_rjt, " << rjt << "; bra L_call_ras;\n";
                        else             ss << "  selp.u32 %w_rjt, " << rjt << ", 0, %p_bare; bra L_call_ras;\n";
                    } else if (cfg.use_ras && rd == 0 && (rs1 == 1 || rs1 == 5) && imm == 0) {
                        ss << "  bra L_ras_ret;\n";
                    } else {
                        ss << "  bra L_jalr_ind;\n";
                    }
                    emitted_term = true;
                    break;
                }
            }
            if (emitted_term) break;
        }

        if (!emitted_term) {
            nw.flush_all(ss);
            // Inline Latch on fallthrough from Diamond-Latch Header or Side-arm!
            bool inlined_dl = false;
            uint32_t hdr_b = UINT32_MAX;
            if (loop_plan.diamond_by_hdr.count(bid)) hdr_b = bid;
            else {
                auto sit = loop_plan.side_to_hdr.find(bid);
                if (sit != loop_plan.side_to_hdr.end()) hdr_b = sit->second;
            }
            if (hdr_b != UINT32_MAX && bb.end_pc == loop_plan.diamond_by_hdr.at(hdr_b).latch_start) {
                const auto& dp = loop_plan.diamond_by_hdr.at(hdr_b);
                auto fit = reg.pc_to_bid.find(dp.latch_end);
                bool fall_in = (fit != reg.pc_to_bid.end());
                std::string fall_lbl = fall_in ? ("L_blk_" + std::to_string(fit->second)) : "L_dispatch";
                bool fall_sp = fall_in && ((dp.hdr_start & ~0xFFFULL) == (dp.latch_end & ~0xFFFULL));
                std::string hfast = "L_dl_fast_" + std::to_string(hdr_b);
                inlined_dl = apex::loop_opt::emit_diamond_inline_latch(
                    ss, cold_mem_ss, dp, bb.start_pc, (uint32_t)bb.insns.size(), hfast, fall_lbl, fall_in, fall_sp, loop_env, lp_uid);
            }
            if (!inlined_dl) {
                int64_t next_bid = (bi + 1 < reg.blocks.size()) ? (int64_t)reg.blocks[bi + 1].id : -1;
                emit_static_jump(bb.end_pc, (int64_t)(bb.end_pc - bb.start_pc), (uint32_t)bb.insns.size(), false, false, next_bid);
            }
        }
        ss << "\n";
    }

    // 16-Entry Virtual-PC RAS + Hybrid Reg-PIC + 4-Way SMEM PIC-4/BTB!
    if (cfg.use_ras) {
        ss << "L_call_ras:\n"
           << "  setp.eq.u32 %p0, %w_rjt, 0; @%p0 bra L_call_ras_go;\n"
           << "  setp.ne.and.u32 %p1, %ras_slot0, 0, %p_pred;\n"
           << "  @%p1 shl.b64 %t0, %ras_pc0, 16; @%p1 cvt.u64.u32 %t1, %ras_slot0; @%p1 or.b64 %t0, %t0, %t1;\n"
           << "  @%p1 shl.b32 %soff, %ras_sp, 3; @%p1 add.u32 %soff, %soff, %spred;\n"
           << "  @%p1 st.shared.u64 [%soff + " << PRED_RAS_OFF << "], %t0;\n"
           << "  @%p1 add.u32 %ras_sp, %ras_sp, 1; @%p1 and.b32 %ras_sp, %ras_sp, 15;\n"
           << "  @%p1 add.u32 %ras_cnt, %ras_cnt, 1; @%p1 min.u32 %ras_cnt, %ras_cnt, 16;\n"
           << "  mov.u64 %ras_pc0, %t7; mov.u32 %ras_slot0, %w_rjt;\n"
           << "L_call_ras_go:\n"
           << "  setp.ge.u32 %p7, %w_insns, %rem; @%p7 bra L_exit;\n"
           << "  bra L_jalr_ind;\n"
           << "L_ras_ret:\n"
           << "  setp.ge.u32 %p7, %w_insns, %rem; @%p7 bra L_exit;\n"
           << "  add.u32 %chk, %chk, 1; and.b32 %w0, %chk, 4095; setp.eq.u32 %p0, %w0, 0; @%p0 bra L_dispatch;\n"
           << "  setp.eq.u32 %p0, %ras_slot0, 0; @%p0 bra L_dispatch;\n"
           << "  setp.ne.u64 %p0, %pc, %ras_pc0; @%p0 bra L_dispatch;\n"
           << "  sub.u32 %bid, %ras_slot0, 1;\n"
           << "  setp.ne.and.u32 %p1, %ras_cnt, 0, %p_pred;\n"
           << "  @!%p1 mov.u32 %ras_slot0, 0; @!%p1 bra L_jt_go;\n"
           << "  sub.u32 %ras_sp, %ras_sp, 1; and.b32 %ras_sp, %ras_sp, 15;\n"
           << "  sub.u32 %ras_cnt, %ras_cnt, 1;\n"
           << "  shl.b32 %soff, %ras_sp, 3; add.u32 %soff, %soff, %spred;\n"
           << "  ld.shared.u64 %t0, [%soff + " << PRED_RAS_OFF << "];\n"
           << "  shr.s64 %ras_pc0, %t0, 16; cvt.u32.u64 %ras_slot0, %t0; and.b32 %ras_slot0, %ras_slot0, 65535;\n"
           << "  bra L_jt_go;\n";
    }
    ss << "L_jalr_ind:\n"
       << "  setp.ge.u32 %p7, %w_insns, %rem; @%p7 bra L_exit;\n"
       << "  setp.eq.u64 %p0, %pc, %pic_va0; @!%p0 bra L_jalr_btb;\n"
       << "  add.u32 %chk, %chk, 1; and.b32 %w0, %chk, 4095; setp.eq.u32 %p0, %w0, 0; @%p0 bra L_dispatch;\n"
       << "  sub.u32 %bid, %pic_slot0, 1; bra L_jt_go;\n"
       << "L_jalr_btb:\n"
       << "  @%p_bare bra L_dispatch;\n"
       << "  @!%p_pred bra L_dispatch;\n"
       << "  cvt.u32.u64 %w0, %pc; shr.u32 %w1, %w0, 2; shr.u32 %w2, %w0, 10; xor.b32 %w1, %w1, %w2; and.b32 %w1, %w1, 7;\n"
       << "  shl.b32 %soff, %w1, 5; add.u32 %soff, %soff, %spred;\n"
       << "  ld.shared.v2.u64 {%t0, %t1}, [%soff + " << PRED_BTB_OFF << "];\n"
       << "  ld.shared.v2.u64 {%t2, %t3}, [%soff + " << (PRED_BTB_OFF + 16u) << "];\n"
       << "  shr.s64 %t4, %t0, 16; setp.eq.u64 %p0, %t4, %pc; @%p0 mov.u64 %t6, %t0; @%p0 bra L_btb_hit;\n"
       << "  shr.s64 %t4, %t1, 16; setp.eq.u64 %p0, %t4, %pc; @%p0 mov.u64 %t6, %t1; @%p0 bra L_btb_hit;\n"
       << "  shr.s64 %t4, %t2, 16; setp.eq.u64 %p0, %t4, %pc; @%p0 mov.u64 %t6, %t2; @%p0 bra L_btb_hit;\n"
       << "  shr.s64 %t4, %t3, 16; setp.ne.u64 %p0, %t4, %pc; @%p0 bra L_dispatch;\n"
       << "  mov.u64 %t6, %t3;\n"
       << "L_btb_hit:\n"
       << "  cvt.u32.u64 %w2, %t6; and.b32 %w2, %w2, 65535; setp.eq.u32 %p0, %w2, 0; @%p0 bra L_dispatch;\n"
       << "  mov.u64 %pic_va0, %pc; mov.u32 %pic_slot0, %w2;\n"
       << "  add.u32 %chk, %chk, 1; and.b32 %w0, %chk, 4095; setp.eq.u32 %p0, %w0, 0; @%p0 bra L_dispatch;\n"
       << "  sub.u32 %bid, %w2, 1; bra L_jt_go;\n\n";

    // Cold out-of-line memory miss & bail stubs
    ss << cold_mem_ss.str() << "\n";

    // Warp-Turbo Commit Blocks & 32-Wide Parked-Lane Vector Worker Engine
    if (enable_wt) {
        for (uint32_t k = 0; k < wt.memops.size(); ++k) {
            const auto& m = wt.memops[k];
            const auto& hbb = reg.blocks[m.hdr_bid];
            emit_wt_commit_block(ss, m, "L_wt_commit_" + std::to_string(k), false, "L_exit",
                [&](uint64_t tgt_phys, int64_t pc_delta, bool is_back) {
                    if (pc_delta != 0) ss << "  add.u64 %pc, %pc, " << (uint64_t)pc_delta << ";\n";
                    if (is_back) {
                        std::string lchk = "L_wt_bchk_" + std::to_string(k);
                        ss << "  add.u32 %chk, %chk, 1; and.b32 %w7, %chk, 255; setp.ne.u32 %p7, %w7, 0; @%p7 bra " << lchk << ";\n"
                           << "  ld.global.u32 %w7, [%vm + " << offsetof(VmState, stop_gpu) << "];\n"
                           << "  ld.global.u32 %w6, [%vm + " << offsetof(VmState, jit_irq_wake) << "]; or.b32 %w7, %w7, %w6;\n"
                           << "  setp.ne.u32 %p7, %w7, 0; @%p7 bra L_exit;\n"
                           << lchk << ":\n";
                    }
                    auto it = reg.pc_to_bid.find(tgt_phys);
                    if (it != reg.pc_to_bid.end()) {
                        bool same_page = ((hbb.start_pc & ~0xFFFULL) == (tgt_phys & ~0xFFFULL));
                        if (same_page) ss << "  bra L_blk_" << it->second << ";\n";
                        else           emit_sv39_xpage_chain_ptx(ss, tgt_phys, "L_blk_" + std::to_string(it->second), "L_dispatch");
                    } else {
                        ss << "  bra L_dispatch;\n";
                    }
                });
        }
    }

    // ========================================================================
    // Inline Zero-Call Sv39 / Sv48 / Bare + 256B Fine SMC Page-Table Walker!
    // ========================================================================
    if (!use_inline_brx_walk) {
        ss << "L_zb_fill_r:\n"
           << "  mov.u32 %w_acc, 1; mov.u32 %w_ret, " << zb_wret_id << "; bra L_tlb_walk;\n"
           << "L_zb_fill_w:\n"
           << "  mov.u32 %w_acc, 2; mov.u32 %w_ret, " << zb_wret_id << "; bra L_tlb_walk;\n"
           << "L_wret_" << zb_wret_id << ":\n"
           << "  setp.eq.u64 %p0, %w_tag, 2048; @%p0 bra " << bail_lbl << ";\n"
           << "  setp.eq.u32 %p0, %w_rjt, 0; @%p0 bra " << bail_lbl << ";\n"
           << "  setp.eq.u32 %p1, %w_acc, 2; and.b64 %t0, %w_tag, 1; setp.ne.and.u64 %p1, %t0, 0, %p1; @%p1 bra " << bail_lbl << ";\n"
           << "  setp.eq.u32 %p2, %w_acc, 1; @%p2 mov.u64 %l0_rtag, %vpg; @%p2 mov.u64 %l0_rdelta, %w_delta;\n"
           << "  setp.eq.u32 %p2, %w_acc, 2; @%p2 mov.u64 %l0_wtag, %vpg; @%p2 mov.u64 %l0_wdelta, %w_delta;\n"
           << "  bra L_dispatch;\n\n";
    }
    ss << "L_tlb_walk:\n";
    if (enable_skewed_smem) {
        apex::warp_dtlb::emit_skewed_victim_probe_ptx(ss, "L_wk_", "L_wk_ret", "L_wk_store", enable_wdtlb);
    }
    ss << "  @!%p_bare bra L_wk_paging;\n"
       << "  mov.u64 %w_pa, %va; mov.u64 %w_pte, 15;\n"
       << "  setp.lt.u64 %p0, %va, " << PHYS_RAM_BASE << "; @%p0 bra L_wk_chk_fb;\n"
       << "  sub.u64 %w_pa, %va, " << PHYS_RAM_BASE << ";\n"
       << "  setp.ge.u64 %p0, %w_pa, %rsz; @%p0 bra L_wk_fail;\n"
       << "  and.b64 %w_rpage, %w_pa, 18446744073709547520;\n"
       << "  bra L_wk_smc;\n"
       << "L_wk_paging:\n"
       << "  setp.eq.u32 %p0, %w_mode, 8; @%p0 bra L_wk_sv39;\n"
       << "  setp.eq.u32 %p0, %w_mode, 9; @%p0 bra L_wk_sv48;\n"
       << "  bra L_wk_fail;\n"
       << "L_wk_sv39:\n"
       << "  shl.b64 %t0, %va, 25; shr.s64 %t0, %t0, 25;\n"
       << "  setp.ne.u64 %p0, %t0, %va; @%p0 bra L_wk_fail;\n"
       << "  mov.u32 %w_lvl, 2; bra L_wk_init;\n"
       << "L_wk_sv48:\n"
       << "  shl.b64 %t0, %va, 16; shr.s64 %t0, %t0, 16;\n"
       << "  setp.ne.u64 %p0, %t0, %va; @%p0 bra L_wk_fail;\n"
       << "  mov.u32 %w_lvl, 3;\n"
       << "L_wk_init:\n"
       << "  mov.u64 %w_a, %satp_root;\n"
       << "L_wk_loop:\n"
       << "  mul.lo.u32 %w_sh, %w_lvl, 9; add.u32 %w_sh, %w_sh, 12;\n"
       << "  shr.u64 %t0, %va, %w_sh; and.b64 %t0, %t0, 511;\n"
       << "  shl.b64 %t0, %t0, 3; add.u64 %t1, %w_a, %t0;\n"
       << "  setp.lt.u64 %p0, %t1, " << PHYS_RAM_BASE << "; @%p0 bra L_wk_fail;\n"
       << "  sub.u64 %t2, %t1, " << PHYS_RAM_BASE << ";\n"
       << "  add.u64 %t3, %t2, 8; setp.gt.u64 %p0, %t3, %rsz; @%p0 bra L_wk_fail;\n"
       << "  add.u64 %t3, %ram, %t2;\n"
       << "  ld.global.u64 %w_pte, [%t3];\n"
       << "  and.b64 %t0, %w_pte, 1; setp.eq.u64 %p0, %t0, 0; @%p0 bra L_wk_fail;\n"
       << "  and.b64 %t0, %w_pte, 6; setp.eq.u64 %p0, %t0, 4; @%p0 bra L_wk_fail;\n"
       << "  and.b64 %t0, %w_pte, 10; setp.ne.u64 %p0, %t0, 0; @%p0 bra L_wk_leaf;\n"
       << "  setp.eq.u32 %p0, %w_lvl, 0; @%p0 bra L_wk_fail;\n"
       << "  and.b64 %t0, %w_pte, 208; setp.ne.u64 %p0, %t0, 0; @%p0 bra L_wk_fail;\n"
       << "  shr.u64 %w_a, %w_pte, 10; and.b64 %w_a, %w_a, 17592186044415; shl.b64 %w_a, %w_a, 12;\n"
       << "  sub.u32 %w_lvl, %w_lvl, 1; bra L_wk_loop;\n"
       << "L_wk_leaf:\n"
       << "  and.b64 %t0, %w_pte, 16; setp.ne.u64 %p1, %t0, 0;\n"
       << "  setp.eq.u32 %p0, %priv, 0; @!%p0 bra L_wk_chk_s;\n"
       << "  @!%p1 bra L_wk_fail; bra L_wk_chk_perm;\n"
       << "L_wk_chk_s:\n"
       << "  @!%p1 bra L_wk_chk_perm;\n"
       << "  setp.eq.u32 %p0, %w_acc, 0; @%p0 bra L_wk_fail;\n"
       << "  and.b64 %t0, %sst, " << MSTATUS_SUM << "; setp.eq.u64 %p0, %t0, 0; @%p0 bra L_wk_fail;\n"
       << "L_wk_chk_perm:\n"
       << "  setp.eq.u32 %p0, %w_acc, 0; @%p0 bra L_wk_p0;\n"
       << "  setp.eq.u32 %p0, %w_acc, 1; @%p0 bra L_wk_p1;\n"
       << "  and.b64 %t0, %w_pte, 4; setp.eq.u64 %p0, %t0, 0; @%p0 bra L_wk_fail; bra L_wk_chk_ad;\n"
       << "L_wk_p0:\n"
       << "  and.b64 %t0, %w_pte, 8; setp.eq.u64 %p0, %t0, 0; @%p0 bra L_wk_fail; bra L_wk_chk_ad;\n"
       << "L_wk_p1:\n"
       << "  and.b64 %t0, %w_pte, 2; setp.ne.u64 %p0, %t0, 0; @%p0 bra L_wk_chk_ad;\n"
       << "  and.b64 %t0, %sst, " << MSTATUS_MXR << "; setp.eq.u64 %p0, %t0, 0; @%p0 bra L_wk_fail;\n"
       << "  and.b64 %t0, %w_pte, 8; setp.eq.u64 %p0, %t0, 0; @%p0 bra L_wk_fail;\n"
       << "L_wk_chk_ad:\n"
       << "  and.b64 %t0, %w_pte, 64; setp.eq.u64 %p0, %t0, 0; @%p0 bra L_wk_fail;\n"
       << "  setp.ne.u32 %p0, %w_acc, 2; @%p0 bra L_wk_pa;\n"
       << "  and.b64 %t0, %w_pte, 128; setp.eq.u64 %p0, %t0, 0; @%p0 bra L_wk_fail;\n"
       << "L_wk_pa:\n"
       << "  shr.u64 %t0, %w_pte, 10; and.b64 %t0, %t0, 17592186044415;\n"
       << "  setp.eq.u32 %p0, %w_lvl, 0; @%p0 bra L_wk_l0;\n"
       << "  mul.lo.u32 %w0, %w_lvl, 9;\n"
       << "  mov.u64 %t1, 1; shl.b64 %t1, %t1, %w0; sub.u64 %t1, %t1, 1;\n"
       << "  and.b64 %t2, %t0, %t1; setp.ne.u64 %p0, %t2, 0; @%p0 bra L_wk_fail;\n"
       << "  shr.u64 %t2, %va, 12; and.b64 %t2, %t2, %t1; or.b64 %t0, %t0, %t2;\n"
       << "L_wk_l0:\n"
       << "  shl.b64 %w_pa, %t0, 12;\n"
       << "  setp.lt.u64 %p0, %w_pa, " << PHYS_RAM_BASE << "; @%p0 bra L_wk_chk_fb;\n"
       << "  sub.u64 %w_rpage, %w_pa, " << PHYS_RAM_BASE << ";\n"
       << "  add.u64 %t1, %w_rpage, 4096; setp.gt.u64 %p0, %t1, %rsz; @%p0 bra L_wk_fail;\n"
       << "  bra L_wk_smc;\n"
       // Direct-VRAM Framebuffer (SimpleDRM 0x5000_0000) native-bandwidth path!
       << "L_wk_chk_fb:\n"
       << "  setp.eq.u32 %p0, %w_acc, 0; @%p0 bra L_wk_fail;\n"
       << "  setp.lt.u64 %p0, %w_pa, " << PHYS_FB_BASE << "; @%p0 bra L_wk_fail;\n"
       << "  sub.u64 %t1, %w_pa, " << PHYS_FB_BASE << ";\n"
       << "  ld.global.u64 %t2, [%vm + " << offsetof(VmState, fb) << "];\n"
       << "  setp.eq.u64 %p0, %t2, 0; @%p0 bra L_wk_fail;\n"
       << "  ld.global.u32 %w0, [%vm + " << offsetof(VmState, fb_width) << "];\n"
       << "  ld.global.u32 %w1, [%vm + " << offsetof(VmState, fb_height) << "];\n"
       << "  mul.wide.u32 %t3, %w0, %w1; shl.b64 %t3, %t3, 2;\n"
       << "  add.u64 %t4, %t1, 4096; setp.gt.u64 %p0, %t4, %t3; @%p0 bra L_wk_fail;\n"
       << "  setp.eq.u32 %p0, %w_acc, 2; @%p0 st.global.u32 [%vm + " << offsetof(VmState, fb_dirty_gpu) << "], 1;\n"
       << "  and.b64 %t0, %va, 18446744073709547520; or.b64 %w_tag, %t0, %tlb_ctx;\n"
       << "  and.b64 %t3, %w_pte, 4; setp.ne.u64 %p2, %t3, 0;\n"
       << "  @!%p_bare and.b64 %t3, %w_pte, 128; @!%p_bare setp.ne.and.u64 %p2, %t3, 0, %p2;\n"
       << "  selp.u64 %t3, 0, 1, %p2; or.b64 %w_tag, %w_tag, %t3;\n"
       << "  or.b64 %w_tag, %w_tag, 2;\n"
       << "  add.u64 %w_delta, %t2, %t1; sub.u64 %w_delta, %w_delta, %t0;\n"
       << "  bra L_wk_store;\n"
       // 256-byte Fine SMC check: 16 bits per 4KB page!
       << "L_wk_smc:\n"
       << "  and.b64 %t0, %w_pte, 4; setp.ne.u64 %p2, %t0, 0;\n"
       << "  @!%p2 bra L_wk_build_tag;\n"
       << "  @!%p_bare and.b64 %t0, %w_pte, 128; @!%p_bare setp.ne.and.u64 %p2, %t0, 0, %p2;\n"
       << "  @!%p2 bra L_wk_build_tag;\n"
       << "  setp.eq.u64 %p0, %bmap, 0; @%p0 bra L_wk_build_tag;\n"
       << "  shr.u64 %t0, %w_rpage, 12; shr.u64 %t1, %t0, 1; shl.b64 %t1, %t1, 2; add.u64 %t1, %bmap, %t1;\n"
       << "  ld.global.u32 %w0, [%t1]; cvt.u32.u64 %w1, %t0; and.b32 %w1, %w1, 1; shl.b32 %w1, %w1, 4;\n"
       << "  shr.u32 %w0, %w0, %w1; and.b32 %w0, %w0, 65535;\n"
       << "  setp.eq.u32 %p0, %w0, 0; @%p0 bra L_wk_build_tag;\n"
       // Mixed 4KB page (has some JIT code): clear can_w (%p2=0) for 4KB TLB caching,
       // AND if this is a write (%w_acc==2), check exact 256B sub-page bit!
       << "  setp.ne.u32 %p2, %w0, %w0;\n"
       << "  setp.ne.u32 %p0, %w_acc, 2; @%p0 bra L_wk_build_tag;\n"
       << "  cvt.u32.u64 %w2, %va; shr.u32 %w2, %w2, 8; and.b32 %w2, %w2, 15;\n"
       << "  shr.u32 %w0, %w0, %w2; and.b32 %w0, %w0, 1; setp.ne.u32 %p0, %w0, 0; @%p0 bra L_wk_fail;\n"
       << "L_wk_build_tag:\n"
       << "  and.b64 %t0, %va, 18446744073709547520; or.b64 %w_tag, %t0, %tlb_ctx;\n"
       << "  selp.u64 %t1, 0, 1, %p2; or.b64 %w_tag, %w_tag, %t1;\n"
       << "  and.b64 %t1, %w_pte, 8; setp.ne.u64 %p3, %t1, 0; selp.u64 %t1, 0, 2, %p3; or.b64 %w_tag, %w_tag, %t1;\n"
       << "  and.b64 %t1, %w_pte, 2; setp.ne.u64 %p4, %t1, 0;\n"
       << "  and.b64 %t2, %sst, " << MSTATUS_MXR << "; setp.ne.and.u64 %p5, %t2, 0, %p3; or.pred %p4, %p4, %p5;\n"
       << "  selp.u64 %t1, 0, 64, %p4; or.b64 %w_tag, %w_tag, %t1;\n"
       << "  add.u64 %w_delta, %ram, %w_rpage; sub.u64 %w_delta, %w_delta, %t0;\n"
       << "L_wk_store:\n";
    if (enable_skewed_smem) {
        apex::warp_dtlb::emit_skewed_victim_store_ptx(ss, "L_wk_", enable_wdtlb);
    } else {
        ss << "  cvt.u32.u64 %w0, %va; shr.u32 %w0, %w0, 12; shr.u32 %w1, %w0, 11; xor.b32 %w0, %w0, %w1; and.b32 %w0, %w0, %tlb_mask;\n"
           << "  shl.b32 %soff, %w0, 4; add.u32 %soff, %tlb_sbase, %soff;\n"
           << "  st.shared.v2.u64 [%soff], {%w_tag, %w_delta};\n";
    }
    emit_l2_tlb_write_through_ptx(ss, "L_wk_wt_skip");
    ss << "  bra L_wk_ret;\n"
       << "L_wk_fail:\n"
       << "  mov.u64 %w_tag, 2048; mov.u64 %w_delta, 0;\n"
       << "L_wk_ret:\n";

    if (next_wret_id > 2) {
        ss << "L_wret_jt: .branchtargets L_wret_0";
        for (uint32_t k = 1; k < next_wret_id; ++k) ss << ", L_wret_" << k;
        ss << ";\n  brx.idx %w_ret, L_wret_jt;\n\n";
    } else if (next_wret_id == 2) {
        // Direct 2-way branch (no indirect brx.idx!) for ZERO_BACKEDGE L_zb_fill trampoline
        ss << "  setp.eq.u32 %p0, %w_ret, 0; @%p0 bra L_wret_0;\n"
           << "  bra L_wret_1;\n\n";
    } else {
        // ONLY L_wret_0 (I-TLB miss)! Zero D-TLB back-edges!
        ss << "  bra L_wret_0;\n\n";
    }

    // ========================================================================
    // In-Kernel Persistent Megakernel Fallback Trampoline (MIMD only!)
    // ========================================================================
    if (use_mk) {
        ss << "L_mk_call:\n"
           << "  setp.ne.u32 %p0, %simt, 0; @%p0 bra L_exit;\n"
           << "  setp.ge.u32 %p0, %w_insns, %rem; @%p0 bra L_exit;\n"
           << "  sub.u32 %rem, %rem, %w_insns;\n"
           << "  cvt.u64.u32 %t0, %w_insns; add.u64 %tot_insns, %tot_insns, %t0; mov.u32 %w_insns, 0;\n"
           << "  and.b32 %w6, %vslot, 3; shl.b32 %w6, %w6, 8;\n"
           << "  mov.u32 %w7, s_dyn; add.u32 %w7, %w7, " << s_fb_off << "; add.u32 %w7, %w7, %w6;\n"
           << "  st.shared.u64 [%w7], %rz;\n";
        for (uint32_t r = 1; r < 32; ++r) {
            if (gpr_mask & (1u << r)) {
                ss << "  st.shared.u64 [%w7 + " << (r * 8) << "], %gx" << r << ";\n";
            } else {
                ss << "  ld.global.u64 %t0, [%cpu + " << (r * 8) << "]; st.shared.u64 [%w7 + " << (r * 8) << "], %t0;\n";
            }
        }
        if (use_fp) {
            for (uint32_t r = 0; r < 32; ++r) {
                if (fp32_native) {
                    ss << "  mov.b32 %w0, %gf" << r << "; cvt.u64.u32 %t0, %w0; or.b64 %t0, %t0, 18446744069414584320; st.global.u64 [%cpu + " << (256 + r * 8) << "], %t0;\n";
                } else {
                    ss << "  st.global.u64 [%cpu + " << (256 + r * 8) << "], %gf" << r << ";\n";
                }
            }
            ss << "  setp.eq.u32 %p0, %fp_dirty, 0; @%p0 bra L_mk_fp_cl;\n"
               << "  or.b64 %sst, %sst, " << ((3ULL << MSTATUS_FS_SHIFT) | MSTATUS_SD) << ";\n"
               << "  st.global.u64 [%cpu + " << offsetof(CpuState, sstatus) << "], %sst; mov.u32 %fp_dirty, 0;\n"
               << "L_mk_fp_cl:\n";
        }
        ss << "  {\n"
           << "    .param .u64 m0; .param .u64 m1; .param .u32 m2; .param .u32 m3; .param .u32 m4; .param .u64 m5; .param .u32 m6;\n"
           << "    .param .u64 mr0;\n"
           << "    st.param.u64 [m0], %vm; st.param.u64 [m1], %cpu;\n"
           << "    st.param.u32 [m2], %w7; st.param.u32 [m3], %tlb_sbase; st.param.u32 [m4], %tlb_mask;\n"
           << "    st.param.u64 [m5], %pc; st.param.u32 [m6], %rem;\n"
           << "    call.uni (mr0), __apex_megakernel_fallback, (m0, m1, m2, m3, m4, m5, m6);\n"
           << "    ld.param.u64 %t7, [mr0];\n"
           << "  }\n"
           << "  and.b32 %w6, %vslot, 3; shl.b32 %w6, %w6, 8;\n"
           << "  mov.u32 %w7, s_dyn; add.u32 %w7, %w7, " << s_fb_off << "; add.u32 %w7, %w7, %w6;\n"
           << "  ld.shared.u64 %pc, [%w7 + 0];\n";
        for (uint32_t r = 1; r < 32; ++r) {
            if (!(gpr_mask & (1u << r))) {
                ss << "  ld.shared.u64 %t0, [%w7 + " << (r * 8) << "]; st.global.u64 [%cpu + " << (r * 8) << "], %t0;\n";
            }
        }
        ss << "  cvt.u32.u64 %w0, %t7; and.b32 %w1, %w0, 1073741823; shr.u32 %w2, %w0, 30;\n"
           << "  setp.eq.u32 %p0, %w2, 0; setp.ge.or.u32 %p0, %w1, %rem, %p0; @%p0 bra L_mk_bail_exit;\n"
           << "  sub.u32 %rem, %rem, %w1;\n";
        for (uint32_t r = 1; r < 32; ++r) {
            if (gpr_mask & (1u << r)) {
                ss << "  ld.shared.u64 %gx" << r << ", [%w7 + " << (r * 8) << "];\n";
            }
        }
        if (use_fp) {
            for (uint32_t r = 0; r < 32; ++r) {
                if (fp32_native) ss << "  ld.global.f32 %gf" << r << ", [%cpu + " << (256 + r * 8) << "];\n";
                else             ss << "  ld.global.u64 %gf" << r << ", [%cpu + " << (256 + r * 8) << "];\n";
            }
        }
        emit_spred_inval_ptx(ss, "L_mk_pinv", cfg.use_ras, true, false); // [P2-A + P2-E]
        ss << "  setp.eq.u32 %p0, %w2, 1; @%p0 bra L_dispatch;\n";
        if (enable_wdtlb) apex::warp_dtlb::emit_wdtlb_flush_call(ss, next_wdt_fret);
        ss // MK_ACTION_RELOAD_CTX_RESUME_JIT (%w2 == 2)
           << "  ld.global.u32 %tep,  [%vm + " << offsetof(VmState, tlb_epoch) << "];\n"
           << "  ld.global.u32 %priv, [%cpu + " << offsetof(CpuState, priv) << "];\n"
           << "  ld.global.u64 %satp, [%cpu + " << offsetof(CpuState, satp) << "];\n"
           << "  ld.global.u64 %sst,  [%cpu + " << offsetof(CpuState, sstatus) << "];\n"
           << "  shr.u64 %t0, %satp, 60; cvt.u32.u64 %w_mode, %t0;\n"
           << "  and.b64 %satp_root, %satp, 17592186044415; shl.b64 %satp_root, %satp_root, 12;\n"
           << "  setp.eq.u32 %p_bare, %w_mode, 0; setp.eq.or.u32 %p_bare, %priv, " << PRIV_M << ", %p_bare;\n"
           << "  and.b32 %w0, %priv, 3; cvt.u64.u32 %tlb_ctx, %w0; shl.b64 %tlb_ctx, %tlb_ctx, 2;\n"
           << "  and.b64 %t0, %sst, " << MSTATUS_SUM << "; setp.ne.u64 %p0, %t0, 0; selp.u64 %t0, 16, 0, %p0; or.b64 %tlb_ctx, %tlb_ctx, %t0;\n"
           << "  and.b64 %t0, %sst, " << MSTATUS_MXR << "; setp.ne.u64 %p0, %t0, 0; selp.u64 %t0, 32, 0, %p0; or.b64 %tlb_ctx, %tlb_ctx, %t0;\n"
           << "  mov.u64 %l0_rtag, 18446744073709551615; mov.u64 %l0_wtag, 18446744073709551615; mov.u64 %sp_vpg, 18446744073709551615;\n"
           << "  bra L_dispatch;\n"
           << "L_mk_bail_exit:\n";
        for (uint32_t r = 1; r < 32; ++r) {
            if (gpr_mask & (1u << r)) {
                ss << "  ld.shared.u64 %t0, [%w7 + " << (r * 8) << "]; st.global.u64 [%cpu + " << (r * 8) << "], %t0;\n";
            }
        }
        ss << "  bra L_exit_tail;\n\n";
    }

    // [WT + RVV + + P3-B] Emit 32-Wide Parked-Lane Worker Engine!
    // Placed after L_mk_call so `next_wdt_fret` includes all sfence/satp/megakernel flush sites.
    if (enable_warp_workers) {
        if (enable_wt) {
            emit_wt_worker_engine_ptx(ss, false, (uint32_t)wt.memops.size(), cfg.use_warp_turbo2,
                                      enable_rvv, &rvv_ret_labels, enable_wdtlb, enable_subwarp);
        } else {
            emit_standalone_worker_park_dispatch_ptx(ss, enable_wdtlb, enable_subwarp);
        }
        if (enable_wdtlb) {
            apex::warp_dtlb::emit_wdtlb_worker_handlers_ptx(ss, wdtlb_ways, next_wdt_fret, false);
        }
        if (enable_subwarp) {
            apex::subwarp::emit_subwarp_worker_engine_ptx(ss, reg, sw_plan, false, false);
        }
    }

    // ========================================================================
    // Clean Exit & Architectural Writeback
    // ========================================================================
    ss << "L_exit:\n";
    for (uint32_t r = 1; r < 32; ++r) {
        if (gpr_mask & (1u << r)) {
            ss << "  st.global.u64 [%cpu + " << (r * 8) << "], %gx" << r << ";\n";
        }
    }
    if (use_fp) {
        for (uint32_t r = 0; r < 32; ++r) {
            if (fp32_native) {
                ss << "  mov.b32 %w0, %gf" << r << "; cvt.u64.u32 %t0, %w0; or.b64 %t0, %t0, 18446744069414584320; st.global.u64 [%cpu + " << (256 + r * 8) << "], %t0;\n";
            } else {
                ss << "  st.global.u64 [%cpu + " << (256 + r * 8) << "], %gf" << r << ";\n";
            }
        }
        ss << "  setp.eq.u32 %p0, %fp_dirty, 0; @%p0 bra L_skip_fpd;\n"
           << "  or.b64 %sst, %sst, " << ((3ULL << MSTATUS_FS_SHIFT) | MSTATUS_SD) << ";\n"
           << "  st.global.u64 [%cpu + " << offsetof(CpuState, sstatus) << "], %sst;\n"
           << "L_skip_fpd:\n";
    }
    ss << "L_exit_tail:\n"
       << "  st.global.u64 [%cpu + " << offsetof(CpuState, pc) << "], %pc;\n"
       << "  cvt.u64.u32 %t1, %w_insns; add.u64 %tot_insns, %tot_insns, %t1;\n"
       << "  ld.global.u64 %t0, [%cpu + " << offsetof(CpuState, instret)   << "]; add.u64 %t0, %t0, %tot_insns; st.global.u64 [%cpu + " << offsetof(CpuState, instret)   << "], %t0;\n"
       << "  ld.global.u64 %t0, [%cpu + " << offsetof(CpuState, cycles)    << "]; add.u64 %t0, %t0, %tot_insns; st.global.u64 [%cpu + " << offsetof(CpuState, cycles)    << "], %t0;\n"
       << "  ld.global.u64 %t0, [%cpu + " << offsetof(CpuState, jit_insts) << "]; add.u64 %t0, %t0, %tot_insns; st.global.u64 [%cpu + " << offsetof(CpuState, jit_insts) << "], %t0;\n";
    if (enable_warp_workers) {
        // [WT + RVV + + P3-B] Wake parked lanes 1..31 with cmd=0 so they exit cleanly!
        ss << "  @%p_wt_en st.shared.u64 [%wtbase + 0], %rz;\n"
           << "  @%p_wt_en bar.warp.sync 0xffffffff;\n";
    }
    if (use_mk && use_fp) {
        ss << "  bra L_early_ret;\n"
           << "L_early_ret_bridge:\n";
        if (enable_warp_workers) {
            ss << "  setp.eq.u32 %p0, %lane, 0; setp.ne.or.u32 %p0, %simt, 0, %p0; @!%p0 bra L_early_ret;\n";
        }
        ss << "  st.global.u32 [%cpu + " << offsetof(CpuState, fb_need_bridge) << "], 1;\n"
           << "  ld.global.u64 %t0, [%vm + " << offsetof(VmState, bridge) << "];\n"
           << "  setp.ne.u64 %p0, %t0, 0; @%p0 st.global.wt.u32 [%t0 + " << offsetof(HostBridge, fb_need_bridge) << "], 1;\n";
    }
    ss << "L_early_ret:\n";
    if (cfg.use_helper_warp) {
        // Always gate s_done atomic on %lane == 0 since all 32 MIMD lanes reach L_early_ret uniformly!
        ss << "  setp.ne.u32 %p0, %use_hlp, 0; setp.eq.and.u32 %p0, %rctaid, 0, %p0; setp.eq.and.u32 %p0, %simt, 0, %p0;\n"
           << "  setp.eq.and.u32 %p0, %lane, 0, %p0;\n"
           << "  add.u32 %w1, %s_dyn_base, " << s_done_off << ";\n"
           << "  @%p0 atom.shared.add.u32 %w0, [%w1], 1;\n";
    }
    ss << "  ret;\n}\n";

    return ss.str();
}

// ============================================================================
// Deferred Idle-GPU cuLink Helper (eliminates CUcontext lock contention!)
// ============================================================================
struct DeferredLinkPart {
    std::string name;
    std::vector<uint8_t> cubin;
};

inline bool link_deferred_cubin_parts(
    const std::vector<DeferredLinkPart>& parts,
    bool add_megakernel,
    bool smp_coherent,
    int sm_major, int sm_minor,
    std::vector<uint8_t>& linked_out,
    std::string& err_out)
{
    linked_out.clear();
    if (parts.empty()) {
        err_out = "link_deferred_cubin_parts: empty parts";
        return false;
    }
    const std::vector<uint8_t>* mk = nullptr;
    if (add_megakernel) {
        mk = apex::megakernel::get_precompiled_cubin(sm_major, sm_minor, smp_coherent);
        if (!mk || mk->empty()) {
            err_out = "link_deferred_cubin_parts: megakernel cubin unavailable";
            return false;
        }
    }
    char link_err[4096] = {};
    CUjit_option lopts[2] = { CU_JIT_ERROR_LOG_BUFFER, CU_JIT_ERROR_LOG_BUFFER_SIZE_BYTES };
    void*        lvals[2] = { link_err, (void*)(size_t)sizeof(link_err) };
    CUlinkState ls = nullptr;
    CUresult lr = cuLinkCreate(2, lopts, lvals, &ls);
    if (lr != CUDA_SUCCESS || !ls) {
        err_out = "cuLinkCreate failed";
        return false;
    }
    for (const auto& p : parts) {
        lr = cuLinkAddData(ls, CU_JIT_INPUT_CUBIN, (void*)p.cubin.data(), p.cubin.size(),
                           p.name.c_str(), 0, nullptr, nullptr);
        if (lr != CUDA_SUCCESS) break;
    }
    if (add_megakernel && lr == CUDA_SUCCESS) {
        lr = cuLinkAddData(ls, CU_JIT_INPUT_CUBIN, (void*)mk->data(), mk->size(),
                           "megakernel_fallback", 0, nullptr, nullptr);
    }
    void* linked = nullptr;
    size_t lsz = 0;
    if (lr == CUDA_SUCCESS) {
        lr = cuLinkComplete(ls, &linked, &lsz);
    }
    if (lr == CUDA_SUCCESS && linked && lsz > 0) {
        linked_out.resize(lsz);
        std::memcpy(linked_out.data(), linked, lsz);
        cuLinkDestroy(ls);
        return true;
    }
    err_out = std::string("cuLink failed: ") + link_err;
    cuLinkDestroy(ls);
    return false;
}

// ============================================================================
// Zero-Pause Out-of-Process User-Space `nvlink` Helper (ZERO CUDA Driver calls!)
// Links relocatable CUBIN parts on the background JIT compiler thread without
// touching the GPU CUcontext mutex so GPU execution NEVER pauses during linking.
// Falls back seamlessly to `link_deferred_cubin_parts` if nvlink fails or
// `GPUVM_NO_NVLINK=1` is set.
// ============================================================================
inline bool is_nvlink_enabled() {
    const char* no = std::getenv("GPUVM_NO_NVLINK");
    if (no && no[0] != '\0' && std::strcmp(no, "0") != 0 && std::strcmp(no, "false") != 0) {
        return false;
    }
    return true;
}

inline bool nvlink_cubin_parts(
    const std::vector<DeferredLinkPart>& parts,
    bool add_megakernel,
    bool smp_coherent,
    int sm_major, int sm_minor,
    std::vector<uint8_t>& linked_out,
    std::string& err_out,
    double* out_link_ms = nullptr)
{
    linked_out.clear();
    if (!is_nvlink_enabled()) {
        err_out = "nvlink disabled via GPUVM_NO_NVLINK";
        return false;
    }
    if (parts.empty()) {
        err_out = "nvlink_cubin_parts: empty parts";
        return false;
    }
    static const char* kNvlinkBin = "/usr/local/cuda/bin/nvlink";
    if (::access(kNvlinkBin, X_OK) != 0) {
        err_out = "nvlink binary not executable";
        return false;
    }
    const std::vector<uint8_t>* mk = nullptr;
    if (add_megakernel) {
        mk = apex::megakernel::get_precompiled_cubin(sm_major, sm_minor, smp_coherent);
        if (!mk || mk->empty()) {
            err_out = "nvlink_cubin_parts: megakernel cubin unavailable";
            return false;
        }
    }

    auto t0 = std::chrono::steady_clock::now();
    static std::atomic<uint64_t> s_nvlink_seq{0};
    uint64_t seq = s_nvlink_seq.fetch_add(1, std::memory_order_relaxed);
    std::string scratch_dir = "/dev/shm/gpuvm_nvlink_" +
                              std::to_string((long long)::getpid()) + "_" +
                              std::to_string((unsigned long long)seq);
    if (::mkdir(scratch_dir.c_str(), 0700) != 0) {
        err_out = "nvlink_cubin_parts: mkdir failed";
        return false;
    }

    std::vector<std::string> created_files;
    created_files.reserve(parts.size() + 4);
    struct ScratchGuard {
        const std::string& dir;
        std::vector<std::string>& files;
        ~ScratchGuard() {
            for (const auto& f : files) ::unlink(f.c_str());
            ::rmdir(dir.c_str());
        }
    } guard{scratch_dir, created_files};

    auto write_all_file = [&](const std::string& path, const uint8_t* data, size_t len) -> bool {
        created_files.push_back(path);
        int fd = ::open(path.c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0600);
        if (fd < 0) return false;
        size_t off = 0;
        while (off < len) {
            ssize_t w = ::write(fd, data + off, len - off);
            if (w < 0) {
                if (errno == EINTR) continue;
                ::close(fd);
                return false;
            }
            if (w == 0) { ::close(fd); return false; }
            off += (size_t)w;
        }
        return (::close(fd) == 0);
    };

    std::string out_path = scratch_dir + "/out.cubin";
    std::string err_path = scratch_dir + "/err.log";
    created_files.push_back(out_path);
    created_files.push_back(err_path);

    std::vector<std::string> arg_strs;
    arg_strs.reserve(parts.size() + 6);
    arg_strs.emplace_back(kNvlinkBin);
    arg_strs.emplace_back("-arch=sm_" + std::to_string(sm_major) + std::to_string(sm_minor));
    arg_strs.emplace_back("-o");
    arg_strs.emplace_back(out_path);

    for (size_t i = 0; i < parts.size(); ++i) {
        std::string ppath = scratch_dir + "/p_" + std::to_string(i) + ".cubin";
        if (!write_all_file(ppath, parts[i].cubin.data(), parts[i].cubin.size())) {
            err_out = "nvlink_cubin_parts: failed writing part " + std::to_string(i);
            return false;
        }
        arg_strs.push_back(std::move(ppath));
    }
    if (add_megakernel && mk) {
        std::string mkpath = scratch_dir + "/mk.cubin";
        if (!write_all_file(mkpath, mk->data(), mk->size())) {
            err_out = "nvlink_cubin_parts: failed writing megakernel cubin";
            return false;
        }
        arg_strs.push_back(std::move(mkpath));
    }

    std::vector<char*> argv;
    argv.reserve(arg_strs.size() + 1);
    for (auto& s : arg_strs) argv.push_back(const_cast<char*>(s.c_str()));
    argv.push_back(nullptr);

    posix_spawn_file_actions_t factions;
    if (posix_spawn_file_actions_init(&factions) != 0) {
        err_out = "nvlink_cubin_parts: posix_spawn_file_actions_init failed";
        return false;
    }
    posix_spawn_file_actions_addopen(&factions, STDOUT_FILENO, err_path.c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0600);
    posix_spawn_file_actions_addopen(&factions, STDERR_FILENO, err_path.c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0600);

    pid_t pid = -1;
    int sp_rc = posix_spawn(&pid, kNvlinkBin, &factions, nullptr, argv.data(), environ);
    posix_spawn_file_actions_destroy(&factions);
    if (sp_rc != 0 || pid < 0) {
        err_out = "nvlink_cubin_parts: posix_spawn failed (" + std::to_string(sp_rc) + ")";
        return false;
    }

    int status = 0;
    while (::waitpid(pid, &status, 0) < 0) {
        if (errno != EINTR) {
            err_out = "nvlink_cubin_parts: waitpid failed";
            return false;
        }
    }

    if (!WIFEXITED(status) || WEXITSTATUS(status) != 0) {
        std::string elog;
        if (FILE* ef = std::fopen(err_path.c_str(), "rb")) {
            char buf[2048];
            size_t n = std::fread(buf, 1, sizeof(buf) - 1, ef);
            buf[n] = '\0';
            elog = buf;
            std::fclose(ef);
        }
        err_out = "nvlink exited " + std::to_string(WIFEXITED(status) ? WEXITSTATUS(status) : -1) +
                  (elog.empty() ? "" : (": " + elog));
        return false;
    }

    struct stat st{};
    if (::stat(out_path.c_str(), &st) != 0 || st.st_size <= 0) {
        err_out = "nvlink_cubin_parts: empty output cubin";
        return false;
    }
    int ofd = ::open(out_path.c_str(), O_RDONLY);
    if (ofd < 0) {
        err_out = "nvlink_cubin_parts: failed opening output cubin";
        return false;
    }
    linked_out.resize((size_t)st.st_size);
    size_t got = 0;
    while (got < linked_out.size()) {
        ssize_t r = ::read(ofd, linked_out.data() + got, linked_out.size() - got);
        if (r < 0) {
            if (errno == EINTR) continue;
            ::close(ofd);
            linked_out.clear();
            err_out = "nvlink_cubin_parts: read error";
            return false;
        }
        if (r == 0) break;
        got += (size_t)r;
    }
    ::close(ofd);
    if (got != linked_out.size()) {
        linked_out.clear();
        err_out = "nvlink_cubin_parts: short read";
        return false;
    }

    if (out_link_ms) {
        *out_link_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    }
    return true;
}

// ============================================================================
// Compile PTX -> CUBIN via libnvptxcompiler
// ============================================================================
inline bool compile_apex_ptx(
    const std::string& ptx,
    const ApexEmitConfig& cfg,
    bool verbose_info,
    std::vector<uint8_t>& cubin_out,
    ApexCompileStats& stats,
    std::string& err_out,
    std::vector<DeferredLinkPart>* deferred_parts_out = nullptr)
{
    stats.ptx_bytes = ptx.size();
    stats.cache_hit = false;

    if (const char* dump_dir = std::getenv("GPUVM_DUMP_PTX_DIR")) {
        if (dump_dir[0] != '\0') {
            apex::cache::ensure_dir_exists(dump_dir);
            static std::atomic<uint64_t> s_dump_id{0};
            uint64_t did = s_dump_id.fetch_add(1);
            std::string dp = std::string(dump_dir) + "/ptx_" + std::to_string(did) +
                             "_O" + std::to_string(cfg.ptx_opt_level) + ".ptx";
            if (FILE* dfp = std::fopen(dp.c_str(), "wb")) {
                std::fwrite(ptx.data(), 1, ptx.size(), dfp);
                std::fclose(dfp);
            }
        }
    }

    auto t0 = std::chrono::steady_clock::now();
    const bool compile_only = cfg.use_megakernel;
    // Content-addressed persistent CUBIN cache lookup
    {
        apex::cache::CacheMeta cm{};
        std::vector<uint8_t> cached_obj;
        if (apex::cache::lookup_cubin(ptx, cfg.sm_major, cfg.sm_minor, cfg.ptx_opt_level,
                                      compile_only, cfg.disable_opt_const,
                                      compile_only ? cached_obj : cubin_out, &cm, cfg.smp_coherent)) {
            if (compile_only) {
                if (deferred_parts_out) {
                    stats.cubin_bytes = cached_obj.size();
                    deferred_parts_out->clear();
                    deferred_parts_out->push_back(DeferredLinkPart{"apex_flat_jit", std::move(cached_obj)});
                    cubin_out.clear();
                } else if (!apex::megakernel::link_with_megakernel(cached_obj, cfg.sm_major, cfg.sm_minor, cubin_out, err_out, nullptr, cfg.smp_coherent)) {
                    return false;
                } else {
                    stats.cubin_bytes = cubin_out.size();
                }
            } else {
                stats.cubin_bytes = cubin_out.size();
            }
            auto t1 = std::chrono::steady_clock::now();
            stats.compile_ms   = std::chrono::duration<double, std::milli>(t1 - t0).count();
            stats.regs_used    = cm.regs_used;
            stats.spill_stores = cm.spill_stores;
            stats.spill_loads  = cm.spill_loads;
            stats.smem_bytes   = cm.smem_bytes;
            stats.cache_hit    = true;
            return true;
        }
    }

    std::string arch_opt = "--gpu-name=sm_" + std::to_string(cfg.sm_major) + std::to_string(cfg.sm_minor);
    std::string opt_lvl  = "--opt-level=" + std::to_string(cfg.ptx_opt_level);
    std::vector<const char*> opts;
    opts.push_back(arch_opt.c_str());
    opts.push_back(opt_lvl.c_str());
    if (compile_only) opts.push_back("--compile-only");
    if (cfg.disable_opt_const) opts.push_back("--disable-optimizer-constants");
    if (cfg.smp_coherent) {
        opts.push_back("--def-load-cache=cg");
        opts.push_back("--def-store-cache=cg");
    }
    if (verbose_info) opts.push_back("--verbose");

    nvPTXCompilerHandle comp = nullptr;
    nvPTXCompileResult cr = nvPTXCompilerCreate(&comp, ptx.size(), ptx.c_str());
    if (cr != NVPTXCOMPILE_SUCCESS) { err_out = "nvPTXCompilerCreate failed"; return false; }
    cr = nvPTXCompilerCompile(comp, (int)opts.size(), opts.data());

    if (cr == NVPTXCOMPILE_SUCCESS) {
        size_t sz = 0;
        nvPTXCompilerGetCompiledProgramSize(comp, &sz);
        std::vector<uint8_t> raw_obj(sz);
        nvPTXCompilerGetCompiledProgram(comp, raw_obj.data());

        size_t isz = 0;
        nvPTXCompilerGetInfoLogSize(comp, &isz);
        if (isz > 0) {
            stats.ptxas_log.resize(isz);
            nvPTXCompilerGetInfoLog(comp, &stats.ptxas_log[0]);
            const char* s = stats.ptxas_log.c_str();
            if (const char* p = std::strstr(s, "Used ")) std::sscanf(p, "Used %d registers", &stats.regs_used);
            if (const char* p = std::strstr(s, "bytes spill stores")) {
                const char* q = p;
                while (q > s && *(q - 1) == ' ') --q;
                while (q > s && *(q - 1) >= '0' && *(q - 1) <= '9') --q;
                std::sscanf(q, "%d bytes spill stores, %d bytes spill loads", &stats.spill_stores, &stats.spill_loads);
            }
            if (const char* p = std::strstr(s, "bytes smem")) {
                const char* q = p;
                while (q > s && *(q - 1) == ' ') --q;
                while (q > s && *(q - 1) >= '0' && *(q - 1) <= '9') --q;
                std::sscanf(q, "%d bytes smem", &stats.smem_bytes);
            }
        }
        nvPTXCompilerDestroy(&comp);

        apex::cache::CacheMeta cm{};
        cm.regs_used    = stats.regs_used;
        cm.spill_stores = stats.spill_stores;
        cm.spill_loads  = stats.spill_loads;
        cm.smem_bytes   = stats.smem_bytes;
        apex::cache::store_cubin(ptx, cfg.sm_major, cfg.sm_minor, cfg.ptx_opt_level,
                                 compile_only, cfg.disable_opt_const, raw_obj, cm, cfg.smp_coherent);

        if (compile_only) {
            if (deferred_parts_out) {
                stats.cubin_bytes = raw_obj.size();
                deferred_parts_out->clear();
                deferred_parts_out->push_back(DeferredLinkPart{"apex_flat_jit", std::move(raw_obj)});
                cubin_out.clear();
            } else if (!apex::megakernel::link_with_megakernel(raw_obj, cfg.sm_major, cfg.sm_minor, cubin_out, err_out, nullptr, cfg.smp_coherent)) {
                return false;
            } else {
                stats.cubin_bytes = cubin_out.size();
            }
        } else {
            cubin_out = std::move(raw_obj);
            stats.cubin_bytes = cubin_out.size();
        }
        auto t1 = std::chrono::steady_clock::now();
        stats.compile_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
        return true;
    } else {
        size_t lsz = 0;
        nvPTXCompilerGetErrorLogSize(comp, &lsz);
        if (lsz > 0) {
            err_out.resize(lsz);
            nvPTXCompilerGetErrorLog(comp, &err_out[0]);
        }
        nvPTXCompilerDestroy(&comp);
        return false;
    }
}

} // namespace apex
