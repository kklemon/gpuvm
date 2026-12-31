#pragma once

// ============================================================================
// 32-Lane Warp-Register Victim D-TLB, 2-Way Skewed SMEM Victim
// Probe, and Compiler-Guided Non-Faulting Pointer-Chase Runahead Prefetcher
// ============================================================================
//
// Runtime kill-switches:
//   GPUVM_NO_WARP_DTLB=1 : Disable 2-way skewed SMEM probe + 32-lane warp victim D-TLB
//   GPUVM_NO_RUNAHEAD=1  : Disable compiler-guided pointer-chase runahead prefetching
//   GPUVM_RUNAHEAD_L2=1  : Force prefetch.global.L2 even on 1-core (default: L2 on SMP, L1 on 1c)
//
// Warp-Turbo Command ID Coordination Contract (Call Depth 0, simt == 0):
//   1..49   : Warp-Turbo 1.0/2.0 (MEMSET / MEMCPY / STRLEN)
//   50..99  : RVV 1.0
//   100..119: Warp-Shuffle Victim D-TLB (100=PROBE, 101=INSERT, 102=FLUSH)
//   200..219: Sub-Warp Speculation
//
// PTX Legality & Zero-Spill Register Budget:
//   - Cross-lane warp primitives (`bar.warp.sync`, `vote.sync`, `shfl.sync`) are
//     EMITTED EXCLUSIVELY at call depth 0 (`.entry kernel_apex_jit` in R3-FLAT / FLAT).
//   - Inside `.func` Macro-Shards, ONLY pure-SMEM 2-way skewed victim probing and
//     non-faulting runahead `prefetch.global` are emitted (zero warp barriers!).
//   - Each victim entry stores 64-bit `tag` (full Sv39/Sv48 VA+ctx+perms) + compact
//     32-bit `ram_pfn = (host_ptr - %ram) >> 12` (supports up to 16 TiB RAM, 3 regs/way):
//       * Integer kernels: 4 ways x 32 lanes = 128-entry Victim D-TLB (12 u32 regs, 0 spills!)
//       * FP kernels     : 2 ways x 32 lanes =  64-entry Victim D-TLB ( 6 u32 regs, 0 spills!)
// ============================================================================

#include "common.cuh"
#include "apex_cfg.hpp"
#include <cstdlib>
#include <cstdint>
#include <sstream>
#include <string>
#include <vector>

namespace apex {
namespace warp_dtlb {

using namespace gpuvm;

static constexpr uint32_t CMD_WDTLB_BASE   = 100u;
static constexpr uint32_t CMD_WDTLB_PROBE  = 100u;
static constexpr uint32_t CMD_WDTLB_INSERT = 101u;
static constexpr uint32_t CMD_WDTLB_FLUSH  = 102u;
static constexpr uint32_t CMD_WDTLB_MAX    = 119u;

inline bool is_warp_dtlb_enabled() {
    static const bool en = (std::getenv("GPUVM_NO_WARP_DTLB") == nullptr);
    return en;
}

inline bool is_runahead_enabled() {
    static const bool en = (std::getenv("GPUVM_NO_RUNAHEAD") == nullptr);
    return en;
}

inline bool force_runahead_l2() {
    static const bool en = (std::getenv("GPUVM_RUNAHEAD_L2") != nullptr);
    return en;
}

// Choose associative ways per parked lane (x32 lanes = total victim D-TLB capacity)
// Strictly bounded for 0B stack frame & 0 spills in BOTH whole-program and relocatable (-c) megakernel modes:
//   - Whole-program (!use_mk): 8 ways (256 entries, int) / 4 ways (128 entries, fp) -> ~150 regs, 0 spills!
//   - Relocatable   (use_mk) : 2 ways ( 64 entries, int) / 1 way  ( 32 entries, fp) -> 0B stack, 0 spills!
inline uint32_t wdtlb_ways_for_kernel(bool use_fp, bool use_mk) {
    if (use_mk) return use_fp ? 1u : 2u;
    return use_fp ? 4u : 8u;
}

// Declare per-lane private Victim D-TLB registers (call depth 0, R3-FLAT / FLAT)
inline void emit_wdtlb_reg_decls(std::ostringstream& ss, uint32_t num_ways) {
    ss << "  .reg .u64  %vdt_t<" << num_ways << ">;\n"
       << "  .reg .u32  %vdt_p<" << num_ways << ">, %vdt_rr, %vdt_fret;\n";
}

// Initialize per-lane private Victim D-TLB registers (all 32 lanes BEFORE worker park!)
inline void emit_wdtlb_reg_init(std::ostringstream& ss, uint32_t num_ways) {
    ss << "  mov.u32 %vdt_rr, 0; mov.u32 %vdt_fret, 0;\n";
    for (uint32_t w = 0; w < num_ways; ++w) {
        ss << "  mov.u64 %vdt_t" << w << ", 2048; mov.u32 %vdt_p" << w << ", 0;\n";
    }
}

// Emit Lane 0 call to CMD_WDTLB_FLUSH (102) on sfence.vma / csrw satp / megakernel RELOAD_CTX!
// Preserves all guest regs; clobbers ONLY %t0, %t7, %p0, %vdt_fret.
// NOTE: Callers with live %t0 (e.g. csrrw rd, satp) MUST save/restore %t0 across this call!
inline void emit_wdtlb_flush_call(std::ostringstream& ss, uint32_t& next_fret_id) {
    uint32_t fid = next_fret_id++;
    ss << "  @!%p_wt_en bra L_wdt_fret_" << fid << ";\n"
       << "  mov.u64 %t7, " << CMD_WDTLB_FLUSH << ";\n"
       << "  st.shared.u64 [%wtbase + 0], %t7;\n"
       << "  mov.u32 %vdt_fret, " << fid << ";\n"
       << "  bra L_wt_exec;\n"
       << "L_wdt_fret_" << fid << ":\n";
}

// ============================================================================
// 1. 2-Way Skewed SMEM Victim Probe + Optional 32-Lane Warp-Register Probe
//    Emitted right at the entry of L_tlb_walk (R3-FLAT/FLAT) or L_swk_walk (Macro).
//    - Checks skewed secondary slot idx1 = idx0 ^ 1 in SMEM s_tlb.
//    - On hit: swaps s_tlb[idx0] <-> s_tlb[idx1] (LRU promotion) and returns!
//    - On miss (when use_warp_dtlb == true and %p_wt_en): probes all 32 lanes x W ways
//      via CMD_WDTLB_PROBE (100) using vote.sync.ballot + brev/clz + shfl.sync.idx!
//      On hit: jumps to `store_label` to promote into s_tlb[idx0] (ZERO page walk!).
//    - Mailbox payload stored at 16-byte-aligned `[%wtbase + 64]` (`v2.u64`, disjoint from WT/RVV 0..63!).
//    - Preserves: %va, %vpg, %w_acc, %w_ret, %w_rjt.
// ============================================================================
inline void emit_skewed_victim_probe_ptx(
    std::ostringstream& ss,
    const std::string& pfx,
    const std::string& ret_label,
    const std::string& store_label,
    bool use_warp_dtlb)
{
    auto L = [&](const char* s) { return pfx + s; };
    ss << "  cvt.u32.u64 %w0, %va;\n"
       << "  shr.u32 %w0, %w0, 12; shr.u32 %w1, %w0, 11; xor.b32 %w0, %w0, %w1; and.b32 %w0, %w0, %tlb_mask;\n"
       << "  xor.b32 %w1, %w0, 1;\n"
       << "  shl.b32 %soff, %w1, 4; add.u32 %soff, %tlb_sbase, %soff;\n"
       << "  ld.shared.v2.u64 {%w_tag, %w_delta}, [%soff];\n"
       << "  and.b64 %t0, %va, 18446744073709547520; or.b64 %t1, %t0, %tlb_ctx;\n"
       << "  setp.eq.u32 %p0, %w_acc, 0; setp.eq.u32 %p1, %w_acc, 2;\n"
       << "  mov.u64 %t2, 18446744073709551612;\n"
       << "  @%p0 mov.u64 %t2, 18446744073709551550;\n"
       << "  @%p1 mov.u64 %t2, 18446744073709551549;\n"
       << "  and.b64 %t3, %w_tag, %t2; setp.ne.u64 %p2, %t3, %t1;\n"
       << "  @%p2 bra " << L("sk_miss") << ";\n"
       // 2-Way Skewed SMEM HIT! LRU swap s_tlb[idx0] <-> s_tlb[idx1]
       << "  shl.b32 %w2, %w0, 4; add.u32 %w2, %tlb_sbase, %w2;\n"
       << "  ld.shared.v2.u64 {%t4, %t5}, [%w2];\n"
       << "  st.shared.v2.u64 [%w2], {%w_tag, %w_delta};\n"
       << "  st.shared.v2.u64 [%soff], {%t4, %t5};\n"
       << "  bra " << ret_label << ";\n"
       << L("sk_miss") << ":\n";

    if (use_warp_dtlb) {
        ss << "  @!%p_wt_en bra " << L("vdt_miss") << ";\n"
           << "  st.shared.v2.u64 [%wtbase + 64], {%t1, %t2};\n"
           << "  mov.u64 %t3, " << CMD_WDTLB_PROBE << ";\n"
           << "  st.shared.u64 [%wtbase + 0], %t3;\n"
           << "  bra L_wt_exec;\n"
           << "L_wdtlb_probe_ret:\n"
           << "  setp.eq.u64 %p0, %w_tag, 2048;\n"
           << "  @!%p0 bra " << ret_label << ";\n"
           << L("vdt_miss") << ":\n";
    }
}

// ============================================================================
// 2. 2-Way Skewed SMEM Victim Store + Eviction into Warp-Register Victim D-TLB
//    Replaces direct overwrite at L_wk_store / L_swk_store.
//    - Leaves %w0 = primary idx0 intact for emit_l2_tlb_write_through_ptx!
//    - Preserves: %va, %vpg, %w_acc, %w_ret, %w_rjt, %w_tag, %w_delta.
// ============================================================================
inline void emit_skewed_victim_store_ptx(
    std::ostringstream& ss,
    const std::string& pfx,
    bool use_warp_dtlb)
{
    auto L = [&](const char* s) { return pfx + s; };
    ss << "  cvt.u32.u64 %w0, %va;\n"
       << "  shr.u32 %w0, %w0, 12; shr.u32 %w1, %w0, 11; xor.b32 %w0, %w0, %w1; and.b32 %w0, %w0, %tlb_mask;\n"
       << "  shl.b32 %soff, %w0, 4; add.u32 %soff, %tlb_sbase, %soff;\n"
       << "  ld.shared.v2.u64 {%t0, %t1}, [%soff];\n"
       << "  st.shared.v2.u64 [%soff], {%w_tag, %w_delta};\n"
       // Evict old0 -> s_tlb[idx1] iff old0 is valid and for a different VPN
       << "  and.b64 %t2, %t0, 2048; setp.ne.u64 %p0, %t2, 0;\n"
       << "  xor.b64 %t3, %t0, %w_tag; and.b64 %t3, %t3, 18446744073709547520;\n"
       << "  setp.eq.or.u64 %p0, %t3, 0, %p0;\n"
       << "  @%p0 bra " << L("ev_done") << ";\n"
       << "  xor.b32 %w1, %w0, 1;\n"
       << "  shl.b32 %w2, %w1, 4; add.u32 %w2, %tlb_sbase, %w2;\n";

    if (use_warp_dtlb) {
        ss << "  ld.shared.v2.u64 {%t4, %t5}, [%w2];\n"
           << "  st.shared.v2.u64 [%w2], {%t0, %t1};\n"
           << "  @!%p_wt_en bra " << L("ev_done") << ";\n"
           << "  and.b64 %t2, %t4, 2048; setp.ne.u64 %p0, %t2, 0;\n"
           << "  xor.b64 %t3, %t4, %w_tag; and.b64 %t3, %t3, 18446744073709547520;\n"
           << "  setp.eq.or.u64 %p0, %t3, 0, %p0;\n"
           << "  @%p0 bra " << L("ev_done") << ";\n"
           << "  st.shared.v2.u64 [%wtbase + 64], {%t4, %t5};\n"
           << "  mov.u64 %t3, " << CMD_WDTLB_INSERT << ";\n"
           << "  st.shared.u64 [%wtbase + 0], %t3;\n"
           << "  bra L_wt_exec;\n"
           << "L_wdtlb_ins_ret:\n"
           << "  cvt.u32.u64 %w0, %va;\n"
           << "  shr.u32 %w0, %w0, 12; shr.u32 %w1, %w0, 11; xor.b32 %w0, %w0, %w1; and.b32 %w0, %w0, %tlb_mask;\n"
           << L("ev_done") << ":\n";
    } else {
        ss << "  st.shared.v2.u64 [%w2], {%t0, %t1};\n"
           << L("ev_done") << ":\n";
    }
}

// ============================================================================
// 3. 32-Lane Warp-Register Victim D-TLB Worker Handlers (Call Depth 0 ONLY!)
//    - Emits L_wdtlb_dispatch / L_wdtlb_probe / L_wdtlb_insert / L_wdtlb_flush.
//    - If `standalone_worker == true` (no Warp-Turbo memops in this kernel),
//      also emits the compact `L_wt_worker_park: L_wt_exec:` preamble!
// ============================================================================
inline void emit_wdtlb_worker_handlers_ptx(
    std::ostringstream& ss,
    uint32_t num_ways,
    uint32_t num_flush_sites,
    bool standalone_worker)
{
    if (standalone_worker) {
        ss << "L_wt_worker_park:\n"
           << "L_wt_exec:\n"
           << "  bar.warp.sync 0xffffffff;\n"
           << "  ld.shared.u64 %t0, [%wtbase + 0];\n"
           << "  setp.eq.u64 %p0, %t0, 0; @%p0 ret;\n";
    }

    ss << "L_wdtlb_dispatch:\n"
       << "  setp.eq.u64 %p0, %t0, " << CMD_WDTLB_PROBE  << "; @%p0 bra L_wdtlb_probe;\n"
       << "  setp.eq.u64 %p0, %t0, " << CMD_WDTLB_INSERT << "; @%p0 bra L_wdtlb_insert;\n"
       << "  bra L_wdtlb_flush;\n\n";

    // CMD 100: Parallel 32-lane x W-way CAM Probe (vote.sync.ballot + brev/clz + 3x shfl.sync.idx)
    ss << "L_wdtlb_probe:\n"
       << "  ld.shared.v2.u64 {%t1, %t2}, [%wtbase + 64];\n"
       << "  mov.u64 %t4, 2048; mov.u32 %w4, 0;\n"
       << "  setp.ne.u32 %p1, 0, 0;\n";
    for (uint32_t w = 0; w < num_ways; ++w) {
        ss << "  and.b64 %t3, %vdt_t" << w << ", %t2; setp.eq.u64 %p0, %t3, %t1;\n"
           << "  @%p0 mov.u64 %t4, %vdt_t" << w << "; @%p0 mov.u32 %w4, %vdt_p" << w << ";\n"
           << "  or.pred %p1, %p1, %p0;\n";
    }
    ss << "  vote.sync.ballot.b32 %w0, %p1, 0xffffffff;\n"
       << "  setp.ne.u32 %p2, %w0, 0;\n"
       << "  brev.b32 %w1, %w0; clz.b32 %w1, %w1;\n"
       << "  selp.u32 %w1, %w1, 0, %p2;\n"
       << "  mov.b64 {%w2, %w3}, %t4;\n"
       << "  shfl.sync.idx.b32 %w2, %w2, %w1, 31, 0xffffffff;\n"
       << "  shfl.sync.idx.b32 %w3, %w3, %w1, 31, 0xffffffff;\n"
       << "  shfl.sync.idx.b32 %w4, %w4, %w1, 31, 0xffffffff;\n"
       << "  setp.ne.u32 %p0, %lane, 0; @%p0 bra L_wt_worker_park;\n"
       << "  mov.b64 %w_tag, {%w2, %w3};\n"
       << "  cvt.u64.u32 %t4, %w4; shl.b64 %t4, %t4, 12; add.u64 %t4, %ram, %t4;\n"
       << "  and.b64 %t5, %w_tag, 18446744073709547520; sub.u64 %w_delta, %t4, %t5;\n"
       << "  bra L_wdtlb_probe_ret;\n\n";

    // CMD 101: Hash-Partitioned Victim Insert (RAM pages only, FB stays in SMEM) + Same-VPN Dedup + RR
    ss << "L_wdtlb_insert:\n"
       << "  ld.shared.v2.u64 {%t1, %t2}, [%wtbase + 64];\n"
       << "  bar.warp.sync 0xffffffff;\n"
       << "  shr.u64 %t3, %t1, 12; cvt.u32.u64 %w0, %t3;\n"
       << "  shr.u32 %w1, %w0, 5; xor.b32 %w0, %w0, %w1; and.b32 %w0, %w0, 31;\n"
       << "  setp.ne.u32 %p0, %lane, %w0; @%p0 bra L_wdtlb_ins_done;\n"
       << "  and.b64 %t3, %t1, 18446744073709547520;\n"
       << "  add.u64 %t4, %t2, %t3; sub.u64 %t4, %t4, %ram;\n"
       << "  setp.ge.u64 %p0, %t4, %rsz; @%p0 bra L_wdtlb_ins_done;\n"
       << "  shr.u64 %t4, %t4, 12; cvt.u32.u64 %w4, %t4;\n";
    if (num_ways == 1u) {
        ss << "  mov.u64 %vdt_t0, %t1; mov.u32 %vdt_p0, %w4;\n";
    } else {
        ss << "  mov.u32 %w2, %vdt_rr; setp.ne.u32 %p2, 0, 0;\n";
        // Pass 1: prefer any invalid slot
        for (int w = (int)num_ways - 1; w >= 0; --w) {
            ss << "  and.b64 %t4, %vdt_t" << w << ", 2048; setp.ne.u64 %p1, %t4, 0;\n"
               << "  @%p1 mov.u32 %w2, " << w << "; or.pred %p2, %p2, %p1;\n";
        }
        // Pass 2: override with matching VPN (guarantees zero duplicate VPNs in owning lane!)
        for (int w = (int)num_ways - 1; w >= 0; --w) {
            ss << "  and.b64 %t4, %vdt_t" << w << ", 18446744073709547520; setp.eq.u64 %p1, %t4, %t3;\n"
               << "  and.b64 %t5, %vdt_t" << w << ", 2048; setp.eq.and.u64 %p1, %t5, 0, %p1;\n"
               << "  @%p1 mov.u32 %w2, " << w << "; or.pred %p2, %p2, %p1;\n";
        }
        ss << "  @!%p2 add.u32 %vdt_rr, %vdt_rr, 1; @!%p2 and.b32 %vdt_rr, %vdt_rr, " << (num_ways - 1u) << ";\n";
        for (uint32_t w = 0; w < num_ways; ++w) {
            ss << "  setp.eq.u32 %p1, %w2, " << w << ";\n"
               << "  @%p1 mov.u64 %vdt_t" << w << ", %t1; @%p1 mov.u32 %vdt_p" << w << ", %w4;\n";
        }
    }
    ss << "L_wdtlb_ins_done:\n"
       << "  setp.ne.u32 %p0, %lane, 0; @%p0 bra L_wt_worker_park;\n"
       << "  bra L_wdtlb_ins_ret;\n\n";

    // CMD 102: Full 32-Lane Victim D-TLB Flush (sfence.vma / csrw satp / megakernel reload)
    ss << "L_wdtlb_flush:\n"
       << "  mov.u32 %vdt_rr, 0;\n";
    for (uint32_t w = 0; w < num_ways; ++w) {
        ss << "  mov.u64 %vdt_t" << w << ", 2048;\n";
    }
    ss << "  bar.warp.sync 0xffffffff;\n"
       << "  setp.ne.u32 %p0, %lane, 0; @%p0 bra L_wt_worker_park;\n";
    if (num_flush_sites == 0) {
        ss << "  bra L_exit;\n\n";
    } else if (num_flush_sites == 1) {
        ss << "  bra L_wdt_fret_0;\n\n";
    } else {
        ss << "L_wdt_fret_jt: .branchtargets L_wdt_fret_0";
        for (uint32_t k = 1; k < num_flush_sites; ++k) ss << ", L_wdt_fret_" << k;
        ss << ";\n  brx.idx %vdt_fret, L_wdt_fret_jt;\n\n";
    }
}

// ============================================================================
// 4. Non-Faulting Pointer-Chase Runahead Software Prefetcher
//    - 100% NON-FAULTING: NEVER walks page tables, NEVER sets A/D bits, NEVER faults!
//    - Bare mode: verifies [PHYS_RAM_BASE, PHYS_RAM_BASE + %rsz - 64).
//    - Sv39/Sv48: checks SMEM s_tlb primary slot (Read mask ~0x03). On miss: skips!
//    - Optional `warm_l0_r`: on Sv39/Sv48 s_tlb hit, caches {vpg, delta} in
//      `%l0_rtag / %l0_rdelta` so the next iteration skips s_tlb completely!
//    - SMP-safe: uses `prefetch.global.L2` whenever `smp_coherent` (or GPUVM_RUNAHEAD_L2),
//      and `prefetch.global.L1` on 1-core (fetches into both L1 & L2 on sm_86!).
//    - Uses ONLY scratch regs: %t0..%t3, %w0..%w2, %soff, %tag, %delta, %chk64, %vpg, %vpg_ctx, %p0..%p2.
//    - Input: speculative guest VA already loaded in `%t0`.
// ============================================================================
inline void emit_runahead_prefetch_from_t0_ptx(
    std::ostringstream& ss,
    bool smp_coherent,
    bool warm_l0_r)
{
    const char* pf_lvl = (smp_coherent || force_runahead_l2()) ? "L2" : "L1";
    ss << "  sub.u64 %t1, %t0, " << PHYS_RAM_BASE << "; add.u64 %t2, %t1, 64;\n"
       << "  setp.le.and.u64 %p1, %t2, %rsz, %p_bare;\n"
       << "  setp.ge.and.u64 %p1, %t0, " << PHYS_RAM_BASE << ", %p1;\n"
       << "  mov.u64 %delta, %ram_bias;\n"
       << "  and.b64 %vpg, %t0, 18446744073709547520;\n"
       << "  @!%p_bare cvt.u32.u64 %w0, %t0;\n"
       << "  @!%p_bare shr.u32 %w1, %w0, 12; @!%p_bare shr.u32 %w2, %w1, 11; @!%p_bare xor.b32 %w1, %w1, %w2; @!%p_bare and.b32 %w1, %w1, %tlb_mask;\n"
       << "  @!%p_bare shl.b32 %soff, %w1, 4; @!%p_bare add.u32 %soff, %tlb_sbase, %soff;\n"
       << "  @!%p_bare ld.shared.v2.u64 {%tag, %delta}, [%soff];\n"
       << "  @!%p_bare or.b64 %vpg_ctx, %vpg, %tlb_ctx;\n"
       << "  @!%p_bare and.b64 %chk64, %tag, 18446744073709551612;\n"
       << "  @!%p_bare setp.eq.u64 %p0, %chk64, %vpg_ctx;\n"
       << "  @%p_bare  mov.pred %p0, %p1;\n";
    if (warm_l0_r) {
        ss << "  not.pred %p2, %p_bare; and.pred %p2, %p2, %p0;\n"
           << "  @%p2 mov.u64 %l0_rtag, %vpg; @%p2 mov.u64 %l0_rdelta, %delta;\n";
    }
    ss << "  @%p0 add.u64 %t3, %t0, %delta;\n"
       << "  @%p0 prefetch.global." << pf_lvl << " [%t3];\n";
}

// ============================================================================
// 5. Basic-Block Pointer-Chase Analyzer (for FLAT, R3 non-OoO, and Macro-Shards)
//    Detects:
//      (a) Self-recurrent pointer load in loop block: `ld rd, imm(rs1)` where rd == rs1
//      (b) Scaled-index pointer-chase in loop block:  `slli tmp, idx, S; add ptr, base, tmp; ld idx, off(ptr)`
//      (c) Intra-block two-level dependent pointer load: `ld rB, off1(rA); ...; ld/lw/flw _, off2(rB)` (gap >= 2)
// ============================================================================
struct BbPrefetchHint {
    int      after_insn_idx = -1; // Emit prefetch right after this instruction index
    uint32_t ptr_reg        = 0;  // Newly loaded pointer / index register
    uint32_t base_reg       = 0;  // 0 = direct pointer (ptr_reg + offset); >0 = base_reg + (ptr_reg << shift) + offset
    uint32_t shift          = 0;  // Left-shift for scaled-index recurrence (0..12)
    int64_t  offset         = 0;  // Byte offset for next hop
    bool     is_loop_recur  = false;
};

inline BbPrefetchHint analyze_bb_pointer_chase(const BasicBlock& bb, bool is_loop_block) {
    BbPrefetchHint best;
    const size_t n = bb.insns.size();
    if (n < 2) return best;

    struct ShiftInfo { uint32_t src = 0; uint32_t sh = 0; bool valid = false; };
    struct AddInfo   { uint32_t base = 0; uint32_t idx = 0; uint32_t sh = 0; bool valid = false; };
    ShiftInfo sh_info[32];
    AddInfo   add_info[32];

    uint32_t written_mask = 0;
    for (size_t i = 0; i < n; ++i) {
        uint32_t in = bb.insns[i].insn;
        uint32_t op = in & 0x7Fu, rd = (in >> 7) & 31u;
        if (rd != 0 && op != 0x23 && op != 0x27 && op != 0x63 && op != 0x0F && op != 0x73)
            written_mask |= (1u << rd);
    }

    for (size_t i = 0; i < n; ++i) {
        uint32_t in = bb.insns[i].insn;
        uint32_t op = in & 0x7Fu, rd = (in >> 7) & 31u, f3 = (in >> 12) & 7u;
        uint32_t rs1 = (in >> 15) & 31u, rs2 = (in >> 20) & 31u, f7 = (in >> 25) & 0x7Fu;

        if (op == 0x03 && rd != 0 && rd != 2) {
            int64_t imm = rv_imm_i(in);
            const size_t post_insns = (n > i + 1) ? (n - 1 - i) : 0;
            // (a) Self-recurrent pointer load: `ld rd, imm(rd)` in loop block with sufficient lead time!
            if (is_loop_block && f3 == 3 && rd == rs1 && post_insns >= 6) {
                best.after_insn_idx = (int)i;
                best.ptr_reg        = rd;
                best.base_reg       = 0;
                best.shift          = 0;
                best.offset         = imm;
                best.is_loop_recur  = true;
                return best;
            }
            // (b) Scaled-index pointer-chase: `ld/lwu idx, imm(base + (idx << S))` with sufficient lead time!
            if (is_loop_block && (f3 == 3 || f3 == 6) && post_insns >= 6 &&
                add_info[rs1].valid && add_info[rs1].idx == rd && add_info[rs1].base != 0 &&
                !(written_mask & (1u << add_info[rs1].base)))
            {
                best.after_insn_idx = (int)i;
                best.ptr_reg        = rd;
                best.base_reg       = add_info[rs1].base;
                best.shift          = add_info[rs1].sh;
                best.offset         = imm;
                best.is_loop_recur  = true;
                return best;
            }
            // (c) Intra-block two-level dependent pointer load: `ld rB, off1(rA); ...; load _, off2(rB)` (gap >= 4)
            if (f3 == 3 && best.after_insn_idx < 0) {
                for (size_t j = i + 1; j < n; ++j) {
                    uint32_t in2 = bb.insns[j].insn;
                    uint32_t op2 = in2 & 0x7Fu, rd2 = (in2 >> 7) & 31u, rs1_2 = (in2 >> 15) & 31u;
                    if ((op2 == 0x03 || op2 == 0x07) && rs1_2 == rd) {
                        if (j >= i + 4) {
                            best.after_insn_idx = (int)i;
                            best.ptr_reg        = rd;
                            best.base_reg       = 0;
                            best.shift          = 0;
                            best.offset         = rv_imm_i(in2);
                            best.is_loop_recur  = false;
                        }
                        break;
                    }
                    if (rd2 == rd && op2 != 0x23 && op2 != 0x27 && op2 != 0x63 && op2 != 0x0F) break;
                }
            }
        }

        if (rd != 0 && op != 0x23 && op != 0x27 && op != 0x63 && op != 0x0F) {
            sh_info[rd].valid  = false;
            add_info[rd].valid = false;
            if (op == 0x13 && f3 == 1 && rs1 != 0 && rs1 != 2) {
                uint32_t sh = (in >> 20) & 63u;
                if (sh <= 12u) { sh_info[rd] = {rs1, sh, true}; }
            } else if (op == 0x33 && f3 == 0 && f7 == 0) {
                if (sh_info[rs1].valid && rs2 != 0 && rs2 != 2)
                    add_info[rd] = {rs2, sh_info[rs1].src, sh_info[rs1].sh, true};
                else if (sh_info[rs2].valid && rs1 != 0 && rs1 != 2)
                    add_info[rd] = {rs1, sh_info[rs2].src, sh_info[rs2].sh, true};
            }
        }
    }
    return best;
}

// Compute speculative VA into %t0 from BbPrefetchHint and emit non-faulting prefetch!
inline void emit_bb_runahead_prefetch_ptx(
    std::ostringstream& ss,
    const BbPrefetchHint& h,
    bool smp_coherent,
    bool warm_l0_r)
{
    if (h.after_insn_idx < 0 || h.ptr_reg == 0) return;
    std::string pr = "%gx" + std::to_string(h.ptr_reg);
    if (h.base_reg == 0) {
        if (h.offset == 0) ss << "  mov.u64 %t0, " << pr << ";\n";
        else               ss << "  add.u64 %t0, " << pr << ", " << (uint64_t)h.offset << ";\n";
    } else {
        std::string br = "%gx" + std::to_string(h.base_reg);
        if (h.shift == 0) ss << "  add.u64 %t0, " << br << ", " << pr << ";\n";
        else              ss << "  shl.b64 %t0, " << pr << ", " << h.shift << "; add.u64 %t0, " << br << ", %t0;\n";
        if (h.offset != 0) ss << "  add.u64 %t0, %t0, " << (uint64_t)h.offset << ";\n";
    }
    emit_runahead_prefetch_from_t0_ptx(ss, smp_coherent, warm_l0_r && h.is_loop_recur);
}

} // namespace warp_dtlb
} // namespace apex
