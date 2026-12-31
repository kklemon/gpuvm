#pragma once

// ============================================================================
// Apex-PTX Unified General-Purpose Compiler Optimization Suite
// Drop-in extension for src/apex_cfg.hpp + src/apex_ptx_emitter.hpp
//
// ZERO benchmark-specific hacks, ZERO ELF symbol dependencies, ZERO ABI changes!
// Operates purely on apex::RegionInfo and emits the exact 7-param kernel_apex_jit
// with 100% exact Bare + Sv39/Sv48 + 256B Fine SMC + Interrupt + Instret semantics.
//
// Three Integrated General-Purpose Passes:
//   Pass 1 (OoO + Hyperblock + Vector Load Coalescing):
//     - Global Liveness (GPR+FPR) + KnownBits (alignment) + sext32 Dataflow
//     - Tiny Join-Block Tail-Duplication (exposes cross-block STLF)
//     - Multi-Arm Hyperblock Diamond If-Conversion (1-level & 2-level FP/INT)
//     - Speculative Non-Trapping Cross-Branch FP/SFU Fusion (exact live selp)
//     - SSA Micro-IR: ConstFold, AlgSimp, GVN/CSE, STLF, DRE, Cmp-Branch Fusion
//     - KnownBits-Proven Aligned Vector Load Coalescing (v2.f32 & v2.u64!)
//     - Data-Dependence DAG + Ampere sm_86 Software OoO List Scheduler (MLP+SFU)
//     - Precise-Exception Pre-Translation before stores (exact Bare/Sv39/SMC)
//   Pass 2 (Speculative Trap-Entry/Return Trace Fusion + LICM):
//     - Automatic stvec trap-handler discovery purely from RegionInfo CFG
//     - Register-resident hot S-CSRs (%c_stvec/%c_sscratch/%c_sepc/%c_scause/%c_stval)
//     - Speculative U-mode ecall -> stvec -> sret -> continuation trace fusion
//     - Symbolic CSR/GPR constant folding + dead trap-dispatch branch elimination
//     - Self-Loop LICM: hoisted S-mode DTLB+SMC translation + net sstatus folding
//     - RVWMO Store-Buffer Sinking with exact flush on every side/loop exit
//   Pass 3 (L1I Code Density: Tail Dedup + Parameterized Outlining + Leaf STLF):
//     - Multi-pass Tail-Block Deduplication (merges identical epilogues/ret-sites)
//     - CFG-only Function Component Discovery (no ELF symbol table needed!)
//     - LLVM MergeSimilarFunctions-style structural clustering + algebraic
//       canonicalization (shift-add re-multiplication, bitmask-commuting XOR,
//       canonical ALU/store scheduling, dead-scratch alpha-canonicalization)
//     - Embedded PTX .const .align 16 .u64 c_ptbl[...] (4-cycle LDC.64!)
//     - Sv39-relocatable PC-relative addressing + Leaf-Path STLF (%lf0..%lf3)
//     - Compacts >384-block repetitive regions down to Flat L1I-resident kernels!
// ============================================================================

#include "apex_cfg.hpp"
#include "apex_loop_opt.hpp"
#include "apex_ptx_emitter.hpp"
#include "apex_warp_turbo.hpp"
#include "apex_warp_dtlb.hpp"
#include "apex_narrow_ssa.hpp"
#include "apex_subwarp_spec.hpp"

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <map>
#include <queue>
#include <set>
#include <sstream>
#include <string>
#include <tuple>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace apex {
namespace r3 {

using namespace gpuvm;

// ============================================================================
// Section 1: Configuration, Stats, and Dispatch Artifacts
// ============================================================================
struct R3OptConfig {
    bool     enable_ooo_ir       = true;  // Pass 1: SSA + If-Conv + v2.f32/v2.u64 + DAG OoO + Spec FP Fuse
    bool     enable_ifcvt        = true;
    bool     enable_taildup      = true;
    bool     enable_vec_load     = true;
    bool     enable_spec_fp_fuse = true;
    bool     enable_ooo_sched    = true;
    bool     enable_trap_fusion  = true;  // Pass 2: Speculative U-ecall->stvec->sret Trace Fusion + LICM
    bool     enable_trap_licm    = true;
    bool     enable_trap_sink    = true;
    bool     enable_outlining    = true;  // Pass 3: Tail Dedup + Parameterized Structural Outlining (.const)
    bool     enable_leaf_stlf    = true;  // Pass 3b: Leaf-Path STLF (%lf0..%lf3)
    uint32_t flat_block_limit    = 384;   // Max effective blocks for Flat kernel
    uint32_t ooo_max_blocks      = 384;   // Max effective blocks for Pass 1 OoO
};

struct R3OptStats {
    uint32_t orig_blocks          = 0;
    uint32_t effective_blocks     = 0;
    uint32_t ooo_blocks           = 0;
    uint32_t hyperblocks          = 0;
    uint32_t tail_dups            = 0;
    uint32_t vec_f32_loads        = 0;
    uint32_t vec_u64_loads        = 0;
    uint32_t spec_fp_fuses        = 0;
    uint32_t fused_trap_traces    = 0;
    uint32_t licm_trap_loops      = 0;
    uint32_t sunk_trap_stores     = 0;
    uint32_t folded_trap_branches = 0;
    uint32_t tail_dedup_saved     = 0;
    uint32_t outlined_clusters    = 0;
    uint32_t outlined_funcs       = 0;
    uint32_t param_rows           = 0;
    uint32_t leaf_stlf_templates  = 0;
    uint32_t mem_groups           = 0;
    uint32_t jt_size              = 0;
    bool     reg_resident_csrs    = false;
    bool     used_r3_flat         = false;
};

struct R3DispatchArtifacts {
    std::vector<uint64_t> smem_ht_image;               // SMEM_HT_SIZE u64 entries
    std::vector<std::pair<uint64_t, uint32_t>> slots;  // (phys_pc, packed_block_id)
    std::vector<uint64_t> param_table;                 // Relocatable c_ptbl contents (uploaded via cuModuleGetGlobal)
    bool                  has_ptbl = false;
};

// Shared helpers
static inline void rv_reg_rw(uint32_t insn, uint32_t& g_rd, uint32_t& g_wr, uint32_t& f_rd, uint32_t& f_wr) {
    g_rd = g_wr = f_rd = f_wr = 0;
    uint32_t op = insn & 0x7Fu, rd = (insn >> 7) & 31u, f7 = (insn >> 25) & 0x7Fu;
    uint32_t rs1 = (insn >> 15) & 31u, rs2 = (insn >> 20) & 31u, rs3 = (insn >> 27) & 31u;
    switch (op) {
        case 0x37: case 0x17: case 0x6F: g_wr |= (1u << rd); break;
        case 0x67: case 0x03: case 0x13: case 0x1B: g_rd |= (1u << rs1); g_wr |= (1u << rd); break;
        case 0x63: case 0x23: g_rd |= (1u << rs1) | (1u << rs2); break;
        case 0x33: case 0x3B: case 0x2F: g_rd |= (1u << rs1) | (1u << rs2); g_wr |= (1u << rd); break;
        case 0x07: {
            uint32_t f3 = (insn >> 12) & 7u;
            g_rd |= (1u << rs1);
            if (f3 == 2u || f3 == 3u) f_wr |= (1u << rd);
            break;
        }
        case 0x27: {
            uint32_t f3 = (insn >> 12) & 7u;
            g_rd |= (1u << rs1);
            if (f3 == 2u || f3 == 3u) f_rd |= (1u << rs2);
            break;
        }
        case 0x57: {
            rvv::RvvJitDesc vd;
            if (rvv::classify_rvv_jit(insn, vd)) {
                if (vd.kind == rvv::RvvJitKind::VSETVLI) { g_rd |= (1u << vd.vs1); g_wr |= (1u << vd.vd); }
                else if (vd.kind == rvv::RvvJitKind::VSETIVLI || vd.kind == rvv::RvvJitKind::VMV_X_S) g_wr |= (1u << vd.vd);
                else if (vd.kind == rvv::RvvJitKind::VMV_S_X || (vd.kind == rvv::RvvJitKind::WARP_IALU && vd.src_kind == 1u)) g_rd |= (1u << vd.vs1);
                else if (vd.kind == rvv::RvvJitKind::VFMV_F_S) f_wr |= (1u << vd.vd);
                else if (vd.kind == rvv::RvvJitKind::VFMV_S_F || (vd.kind == rvv::RvvJitKind::WARP_FALU && vd.src_kind == 1u)) f_rd |= (1u << vd.vs1);
            }
            break;
        }
        case 0x43: case 0x47: case 0x4B: case 0x4F:
            f_rd |= (1u << rs1) | (1u << rs2) | (1u << rs3); f_wr |= (1u << rd); break;
        case 0x53:
            if (f7 == 0x50 || f7 == 0x51) { f_rd |= (1u << rs1) | (1u << rs2); g_wr |= (1u << rd); }
            else if (f7 == 0x60 || f7 == 0x61 || f7 == 0x70 || f7 == 0x71) { f_rd |= (1u << rs1); g_wr |= (1u << rd); }
            else if (f7 == 0x68 || f7 == 0x69 || f7 == 0x78 || f7 == 0x79) { g_rd |= (1u << rs1); f_wr |= (1u << rd); }
            else if (f7 == 0x2C || f7 == 0x2D || f7 == 0x20 || f7 == 0x21) { f_rd |= (1u << rs1); f_wr |= (1u << rd); }
            else { f_rd |= (1u << rs1) | (1u << rs2); f_wr |= (1u << rd); }
            break;
        case 0x73:
            if (insn != 0x00000073u && insn != 0x10200073u && !is_sfence_vma(insn)) {
                uint32_t f3 = (insn >> 12) & 7u;
                if ((f3 & 4u) == 0) g_rd |= (1u << rs1);
                g_wr |= (1u << rd);
            }
            break;
        default: break;
    }
    g_rd &= ~1u; g_wr &= ~1u;
}

static inline bool is_ret_insn(uint32_t insn) {
    return ((insn & 0x7Fu) == 0x67u) && (((insn >> 7) & 31u) == 0u) &&
           (((insn >> 15) & 31u) == 1u) && (rv_imm_i(insn) == 0);
}

static inline bool is_pure_ooo_non_mem(uint32_t insn, bool fp32_native) {
    uint32_t op = insn & 0x7Fu, f3 = (insn >> 12) & 7u, f7 = (insn >> 25) & 0x7Fu;
    switch (op) {
        case 0x37: case 0x17: case 0x13: case 0x1B: return true;
        case 0x33:
            if (f7 == 0x01) return (f3 == 0 || f3 >= 4); // mul/div/rem (mulh stays in-order)
            return true;
        case 0x3B: return true;
        case 0x43: case 0x47: case 0x4B: case 0x4F:
            return fp32_native && (((insn >> 25) & 3u) == 0u);
        case 0x53:
            if (!fp32_native) return false;
            return (f7 == 0x00 || f7 == 0x04 || f7 == 0x08 || f7 == 0x0C || f7 == 0x2C ||
                    f7 == 0x10 || f7 == 0x50 || f7 == 0x60 || f7 == 0x68 || f7 == 0x70 || f7 == 0x78);
        default: return false;
    }
}

static inline bool is_ooo_supported_insn(uint32_t insn, bool fp32_native) {
    if (is_pure_ooo_non_mem(insn, fp32_native)) return true;
    uint32_t op = insn & 0x7Fu, f3 = (insn >> 12) & 7u;
    if (op == 0x03 || op == 0x23) return true;
    if (op == 0x07 && fp32_native && f3 == 2) return true;
    if (op == 0x27 && fp32_native && (f3 == 2 || f3 == 3)) return true;
    if (op == 0x63 || op == 0x6F || op == 0x67) return true;
    return false;
}

// ============================================================================
// Section 2: Pass 3 — CFG-Only Tail Dedup + Parameterized Structural Outlining
// ============================================================================
static constexpr uint32_t R3_PARAM_STRIDE  = 16;   // 16 x u64 = 128B per row
static constexpr uint32_t R3_MAX_CONST_ROWS = 512; // 64 KB hardware .const bank

enum OutIrKind : uint8_t {
    OIR_OP_IMM,   // sub: 0=add,1=xor,2=or,3=and,4=shl,5=shr_u,6=shr_s,7=mul,8=addw,9=shlw,10=shrw_u,11=shrw_s,12=mov_c,13=pc_rel_add
    OIR_OP_RR,    // sub: 0=add,1=sub,2=xor,3=or,4=and,7=mul
    OIR_LOAD,     // sub: f3
    OIR_STORE,    // sub: f3
    OIR_BR,       // sub: f3, rd: narrow32, flag1: t_loc, flag2: f_loc, proven_s2_imm
    OIR_JMP,      // flag1: t_loc
    OIR_JALR,     // rd=1, rs1, p_idx = ret_pc_delta from func entry, t_id = ret_canon_bid
    OIR_INSTRET   // p_idx = count
};

struct OutIrOp {
    OutIrKind kind = OIR_INSTRET;
    uint32_t  sub = 0, rd = 0, rs1 = 0, rs2 = 0;
    bool      flag1 = false, flag2 = false;
    int32_t   t_id = -1, f_id = -1;
    int32_t   p_idx = -1;
    int32_t   p_idx2 = -1; // optional second param (e.g. pc_delta to external target!)
    bool      s2_imm = false;
    uint32_t  orig_off = 0;
    uint32_t  insns_before = 0;
};

struct OutIrBlock {
    uint32_t orig_bid = 0;
    uint32_t entry_off = 0; // byte offset from function start_pc
    std::vector<OutIrOp> ops;
};

struct OutLiftedFunc {
    uint32_t entry_bid = 0;
    uint64_t entry_pc  = 0;
    bool     crosses_page = false;
    std::vector<uint32_t> member_bids;
    std::vector<OutIrBlock> ir_blocks;
    std::vector<uint64_t> raw_params;
    std::string sig;
    bool eligible = false;
};

struct OutParamTemplate {
    uint32_t tmpl_id = 0;
    OutLiftedFunc proto;
    std::vector<uint32_t> func_indices;
    std::vector<bool>     is_varying;
    std::vector<uint64_t> lit_val;
    std::vector<uint32_t> slot_idx;
    uint32_t num_slots = 0;
    int32_t  jt_idx = -1;
    // Leaf-Path STLF auto-detection
    bool     has_leaf_stlf = false;
    int32_t  leaf_epi_bid = -1;
    std::vector<std::pair<int64_t, uint32_t>> saved_sp_regs; // (sp_offset, rv_reg)
};

struct OutlinePlan {
    std::vector<uint32_t> canon_id;         // bid -> canonical bid (Tail Dedup)
    std::vector<int32_t>  bid_to_tmpl;      // bid -> tmpl_id (or -1)
    std::vector<uint32_t> bid_to_prow;      // bid -> param row index
    std::vector<uint8_t>  bid_omitted;      // 1 = headless partial fragment omitted from R3-FLAT
    std::vector<OutParamTemplate> templates;
    std::vector<uint64_t> param_table;      // [param_rows * R3_PARAM_STRIDE]
    uint32_t param_rows       = 0;
    uint32_t tail_dedup_saved = 0;
    uint32_t outlined_funcs   = 0;
    uint32_t effective_blocks = 0;
    bool     has_outlining    = false;

    // Compact Jump Table entries:
    //   value < 0x40000000u  -> canonical block ID `L_blk_<v>`
    //   value >= 0x40000000u -> template entry `L_tmpl_<v & 0x3FFFFFFF>_0`
    std::vector<uint32_t> jt_targets;
    std::vector<int32_t>  bid_to_jt_idx;    // bid -> jt_idx (or -1)
    std::unordered_set<int32_t> leaf_epi_bids;
};

// Multi-pass Tail-Block Deduplication + CFG-only Function Outlining Analysis
inline OutlinePlan analyze_cfg_outlining(const RegionInfo& reg, const R3OptConfig& rcfg) {
    OutlinePlan plan;
    const size_t NB = reg.blocks.size();
    plan.canon_id.resize(NB);
    plan.bid_to_tmpl.assign(NB, -1);
    plan.bid_to_prow.assign(NB, 0);
    plan.bid_omitted.assign(NB, 0);
    plan.bid_to_jt_idx.assign(NB, -1);
    for (size_t i = 0; i < NB; ++i) plan.canon_id[i] = (uint32_t)i;

    if (!rcfg.enable_outlining || NB < 4) {
        plan.effective_blocks = (uint32_t)NB;
        for (const auto& bb : reg.blocks) {
            if (bb.jt_idx >= 0) {
                plan.bid_to_jt_idx[bb.id] = (int32_t)plan.jt_targets.size();
                plan.jt_targets.push_back(bb.id);
            }
        }
        return plan;
    }

    // Step 3a: Multi-pass Tail-Block Deduplication (merges identical `ret` epilogues & return sites!)
    // A block is dedup-eligible if:
    //   - No AUIPC (PC-relative), no cross-page insn, no CSR/ECALL/SRET/SFENCE
    //   - Ends in `ret` (JALR x0, x1, 0), OR ends in FALLTHROUGH/JAL x0 targeting an already-canonical block
    //     on the same 4KB page? Wait: for exact `%pc` on bail, a fallthrough block that jumps to a canonical
    //     `ret` epilogue only needs exact `%pc` if it has a memory op; if it has NO memory op, it can NEVER fault!
    //   - And for `ret` epilogues themselves, all instructions have identical `off` from `bb.start_pc`, so as long
    //     as callers update `%pc` to `bb.start_pc` (which our static jump emitter does!), `%pc + off` is 100% exact!
    for (int pass = 0; pass < 3; ++pass) {
        std::unordered_map<std::string, uint32_t> sig_map;
        uint32_t newly_merged = 0;
        for (size_t i = 0; i < NB; ++i) {
            if (plan.canon_id[i] != i) continue;
            const auto& bb = reg.blocks[i];
            if (bb.insns.empty() || bb.crosses_page_insn || bb.has_rvv) continue;
            bool ok = true;
            bool has_mem = false;
            for (const auto& d : bb.insns) {
                uint32_t op = d.insn & 0x7Fu;
                if (op == 0x17 || op == 0x73 || op == 0x2F || op == 0x63) { ok = false; break; }
                if (op == 0x03 || op == 0x23 || op == 0x07 || op == 0x27) has_mem = true;
            }
            if (!ok) continue;

            std::ostringstream key;
            if (bb.term == TermKind::JALR && is_ret_insn(bb.insns.back().insn)) {
                key << "RET:";
            } else if (!has_mem && bb.term == TermKind::FALLTHROUGH) {
                auto it = reg.pc_to_bid.find(bb.end_pc);
                if (it == reg.pc_to_bid.end()) continue;
                uint32_t succ_c = plan.canon_id[it->second];
                // Only merge pure non-mem fallthrough into a deduplicated/ret tail!
                if (!(reg.blocks[succ_c].term == TermKind::JALR && is_ret_insn(reg.blocks[succ_c].insns.back().insn)))
                    continue;
                key << "FT:" << succ_c << ":";
            } else {
                continue;
            }
            for (const auto& d : bb.insns) key << d.insn << "," << d.ilen << ";";
            std::string ks = key.str();
            auto it = sig_map.find(ks);
            if (it == sig_map.end()) {
                sig_map[ks] = (uint32_t)i;
            } else {
                plan.canon_id[i] = it->second;
                plan.tail_dedup_saved++;
                newly_merged++;
            }
        }
        if (newly_merged == 0) break;
    }

    // Count how many distinct blocks target each canonical block (identifies shared tail blocks!)
    std::vector<uint32_t> canon_ref_cnt(NB, 0);
    for (size_t i = 0; i < NB; ++i) {
        if (plan.canon_id[i] != i) canon_ref_cnt[plan.canon_id[i]]++;
    }

    // Compute per-block `kill_before_read` & `read_before_kill` for dead-constant pruning
    std::vector<uint32_t> blk_kill_before_read(NB, 0), blk_read_before_kill(NB, 0);
    for (size_t i = 0; i < NB; ++i) {
        uint32_t rbk = 0, kbr = 0;
        for (const auto& d : reg.blocks[i].insns) {
            uint32_t gr, gw, fr, fw;
            rv_reg_rw(d.insn, gr, gw, fr, fw);
            rbk |= (gr & ~kbr);
            kbr |= (gw & ~rbk);
        }
        blk_kill_before_read[i] = kbr;
        blk_read_before_kill[i] = rbk;
    }

    // Step 3b: CFG-Only Function Component Discovery (ZERO ELF symbols!)
    // Distinguish TRUE function entries from internal branch targets that arrived in `seed_pcs`
    // via runtime profiling: a true function entry has static intra-function in_degree == 0
    // (or is a direct call `JAL rd!=0` target) and is NOT a deduplicated shared tail block!
    std::vector<uint8_t> is_shared_tail(NB, 0);
    for (size_t i = 0; i < NB; ++i) {
        if (canon_ref_cnt[i] >= 1) is_shared_tail[i] = 1;
    }

    std::vector<uint32_t> static_in_deg(NB, 0);
    std::vector<uint8_t>  is_direct_call_tgt(NB, 0);
    for (size_t i = 0; i < NB; ++i) {
        if (plan.canon_id[i] != i) continue;
        const auto& bb = reg.blocks[i];
        auto add_edge = [&](uint64_t pc, bool is_call) {
            auto it = reg.pc_to_bid.find(pc);
            if (it == reg.pc_to_bid.end()) return;
            uint32_t v = plan.canon_id[it->second];
            if (is_call) is_direct_call_tgt[v] = 1;
            else         static_in_deg[v]++;
        };
        if (bb.term == TermKind::FALLTHROUGH || bb.term == TermKind::BRANCH) add_edge(bb.end_pc, false);
        if (bb.term == TermKind::BRANCH) add_edge(bb.target_pc, false);
        if (bb.term == TermKind::JAL) {
            uint32_t rd = (bb.insns.back().insn >> 7) & 31u;
            add_edge(bb.target_pc, rd != 0);
        }
    }

    std::vector<uint8_t> is_cand_entry(NB, 0);
    for (size_t i = 0; i < NB; ++i) {
        if (plan.canon_id[i] != i || is_shared_tail[i]) continue;
        const auto& bb = reg.blocks[i];
        if (bb.insns.empty()) continue;
        if (bb.term == TermKind::JALR && is_ret_insn(bb.insns.back().insn)) continue;
        if (static_in_deg[i] == 0 || is_direct_call_tgt[i]) {
            is_cand_entry[i] = 1;
        }
    }

    // Extract private CFG component for each candidate entry E
    struct FuncComp {
        uint32_t entry_bid;
        std::vector<uint32_t> member_bids;
    };
    std::vector<FuncComp> comps;
    std::vector<int32_t> owner(NB, -1);

    for (size_t e = 0; e < NB; ++e) {
        if (!is_cand_entry[e] || owner[e] >= 0) continue;
        std::vector<uint32_t> members;
        std::unordered_set<uint32_t> vis;
        std::queue<uint32_t> q;
        q.push((uint32_t)e);
        vis.insert((uint32_t)e);
        bool valid = true;

        while (!q.empty()) {
            uint32_t u = q.front(); q.pop();
            if (members.size() >= 48) { valid = false; break; }
            members.push_back(u);
            const auto& bb = reg.blocks[u];

            auto try_visit = [&](uint64_t pc) {
                auto it = reg.pc_to_bid.find(pc);
                if (it == reg.pc_to_bid.end()) return;
                uint32_t v = plan.canon_id[it->second];
                if (v == e) return; // self-loop back to entry
                if (is_shared_tail[v]) return; // external shared epilogue/ret-site!
                if (is_cand_entry[v]) return;  // another function entry!
                if (owner[v] >= 0) { valid = false; return; }
                // Must stay on same 4KB page or contiguous function range within 2KB of entry
                if (reg.blocks[v].start_pc < reg.blocks[e].start_pc ||
                    reg.blocks[v].start_pc > reg.blocks[e].start_pc + 2048ULL) return;
                if (vis.insert(v).second) q.push(v);
            };

            if (bb.term == TermKind::FALLTHROUGH) {
                try_visit(bb.end_pc);
            } else if (bb.term == TermKind::BRANCH) {
                try_visit(bb.end_pc);
                try_visit(bb.target_pc);
            } else if (bb.term == TermKind::JAL) {
                uint32_t rd = (bb.insns.back().insn >> 7) & 31u;
                if (rd == 0) try_visit(bb.target_pc); // intra-function jump only, NOT direct call!
            }
        }
        // Only outline multi-block or substantial (>= 3 blocks) function components
        if (valid && members.size() >= 3) {
            // Sort members by PC ascending (entry first!) for canonical DFS order
            std::sort(members.begin() + 1, members.end(), [&](uint32_t a, uint32_t b) {
                return reg.blocks[a].start_pc < reg.blocks[b].start_pc;
            });
            // Internal blocks may be profiled seeds (from runtime branch profiling);
            // `comp_valid` below guarantees zero external static edges enter non-entry members!
            int32_t cid = (int32_t)comps.size();
            for (uint32_t m : members) owner[m] = cid;
            comps.push_back({(uint32_t)e, std::move(members)});
        }
    }

    // Double-check no outside block jumps into any non-entry member of any component
    std::vector<uint8_t> comp_valid(comps.size(), 1);
    for (size_t i = 0; i < NB; ++i) {
        if (plan.canon_id[i] != i) continue;
        int32_t my_c = owner[i];
        const auto& bb = reg.blocks[i];
        auto chk_edge = [&](uint64_t pc) {
            auto it = reg.pc_to_bid.find(pc);
            if (it == reg.pc_to_bid.end()) return;
            uint32_t v = plan.canon_id[it->second];
            int32_t vc = owner[v];
            if (vc >= 0 && vc != my_c && v != comps[vc].entry_bid) {
                comp_valid[vc] = 0;
            }
        };
        if (bb.term == TermKind::FALLTHROUGH || bb.term == TermKind::BRANCH) chk_edge(bb.end_pc);
        if (bb.term == TermKind::BRANCH || bb.term == TermKind::JAL) chk_edge(bb.target_pc);
    }

    // Step 3c: Lift each valid component into canonical Parameterized IR!
    auto lift_comp = [&](const FuncComp& fc) -> OutLiftedFunc {
        OutLiftedFunc lf;
        lf.entry_bid   = fc.entry_bid;
        lf.entry_pc    = reg.blocks[fc.entry_bid].start_pc;
        lf.member_bids = fc.member_bids;

        // Allow 4KB-page-straddling functions to outline cleanly (guarded by @!%p_bare at template entry!)
        uint64_t entry_pg = reg.blocks[fc.entry_bid].page_base;
        std::unordered_set<uint32_t> member_set(fc.member_bids.begin(), fc.member_bids.end());
        for (uint32_t mb : fc.member_bids) {
            if (reg.blocks[mb].page_base != entry_pg) lf.crosses_page = true;
            if (reg.blocks[mb].crosses_page_insn) lf.crosses_page = true;
        }

        // Coalesce trivial `A --FALLTHROUGH--> B` chains (where `static_in_deg[B] == 1`) created
        // when runtime profiling feeds a mid-block PC into `seed_pcs`! 100% sound because `comp_valid`
        // guarantees zero external edges and `static_in_deg[B] == 1` guarantees only `A` enters `B`.
        std::unordered_set<uint32_t> is_ft_cont;
        for (uint32_t u : fc.member_bids) {
            const auto& bu = reg.blocks[u];
            if (bu.term == TermKind::FALLTHROUGH) {
                auto it = reg.pc_to_bid.find(bu.end_pc);
                if (it != reg.pc_to_bid.end()) {
                    uint32_t v = plan.canon_id[it->second];
                    if (v != fc.entry_bid && member_set.count(v) && static_in_deg[v] == 1)
                        is_ft_cont.insert(v);
                }
            }
        }
        struct CoalescedBlk {
            uint32_t head_bid;
            uint64_t start_pc;
            uint64_t end_pc;
            std::vector<DecInsn> insns;
        };
        std::vector<CoalescedBlk> cblks;
        std::unordered_map<uint32_t, int32_t> bid_to_local;
        for (uint32_t u : fc.member_bids) {
            if (is_ft_cont.count(u)) continue;
            CoalescedBlk cb;
            cb.head_bid = u;
            cb.start_pc = reg.blocks[u].start_pc;
            uint32_t cur = u;
            std::unordered_set<uint32_t> cvis;
            while (true) {
                cvis.insert(cur);
                const auto& bcur = reg.blocks[cur];
                for (auto d : bcur.insns) {
                    d.off = (uint32_t)(d.phys_pc - cb.start_pc);
                    cb.insns.push_back(d);
                }
                cb.end_pc = bcur.end_pc;
                if (bcur.term != TermKind::FALLTHROUGH) break;
                auto it = reg.pc_to_bid.find(bcur.end_pc);
                if (it == reg.pc_to_bid.end()) break;
                uint32_t nxt = plan.canon_id[it->second];
                if (!is_ft_cont.count(nxt) || cvis.count(nxt)) break;
                cur = nxt;
            }
            bid_to_local[u] = (int32_t)cblks.size();
            cblks.push_back(std::move(cb));
        }
        if (cblks.size() < 3 || cblks.size() > 16) return lf;

        auto add_param = [&](uint64_t v) -> int32_t {
            int32_t idx = (int32_t)lf.raw_params.size();
            lf.raw_params.push_back(v);
            return idx;
        };

        for (size_t li = 0; li < cblks.size(); ++li) {
            const auto& bb = cblks[li];
            OutIrBlock ib;
            ib.orig_bid  = bb.head_bid;
            ib.entry_off = (uint32_t)(bb.start_pc - lf.entry_pc);

            bool is_c[32] = {}, dirty_c[32] = {}, is_pcrel[32] = {};
            uint64_t cval[32] = {};
            is_c[0] = true;

            // Linear shift-add re-multiplication tracking (`x * K` mod 2^64)
            bool has_lin[32] = {}; uint32_t lin_base[32] = {}; uint64_t lin_coeff[32] = {};
            int32_t lin_op_idx[32] = {}; uint32_t lin_steps[32] = {};
            auto init_lin = [&](uint32_t r) {
                if (r && !has_lin[r]) { has_lin[r] = true; lin_base[r] = r; lin_coeff[r] = 1; lin_op_idx[r] = -1; lin_steps[r] = 0; }
            };
            auto kill_lin_dep = [&](uint32_t wr) {
                for (uint32_t k = 1; k < 32; ++k) if (has_lin[k] && lin_base[k] == wr) has_lin[k] = false;
            };
            auto flush_c = [&](uint32_t r) {
                if (r && dirty_c[r]) {
                    if (is_pcrel[r]) {
                        int32_t pid = add_param(cval[r] - lf.entry_pc);
                        ib.ops.push_back({OIR_OP_IMM, 13, r, 0, 0, false, false, -1, -1, pid, -1, false, 0, 0});
                    } else {
                        int32_t pid = add_param(cval[r]);
                        ib.ops.push_back({OIR_OP_IMM, 12, r, 0, 0, false, false, -1, -1, pid, -1, false, 0, 0});
                    }
                    dirty_c[r] = false;
                }
            };
            auto kill_r = [&](uint32_t r) {
                if (r) { is_c[r] = dirty_c[r] = is_pcrel[r] = false; has_lin[r] = false; kill_lin_dep(r); }
            };
            auto set_c = [&](uint32_t r, uint64_t v, bool pcrel = false) {
                if (r) { is_c[r] = dirty_c[r] = true; is_pcrel[r] = pcrel; cval[r] = v; has_lin[r] = false; kill_lin_dep(r); }
            };
            auto emit_tgt_ref = [&](uint64_t tpc, bool& is_loc, int32_t& tid, int32_t& delta_pid) -> bool {
                auto it = reg.pc_to_bid.find(tpc);
                if (it == reg.pc_to_bid.end()) return false;
                uint32_t cid = plan.canon_id[it->second];
                auto lit = bid_to_local.find(cid);
                if (lit != bid_to_local.end()) {
                    is_loc = true; tid = lit->second; delta_pid = -1;
                } else {
                    if (reg.blocks[it->second].page_base != entry_pg) lf.crosses_page = true;
                    is_loc = false; tid = (int32_t)cid;
                    delta_pid = add_param(tpc - lf.entry_pc);
                }
                return true;
            };

            bool term = false;
            for (size_t i = 0; i < bb.insns.size(); ++i) {
                const auto& d = bb.insns[i];
                uint32_t insn = d.insn, op = insn & 0x7Fu, rd = (insn >> 7) & 31u;
                uint32_t f3 = (insn >> 12) & 7u, rs1 = (insn >> 15) & 31u, rs2 = (insn >> 20) & 31u, f7 = (insn >> 25) & 0x7Fu;
                uint64_t npc = d.phys_pc + d.ilen;

                switch (op) {
                    case 0x37: if (rd) { if (rd == 2) return lf; set_c(rd, (uint64_t)rv_imm_u(insn), false); } break;
                    case 0x17: if (rd) { if (rd == 2) return lf; set_c(rd, (uint64_t)((int64_t)d.phys_pc + rv_imm_u(insn)), true); } break;
                    case 0x13: {
                        int64_t imm = rv_imm_i(insn); uint32_t sh = (insn >> 20) & 63u;
                        if (rd == 0) break;
                        if (is_c[rs1]) {
                            if (is_pcrel[rs1] && f3 != 0) { flush_c(rs1); }
                            else {
                                uint64_t a = cval[rs1], res = 0;
                                switch (f3) {
                                    case 0: res = a + (uint64_t)imm; break;
                                    case 4: res = a ^ (uint64_t)imm; break;
                                    case 6: res = a | (uint64_t)imm; break;
                                    case 7: res = a & (uint64_t)imm; break;
                                    case 1: res = a << sh; break;
                                    case 5: res = ((insn >> 30) & 1u) ? (uint64_t)((int64_t)a >> sh) : (a >> sh); break;
                                    default: return lf;
                                }
                                set_c(rd, res, is_pcrel[rs1]); break;
                            }
                        }
                        uint32_t sub = 0; uint64_t kv = (uint64_t)imm;
                        switch (f3) {
                            case 0: sub = 0; break; case 4: sub = 1; break; case 6: sub = 2; break; case 7: sub = 3; break;
                            case 1: sub = 4; kv = sh; break;
                            case 5: sub = ((insn >> 30) & 1u) ? 6 : 5; kv = sh; break;
                            default: return lf;
                        }
                        bool s1_lin_ok = (f3 == 1 && sh > 0 && sh < 63 && (rd != rs1 || (has_lin[rs1] && lin_base[rs1] != rd)));
                        uint32_t prev_base = 0; uint64_t prev_coeff = 0; uint32_t prev_steps = 0; int32_t prev_oidx = -1;
                        if (s1_lin_ok) {
                            init_lin(rs1);
                            prev_base = lin_base[rs1]; prev_coeff = lin_coeff[rs1]; prev_steps = lin_steps[rs1];
                            if (rd == rs1) prev_oidx = lin_op_idx[rs1];
                        }
                        int32_t cur_op_i = (int32_t)ib.ops.size();
                        if (s1_lin_ok && rd == rs1 && prev_oidx >= 0 && prev_base != rd) {
                            ib.ops[prev_oidx].kind = OIR_INSTRET; ib.ops[prev_oidx].p_idx = -2;
                            int32_t mpid = add_param(prev_coeff << sh);
                            ib.ops.push_back({OIR_OP_IMM, 7, rd, prev_base, 0, false, false, -1, -1, mpid, -1, false, d.off, (uint32_t)i});
                        } else {
                            int32_t pid = add_param(kv);
                            ib.ops.push_back({OIR_OP_IMM, sub, rd, rs1, 0, false, false, -1, -1, pid, -1, false, d.off, (uint32_t)i});
                        }
                        kill_r(rd);
                        if (s1_lin_ok && prev_base != rd) {
                            has_lin[rd] = true; lin_base[rd] = prev_base; lin_coeff[rd] = prev_coeff << sh;
                            lin_op_idx[rd] = cur_op_i; lin_steps[rd] = prev_steps + 1;
                        }
                        break;
                    }
                    case 0x1B: {
                        int64_t imm = rv_imm_i(insn); uint32_t sh = (insn >> 20) & 31u;
                        if (rd == 0) break;
                        if (is_c[rs1]) return lf;
                        uint32_t sub = (f3 == 0) ? 8 : (f3 == 1) ? 9 : (((insn >> 30) & 1u) ? 11 : 10);
                        int32_t pid = add_param((f3 == 0) ? (uint64_t)(uint32_t)imm : (uint64_t)sh);
                        ib.ops.push_back({OIR_OP_IMM, sub, rd, rs1, 0, false, false, -1, -1, pid, -1, false, d.off, (uint32_t)i});
                        kill_r(rd); break;
                    }
                    case 0x33: {
                        if (rd == 0) break;
                        if (is_c[rs1] && is_c[rs2]) return lf;
                        if (f7 == 0x20 && f3 == 0 && is_c[rs2] && !is_c[rs1] && !is_pcrel[rs2]) {
                            int32_t pid = add_param((uint64_t)(-(int64_t)cval[rs2]));
                            ib.ops.push_back({OIR_OP_IMM, 0, rd, rs1, 0, false, false, -1, -1, pid, -1, false, d.off, (uint32_t)i});
                            kill_r(rd); break;
                        }
                        bool comm = (f7 == 0 && (f3 == 0 || f3 == 4 || f3 == 6 || f3 == 7)) || (f7 == 1 && f3 == 0);
                        if (comm && ((is_c[rs1] && !is_pcrel[rs1]) || (is_c[rs2] && !is_pcrel[rs2]))) {
                            uint32_t rreg = (is_c[rs2] && !is_pcrel[rs2]) ? rs1 : rs2;
                            uint64_t kv   = (is_c[rs2] && !is_pcrel[rs2]) ? cval[rs2] : cval[rs1];
                            uint32_t sub = (f7 == 1) ? 7 : (f3 == 0 ? 0 : f3 == 4 ? 1 : f3 == 6 ? 2 : 3);
                            int32_t pid = add_param(kv);
                            ib.ops.push_back({OIR_OP_IMM, sub, rd, rreg, 0, false, false, -1, -1, pid, -1, false, d.off, (uint32_t)i});
                            kill_r(rd); break;
                        }
                        flush_c(rs1); flush_c(rs2);
                        uint32_t sub = 99;
                        if (f7 == 0) sub = (f3 == 0 ? 0 : f3 == 4 ? 2 : f3 == 6 ? 3 : f3 == 7 ? 4 : 99);
                        else if (f7 == 0x20 && f3 == 0) sub = 1;
                        else if (f7 == 1 && f3 == 0) sub = 7;
                        if (sub == 99) return lf;

                        if (sub == 0 || sub == 1) {
                            init_lin(rs1); init_lin(rs2);
                            if (has_lin[rs1] && has_lin[rs2] && lin_base[rs1] == lin_base[rs2] &&
                                (lin_steps[rs1] + lin_steps[rs2] >= 1) && lin_base[rs1] != 0) {
                                uint32_t base = lin_base[rs1];
                                uint64_t new_c = (sub == 0) ? (lin_coeff[rs1] + lin_coeff[rs2]) : (lin_coeff[rs1] - lin_coeff[rs2]);
                                uint32_t new_st = lin_steps[rs1] + lin_steps[rs2] + 1;
                                int32_t d1 = (lin_op_idx[rs1] >= 0 && rs1 == rd) ? lin_op_idx[rs1] : -1;
                                int32_t d2 = (lin_op_idx[rs2] >= 0 && rs2 == rd) ? lin_op_idx[rs2] : -1;
                                if (d1 >= 0) { ib.ops[d1].kind = OIR_INSTRET; ib.ops[d1].p_idx = -2; }
                                if (d2 >= 0) { ib.ops[d2].kind = OIR_INSTRET; ib.ops[d2].p_idx = -2; }
                                int32_t pid = add_param(new_c);
                                int32_t cur_op_i = (int32_t)ib.ops.size();
                                ib.ops.push_back({OIR_OP_IMM, 7, rd, base, 0, false, false, -1, -1, pid, -1, false, d.off, (uint32_t)i});
                                kill_r(rd);
                                if (base != rd) {
                                    has_lin[rd] = true; lin_base[rd] = base; lin_coeff[rd] = new_c;
                                    lin_op_idx[rd] = cur_op_i; lin_steps[rd] = new_st;
                                }
                                break;
                            }
                        }
                        uint32_t a1 = rs1, a2 = rs2;
                        if (comm && a1 > a2) std::swap(a1, a2);
                        ib.ops.push_back({OIR_OP_RR, sub, rd, a1, a2, false, false, -1, -1, -1, -1, false, d.off, (uint32_t)i});
                        kill_r(rd); break;
                    }
                    case 0x03: {
                        int64_t imm = rv_imm_i(insn);
                        flush_c(rs1);
                        int32_t pid = add_param((uint64_t)imm);
                        ib.ops.push_back({OIR_LOAD, f3, rd, rs1, 0, false, false, -1, -1, pid, -1, false, d.off, (uint32_t)i});
                        kill_r(rd); break;
                    }
                    case 0x23: {
                        int64_t imm = rv_imm_s(insn);
                        flush_c(rs1); flush_c(rs2);
                        int32_t pid = add_param((uint64_t)imm);
                        ib.ops.push_back({OIR_STORE, f3, 0, rs1, rs2, false, false, -1, -1, pid, -1, false, d.off, (uint32_t)i});
                        break;
                    }
                    case 0x63: {
                        uint64_t tgt_pc = (uint64_t)((int64_t)d.phys_pc + rv_imm_b(insn));
                        bool tloc = false, floc = false; int32_t tid = -1, fid = -1, td_pid = -1, fd_pid = -1;
                        if (!emit_tgt_ref(tgt_pc, tloc, tid, td_pid) || !emit_tgt_ref(npc, floc, fid, fd_pid)) return lf;
                        // Acyclicity verified below via topological sort on local edges!
                        auto it_t = reg.pc_to_bid.find(tgt_pc), it_f = reg.pc_to_bid.find(npc);
                        uint32_t dead_both = blk_kill_before_read[it_t->second] & blk_kill_before_read[it_f->second];
                        bool s2_imm = is_c[rs2] && !is_pcrel[rs2] && rs1 != 0;
                        flush_c(rs1);
                        if (!s2_imm) flush_c(rs2);
                        for (uint32_t r = 1; r < 32; ++r) if (dirty_c[r] && !(dead_both & (1u << r))) flush_c(r);
                        int32_t ic_pid = add_param(i + 1);
                        ib.ops.push_back({OIR_INSTRET, 0, 0, 0, 0, false, false, -1, -1, ic_pid, -1, false, d.off, (uint32_t)i});
                        int32_t i2_pid = s2_imm ? add_param(cval[rs2]) : -1;
                        // Note: store td_pid in p_idx2 (only if !tloc); if !floc we reject for simplicity unless fallthrough is local
                        if (!floc) return lf;
                        ib.ops.push_back({OIR_BR, f3, 0, rs1, rs2, tloc, floc, tid, fid, i2_pid, td_pid, s2_imm, d.off, (uint32_t)i});
                        term = true; break;
                    }
                    case 0x6F: {
                        if (rd != 0) return lf;
                        uint64_t tgt_pc = (uint64_t)((int64_t)d.phys_pc + rv_imm_j(insn));
                        bool tloc = false; int32_t tid = -1, td_pid = -1;
                        if (!emit_tgt_ref(tgt_pc, tloc, tid, td_pid)) return lf;
                        auto it_t = reg.pc_to_bid.find(tgt_pc);
                        uint32_t dead_t = blk_kill_before_read[it_t->second];
                        for (uint32_t r = 1; r < 32; ++r) if (dirty_c[r] && !(dead_t & (1u << r))) flush_c(r);
                        int32_t ic_pid = add_param(i + 1);
                        ib.ops.push_back({OIR_INSTRET, 0, 0, 0, 0, false, false, -1, -1, ic_pid, -1, false, d.off, (uint32_t)i});
                        ib.ops.push_back({OIR_JMP, 0, 0, 0, 0, tloc, false, tid, -1, td_pid, -1, false, d.off, (uint32_t)i});
                        term = true; break;
                    }
                    case 0x67: {
                        int64_t imm = rv_imm_i(insn);
                        if (imm != 0 || rd != 1) return lf;
                        auto rit = reg.pc_to_bid.find(npc);
                        if (rit == reg.pc_to_bid.end()) return lf;
                        uint32_t ret_canon = plan.canon_id[rit->second];
                        flush_c(rs1);
                        for (uint32_t r = 1; r < 32; ++r) if (r != 1 && dirty_c[r]) flush_c(r);
                        int32_t ic_pid = add_param(i + 1);
                        ib.ops.push_back({OIR_INSTRET, 0, 0, 0, 0, false, false, -1, -1, ic_pid, -1, false, d.off, (uint32_t)i});
                        int32_t rp_pid = add_param(npc - lf.entry_pc); // Sv39-relocatable delta from entry!
                        ib.ops.push_back({OIR_JALR, 0, rd, rs1, 0, false, false, (int32_t)ret_canon, -1, rp_pid, -1, false, d.off, (uint32_t)i});
                        term = true; break;
                    }
                    default: return lf;
                }
                if (term) break;
            }
            if (!term) {
                bool floc = false; int32_t fid = -1, fd_pid = -1;
                if (!emit_tgt_ref(bb.end_pc, floc, fid, fd_pid)) return lf;
                auto it_f = reg.pc_to_bid.find(bb.end_pc);
                uint32_t dead_f = blk_kill_before_read[it_f->second];
                for (uint32_t r = 1; r < 32; ++r) if (dirty_c[r] && !(dead_f & (1u << r))) flush_c(r);
                int32_t ic_pid = add_param(bb.insns.size());
                ib.ops.push_back({OIR_INSTRET, 0, 0, 0, 0, false, false, -1, -1, ic_pid, -1, false, 0, (uint32_t)bb.insns.size()});
                ib.ops.push_back({OIR_JMP, 0, 0, 0, 0, floc, false, fid, -1, fd_pid, -1, false, 0, (uint32_t)bb.insns.size()});
            }

            // Strip dead no-ops from shift-add re-multiplication
            ib.ops.erase(std::remove_if(ib.ops.begin(), ib.ops.end(),
                [](const OutIrOp& o) { return o.kind == OIR_INSTRET && o.p_idx == -2; }), ib.ops.end());

            // Local scheduling canonicalization (100% semantics-preserving!)
            if (li == 0 && ib.ops.size() >= 4 &&
                ib.ops[0].kind == OIR_OP_IMM && ib.ops[0].sub == 0 && ib.ops[0].rd == 2 && ib.ops[0].rs1 == 2) {
                std::vector<OutIrOp> hoisted_stores, rest_ops;
                uint32_t written_mask = 0;
                bool can_hoist = true;
                for (size_t oi = 1; oi < ib.ops.size(); ++oi) {
                    const auto& op = ib.ops[oi];
                    if (op.kind == OIR_STORE && op.rs1 == 2 && !(written_mask & (1u << op.rs2)) && can_hoist) {
                        hoisted_stores.push_back(op);
                    } else {
                        if (op.kind == OIR_LOAD || op.kind == OIR_STORE || op.kind == OIR_BR || op.kind == OIR_JMP || op.kind == OIR_JALR)
                            can_hoist = false;
                        if (op.rd) written_mask |= (1u << op.rd);
                        rest_ops.push_back(op);
                    }
                }
                for (size_t pass = 0; pass < rest_ops.size(); ++pass) {
                    for (size_t k = 0; k + 1 < rest_ops.size(); ++k) {
                        const auto& a = rest_ops[k]; const auto& b = rest_ops[k + 1];
                        if (a.kind == OIR_OP_IMM && a.sub == 3 && b.kind == OIR_OP_IMM && b.sub == 1 &&
                            a.rs1 == b.rd && b.rd == b.rs1 && a.rd != b.rd &&
                            ((lf.raw_params[a.p_idx] & lf.raw_params[b.p_idx]) == 0)) {
                            std::swap(rest_ops[k], rest_ops[k + 1]); continue;
                        }
                        if ((a.kind == OIR_OP_IMM || a.kind == OIR_OP_RR) && (b.kind == OIR_OP_IMM || b.kind == OIR_OP_RR)) {
                            uint32_t a_w = a.rd ? (1u << a.rd) : 0u;
                            uint32_t a_r = (a.rs1 ? (1u << a.rs1) : 0u) | (a.rs2 ? (1u << a.rs2) : 0u);
                            uint32_t b_w = b.rd ? (1u << b.rd) : 0u;
                            uint32_t b_r = (b.rs1 ? (1u << b.rs1) : 0u) | (b.rs2 ? (1u << b.rs2) : 0u);
                            if (!(a_w & b_r) && !(b_w & a_r) && !(a_w & b_w) && a.rd > b.rd)
                                std::swap(rest_ops[k], rest_ops[k + 1]);
                        }
                    }
                }
                if (!hoisted_stores.empty()) {
                    std::sort(hoisted_stores.begin(), hoisted_stores.end(), [&](const OutIrOp& a, const OutIrOp& b) {
                        return (int64_t)lf.raw_params[a.p_idx] < (int64_t)lf.raw_params[b.p_idx];
                    });
                    std::vector<OutIrOp> new_ops;
                    new_ops.push_back(ib.ops[0]);
                    for (auto& s : hoisted_stores) new_ops.push_back(s);
                    for (auto& r : rest_ops) new_ops.push_back(r);
                    ib.ops = std::move(new_ops);
                }
            } else if (li > 0) {
                for (size_t pass = 0; pass < ib.ops.size(); ++pass) {
                    for (size_t k = 0; k + 1 < ib.ops.size(); ++k) {
                        const auto& a = ib.ops[k]; const auto& b = ib.ops[k + 1];
                        if ((a.kind == OIR_OP_IMM || a.kind == OIR_OP_RR) && (b.kind == OIR_OP_IMM || b.kind == OIR_OP_RR)) {
                            uint32_t a_w = a.rd ? (1u << a.rd) : 0u;
                            uint32_t a_r = (a.rs1 ? (1u << a.rs1) : 0u) | (a.rs2 ? (1u << a.rs2) : 0u);
                            uint32_t b_w = b.rd ? (1u << b.rd) : 0u;
                            uint32_t b_r = (b.rs1 ? (1u << b.rs1) : 0u) | (b.rs2 ? (1u << b.rs2) : 0u);
                            if (!(a_w & b_r) && !(b_w & a_r) && !(a_w & b_w) && a.rd > b.rd)
                                std::swap(ib.ops[k], ib.ops[k + 1]);
                        }
                    }
                }
            }
            lf.ir_blocks.push_back(std::move(ib));
        }

        // Verify local CFG of component is acyclic (Kahn's topo sort; allows GCC out-of-line else arms!)
        {
            size_t NL = lf.ir_blocks.size();
            std::vector<int> indeg(NL, 0);
            std::vector<std::vector<int>> adj(NL);
            for (size_t li = 0; li < NL; ++li) {
                for (const auto& op : lf.ir_blocks[li].ops) {
                    if (op.kind == OIR_BR) {
                        if (op.flag1 && op.t_id >= 0) { adj[li].push_back(op.t_id); indeg[op.t_id]++; }
                        if (op.flag2 && op.f_id >= 0) { adj[li].push_back(op.f_id); indeg[op.f_id]++; }
                    } else if (op.kind == OIR_JMP && op.flag1 && op.t_id >= 0) {
                        adj[li].push_back(op.t_id); indeg[op.t_id]++;
                    }
                }
            }
            std::queue<int> tq;
            for (size_t li = 0; li < NL; ++li) if (indeg[li] == 0) tq.push((int)li);
            size_t visited_topo = 0;
            while (!tq.empty()) {
                int u = tq.front(); tq.pop(); visited_topo++;
                for (int v : adj[u]) if (--indeg[v] == 0) tq.push(v);
            }
            if (visited_topo != NL) return lf;
        }

        // Dead-Scratch-Register Alpha-Canonicalization (unifies GCC RA jitter {a3/a4} <-> a5)
        {
            const uint32_t caller_tmp = (1u<<5)|(1u<<6)|(1u<<7)|(1u<<12)|(1u<<13)|(1u<<14)|(1u<<15)|(1u<<16)|(1u<<17)|(1u<<28)|(1u<<29)|(1u<<30)|(1u<<31);
            uint32_t rbd = 0, def0 = 0;
            for (const auto& op : lf.ir_blocks[0].ops) {
                auto cr = [&](uint32_t r) { if (r && !(def0 & (1u << r))) rbd |= (1u << r); };
                auto cw = [&](uint32_t r) { if (r && !(rbd & (1u << r))) def0 |= (1u << r); };
                if (op.kind == OIR_OP_IMM) { cr(op.rs1); cw(op.rd); }
                else if (op.kind == OIR_OP_RR) { cr(op.rs1); cr(op.rs2); cw(op.rd); }
                else if (op.kind == OIR_LOAD) { cr(op.rs1); cw(op.rd); }
                else if (op.kind == OIR_STORE) { cr(op.rs1); cr(op.rs2); }
                else if (op.kind == OIR_BR) { cr(op.rs1); if (!op.s2_imm) cr(op.rs2); }
                else if (op.kind == OIR_JALR) { cr(op.rs1); }
            }
            uint32_t cand = def0 & caller_tmp & ~rbd;
            uint32_t b0_br = 0;
            for (const auto& op : lf.ir_blocks[0].ops) {
                if (op.kind == OIR_BR && (cand & (1u << op.rs1))) { b0_br = op.rs1; break; }
            }
            if ((b0_br == 13 || b0_br == 14) && !(rbd & (1u << 15)) && !(blk_read_before_kill[lf.entry_bid] & (1u << 15))) {
                // Verify rA and x15 are dead at every external exit & not read before def in later blocks!
                uint32_t rA = b0_br, rB = 15;
                uint32_t ext_rd_mask = 0;
                for (const auto& ib : lf.ir_blocks) {
                    for (const auto& op : ib.ops) {
                        if (op.kind == OIR_BR && !op.flag1 && op.t_id >= 0 && (size_t)op.t_id < NB)
                            ext_rd_mask |= blk_read_before_kill[op.t_id];
                        if (op.kind == OIR_BR && !op.flag2 && op.f_id >= 0 && (size_t)op.f_id < NB)
                            ext_rd_mask |= blk_read_before_kill[op.f_id];
                        if (op.kind == OIR_JMP && !op.flag1 && op.t_id >= 0 && (size_t)op.t_id < NB)
                            ext_rd_mask |= blk_read_before_kill[op.t_id];
                    }
                }
                if ((ext_rd_mask & ((1u << rA) | (1u << rB))) == 0) {
                    auto remap = [&](uint32_t& r) { if (r == rA) r = rB; else if (r == rB) r = rA; };
                    for (auto& ib : lf.ir_blocks) {
                        for (auto& op : ib.ops) {
                            if (op.kind == OIR_OP_IMM || op.kind == OIR_OP_RR || op.kind == OIR_LOAD) {
                                remap(op.rd); remap(op.rs1); remap(op.rs2);
                                if (op.kind == OIR_OP_RR && (op.sub==0||op.sub==2||op.sub==3||op.sub==4||op.sub==7) && op.rs1 > op.rs2)
                                    std::swap(op.rs1, op.rs2);
                            } else if (op.kind == OIR_STORE) { remap(op.rs1); remap(op.rs2); }
                            else if (op.kind == OIR_BR) { remap(op.rs1); if (!op.s2_imm) remap(op.rs2); }
                            else if (op.kind == OIR_JALR) { remap(op.rs1); }
                        }
                    }
                }
            }
        }

        // Compact raw_params in canonical op order
        {
            std::vector<uint64_t> dense;
            for (auto& ib : lf.ir_blocks) {
                for (auto& op : ib.ops) {
                    if (op.p_idx >= 0) {
                        uint64_t v = lf.raw_params[op.p_idx];
                        op.p_idx = (int32_t)dense.size();
                        dense.push_back(v);
                    }
                    if (op.p_idx2 >= 0) {
                        uint64_t v = lf.raw_params[op.p_idx2];
                        op.p_idx2 = (int32_t)dense.size();
                        dense.push_back(v);
                    }
                }
            }
            lf.raw_params = std::move(dense);
        }

        // Canonical structural fingerprint (separates cross-page templates so Bare-only guard is 0-cost on same-page templates!)
        std::ostringstream csig;
        csig << (lf.crosses_page ? "CP1;" : "CP0;") << "NB=" << lf.ir_blocks.size() << ";";
        for (size_t li = 0; li < lf.ir_blocks.size(); ++li) {
            csig << "B" << li << "{";
            for (const auto& op : lf.ir_blocks[li].ops) {
                switch (op.kind) {
                    case OIR_OP_IMM: csig << "I" << op.sub << "(" << op.rd << "," << op.rs1 << ");"; break;
                    case OIR_OP_RR:  csig << "R" << op.sub << "(" << op.rd << "," << op.rs1 << "," << op.rs2 << ");"; break;
                    case OIR_LOAD:   csig << "LD" << op.sub << "(" << op.rd << "," << op.rs1 << ");"; break;
                    case OIR_STORE:  csig << "ST" << op.sub << "(" << op.rs1 << "," << op.rs2 << ");"; break;
                    case OIR_BR:     csig << "BR" << op.sub << "(" << op.rs1 << "," << (op.s2_imm ? 99 : (int)op.rs2)
                                          << "," << (op.flag1 ? "L" : "E") << op.t_id << "," << (op.flag2 ? "L" : "E") << op.f_id << ");"; break;
                    case OIR_JMP:    csig << "J(" << (op.flag1 ? "L" : "E") << op.t_id << ");"; break;
                    case OIR_JALR:   csig << "JR(" << op.rs1 << "," << op.t_id << ");"; break;
                    case OIR_INSTRET: break;
                }
            }
            csig << "}";
        }
        lf.sig = csig.str();
        lf.eligible = true;
        return lf;
    };

    std::vector<OutLiftedFunc> lifted(comps.size());
    std::unordered_map<std::string, std::vector<uint32_t>> clusters;
    for (size_t ci = 0; ci < comps.size(); ++ci) {
        if (!comp_valid[ci]) continue;
        lifted[ci] = lift_comp(comps[ci]);
        if (lifted[ci].eligible) clusters[lifted[ci].sig].push_back((uint32_t)ci);
    }

    std::vector<std::vector<uint32_t>> sorted_clusters;
    for (auto& kv : clusters) if (kv.second.size() >= 2) sorted_clusters.push_back(std::move(kv.second));
    // Sort templates purely by structural signature so `tmpl_id` stays 100% stable as clusters grow!
    std::sort(sorted_clusters.begin(), sorted_clusters.end(),
              [&](const auto& a, const auto& b) {
                  return lifted[a[0]].sig < lifted[b[0]].sig;
              });

    for (auto& cvec : sorted_clusters) {
        if (plan.param_rows + cvec.size() > R3_MAX_CONST_ROWS) continue;
        const OutLiftedFunc& proto = lifted[cvec[0]];
        size_t np = proto.raw_params.size();
        OutParamTemplate pt;
        pt.tmpl_id = (uint32_t)plan.templates.size();
        pt.proto = proto;
        pt.func_indices = cvec;
        pt.is_varying.assign(np, false);
        pt.lit_val.assign(np, 0);
        pt.slot_idx.assign(np, 0);

        std::vector<std::vector<uint64_t>> varying_cols;
        for (size_t p = 0; p < np; ++p) {
            uint64_t v0 = proto.raw_params[p];
            bool varies = false;
            for (uint32_t fi : cvec) if (lifted[fi].raw_params[p] != v0) { varies = true; break; }
            if (!varies) {
                pt.is_varying[p] = false; pt.lit_val[p] = v0;
            } else {
                std::vector<uint64_t> col; col.reserve(cvec.size());
                for (uint32_t fi : cvec) col.push_back(lifted[fi].raw_params[p]);
                int found = -1;
                for (size_t q = 0; q < varying_cols.size(); ++q)
                    if (varying_cols[q] == col) { found = (int)q; break; }
                pt.is_varying[p] = true;
                if (found >= 0) pt.slot_idx[p] = (uint32_t)found;
                else {
                    pt.slot_idx[p] = (uint32_t)varying_cols.size();
                    varying_cols.push_back(std::move(col));
                }
            }
        }
        pt.num_slots = (uint32_t)varying_cols.size();
        if (pt.num_slots > R3_PARAM_STRIDE) continue;

        for (size_t ci = 0; ci < cvec.size(); ++ci) {
            uint32_t fi = cvec[ci];
            uint32_t row = plan.param_rows++;
            plan.param_table.resize(plan.param_rows * R3_PARAM_STRIDE, 0);
            for (uint32_t s = 0; s < pt.num_slots; ++s)
                plan.param_table[row * R3_PARAM_STRIDE + s] = varying_cols[s][ci];
            for (uint32_t mbid : lifted[fi].member_bids) {
                plan.bid_to_tmpl[mbid] = (int32_t)pt.tmpl_id;
                plan.bid_to_prow[mbid] = row;
            }
            plan.outlined_funcs++;
        }

        // General Leaf-Path STLF Auto-Detection!
        if (rcfg.enable_leaf_stlf && !pt.proto.ir_blocks.empty()) {
            std::vector<std::pair<int64_t, uint32_t>> saved;
            for (const auto& op : pt.proto.ir_blocks[0].ops) {
                if (op.kind == OIR_STORE && op.sub == 3 && op.rs1 == 2 && !pt.is_varying[op.p_idx]) {
                    saved.push_back({(int64_t)pt.lit_val[op.p_idx], op.rs2});
                }
            }
            int32_t cand_epi = -1;
            for (const auto& ib : pt.proto.ir_blocks) {
                for (const auto& op : ib.ops) {
                    if (op.kind == OIR_BR && !op.flag1 && op.t_id >= 0) {
                        const auto& eb = reg.blocks[op.t_id];
                        if (!eb.insns.empty() && eb.term == TermKind::JALR && is_ret_insn(eb.insns.back().insn)) {
                            cand_epi = op.t_id;
                        }
                    }
                }
            }
            if (!saved.empty() && saved.size() <= 4 && cand_epi >= 0) {
                bool all_match = true; int ld_cnt = 0;
                for (const auto& ed : reg.blocks[cand_epi].insns) {
                    uint32_t ein = ed.insn, eop = ein & 0x7Fu, ef3 = (ein >> 12) & 7u;
                    uint32_t ers1 = (ein >> 15) & 31u, erd = (ein >> 7) & 31u, ef7 = (ein >> 25) & 0x7Fu;
                    if (eop == 0x03 && ef3 == 3 && ers1 == 2) {
                        int64_t off = rv_imm_i(ein);
                        bool found = false;
                        for (const auto& sv : saved) if (sv.first == off && sv.second == erd) { found = true; break; }
                        if (!found) { all_match = false; break; }
                        ld_cnt++;
                    } else if (eop == 0x13 && (ef3 == 0 || ef3 == 1 || ef3 == 4 || ef3 == 5 || ef3 == 6 || ef3 == 7)) {
                        // Supported by L_leaf_epi emitter
                    } else if (eop == 0x33 && ((ef7 == 0 && (ef3 == 0 || ef3 == 4 || ef3 == 6 || ef3 == 7)) || (ef7 == 0x20 && ef3 == 0))) {
                        // Supported by L_leaf_epi emitter
                    } else if (eop == 0x67 && is_ret_insn(ein)) {
                        // Supported ret terminator
                    } else {
                        // Reject any epilogue instruction not explicitly handled by L_leaf_epi emitter!
                        all_match = false; break;
                    }
                }
                if (all_match && ld_cnt > 0 && (size_t)ld_cnt == saved.size()) {
                    pt.has_leaf_stlf = true;
                    pt.leaf_epi_bid  = cand_epi;
                    pt.saved_sp_regs = saved;
                    plan.leaf_epi_bids.insert(cand_epi);
                }
            }
        }
        plan.templates.push_back(std::move(pt));
    }

    plan.has_outlining = !plan.templates.empty();

    // General-Purpose ABI Stack-Balance Headless-Fragment Filter (when outlining is active):
    // If async profiling discovers internal blocks of a function BEFORE its prologue entry block,
    // those headless fragments have `static_in_deg == 0 && !is_direct_call_tgt && !is_ret_site`
    // and reach a stack-deallocating epilogue (`addi sp, sp, +K; ret`, K > 0) without any
    // matching `addi sp, sp, -K` prologue. Omitting such headless fragments keeps R3-FLAT's
    // emitted PTX & CUBIN cache key 100% invariant to transient partial discovery; once the
    // function's true prologue arrives, it binds to its template in <2ms via FAST-REBIND!
    if (plan.has_outlining) {
        std::vector<uint8_t> is_ret_site(NB, 0);
        std::vector<int64_t> blk_sp_delta(NB, 0);
        std::vector<uint8_t> is_stack_epi(NB, 0);
        for (size_t i = 0; i < NB; ++i) {
            const auto& bb = reg.blocks[i];
            if (bb.term == TermKind::JALR || bb.term == TermKind::ECALL ||
                (bb.term == TermKind::JAL && !bb.insns.empty() && (((bb.insns.back().insn >> 7) & 31u) != 0))) {
                auto rit = reg.pc_to_bid.find(bb.end_pc);
                if (rit != reg.pc_to_bid.end()) is_ret_site[plan.canon_id[rit->second]] = 1;
            }
            if (plan.canon_id[i] != i) continue;
            int64_t sd = 0;
            for (const auto& d : bb.insns) {
                uint32_t in = d.insn;
                if ((in & 0x7Fu) == 0x13u && ((in >> 12) & 7u) == 0u &&
                    ((in >> 7) & 31u) == 2u && ((in >> 15) & 31u) == 2u) {
                    sd += rv_imm_i(in);
                }
            }
            blk_sp_delta[i] = sd;
            if (!bb.insns.empty() && bb.term == TermKind::JALR && is_ret_insn(bb.insns.back().insn) && sd > 0) {
                is_stack_epi[i] = 1;
            }
        }

        // Build canonical static successor adjacency (intra-function: exclude direct JAL calls)
        std::vector<std::vector<uint32_t>> succ(NB);
        for (size_t i = 0; i < NB; ++i) {
            if (plan.canon_id[i] != i || plan.bid_to_tmpl[i] >= 0) continue;
            const auto& bb = reg.blocks[i];
            auto add_s = [&](uint64_t pc) {
                auto it = reg.pc_to_bid.find(pc);
                if (it != reg.pc_to_bid.end()) succ[i].push_back(plan.canon_id[it->second]);
            };
            if (bb.term == TermKind::FALLTHROUGH || bb.term == TermKind::BRANCH) add_s(bb.end_pc);
            if (bb.term == TermKind::BRANCH) add_s(bb.target_pc);
            if (bb.term == TermKind::JAL && !bb.insns.empty() && (((bb.insns.back().insn >> 7) & 31u) == 0))
                add_s(bb.target_pc);
        }

        // Classify each non-templated root; keep all blocks reachable from valid roots!
        std::vector<uint8_t> kept(NB, 0);
        std::queue<uint32_t> kq;
        auto mark_keep = [&](uint32_t root) {
            if (kept[root]) return;
            kept[root] = 1;
            kq.push(root);
            while (!kq.empty()) {
                uint32_t u = kq.front(); kq.pop();
                for (uint32_t v : succ[u]) {
                    if (plan.bid_to_tmpl[v] < 0 && !kept[v]) {
                        kept[v] = 1;
                        kq.push(v);
                    }
                }
            }
        };

        for (size_t i = 0; i < NB; ++i) {
            if (plan.canon_id[i] != i || plan.bid_to_tmpl[i] >= 0) continue;
            if (is_direct_call_tgt[i] || is_ret_site[i] || is_shared_tail[i] || blk_sp_delta[i] < 0) {
                mark_keep((uint32_t)i);
                continue;
            }
            if (static_in_deg[i] == 0) {
                // Check whether this unrooted component reaches a stack-deallocating epilogue without a prologue!
                std::unordered_set<uint32_t> vis;
                std::queue<uint32_t> q;
                vis.insert((uint32_t)i); q.push((uint32_t)i);
                bool reaches_epi = false, has_prologue = false;
                while (!q.empty()) {
                    uint32_t u = q.front(); q.pop();
                    if (blk_sp_delta[u] < 0) { has_prologue = true; break; }
                    if (is_stack_epi[u]) { reaches_epi = true; continue; }
                    if (is_shared_tail[u]) continue;
                    for (uint32_t v : succ[u]) {
                        if (plan.bid_to_tmpl[v] < 0 && vis.insert(v).second) q.push(v);
                    }
                }
                if (has_prologue || !reaches_epi) {
                    mark_keep((uint32_t)i);
                }
            }
        }
        // Also keep any cycle-only components not reaching a stack epilogue
        for (size_t i = 0; i < NB; ++i) {
            if (plan.canon_id[i] != i || plan.bid_to_tmpl[i] >= 0 || kept[i]) continue;
            plan.bid_omitted[i] = 1;
        }
        for (size_t i = 0; i < NB; ++i) {
            if (plan.canon_id[i] != i) plan.bid_omitted[i] = plan.bid_omitted[plan.canon_id[i]];
        }
    }

    // Identify loop headers (targets of backward branches/jumps) so any bailout inside a loop
    // re-enters Native SASS immediately on the next iteration with ZERO recompiles!
    std::vector<uint8_t> is_loop_hdr(NB, 0);
    for (const auto& bb : reg.blocks) {
        if ((bb.term == TermKind::BRANCH || bb.term == TermKind::JAL) && bb.target_pc <= bb.start_pc) {
            auto it = reg.pc_to_bid.find(bb.target_pc);
            if (it != reg.pc_to_bid.end()) is_loop_hdr[plan.canon_id[it->second]] = 1;
        }
    }

    // Count effective blocks and build compact jump table (templates FIRST for hot L1I!)
    uint32_t eff = 0;
    for (auto& pt : plan.templates) {
        pt.jt_idx = (int32_t)plan.jt_targets.size();
        plan.jt_targets.push_back(0x40000000u | pt.tmpl_id);
        eff += (uint32_t)pt.proto.ir_blocks.size();
    }
    for (size_t i = 0; i < NB; ++i) {
        if (plan.canon_id[i] != i) continue;
        if (plan.bid_omitted[i]) continue;
        if (plan.bid_to_tmpl[i] >= 0) {
            // ONLY true function entry blocks get a jt slot pointing to the template (ensures %prow is always set!)
            if (is_cand_entry[i]) {
                const auto& pt = plan.templates[plan.bid_to_tmpl[i]];
                plan.bid_to_jt_idx[i] = pt.jt_idx;
            }
            continue;
        }
        eff++;
        // When outlining is active, put ALL surviving non-templated canonical blocks in L_jt
        // so `L_jt` and the emitted PTX SHA-256 hash are 100% invariant to random runtime `seed_pcs` arrival!
        bool need_jt = plan.has_outlining || (reg.blocks[i].jt_idx >= 0) || (is_loop_hdr[i] != 0);
        if (!need_jt) {
            for (size_t j = 0; j < NB; ++j)
                if (plan.canon_id[j] == i && reg.blocks[j].jt_idx >= 0) { need_jt = true; break; }
        }
        if (need_jt) {
            plan.bid_to_jt_idx[i] = (int32_t)plan.jt_targets.size();
            plan.jt_targets.push_back((uint32_t)i);
        }
    }
    // Propagate canonical jt_idx to deduplicated aliases
    for (size_t i = 0; i < NB; ++i) {
        if (plan.canon_id[i] != i) plan.bid_to_jt_idx[i] = plan.bid_to_jt_idx[plan.canon_id[i]];
    }
    plan.effective_blocks = eff;
    return plan;
}

// ============================================================================
// Section 3: Pass 2 — Speculative Trap-Entry/Return Trace Fusion + LICM
// ============================================================================
struct TrapFusedTrace {
    uint32_t ecall_bid       = 0;
    uint32_t trap_entry_bid  = 0;
    uint64_t trap_entry_pc   = 0;
    bool     licm_self_loop  = false;
    int64_t  sscratch_min_off = 0;
    int64_t  sscratch_max_end = 0;
    std::vector<DecInsn> trace_insns; // Full expanded sequence: ecall_blk -> trap handler -> sret -> continuation
    bool     valid           = false;
};

struct TrapFusionPlan {
    bool     reg_resident_csrs = false; // Keep stvec/sscratch/sepc/scause/stval/traps in HW regs!
    uint32_t trap_entry_bid    = UINT32_MAX;
    uint64_t trap_entry_pc     = 0;
    std::unordered_map<uint32_t, TrapFusedTrace> fused_by_bid;
};

inline TrapFusionPlan analyze_trap_fusion(const RegionInfo& reg, const OutlinePlan& oplan, const R3OptConfig& rcfg) {
    TrapFusionPlan tp;
    if (!rcfg.enable_trap_fusion || reg.blocks.empty()) return tp;

    bool has_ecall = false, has_sret = false;
    for (const auto& bb : reg.blocks) {
        if (bb.term == TermKind::ECALL) has_ecall = true;
        if (bb.term == TermKind::SRET)  has_sret  = true;
    }
    if (!has_ecall || !has_sret) return tp;

    // Enable register-resident hot S-CSRs whenever region has BOTH ecall & sret!
    tp.reg_resident_csrs = true;

    // Automatically discover candidate S-mode trap handler entry PC purely from RegionInfo!
    // Method A: Static `csrw stvec, rs1` (CSR 0x105) where rs1 was built via auipc/lui + addi in same block
    uint64_t cand_stvec = 0;
    for (const auto& bb : reg.blocks) {
        bool hc[32] = {}; uint64_t cv[32] = {}; hc[0] = true;
        for (const auto& d : bb.insns) {
            uint32_t in = d.insn, op = in & 0x7Fu, rd = (in >> 7) & 31u, f3 = (in >> 12) & 7u, rs1 = (in >> 15) & 31u;
            if (op == 0x37 && rd) { hc[rd] = true; cv[rd] = (uint64_t)rv_imm_u(in); }
            else if (op == 0x17 && rd) { hc[rd] = true; cv[rd] = (uint64_t)((int64_t)d.phys_pc + rv_imm_u(in)); }
            else if (op == 0x13 && f3 == 0 && rd) {
                if (hc[rs1]) { hc[rd] = true; cv[rd] = cv[rs1] + (uint64_t)rv_imm_i(in); }
                else hc[rd] = false;
            } else if (op == 0x73 && (f3 & 3u) == 1 && ((in >> 20) & 0xFFFu) == 0x105u && hc[rs1]) {
                uint64_t tv = cv[rs1] & ~3ULL;
                if (reg.pc_to_bid.count(tv)) { cand_stvec = tv; break; }
            } else if (rd) {
                uint32_t dummy = 0;
                if (insn_writes_gpr(in, dummy)) hc[rd] = false;
            }
        }
        if (cand_stvec) break;
    }

    // Method B (Fallback when csrw stvec ran in an earlier boot phase):
    // Find an indirect-entry / seed block that reads scause(0x142) / sepc(0x141) or swaps sscratch(0x140)
    // and reaches a TermKind::SRET block via fallthrough/static edges within <= 6 blocks!
    if (!cand_stvec) {
        for (const auto& bb : reg.blocks) {
            if (!(bb.is_seed || bb.is_indirect_entry || bb.in_degree == 0)) continue;
            bool touches_trap_csr = false;
            for (const auto& d : bb.insns) {
                if ((d.insn & 0x7Fu) == 0x73u && (((d.insn >> 12) & 7u) != 0)) {
                    uint32_t csr = (d.insn >> 20) & 0xFFFu;
                    if (csr == 0x140u || csr == 0x141u || csr == 0x142u) touches_trap_csr = true;
                }
            }
            if (!touches_trap_csr) continue;
            // BFS up to 6 hops to see if SRET is reachable
            std::queue<std::pair<uint32_t, int>> q;
            std::unordered_set<uint32_t> vis;
            q.push({bb.id, 0}); vis.insert(bb.id);
            bool reaches_sret = false;
            while (!q.empty()) {
                uint32_t u = q.front().first;
                int dist = q.front().second;
                q.pop();
                const auto& ub = reg.blocks[u];
                if (ub.term == TermKind::SRET) { reaches_sret = true; break; }
                if (dist >= 6) continue;
                auto push_pc = [&](uint64_t pc) {
                    auto it = reg.pc_to_bid.find(pc);
                    if (it != reg.pc_to_bid.end() && vis.insert(it->second).second) q.push({it->second, dist + 1});
                };
                if (ub.term == TermKind::FALLTHROUGH || ub.term == TermKind::BRANCH) push_pc(ub.end_pc);
                if (ub.term == TermKind::BRANCH || ub.term == TermKind::JAL) push_pc(ub.target_pc);
            }
            if (reaches_sret) { cand_stvec = bb.start_pc; break; }
        }
    }

    if (!cand_stvec || !reg.pc_to_bid.count(cand_stvec)) return tp;
    tp.trap_entry_pc  = cand_stvec;
    tp.trap_entry_bid = reg.pc_to_bid.at(cand_stvec);

    // Precompute single-predecessor FALLTHROUGH links so Pass 2 is 100% immune to mid-block runtime seeds!
    std::vector<int32_t> ft_pred(reg.blocks.size(), -1);
    std::vector<uint32_t> ft_indeg(reg.blocks.size(), 0);
    for (const auto& b : reg.blocks) {
        auto bump = [&](uint64_t pc, bool is_ft) {
            auto it = reg.pc_to_bid.find(pc);
            if (it == reg.pc_to_bid.end()) return;
            uint32_t v = it->second;
            ft_indeg[v]++;
            if (is_ft) ft_pred[v] = (int32_t)b.id;
        };
        if (b.term == TermKind::FALLTHROUGH) bump(b.end_pc, true);
        else if (b.term == TermKind::BRANCH) { bump(b.end_pc, false); bump(b.target_pc, false); }
        else if (b.term == TermKind::JAL)    { bump(b.target_pc, false); }
    }

    // Helper: append instructions along a straight/fallthrough chain from start_pc (folding constant branches!)
    // For each block ending in ECALL, trace (optional pre-ecall fallthrough chain ->) ecall -> cand_stvec -> ... -> SRET -> return_pc!
    for (const auto& bb : reg.blocks) {
        if (bb.term != TermKind::ECALL || oplan.bid_to_tmpl[bb.id] >= 0) continue;
        if (bb.crosses_page_insn) continue;
        uint64_t ec_pc = bb.insns.back().phys_pc;
        uint64_t page0 = bb.page_base;

        // Walk back along trivial single-entry FALLTHROUGH chain on page0 (created by mid-block runtime seeds!)
        std::vector<uint32_t> pre_chain;
        uint32_t hdr_id = bb.id;
        pre_chain.push_back(hdr_id);
        for (int back = 0; back < 4; ++back) {
            if (ft_indeg[hdr_id] != 1 || ft_pred[hdr_id] < 0) break;
            uint32_t p = (uint32_t)ft_pred[hdr_id];
            if (oplan.bid_to_tmpl[p] >= 0 || reg.blocks[p].page_base != page0 || reg.blocks[p].crosses_page_insn) break;
            if (tp.fused_by_bid.count(p)) break;
            hdr_id = p;
            pre_chain.push_back(hdr_id);
        }
        std::reverse(pre_chain.begin(), pre_chain.end());
        if (tp.fused_by_bid.count(hdr_id)) continue;
        const auto& hdr_bb = reg.blocks[hdr_id];

        // Dry-run symbolic trace from hdr_bb -> ... -> bb -> trap_entry -> sret -> post_ecall!
        TrapFusedTrace ft;
        ft.ecall_bid      = hdr_id;
        ft.trap_entry_bid = tp.trap_entry_bid;
        ft.trap_entry_pc  = tp.trap_entry_pc;
        for (uint32_t pid : pre_chain) {
            for (const auto& d : reg.blocks[pid].insns) ft.trace_insns.push_back(d);
        }

        bool hc[32] = {}; uint64_t cv[32] = {}; hc[0] = true;
        // Propagate constants in pre-ecall block(s) (e.g. li a7, 100!)
        for (size_t i = 0; i + 1 < ft.trace_insns.size(); ++i) {
            uint32_t in = ft.trace_insns[i].insn, op = in & 0x7Fu, rd = (in >> 7) & 31u, f3 = (in >> 12) & 7u, rs1 = (in >> 15) & 31u;
            if (op == 0x37 && rd) { hc[rd] = true; cv[rd] = (uint64_t)rv_imm_u(in); }
            else if (op == 0x17 && rd) { hc[rd] = true; cv[rd] = (uint64_t)((int64_t)ft.trace_insns[i].phys_pc + rv_imm_u(in)); }
            else if (op == 0x13 && rd) {
                if (hc[rs1]) {
                    int64_t imm = rv_imm_i(in); uint32_t sh = (in >> 20) & 63u;
                    uint64_t a = cv[rs1], res = 0; bool ok = true;
                    switch (f3) {
                        case 0: res = a + (uint64_t)imm; break; case 4: res = a ^ (uint64_t)imm; break;
                        case 6: res = a | (uint64_t)imm; break; case 7: res = a & (uint64_t)imm; break;
                        case 1: res = a << sh; break;
                        case 5: res = ((in >> 26) == 0) ? (a >> sh) : (uint64_t)((int64_t)a >> sh); break;
                        default: ok = false; break;
                    }
                    hc[rd] = ok; cv[rd] = res;
                } else hc[rd] = false;
            } else {
                uint32_t wr = 0;
                if (insn_writes_gpr(in, wr)) hc[wr] = false;
            }
        }

        // Now follow trap handler starting at tp.trap_entry_pc
        uint64_t cur_pc = tp.trap_entry_pc;
        uint64_t sym_sepc = ec_pc;
        bool sym_sepc_known = true;
        uint64_t sym_scause = 8ULL;
        bool sym_scause_known = true;
        bool writes_stvec = false, touches_sstatus = false, seen_sret = false, ok_trace = true;
        int sscratch_swaps = 0;
        bool has_ss_store = false; int64_t s_min_o = 0, s_max_e = 0;

        for (int hops = 0; hops < 12 && ft.trace_insns.size() < 96; ++hops) {
            auto it = reg.pc_to_bid.find(cur_pc);
            if (it == reg.pc_to_bid.end()) { ok_trace = false; break; }
            const auto& tb = reg.blocks[it->second];
            if (tb.page_base != page0 || tb.crosses_page_insn) { ok_trace = false; break; }
            bool hit_term = false;
            uint64_t next_pc = tb.end_pc;

            for (const auto& d : tb.insns) {
                uint32_t in = d.insn, op = in & 0x7Fu, rd = (in >> 7) & 31u, f3 = (in >> 12) & 7u;
                uint32_t rs1 = (in >> 15) & 31u, rs2 = (in >> 20) & 31u;
                ft.trace_insns.push_back(d);

                if (op == 0x73) {
                    if (in == 0x10200073u) { seen_sret = true; hit_term = true; break; }
                    if (in == 0x00000073u || is_sfence_vma(in)) { ok_trace = false; hit_term = true; break; }
                    uint32_t csr = (in >> 20) & 0xFFFu;
                    uint32_t sub = f3 & 3u;
                    bool do_w = (sub == 1) || (rs1 != 0);
                    bool do_r = (sub != 1) || (rd != 0);
                    if (csr == 0x180u) { ok_trace = false; hit_term = true; break; }
                    if (csr == 0x105u && do_w) writes_stvec = true;
                    if (csr == 0x100u) touches_sstatus = true;
                    if (csr == 0x140u) {
                        if (sub == 1 && (f3 & 4u) == 0 && rd == 2 && rs1 == 2) sscratch_swaps++;
                        else sscratch_swaps = -99;
                        if (rd) hc[rd] = false;
                    } else if (csr == 0x142u && !do_w && do_r && sym_scause_known) {
                        if (rd) { hc[rd] = true; cv[rd] = sym_scause; }
                    } else if (csr == 0x141u && !do_w && do_r && sym_sepc_known) {
                        if (rd) { hc[rd] = true; cv[rd] = sym_sepc; }
                    } else if (csr == 0x141u && sub == 1 && (f3 & 4u) == 0 && rd == 0 && hc[rs1]) {
                        sym_sepc = cv[rs1] & ~1ULL; sym_sepc_known = true;
                    } else {
                        if (csr == 0x141u && do_w) sym_sepc_known = false;
                        if (csr == 0x142u && do_w) sym_scause_known = false;
                        if (rd) hc[rd] = false;
                    }
                } else if (op == 0x23 && f3 == 3 && rs1 == 2 && sscratch_swaps == 1) {
                    int64_t o = rv_imm_s(in);
                    if (!has_ss_store) { s_min_o = o; s_max_e = o + 8; has_ss_store = true; }
                    else { s_min_o = std::min(s_min_o, o); s_max_e = std::max(s_max_e, o + 8); }
                } else if (op == 0x37 && rd) { hc[rd] = true; cv[rd] = (uint64_t)rv_imm_u(in); }
                else if (op == 0x17 && rd) { hc[rd] = true; cv[rd] = (uint64_t)((int64_t)d.phys_pc + rv_imm_u(in)); }
                else if (op == 0x13 && rd) {
                    if (hc[rs1]) {
                        int64_t imm = rv_imm_i(in); uint32_t sh = (in >> 20) & 63u;
                        uint64_t a = cv[rs1], res = 0; bool ok = true;
                        switch (f3) {
                            case 0: res = a + (uint64_t)imm; break; case 4: res = a ^ (uint64_t)imm; break;
                            case 6: res = a | (uint64_t)imm; break; case 7: res = a & (uint64_t)imm; break;
                            case 1: res = a << sh; break;
                            case 5: res = ((in >> 26) == 0) ? (a >> sh) : (uint64_t)((int64_t)a >> sh); break;
                            default: ok = false; break;
                        }
                        hc[rd] = ok; cv[rd] = res;
                    } else hc[rd] = false;
                } else if (op == 0x63) {
                    // Check if branch statically folds; if not, follow fallthrough (common hot path!)
                    uint64_t btgt = (uint64_t)((int64_t)d.phys_pc + rv_imm_b(in));
                    if (hc[rs1] && hc[rs2]) {
                        uint64_t a = cv[rs1], b = cv[rs2];
                        bool tk = (f3==0)?(a==b):(f3==1)?(a!=b):(f3==4)?((int64_t)a<(int64_t)b):(f3==5)?((int64_t)a>=(int64_t)b):(f3==6)?(a<b):(a>=b);
                        next_pc = tk ? btgt : (d.phys_pc + d.ilen);
                    } else {
                        next_pc = d.phys_pc + d.ilen;
                    }
                    hit_term = true; break;
                } else if (op == 0x6F || op == 0x67) {
                    ok_trace = false; hit_term = true; break;
                } else {
                    uint32_t wr = 0;
                    if (insn_writes_gpr(in, wr)) hc[wr] = false;
                }
            }
            if (!ok_trace || seen_sret) break;
            if (!hit_term) next_pc = tb.end_pc;
            cur_pc = next_pc;
        }

        if (!ok_trace || !seen_sret || !sym_sepc_known || !reg.pc_to_bid.count(sym_sepc)) continue;

        // Append post-ecall U-mode continuation (following trivial FALLTHROUGH splits from runtime seeds!)
        uint64_t c_pc = sym_sepc;
        bool is_self_loop = false, c_ok = true;
        for (int chops = 0; chops < 8 && ft.trace_insns.size() < 128; ++chops) {
            auto cit = reg.pc_to_bid.find(c_pc);
            if (cit == reg.pc_to_bid.end()) { c_ok = false; break; }
            const auto& cb = reg.blocks[cit->second];
            if (cb.page_base != page0 || cb.crosses_page_insn) { c_ok = false; break; }
            bool hit_t = false;
            for (const auto& d : cb.insns) {
                ft.trace_insns.push_back(d);
                uint32_t op = d.insn & 0x7Fu;
                if (op == 0x63) {
                    uint64_t btgt = (uint64_t)((int64_t)d.phys_pc + rv_imm_b(d.insn));
                    if (btgt == hdr_bb.start_pc) is_self_loop = true;
                    hit_t = true; break;
                }
                if (op == 0x6F || op == 0x67 || op == 0x73) { hit_t = true; break; }
            }
            if (hit_t || cb.term != TermKind::FALLTHROUGH) break;
            c_pc = cb.end_pc;
        }
        if (!c_ok) continue;

        ft.valid = true;
        if (rcfg.enable_trap_licm && is_self_loop && !writes_stvec && !touches_sstatus &&
            sscratch_swaps == 2 && has_ss_store && (s_max_e - s_min_o) <= 256) {
            ft.licm_self_loop   = true;
            ft.sscratch_min_off = s_min_o;
            ft.sscratch_max_end = s_max_e;
        }
        tp.fused_by_bid[hdr_id] = std::move(ft);
    }

    return tp;
}

// ============================================================================
// Section 4: Pass 1 — SSA Micro-IR + Hyperblock If-Conv + KnownBits v2.f32/v2.u64
//            + Speculative Cross-Branch FP Fusion + Ampere sm_86 Software OoO
// ============================================================================
enum OooValType : uint8_t { OVT_VOID = 0, OVT_U64 = 1, OVT_F32 = 2, OVT_PRED = 3, OVT_U32 = 4 };

enum OooIrOp : uint16_t {
    ON_NOP = 0,
    ON_CONST_U64, ON_CONST_F32, ON_CONST_U32, ON_CONST_PRED,
    ON_READ_GPR, ON_READ_FPR, ON_PC_REL, // %pc + imm_i64 (Sv39-relocatable AUIPC!)
    ON_ADD64, ON_SUB64, ON_AND64, ON_OR64, ON_XOR64,
    ON_SHL64, ON_SRL64, ON_SRA64,
    ON_MUL64, ON_DIVS64, ON_DIVU64, ON_REMS64, ON_REMU64,
    ON_ADD32_SEXT, ON_SUB32_SEXT, ON_SHL32_SEXT, ON_SRL32_SEXT, ON_SRA32_SEXT,
    ON_MUL32_SEXT, ON_DIVS32_SEXT, ON_DIVU32_SEXT, ON_REMS32_SEXT, ON_REMU32_SEXT,
    // Native 32-bit OVT_U32 SSA ops (single Ampere hw reg, lazy 64-bit materialization!)
    ON_TRUNC32, ON_SEXT32_W, ON_ZEXT32_W,
    ON_ADD32, ON_SUB32, ON_AND32, ON_OR32, ON_XOR32,
    ON_SHL32, ON_SRL32, ON_SRA32,
    ON_MUL32, ON_DIVS32, ON_DIVU32, ON_REMS32, ON_REMU32,
    ON_ICMP32,
    ON_LOAD_INT32, ON_STORE_INT32,
    ON_FCVT_S_W32, ON_FCVT_S_WU32, ON_FCVT_W_S32, ON_FCVT_WU_S32, ON_FMV_X_W32, ON_FMV_W_X32,
    ON_SEXT32, ON_ZEXT32, ON_ADD_ICNT32,
    ON_ICMP, ON_FCMP, ON_PRED_NOT, ON_PRED_AND, ON_PRED_OR,
    ON_SELP_U64, ON_SELP_F32, ON_SELP_U32,
    ON_FADD, ON_FSUB, ON_FMUL, ON_FDIV, ON_FSQRT,
    ON_FMA, ON_FMSUB, ON_FNMSUB, ON_FNMADD,
    ON_FNEG, ON_FABS, ON_FSGNJ, ON_FSGNJN, ON_FSGNJX,
    ON_FCVT_S_W, ON_FCVT_S_WU, ON_FCVT_S_L, ON_FCVT_S_LU,
    ON_FCVT_W_S, ON_FCVT_WU_S, ON_FCVT_L_S, ON_FCVT_LU_S,
    ON_FMV_X_W, ON_FMV_W_X,
    ON_LOAD_INT, ON_LOAD_F32,
    ON_PRED_LOAD_INT, ON_PRED_LOAD_INT32, ON_PRED_LOAD_F32, // Non-faulting predicated RAM loads!
    ON_LOAD_V2_F32, ON_EXTRACT_V2_F32_HI,
    ON_LOAD_V2_U64, ON_EXTRACT_V2_U64_HI,
    ON_STORE_INT, ON_STORE_F32, ON_STORE_F64_BOX
};

enum OooMemClass : uint8_t { OMC_UNKNOWN = 0, OMC_STACK = 1, OMC_GLOBAL = 2 };

struct OooNode {
    int32_t     id = -1;
    OooIrOp     op = ON_NOP;
    OooValType  vt = OVT_VOID;
    int32_t     a[4] = {-1, -1, -1, -1};
    uint8_t     nargs = 0;
    uint64_t    imm_u64 = 0;
    int64_t     imm_i64 = 0;
    uint32_t    imm_u32 = 0;
    OooMemClass mem_cls = OMC_UNKNOWN;
    int32_t     mem_base_sym = -1;
    int64_t     mem_off_sym  = 0;
    bool        dead = false;
    int32_t     pair_id = -1;
};

static inline bool is_ooo_load(OooIrOp op) {
    return op == ON_LOAD_INT || op == ON_LOAD_INT32 || op == ON_LOAD_F32 || op == ON_LOAD_V2_F32 || op == ON_LOAD_V2_U64;
}
static inline bool is_ooo_pred_load(OooIrOp op) {
    return op == ON_PRED_LOAD_INT || op == ON_PRED_LOAD_INT32 || op == ON_PRED_LOAD_F32;
}
static inline bool is_ooo_store(OooIrOp op) {
    return op == ON_STORE_INT || op == ON_STORE_INT32 || op == ON_STORE_F32 || op == ON_STORE_F64_BOX;
}
static inline bool is_ooo_pure(OooIrOp op) {
    return !is_ooo_load(op) && !is_ooo_pred_load(op) && !is_ooo_store(op) && op != ON_ADD_ICNT32 && op != ON_NOP;
}
static inline int ooo_sm86_latency(OooIrOp op) {
    switch (op) {
        case ON_LOAD_INT: case ON_LOAD_INT32: case ON_LOAD_F32: case ON_LOAD_V2_F32: case ON_LOAD_V2_U64:
        case ON_PRED_LOAD_INT: case ON_PRED_LOAD_INT32: case ON_PRED_LOAD_F32: return 36; // [P2-D + P3-B]
        case ON_EXTRACT_V2_F32_HI: case ON_EXTRACT_V2_U64_HI: return 1;
        case ON_FDIV: case ON_FSQRT: return 24;
        case ON_DIVS64: case ON_DIVU64: case ON_REMS64: case ON_REMU64:
        case ON_DIVS32_SEXT: case ON_DIVU32_SEXT: case ON_REMS32_SEXT: case ON_REMU32_SEXT:
        case ON_DIVS32: case ON_DIVU32: case ON_REMS32: case ON_REMU32: return 40;
        case ON_MUL64: case ON_MUL32_SEXT: case ON_MUL32: return 8;
        case ON_FADD: case ON_FSUB: case ON_FMUL:
        case ON_FMA: case ON_FMSUB: case ON_FNMSUB: case ON_FNMADD:
        case ON_FCVT_S_W: case ON_FCVT_S_WU: case ON_FCVT_S_L: case ON_FCVT_S_LU:
        case ON_FCVT_W_S: case ON_FCVT_WU_S: case ON_FCVT_L_S: case ON_FCVT_LU_S:
        case ON_FCVT_S_W32: case ON_FCVT_S_WU32: case ON_FCVT_W_S32: case ON_FCVT_WU_S32: return 4;
        case ON_STORE_INT: case ON_STORE_INT32: case ON_STORE_F32: case ON_STORE_F64_BOX: return 4;
        default: return 2;
    }
}

struct OooBlock {
    uint32_t bid = 0;
    uint64_t start_pc = 0;
    uint64_t end_pc   = 0;
    uint64_t page_base = 0;
    bool     eligible = false; // Can be lifted & emitted via SSA OoO!
    bool     removed  = false; // Absorbed by hyperblock if-conversion or spec FP fusion!
    bool     is_hyperblock = false;
    bool     has_fp_write  = false;
    bool     has_back_loop = false;
    std::vector<DecInsn> insns;
    std::vector<uint32_t> succs, preds;
    uint32_t g_use = 0, g_def = 0, f_use = 0, f_def = 0;
    uint32_t g_live_in = 0, g_live_out = 0, f_live_in = 0, f_live_out = 0;
    uint64_t kz_in[32] = {};
    uint32_t sext32_in = 1u;
    uint32_t zext32_in = 1u; // Exact zero-extended 32-bit provenance mask!

    std::vector<OooNode> ir;
    int32_t  final_gpr[32];
    int32_t  final_fpr[32];
    enum TermK : uint8_t { OT_FALL, OT_JMP, OT_BR, OT_JALR } term_kind = OT_FALL;
    int32_t  term_pred = -1;
    bool     term_inv  = false;
    uint64_t term_tgt  = 0;
    uint64_t term_fall = 0;
    int32_t  term_jalr_rs1 = -1;
    int64_t  term_jalr_imm = 0;
    uint32_t term_jalr_rd  = 0;
    uint64_t term_jalr_ret_pc = 0;
    int32_t  icnt_ssa = -1;
    uint32_t icnt_static = 0;
    std::vector<int32_t> sched_order;

    OooBlock() {
        for (int i = 0; i < 32; ++i) { final_gpr[i] = -1; final_fpr[i] = -1; }
    }
};

struct OooPlan {
    bool active = false;
    std::vector<OooBlock> blks;
    uint32_t ooo_blocks    = 0;
    uint32_t hyperblocks   = 0;
    uint32_t tail_dups     = 0;
    uint32_t vec_f32_loads = 0;
    uint32_t vec_u64_loads = 0;
    uint32_t spec_fp_fuses = 0;
};

struct OooIrBuilder {
    OooBlock& blk;
    uint64_t  root_start_pc;
    bool      fp32_native;
    int32_t   gpr[32];
    int32_t   fpr[32];
    uint32_t  sext32_mask = 1u;
    apex::narrow::NarrowKind gpr_nk[32]; // Exact per-GPR NarrowKind (sext32/zext32)
    std::unordered_map<uint64_t, int32_t> cse_map;

    struct SymAddr { int32_t base = -1; int64_t off = 0; OooMemClass cls = OMC_UNKNOWN; };
    std::vector<SymAddr> sym_addr;

    struct StoreEntry { int32_t base; int64_t off; OooMemClass cls; uint32_t sz; bool is_fp; int32_t val_ssa; };
    std::vector<StoreEntry> active_stores;

    OooIrBuilder(OooBlock& b, bool f32n) : blk(b), root_start_pc(b.start_pc), fp32_native(f32n) {
        blk.ir.clear();
        sext32_mask = b.sext32_in | 1u;
        for (int i = 0; i < 32; ++i) {
            gpr[i] = -1; fpr[i] = -1;
            uint8_t k = 0;
            if ((b.sext32_in >> i) & 1u) k |= apex::narrow::NK_SEXT32;
            if ((b.zext32_in >> i) & 1u) k |= apex::narrow::NK_ZEXT32;
            gpr_nk[i] = static_cast<apex::narrow::NarrowKind>(k);
        }
        gpr_nk[0] = apex::narrow::NK_BOTH32;
    }

    int32_t emit(OooNode n) {
        n.id = (int32_t)blk.ir.size();
        if (is_ooo_pure(n.op) && n.op != ON_READ_GPR && n.op != ON_READ_FPR) {
            uint64_t key = ((uint64_t)n.op << 48) ^ ((uint64_t)n.vt << 44) ^ ((uint64_t)n.imm_u32 << 32) ^
                           n.imm_u64 ^ ((uint64_t)n.imm_i64 * 0x9e3779b97f4a7c15ULL);
            for (int i = 0; i < n.nargs; ++i) key = (key * 1315423911ULL) ^ (uint64_t)(n.a[i] + 17);
            auto it = cse_map.find(key);
            if (it != cse_map.end()) {
                const auto& ex = blk.ir[it->second];
                if (ex.op == n.op && ex.vt == n.vt && ex.nargs == n.nargs &&
                    ex.imm_u64 == n.imm_u64 && ex.imm_i64 == n.imm_i64 && ex.imm_u32 == n.imm_u32 &&
                    std::memcmp(ex.a, n.a, sizeof(n.a)) == 0)
                    return it->second;
            }
            cse_map[key] = n.id;
        }
        blk.ir.push_back(n);
        SymAddr sa{n.id, 0, OMC_UNKNOWN};
        if (n.op == ON_READ_GPR) {
            sa.cls = (n.imm_u32 == 2) ? OMC_STACK : OMC_GLOBAL;
        } else if (n.op == ON_ADD64 && n.nargs == 2) {
            const auto& n0 = blk.ir[n.a[0]];
            const auto& n1 = blk.ir[n.a[1]];
            if (n1.op == ON_CONST_U64) { sa = sym_addr[n.a[0]]; sa.off += (int64_t)n1.imm_u64; }
            else if (n0.op == ON_CONST_U64) { sa = sym_addr[n.a[1]]; sa.off += (int64_t)n0.imm_u64; }
            else {
                const auto& s0 = sym_addr[n.a[0]];
                const auto& s1 = sym_addr[n.a[1]];
                if (s0.cls == OMC_STACK || s1.cls == OMC_STACK) sa.cls = OMC_STACK;
                else if (s0.cls == OMC_GLOBAL || s1.cls == OMC_GLOBAL) sa.cls = OMC_GLOBAL;
                int32_t b0 = (s0.off != 0 || s1.off != 0) ? s0.base : n.a[0];
                int32_t b1 = (s0.off != 0 || s1.off != 0) ? s1.base : n.a[1];
                if (b0 > b1) std::swap(b0, b1);
                sa.off  = s0.off + s1.off;
                sa.base = -((b0 + 1) * 65536 + (b1 + 1));
            }
        }
        sym_addr.push_back(sa);
        return n.id;
    }

    int32_t mk_c64(uint64_t v)  { OooNode n; n.op = ON_CONST_U64;  n.vt = OVT_U64;  n.imm_u64 = v; return emit(n); }
    int32_t mk_c32(uint32_t v)  { OooNode n; n.op = ON_CONST_U32;  n.vt = OVT_U32;  n.imm_u32 = v; return emit(n); }
    int32_t mk_cf32(uint32_t b) { OooNode n; n.op = ON_CONST_F32;  n.vt = OVT_F32;  n.imm_u32 = b; return emit(n); }
    int32_t mk_cp(bool v)       { OooNode n; n.op = ON_CONST_PRED; n.vt = OVT_PRED; n.imm_u32 = v ? 1u : 0u; return emit(n); }

    // Lazy materialization helpers between OVT_U32 and OVT_U64
    int32_t to_u64(int32_t id, apex::narrow::NarrowKind nk) {
        if (id < 0) return mk_c64(0);
        const auto& n = blk.ir[id];
        if (n.vt == OVT_U64) return id;
        if (n.op == ON_CONST_U32) return mk_c64(apex::narrow::extend_const32_to_u64(n.imm_u32, nk));
        OooNode ext;
        ext.op = (nk == apex::narrow::NK_SEXT32) ? ON_SEXT32_W : ON_ZEXT32_W;
        ext.vt = OVT_U64; ext.a[0] = id; ext.nargs = 1;
        return emit(ext);
    }
    int32_t to_u32(int32_t id) {
        if (id < 0) return mk_c32(0);
        const auto& n = blk.ir[id];
        if (n.vt == OVT_U32) return id;
        if (n.op == ON_CONST_U64) return mk_c32((uint32_t)n.imm_u64);
        if (n.op == ON_SEXT32_W || n.op == ON_ZEXT32_W) return n.a[0];
        OooNode tr; tr.op = ON_TRUNC32; tr.vt = OVT_U32; tr.a[0] = id; tr.nargs = 1;
        return emit(tr);
    }
    apex::narrow::NarrowKind gpr_kind(uint32_t r) const {
        return (r == 0) ? apex::narrow::NK_BOTH32 : gpr_nk[r];
    }

    int32_t read_gpr(uint32_t r) {
        if (r == 0) return mk_c64(0);
        if (gpr[r] < 0) { OooNode n; n.op = ON_READ_GPR; n.vt = OVT_U64; n.imm_u32 = r; gpr[r] = emit(n); }
        return to_u64(gpr[r], gpr_nk[r]); // Materialize OVT_U32 lazily only when 64-bit value needed!
    }
    int32_t read_gpr32(uint32_t r) { // Zero-overhead 32-bit operand read!
        if (r == 0) return mk_c32(0);
        if (gpr[r] < 0) { OooNode n; n.op = ON_READ_GPR; n.vt = OVT_U64; n.imm_u32 = r; gpr[r] = emit(n); }
        return to_u32(gpr[r]);
    }
    int32_t read_fpr(uint32_t r) {
        if (fpr[r] < 0) { OooNode n; n.op = ON_READ_FPR; n.vt = OVT_F32; n.imm_u32 = r; fpr[r] = emit(n); }
        return fpr[r];
    }
    void write_gpr_nk(uint32_t r, int32_t v, apex::narrow::NarrowKind nk) {
        if (r == 0) return;
        static const bool kNoNarrow = (std::getenv("GPUVM_NO_NARROW") != nullptr);
        if (kNoNarrow && v >= 0 && blk.ir[v].vt == OVT_U32) {
            v = to_u64(v, nk);
            nk = apex::narrow::NK_FULL64;
        }
        gpr[r] = v;
        gpr_nk[r] = kNoNarrow ? apex::narrow::NK_FULL64 : nk;
        if (!kNoNarrow && (nk & apex::narrow::NK_SEXT32)) sext32_mask |= (1u << r); else sext32_mask &= ~(1u << r);
    }
    void write_gpr(uint32_t r, int32_t v, bool is_s32 = false) {
        write_gpr_nk(r, v, is_s32 ? apex::narrow::NK_SEXT32 : apex::narrow::NK_FULL64);
    }
    void write_fpr(uint32_t r, int32_t v) { fpr[r] = v; blk.has_fp_write = true; }

    bool is_c64(int32_t id, uint64_t& out) const {
        if (id >= 0 && blk.ir[id].op == ON_CONST_U64) { out = blk.ir[id].imm_u64; return true; }
        return false;
    }
    bool is_c32(int32_t id, uint32_t& out) const {
        if (id >= 0 && blk.ir[id].op == ON_CONST_U32) { out = blk.ir[id].imm_u32; return true; }
        return false;
    }
    bool is_node_sext32(int32_t id) const {
        if (id < 0) return false;
        const auto& n = blk.ir[id];
        switch (n.op) {
            case ON_READ_GPR: return (blk.sext32_in >> n.imm_u32) & 1u;
            case ON_ADD32_SEXT: case ON_SUB32_SEXT: case ON_SHL32_SEXT:
            case ON_SRL32_SEXT: case ON_SRA32_SEXT: case ON_MUL32_SEXT:
            case ON_DIVS32_SEXT: case ON_DIVU32_SEXT: case ON_REMS32_SEXT: case ON_REMU32_SEXT:
            case ON_SEXT32: case ON_SEXT32_W: case ON_FMV_X_W: return true;
            case ON_CONST_U64: return (int64_t)n.imm_u64 == (int64_t)(int32_t)n.imm_u64;
            case ON_LOAD_INT: return (n.imm_u32 == 0 || n.imm_u32 == 1 || n.imm_u32 == 2 || n.imm_u32 == 4 || n.imm_u32 == 5);
            default: return false;
        }
    }

    // Native 32-bit SSA arithmetic constructors with constant folding & reassociation!
    int32_t mk_add32(int32_t x, int32_t y) {
        uint32_t cx, cy;
        bool hx = is_c32(x, cx), hy = is_c32(y, cy);
        if (hx && hy) return mk_c32(cx + cy);
        if (hy && cy == 0u) return x;
        if (hx && cx == 0u) return y;
        if (hx && !hy) { std::swap(x, y); std::swap(cx, cy); hy = true; }
        if (hy && blk.ir[x].op == ON_ADD32 && blk.ir[x].nargs == 2) {
            uint32_t c1;
            if (is_c32(blk.ir[x].a[1], c1)) {
                uint32_t sum = c1 + cy;
                if (sum == 0u) return blk.ir[x].a[0];
                return mk_add32(blk.ir[x].a[0], mk_c32(sum));
            }
        }
        OooNode n; n.op = ON_ADD32; n.vt = OVT_U32; n.a[0] = x; n.a[1] = y; n.nargs = 2;
        return emit(n);
    }
    int32_t mk_bin32(OooIrOp op, int32_t x, int32_t y) {
        if (op == ON_ADD32) return mk_add32(x, y);
        uint32_t cx, cy;
        bool hx = is_c32(x, cx), hy = is_c32(y, cy);
        if (hx && hy) {
            switch (op) {
                case ON_SUB32: return mk_c32(cx - cy);
                case ON_AND32: return mk_c32(cx & cy);
                case ON_OR32:  return mk_c32(cx | cy);
                case ON_XOR32: return mk_c32(cx ^ cy);
                case ON_SHL32: return mk_c32(cx << (cy & 31u));
                case ON_SRL32: return mk_c32(cx >> (cy & 31u));
                case ON_SRA32: return mk_c32((uint32_t)((int32_t)cx >> (cy & 31u)));
                case ON_MUL32: return mk_c32(cx * cy);
                default: break;
            }
        }
        if (hy) {
            if ((op == ON_SUB32 || op == ON_OR32 || op == ON_XOR32 || op == ON_SHL32 || op == ON_SRL32 || op == ON_SRA32) && cy == 0u) return x;
            if (op == ON_AND32 && cy == 0xFFFFFFFFu) return x;
            if (op == ON_AND32 && cy == 0u) return mk_c32(0u);
        }
        if (hx && cx == 0u && (op == ON_OR32 || op == ON_XOR32)) return y;
        OooNode n; n.op = op; n.vt = OVT_U32; n.a[0] = x; n.a[1] = y; n.nargs = 2;
        return emit(n);
    }
    int32_t mk_icmp_regs(uint32_t cmp_op, uint32_t rs1, uint32_t rs2) {
        const char* dummy = nullptr; uint32_t c32 = cmp_op;
        if (apex::narrow::can_narrow_cmp(cmp_op, gpr_kind(rs1), gpr_kind(rs2), dummy, &c32)) {
            int32_t a = read_gpr32(rs1), b = read_gpr32(rs2);
            uint32_t ca, cb;
            if (is_c32(a, ca) && is_c32(b, cb)) {
                bool r = (c32==0)?(ca==cb):(c32==1)?(ca!=cb):(c32==2)?((int32_t)ca<(int32_t)cb):(c32==3)?((int32_t)ca>=(int32_t)cb):(c32==4)?(ca<cb):(ca>=cb);
                return mk_cp(r);
            }
            OooNode c; c.op = ON_ICMP32; c.vt = OVT_PRED; c.imm_u32 = c32; c.a[0] = a; c.a[1] = b; c.nargs = 2;
            return emit(c);
        }
        int32_t a = read_gpr(rs1), b = read_gpr(rs2);
        OooNode c; c.op = ON_ICMP; c.vt = OVT_PRED; c.imm_u32 = cmp_op; c.a[0] = a; c.a[1] = b; c.nargs = 2;
        return emit(c);
    }
    int32_t mk_icmp_imm(uint32_t cmp_op, uint32_t rs1, int64_t imm) {
        const char* dummy = nullptr; uint32_t c32 = cmp_op;
        apex::narrow::NarrowKind ki = apex::narrow::narrow_kind_of_const((uint64_t)imm);
        if (apex::narrow::can_narrow_cmp(cmp_op, gpr_kind(rs1), ki, dummy, &c32)) {
            int32_t a = read_gpr32(rs1), b = mk_c32((uint32_t)imm);
            uint32_t ca;
            if (is_c32(a, ca)) {
                uint32_t cb = (uint32_t)imm;
                bool r = (c32==0)?(ca==cb):(c32==1)?(ca!=cb):(c32==2)?((int32_t)ca<(int32_t)cb):(c32==3)?((int32_t)ca>=(int32_t)cb):(c32==4)?(ca<cb):(ca>=cb);
                return mk_cp(r);
            }
            OooNode c; c.op = ON_ICMP32; c.vt = OVT_PRED; c.imm_u32 = c32; c.a[0] = a; c.a[1] = b; c.nargs = 2;
            return emit(c);
        }
        int32_t a = read_gpr(rs1);
        OooNode c; c.op = ON_ICMP; c.vt = OVT_PRED; c.imm_u32 = cmp_op; c.a[0] = a; c.a[1] = mk_c64((uint64_t)imm); c.nargs = 2;
        return emit(c);
    }

    int32_t mk_add64(int32_t x, int32_t y) {
        uint64_t cx, cy;
        bool hx = is_c64(x, cx), hy = is_c64(y, cy);
        if (hx && hy) return mk_c64(cx + cy);
        if (hy && cy == 0) return x;
        if (hx && cx == 0) return y;
        if (hx && !hy) { std::swap(x, y); std::swap(cx, cy); hy = true; }
        if (hy && blk.ir[x].op == ON_PC_REL) {
            OooNode pn; pn.op = ON_PC_REL; pn.vt = OVT_U64;
            pn.imm_i64 = blk.ir[x].imm_i64 + (int64_t)cy;
            return emit(pn);
        }
        if (hy && blk.ir[x].op == ON_ADD64 && blk.ir[x].nargs == 2) {
            uint64_t c1;
            if (is_c64(blk.ir[x].a[1], c1)) {
                uint64_t sum = c1 + cy;
                if (sum == 0) return blk.ir[x].a[0];
                return mk_add64(blk.ir[x].a[0], mk_c64(sum));
            }
        }
        OooNode n; n.op = ON_ADD64; n.vt = OVT_U64; n.a[0] = x; n.a[1] = y; n.nargs = 2;
        return emit(n);
    }

    int32_t mk_bin64(OooIrOp op, int32_t x, int32_t y) {
        if (op == ON_ADD64) return mk_add64(x, y);
        uint64_t cx, cy;
        bool hx = is_c64(x, cx), hy = is_c64(y, cy);
        if (hx && hy) {
            switch (op) {
                case ON_SUB64: return mk_c64(cx - cy);
                case ON_AND64: return mk_c64(cx & cy);
                case ON_OR64:  return mk_c64(cx | cy);
                case ON_XOR64: return mk_c64(cx ^ cy);
                case ON_SHL64: return mk_c64(cx << (cy & 63u));
                case ON_SRL64: return mk_c64(cx >> (cy & 63u));
                case ON_SRA64: return mk_c64((uint64_t)((int64_t)cx >> (cy & 63u)));
                case ON_MUL64: return mk_c64(cx * cy);
                default: break;
            }
        }
        if (hy) {
            if ((op == ON_SUB64 || op == ON_OR64 || op == ON_XOR64 || op == ON_SHL64 || op == ON_SRL64 || op == ON_SRA64) && cy == 0)
                return x;
            if (op == ON_AND64 && cy == ~0ULL) return x;
            if (op == ON_AND64 && cy == 0) return mk_c64(0);
            if (op == ON_SRL64 && cy == 32 && blk.ir[x].op == ON_SHL64) {
                uint64_t sh1;
                if (is_c64(blk.ir[x].a[1], sh1) && sh1 == 32) {
                    OooNode zn; zn.op = ON_ZEXT32; zn.vt = OVT_U64; zn.a[0] = blk.ir[x].a[0]; zn.nargs = 1;
                    return emit(zn);
                }
            }
        }
        if (hx && cx == 0 && (op == ON_OR64 || op == ON_XOR64)) return y;
        OooNode n; n.op = op; n.vt = OVT_U64; n.a[0] = x; n.a[1] = y; n.nargs = 2;
        return emit(n);
    }

    int32_t mk_add32_sext(int32_t x, int32_t y, bool x_is_s32) {
        uint64_t cx, cy;
        bool hx = is_c64(x, cx), hy = is_c64(y, cy);
        if (hx && hy) return mk_c64((uint64_t)(int64_t)(int32_t)((uint32_t)cx + (uint32_t)cy));
        if (hy && blk.ir[x].op == ON_ADD32_SEXT && blk.ir[x].nargs == 2) {
            uint64_t c1;
            if (is_c64(blk.ir[x].a[1], c1)) {
                int32_t sum = (int32_t)((uint32_t)c1 + (uint32_t)cy);
                if (sum == 0) {
                    int32_t orig = blk.ir[x].a[0];
                    if (is_node_sext32(orig)) return orig;
                    OooNode sn; sn.op = ON_SEXT32; sn.vt = OVT_U64; sn.a[0] = orig; sn.nargs = 1;
                    return emit(sn);
                }
                return mk_add32_sext(blk.ir[x].a[0], mk_c64((uint64_t)(int64_t)sum), is_node_sext32(blk.ir[x].a[0]));
            }
        }
        if (hy && (uint32_t)cy == 0) {
            if (x_is_s32 || is_node_sext32(x)) return x;
            OooNode sn; sn.op = ON_SEXT32; sn.vt = OVT_U64; sn.a[0] = x; sn.nargs = 1;
            return emit(sn);
        }
        OooNode n; n.op = ON_ADD32_SEXT; n.vt = OVT_U64; n.a[0] = x; n.a[1] = y; n.nargs = 2;
        return emit(n);
    }

    int32_t mk_pnot(int32_t p) {
        if (blk.ir[p].op == ON_CONST_PRED) return mk_cp(blk.ir[p].imm_u32 == 0);
        if (blk.ir[p].op == ON_PRED_NOT) return blk.ir[p].a[0];
        OooNode n; n.op = ON_PRED_NOT; n.vt = OVT_PRED; n.a[0] = p; n.nargs = 1; return emit(n);
    }
    int32_t mk_pand(int32_t p1, int32_t p2) {
        if (blk.ir[p1].op == ON_CONST_PRED) return blk.ir[p1].imm_u32 ? p2 : p1;
        if (blk.ir[p2].op == ON_CONST_PRED) return blk.ir[p2].imm_u32 ? p1 : p2;
        if (p1 == p2) return p1;
        auto chk = [&](int32_t np, int32_t gp) -> bool {
            if (blk.ir[np].op == ON_PRED_NOT) {
                const auto& c1 = blk.ir[blk.ir[np].a[0]]; const auto& c2 = blk.ir[gp];
                if (c1.op == ON_FCMP && c2.op == ON_FCMP && c1.imm_u32 == 1 && c2.imm_u32 == 1 &&
                    c1.a[0] == c2.a[1] && c1.a[1] == c2.a[0]) return true;
            }
            return false;
        };
        if (chk(p1, p2)) return p2;
        if (chk(p2, p1)) return p1;
        OooNode n; n.op = ON_PRED_AND; n.vt = OVT_PRED; n.a[0] = p1; n.a[1] = p2; n.nargs = 2; return emit(n);
    }
    int32_t mk_por(int32_t p1, int32_t p2) {
        if (blk.ir[p1].op == ON_CONST_PRED) return blk.ir[p1].imm_u32 ? p1 : p2;
        if (blk.ir[p2].op == ON_CONST_PRED) return blk.ir[p2].imm_u32 ? p2 : p1;
        if (p1 == p2) return p1;
        OooNode n; n.op = ON_PRED_OR; n.vt = OVT_PRED; n.a[0] = p1; n.a[1] = p2; n.nargs = 2; return emit(n);
    }
    int32_t mk_selp(OooValType vt, int32_t p, int32_t tv, int32_t fv) {
        if (tv == fv) return tv;
        if (blk.ir[p].op == ON_CONST_PRED) return blk.ir[p].imm_u32 ? tv : fv;
        if (blk.ir[p].op == ON_PRED_NOT) { p = blk.ir[p].a[0]; std::swap(tv, fv); }
        // IEEE-754 exact min/max collapse (valid for ALL floats including NaN!)
        if ((vt == OVT_F32 || vt == OVT_U64) &&
            (blk.ir[fv].op == ON_SELP_F32 || blk.ir[fv].op == ON_SELP_U64) &&
            blk.ir[fv].a[1] == tv) {
            int32_t p2 = blk.ir[fv].a[0];
            if (blk.ir[p2].op == ON_PRED_AND) {
                int32_t q0 = blk.ir[p2].a[0], q1 = blk.ir[p2].a[1];
                if (blk.ir[q1].op == ON_PRED_NOT && blk.ir[q1].a[0] == p && blk.ir[q0].op == ON_PRED_NOT) {
                    int32_t p_orig = blk.ir[q0].a[0];
                    const auto& c1 = blk.ir[p_orig]; const auto& c2 = blk.ir[p];
                    if (c1.op == ON_FCMP && c2.op == ON_FCMP && c1.imm_u32 == 1 && c2.imm_u32 == 1 &&
                        c1.a[0] == c2.a[1] && c1.a[1] == c2.a[0]) {
                        return mk_selp(vt, p_orig, blk.ir[fv].a[2], tv);
                    }
                }
            }
        }
        OooNode n;
        n.op = (vt == OVT_F32) ? ON_SELP_F32 : (vt == OVT_U32 ? ON_SELP_U32 : ON_SELP_U64);
        n.vt = vt; n.a[0] = p; n.a[1] = tv; n.a[2] = fv; n.nargs = 3;
        return emit(n);
    }

    void lower_insn(const DecInsn& ri, int32_t pred_ssa = -1) {
        using namespace apex::narrow;
        uint32_t insn = ri.insn, op = insn & 0x7Fu, rd = (insn >> 7) & 31u, f3 = (insn >> 12) & 7u;
        uint32_t rs1 = (insn >> 15) & 31u, rs2 = (insn >> 20) & 31u, rs3 = (insn >> 27) & 31u;
        uint32_t f7 = (insn >> 25) & 0x7Fu;
        switch (op) {
            case 0x37: if (rd) { int64_t v = rv_imm_u(insn); write_gpr_nk(rd, mk_c32((uint32_t)v), narrow_kind_from_u32_sext((uint32_t)v)); } break;
            case 0x17: if (rd) {
                OooNode pn; pn.op = ON_PC_REL; pn.vt = OVT_U64;
                pn.imm_i64 = (int64_t)(ri.phys_pc - root_start_pc) + rv_imm_u(insn);
                write_gpr_nk(rd, emit(pn), NK_FULL64);
            } break;
            case 0x13: { // Narrow 32-bit OP-IMM
                if (!rd) break;
                int64_t imm = rv_imm_i(insn);
                NarrowKind k1 = gpr_kind(rs1);
                switch (f3) {
                    case 0: // ADDI
                        if (rs1 == 0) {
                            write_gpr_nk(rd, mk_c32((uint32_t)imm), narrow_kind_from_u32_sext((uint32_t)imm));
                        } else if (imm == 0) {
                            if (gpr[rs1] >= 0 && blk.ir[gpr[rs1]].vt == OVT_U32) write_gpr_nk(rd, gpr[rs1], k1);
                            else write_gpr_nk(rd, read_gpr(rs1), k1);
                        } else {
                            int32_t res = mk_add64(read_gpr(rs1), mk_c64((uint64_t)imm));
                            uint64_t cv;
                            if (is_c64(res, cv)) {
                                NarrowKind ck = narrow_kind_of_const(cv);
                                if (ck != NK_FULL64) write_gpr_nk(rd, mk_c32((uint32_t)cv), ck);
                                else write_gpr_nk(rd, res, NK_FULL64);
                            } else {
                                write_gpr_nk(rd, res, NK_FULL64);
                            }
                        }
                        break;
                    case 2: // SLTI
                        write_gpr_nk(rd, mk_selp(OVT_U32, mk_icmp_imm(2u, rs1, imm), mk_c32(1u), mk_c32(0u)), NK_BOTH32);
                        break;
                    case 3: // SLTIU
                        write_gpr_nk(rd, mk_selp(OVT_U32, mk_icmp_imm(4u, rs1, imm), mk_c32(1u), mk_c32(0u)), NK_BOTH32);
                        break;
                    case 4: // XORI
                        if (k1 & NK_SEXT32)
                            write_gpr_nk(rd, mk_bin32(ON_XOR32, read_gpr32(rs1), mk_c32((uint32_t)imm)), (imm >= 0 && k1 == NK_BOTH32) ? NK_BOTH32 : NK_SEXT32);
                        else if (imm >= 0 && (k1 & NK_ZEXT32))
                            write_gpr_nk(rd, mk_bin32(ON_XOR32, read_gpr32(rs1), mk_c32((uint32_t)imm)), NK_ZEXT32);
                        else
                            write_gpr_nk(rd, mk_bin64(ON_XOR64, read_gpr(rs1), mk_c64((uint64_t)imm)), NK_FULL64);
                        break;
                    case 6: // ORI
                        if (k1 & NK_SEXT32)
                            write_gpr_nk(rd, mk_bin32(ON_OR32, read_gpr32(rs1), mk_c32((uint32_t)imm)), (imm >= 0 && k1 == NK_BOTH32) ? NK_BOTH32 : NK_SEXT32);
                        else if (imm >= 0 && (k1 & NK_ZEXT32))
                            write_gpr_nk(rd, mk_bin32(ON_OR32, read_gpr32(rs1), mk_c32((uint32_t)imm)), NK_ZEXT32);
                        else
                            write_gpr_nk(rd, mk_bin64(ON_OR64, read_gpr(rs1), mk_c64((uint64_t)imm)), NK_FULL64);
                        break;
                    case 7: // ANDI
                        if (imm >= 0 && imm <= 0x7FFFFFFFLL)
                            write_gpr_nk(rd, mk_bin32(ON_AND32, read_gpr32(rs1), mk_c32((uint32_t)imm)), NK_BOTH32);
                        else if (k1 & NK_SEXT32)
                            write_gpr_nk(rd, mk_bin32(ON_AND32, read_gpr32(rs1), mk_c32((uint32_t)imm)), (k1 == NK_BOTH32) ? NK_BOTH32 : NK_SEXT32);
                        else if (k1 & NK_ZEXT32)
                            write_gpr_nk(rd, mk_bin32(ON_AND32, read_gpr32(rs1), mk_c32((uint32_t)imm)), NK_ZEXT32);
                        else
                            write_gpr_nk(rd, mk_bin64(ON_AND64, read_gpr(rs1), mk_c64((uint64_t)imm)), NK_FULL64);
                        break;
                    case 1: // SLLI
                        write_gpr_nk(rd, mk_bin64(ON_SHL64, read_gpr(rs1), mk_c64((insn >> 20) & 63u)), NK_FULL64);
                        break;
                    case 5: { // SRLI / SRAI
                        uint32_t sh = (insn >> 20) & 63u;
                        if ((insn >> 26) == 0) {
                            if (sh < 32u && (k1 & NK_ZEXT32))
                                write_gpr_nk(rd, mk_bin32(ON_SRL32, read_gpr32(rs1), mk_c32(sh)), (sh > 0u) ? NK_BOTH32 : k1);
                            else
                                write_gpr_nk(rd, mk_bin64(ON_SRL64, read_gpr(rs1), mk_c64(sh)), (sh >= 33u) ? NK_BOTH32 : (sh == 32u ? NK_ZEXT32 : NK_FULL64));
                        } else {
                            if (sh < 32u && (k1 & NK_SEXT32))
                                write_gpr_nk(rd, mk_bin32(ON_SRA32, read_gpr32(rs1), mk_c32(sh)), (k1 == NK_BOTH32) ? NK_BOTH32 : NK_SEXT32);
                            else
                                write_gpr_nk(rd, mk_bin64(ON_SRA64, read_gpr(rs1), mk_c64(sh)), (sh >= 32u) ? NK_SEXT32 : NK_FULL64);
                        }
                        break;
                    }
                }
                break;
            }
            case 0x1B: { // Native 32-bit OVT_U32 OP-IMM-32!
                if (!rd) break;
                int32_t imm = (int32_t)rv_imm_i(insn);
                int32_t s1 = read_gpr32(rs1);
                if (f3 == 0) {
                    int32_t r32 = mk_add32(s1, mk_c32((uint32_t)imm));
                    uint32_t cv;
                    NarrowKind rk = is_c32(r32, cv) ? narrow_kind_from_u32_sext(cv) : NK_SEXT32;
                    write_gpr_nk(rd, r32, rk);
                } else {
                    uint32_t sh = rs2 & 31u;
                    OooIrOp sop = (f3 == 1) ? ON_SHL32 : (f7 == 0 ? ON_SRL32 : ON_SRA32);
                    int32_t r32 = mk_bin32(sop, s1, mk_c32(sh));
                    uint32_t cv;
                    NarrowKind rk = is_c32(r32, cv) ? narrow_kind_from_u32_sext(cv) : ((f3 == 5 && f7 == 0 && sh > 0u) ? NK_BOTH32 : NK_SEXT32);
                    write_gpr_nk(rd, r32, rk);
                }
                break;
            }
            case 0x33: { // OP with narrow SLT/SLTU and narrow bitwise AND/OR/XOR
                if (!rd) break;
                if (f7 == 0x01) {
                    int32_t s1 = read_gpr(rs1), s2 = read_gpr(rs2);
                    OooIrOp mop = (f3 == 0) ? ON_MUL64 : (f3 == 5) ? ON_DIVU64 : (f3 == 7) ? ON_REMU64 : (f3 == 4 ? ON_DIVS64 : ON_REMS64);
                    write_gpr_nk(rd, mk_bin64(mop, s1, s2), NK_FULL64);
                } else if (f7 == 0x20) {
                    write_gpr_nk(rd, mk_bin64(f3 == 0 ? ON_SUB64 : ON_SRA64, read_gpr(rs1), read_gpr(rs2)), NK_FULL64);
                } else {
                    switch (f3) {
                        case 0: write_gpr_nk(rd, mk_add64(read_gpr(rs1), read_gpr(rs2)), NK_FULL64); break;
                        case 1: write_gpr_nk(rd, mk_bin64(ON_SHL64, read_gpr(rs1), read_gpr(rs2)), NK_FULL64); break;
                        case 2: write_gpr_nk(rd, mk_selp(OVT_U32, mk_icmp_regs(2u, rs1, rs2), mk_c32(1u), mk_c32(0u)), NK_BOTH32); break;
                        case 3: write_gpr_nk(rd, mk_selp(OVT_U32, mk_icmp_regs(4u, rs1, rs2), mk_c32(1u), mk_c32(0u)), NK_BOTH32); break;
                        case 5: write_gpr_nk(rd, mk_bin64(ON_SRL64, read_gpr(rs1), read_gpr(rs2)), NK_FULL64); break;
                        case 4: case 6: case 7: {
                            NarrowKind k1 = gpr_kind(rs1), k2 = gpr_kind(rs2);
                            bool both_s = ((k1 & NK_SEXT32) != 0) && ((k2 & NK_SEXT32) != 0);
                            bool both_z = ((k1 & NK_ZEXT32) != 0) && ((k2 & NK_ZEXT32) != 0);
                            bool and_z  = (f3 == 7) && (((k1 & NK_ZEXT32) != 0) || ((k2 & NK_ZEXT32) != 0));
                            if (both_s || both_z || and_z) {
                                OooIrOp op32 = (f3 == 4) ? ON_XOR32 : (f3 == 6 ? ON_OR32 : ON_AND32);
                                NarrowKind rk = NK_SEXT32;
                                if (both_s && both_z) rk = NK_BOTH32;
                                else if (f3 == 7 && (k1 == NK_BOTH32 || k2 == NK_BOTH32)) rk = NK_BOTH32;
                                else if (both_z || and_z) rk = NK_ZEXT32;
                                write_gpr_nk(rd, mk_bin32(op32, read_gpr32(rs1), read_gpr32(rs2)), rk);
                            } else {
                                OooIrOp op64 = (f3 == 4) ? ON_XOR64 : (f3 == 6 ? ON_OR64 : ON_AND64);
                                write_gpr_nk(rd, mk_bin64(op64, read_gpr(rs1), read_gpr(rs2)), NK_FULL64);
                            }
                            break;
                        }
                    }
                }
                break;
            }
            case 0x3B: { // Native 32-bit OVT_U32 OP-32!
                if (!rd) break;
                int32_t s1 = read_gpr32(rs1), s2 = read_gpr32(rs2);
                OooIrOp op32;
                if (f7 == 0x01) op32 = (f3 == 0) ? ON_MUL32 : (f3 == 4) ? ON_DIVS32 : (f3 == 5) ? ON_DIVU32 : (f3 == 6) ? ON_REMS32 : ON_REMU32;
                else if (f7 == 0x20) op32 = (f3 == 0) ? ON_SUB32 : ON_SRA32;
                else op32 = (f3 == 0) ? ON_ADD32 : (f3 == 1) ? ON_SHL32 : ON_SRL32;
                int32_t r32 = mk_bin32(op32, s1, s2);
                uint32_t cv;
                write_gpr_nk(rd, r32, is_c32(r32, cv) ? narrow_kind_from_u32_sext(cv) : NK_SEXT32);
                break;
            }
            case 0x03: { // [P2-D + P3-B] Sub-64-bit LOAD -> ON_LOAD_INT32, or ON_PRED_LOAD_* when predicated!
                int64_t imm = rv_imm_i(insn);
                int32_t base = read_gpr(rs1);
                SymAddr sa = sym_addr[base]; sa.off += imm;
                uint32_t sz = 1u << (f3 & 3u);
                if (pred_ssa >= 0) {
                    if (f3 == 3) {
                        OooNode n; n.op = ON_PRED_LOAD_INT; n.vt = OVT_U64; n.a[0] = base; n.a[1] = pred_ssa; n.nargs = 2;
                        n.imm_u32 = f3; n.imm_i64 = imm;
                        n.mem_cls = sa.cls; n.mem_base_sym = sa.base; n.mem_off_sym = sa.off;
                        int32_t res = emit(n);
                        if (rd) write_gpr_nk(rd, res, NK_FULL64);
                    } else {
                        OooNode n; n.op = ON_PRED_LOAD_INT32; n.vt = OVT_U32; n.a[0] = base; n.a[1] = pred_ssa; n.nargs = 2;
                        n.imm_u32 = f3; n.imm_i64 = imm;
                        n.mem_cls = sa.cls; n.mem_base_sym = sa.base; n.mem_off_sym = sa.off;
                        int32_t res = emit(n);
                        NarrowKind rk = (f3 == 6) ? NK_ZEXT32 : ((f3 == 4 || f3 == 5) ? NK_BOTH32 : NK_SEXT32);
                        if (rd) write_gpr_nk(rd, res, rk);
                    }
                    break;
                }
                if (rd != 0) {
                    for (int si = (int)active_stores.size() - 1; si >= 0; --si) {
                        const auto& se = active_stores[si];
                        if (!se.is_fp && se.base == sa.base && se.off == sa.off && se.sz == sz) {
                            int32_t fwd = se.val_ssa;
                            if (f3 == 2) { write_gpr_nk(rd, to_u32(fwd), NK_SEXT32); return; }
                            else if (f3 == 6) { write_gpr_nk(rd, to_u32(fwd), NK_ZEXT32); return; }
                            else if (f3 == 3) { write_gpr_nk(rd, fwd, is_node_sext32(fwd) ? NK_SEXT32 : NK_FULL64); return; }
                        }
                        bool non_alias = (se.cls == OMC_STACK && sa.cls == OMC_GLOBAL) ||
                                         (se.cls == OMC_GLOBAL && sa.cls == OMC_STACK) ||
                                         (se.base == sa.base && (se.off + (int64_t)se.sz <= sa.off || sa.off + (int64_t)sz <= se.off));
                        if (!non_alias) break;
                    }
                }
                if (f3 == 3) {
                    OooNode n; n.op = ON_LOAD_INT; n.vt = OVT_U64; n.a[0] = base; n.nargs = 1;
                    n.imm_u32 = f3; n.imm_i64 = imm;
                    n.mem_cls = sa.cls; n.mem_base_sym = sa.base; n.mem_off_sym = sa.off;
                    int32_t res = emit(n);
                    if (rd) write_gpr_nk(rd, res, NK_FULL64);
                } else {
                    OooNode n; n.op = ON_LOAD_INT32; n.vt = OVT_U32; n.a[0] = base; n.nargs = 1;
                    n.imm_u32 = f3; n.imm_i64 = imm;
                    n.mem_cls = sa.cls; n.mem_base_sym = sa.base; n.mem_off_sym = sa.off;
                    int32_t res = emit(n);
                    NarrowKind rk = (f3 == 6) ? NK_ZEXT32 : ((f3 == 4 || f3 == 5) ? NK_BOTH32 : NK_SEXT32);
                    if (rd) write_gpr_nk(rd, res, rk);
                }
                break;
            }
            case 0x23: { // Sub-64-bit STORE -> native OVT_U32 ON_STORE_INT32!
                int64_t imm = rv_imm_s(insn);
                int32_t base = read_gpr(rs1);
                SymAddr sa = sym_addr[base]; sa.off += imm;
                uint32_t sz = 1u << (f3 & 3u);
                if (f3 == 3) {
                    int32_t val = read_gpr(rs2);
                    OooNode n; n.op = ON_STORE_INT; n.vt = OVT_VOID; n.a[0] = base; n.a[1] = val; n.nargs = 2;
                    n.imm_u32 = f3; n.imm_i64 = imm;
                    n.mem_cls = sa.cls; n.mem_base_sym = sa.base; n.mem_off_sym = sa.off;
                    emit(n);
                    active_stores.push_back({sa.base, sa.off, sa.cls, sz, false, val});
                } else {
                    int32_t val32 = read_gpr32(rs2);
                    OooNode n; n.op = ON_STORE_INT32; n.vt = OVT_VOID; n.a[0] = base; n.a[1] = val32; n.nargs = 2;
                    n.imm_u32 = f3; n.imm_i64 = imm;
                    n.mem_cls = sa.cls; n.mem_base_sym = sa.base; n.mem_off_sym = sa.off;
                    emit(n);
                    active_stores.push_back({sa.base, sa.off, sa.cls, sz, false, val32});
                }
                break;
            }
            case 0x07: {
                int64_t imm = rv_imm_i(insn);
                int32_t base = read_gpr(rs1);
                SymAddr sa = sym_addr[base]; sa.off += imm;
                if (pred_ssa >= 0) {
                    OooNode n; n.op = ON_PRED_LOAD_F32; n.vt = OVT_F32; n.a[0] = base; n.a[1] = pred_ssa; n.nargs = 2;
                    n.imm_u32 = f3; n.imm_i64 = imm;
                    n.mem_cls = sa.cls; n.mem_base_sym = sa.base; n.mem_off_sym = sa.off;
                    write_fpr(rd, emit(n));
                    break;
                }
                for (int si = (int)active_stores.size() - 1; si >= 0; --si) {
                    const auto& se = active_stores[si];
                    if (se.is_fp && se.base == sa.base && se.off == sa.off && se.sz == 4) {
                        write_fpr(rd, se.val_ssa); return;
                    }
                    bool non_alias = (se.cls == OMC_STACK && sa.cls == OMC_GLOBAL) ||
                                     (se.cls == OMC_GLOBAL && sa.cls == OMC_STACK) ||
                                     (se.base == sa.base && (se.off + (int64_t)se.sz <= sa.off || sa.off + 4 <= se.off));
                    if (!non_alias) break;
                }
                OooNode n; n.op = ON_LOAD_F32; n.vt = OVT_F32; n.a[0] = base; n.nargs = 1;
                n.imm_u32 = f3; n.imm_i64 = imm;
                n.mem_cls = sa.cls; n.mem_base_sym = sa.base; n.mem_off_sym = sa.off;
                write_fpr(rd, emit(n));
                break;
            }
            case 0x27: {
                int64_t imm = rv_imm_s(insn);
                int32_t base = read_gpr(rs1), val = read_fpr(rs2);
                SymAddr sa = sym_addr[base]; sa.off += imm;
                OooNode n; n.op = (f3 == 2) ? ON_STORE_F32 : ON_STORE_F64_BOX;
                n.vt = OVT_VOID; n.a[0] = base; n.a[1] = val; n.nargs = 2;
                n.imm_u32 = f3; n.imm_i64 = imm;
                n.mem_cls = sa.cls; n.mem_base_sym = sa.base; n.mem_off_sym = sa.off;
                emit(n);
                if (f3 == 2) active_stores.push_back({sa.base, sa.off, sa.cls, 4, true, val});
                else active_stores.clear();
                break;
            }
            case 0x43: case 0x47: case 0x4B: case 0x4F: {
                OooNode n;
                n.op = (op == 0x43) ? ON_FMA : (op == 0x47) ? ON_FMSUB : (op == 0x4B) ? ON_FNMSUB : ON_FNMADD;
                n.vt = OVT_F32; n.a[0] = read_fpr(rs1); n.a[1] = read_fpr(rs2); n.a[2] = read_fpr(rs3);
                n.nargs = 3; n.imm_u32 = f3;
                write_fpr(rd, emit(n));
                break;
            }
            case 0x53: {
                if (f7 == 0x00 || f7 == 0x04 || f7 == 0x08 || f7 == 0x0C || f7 == 0x2C) {
                    OooNode n; n.vt = OVT_F32; n.imm_u32 = f3;
                    n.op = (f7 == 0x00) ? ON_FADD : (f7 == 0x04) ? ON_FSUB : (f7 == 0x08) ? ON_FMUL : (f7 == 0x0C) ? ON_FDIV : ON_FSQRT;
                    n.a[0] = read_fpr(rs1);
                    if (f7 != 0x2C) { n.a[1] = read_fpr(rs2); n.nargs = 2; } else n.nargs = 1;
                    write_fpr(rd, emit(n));
                } else if (f7 == 0x10) {
                    if (rs1 == rs2) {
                        if (f3 == 0) write_fpr(rd, read_fpr(rs1));
                        else {
                            OooNode n; n.op = (f3 == 1) ? ON_FNEG : ON_FABS; n.vt = OVT_F32;
                            n.a[0] = read_fpr(rs1); n.nargs = 1; write_fpr(rd, emit(n));
                        }
                    } else {
                        OooNode n; n.op = (f3 == 0) ? ON_FSGNJ : (f3 == 1) ? ON_FSGNJN : ON_FSGNJX;
                        n.vt = OVT_F32; n.a[0] = read_fpr(rs1); n.a[1] = read_fpr(rs2); n.nargs = 2;
                        write_fpr(rd, emit(n));
                    }
                } else if (f7 == 0x50 && rd) { // FP compare -> OVT_U32 bool (NK_BOTH32)
                    OooNode c; c.op = ON_FCMP; c.vt = OVT_PRED;
                    c.imm_u32 = (f3 == 2) ? 0u : ((f3 == 1) ? 1u : 2u);
                    c.a[0] = read_fpr(rs1); c.a[1] = read_fpr(rs2); c.nargs = 2;
                    write_gpr_nk(rd, mk_selp(OVT_U32, emit(c), mk_c32(1u), mk_c32(0u)), apex::narrow::NK_BOTH32);
                } else if (f7 == 0x60 && rd) { // FCVT.W/WU.S -> OVT_U32
                    OooNode n; n.a[0] = read_fpr(rs1); n.nargs = 1; n.imm_u32 = f3;
                    if (rs2 <= 1) {
                        n.vt = OVT_U32; n.op = (rs2 == 0) ? ON_FCVT_W_S32 : ON_FCVT_WU_S32;
                        write_gpr_nk(rd, emit(n), apex::narrow::NK_SEXT32);
                    } else {
                        n.vt = OVT_U64; n.op = (rs2 == 2) ? ON_FCVT_L_S : ON_FCVT_LU_S;
                        write_gpr_nk(rd, emit(n), apex::narrow::NK_FULL64);
                    }
                } else if (f7 == 0x68) { // FCVT.S.W/WU consumes OVT_U32 directly!
                    OooNode n; n.vt = OVT_F32; n.nargs = 1; n.imm_u32 = f3;
                    if (rs2 <= 1) { n.op = (rs2 == 0) ? ON_FCVT_S_W32 : ON_FCVT_S_WU32; n.a[0] = read_gpr32(rs1); }
                    else          { n.op = (rs2 == 2) ? ON_FCVT_S_L   : ON_FCVT_S_LU;   n.a[0] = read_gpr(rs1); }
                    write_fpr(rd, emit(n));
                } else if (f7 == 0x70 && f3 == 0 && rd) { // FMV.X.W -> OVT_U32
                    OooNode n; n.op = ON_FMV_X_W32; n.vt = OVT_U32; n.a[0] = read_fpr(rs1); n.nargs = 1;
                    write_gpr_nk(rd, emit(n), apex::narrow::NK_SEXT32);
                } else if (f7 == 0x78) { // FMV.W.X consumes OVT_U32 directly!
                    if (rs1 == 0) write_fpr(rd, mk_cf32(0));
                    else { OooNode n; n.op = ON_FMV_W_X32; n.vt = OVT_F32; n.a[0] = read_gpr32(rs1); n.nargs = 1; write_fpr(rd, emit(n)); }
                }
                break;
            }
            default: break;
        }
    }

    int32_t build_br_pred(uint32_t insn, bool& inv_out) { // Exact 32-bit Cmp-Branch Fusion + ON_ICMP32!
        uint32_t f3 = (insn >> 12) & 7u, rs1 = (insn >> 15) & 31u, rs2 = (insn >> 20) & 31u;
        inv_out = false;
        if (f3 == 0 || f3 == 1) {
            int32_t raw1 = (rs1 == 0) ? -1 : gpr[rs1];
            int32_t raw2 = (rs2 == 0) ? -1 : gpr[rs2];
            uint32_t c2_32 = 1u; uint64_t c2_64 = 1ULL;
            bool rhs_zero = (rs2 == 0) || (raw2 >= 0 && is_c32(raw2, c2_32) && c2_32 == 0u) || (raw2 >= 0 && is_c64(raw2, c2_64) && c2_64 == 0ULL);
            if (rhs_zero && raw1 >= 0 && (blk.ir[raw1].op == ON_SELP_U32 || blk.ir[raw1].op == ON_SELP_U64)) {
                if (blk.ir[raw1].op == ON_SELP_U32) {
                    uint32_t ct, cf;
                    if (is_c32(blk.ir[raw1].a[1], ct) && is_c32(blk.ir[raw1].a[2], cf) && ct == 1u && cf == 0u) {
                        inv_out = (f3 == 0);
                        return blk.ir[raw1].a[0];
                    }
                } else {
                    uint64_t ct, cf;
                    if (is_c64(blk.ir[raw1].a[1], ct) && is_c64(blk.ir[raw1].a[2], cf) && ct == 1ULL && cf == 0ULL) {
                        inv_out = (f3 == 0);
                        return blk.ir[raw1].a[0];
                    }
                }
            }
        }
        return mk_icmp_regs(apex::narrow::rv_br_f3_to_cmp_op(f3), rs1, rs2);
    }
};

// Analyze & lift eligible blocks in Flat region to SSA OoO + Hyperblocks + Vector Loads
inline OooPlan analyze_ooo_region(const RegionInfo& reg, const OutlinePlan& oplan,
                                  const TrapFusionPlan& tplan, const R3OptConfig& rcfg) {
    OooPlan op;
    // Skip Pass 1 OoO when heavy outlining is active (keeps outlined L1I footprint minimal & compile <200ms!)
    if (!rcfg.enable_ooo_ir || oplan.effective_blocks > rcfg.ooo_max_blocks || oplan.outlined_funcs >= 16u) return op;
    const bool fp32_native = reg.has_fp && !reg.has_fp64_arith;
    const size_t NB = reg.blocks.size();
    op.blks.resize(NB);

    for (size_t i = 0; i < NB; ++i) {
        const auto& rb = reg.blocks[i];
        auto& ob = op.blks[i];
        ob.bid           = rb.id;
        ob.start_pc      = rb.start_pc;
        ob.end_pc        = rb.end_pc;
        ob.page_base     = rb.page_base;
        ob.has_back_loop = rb.has_back_loop;
        ob.insns         = rb.insns;

        // Skip blocks handled by Pass 3 (templates / dedup aliases) or Pass 2 (fused trap traces)
        // or spin-wait loops or cross-page instructions!
        if (oplan.canon_id[i] != i || oplan.bid_to_tmpl[i] >= 0 || oplan.bid_omitted[i] || tplan.fused_by_bid.count((uint32_t)i) ||
            rb.is_spin_wait || rb.crosses_page_insn || rb.insns.empty()) {
            ob.eligible = false;
            continue;
        }
        bool all_ok = true;
        bool seen_store = false;
        uint32_t post_store_loaded_gprs = 0;
        for (const auto& d : rb.insns) {
            if (!is_ooo_supported_insn(d.insn, fp32_native)) { all_ok = false; break; }
            uint32_t o = d.insn & 0x7Fu;
            if (o == 0x23 || o == 0x27) {
                uint32_t base_r = (d.insn >> 15) & 31u;
                // Precise-exception invariant: a store's address cannot depend on a load after an earlier store!
                if (seen_store && (post_store_loaded_gprs & (1u << base_r))) { all_ok = false; break; }
                seen_store = true;
            } else if (seen_store && (o == 0x03 || o == 0x07)) {
                uint32_t rd = (d.insn >> 7) & 31u;
                if (o == 0x03 && rd) post_store_loaded_gprs |= (1u << rd);
            }
        }
        ob.eligible = all_ok;
    }

    // Step 1a: Tiny Join-Block Tail-Duplication (exposes STLF across fallthrough!)
    if (rcfg.enable_taildup) {
        for (size_t i = 0; i < NB; ++i) {
            auto& b = op.blks[i];
            if (!b.eligible || b.insns.empty()) continue;
            uint32_t lop = b.insns.back().insn & 0x7Fu;
            if (lop == 0x63 || lop == 0x6F || lop == 0x67) continue; // pure fallthrough only
            auto it = reg.pc_to_bid.find(b.end_pc);
            if (it == reg.pc_to_bid.end()) continue;
            uint32_t tid = it->second;
            if (tid == i) continue;
            const auto& tb = op.blks[tid];
            if (!tb.eligible || tb.page_base != b.page_base || tb.insns.empty() || tb.insns.size() > 10) continue;
            if (b.insns.size() + tb.insns.size() > 48) continue;
            uint32_t tlop = tb.insns.back().insn & 0x7Fu;
            if (tlop == 0x63 || tlop == 0x67) continue;
            bool b_has_st = false, tb_has_ld = false;
            for (const auto& d : b.insns) if ((d.insn & 0x7Fu) == 0x23 || (d.insn & 0x7Fu) == 0x27) b_has_st = true;
            for (const auto& d : tb.insns) if ((d.insn & 0x7Fu) == 0x03 || (d.insn & 0x7Fu) == 0x07) tb_has_ld = true;
            if (!(b_has_st && tb_has_ld)) continue;
            // Re-verify precise-exception store invariant on merged sequence
            bool seen_st = false; uint32_t post_ld = 0; bool safe = true;
            auto chk_seq = [&](const std::vector<DecInsn>& v) {
                for (const auto& d : v) {
                    uint32_t o = d.insn & 0x7Fu;
                    if (o == 0x23 || o == 0x27) {
                        if (seen_st && (post_ld & (1u << ((d.insn >> 15) & 31u)))) { safe = false; return; }
                        seen_st = true;
                    } else if (seen_st && o == 0x03) {
                        uint32_t rd = (d.insn >> 7) & 31u;
                        if (rd) post_ld |= (1u << rd);
                    }
                }
            };
            chk_seq(b.insns); chk_seq(tb.insns);
            if (!safe) continue;
            for (const auto& d : tb.insns) b.insns.push_back(d);
            b.end_pc = tb.end_pc;
            op.tail_dups++;
        }
    }

    // Step 1b: Build CFG + Global Liveness + Forward KnownBits/sext32 over ALL blocks in reg!
    for (size_t i = 0; i < NB; ++i) {
        auto& b = op.blks[i];
        b.succs.clear(); b.preds.clear();
        b.g_use = b.g_def = b.f_use = b.f_def = 0;
        if (b.insns.empty()) continue;
        for (const auto& d : b.insns) {
            uint32_t gr, gw, fr, fw;
            rv_reg_rw(d.insn, gr, gw, fr, fw);
            b.g_use |= (gr & ~b.g_def); b.g_def |= gw;
            b.f_use |= (fr & ~b.f_def); b.f_def |= fw;
        }
        auto add_s = [&](uint64_t pc) {
            auto it = reg.pc_to_bid.find(pc);
            if (it != reg.pc_to_bid.end()) {
                uint32_t s = it->second;
                if (std::find(b.succs.begin(), b.succs.end(), s) == b.succs.end()) b.succs.push_back(s);
            }
        };
        const auto& last = b.insns.back();
        uint32_t lop = last.insn & 0x7Fu;
        if (lop == 0x63) {
            add_s((uint64_t)((int64_t)last.phys_pc + rv_imm_b(last.insn)));
            add_s(last.phys_pc + last.ilen);
        } else if (lop == 0x6F) {
            add_s((uint64_t)((int64_t)last.phys_pc + rv_imm_j(last.insn)));
        } else if (lop != 0x67 && lop != 0x73) {
            add_s(last.phys_pc + last.ilen);
        } else if (lop == 0x73 && last.insn != 0x00000073u && last.insn != 0x10200073u) {
            add_s(last.phys_pc + last.ilen);
        }
    }
    for (size_t i = 0; i < NB; ++i)
        for (uint32_t s : op.blks[i].succs) op.blks[s].preds.push_back((uint32_t)i);

    // Backward Liveness Fixed-Point
    for (size_t i = 0; i < NB; ++i) {
        auto& b = op.blks[i];
        b.g_live_in = b.g_live_out = b.f_live_in = b.f_live_out = 0;
        if (b.insns.empty()) continue;
        const auto& last = b.insns.back();
        uint32_t lop = last.insn & 0x7Fu;
        bool exits = false;
        if (lop == 0x67 || lop == 0x73) exits = true;
        else if (lop == 0x63) {
            uint64_t t = (uint64_t)((int64_t)last.phys_pc + rv_imm_b(last.insn));
            if (!reg.pc_to_bid.count(t) || !reg.pc_to_bid.count(last.phys_pc + last.ilen)) exits = true;
        } else if (lop == 0x6F) {
            uint64_t t = (uint64_t)((int64_t)last.phys_pc + rv_imm_j(last.insn));
            if (!reg.pc_to_bid.count(t)) exits = true;
        } else if (!reg.pc_to_bid.count(last.phys_pc + last.ilen)) {
            exits = true;
        }
        // Any block that is NOT eligible for OoO conservatively treats all regs live-out at its exit
        // (Actually we still propagate its exact g_use/g_def backwards!)
        if (exits) { b.g_live_out = ~1u; b.f_live_out = ~0u; }
    }
    for (int iter = 0; iter < 64; ++iter) {
        bool chg = false;
        for (int bi = (int)NB - 1; bi >= 0; --bi) {
            auto& b = op.blks[bi];
            uint32_t glo = b.g_live_out, flo = b.f_live_out;
            for (uint32_t s : b.succs) { glo |= op.blks[s].g_live_in; flo |= op.blks[s].f_live_in; }
            uint32_t gli = b.g_use | (glo & ~b.g_def);
            uint32_t fli = b.f_use | (flo & ~b.f_def);
            if (glo != b.g_live_out || flo != b.f_live_out || gli != b.g_live_in || fli != b.f_live_in) {
                b.g_live_out = glo; b.f_live_out = flo; b.g_live_in = gli; b.f_live_in = fli;
                chg = true;
            }
        }
        if (!chg) break;
    }

    // Forward KnownBits & Sext32 Dataflow!
    {
        auto low_tz_mask = [](uint64_t kz) -> uint64_t {
            uint64_t inv = ~kz;
            if (inv == 0) return ~0ULL;
            int tz = __builtin_ctzll(inv);
            return (tz >= 64) ? ~0ULL : ((1ULL << tz) - 1ULL);
        };
        std::vector<bool> vis(NB, false);
        std::vector<std::array<bool, 32>> has_c(NB);
        std::vector<std::array<uint64_t, 32>> c_in(NB);
        bool any_root = false;
        for (size_t i = 0; i < NB; ++i) {
            for (int r = 0; r < 32; ++r) op.blks[i].kz_in[r] = (r == 0) ? ~0ULL : 0ULL;
            op.blks[i].sext32_in = 1u;
            op.blks[i].zext32_in = 1u;
            has_c[i].fill(false); c_in[i].fill(0); has_c[i][0] = true;
            // Seed ONLY true root entries (in_degree == 0) so profiled loop headers inherit preheader KnownBits!
            if (reg.blocks[i].in_degree == 0) {
                op.blks[i].kz_in[2] = 15ULL; // RV64 psABI: sp is 16-byte aligned!
                vis[i] = true;
                any_root = true;
            }
        }
        if (!any_root) {
            for (size_t i = 0; i < NB; ++i) {
                if (reg.blocks[i].is_seed) { op.blks[i].kz_in[2] = 15ULL; vis[i] = true; }
            }
        }
        for (int iter = 0; iter < 48; ++iter) {
            bool chg = false;
            for (size_t bi = 0; bi < NB; ++bi) {
                auto& b = op.blks[bi];
                if (!vis[bi] || b.insns.empty()) continue;
                uint64_t kz[32]; std::memcpy(kz, b.kz_in, sizeof(kz));
                uint32_t s32 = b.sext32_in | 1u;
                uint32_t z32 = b.zext32_in | 1u;
                bool hc[32]; uint64_t cv[32];
                for (int r = 0; r < 32; ++r) { hc[r] = has_c[bi][r]; cv[r] = c_in[bi][r]; }

                for (const auto& ri : b.insns) {
                    uint32_t in = ri.insn, opc = in & 0x7Fu, rd = (in >> 7) & 31u;
                    uint32_t f3 = (in >> 12) & 7u, rs1 = (in >> 15) & 31u, rs2 = (in >> 20) & 31u, f7 = (in >> 25) & 0x7Fu;
                    uint32_t gr, gw, fr, fw; rv_reg_rw(in, gr, gw, fr, fw);
                    if (!gw || rd == 0) continue;
                    uint64_t nkz = 0, ncv = 0; bool ns32 = false, nz32 = false, nhc = false;
                    if (opc == 0x37) { ncv = (uint64_t)rv_imm_u(in); nhc = true; nkz = ~ncv; ns32 = true; nz32 = (ncv <= 0xFFFFFFFFULL); }
                    else if (opc == 0x17) { ncv = (uint64_t)((int64_t)ri.phys_pc + rv_imm_u(in)); nhc = true; nkz = ~ncv; ns32 = ((int64_t)ncv == (int64_t)(int32_t)ncv); nz32 = (ncv <= 0xFFFFFFFFULL); }
                    else if (opc == 0x1B || opc == 0x3B) {
                        ns32 = true;
                        if (opc == 0x1B && f3 == 1) { uint32_t sh = rs2 & 31u; nkz = (sh < 32) ? ((1ULL << sh) - 1ULL) : 0ULL; }
                        else if (opc == 0x1B && f3 == 5 && f7 == 0 && (rs2 & 31u) > 0u) { nz32 = true; }
                    } else if (opc == 0x13) {
                        int64_t imm = rv_imm_i(in);
                        if (hc[rs1]) {
                            nhc = true; uint32_t sh = (in >> 20) & 63u;
                            switch (f3) {
                                case 0: ncv = cv[rs1] + (uint64_t)imm; break; case 1: ncv = cv[rs1] << sh; break;
                                case 2: ncv = ((int64_t)cv[rs1] < imm) ? 1ULL : 0ULL; break;
                                case 3: ncv = (cv[rs1] < (uint64_t)imm) ? 1ULL : 0ULL; break;
                                case 4: ncv = cv[rs1] ^ (uint64_t)imm; break; case 6: ncv = cv[rs1] | (uint64_t)imm; break;
                                case 7: ncv = cv[rs1] & (uint64_t)imm; break;
                                case 5: ncv = ((in >> 26) == 0) ? (cv[rs1] >> sh) : (uint64_t)((int64_t)cv[rs1] >> sh); break;
                                default: nhc = false; break;
                            }
                            if (nhc) { nkz = ~ncv; ns32 = ((int64_t)ncv == (int64_t)(int32_t)ncv); nz32 = (ncv <= 0xFFFFFFFFULL); }
                        } else if (f3 == 0) {
                            nkz = (imm == 0) ? kz[rs1] : (low_tz_mask(kz[rs1]) & low_tz_mask(~(uint64_t)imm));
                            if (imm == 0) { ns32 = (s32 >> rs1) & 1u; nz32 = (z32 >> rs1) & 1u; }
                        } else if (f3 == 2 || f3 == 3) {
                            ns32 = true; nz32 = true; nkz = ~1ULL;
                        } else if (f3 == 1) {
                            uint32_t sh = (in >> 20) & 63u;
                            nkz = (sh >= 64) ? ~0ULL : ((kz[rs1] << sh) | ((1ULL << sh) - 1ULL));
                        } else if (f3 == 4 || f3 == 6) {
                            ns32 = (s32 >> rs1) & 1u; nz32 = (imm >= 0) && ((z32 >> rs1) & 1u);
                        } else if (f3 == 7) {
                            nkz = kz[rs1] | ~(uint64_t)imm;
                            if (imm >= 0 && imm <= 0x7FFFFFFFLL) { ns32 = true; nz32 = true; }
                            else { ns32 = (s32 >> rs1) & 1u; nz32 = (z32 >> rs1) & 1u; }
                        } else if (f3 == 5) {
                            uint32_t sh = (in >> 20) & 63u;
                            if ((in >> 26) == 0) {
                                nkz = (sh == 0) ? kz[rs1] : ((kz[rs1] >> sh) | (~0ULL << (64 - sh)));
                                if (sh >= 33u) { ns32 = true; nz32 = true; }
                                else if (sh == 32u) { nz32 = true; }
                                else if ((z32 >> rs1) & 1u) { nz32 = true; if (sh > 0u) ns32 = true; }
                            } else {
                                if (sh >= 32u) { ns32 = true; }
                                else if ((s32 >> rs1) & 1u) { ns32 = true; nz32 = (z32 >> rs1) & 1u; }
                            }
                        }
                    } else if (opc == 0x33 && f7 == 0) {
                        if (f3 == 0) {
                            if (rs1 == 0) { nkz = kz[rs2]; ns32 = (s32 >> rs2) & 1u; nz32 = (z32 >> rs2) & 1u; nhc = hc[rs2]; ncv = cv[rs2]; }
                            else if (rs2 == 0) { nkz = kz[rs1]; ns32 = (s32 >> rs1) & 1u; nz32 = (z32 >> rs1) & 1u; nhc = hc[rs1]; ncv = cv[rs1]; }
                            else nkz = low_tz_mask(kz[rs1]) & low_tz_mask(kz[rs2]);
                        } else if (f3 == 2 || f3 == 3) {
                            ns32 = true; nz32 = true; nkz = ~1ULL;
                        } else if (f3 == 7) {
                            nz32 = (((z32 >> rs1) & 1u) || ((z32 >> rs2) & 1u));
                            ns32 = ((((s32 >> rs1) & 1u) && ((s32 >> rs2) & 1u)) ||
                                    ((((s32 & z32) >> rs1) & 1u) || (((s32 & z32) >> rs2) & 1u)));
                        } else if (f3 == 4 || f3 == 6) {
                            ns32 = (((s32 >> rs1) & 1u) && ((s32 >> rs2) & 1u));
                            nz32 = (((z32 >> rs1) & 1u) && ((z32 >> rs2) & 1u));
                        }
                    } else if (opc == 0x03) {
                        if (f3 <= 2) { ns32 = true; }
                        else if (f3 == 4 || f3 == 5) { ns32 = true; nz32 = true; }
                        else if (f3 == 6) { nz32 = true; }
                    } else if (opc == 0x53 && f7 == 0x50) { ns32 = true; nz32 = true; nkz = ~1ULL; }
                    else if (opc == 0x53 && (f7 == 0x70 || (f7 == 0x60 && rs2 <= 1))) { ns32 = true; }
                    kz[rd] = nkz; hc[rd] = nhc; cv[rd] = ncv;
                    if (ns32) s32 |= (1u << rd); else s32 &= ~(1u << rd);
                    if (nz32) z32 |= (1u << rd); else z32 &= ~(1u << rd);
                }
                for (uint32_t s : b.succs) {
                    auto& sb = op.blks[s];
                    if (!vis[s]) {
                        vis[s] = true; std::memcpy(sb.kz_in, kz, sizeof(kz)); sb.sext32_in = s32; sb.zext32_in = z32;
                        for (int r = 0; r < 32; ++r) { has_c[s][r] = hc[r]; c_in[s][r] = cv[r]; }
                        chg = true;
                    } else {
                        for (int r = 1; r < 32; ++r) {
                            uint64_t mk = sb.kz_in[r] & kz[r];
                            if (mk != sb.kz_in[r]) { sb.kz_in[r] = mk; chg = true; }
                            if (has_c[s][r] && (!hc[r] || c_in[s][r] != cv[r])) { has_c[s][r] = false; chg = true; }
                        }
                        uint32_t ms = sb.sext32_in & s32;
                        if (ms != sb.sext32_in) { sb.sext32_in = ms; chg = true; }
                        uint32_t mz = sb.zext32_in & z32;
                        if (mz != sb.zext32_in) { sb.zext32_in = mz; chg = true; }
                    }
                }
            }
            if (!chg) break;
        }
    }

    // Step 1c: Build SSA IR + Hyperblock Diamond If-Conversion for each eligible block!
    auto can_absorb_blk = [&](uint32_t bid, uint64_t root_pg) -> bool {
        const auto& b = op.blks[bid];
        const auto& rb = reg.blocks[bid];
        return b.eligible && !b.removed && !b.insns.empty() && b.page_base == root_pg &&
               !rb.is_seed && !rb.is_indirect_entry && oplan.bid_to_jt_idx[bid] < 0;
    };
    // Hot seed arms (`rb.is_seed` / `bid_to_jt_idx >= 0`) CAN be if-converted into `root`;
    // we simply keep their standalone block alive (`removed = false`) for any jump-table entry!
    auto can_ifcvt_arm = [&](uint32_t bid, uint64_t root_pg) -> bool {
        const auto& b = op.blks[bid];
        const auto& rb = reg.blocks[bid];
        return b.eligible && !b.removed && !b.insns.empty() && b.page_base == root_pg && !rb.is_indirect_entry;
    };

    for (size_t root_bid = 0; root_bid < NB; ++root_bid) {
        auto& root = op.blks[root_bid];
        if (!root.eligible || root.removed) continue;

        OooIrBuilder bld(root, fp32_native);
        uint32_t total_static_icnt = 0;
        int32_t  dyn_icnt = -1;

        auto add_icnt_cond = [&](int32_t pred, uint32_t extra) {
            if (extra == 0) return;
            int32_t sel = bld.mk_selp(OVT_U32, pred, bld.mk_c32(extra), bld.mk_c32(0));
            if (dyn_icnt < 0) dyn_icnt = sel;
            else {
                OooNode an; an.op = ON_ADD_ICNT32; an.vt = OVT_U32;
                an.a[0] = dyn_icnt; an.a[1] = sel; an.nargs = 2;
                dyn_icnt = bld.emit(an);
            }
        };

        const bool allow_p3b_ooohb = apex::subwarp::subwarp_spec_enabled();

        auto is_hb_arm = [&](uint32_t bid, uint64_t& next_pc_out, bool allow_loads, uint32_t max_insns, uint32_t max_loads) -> bool {
            if (!(allow_p3b_ooohb ? can_ifcvt_arm(bid, root.page_base) : can_absorb_blk(bid, root.page_base))) return false;
            const auto& b = op.blks[bid];
            if (b.insns.empty() || (!allow_p3b_ooohb && b.preds.size() != 1)) return false;
            size_t ncheck = b.insns.size();
            uint32_t last_in = b.insns.back().insn;
            if ((last_in & 0x7Fu) == 0x6Fu && (((last_in >> 7) & 31u) == 0u)) {
                next_pc_out = (uint64_t)((int64_t)b.insns.back().phys_pc + rv_imm_j(last_in));
                ncheck = b.insns.size() - 1;
            } else {
                next_pc_out = b.end_pc;
            }
            if (ncheck == 0 || ncheck > max_insns) return false;
            uint32_t n_loads = 0;
            for (size_t i = 0; i < ncheck; ++i) {
                uint32_t in = b.insns[i].insn, opc = in & 0x7Fu, rd = (in >> 7) & 31u;
                if (rd == 2u && (opc != 0x07u)) return false; // Never speculatively touch SP
                if (is_pure_ooo_non_mem(in, fp32_native)) continue;
                if (allow_loads && apex::subwarp::is_hb_load(in, fp32_native)) {
                    n_loads++;
                    if (n_loads > max_loads) return false;
                    continue;
                }
                return false;
            }
            return true;
        };
        auto is_pure_arm = [&](uint32_t bid, uint64_t& next_pc_out) -> bool {
            return is_hb_arm(bid, next_pc_out, false, 6u, 0u);
        };

        auto lower_arm_snap = [&](uint32_t bid, int32_t pred_ssa,
                                  const int32_t sg[32], const int32_t sf[32], uint32_t ss32,
                                  const apex::narrow::NarrowKind snk[32],
                                  int32_t og[32], int32_t of[32], apex::narrow::NarrowKind onk[32],
                                  uint32_t& wg, uint32_t& wf) { // [P2-D + P3-B]
            const auto& b = op.blks[bid];
            std::memcpy(bld.gpr, sg, sizeof(bld.gpr));
            std::memcpy(bld.fpr, sf, sizeof(bld.fpr));
            std::memcpy(bld.gpr_nk, snk, sizeof(bld.gpr_nk));
            bld.sext32_mask = ss32;
            wg = wf = 0;
            for (const auto& d : b.insns) {
                if ((d.insn & 0x7Fu) == 0x6F) break;
                uint32_t gr, gw, fr, fw; rv_reg_rw(d.insn, gr, gw, fr, fw);
                wg |= gw; wf |= fw;
                bld.lower_insn(d, pred_ssa);
            }
            std::memcpy(og, bld.gpr, sizeof(bld.gpr));
            std::memcpy(of, bld.fpr, sizeof(bld.fpr));
            std::memcpy(onk, bld.gpr_nk, sizeof(bld.gpr_nk));
        };
        auto lower_pure_snap = [&](uint32_t bid, const int32_t sg[32], const int32_t sf[32], uint32_t ss32,
                                   const apex::narrow::NarrowKind snk[32],
                                   int32_t og[32], int32_t of[32], apex::narrow::NarrowKind onk[32],
                                   uint32_t& wg, uint32_t& wf) {
            lower_arm_snap(bid, -1, sg, sf, ss32, snk, og, of, onk, wg, wf);
        };

        auto merge_arms = [&](const int32_t bg[32], const int32_t bf[32], uint32_t bs32,
                              const apex::narrow::NarrowKind bnk[32],
                              const std::vector<std::tuple<int32_t, const int32_t*, const int32_t*, const apex::narrow::NarrowKind*, uint32_t, uint32_t>>& arms) {
            std::memcpy(bld.gpr, bg, sizeof(bld.gpr));
            std::memcpy(bld.fpr, bf, sizeof(bld.fpr));
            std::memcpy(bld.gpr_nk, bnk, sizeof(bld.gpr_nk));
            bld.sext32_mask = bs32;
            for (const auto& arm : arms) {
                int32_t pred = std::get<0>(arm);
                const int32_t* ag = std::get<1>(arm);
                const int32_t* af = std::get<2>(arm);
                const apex::narrow::NarrowKind* ank = std::get<3>(arm);
                uint32_t wg = std::get<4>(arm), wf = std::get<5>(arm);
                for (uint32_t r = 1; r < 32; ++r) {
                    if (wg & (1u << r)) {
                        int32_t oldv = bld.gpr[r];
                        apex::narrow::NarrowKind ok = bld.gpr_nk[r];
                        if (oldv < 0) { OooNode rn; rn.op = ON_READ_GPR; rn.vt = OVT_U64; rn.imm_u32 = r; oldv = bld.emit(rn); }
                        apex::narrow::NarrowKind nk = ank[r];
                        apex::narrow::NarrowKind mk = apex::narrow::narrow_kind_meet(ok, nk);
                        if (mk != apex::narrow::NK_FULL64 &&
                            (root.ir[ag[r]].vt == OVT_U32 || root.ir[oldv].vt == OVT_U32)) {
                            bld.write_gpr_nk(r, bld.mk_selp(OVT_U32, pred, bld.to_u32(ag[r]), bld.to_u32(oldv)), mk);
                        } else {
                            bld.write_gpr_nk(r, bld.mk_selp(OVT_U64, pred, bld.to_u64(ag[r], nk), bld.to_u64(oldv, ok)), mk);
                        }
                    }
                }
                for (uint32_t r = 0; r < 32; ++r) {
                    if (wf & (1u << r)) {
                        int32_t oldv = bld.fpr[r];
                        if (oldv < 0) { OooNode rn; rn.op = ON_READ_FPR; rn.vt = OVT_F32; rn.imm_u32 = r; oldv = bld.emit(rn); }
                        bld.fpr[r] = bld.mk_selp(OVT_F32, pred, af[r], oldv);
                    }
                }
            }
        };

        auto is_block_pure_no_store = [&](uint32_t bid) -> bool {
            for (const auto& d : op.blks[bid].insns) {
                uint32_t o = d.insn & 0x7Fu;
                if (o == 0x23 || o == 0x27) return false;
            }
            return true;
        };

        uint32_t cur_bid = (uint32_t)root_bid;
        uint32_t absorbed_cnt = 0;
        bool root_has_store = !is_block_pure_no_store((uint32_t)root_bid);
        // Track exact live-out masks when breaking out of a hyperblock via OT_JMP to a non-absorbed join block!
        bool     use_explicit_live_out = false;
        uint32_t explicit_end_gl = 0;
        uint32_t explicit_end_fl = 0;

        while (true) {
            const auto& cb = op.blks[cur_bid];
            size_t n = cb.insns.size();
            uint32_t lop = cb.insns.back().insn & 0x7Fu;
            bool is_t = (lop == 0x63 || lop == 0x6F || lop == 0x67);
            size_t body_n = is_t ? (n - 1) : n;
            for (size_t i = 0; i < body_n; ++i) bld.lower_insn(cb.insns[i]);
            total_static_icnt += (uint32_t)n;

            if (!is_t) {
                root.term_kind = OooBlock::OT_FALL;
                root.term_fall = cb.end_pc;
                break;
            }
            if (lop == 0x6F) {
                uint32_t rd = (cb.insns.back().insn >> 7) & 31u;
                uint64_t tgt = (uint64_t)((int64_t)cb.insns.back().phys_pc + rv_imm_j(cb.insns.back().insn));
                if (rd) {
                    OooNode pn; pn.op = ON_PC_REL; pn.vt = OVT_U64;
                    pn.imm_i64 = (int64_t)(cb.end_pc - root.start_pc);
                    bld.write_gpr(rd, bld.emit(pn), false);
                }
                root.term_kind        = OooBlock::OT_JMP;
                root.term_tgt         = tgt;
                root.term_jalr_rd     = rd;        // record JAL link register for 16-entry RAS push!
                root.term_jalr_ret_pc = cb.end_pc;
                break;
            }
            if (lop == 0x67) {
                uint32_t rd  = (cb.insns.back().insn >> 7) & 31u;
                uint32_t rs1 = (cb.insns.back().insn >> 15) & 31u;
                root.term_kind        = OooBlock::OT_JALR;
                root.term_jalr_rs1    = bld.read_gpr(rs1);
                root.term_jalr_imm    = rv_imm_i(cb.insns.back().insn);
                root.term_jalr_rd     = rd;
                root.term_jalr_ret_pc = cb.end_pc;
                if (rd) {
                    OooNode pn; pn.op = ON_PC_REL; pn.vt = OVT_U64;
                    pn.imm_i64 = (int64_t)(cb.end_pc - root.start_pc);
                    bld.write_gpr(rd, bld.emit(pn), false);
                }
                break;
            }

            // Branch terminator: try Hyperblock Diamond If-Conversion!
            const auto& br = cb.insns.back();
            uint64_t tgt_pc  = (uint64_t)((int64_t)br.phys_pc + rv_imm_b(br.insn));
            uint64_t fall_pc = br.phys_pc + br.ilen;
            bool inv = false;
            int32_t p_raw  = bld.build_br_pred(br.insn, inv);
            int32_t p_take = inv ? bld.mk_pnot(p_raw) : p_raw;
            int32_t p_fall = bld.mk_pnot(p_take);

            bool converted = false;
            if (rcfg.enable_ifcvt && absorbed_cnt < 24 && !cb.has_back_loop) {
                auto it_t = reg.pc_to_bid.find(tgt_pc), it_f = reg.pc_to_bid.find(fall_pc);
                if (it_t != reg.pc_to_bid.end() && it_f != reg.pc_to_bid.end()) {
                    uint32_t tid = it_t->second, fid = it_f->second;
                    if (tid != root_bid && fid != root_bid && tid != cur_bid && fid != cur_bid) {
                        uint64_t f_next = 0, t_next = 0;
                        const bool can_ld_hb = allow_p3b_ooohb && !root_has_store;
                        const uint32_t tri_max_i = (can_ld_hb && fp32_native) ? 14u : (can_ld_hb ? 10u : 6u);
                        const uint32_t tri_max_l = (can_ld_hb && fp32_native) ? 4u  : (can_ld_hb ? 2u  : 0u);
                        // Case 1: 1-level fallthrough triangle (pure OR non-faulting predicated RAM-load!) [P2-D + P3-B]
                        if (is_hb_arm(fid, f_next, can_ld_hb, tri_max_i, tri_max_l) && f_next == tgt_pc) {
                            int32_t sg[32], sf[32], og[32], of[32]; uint32_t wg = 0, wf = 0, ss32 = bld.sext32_mask;
                            apex::narrow::NarrowKind snk[32], onk[32];
                            std::memcpy(sg, bld.gpr, sizeof(sg)); std::memcpy(sf, bld.fpr, sizeof(sf)); std::memcpy(snk, bld.gpr_nk, sizeof(snk));
                            lower_arm_snap(fid, p_fall, sg, sf, ss32, snk, og, of, onk, wg, wf);
                            merge_arms(sg, sf, ss32, snk, {{p_fall, og, of, onk, wg, wf}});
                            add_icnt_cond(p_fall, (uint32_t)op.blks[fid].insns.size());
                            bool rem_f = can_absorb_blk(fid, root.page_base) && op.blks[fid].preds.size() == 1;
                            if (rem_f) op.blks[fid].removed = true;
                            absorbed_cnt++;
                            bool absorb_j = rem_f && can_absorb_blk(tid, root.page_base) && (!root_has_store || is_block_pure_no_store(tid));
                            for (uint32_t pr : op.blks[tid].preds) if (pr != cur_bid && pr != fid) absorb_j = false;
                            if (absorb_j) {
                                root_has_store |= !is_block_pure_no_store(tid);
                                op.blks[tid].removed = true; cur_bid = tid; root.is_hyperblock = true; converted = true;
                            } else {
                                // Live-out at non-absorbed join `tid` is `tid.g_live_in`, NOT header's `cur_bid.g_live_out`!
                                use_explicit_live_out = true;
                                explicit_end_gl = op.blks[tid].g_live_in;
                                explicit_end_fl = op.blks[tid].f_live_in;
                                root.term_kind = OooBlock::OT_JMP; root.term_tgt = tgt_pc; root.is_hyperblock = true; break;
                            }
                        }
                        // Case 1b: 1-level taken-arm triangle (`tid -> fall_pc`, pure OR predicated RAM-load!)
                        else if (allow_p3b_ooohb && is_hb_arm(tid, t_next, can_ld_hb, tri_max_i, tri_max_l) && t_next == fall_pc) {
                            int32_t sg[32], sf[32], og[32], of[32]; uint32_t wg = 0, wf = 0, ss32 = bld.sext32_mask;
                            apex::narrow::NarrowKind snk[32], onk[32];
                            std::memcpy(sg, bld.gpr, sizeof(sg)); std::memcpy(sf, bld.fpr, sizeof(sf)); std::memcpy(snk, bld.gpr_nk, sizeof(snk));
                            lower_arm_snap(tid, p_take, sg, sf, ss32, snk, og, of, onk, wg, wf);
                            merge_arms(sg, sf, ss32, snk, {{p_take, og, of, onk, wg, wf}});
                            add_icnt_cond(p_take, (uint32_t)op.blks[tid].insns.size());
                            bool rem_t = can_absorb_blk(tid, root.page_base) && op.blks[tid].preds.size() == 1;
                            if (rem_t) op.blks[tid].removed = true;
                            absorbed_cnt++;
                            bool absorb_j = rem_t && can_absorb_blk(fid, root.page_base) && (!root_has_store || is_block_pure_no_store(fid));
                            for (uint32_t pr : op.blks[fid].preds) if (pr != cur_bid && pr != tid) absorb_j = false;
                            if (absorb_j) {
                                root_has_store |= !is_block_pure_no_store(fid);
                                op.blks[fid].removed = true; cur_bid = fid; root.is_hyperblock = true; converted = true;
                            } else {
                                use_explicit_live_out = true;
                                explicit_end_gl = op.blks[fid].g_live_in;
                                explicit_end_fl = op.blks[fid].f_live_in;
                                root.term_kind = OooBlock::OT_JMP; root.term_tgt = fall_pc; root.is_hyperblock = true; break;
                            }
                        }
                        // Case 2: 2-level nested diamond (GCC FP min/max swap) OR Memory-Load + Inner-Triangle! [P2-D + P3-B]
                        else if ((allow_p3b_ooohb ? can_ifcvt_arm(fid, root.page_base) : can_absorb_blk(fid, root.page_base)) &&
                                 (allow_p3b_ooohb || op.blks[fid].preds.size() == 1) &&
                                 op.blks[fid].insns.size() <= (can_ld_hb ? 16u : 4u) && (op.blks[fid].insns.back().insn & 0x7Fu) == 0x63u) {
                            const auto& b1 = op.blks[fid];
                            bool b1_ok = true; uint32_t b1_loads = 0;
                            const uint32_t b1_max_l = fp32_native ? 4u : 2u;
                            for (size_t k = 0; k + 1 < b1.insns.size(); ++k) {
                                uint32_t kin = b1.insns[k].insn;
                                if (((kin >> 7) & 31u) == 2u && (kin & 0x7Fu) != 0x07u) { b1_ok = false; break; }
                                if (is_pure_ooo_non_mem(kin, fp32_native)) continue;
                                if (can_ld_hb && apex::subwarp::is_hb_load(kin, fp32_native) && ++b1_loads <= b1_max_l) continue;
                                b1_ok = false; break;
                            }
                            if (b1_ok) {
                                const auto& br2 = b1.insns.back();
                                uint64_t t2_pc = (uint64_t)((int64_t)br2.phys_pc + rv_imm_b(br2.insn));
                                uint64_t f2_pc = br2.phys_pc + br2.ilen;
                                auto it_t2 = reg.pc_to_bid.find(t2_pc), it_f2 = reg.pc_to_bid.find(f2_pc);
                                if (it_t2 != reg.pc_to_bid.end() && it_f2 != reg.pc_to_bid.end()) {
                                    uint32_t t2id = it_t2->second, f2id = it_f2->second;
                                    uint64_t t2_next = 0, f2_next = 0;
                                    if (b1_loads == 0 && b1.insns.size() <= 4 && t2id != f2id &&
                                        is_pure_arm(t2id, t2_next) && is_pure_arm(f2id, f2_next) &&
                                        t2_next == tgt_pc && f2_next == tgt_pc) {
                                        int32_t sg[32], sf[32]; uint32_t ss32 = bld.sext32_mask, wg = 0, wf = 0;
                                        apex::narrow::NarrowKind snk[32], b1nk[32];
                                        std::memcpy(sg, bld.gpr, sizeof(sg)); std::memcpy(sf, bld.fpr, sizeof(sf)); std::memcpy(snk, bld.gpr_nk, sizeof(snk));
                                        for (size_t k = 0; k + 1 < b1.insns.size(); ++k) {
                                            uint32_t gr, gw, fr, fw; rv_reg_rw(b1.insns[k].insn, gr, gw, fr, fw);
                                            wg |= gw; wf |= fw; bld.lower_insn(b1.insns[k]);
                                        }
                                        bool inv2 = false;
                                        int32_t p2_raw = bld.build_br_pred(br2.insn, inv2);
                                        int32_t p2_take = inv2 ? bld.mk_pnot(p2_raw) : p2_raw;
                                        int32_t p2_fall = bld.mk_pnot(p2_take);
                                        int32_t b1g[32], b1f[32];
                                        std::memcpy(b1g, bld.gpr, sizeof(b1g)); std::memcpy(b1f, bld.fpr, sizeof(b1f)); std::memcpy(b1nk, bld.gpr_nk, sizeof(b1nk));
                                        merge_arms(sg, sf, ss32, snk, {{p_fall, b1g, b1f, b1nk, wg, wf}});
                                        add_icnt_cond(p_fall, (uint32_t)b1.insns.size());
                                        int32_t s2g[32], s2f[32], tg[32], tf[32], fg[32], ff[32];
                                        apex::narrow::NarrowKind s2nk[32], tnk[32], fnk[32];
                                        uint32_t s2s32 = bld.sext32_mask, twg = 0, twf = 0, fwg = 0, fwf = 0;
                                        std::memcpy(s2g, bld.gpr, sizeof(s2g)); std::memcpy(s2f, bld.fpr, sizeof(s2f)); std::memcpy(s2nk, bld.gpr_nk, sizeof(s2nk));
                                        int32_t p_eq   = bld.mk_pand(p_fall, p2_take);
                                        int32_t p_swap = bld.mk_pand(p_fall, p2_fall);
                                        lower_pure_snap(t2id, s2g, s2f, s2s32, s2nk, tg, tf, tnk, twg, twf);
                                        lower_pure_snap(f2id, s2g, s2f, s2s32, s2nk, fg, ff, fnk, fwg, fwf);
                                        merge_arms(s2g, s2f, s2s32, s2nk, {{p_eq, tg, tf, tnk, twg, twf}, {p_swap, fg, ff, fnk, fwg, fwf}});
                                        add_icnt_cond(p_eq,   (uint32_t)op.blks[t2id].insns.size());
                                        add_icnt_cond(p_swap, (uint32_t)op.blks[f2id].insns.size());
                                        bool rem_all = can_absorb_blk(fid, root.page_base) && op.blks[fid].preds.size() == 1 &&
                                                       can_absorb_blk(t2id, root.page_base) && op.blks[t2id].preds.size() == 1 &&
                                                       can_absorb_blk(f2id, root.page_base) && op.blks[f2id].preds.size() == 1;
                                        if (rem_all) op.blks[fid].removed = op.blks[t2id].removed = op.blks[f2id].removed = true;
                                        absorbed_cnt += 3;
                                        bool absorb_j = rem_all && can_absorb_blk(tid, root.page_base) && (!root_has_store || is_block_pure_no_store(tid));
                                        for (uint32_t pr : op.blks[tid].preds) if (pr != cur_bid && pr != t2id && pr != f2id) absorb_j = false;
                                        if (absorb_j) {
                                            root_has_store |= !is_block_pure_no_store(tid);
                                            op.blks[tid].removed = true; cur_bid = tid; root.is_hyperblock = true; converted = true;
                                        } else {
                                            // Live-out at non-absorbed join `tid` is `tid.g_live_in`!
                                            use_explicit_live_out = true;
                                            explicit_end_gl = op.blks[tid].g_live_in;
                                            explicit_end_fl = op.blks[tid].f_live_in;
                                            root.term_kind = OooBlock::OT_JMP; root.term_tgt = tgt_pc; root.is_hyperblock = true; break;
                                        }
                                    }
                                    // Case 2b: Memory-Load / ALU arm `fid` with nested inner pure triangle (`t2_pc == tgt_pc && f2 -> tgt_pc`, OR `f2_pc == tgt_pc && t2 -> tgt_pc`)!
                                    else if (can_ld_hb &&
                                             ((t2_pc == tgt_pc && f2id != tid && is_pure_arm(f2id, f2_next) && f2_next == tgt_pc) ||
                                              (f2_pc == tgt_pc && t2id != tid && is_pure_arm(t2id, t2_next) && t2_next == tgt_pc))) {
                                        bool inner_is_f2 = (t2_pc == tgt_pc);
                                        uint32_t inner_id = inner_is_f2 ? f2id : t2id;
                                        int32_t sg[32], sf[32]; uint32_t ss32 = bld.sext32_mask, wg = 0, wf = 0;
                                        apex::narrow::NarrowKind snk[32], b1nk[32];
                                        std::memcpy(sg, bld.gpr, sizeof(sg)); std::memcpy(sf, bld.fpr, sizeof(sf)); std::memcpy(snk, bld.gpr_nk, sizeof(snk));
                                        for (size_t k = 0; k + 1 < b1.insns.size(); ++k) {
                                            uint32_t gr, gw, fr, fw; rv_reg_rw(b1.insns[k].insn, gr, gw, fr, fw);
                                            wg |= gw; wf |= fw; bld.lower_insn(b1.insns[k], p_fall);
                                        }
                                        bool inv2 = false;
                                        int32_t p2_raw  = bld.build_br_pred(br2.insn, inv2);
                                        int32_t p2_take = inv2 ? bld.mk_pnot(p2_raw) : p2_raw;
                                        int32_t p2_fall = bld.mk_pnot(p2_take);
                                        int32_t b1g[32], b1f[32];
                                        std::memcpy(b1g, bld.gpr, sizeof(b1g)); std::memcpy(b1f, bld.fpr, sizeof(b1f)); std::memcpy(b1nk, bld.gpr_nk, sizeof(b1nk));
                                        merge_arms(sg, sf, ss32, snk, {{p_fall, b1g, b1f, b1nk, wg, wf}});
                                        add_icnt_cond(p_fall, (uint32_t)b1.insns.size());
                                        int32_t s2g[32], s2f[32], ig[32], ifp[32];
                                        apex::narrow::NarrowKind s2nk[32], ink[32];
                                        uint32_t s2s32 = bld.sext32_mask, iwg = 0, iwf = 0;
                                        std::memcpy(s2g, bld.gpr, sizeof(s2g)); std::memcpy(s2f, bld.fpr, sizeof(s2f)); std::memcpy(s2nk, bld.gpr_nk, sizeof(s2nk));
                                        int32_t p_inner = bld.mk_pand(p_fall, inner_is_f2 ? p2_fall : p2_take);
                                        lower_pure_snap(inner_id, s2g, s2f, s2s32, s2nk, ig, ifp, ink, iwg, iwf);
                                        merge_arms(s2g, s2f, s2s32, s2nk, {{p_inner, ig, ifp, ink, iwg, iwf}});
                                        add_icnt_cond(p_inner, (uint32_t)op.blks[inner_id].insns.size());
                                        bool rem_all = can_absorb_blk(fid, root.page_base) && op.blks[fid].preds.size() == 1 &&
                                                       can_absorb_blk(inner_id, root.page_base) && op.blks[inner_id].preds.size() == 1;
                                        if (rem_all) op.blks[fid].removed = op.blks[inner_id].removed = true;
                                        absorbed_cnt += 2;
                                        bool absorb_j = rem_all && can_absorb_blk(tid, root.page_base) && (!root_has_store || is_block_pure_no_store(tid));
                                        for (uint32_t pr : op.blks[tid].preds) if (pr != cur_bid && pr != fid && pr != inner_id) absorb_j = false;
                                        if (absorb_j) {
                                            root_has_store |= !is_block_pure_no_store(tid);
                                            op.blks[tid].removed = true; cur_bid = tid; root.is_hyperblock = true; converted = true;
                                        } else {
                                            use_explicit_live_out = true;
                                            explicit_end_gl = op.blks[tid].g_live_in;
                                            explicit_end_fl = op.blks[tid].f_live_in;
                                            root.term_kind = OooBlock::OT_JMP; root.term_tgt = tgt_pc; root.is_hyperblock = true; break;
                                        }
                                    }
                                }
                            }
                        }
                        // Case 3: Balanced 1-level diamond (pure OR non-faulting predicated RAM-loads!) [P2-D + P3-B]
                        else if (is_hb_arm(tid, t_next, can_ld_hb, can_ld_hb ? 10u : 6u, can_ld_hb ? 2u : 0u) &&
                                 is_hb_arm(fid, f_next, can_ld_hb, can_ld_hb ? 10u : 6u, can_ld_hb ? 2u : 0u) &&
                                 t_next == f_next) {
                            int32_t sg[32], sf[32], tg[32], tf[32], fg[32], ff[32];
                            apex::narrow::NarrowKind snk[32], tnk[32], fnk[32];
                            uint32_t ss32 = bld.sext32_mask, twg = 0, twf = 0, fwg = 0, fwf = 0;
                            std::memcpy(sg, bld.gpr, sizeof(sg)); std::memcpy(sf, bld.fpr, sizeof(sf)); std::memcpy(snk, bld.gpr_nk, sizeof(snk));
                            lower_arm_snap(tid, p_take, sg, sf, ss32, snk, tg, tf, tnk, twg, twf);
                            lower_arm_snap(fid, p_fall, sg, sf, ss32, snk, fg, ff, fnk, fwg, fwf);
                            merge_arms(sg, sf, ss32, snk, {{p_take, tg, tf, tnk, twg, twf}, {p_fall, fg, ff, fnk, fwg, fwf}});
                            add_icnt_cond(p_take, (uint32_t)op.blks[tid].insns.size());
                            add_icnt_cond(p_fall, (uint32_t)op.blks[fid].insns.size());
                            bool rem_t = can_absorb_blk(tid, root.page_base) && op.blks[tid].preds.size() == 1;
                            bool rem_f = can_absorb_blk(fid, root.page_base) && op.blks[fid].preds.size() == 1;
                            if (rem_t) op.blks[tid].removed = true;
                            if (rem_f) op.blks[fid].removed = true;
                            absorbed_cnt += 2;
                            auto it_j = reg.pc_to_bid.find(t_next);
                            bool absorb_j = (rem_t && rem_f && it_j != reg.pc_to_bid.end() && can_absorb_blk(it_j->second, root.page_base) &&
                                             it_j->second != root_bid && (!root_has_store || is_block_pure_no_store(it_j->second)));
                            if (absorb_j) {
                                for (uint32_t pr : op.blks[it_j->second].preds) if (pr != tid && pr != fid) absorb_j = false;
                            }
                            if (absorb_j) {
                                root_has_store |= !is_block_pure_no_store(it_j->second);
                                op.blks[it_j->second].removed = true; cur_bid = it_j->second; root.is_hyperblock = true; converted = true;
                            } else {
                                // Live-out at non-absorbed join `t_next` is `join.g_live_in` (or all-live if outside region)!
                                use_explicit_live_out = true;
                                explicit_end_gl = (it_j != reg.pc_to_bid.end()) ? op.blks[it_j->second].g_live_in : ~1u;
                                explicit_end_fl = (it_j != reg.pc_to_bid.end()) ? op.blks[it_j->second].f_live_in : ~0u;
                                root.term_kind = OooBlock::OT_JMP; root.term_tgt = t_next; root.is_hyperblock = true; break;
                            }
                        }
                    }
                }
            }
            if (!converted) {
                root.term_kind = OooBlock::OT_BR;
                root.term_pred = p_raw;
                root.term_inv  = inv;
                root.term_tgt  = tgt_pc;
                root.term_fall = fall_pc;
                break;
            }
        }

        uint32_t end_gl = use_explicit_live_out ? explicit_end_gl : op.blks[cur_bid].g_live_out;
        uint32_t end_fl = use_explicit_live_out ? explicit_end_fl : op.blks[cur_bid].f_live_out;
        for (int r = 1; r < 32; ++r) {
            if (bld.gpr[r] >= 0 && !(root.ir[bld.gpr[r]].op == ON_READ_GPR && root.ir[bld.gpr[r]].imm_u32 == (uint32_t)r))
                if (end_gl & (1u << r)) root.final_gpr[r] = bld.read_gpr(r); // Materialize ONLY live-out narrow GPRs!
        }
        for (int r = 0; r < 32; ++r) {
            if (bld.fpr[r] >= 0 && !(root.ir[bld.fpr[r]].op == ON_READ_FPR && root.ir[bld.fpr[r]].imm_u32 == (uint32_t)r))
                if (end_fl & (1u << r)) root.final_fpr[r] = bld.fpr[r];
        }
        root.icnt_static = total_static_icnt;
        root.icnt_ssa    = dyn_icnt;
        if (root.is_hyperblock) op.hyperblocks++;
    }

    // Step 1d: Speculative Non-Trapping Cross-Branch FP/SFU Fusion (exact live-out selp!)
    if (rcfg.enable_spec_fp_fuse && fp32_native) {
        for (size_t hi = 0; hi < NB; ++hi) {
            auto& bh = op.blks[hi];
            if (!bh.eligible || bh.removed || bh.term_kind != OooBlock::OT_BR || bh.is_hyperblock) continue;
            auto it_cont = reg.pc_to_bid.find(bh.term_tgt);
            auto it_mid  = reg.pc_to_bid.find(bh.term_fall);
            if (it_cont == reg.pc_to_bid.end() || it_mid == reg.pc_to_bid.end()) continue;
            uint32_t mid_id = it_mid->second, cont_id = it_cont->second;
            if (!can_absorb_blk(mid_id, bh.page_base) || !can_absorb_blk(cont_id, bh.page_base)) continue;
            auto& bm = op.blks[mid_id]; auto& bc = op.blks[cont_id];
            if (bm.preds.size() != 1 || bm.term_kind != OooBlock::OT_BR || bm.term_fall != bc.start_pc || bm.insns.size() > 3) continue;
            bool bm_pure = true;
            for (size_t k = 0; k + 1 < bm.insns.size(); ++k) if (!is_pure_ooo_non_mem(bm.insns[k].insn, fp32_native)) bm_pure = false;
            if (!bm_pure) continue;
            uint64_t exit_pc = bm.term_tgt;
            if (bc.term_kind != OooBlock::OT_BR || bc.term_tgt != exit_pc) continue;
            bool bc_pure = true, has_fdiv = false;
            for (size_t k = 0; k + 1 < bc.insns.size(); ++k) {
                if (!is_pure_ooo_non_mem(bc.insns[k].insn, fp32_native)) bc_pure = false;
                if ((bc.insns[k].insn & 0x7Fu) == 0x53 && ((bc.insns[k].insn >> 25) & 0x7Fu) == 0x0C) has_fdiv = true;
            }
            if (!bc_pure || !has_fdiv) continue;
            bool only_hm = true;
            for (uint32_t pr : bc.preds) if (pr != hi && pr != mid_id) only_hm = false;
            if (!only_hm) continue;

            // Collect optional pure continuation stages (bc2, bc3) branching to same exit_pc!
            std::vector<uint32_t> extra_conts;
            uint64_t cur_fall = bc.term_fall;
            for (int step = 0; step < 2; ++step) {
                auto it_nx = reg.pc_to_bid.find(cur_fall);
                if (it_nx == reg.pc_to_bid.end()) break;
                uint32_t nid = it_nx->second;
                if (!can_absorb_blk(nid, bh.page_base)) break;
                const auto& bn = op.blks[nid];
                if (bn.preds.size() != 1 || bn.term_kind != OooBlock::OT_BR || bn.term_tgt != exit_pc || bn.insns.size() > 20) break;
                bool okp = true;
                for (size_t k = 0; k + 1 < bn.insns.size(); ++k) if (!is_pure_ooo_non_mem(bn.insns[k].insn, fp32_native)) okp = false;
                if (!okp) break;
                extra_conts.push_back(nid);
                cur_fall = bn.term_fall;
            }

            // Determine live-in mask at exit_pc for 100% exact architectural preservation!
            uint32_t exit_gl = ~1u, exit_fl = ~0u;
            auto it_ex = reg.pc_to_bid.find(exit_pc);
            if (it_ex != reg.pc_to_bid.end()) {
                exit_gl = op.blks[it_ex->second].g_live_in;
                exit_fl = op.blks[it_ex->second].f_live_in;
            }

            // Rebuild bh SSA IR fusing bh + bm + bc + extra_conts!
            OooIrBuilder bld(bh, fp32_native);
            for (size_t i = 0; i + 1 < bh.insns.size(); ++i) bld.lower_insn(bh.insns[i]);
            uint32_t ic_base = (uint32_t)bh.insns.size();
            bool inv_h = false;
            int32_t ph_raw = bld.build_br_pred(bh.insns.back().insn, inv_h);
            int32_t ph_to_cont = inv_h ? bld.mk_pnot(ph_raw) : ph_raw;
            int32_t ph_to_mid  = bld.mk_pnot(ph_to_cont);

            // Snapshot post-bh state for exact restoration on early exit
            int32_t snap_g[32], snap_f[32];
            apex::narrow::NarrowKind snap_nk[32];
            for (int r = 1; r < 32; ++r) { snap_g[r] = bld.gpr[r]; snap_nk[r] = bld.gpr_nk[r]; }
            for (int r = 0; r < 32; ++r) snap_f[r] = bld.fpr[r];

            for (size_t i = 0; i + 1 < bm.insns.size(); ++i) bld.lower_insn(bm.insns[i]);
            bool inv_m = false;
            int32_t pm_raw  = bld.build_br_pred(bm.insns.back().insn, inv_m);
            int32_t pm_exit = inv_m ? bld.mk_pnot(pm_raw) : pm_raw;
            int32_t p_exit_any = bld.mk_pand(ph_to_mid, pm_exit);
            int32_t p_run      = bld.mk_pnot(p_exit_any);
            int32_t dyn_ic = bld.mk_selp(OVT_U32, ph_to_mid, bld.mk_c32((uint32_t)bm.insns.size()), bld.mk_c32(0));

            // Protect any reg written in bm that is live at exit_pc (when !ph_to_mid, bm didn't execute!)
            for (uint32_t r = 1; r < 32; ++r) {
                if ((exit_gl & (1u << r)) && bld.gpr[r] != snap_g[r]) {
                    int32_t oldv = snap_g[r] >= 0 ? bld.to_u64(snap_g[r], snap_nk[r]) : bld.read_gpr(r);
                    int32_t newv = bld.to_u64(bld.gpr[r], bld.gpr_nk[r]);
                    snap_g[r] = bld.mk_selp(OVT_U64, ph_to_mid, newv, oldv);
                    snap_nk[r] = apex::narrow::narrow_kind_meet(snap_nk[r], bld.gpr_nk[r]);
                }
            }
            for (uint32_t r = 0; r < 32; ++r) {
                if ((exit_fl & (1u << r)) && bld.fpr[r] != snap_f[r]) {
                    int32_t oldv = snap_f[r] >= 0 ? snap_f[r] : bld.read_fpr(r);
                    snap_f[r] = bld.mk_selp(OVT_F32, ph_to_mid, bld.fpr[r], oldv);
                }
            }

            std::vector<uint32_t> stages = {cont_id};
            for (uint32_t nid : extra_conts) stages.push_back(nid);

            uint64_t fall_after = bc.term_fall;
            uint32_t end_gl = bc.g_live_out, end_fl = bc.f_live_out;
            for (uint32_t sid : stages) {
                auto& bs = op.blks[sid];
                int32_t pre_g[32], pre_f[32];
                apex::narrow::NarrowKind pre_nk[32];
                std::memcpy(pre_g, bld.gpr, sizeof(pre_g));
                std::memcpy(pre_f, bld.fpr, sizeof(pre_f));
                std::memcpy(pre_nk, bld.gpr_nk, sizeof(pre_nk));
                for (size_t i = 0; i + 1 < bs.insns.size(); ++i) bld.lower_insn(bs.insns[i]);
                bool inv_s = false;
                int32_t ps_raw  = bld.build_br_pred(bs.insns.back().insn, inv_s);
                int32_t ps_exit = inv_s ? bld.mk_pnot(ps_raw) : ps_raw;
                int32_t ic_s = bld.mk_selp(OVT_U32, p_run, bld.mk_c32((uint32_t)bs.insns.size()), bld.mk_c32(0));
                OooNode an; an.op = ON_ADD_ICNT32; an.vt = OVT_U32; an.a[0] = dyn_ic; an.a[1] = ic_s; an.nargs = 2;
                dyn_ic = bld.emit(an);
                // If an earlier stage already exited (!p_run), keep earlier value for any reg live at exit_pc!
                for (uint32_t r = 1; r < 32; ++r) {
                    if ((exit_gl & (1u << r)) && bld.gpr[r] != pre_g[r]) {
                        int32_t oldv = pre_g[r] >= 0 ? bld.to_u64(pre_g[r], pre_nk[r]) : bld.read_gpr(r);
                        int32_t newv = bld.to_u64(bld.gpr[r], bld.gpr_nk[r]);
                        bld.write_gpr_nk(r, bld.mk_selp(OVT_U64, p_run, newv, oldv),
                                         apex::narrow::narrow_kind_meet(pre_nk[r], bld.gpr_nk[r]));
                    }
                }
                for (uint32_t r = 0; r < 32; ++r) {
                    if ((exit_fl & (1u << r)) && bld.fpr[r] != pre_f[r]) {
                        int32_t oldv = pre_f[r] >= 0 ? pre_f[r] : bld.read_fpr(r);
                        bld.fpr[r] = bld.mk_selp(OVT_F32, p_run, bld.fpr[r], oldv);
                    }
                }
                p_exit_any = bld.mk_por(p_exit_any, ps_exit);
                p_run      = bld.mk_pnot(p_exit_any);
                fall_after = bs.term_fall;
                end_gl     = bs.g_live_out;
                end_fl     = bs.f_live_out;
                bs.removed = true;
            }
            bm.removed = true;
            bh.term_kind = OooBlock::OT_BR;
            bh.term_pred = p_exit_any;
            bh.term_inv  = false;
            bh.term_tgt  = exit_pc;
            bh.term_fall = fall_after;
            bh.icnt_static = ic_base;
            bh.icnt_ssa    = dyn_ic;
            uint32_t comb_gl = end_gl | exit_gl, comb_fl = end_fl | exit_fl;
            for (int r = 1; r < 32; ++r) {
                bh.final_gpr[r] = -1;
                if (bld.gpr[r] >= 0 && !(bh.ir[bld.gpr[r]].op == ON_READ_GPR && bh.ir[bld.gpr[r]].imm_u32 == (uint32_t)r))
                    if (comb_gl & (1u << r)) bh.final_gpr[r] = bld.read_gpr(r);
            }
            for (int r = 0; r < 32; ++r) {
                bh.final_fpr[r] = -1;
                if (bld.fpr[r] >= 0 && !(bh.ir[bld.fpr[r]].op == ON_READ_FPR && bh.ir[bld.fpr[r]].imm_u32 == (uint32_t)r))
                    if (comb_fl & (1u << r)) bh.final_fpr[r] = bld.fpr[r];
            }
            op.spec_fp_fuses++;
        }
    }

    // Step 1e: DCE + KnownBits Aligned Vector Load Coalescing (v2.f32 & v2.u64!) + DAG Software OoO Scheduling!
    for (size_t bi = 0; bi < NB; ++bi) {
        auto& b = op.blks[bi];
        if (!b.eligible || b.removed) continue;
        op.ooo_blocks++;
        int N = (int)b.ir.size();

        // DCE
        std::vector<uint8_t> live(N, 0);
        std::vector<int32_t> stk;
        auto mark = [&](int32_t id) { if (id >= 0 && id < N && !live[id]) { live[id] = 1; stk.push_back(id); } };
        for (int r = 1; r < 32; ++r) mark(b.final_gpr[r]);
        for (int r = 0; r < 32; ++r) mark(b.final_fpr[r]);
        if (b.term_kind == OooBlock::OT_BR) mark(b.term_pred);
        if (b.term_kind == OooBlock::OT_JALR) mark(b.term_jalr_rs1);
        mark(b.icnt_ssa);
        for (int i = 0; i < N; ++i) if (is_ooo_store(b.ir[i].op) || is_ooo_pred_load(b.ir[i].op)) mark(i);
        while (!stk.empty()) {
            int32_t u = stk.back(); stk.pop_back();
            for (int k = 0; k < b.ir[u].nargs; ++k) mark(b.ir[u].a[k]);
        }
        for (int i = 0; i < N; ++i) b.ir[i].dead = !live[i];

        // KnownBits-Proven Aligned Vector Load Coalescing (v2.f32 AND v2.u64!)
        if (rcfg.enable_vec_load) {
            auto is_base_aligned = [&](int32_t base_id, uint64_t mask_tz) -> bool {
                if (base_id < 0 || base_id >= N) return false;
                const auto& bn = b.ir[base_id];
                uint64_t need_shift = __builtin_ctzll(~mask_tz);
                auto tz_ok = [&](int32_t x) -> bool {
                    const auto& xn = b.ir[x];
                    if (xn.op == ON_READ_GPR) return (b.kz_in[xn.imm_u32] & mask_tz) == mask_tz;
                    if (xn.op == ON_CONST_U64) return (xn.imm_u64 & mask_tz) == 0;
                    if (xn.op == ON_SHL64 && b.ir[xn.a[1]].op == ON_CONST_U64) return b.ir[xn.a[1]].imm_u64 >= need_shift;
                    if (xn.op == ON_PC_REL) return (((uint64_t)((int64_t)b.start_pc + xn.imm_i64)) & mask_tz) == 0;
                    return false;
                };
                if (tz_ok(base_id)) return true;
                if (bn.op == ON_ADD64 && bn.nargs == 2) return tz_ok(bn.a[0]) && tz_ok(bn.a[1]);
                return false;
            };

            std::vector<int> epoch(N, 0);
            int cur_ep = 0;
            for (int i = 0; i < N; ++i) {
                if (b.ir[i].dead) continue;
                if (is_ooo_store(b.ir[i].op)) cur_ep++;
                epoch[i] = cur_ep;
            }
            // Coalesce adjacent f32 loads (8B aligned) -> ON_LOAD_V2_F32
            for (int i = 0; i < N; ++i) {
                auto& ni = b.ir[i];
                if (ni.dead || ni.op != ON_LOAD_F32 || ni.imm_u32 != 2 || (ni.imm_i64 & 7LL) != 0) continue;
                if (!is_base_aligned(ni.a[0], 7ULL)) continue;
                for (int j = 0; j < N; ++j) {
                    if (j == i) continue;
                    auto& nj = b.ir[j];
                    if (nj.dead || nj.op != ON_LOAD_F32 || nj.imm_u32 != 2) continue;
                    if (epoch[j] != epoch[i] || nj.a[0] != ni.a[0] || nj.imm_i64 != ni.imm_i64 + 4) continue;
                    ni.op = ON_LOAD_V2_F32; ni.pair_id = j;
                    nj.op = ON_EXTRACT_V2_F32_HI; nj.a[0] = i; nj.nargs = 1; nj.pair_id = i;
                    op.vec_f32_loads++;
                    break;
                }
            }
            // Coalesce adjacent u64 loads (16B aligned) -> ON_LOAD_V2_U64!
            for (int i = 0; i < N; ++i) {
                auto& ni = b.ir[i];
                if (ni.dead || ni.op != ON_LOAD_INT || ni.imm_u32 != 3 || (ni.imm_i64 & 15LL) != 0) continue;
                if (!is_base_aligned(ni.a[0], 15ULL)) continue;
                for (int j = 0; j < N; ++j) {
                    if (j == i) continue;
                    auto& nj = b.ir[j];
                    if (nj.dead || nj.op != ON_LOAD_INT || nj.imm_u32 != 3) continue;
                    if (epoch[j] != epoch[i] || nj.a[0] != ni.a[0] || nj.imm_i64 != ni.imm_i64 + 8) continue;
                    ni.op = ON_LOAD_V2_U64; ni.pair_id = j;
                    nj.op = ON_EXTRACT_V2_U64_HI; nj.a[0] = i; nj.nargs = 1; nj.pair_id = i;
                    op.vec_u64_loads++;
                    break;
                }
            }
        }

        // Ampere sm_86 Data-Dependence DAG + Software OoO List Scheduler
        b.sched_order.clear();
        if (!rcfg.enable_ooo_sched) {
            for (int i = 0; i < N; ++i) if (!b.ir[i].dead) b.sched_order.push_back(i);
        } else {
            std::vector<std::vector<int32_t>> succ(N);
            std::vector<int> indeg(N, 0);
            auto add_e = [&](int32_t u, int32_t v) {
                if (u == v || u < 0 || v < 0 || b.ir[u].dead || b.ir[v].dead) return;
                if (std::find(succ[u].begin(), succ[u].end(), v) == succ[u].end()) { succ[u].push_back(v); indeg[v]++; }
            };
            for (int i = 0; i < N; ++i) {
                if (b.ir[i].dead) continue;
                for (int k = 0; k < b.ir[i].nargs; ++k) add_e(b.ir[i].a[k], i);
            }
            auto msz = [](const OooNode& n) -> int64_t {
                if (n.op == ON_LOAD_V2_U64) return 16;
                if (n.op == ON_LOAD_V2_F32 || n.op == ON_STORE_F64_BOX) return 8;
                if (n.op == ON_LOAD_F32 || n.op == ON_PRED_LOAD_F32 || n.op == ON_STORE_F32) return 4;
                if (n.op == ON_LOAD_INT || n.op == ON_LOAD_INT32 || n.op == ON_PRED_LOAD_INT || n.op == ON_PRED_LOAD_INT32 ||
                    n.op == ON_STORE_INT || n.op == ON_STORE_INT32) return 1LL << (n.imm_u32 & 3u); // [P2-D + P3-B]
                return 8;
            };
            auto may_alias = [&](const OooNode& a, const OooNode& c) -> bool {
                if ((a.mem_cls == OMC_STACK && c.mem_cls == OMC_GLOBAL) ||
                    (a.mem_cls == OMC_GLOBAL && c.mem_cls == OMC_STACK)) return false;
                if (a.mem_base_sym == c.mem_base_sym && a.mem_base_sym != -1) {
                    if (a.mem_off_sym + msz(a) <= c.mem_off_sym || c.mem_off_sym + msz(c) <= a.mem_off_sym) return false;
                }
                return true;
            };
            std::vector<int32_t> mops;
            for (int i = 0; i < N; ++i)
                if (!b.ir[i].dead && (is_ooo_load(b.ir[i].op) || is_ooo_pred_load(b.ir[i].op) || is_ooo_store(b.ir[i].op))) mops.push_back(i);
            for (size_t x = 0; x < mops.size(); ++x) {
                int32_t u = mops[x]; bool ust = is_ooo_store(b.ir[u].op);
                for (size_t y = x + 1; y < mops.size(); ++y) {
                    int32_t v = mops[y]; bool vst = is_ooo_store(b.ir[v].op);
                    if (!ust && !vst) continue; // Load <-> Load: FULL MLP!
                    // Keep precise exceptions: all loads must precede any store if not aliasing-independent,
                    // AND we also pre-translate all store groups before executing stores!
                    if (may_alias(b.ir[u], b.ir[v]) || (ust && vst)) add_e(u, v);
                    else if (!ust && vst) add_e(u, v); // hoist loads before stores!
                }
            }
            // Backward critical-path height
            std::vector<int> height(N, 0), topo, rem_in = indeg;
            std::queue<int32_t> q;
            for (int i = 0; i < N; ++i) if (!b.ir[i].dead && rem_in[i] == 0) q.push(i);
            while (!q.empty()) {
                int32_t u = q.front(); q.pop(); topo.push_back(u);
                for (int32_t v : succ[u]) if (--rem_in[v] == 0) q.push(v);
            }
            for (int ti = (int)topo.size() - 1; ti >= 0; --ti) {
                int32_t u = topo[ti]; int lat = ooo_sm86_latency(b.ir[u].op); int mx = lat;
                for (int32_t v : succ[u]) mx = std::max(mx, lat + height[v]);
                height[u] = mx;
            }
            std::vector<int> ready_cyc(N, 0);
            std::vector<int32_t> ready;
            for (int i = 0; i < N; ++i) if (!b.ir[i].dead && indeg[i] == 0) ready.push_back(i);
            auto is_free = [](OooIrOp op) {
                return op == ON_CONST_U64 || op == ON_CONST_F32 || op == ON_CONST_U32 ||
                       op == ON_CONST_PRED || op == ON_READ_GPR || op == ON_READ_FPR ||
                       op == ON_EXTRACT_V2_F32_HI || op == ON_EXTRACT_V2_U64_HI;
            };
            auto prio = [&](int32_t u) -> int {
                OooIrOp o = b.ir[u].op; int sc = height[u];
                if (is_ooo_load(o)) sc += 250;
                else if (o == ON_FDIV || o == ON_FSQRT) sc += 120;
                else if (is_ooo_store(o)) sc -= 50;
                return sc;
            };
            int cur_cyc = 0;
            while (!ready.empty()) {
                int best = -1;
                for (size_t i = 0; i < ready.size(); ++i) if (is_free(b.ir[ready[i]].op)) { best = (int)i; break; }
                if (best < 0) {
                    int bsc = -1000000;
                    for (size_t i = 0; i < ready.size(); ++i) {
                        int32_t u = ready[i];
                        if (ready_cyc[u] <= cur_cyc) {
                            int sc = prio(u);
                            if (sc > bsc) { bsc = sc; best = (int)i; }
                        }
                    }
                    if (best < 0) {
                        int mc = 100000000;
                        for (size_t i = 0; i < ready.size(); ++i) {
                            int32_t u = ready[i];
                            if (ready_cyc[u] < mc || (ready_cyc[u] == mc && prio(u) > bsc)) {
                                mc = ready_cyc[u]; bsc = prio(u); best = (int)i;
                            }
                        }
                        cur_cyc = mc;
                    }
                }
                int32_t u = ready[best]; ready.erase(ready.begin() + best);
                b.sched_order.push_back(u);
                int lat = is_free(b.ir[u].op) ? 0 : ooo_sm86_latency(b.ir[u].op);
                if (!is_free(b.ir[u].op)) cur_cyc++;
                for (int32_t v : succ[u]) {
                    ready_cyc[v] = std::max(ready_cyc[v], cur_cyc + lat);
                    if (--indeg[v] == 0) ready.push_back(v);
                }
            }
        }
    }
    op.active = (op.ooo_blocks > 0);
    return op;
}

// ============================================================================
// Section 5: Unified Flat PTX Emitter (Integrates Pass 1 + Pass 2 + Pass 3!)
// ============================================================================

// Helper: check whether RegionInfo qualifies for R3 Flat compilation (including after Outlining!)
// ============================================================================
// Section 4.5: CFG Fallthrough Normalization (immune to noisy SMP mid-block seeds!)
// ============================================================================
// When 1,024+ cores profile concurrently, `hot_queue_pcs` can contain mid-block PCs
// that cause `discover_non_overlapping_cfg` to split straight-line blocks into 1-insn
// FALLTHROUGH fragments. Coalescing trivial single-entry `A --FALLTHROUGH--> B` chains
// on the same 4KB page restores true basic blocks before Pass 3 Outlining & Tail-Dedup!
inline uint32_t compact_cfg_fallthroughs(RegionInfo& reg) {
    const size_t NB = reg.blocks.size();
    if (NB <= 64) return 0;

    std::vector<uint32_t> static_in_deg(NB, 0);
    std::vector<uint8_t>  is_direct_call_tgt(NB, 0);
    std::vector<int32_t>  ft_next(NB, -1);
    std::vector<uint8_t>  ft_is_jal(NB, 0);
    std::vector<uint8_t>  has_ft_pred(NB, 0);
    uint32_t ft_cnt = 0;

    for (size_t i = 0; i < NB; ++i) {
        const auto& bb = reg.blocks[i];
        auto add_e = [&](uint64_t pc, bool is_call, bool is_ft, bool is_fwd_jal0) {
            auto it = reg.pc_to_bid.find(pc);
            if (it == reg.pc_to_bid.end()) return;
            uint32_t v = it->second;
            if (is_call) is_direct_call_tgt[v] = 1;
            else         static_in_deg[v]++;
            if ((is_ft || is_fwd_jal0) &&
                bb.page_base == reg.blocks[v].page_base &&
                !bb.crosses_page_insn && !reg.blocks[v].crosses_page_insn &&
                (is_ft ? (bb.end_pc == reg.blocks[v].start_pc)
                       : (reg.blocks[v].start_pc >= bb.end_pc && reg.blocks[v].term != TermKind::BAIL))) {
                ft_next[i] = (int32_t)v;
                ft_is_jal[i] = is_fwd_jal0 ? 1u : 0u;
                has_ft_pred[v] = 1;
                ft_cnt++;
            }
        };
        if (bb.term == TermKind::FALLTHROUGH) add_e(bb.end_pc, false, true, false);
        else if (bb.term == TermKind::BRANCH) { add_e(bb.end_pc, false, false, false); add_e(bb.target_pc, false, false, false); }
        else if (bb.term == TermKind::JAL) {
            uint32_t rd = bb.insns.empty() ? 0u : ((bb.insns.back().insn >> 7) & 31u);
            // Also fold single-entry forward same-page JAL x0 chains so CFG is 100% seed-invariant!
            add_e(bb.target_pc, rd != 0, false, rd == 0 && bb.target_pc >= bb.end_pc);
        }
    }
    if (ft_cnt == 0) return 0;

    // A block v can be absorbed into its unique FALLTHROUGH / forward JAL-x0 predecessor u
    // iff static_in_deg[v]==1 && !is_direct_call_tgt[v]
    std::vector<uint8_t> absorbed(NB, 0);
    for (size_t i = 0; i < NB; ++i) {
        int32_t v = ft_next[i];
        if (v >= 0 && v != (int32_t)i && static_in_deg[v] == 1 && !is_direct_call_tgt[v]) {
            absorbed[v] = 1;
        }
    }

    std::vector<BasicBlock> new_blocks;
    new_blocks.reserve(NB);
    std::unordered_map<uint64_t, uint32_t> new_pc_to_bid;
    uint32_t merged = 0;

    for (size_t i = 0; i < NB; ++i) {
        if (absorbed[i]) continue;
        BasicBlock nb = reg.blocks[i];
        nb.id = (uint32_t)new_blocks.size();
        uint32_t cur = (uint32_t)i;
        while (ft_next[cur] >= 0 && absorbed[ft_next[cur]] && nb.insns.size() < 128) {
            uint32_t nxt = (uint32_t)ft_next[cur];
            const auto& bn = reg.blocks[nxt];
            if (nb.insns.size() + bn.insns.size() > 128) break;
            if (ft_is_jal[cur] && !nb.insns.empty()) {
                nb.insns.back().insn = 0x00000013u; // NOP preserves exact instret & 256B SMC
            }
            for (auto d : bn.insns) {
                d.off = (uint32_t)(d.phys_pc - nb.start_pc);
                nb.insns.push_back(d);
            }
            nb.end_pc    = bn.end_pc;
            nb.term      = bn.term;
            nb.target_pc = bn.target_pc;
            nb.has_back_loop |= bn.has_back_loop;
            nb.is_spin_wait  |= bn.is_spin_wait;
            nb.has_rvv       |= bn.has_rvv;
            cur = nxt;
            merged++;
        }
        // If we stopped early due to size cap, ensure the next block isn't dropped
        if (ft_next[cur] >= 0 && absorbed[ft_next[cur]]) absorbed[ft_next[cur]] = 0;
        new_pc_to_bid[nb.start_pc] = nb.id;
        new_blocks.push_back(std::move(nb));
    }
    if (merged == 0) return 0;

    // Recompute in_degree and jt_blocks / jt_idx
    for (auto& b : new_blocks) { b.in_degree = 0; b.jt_idx = -1; }
    for (const auto& b : new_blocks) {
        auto bump = [&](uint64_t pc) {
            auto it = new_pc_to_bid.find(pc);
            if (it != new_pc_to_bid.end()) new_blocks[it->second].in_degree++;
        };
        if (b.term == TermKind::FALLTHROUGH || b.term == TermKind::BRANCH) bump(b.end_pc);
        if (b.term == TermKind::BRANCH || b.term == TermKind::JAL) bump(b.target_pc);
    }
    reg.jt_blocks.clear();
    for (auto& b : new_blocks) {
        if (b.is_seed || b.is_indirect_entry || b.in_degree == 0) {
            b.jt_idx = (int32_t)reg.jt_blocks.size();
            reg.jt_blocks.push_back(b.id);
        }
    }
    reg.blocks = std::move(new_blocks);
    reg.pc_to_bid = std::move(new_pc_to_bid);
    return merged;
}

inline bool can_use_r3_flat(const RegionInfo& reg, const R3OptConfig& rcfg, OutlinePlan* out_plan = nullptr) {
    OutlinePlan plan = analyze_cfg_outlining(reg, rcfg);
    bool ok = (plan.effective_blocks <= rcfg.flat_block_limit);
    if (out_plan) *out_plan = std::move(plan);
    return ok;
}

inline std::string emit_apex_r3_flat_ptx(
    const RegionInfo& reg,
    const ApexEmitConfig& cfg,
    const R3OptConfig& rcfg,
    R3OptStats& stats,
    R3DispatchArtifacts& artifacts,
    const OutlinePlan* precomputed_oplan = nullptr)
{
    stats = R3OptStats{};
    stats.orig_blocks = (uint32_t)reg.blocks.size();

    OutlinePlan oplan_local;
    const OutlinePlan& oplan = precomputed_oplan ? *precomputed_oplan : (oplan_local = analyze_cfg_outlining(reg, rcfg));
    TrapFusionPlan tplan     = analyze_trap_fusion(reg, oplan, rcfg);
    OooPlan ooo_plan         = analyze_ooo_region(reg, oplan, tplan, rcfg);

    stats.effective_blocks    = oplan.effective_blocks;
    stats.tail_dedup_saved    = oplan.tail_dedup_saved;
    stats.outlined_clusters   = (uint32_t)oplan.templates.size();
    stats.outlined_funcs      = oplan.outlined_funcs;
    stats.param_rows          = oplan.param_rows;
    stats.leaf_stlf_templates = (uint32_t)oplan.leaf_epi_bids.size();
    stats.reg_resident_csrs   = tplan.reg_resident_csrs;
    stats.ooo_blocks          = ooo_plan.ooo_blocks;
    stats.hyperblocks         = ooo_plan.hyperblocks;
    stats.tail_dups           = ooo_plan.tail_dups;
    stats.vec_f32_loads       = ooo_plan.vec_f32_loads;
    stats.vec_u64_loads       = ooo_plan.vec_u64_loads;
    stats.spec_fp_fuses       = ooo_plan.spec_fp_fuses;
    stats.jt_size             = (uint32_t)oplan.jt_targets.size();
    stats.used_r3_flat        = true;

    const bool use_fp       = reg.has_fp;
    const bool fp32_native  = use_fp && !reg.has_fp64_arith;
    const bool has_out      = oplan.has_outlining;
    const bool has_leaf     = !oplan.leaf_epi_bids.empty();
    const bool reg_csrs     = tplan.reg_resident_csrs;
    const bool has_traps    = !tplan.fused_by_bid.empty();
    const uint32_t smem_tlb_entries = cfg.smem_tlb_bytes / 16u;

    // Build R3 dispatch artifacts (SMEM_HT + JitSlots)!
    // Encoding when has_out:
    //   JitSlot.block_id = (prow << 16) | (jt_idx + 1)
    //   SMEM_HT entry    = ((off >> 1) << 28) | (prow << 14) | (jt_idx + 1)
    // When !has_out: identical to baseline Apex!
    artifacts.smem_ht_image.assign(SMEM_HT_SIZE, 0ULL);
    artifacts.slots.clear();
    artifacts.slots.reserve(reg.blocks.size());
    artifacts.has_ptbl = (has_out && oplan.param_rows > 0);
    if (artifacts.has_ptbl) artifacts.param_table = oplan.param_table;
    else                    artifacts.param_table.clear();
    for (int pass = 0; pass < 2; ++pass) {
        for (const auto& bb : reg.blocks) {
            int32_t jti = oplan.bid_to_jt_idx[bb.id];
            if (jti < 0) continue;
            bool is_ind = bb.is_indirect_entry || bb.is_seed;
            if ((pass == 0 && !is_ind) || (pass == 1 && is_ind)) continue;
            uint32_t prow = (oplan.bid_to_tmpl[bb.id] >= 0) ? oplan.bid_to_prow[bb.id] : 0u;
            uint32_t packed_slot = (prow << 16) | ((uint32_t)jti + 1u);
            artifacts.slots.emplace_back(bb.start_pc, packed_slot);

            uint64_t off = bb.start_pc - PHYS_RAM_BASE;
            // 2-way linear-probing SMEM s_ht construction (h and (h+1)&MASK)
            uint64_t ht_val = has_out
                ? (((off >> 1) << 28) | ((uint64_t)(prow & 0x3FFFu) << 14) | (uint64_t)(((uint32_t)jti + 1u) & 0x3FFFu))
                : ((off << 16) | (uint64_t)((uint32_t)jti + 1u));
            uint32_t h = (uint32_t)(((off >> 1) ^ (off >> 12)) & SMEM_HT_MASK);
            if (artifacts.smem_ht_image[h] == 0ULL) {
                artifacts.smem_ht_image[h] = ht_val;
            } else if (artifacts.smem_ht_image[(h + 1u) & SMEM_HT_MASK] == 0ULL) {
                artifacts.smem_ht_image[(h + 1u) & SMEM_HT_MASK] = ht_val;
            }
        }
    }

    // Pre-analyze Warp-Turbo 1.0/2.0 memops & RVV 1.0 Warp-JIT BEFORE MemGroup pre-analysis!
    const WtRegionAnalysis wt = cfg.use_warp_turbo ? analyze_warp_turbo(reg, cfg.use_warp_turbo2) : WtRegionAnalysis{};
    const bool enable_rvv          = cfg.use_rvv_jit && reg.has_rvv_warp;
    const bool enable_wt           = wt.has_warp_turbo || enable_rvv;
    const bool enable_runahead     = apex::warp_dtlb::is_runahead_enabled();
    uint32_t next_wdt_fret         = 0;

    // Identify loop headers for runahead pointer-chase detection (100% general CFG back-edge check)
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

    // Pre-analyze MemGroups for standard in-order blocks + estimate total mem groups
    std::vector<std::vector<MemGroup>> all_groups(reg.blocks.size());
    std::vector<std::vector<int>>      all_i2g(reg.blocks.size());
    uint32_t total_mem_groups = 0;
    for (size_t b = 0; b < reg.blocks.size(); ++b) {
        if (oplan.canon_id[b] != b || oplan.bid_to_tmpl[b] >= 0 || oplan.bid_omitted[b]) continue;
        if (ooo_plan.active && ooo_plan.blks[b].eligible && (!enable_wt || !wt.bid_to_wt_idx.count((uint32_t)b))) {
            if (!ooo_plan.blks[b].removed) {
                // Count unique base groups in OoO block
                std::unordered_set<int32_t> bases;
                for (int32_t id : ooo_plan.blks[b].sched_order) {
                    if (is_ooo_load(ooo_plan.blks[b].ir[id].op) || is_ooo_store(ooo_plan.blks[b].ir[id].op))
                        bases.insert(ooo_plan.blks[b].ir[id].a[0]);
                }
                total_mem_groups += (uint32_t)bases.size();
            }
            continue;
        }
        analyze_block_mem_groups(reg.blocks[b], cfg.use_coalesce, all_groups[b], all_i2g[b]);
        total_mem_groups += (uint32_t)all_groups[b].size();
        for (const auto& d : reg.blocks[b].insns)
            if ((d.insn & 0x7Fu) == 0x2Fu) total_mem_groups++;
    }
    for (const auto& pt : oplan.templates) {
        for (const auto& ib : pt.proto.ir_blocks) {
            bool has_sp_st = false, has_gen = false;
            for (const auto& o : ib.ops) {
                if (o.kind == OIR_STORE && o.rs1 == 2) has_sp_st = true;
                else if (o.kind == OIR_LOAD || o.kind == OIR_STORE) has_gen = true;
            }
            if (has_sp_st) total_mem_groups++;
            if (has_gen) total_mem_groups++;
        }
    }
    stats.mem_groups = total_mem_groups;
    // Gate 32-lane Warp Victim D-TLB worker parking on regions with real memory/loop traffic
    // so pure-ALU compute kernels (e.g. test_compute_loop) exit lanes 1..31 immediately with 0 overhead!
    const bool enable_skewed_smem  = apex::warp_dtlb::is_warp_dtlb_enabled();
    const bool enable_wdtlb        = enable_skewed_smem && (loop_has_non_sp_mem || total_mem_groups >= 4u);
    const uint32_t wdtlb_ways      = apex::warp_dtlb::wdtlb_ways_for_kernel(use_fp, cfg.use_megakernel);

    bool use_inline_brx_walk = false;
    // Keep L_wret_jt compact (<=32 mem groups) for fast <150ms ptxas compile!
    // For larger regions (>32 mem groups, e.g. fp_bvh / branchy_os), the ZERO-backedge path
    // includes a 100% exact 256B-SMC Bare RAM write fast path -> 0 kernel exits AND <150ms compile!
    uint32_t eff_brx_thresh = reg.has_fp ? std::min<uint32_t>(cfg.auto_brx_thresh, 24u) : std::min<uint32_t>(cfg.auto_brx_thresh, 32u);
    if (cfg.tlb_miss_mode == TlbMissMode::INLINE_BRX_RETURN) use_inline_brx_walk = true;
    else if (cfg.tlb_miss_mode == TlbMissMode::ZERO_BACKEDGE) use_inline_brx_walk = false;
    else use_inline_brx_walk = (total_mem_groups <= eff_brx_thresh);

    auto rname = [](uint32_t r) -> std::string { return (r == 0) ? "%rz" : ("%gx" + std::to_string(r)); };
    auto fname = [](uint32_t r) -> std::string { return "%gf" + std::to_string(r); };

    // Persistent Megakernel hook (MIMD only; SIMT falls through to L_exit!)
    const bool use_mk         = cfg.use_megakernel;
    const char* bail_lbl      = use_mk ? "L_mk_call" : "L_exit";

    // Build ordered list of surviving non-templated canonical blocks + dense emit IDs
    // (Dense emit IDs make structural PTX invariant when new outlined functions join existing templates!)
    std::vector<uint32_t> emit_bids;
    std::vector<uint32_t> canon_emit_id(reg.blocks.size(), UINT32_MAX);
    for (size_t bi = 0; bi < reg.blocks.size(); ++bi) {
        if (oplan.canon_id[bi] != bi) continue;
        if (oplan.bid_to_tmpl[bi] >= 0 || oplan.bid_omitted[bi]) continue;
        if (ooo_plan.active && ooo_plan.blks[bi].eligible && ooo_plan.blks[bi].removed) continue;
        canon_emit_id[bi] = (uint32_t)emit_bids.size();
        emit_bids.push_back((uint32_t)bi);
    }
    auto blbl = [&](uint32_t b) -> std::string {
        uint32_t cb = (b < oplan.canon_id.size()) ? oplan.canon_id[b] : b;
        uint32_t eid = (cb < canon_emit_id.size() && canon_emit_id[cb] != UINT32_MAX) ? canon_emit_id[cb] : cb;
        return "L_blk_" + std::to_string(eid);
    };

    // Analyze hot single-block self-loops & 2-block/diamond-latch tight loops!
    std::unordered_set<uint32_t> loop_skip_bids;
    for (const auto& kv : tplan.fused_by_bid) loop_skip_bids.insert(kv.first);
    if (enable_wt) {
        for (const auto& kv : wt.bid_to_wt_idx) loop_skip_bids.insert(kv.first);
    }
    for (const auto& bb : reg.blocks) {
        if (bb.has_rvv) loop_skip_bids.insert(bb.id);
    }
    if (ooo_plan.active) {
        for (size_t b = 0; b < reg.blocks.size(); ++b) {
            if (ooo_plan.blks[b].eligible &&
                (ooo_plan.blks[b].removed || ooo_plan.blks[b].is_hyperblock ||
                 ooo_plan.blks[b].end_pc != reg.blocks[b].end_pc)) {
                loop_skip_bids.insert((uint32_t)b);
            }
        }
    }
    const apex::loop_opt::LoopRegionPlan loop_plan =
        apex::loop_opt::analyze_loop_region(reg, fp32_native, &oplan.canon_id, &oplan.bid_to_tmpl, &loop_skip_bids);

    // Analyze MIMD Call-Depth-0 Sub-Warp Dual-Path / Multi-Arm Speculation sites (cmds 200..219)
    // on surviving standard R3-FLAT blocks (never interfering with OOO, outlined templates, traps, WT, or loops)!
    std::unordered_set<uint32_t> sw_skip_bids = loop_skip_bids;
    for (size_t b = 0; b < reg.blocks.size(); ++b) {
        if (oplan.canon_id[b] != b || oplan.bid_to_tmpl[b] >= 0 || oplan.bid_omitted[b]) sw_skip_bids.insert((uint32_t)b);
        else if (ooo_plan.active && ooo_plan.blks[b].eligible) sw_skip_bids.insert((uint32_t)b);
    }
    for (const auto& kv : loop_plan.self_loops)     sw_skip_bids.insert(kv.first);
    for (const auto& kv : loop_plan.diamond_by_hdr) {
        sw_skip_bids.insert(kv.first);
        sw_skip_bids.insert(kv.second.latch_bid);
    }
    for (const auto& kv : loop_plan.side_to_hdr)    sw_skip_bids.insert(kv.first);
    const apex::subwarp::SubWarpRegionPlan sw_plan = apex::subwarp::analyze_subwarp_sites(reg, &sw_skip_bids);
    const bool enable_subwarp      = sw_plan.has_subwarp();
    const bool enable_warp_workers = enable_wt || enable_wdtlb || enable_subwarp;

    const uint32_t s_ht_off   = cfg.smem_tlb_bytes;
    const uint32_t s_wt_off   = cfg.smem_tlb_bytes + (cfg.use_smem_ht ? SMEM_HT_SIZE * 8u : 0u);
    const uint32_t s_fb_off   = s_wt_off + (enable_warp_workers ? 8u * WT_MAILBOX_BYTES : 0u);
    const uint32_t s_done_off = s_fb_off + (use_mk ? 4u * 256u : 0u);
    apex::loop_opt::EmitTargetEnv loop_env{};
    loop_env.is_macro_shard  = false;
    loop_env.has_l0_cache    = true;
    loop_env.fp32_native     = fp32_native;
    loop_env.exit_budget_lbl = "L_exit";
    loop_env.exit_irq_lbl    = bail_lbl;

    // Emit body first into `body_ss` so we know exact virtual register maxima for Pass 1 OoO!
    int max_vu = 0, max_vf = 0, max_vp = 0, max_vw = 0, max_hp = 0;
    uint32_t next_wret_id = 1;
    uint32_t zb_wret_id   = (!use_inline_brx_walk) ? (next_wret_id++) : 0u;
    uint32_t rvv_uid      = 0;
    std::vector<std::string> rvv_ret_labels;
    uint32_t uid = 0;
    auto nlbl = [&](const char* p) { return std::string(p) + "_" + std::to_string(uid++); };

    std::ostringstream body_ss, cold_mem_ss, cold_bail_ss;

    // Shared group-translation helper (100% Bare + Sv39/Sv48 + 256B SMC + FB exact!)
    auto emit_group_translate = [&](std::ostringstream& s,
                                    uint32_t insn_off, uint32_t insns_before,
                                    const std::string& base_expr, int64_t min_off, int64_t span,
                                    uint32_t align, bool is_write, bool is_sp_grp,
                                    const std::string& out_ptr_reg,
                                    const std::string& extra_bail_ptx = "") {
        if (min_off == 0) s << "  mov.u64 %va, " << base_expr << ";\n";
        else              s << "  add.u64 %va, " << base_expr << ", " << (uint64_t)min_off << ";\n";
        s << "  and.b64 %vpg, %va, 18446744073709547520;\n";

        auto emit_bail_inline = [&](std::ostringstream& bs, const char* pred) {
            if (!extra_bail_ptx.empty()) {
                std::string lb = nlbl("L_gbail");
                bs << "  " << pred << " bra " << lb << ";\n";
                cold_bail_ss << lb << ":\n" << extra_bail_ptx;
                if (insn_off > 0)     cold_bail_ss << "  add.u64 %pc, %pc, " << insn_off << ";\n";
                if (insns_before > 0) cold_bail_ss << "  add.u32 %w_insns, %w_insns, " << insns_before << ";\n";
                cold_bail_ss << "  bra " << bail_lbl << ";\n";
            } else {
                if (insn_off > 0)     bs << "  " << pred << " add.u64 %pc, %pc, " << insn_off << ";\n";
                if (insns_before > 0) bs << "  " << pred << " add.u32 %w_insns, %w_insns, " << insns_before << ";\n";
                bs << "  " << pred << " bra " << bail_lbl << ";\n";
            }
        };

        auto emit_zb_fill_inline = [&](std::ostringstream& bs, const char* pred, const char* zb_tgt) {
            if (!extra_bail_ptx.empty()) {
                std::string lb = nlbl("L_zbf");
                bs << "  " << pred << " bra " << lb << ";\n";
                cold_bail_ss << lb << ":\n" << extra_bail_ptx;
                if (insn_off > 0)     cold_bail_ss << "  add.u64 %pc, %pc, " << insn_off << ";\n";
                if (insns_before > 0) cold_bail_ss << "  add.u32 %w_insns, %w_insns, " << insns_before << ";\n";
                cold_bail_ss << "  mov.u32 %w_rjt, 0; bra " << zb_tgt << ";\n";
            } else {
                if (insn_off > 0)     bs << "  " << pred << " add.u64 %pc, %pc, " << insn_off << ";\n";
                if (insns_before > 0) bs << "  " << pred << " add.u32 %w_insns, %w_insns, " << insns_before << ";\n";
                bs << "  " << pred << " mov.u32 %w_rjt, " << (insn_off == 0 ? 1u : 0u) << ";\n";
                bs << "  " << pred << " bra " << zb_tgt << ";\n";
            }
        };

        if (!use_inline_brx_walk) {
            std::string lgo = nlbl("L_zgo");
            if (is_sp_grp) {
                std::string lmis = nlbl("L_zsp"), lsv = nlbl("L_zspsv");
                s << "  cvt.u32.u64 %w0, %va; setp.eq.u64 %p0, %vpg, %sp_vpg;\n";
                if (align > 1) s << "  and.b32 %w1, %w0, " << (align - 1) << "; setp.eq.and.u32 %p0, %w1, 0, %p0;\n";
                if (span > (int64_t)align) s << "  and.b32 %w1, %w0, 4095; setp.le.and.u32 %p0, %w1, " << (4096 - span) << ", %p0;\n";
                s << "  @!%p0 bra " << lmis << ";\n"
                  << "  add.u64 " << out_ptr_reg << ", %va, %sp_delta;\n"
                  << lgo << ":\n";
                cold_mem_ss << lmis << ":\n";
                if (align > 1) { cold_mem_ss << "  and.b32 %w1, %w0, " << (align - 1) << "; setp.ne.u32 %p0, %w1, 0;\n"; emit_bail_inline(cold_mem_ss, "@%p0"); }
                if (span > (int64_t)align) { cold_mem_ss << "  and.b32 %w1, %w0, 4095; setp.gt.u32 %p0, %w1, " << (4096 - span) << ";\n"; emit_bail_inline(cold_mem_ss, "@%p0"); }
                cold_mem_ss << "  @!%p_bare bra " << lsv << ";\n"
                            << "  sub.u64 %t1, %va, " << PHYS_RAM_BASE << ";\n"
                            << "  setp.ge.u64 %p0, %t1, %rsz_guard;\n";
                emit_bail_inline(cold_mem_ss, "@%p0");
                std::string lsmc_ok = nlbl("L_zsp_ok");
                cold_mem_ss << "  setp.eq.u64 %p0, %bmap, 0; @%p0 bra " << lsmc_ok << ";\n"
                            << "  shr.u64 %t2, %t1, 12; shr.u64 %t3, %t2, 1; shl.b64 %t3, %t3, 2; add.u64 %t3, %bmap, %t3;\n"
                            << "  ld.global.u32 %w1, [%t3]; cvt.u32.u64 %w2, %t2; and.b32 %w2, %w2, 1; shl.b32 %w2, %w2, 4;\n"
                            << "  shr.u32 %w1, %w1, %w2; and.b32 %w1, %w1, 65535; setp.ne.u32 %p0, %w1, 0;\n";
                emit_bail_inline(cold_mem_ss, "@%p0");
                cold_mem_ss << lsmc_ok << ":\n"
                            << "  mov.u64 %sp_vpg, %vpg; mov.u64 %sp_delta, %ram_bias;\n"
                            << "  add.u64 " << out_ptr_reg << ", %va, %ram_bias; bra " << lgo << ";\n"
                            << lsv << ":\n"
                            << "  shr.u32 %w1, %w0, 12; shr.u32 %w2, %w1, 11; xor.b32 %w1, %w1, %w2; and.b32 %w1, %w1, %tlb_mask;\n"
                            << "  shl.b32 %soff, %w1, 4; add.u32 %soff, %tlb_sbase, %soff; ld.shared.v2.u64 {%tag, %delta}, [%soff];\n"
                            << "  or.b64 %vpg_ctx, %vpg, %tlb_ctx; and.b64 %chk64, %tag, 18446744073709551549; setp.ne.u64 %p0, %chk64, %vpg_ctx;\n";
                emit_zb_fill_inline(cold_mem_ss, "@%p0", "L_zb_fill_w");
                cold_mem_ss << "  mov.u64 %sp_vpg, %vpg; mov.u64 %sp_delta, %delta;\n"
                            << "  add.u64 " << out_ptr_reg << ", %va, %delta; bra " << lgo << ";\n";
            } else if (!is_write) {
                s << "  sub.u64 %t1, %va, " << PHYS_RAM_BASE << ";\n"
                  << "  setp.lt.and.u64 %p0, %t1, %rsz_guard, %p_bare;\n"
                  << "  cvt.u32.u64 %w0, %va;\n";
                if (align > 1) s << "  and.b32 %w1, %w0, " << (align - 1) << "; setp.eq.and.u32 %p0, %w1, 0, %p0;\n";
                s << "  add.u64 " << out_ptr_reg << ", %va, %ram_bias;\n"
                  << "  @%p0 bra " << lgo << ";\n";
                std::string lsv = nlbl("L_zsv");
                s << "  bra " << lsv << ";\n" << lgo << ":\n";
                cold_mem_ss << lsv << ":\n";
                if (align > 1) { cold_mem_ss << "  and.b32 %w1, %w0, " << (align - 1) << "; setp.ne.u32 %p0, %w1, 0;\n"; emit_bail_inline(cold_mem_ss, "@%p0"); }
                if (span > (int64_t)align) { cold_mem_ss << "  and.b32 %w1, %w0, 4095; setp.gt.u32 %p0, %w1, " << (4096 - span) << ";\n"; emit_bail_inline(cold_mem_ss, "@%p0"); }
                cold_mem_ss << "  setp.eq.u64 %p0, %vpg, %l0_rtag; mov.u64 %delta, %l0_rdelta;\n"
                            << "  @!%p0 shr.u32 %w1, %w0, 12; @!%p0 shr.u32 %w2, %w1, 11; @!%p0 xor.b32 %w1, %w1, %w2; @!%p0 and.b32 %w1, %w1, %tlb_mask;\n"
                            << "  @!%p0 shl.b32 %soff, %w1, 4; @!%p0 add.u32 %soff, %tlb_sbase, %soff;\n"
                            << "  @!%p0 ld.shared.v2.u64 {%tag, %delta}, [%soff];\n"
                            << "  @!%p0 or.b64 %vpg_ctx, %vpg, %tlb_ctx;\n"
                            << "  @!%p0 and.b64 %chk64, %tag, 18446744073709551612;\n"
                            << "  @!%p0 setp.eq.u64 %p0, %chk64, %vpg_ctx;\n";
                emit_zb_fill_inline(cold_mem_ss, "@!%p0", "L_zb_fill_r");
                cold_mem_ss << "  add.u64 " << out_ptr_reg << ", %va, %delta; bra " << lgo << ";\n";
            } else {
                std::string lmis = nlbl("L_zwm"), lcache = nlbl("L_zwc"), lsv = nlbl("L_zwsv");
                s << "  cvt.u32.u64 %w0, %va; setp.eq.u64 %p0, %vpg, %l0_wtag;\n";
                if (align > 1) s << "  and.b32 %w1, %w0, " << (align - 1) << "; setp.eq.and.u32 %p0, %w1, 0, %p0;\n";
                if (span > (int64_t)align) s << "  and.b32 %w1, %w0, 4095; setp.le.and.u32 %p0, %w1, " << (4096 - span) << ", %p0;\n";
                s << "  @!%p0 bra " << lmis << ";\n"
                  << "  add.u64 " << out_ptr_reg << ", %va, %l0_wdelta;\n"
                  << lgo << ":\n";
                cold_mem_ss << lmis << ":\n";
                if (align > 1) { cold_mem_ss << "  and.b32 %w1, %w0, " << (align - 1) << "; setp.ne.u32 %p0, %w1, 0;\n"; emit_bail_inline(cold_mem_ss, "@%p0"); }
                if (span > (int64_t)align) { cold_mem_ss << "  and.b32 %w1, %w0, 4095; setp.gt.u32 %p0, %w1, " << (4096 - span) << ";\n"; emit_bail_inline(cold_mem_ss, "@%p0"); }
                cold_mem_ss << "  @!%p_bare bra " << lsv << ";\n"
                            << "  sub.u64 %t1, %va, " << PHYS_RAM_BASE << "; setp.ge.u64 %p0, %t1, %rsz_guard;\n";
                emit_bail_inline(cold_mem_ss, "@%p0");
                cold_mem_ss << "  setp.eq.u64 %p0, %bmap, 0; @%p0 bra " << lcache << ";\n"
                            << "  shr.u64 %t2, %t1, 12; shr.u64 %t3, %t2, 1; shl.b64 %t3, %t3, 2; add.u64 %t3, %bmap, %t3;\n"
                            << "  ld.global.u32 %w1, [%t3]; cvt.u32.u64 %w2, %t2; and.b32 %w2, %w2, 1; shl.b32 %w2, %w2, 4;\n"
                            << "  shr.u32 %w1, %w1, %w2; and.b32 %w1, %w1, 65535; setp.eq.u32 %p0, %w1, 0; @%p0 bra " << lcache << ";\n"
                            << "  shr.u32 %w2, %w0, 8; and.b32 %w2, %w2, 15; shr.u32 %w3, %w1, %w2; and.b32 %w3, %w3, 1;\n"
                            << "  add.u32 %w4, %w0, " << (span > 0 ? (span - 1) : 0) << "; shr.u32 %w4, %w4, 8; and.b32 %w4, %w4, 15;\n"
                            << "  shr.u32 %w5, %w1, %w4; and.b32 %w5, %w5, 1; or.b32 %w3, %w3, %w5; setp.ne.u32 %p0, %w3, 0;\n";
                emit_bail_inline(cold_mem_ss, "@%p0");
                cold_mem_ss << "  add.u64 " << out_ptr_reg << ", %va, %ram_bias; bra " << lgo << ";\n"
                            << lcache << ":\n"
                            << "  mov.u64 %l0_wtag, %vpg; mov.u64 %l0_wdelta, %ram_bias;\n"
                            << "  add.u64 " << out_ptr_reg << ", %va, %ram_bias; bra " << lgo << ";\n"
                            << lsv << ":\n"
                            << "  shr.u32 %w1, %w0, 12; shr.u32 %w2, %w1, 11; xor.b32 %w1, %w1, %w2; and.b32 %w1, %w1, %tlb_mask;\n"
                            << "  shl.b32 %soff, %w1, 4; add.u32 %soff, %tlb_sbase, %soff; ld.shared.v2.u64 {%tag, %delta}, [%soff];\n"
                            << "  or.b64 %vpg_ctx, %vpg, %tlb_ctx; and.b64 %chk64, %tag, 18446744073709551549; setp.ne.u64 %p0, %chk64, %vpg_ctx;\n";
                emit_zb_fill_inline(cold_mem_ss, "@%p0", "L_zb_fill_w");
                cold_mem_ss << "  add.u64 " << out_ptr_reg << ", %va, %delta; bra " << lgo << ";\n";
            }
            return;
        }

        // Inline BRX Walk path (ZERO kernel exits on SMEM miss!)
        // Fast-path skip (`@%p0 bra L_fast_go`):
        //   - Bare RAM loads & L0/SP hits execute ONLY 4-6 instructions (skipping ALL SMEM-TLB ops!)
        //   - Sv39 L0 misses fall straight through into SMEM-2048 LDS.128 with ZERO taken branch!
        std::string lgo   = nlbl("L_tgo");
        std::string lwalk = nlbl("L_twk");
        uint32_t wret_id  = next_wret_id++;

        s << "  cvt.u32.u64 %w0, %va;\n";
        if (is_sp_grp) {
            s << "  setp.eq.u64 %p0, %vpg, %sp_vpg; mov.u64 %delta, %sp_delta;\n";
            if (align > 1) s << "  and.b32 %w1, %w0, " << (align - 1) << "; setp.eq.and.u32 %p0, %w1, 0, %p0;\n";
            if (span > (int64_t)align) s << "  and.b32 %w1, %w0, 4095; setp.le.and.u32 %p0, %w1, " << (4096 - span) << ", %p0;\n";
            // Stack %sp_vpg hits 99.99% in BOTH Bare & Sv39 -> move SMEM probe completely out-of-line!
            s << "  @!%p0 bra " << lwalk << ";\n"
              << "  add.u64 " << out_ptr_reg << ", %va, %sp_delta;\n"
              << lgo << ":\n";
        } else if (!is_write) {
            std::string lfast = nlbl("L_tfg");
            s << "  setp.eq.u64 %p0, %vpg, %l0_rtag;\n"
              << "  selp.u64 %delta, %l0_rdelta, %ram_bias, %p0;\n"
              << "  sub.u64 %t1, %va, " << PHYS_RAM_BASE << "; add.u64 %t2, %t1, " << span << ";\n"
              << "  setp.le.and.u64 %p1, %t2, %rsz, %p_bare; setp.ge.and.u64 %p1, %va, " << PHYS_RAM_BASE << ", %p1;\n"
              << "  or.pred %p0, %p0, %p1;\n";
            // Compute alignment & page-span guard ONCE into %p2 (eliminates redundant bitops on Sv39 fallthrough!)
            if (align > 1 || span > (int64_t)align) {
                if (align > 1) {
                    s << "  and.b32 %w1, %w0, " << (align - 1) << "; setp.eq.u32 %p2, %w1, 0;\n";
                } else {
                    s << "  setp.eq.u32 %p2, 0, 0;\n";
                }
                if (span > (int64_t)align) {
                    s << "  @!%p1 and.b32 %w1, %w0, 4095; @!%p1 setp.le.and.u32 %p2, %w1, " << (4096 - span) << ", %p2;\n";
                }
                s << "  and.pred %p0, %p0, %p2;\n";
            }
            s << "  @%p0 bra " << lfast << ";\n"
              // Sv39 L0 miss falls straight through here (0 taken branches on SMEM hit!)
              << "  shr.u32 %w1, %w0, 12; shr.u32 %w2, %w1, 11; xor.b32 %w1, %w1, %w2; and.b32 %w1, %w1, %tlb_mask;\n"
              << "  shl.b32 %soff, %w1, 4; add.u32 %soff, %tlb_sbase, %soff;\n"
              << "  ld.shared.v2.u64 {%tag, %delta}, [%soff];\n"
              << "  or.b64 %vpg_ctx, %vpg, %tlb_ctx;\n"
              << "  and.b64 %chk64, %tag, 18446744073709551612;\n"
              << "  setp.eq.u64 %p0, %chk64, %vpg_ctx;\n";
            if (align > 1 || span > (int64_t)align) s << "  and.pred %p0, %p0, %p2;\n";
            s << "  @!%p0 bra " << lwalk << ";\n"
              << lfast << ":\n"
              << "  add.u64 " << out_ptr_reg << ", %va, %delta;\n"
              << lgo << ":\n";
        } else {
            std::string lfast = nlbl("L_tfg");
            s << "  setp.eq.u64 %p0, %vpg, %l0_wtag; mov.u64 %delta, %l0_wdelta;\n";
            if (align > 1 || span > (int64_t)align) {
                if (align > 1) s << "  and.b32 %w1, %w0, " << (align - 1) << "; setp.eq.u32 %p2, %w1, 0;\n";
                else           s << "  setp.eq.u32 %p2, 0, 0;\n";
                if (span > (int64_t)align) s << "  and.b32 %w1, %w0, 4095; setp.le.and.u32 %p2, %w1, " << (4096 - span) << ", %p2;\n";
                s << "  and.pred %p0, %p0, %p2;\n";
            }
            s << "  @%p0 bra " << lfast << ";\n"
              << "  shr.u32 %w1, %w0, 12; shr.u32 %w2, %w1, 11; xor.b32 %w1, %w1, %w2; and.b32 %w1, %w1, %tlb_mask;\n"
              << "  shl.b32 %soff, %w1, 4; add.u32 %soff, %tlb_sbase, %soff;\n"
              << "  ld.shared.v2.u64 {%tag, %delta}, [%soff];\n"
              << "  or.b64 %vpg_ctx, %vpg, %tlb_ctx;\n"
              << "  and.b64 %chk64, %tag, 18446744073709551549;\n"
              << "  setp.eq.u64 %p0, %chk64, %vpg_ctx;\n";
            if (align > 1 || span > (int64_t)align) s << "  and.pred %p0, %p0, %p2;\n";
            s << "  @!%p0 bra " << lwalk << ";\n"
              << lfast << ":\n"
              << "  add.u64 " << out_ptr_reg << ", %va, %delta;\n"
              << lgo << ":\n";
        }

        cold_mem_ss << lwalk << ":\n";
        if (align > 1) {
            cold_mem_ss << "  cvt.u32.u64 %w0, %va; and.b32 %w1, %w0, " << (align - 1) << "; setp.ne.u32 %p0, %w1, 0;\n";
            emit_bail_inline(cold_mem_ss, "@%p0");
        }
        if (span > (int64_t)align) {
            cold_mem_ss << "  cvt.u32.u64 %w0, %va; and.b32 %w1, %w0, 4095; setp.gt.u32 %p0, %w1, " << (4096 - span) << ";\n";
            emit_bail_inline(cold_mem_ss, "@%p0");
        }
        cold_mem_ss << "  mov.u32 %w_acc, " << (is_write ? 2 : 1) << ";\n"
                    << "  mov.u32 %w_ret, " << wret_id << ";\n"
                    << "  bra L_tlb_walk;\n"
                    << "L_wret_" << wret_id << ":\n"
                    << "  setp.eq.u64 %p0, %w_tag, 2048;\n";
        emit_bail_inline(cold_mem_ss, "@%p0");
        if (is_sp_grp) {
            cold_mem_ss << "  and.b64 %t0, %w_tag, 1; setp.eq.u64 %p0, %t0, 0; @%p0 mov.u64 %sp_vpg, %vpg; @%p0 mov.u64 %sp_delta, %w_delta;\n";
        } else if (!is_write) {
            cold_mem_ss << "  mov.u64 %l0_rtag, %vpg; mov.u64 %l0_rdelta, %w_delta;\n";
        } else {
            cold_mem_ss << "  and.b64 %t0, %w_tag, 1; setp.eq.u64 %p0, %t0, 0; @%p0 mov.u64 %l0_wtag, %vpg; @%p0 mov.u64 %l0_wdelta, %w_delta;\n";
        }
        cold_mem_ss << "  add.u64 " << out_ptr_reg << ", %va, %w_delta; bra " << lgo << ";\n";
    };

    // Helper: emit static jump with exact budget/interrupt check on back-edges!
    auto emit_static_jump = [&](std::ostringstream& s, uint64_t src_start_pc, bool src_has_back, bool src_is_spin,
                                uint64_t tgt_phys, int64_t pc_delta, uint32_t cnt,
                                bool is_back, bool count_already_added, int64_t fallthrough_next_bid) {
        auto it = reg.pc_to_bid.find(tgt_phys);
        if (!count_already_added && cnt > 0) {
            s << "  add.u32 %w_insns, %w_insns, " << cnt << ";\n";
        }
        if (pc_delta != 0) s << "  add.u64 %pc, %pc, " << (uint64_t)pc_delta << ";\n";
        if (it != reg.pc_to_bid.end()) {
            uint32_t raw_tgt = it->second;
            uint32_t tgt_bid = oplan.canon_id[raw_tgt];
            bool same_page = ((src_start_pc & ~0xFFFULL) == (tgt_phys & ~0xFFFULL));
            if (is_back) {
                std::string lchk = nlbl("L_bchk");
                // Jump cold check directly to loop target when non-spin same-page non-template
                // -> eliminates per-backedge BSSY/BSYNC reconvergence diamond!
                bool direct_cold_tgt = (!src_is_spin && same_page && oplan.bid_to_tmpl[raw_tgt] < 0);
                std::string lcont = direct_cold_tgt ? blbl(tgt_bid) : nlbl("L_bcont");
                s << "  setp.ge.u32 %p7, %w_insns, %rem; @%p7 bra L_exit;\n"
                  << "  add.u32 %chk, %chk, 1; and.b32 %w7, %chk, 4095; setp.eq.u32 %p7, %w7, 0; @%p7 bra " << lchk << ";\n";
                if (!direct_cold_tgt) s << lcont << ":\n";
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
                if (src_has_back) {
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
                if (src_is_spin) {
                    s << "  nanosleep.u32 64;\n"
                      << "  add.u32 %chk, %chk, 1; setp.ge.u32 %p7, %chk, 8192; @%p7 bra L_exit;\n";
                }
            }
            if (oplan.bid_omitted[raw_tgt]) {
                s << "  bra L_dispatch;\n";
            } else if (oplan.bid_to_tmpl[raw_tgt] >= 0) {
                s << "  mov.u32 %prow, " << oplan.bid_to_prow[raw_tgt] << ";\n";
                if (same_page) s << "  bra L_tmpl_" << oplan.bid_to_tmpl[raw_tgt] << "_0;\n";
                else           apex::emit_sv39_xpage_chain_ptx(s, tgt_phys, "L_tmpl_" + std::to_string(oplan.bid_to_tmpl[raw_tgt]) + "_0", "L_dispatch");
            } else if (same_page) {
                if (!is_back && (int64_t)tgt_bid == fallthrough_next_bid) {
                    // 0-instruction fallthrough!
                } else {
                    s << "  bra " << blbl(tgt_bid) << ";\n";
                }
            } else {
                apex::emit_sv39_xpage_chain_ptx(s, tgt_phys, blbl(tgt_bid), "L_dispatch");
            }
        } else {
            s << "  bra L_dispatch;\n";
        }
    };

    // ========================================================================
    // Emit Pass 3: Parameterized Templates FIRST (Hot L1I Cache Lines!)
    // Branchless Multi-Arm (1/2/3/4-way) Switch & Non-Faulting
    //          RAM-Load Hyperblock If-Conversion inside Parameterized Templates!
    // ========================================================================
    for (const auto& pt : oplan.templates) {
        auto load_p = [&](int32_t raw_p, const char* dst_reg, bool& is_lit, uint64_t& lv, std::string& out_expr) {
            if (!pt.is_varying[raw_p]) {
                is_lit = true; lv = pt.lit_val[raw_p]; out_expr = std::to_string(lv);
            } else {
                is_lit = false;
                uint32_t off_b = pt.slot_idx[raw_p] * 8u;
                body_ss << "  ld.const.u64 " << dst_reg << ", [%pbase + " << off_b << "];\n";
                out_expr = dst_reg;
            }
        };
        auto tgt_lbl = [&](bool is_loc, int32_t tid) -> std::string {
            return is_loc ? ("L_tmpl_" + std::to_string(pt.tmpl_id) + "_" + std::to_string(tid))
                          : blbl((uint32_t)tid);
        };

        // Pre-analyze local multi-arm switch / diamond / triangle hyperblocks inside pt.proto!
        const size_t NTB = pt.proto.ir_blocks.size();
        struct TmplHbCond {
            uint32_t li = 0, sub = 0, rs1 = 0, rs2 = 0;
            bool     s2_imm = false;
            int32_t  p_idx = -1, ic_pid = -1;
        };
        struct TmplHbArm {
            uint32_t li = 0, wr_mask = 0;
            bool     has_ld = false;
            int32_t  ic_pid = -1;
        };
        struct TmplHbPlan {
            bool valid = false;
            uint32_t join_li = 0;
            uint32_t wr_all  = 0;
            uint8_t  mode    = 0; // 1=tri_f, 2=tri_t, 3=diamond_2, 4=cascade_3, 5=cascade_4
            std::vector<TmplHbCond> conds;
            std::vector<TmplHbArm>  arms;
        };
        std::vector<TmplHbPlan> thb(NTB);
        std::vector<uint8_t>    skip_tblk(NTB, 0);

        if (apex::subwarp::subwarp_spec_enabled() && NTB >= 3) {
            std::vector<uint32_t> tpreds(NTB, 0);
            tpreds[0] = 1; // entry block
            for (size_t bi = 0; bi < NTB; ++bi) {
                const auto& ib = pt.proto.ir_blocks[bi];
                if (ib.ops.empty()) continue;
                const auto& lo = ib.ops.back();
                if (lo.kind == OIR_BR) {
                    if (lo.flag1 && lo.t_id >= 0 && (size_t)lo.t_id < NTB) tpreds[lo.t_id]++;
                    if (lo.flag2 && lo.f_id >= 0 && (size_t)lo.f_id < NTB) tpreds[lo.f_id]++;
                } else if (lo.kind == OIR_JMP) {
                    if (lo.flag1 && lo.t_id >= 0 && (size_t)lo.t_id < NTB) tpreds[lo.t_id]++;
                } else if (lo.kind != OIR_JALR && bi + 1 < NTB) {
                    tpreds[bi + 1]++;
                }
            }
            std::vector<uint8_t> tused(NTB, 0);
            auto check_tarm = [&](uint32_t ali, TmplHbArm& aout, uint32_t& j_li) -> bool {
                if (ali >= NTB || tused[ali]) return false;
                const auto& ab = pt.proto.ir_blocks[ali];
                if (ab.ops.empty() || ab.ops.size() > 14) return false;
                aout = TmplHbArm{}; aout.li = ali;
                uint32_t n_lds = 0;
                bool has_term_jmp = false;
                for (size_t k = 0; k < ab.ops.size(); ++k) {
                    const auto& o = ab.ops[k];
                    if (o.kind == OIR_OP_IMM || o.kind == OIR_OP_RR) {
                        if (o.rd == 2) return false;
                        if (o.rd) aout.wr_mask |= (1u << o.rd);
                    } else if (o.kind == OIR_LOAD) {
                        if (o.rd == 2 || ++n_lds > apex::subwarp::HB_MAX_ARM_LOADS) return false;
                        aout.has_ld = true;
                        if (o.rd) aout.wr_mask |= (1u << o.rd);
                    } else if (o.kind == OIR_INSTRET) {
                        if (o.p_idx >= 0) aout.ic_pid = o.p_idx;
                    } else if (o.kind == OIR_JMP && k + 1 == ab.ops.size() && o.flag1 && o.t_id >= 0 && (size_t)o.t_id < NTB) {
                        j_li = (uint32_t)o.t_id;
                        has_term_jmp = true;
                    } else {
                        return false;
                    }
                }
                if (!has_term_jmp) {
                    if (ali + 1 >= NTB) return false;
                    j_li = ali + 1;
                }
                return true;
            };
            auto check_tdisp = [&](uint32_t dli, TmplHbCond& cout, uint32_t& t_li, uint32_t& f_li) -> bool {
                if (dli >= NTB || tused[dli]) return false;
                const auto& db = pt.proto.ir_blocks[dli];
                if (db.ops.empty() || db.ops.back().kind != OIR_BR) return false;
                cout = TmplHbCond{}; cout.li = dli;
                for (size_t k = 0; k + 1 < db.ops.size(); ++k) {
                    if (db.ops[k].kind != OIR_INSTRET) return false;
                    if (db.ops[k].p_idx >= 0) cout.ic_pid = db.ops[k].p_idx;
                }
                const auto& bo = db.ops.back();
                if (!bo.flag1 || !bo.flag2 || bo.t_id < 0 || bo.f_id < 0) return false;
                cout.sub = bo.sub; cout.rs1 = bo.rs1; cout.rs2 = bo.rs2;
                cout.s2_imm = bo.s2_imm; cout.p_idx = bo.p_idx;
                t_li = (uint32_t)bo.t_id; f_li = (uint32_t)bo.f_id;
                return true;
            };

            for (size_t li = 0; li < NTB; ++li) {
                if (tused[li]) continue;
                const auto& ib = pt.proto.ir_blocks[li];
                if (ib.ops.empty() || ib.ops.back().kind != OIR_BR) continue;
                const auto& bo = ib.ops.back();
                if (!bo.flag1 || !bo.flag2 || bo.t_id < 0 || bo.f_id < 0) continue;
                uint32_t t0 = (uint32_t)bo.t_id, f0 = (uint32_t)bo.f_id;
                if (t0 == f0 || t0 == li || f0 == li || t0 >= NTB || f0 >= NTB) continue;

                TmplHbCond c0;
                c0.li = (uint32_t)li; c0.sub = bo.sub; c0.rs1 = bo.rs1; c0.rs2 = bo.rs2;
                c0.s2_imm = bo.s2_imm; c0.p_idx = bo.p_idx;

                TmplHbArm at, af; uint32_t jt = 0, jf = 0;
                bool okt = check_tarm(t0, at, jt);
                bool okf = check_tarm(f0, af, jf);

                TmplHbPlan p;
                if (okt && okf && jt == jf && jt != li && jt != t0 && jt != f0 &&
                    __builtin_popcount(at.wr_mask | af.wr_mask) <= 3) {
                    p.valid = true; p.mode = 3; p.join_li = jt; p.wr_all = at.wr_mask | af.wr_mask;
                    p.conds = {c0}; p.arms = {at, af};
                } else if (okf && jf == t0 && __builtin_popcount(af.wr_mask) <= 3) {
                    p.valid = true; p.mode = 1; p.join_li = t0; p.wr_all = af.wr_mask;
                    p.conds = {c0}; p.arms = {af};
                } else if (okt && jt == f0 && __builtin_popcount(at.wr_mask) <= 3) {
                    p.valid = true; p.mode = 2; p.join_li = f0; p.wr_all = at.wr_mask;
                    p.conds = {c0}; p.arms = {at};
                } else if (okf && !okt && jf != li && jf != f0) {
                    uint32_t jli = jf;
                    TmplHbCond c1; uint32_t t1 = 0, f1 = 0;
                    if (check_tdisp(t0, c1, t1, f1) && t1 != f1 && t1 != t0 && f1 != t0) {
                        TmplHbArm a1, a2, a3; uint32_t j1 = 0, j2 = 0, j3 = 0;
                        if (check_tarm(t1, a1, j1) && j1 == jli) {
                            if (check_tarm(f1, a2, j2) && j2 == jli &&
                                __builtin_popcount(af.wr_mask | a1.wr_mask | a2.wr_mask) <= 3) {
                                p.valid = true; p.mode = 4; p.join_li = jli;
                                p.wr_all = af.wr_mask | a1.wr_mask | a2.wr_mask;
                                p.conds = {c0, c1}; p.arms = {af, a1, a2};
                            } else {
                                TmplHbCond c2; uint32_t t2 = 0, f2 = 0;
                                if (check_tdisp(f1, c2, t2, f2) && t2 != f2 && t2 != f1 && f2 != f1 &&
                                    check_tarm(t2, a2, j2) && j2 == jli &&
                                    check_tarm(f2, a3, j3) && j3 == jli &&
                                    __builtin_popcount(af.wr_mask | a1.wr_mask | a2.wr_mask | a3.wr_mask) <= 3) {
                                    p.valid = true; p.mode = 5; p.join_li = jli;
                                    p.wr_all = af.wr_mask | a1.wr_mask | a2.wr_mask | a3.wr_mask;
                                    p.conds = {c0, c1, c2}; p.arms = {af, a1, a2, a3};
                                }
                            }
                        }
                    }
                }
                if (p.valid) {
                    thb[li] = p;
                    tused[li] = 1;
                    for (size_t ci = 1; ci < p.conds.size(); ++ci) {
                        uint32_t dli = p.conds[ci].li;
                        tused[dli] = 1;
                        if (tpreds[dli] == 1u) skip_tblk[dli] = 1;
                    }
                    for (const auto& a : p.arms) {
                        tused[a.li] = 1;
                        if (!a.has_ld && tpreds[a.li] == 1u) skip_tblk[a.li] = 1;
                    }
                }
            }
        }

        for (size_t li = 0; li < NTB; ++li) {
            if (skip_tblk[li]) continue;
            const auto& ib = pt.proto.ir_blocks[li];
            body_ss << "L_tmpl_" << pt.tmpl_id << "_" << li << ":\n";
            if (li == 0 && pt.proto.crosses_page) {
                body_ss << "  @!%p_bare bra " << bail_lbl << ";\n";
            }
            if (li == 0 && pt.num_slots > 0) {
                body_ss << "  mul.wide.u32 %t6, %prow, " << (R3_PARAM_STRIDE * 8u) << ";\n"
                        << "  mov.u64 %t7, c_ptbl; add.u64 %pbase, %t7, %t6;\n";
            }

            // Coalesce consecutive stack stores in template block (usually BB0 prologue!)
            bool sp_grp_valid = false;
            int64_t sp_grp_min = 0, sp_grp_max = 0;
            for (size_t oi = 0; oi < ib.ops.size(); ++oi) {
                const auto& op = ib.ops[oi];
                switch (op.kind) {
                    case OIR_OP_IMM: {
                        bool is_lit = false; uint64_t lv = 0; std::string kv;
                        load_p(op.p_idx, "%t5", is_lit, lv, kv);
                        std::string dst = rname(op.rd), s1 = rname(op.rs1);
                        if (op.rd == 2) sp_grp_valid = false;
                        switch (op.sub) {
                            case 0:  body_ss << "  add.u64 " << dst << ", " << s1 << ", " << kv << ";\n"; break;
                            case 1:  body_ss << "  xor.b64 " << dst << ", " << s1 << ", " << kv << ";\n"; break;
                            case 2:  body_ss << "  or.b64  " << dst << ", " << s1 << ", " << kv << ";\n"; break;
                            case 3:  body_ss << "  and.b64 " << dst << ", " << s1 << ", " << kv << ";\n"; break;
                            case 4:
                                if (is_lit) body_ss << "  shl.b64 " << dst << ", " << s1 << ", " << lv << ";\n";
                                else body_ss << "  cvt.u32.u64 %w0, " << kv << "; shl.b64 " << dst << ", " << s1 << ", %w0;\n";
                                break;
                            case 5:
                                if (is_lit) body_ss << "  shr.u64 " << dst << ", " << s1 << ", " << lv << ";\n";
                                else body_ss << "  cvt.u32.u64 %w0, " << kv << "; shr.u64 " << dst << ", " << s1 << ", %w0;\n";
                                break;
                            case 6:
                                if (is_lit) body_ss << "  shr.s64 " << dst << ", " << s1 << ", " << lv << ";\n";
                                else body_ss << "  cvt.u32.u64 %w0, " << kv << "; shr.s64 " << dst << ", " << s1 << ", %w0;\n";
                                break;
                            case 7:  body_ss << "  mul.lo.u64 " << dst << ", " << s1 << ", " << kv << ";\n"; break;
                            case 8:
                                body_ss << "  cvt.u32.u64 %w0, " << s1 << ";\n";
                                if (is_lit) body_ss << "  add.u32 %w0, %w0, " << (uint32_t)lv << ";\n";
                                else body_ss << "  cvt.u32.u64 %w1, " << kv << "; add.u32 %w0, %w0, %w1;\n";
                                body_ss << "  cvt.s64.s32 " << dst << ", %w0;\n"; break;
                            case 9:
                                body_ss << "  cvt.u32.u64 %w0, " << s1 << "; shl.b32 %w0, %w0, " << (uint32_t)lv << "; cvt.s64.s32 " << dst << ", %w0;\n"; break;
                            case 10:
                                body_ss << "  cvt.u32.u64 %w0, " << s1 << "; shr.u32 %w0, %w0, " << (uint32_t)lv << "; cvt.s64.s32 " << dst << ", %w0;\n"; break;
                            case 11:
                                body_ss << "  cvt.u32.u64 %w0, " << s1 << "; shr.s32 %w0, %w0, " << (uint32_t)lv << "; cvt.s64.s32 " << dst << ", %w0;\n"; break;
                            case 12:
                                body_ss << "  mov.u64 " << dst << ", " << kv << ";\n"; break;
                            case 13:
                                body_ss << "  add.u64 " << dst << ", %pc, " << kv << ";\n"; break;
                        }
                        break;
                    }
                    case OIR_OP_RR: {
                        if (op.rd == 2) sp_grp_valid = false;
                        std::string dst = rname(op.rd), s1 = rname(op.rs1), s2 = rname(op.rs2);
                        switch (op.sub) {
                            case 0: body_ss << "  add.u64 " << dst << ", " << s1 << ", " << s2 << ";\n"; break;
                            case 1: body_ss << "  sub.u64 " << dst << ", " << s1 << ", " << s2 << ";\n"; break;
                            case 2: body_ss << "  xor.b64 " << dst << ", " << s1 << ", " << s2 << ";\n"; break;
                            case 3: body_ss << "  or.b64  " << dst << ", " << s1 << ", " << s2 << ";\n"; break;
                            case 4: body_ss << "  and.b64 " << dst << ", " << s1 << ", " << s2 << ";\n"; break;
                            case 7: body_ss << "  mul.lo.u64 " << dst << ", " << s1 << ", " << s2 << ";\n"; break;
                        }
                        break;
                    }
                    case OIR_LOAD: {
                        bool is_lit = false; uint64_t lv = 0; std::string kv;
                        load_p(op.p_idx, "%t5", is_lit, lv, kv);
                        uint32_t sz = 1u << (op.sub & 3u);
                        int64_t imm = is_lit ? (int64_t)lv : 0;
                        std::string base_e = rname(op.rs1);
                        if (!is_lit) { body_ss << "  add.u64 %t4, " << base_e << ", " << kv << ";\n"; base_e = "%t4"; }
                        emit_group_translate(body_ss, ib.entry_off + op.orig_off, op.insns_before,
                                             base_e, imm, sz, sz, false, (op.rs1 == 2 && is_lit), "%grp_host");
                        if (op.rd) {
                            if (op.rd == 2) sp_grp_valid = false;
                            static const char* lops[7] = {"s8","s16","s32","u64","u8","u16","u32"};
                            body_ss << "  ld.global." << lops[op.sub] << " " << rname(op.rd) << ", [%grp_host];\n";
                        } else {
                            body_ss << "  ld.global.u8 %w0, [%grp_host];\n";
                        }
                        break;
                    }
                    case OIR_STORE: {
                        bool is_lit = false; uint64_t lv = 0; std::string kv;
                        load_p(op.p_idx, "%t5", is_lit, lv, kv);
                        uint32_t sz = 1u << (op.sub & 3u);
                        int64_t imm = is_lit ? (int64_t)lv : 0;
                        std::string addr;
                        if (op.rs1 == 2 && is_lit) {
                            if (!sp_grp_valid || imm < sp_grp_min || imm + (int64_t)sz > sp_grp_max) {
                                // Look ahead for consecutive sp stores with literal offsets!
                                int64_t mn = imm, mx = imm + (int64_t)sz; uint32_t ma = sz;
                                for (size_t k = oi + 1; k < ib.ops.size(); ++k) {
                                    const auto& ko = ib.ops[k];
                                    if (ko.kind == OIR_STORE && ko.rs1 == 2 && !pt.is_varying[ko.p_idx]) {
                                        int64_t ki = (int64_t)pt.lit_val[ko.p_idx]; uint32_t ks = 1u << (ko.sub & 3u);
                                        int64_t nmn = std::min(mn, ki), nmx = std::max(mx, ki + (int64_t)ks);
                                        if (nmx - nmn <= 128) { mn = nmn; mx = nmx; ma = std::max(ma, ks); }
                                    } else if (ko.rd == 2) break;
                                }
                                emit_group_translate(body_ss, ib.entry_off + op.orig_off, op.insns_before,
                                                     "%gx2", mn, mx - mn, ma, true, true, "%sp_host");
                                sp_grp_valid = true; sp_grp_min = mn; sp_grp_max = mx;
                            }
                            int64_t d_off = imm - sp_grp_min;
                            addr = (d_off == 0) ? "[%sp_host]" : ("[%sp_host + " + std::to_string(d_off) + "]");
                        } else {
                            std::string base_e = rname(op.rs1);
                            if (!is_lit) { body_ss << "  add.u64 %t4, " << base_e << ", " << kv << ";\n"; base_e = "%t4"; }
                            emit_group_translate(body_ss, ib.entry_off + op.orig_off, op.insns_before,
                                                 base_e, imm, sz, sz, true, false, "%grp_host");
                            addr = "[%grp_host]";
                        }
                        static const char* sops[4] = {"u8","u16","u32","u64"};
                        body_ss << "  st.global." << sops[op.sub] << " " << addr << ", " << rname(op.rs2) << ";\n";
                        // General Leaf-Path STLF shadow capture (zero extra memory traffic!)
                        if (pt.has_leaf_stlf && li == 0 && op.sub == 3 && op.rs1 == 2 && is_lit) {
                            for (size_t si = 0; si < pt.saved_sp_regs.size(); ++si) {
                                if (pt.saved_sp_regs[si].first == imm && pt.saved_sp_regs[si].second == op.rs2) {
                                    body_ss << "  mov.u64 %lf" << si << ", " << rname(op.rs2) << ";\n";
                                    break;
                                }
                            }
                        }
                        break;
                    }
                    case OIR_INSTRET: {
                        bool is_lit = false; uint64_t lv = 0; std::string kv;
                        load_p(op.p_idx, "%t5", is_lit, lv, kv);
                        if (is_lit) body_ss << "  add.u32 %w_insns, %w_insns, " << (uint32_t)lv << ";\n";
                        else        body_ss << "  cvt.u32.u64 %w0, " << kv << "; add.u32 %w_insns, %w_insns, %w0;\n";
                        break;
                    }
                    case OIR_BR: {
                        // Branchless Multi-Arm (1/2/3/4-way) Switch & Predicated-Load Template Hyperblock!
                        if (thb[li].valid && oi + 1 == ib.ops.size()) {
                            const auto& hb = thb[li];
                            std::vector<uint32_t> w_regs;
                            for (uint32_t r = 1; r < 32; ++r)
                                if (hb.wr_all & (1u << r)) w_regs.push_back(r);
                            static const char* kOrig[3] = { "%w_a", "%w_pte", "%w_pa" };
                            static const char* kAcc[3]  = { "%w_rpage", "%w_tag", "%w_delta" };
                            for (size_t k = 0; k < w_regs.size(); ++k) {
                                body_ss << "  mov.u64 " << kOrig[k] << ", " << rname(w_regs[k]) << ";\n"
                                        << "  mov.u64 " << kAcc[k]  << ", " << rname(w_regs[k]) << ";\n";
                            }
                            auto emit_tcmp = [&](const TmplHbCond& c, const char* pdst) {
                                std::string op2;
                                if (c.s2_imm) { bool il = false; uint64_t lv = 0; load_p(c.p_idx, "%t5", il, lv, op2); }
                                else op2 = rname(c.rs2);
                                const char* cmp = (c.sub==0)?"eq.u64":(c.sub==1)?"ne.u64":(c.sub==4)?"lt.s64":(c.sub==5)?"ge.s64":(c.sub==6)?"lt.u64":"ge.u64";
                                body_ss << "  setp." << cmp << " " << pdst << ", " << rname(c.rs1) << ", " << op2 << ";\n";
                            };
                            auto emit_pred_ic = [&](int32_t pid, const char* pr) {
                                if (pid < 0) return;
                                bool il = false; uint64_t lv = 0; std::string kv;
                                load_p(pid, "%t5", il, lv, kv);
                                if (il) body_ss << "  @" << pr << " add.u32 %w_insns, %w_insns, " << (uint32_t)lv << ";\n";
                                else    body_ss << "  cvt.u32.u64 %w0, " << kv << "; @" << pr << " add.u32 %w_insns, %w_insns, %w0;\n";
                            };
                            // Compute mutually exclusive arm predicates in %p2..%p5!
                            if (hb.mode == 1) { // tri_f (arm0 = fallthrough)
                                emit_tcmp(hb.conds[0], "%p0");
                                body_ss << "  not.pred %p2, %p0;\n";
                            } else if (hb.mode == 2) { // tri_t (arm0 = taken)
                                emit_tcmp(hb.conds[0], "%p2");
                            } else if (hb.mode == 3) { // diamond_2 (arm0 = taken, arm1 = fall)
                                emit_tcmp(hb.conds[0], "%p2");
                                body_ss << "  not.pred %p3, %p2;\n";
                            } else if (hb.mode == 4) { // cascade_3 (arm0 = !c0, arm1 = c0&c1, arm2 = c0&!c1)
                                emit_tcmp(hb.conds[0], "%p0");
                                emit_tcmp(hb.conds[1], "%p1");
                                body_ss << "  not.pred %p2, %p0;\n"
                                        << "  and.pred %p3, %p0, %p1;\n"
                                        << "  not.pred %p1, %p1; and.pred %p4, %p0, %p1;\n";
                                emit_pred_ic(hb.conds[1].ic_pid, "%p0");
                            } else { // cascade_4 (arm0 = !c0, arm1 = c0&c1, arm2 = c0&!c1&c2, arm3 = c0&!c1&!c2)
                                emit_tcmp(hb.conds[0], "%p0");
                                emit_tcmp(hb.conds[1], "%p1");
                                body_ss << "  not.pred %p2, %p0;\n"
                                        << "  and.pred %p3, %p0, %p1;\n"
                                        << "  not.pred %p1, %p1; and.pred %p5, %p0, %p1;\n"; // %p5 = c0 & !c1
                                emit_pred_ic(hb.conds[1].ic_pid, "%p0");
                                emit_pred_ic(hb.conds[2].ic_pid, "%p5");
                                emit_tcmp(hb.conds[2], "%p0");
                                body_ss << "  and.pred %p4, %p5, %p0;\n"
                                        << "  not.pred %p0, %p0; and.pred %p5, %p5, %p0;\n";
                            }

                            static const char* kArmP[4] = { "%p2", "%p3", "%p4", "%p5" };
                            uint32_t prev_wr = 0u;
                            for (size_t am = 0; am < hb.arms.size(); ++am) {
                                const auto& arm = hb.arms[am];
                                const auto& ab  = pt.proto.ir_blocks[arm.li];
                                const char* pr  = kArmP[am];
                                if (am > 0) {
                                    for (size_t k = 0; k < w_regs.size(); ++k)
                                        if (prev_wr & (1u << w_regs[k]))
                                            body_ss << "  mov.u64 " << rname(w_regs[k]) << ", " << kOrig[k] << ";\n";
                                }
                                std::string lcold;
                                if (arm.has_ld) {
                                    lcold = nlbl("L_thbc");
                                    cold_mem_ss << lcold << ":\n";
                                    for (size_t k = 0; k < w_regs.size(); ++k)
                                        cold_mem_ss << "  mov.u64 " << rname(w_regs[k]) << ", " << kOrig[k] << ";\n";
                                    cold_mem_ss << "  bra L_tmpl_" << pt.tmpl_id << "_" << arm.li << ";\n";
                                }
                                uint32_t ld_idx = 0;
                                for (const auto& aop : ab.ops) {
                                    if (aop.kind == OIR_OP_IMM) {
                                        bool il = false; uint64_t lv = 0; std::string kv;
                                        load_p(aop.p_idx, "%t5", il, lv, kv);
                                        std::string dst = rname(aop.rd), s1 = rname(aop.rs1);
                                        switch (aop.sub) {
                                            case 0:  body_ss << "  add.u64 " << dst << ", " << s1 << ", " << kv << ";\n"; break;
                                            case 1:  body_ss << "  xor.b64 " << dst << ", " << s1 << ", " << kv << ";\n"; break;
                                            case 2:  body_ss << "  or.b64  " << dst << ", " << s1 << ", " << kv << ";\n"; break;
                                            case 3:  body_ss << "  and.b64 " << dst << ", " << s1 << ", " << kv << ";\n"; break;
                                            case 4:  if (il) body_ss << "  shl.b64 " << dst << ", " << s1 << ", " << lv << ";\n";
                                                     else body_ss << "  cvt.u32.u64 %w0, " << kv << "; shl.b64 " << dst << ", " << s1 << ", %w0;\n"; break;
                                            case 5:  if (il) body_ss << "  shr.u64 " << dst << ", " << s1 << ", " << lv << ";\n";
                                                     else body_ss << "  cvt.u32.u64 %w0, " << kv << "; shr.u64 " << dst << ", " << s1 << ", %w0;\n"; break;
                                            case 6:  if (il) body_ss << "  shr.s64 " << dst << ", " << s1 << ", " << lv << ";\n";
                                                     else body_ss << "  cvt.u32.u64 %w0, " << kv << "; shr.s64 " << dst << ", " << s1 << ", %w0;\n"; break;
                                            case 7:  body_ss << "  mul.lo.u64 " << dst << ", " << s1 << ", " << kv << ";\n"; break;
                                            case 8:  body_ss << "  cvt.u32.u64 %w0, " << s1 << ";\n";
                                                     if (il) body_ss << "  add.u32 %w0, %w0, " << (uint32_t)lv << ";\n";
                                                     else body_ss << "  cvt.u32.u64 %w1, " << kv << "; add.u32 %w0, %w0, %w1;\n";
                                                     body_ss << "  cvt.s64.s32 " << dst << ", %w0;\n"; break;
                                            case 9:  body_ss << "  cvt.u32.u64 %w0, " << s1 << "; shl.b32 %w0, %w0, " << (uint32_t)lv << "; cvt.s64.s32 " << dst << ", %w0;\n"; break;
                                            case 10: body_ss << "  cvt.u32.u64 %w0, " << s1 << "; shr.u32 %w0, %w0, " << (uint32_t)lv << "; cvt.s64.s32 " << dst << ", %w0;\n"; break;
                                            case 11: body_ss << "  cvt.u32.u64 %w0, " << s1 << "; shr.s32 %w0, %w0, " << (uint32_t)lv << "; cvt.s64.s32 " << dst << ", %w0;\n"; break;
                                            case 12: body_ss << "  mov.u64 " << dst << ", " << kv << ";\n"; break;
                                            case 13: body_ss << "  add.u64 " << dst << ", %pc, " << kv << ";\n"; break;
                                        }
                                    } else if (aop.kind == OIR_OP_RR) {
                                        std::string dst = rname(aop.rd), s1 = rname(aop.rs1), s2 = rname(aop.rs2);
                                        switch (aop.sub) {
                                            case 0: body_ss << "  add.u64 " << dst << ", " << s1 << ", " << s2 << ";\n"; break;
                                            case 1: body_ss << "  sub.u64 " << dst << ", " << s1 << ", " << s2 << ";\n"; break;
                                            case 2: body_ss << "  xor.b64 " << dst << ", " << s1 << ", " << s2 << ";\n"; break;
                                            case 3: body_ss << "  or.b64  " << dst << ", " << s1 << ", " << s2 << ";\n"; break;
                                            case 4: body_ss << "  and.b64 " << dst << ", " << s1 << ", " << s2 << ";\n"; break;
                                            case 7: body_ss << "  mul.lo.u64 " << dst << ", " << s1 << ", " << s2 << ";\n"; break;
                                        }
                                    } else if (aop.kind == OIR_LOAD) {
                                        bool il = false; uint64_t lv = 0; std::string kv;
                                        load_p(aop.p_idx, "%t5", il, lv, kv);
                                        std::string base_e = rname(aop.rs1);
                                        int64_t imm = il ? (int64_t)lv : 0;
                                        if (!il) { body_ss << "  add.u64 %t4, " << base_e << ", " << kv << ";\n"; base_e = "%t4"; }
                                        std::string dst = aop.rd ? rname(aop.rd) : std::string();
                                        apex::subwarp::emit_pred_ram_load_ptx(
                                            body_ss, cold_mem_ss, base_e, imm, aop.sub, false, false, false, false,
                                            dst, pr, true, true,
                                            "thb_" + std::to_string(pt.tmpl_id) + "_" + std::to_string(li) + "_" + std::to_string(am) + "_" + std::to_string(ld_idx++),
                                            lcold);
                                    } else if (aop.kind == OIR_INSTRET && aop.p_idx >= 0) {
                                        emit_pred_ic(aop.p_idx, pr);
                                    }
                                }
                                for (size_t k = 0; k < w_regs.size(); ++k)
                                    if (arm.wr_mask & (1u << w_regs[k]))
                                        body_ss << "  selp.u64 " << kAcc[k] << ", " << rname(w_regs[k]) << ", " << kAcc[k] << ", " << pr << ";\n";
                                prev_wr = arm.wr_mask;
                            }
                            for (size_t k = 0; k < w_regs.size(); ++k)
                                body_ss << "  mov.u64 " << rname(w_regs[k]) << ", " << kAcc[k] << ";\n";
                            // Find next non-skipped block to allow clean fallthrough!
                            size_t nxt_li = li + 1;
                            while (nxt_li < NTB && skip_tblk[nxt_li]) nxt_li++;
                            if (hb.join_li != nxt_li) {
                                body_ss << "  bra " << tgt_lbl(true, (int32_t)hb.join_li) << ";\n";
                            }
                            break;
                        }
                        std::string op2;
                        if (op.s2_imm) {
                            bool is_lit = false; uint64_t lv = 0;
                            load_p(op.p_idx, "%t5", is_lit, lv, op2);
                        } else {
                            op2 = rname(op.rs2);
                        }
                        const char* cmp = (op.sub==0)?"eq.u64":(op.sub==1)?"ne.u64":(op.sub==4)?"lt.s64":(op.sub==5)?"ge.s64":(op.sub==6)?"lt.u64":"ge.u64";
                        body_ss << "  setp." << cmp << " %p0, " << rname(op.rs1) << ", " << op2 << ";\n";
                        if (!op.flag1) {
                            // External branch target (e.g. shared epilogue or Leaf-Path STLF epilogue!)
                            bool dl = false; uint64_t dv = 0; std::string de;
                            if (op.p_idx2 >= 0) {
                                load_p(op.p_idx2, "%t4", dl, dv, de);
                                body_ss << "  @%p0 add.u64 %pc, %pc, " << de << ";\n";
                            }
                            std::string tlbl = (pt.has_leaf_stlf && op.t_id == pt.leaf_epi_bid)
                                ? ("L_leaf_epi_t" + std::to_string(pt.tmpl_id)) // per-template leaf epilogue!
                                : tgt_lbl(false, op.t_id);
                            body_ss << "  @%p0 bra " << tlbl << ";\n";
                        } else {
                            body_ss << "  @%p0 bra " << tgt_lbl(true, op.t_id) << ";\n";
                        }
                        if (!(op.flag2 && op.f_id == (int32_t)(li + 1))) {
                            body_ss << "  bra " << tgt_lbl(op.flag2, op.f_id) << ";\n";
                        }
                        break;
                    }
                    case OIR_JMP: {
                        if (!op.flag1 && op.p_idx >= 0) {
                            bool dl = false; uint64_t dv = 0; std::string de;
                            load_p(op.p_idx, "%t4", dl, dv, de);
                            body_ss << "  add.u64 %pc, %pc, " << de << ";\n";
                        }
                        if (!(op.flag1 && op.t_id == (int32_t)(li + 1))) {
                            body_ss << "  bra " << tgt_lbl(op.flag1, op.t_id) << ";\n";
                        }
                        break;
                    }
                    case OIR_JALR: {
                        // 16-entry RAS push (Sv39 same-page guarded) + Hybrid Reg-PIC/BTB!
                        bool dl = false; uint64_t dv = 0; std::string de;
                        load_p(op.p_idx, "%t4", dl, dv, de);
                        body_ss << "  and.b64 %ret_pc, " << rname(op.rs1) << ", 18446744073709551614;\n"
                                << "  add.u64 %gx1, %pc, " << de << ";\n";
                        int32_t ret_jti = oplan.bid_to_jt_idx[op.t_id];
                        if (cfg.use_ras && ret_jti >= 0 && oplan.bid_to_tmpl[op.t_id] < 0) {
                            body_ss << "  xor.b64 %t0, %gx1, %pc; shr.u64 %t0, %t0, 12; setp.eq.u64 %p0, %t0, 0; or.pred %p0, %p0, %p_bare;\n"
                                    << "  mov.u64 %pc, %ret_pc; mov.u64 %t7, %gx1;\n"
                                    << "  selp.u32 %w_rjt, " << ((uint32_t)ret_jti + 1u) << ", 0, %p0; bra L_call_ras;\n";
                        } else {
                            body_ss << "  mov.u64 %pc, %ret_pc; bra L_jalr_ind;\n";
                        }
                        break;
                    }
                }
            }
            body_ss << "\n";
        }
    }

    // Emit Per-Template Leaf-Path STLF Epilogues (100% guarantees %lf0..%lf3 match pt.saved_sp_regs!)
    for (const auto& pt : oplan.templates) {
        if (!pt.has_leaf_stlf || pt.leaf_epi_bid < 0) continue;
        const BasicBlock& eb = reg.blocks[pt.leaf_epi_bid];
        body_ss << "L_leaf_epi_t" << pt.tmpl_id << ":\n";
        for (size_t i = 0; i < eb.insns.size(); ++i) {
            uint32_t ein = eb.insns[i].insn, eop = ein & 0x7Fu, ef3 = (ein >> 12) & 7u;
            uint32_t erd = (ein >> 7) & 31u, ers1 = (ein >> 15) & 31u, ers2 = (ein >> 20) & 31u, ef7 = (ein >> 25) & 0x7Fu;
            if (eop == 0x03 && ef3 == 3 && ers1 == 2) {
                int64_t off = rv_imm_i(ein);
                for (size_t si = 0; si < pt.saved_sp_regs.size(); ++si) {
                    if (pt.saved_sp_regs[si].first == off) {
                        body_ss << "  mov.u64 " << rname(erd) << ", %lf" << si << ";\n"; break;
                    }
                }
            } else if (eop == 0x13 && erd) {
                int64_t imm = rv_imm_i(ein);
                switch (ef3) {
                    case 0: body_ss << "  add.u64 " << rname(erd) << ", " << rname(ers1) << ", " << (uint64_t)imm << ";\n"; break;
                    case 4: body_ss << "  xor.b64 " << rname(erd) << ", " << rname(ers1) << ", " << (uint64_t)imm << ";\n"; break;
                    case 6: body_ss << "  or.b64  " << rname(erd) << ", " << rname(ers1) << ", " << (uint64_t)imm << ";\n"; break;
                    case 7: body_ss << "  and.b64 " << rname(erd) << ", " << rname(ers1) << ", " << (uint64_t)imm << ";\n"; break;
                    case 1: body_ss << "  shl.b64 " << rname(erd) << ", " << rname(ers1) << ", " << ((ein >> 20) & 63u) << ";\n"; break;
                    case 5: body_ss << (((ein >> 26) == 0) ? "  shr.u64 " : "  shr.s64 ") << rname(erd) << ", " << rname(ers1) << ", " << ((ein >> 20) & 63u) << ";\n"; break;
                }
            } else if (eop == 0x33 && erd) {
                if (ef7 == 0x20 && ef3 == 0) body_ss << "  sub.u64 " << rname(erd) << ", " << rname(ers1) << ", " << rname(ers2) << ";\n";
                else if (ef7 == 0 && ef3 == 0) body_ss << "  add.u64 " << rname(erd) << ", " << rname(ers1) << ", " << rname(ers2) << ";\n";
                else if (ef7 == 0 && ef3 == 4) body_ss << "  xor.b64 " << rname(erd) << ", " << rname(ers1) << ", " << rname(ers2) << ";\n";
                else if (ef7 == 0 && ef3 == 6) body_ss << "  or.b64  " << rname(erd) << ", " << rname(ers1) << ", " << rname(ers2) << ";\n";
                else if (ef7 == 0 && ef3 == 7) body_ss << "  and.b64 " << rname(erd) << ", " << rname(ers1) << ", " << rname(ers2) << ";\n";
            } else if (eop == 0x67) {
                body_ss << "  and.b64 %pc, %gx1, 18446744073709551614;\n"
                        << "  add.u32 %w_insns, %w_insns, " << (i + 1) << ";\n"
                        << (cfg.use_ras ? "  bra L_ras_ret;\n" : "  bra L_dispatch;\n");
            }
        }
        body_ss << "\n";
    }

    // ========================================================================
    // Emit Surviving Blocks: Pass 2 (Trap Fusion) / Pass 1 (SSA OoO) / Standard
    // ========================================================================
    for (size_t ei = 0; ei < emit_bids.size(); ++ei) {
        uint32_t bid = emit_bids[ei];
        int64_t next_emit_bid = (ei + 1 < emit_bids.size()) ? (int64_t)emit_bids[ei + 1] : -1;
        const BasicBlock& bb = reg.blocks[bid];

        // --------------------------------------------------------------------
        // PASS 2: Speculative Trap-Entry/Return Trace Fusion + LICM!
        // --------------------------------------------------------------------
        auto fit = tplan.fused_by_bid.find(bid);
        if (fit != tplan.fused_by_bid.end() && fit->second.valid) {
            const auto& ft = fit->second;
            stats.fused_trap_traces++;
            body_ss << blbl(bid) << ":\n";

            struct StlfE { uint32_t base; int64_t imm; uint32_t sz; int slot; bool sunk; int64_t coal_off; };
            std::vector<StlfE> stlf;
            int next_stlf = 0;
            bool is_c[32] = {}, dirty_c[32] = {}; uint64_t cval[32] = {}; is_c[0] = true;
            bool in_fused = false, sepc_known = false, sepc_dirty = false;
            bool scause_known = false, scause_dirty = false, stval_dirty = false;
            bool sstatus_ecall_pend = false, tlb_ctx_dirty = false;
            uint32_t known_priv = 0, pending_traps = 0, cnt = 0;
            uint64_t known_sepc = 0, known_scause = 0;
            bool coal_valid = false; uint32_t coal_base = 0; int64_t coal_min = 0, coal_max = 0;

            auto kill_stlf_r = [&](uint32_t r) {
                if (!r) return;
                stlf.erase(std::remove_if(stlf.begin(), stlf.end(),
                    [&](const StlfE& e) { return e.base == r && !e.sunk; }), stlf.end());
                for (auto& e : stlf) if (e.base == r && e.sunk) e.base = 0;
                if (coal_valid && coal_base == r) coal_valid = false;
            };
            auto make_flush = [&](bool inc_sunk, bool inc_cnt, bool inc_traps) -> std::string {
                std::ostringstream fs;
                if (inc_cnt && cnt > 0) fs << "  add.u32 %w_insns, %w_insns, " << cnt << ";\n";
                if (inc_traps && pending_traps > 0) fs << "  add.u64 %c_traps, %c_traps, " << pending_traps << ";\n";
                if (sepc_dirty)   fs << "  mov.u64 %c_sepc, " << known_sepc << ";\n";
                if (scause_dirty) fs << "  mov.u64 %c_scause, " << known_scause << ";\n";
                if (stval_dirty)  fs << "  mov.u64 %c_stval, 0;\n";
                if (sstatus_ecall_pend) {
                    fs << "  and.b64 %t0, %sst, " << MSTATUS_SIE << "; shl.b64 %t0, %t0, 4;\n"
                       << "  and.b64 %sst, %sst, " << ~(MSTATUS_SIE | MSTATUS_SPIE | MSTATUS_SPP) << ";\n"
                       << "  or.b64 %sst, %sst, %t0; mov.u32 %priv, 1;\n"
                       << "  and.b64 %tlb_ctx, %tlb_ctx, " << ~(3ULL << 2) << "; or.b64 %tlb_ctx, %tlb_ctx, 4;\n"
                       << "  mov.u64 %l0_rtag, 18446744073709551615; mov.u64 %l0_wtag, 18446744073709551615; mov.u64 %sp_vpg, 18446744073709551615;\n"
                       << "  mov.u32 %lr_sz, 0;\n";
                } else if (tlb_ctx_dirty) {
                    fs << "  mov.u32 %priv, " << known_priv << ";\n"
                       << "  and.b64 %tlb_ctx, %tlb_ctx, " << ~(3ULL << 2) << "; or.b64 %tlb_ctx, %tlb_ctx, " << ((uint64_t)known_priv << 2) << ";\n";
                }
                for (int r = 1; r < 32; ++r)
                    if (dirty_c[r]) fs << "  mov.u64 %gx" << r << ", " << cval[r] << ";\n";
                if (inc_sunk) {
                    for (const auto& e : stlf) {
                        if (e.sunk) {
                            if (e.coal_off == 0) fs << "  st.global.u64 [%coal_ptr], %stlf" << e.slot << ";\n";
                            else fs << "  st.global.u64 [%coal_ptr + " << e.coal_off << "], %stlf" << e.slot << ";\n";
                        }
                    }
                }
                return fs.str();
            };
            auto flush_r = [&](uint32_t r) { if (r && dirty_c[r]) { body_ss << "  mov.u64 %gx" << r << ", " << cval[r] << ";\n"; dirty_c[r] = false; } };
            auto kill_c  = [&](uint32_t r) { if (r) is_c[r] = dirty_c[r] = false; };
            auto set_c   = [&](uint32_t r, uint64_t v) { if (r) { is_c[r] = dirty_c[r] = true; cval[r] = v; } };
            auto op_r    = [&](uint32_t r) -> std::string { if (!r) return "%rz"; flush_r(r); return rname(r); };
            auto flush_sunk = [&]() {
                for (auto& e : stlf) if (e.sunk) {
                    if (e.coal_off == 0) body_ss << "  st.global.u64 [%coal_ptr], %stlf" << e.slot << ";\n";
                    else body_ss << "  st.global.u64 [%coal_ptr + " << e.coal_off << "], %stlf" << e.slot << ";\n";
                    e.sunk = false;
                }
            };

            bool licm_on = ft.licm_self_loop;
            std::string licm_lbl = blbl(bid);
            if (licm_on) {
                stats.licm_trap_loops++;
                licm_lbl = nlbl("L_licm_in");
                std::string l_fb = nlbl("L_licm_fb");
                // Guard: priv==0 && (stvec & ~3) == trap_entry_pc && linux_sbi_mode != 0 && !crossing_va
                body_ss << "  and.b64 %t0, %c_stvec, 18446744073709551612;\n"
                        << "  setp.ne.u32 %p0, %priv, 0;\n"
                        << "  setp.ne.or.u64 %p0, %t0, " << ft.trap_entry_pc << ", %p0;\n"
                        << "  ld.global.u32 %w0, [%vm + " << offsetof(VmState, linux_sbi_mode) << "];\n"
                        << "  setp.eq.or.u32 %p0, %w0, 0, %p0;\n"
                        << "  @%p0 bra " << l_fb << ";\n"
                        // Hoist S-mode DTLB + 256B SMC translation for sscratch + [min, max) ONCE before loop!
                        << "  mov.u32 %priv, 1; or.b64 %tlb_ctx, %tlb_ctx, 4;\n"
                        << "  mov.u64 %l0_wtag, 18446744073709551615;\n";
                std::string restore_u = "  mov.u32 %priv, 0; and.b64 %tlb_ctx, %tlb_ctx, " + std::to_string(~(3ULL << 2)) + ";\n";
                emit_group_translate(body_ss, 0, 0, "%c_sscratch", ft.sscratch_min_off,
                                     ft.sscratch_max_end - ft.sscratch_min_off, 8, true, false, "%coal_ptr", restore_u);
                body_ss << "  mov.u32 %priv, 0; and.b64 %tlb_ctx, %tlb_ctx, " << ~(3ULL << 2) << ";\n"
                        << "  mov.u64 %l0_wtag, 18446744073709551615; mov.u32 %lr_sz, 0;\n"
                        << "  and.b64 %sst, %sst, " << ~MSTATUS_SPP << "; or.b64 %sst, %sst, " << MSTATUS_SPIE << ";\n"
                        << licm_lbl << ":\n";
                cold_mem_ss << l_fb << ":\n  bra " << bail_lbl << ";\n";
                coal_valid = true; coal_base = 2; coal_min = ft.sscratch_min_off; coal_max = ft.sscratch_max_end;
            }

            auto can_sink = [&](size_t idx, uint32_t base, int64_t imm) -> bool {
                if (!rcfg.enable_trap_sink || !in_fused) return false;
                for (size_t k = idx + 1; k < ft.trace_insns.size(); ++k) {
                    uint32_t kin = ft.trace_insns[k].insn, kop = kin & 0x7Fu, kf3 = (kin >> 12) & 7u;
                    uint32_t krs1 = (kin >> 15) & 31u, krd = (kin >> 7) & 31u;
                    if (kop == 0x0F || kop == 0x2F) return false;
                    if (kop == 0x73 && kf3 != 0 && ((kin >> 20) & 0xFFFu) == 0x100u) return false;
                    if (kop == 0x03 && kf3 == 3 && krs1 == base && rv_imm_i(kin) == imm) return true;
                    if ((kop == 0x03 || kop == 0x23) && krs1 != base) return false;
                    if (krd == base && (kop == 0x13 || kop == 0x33 || kop == 0x03 || kop == 0x37 || kop == 0x17 || kop == 0x73)) return false;
                }
                return false;
            };

            bool term = false;
            for (size_t ti = 0; ti < ft.trace_insns.size(); ++ti) {
                const auto& d = ft.trace_insns[ti];
                uint32_t insn = d.insn, op = insn & 0x7Fu, rd = (insn >> 7) & 31u, f3 = (insn >> 12) & 7u;
                uint32_t rs1 = (insn >> 15) & 31u, rs2 = (insn >> 20) & 31u, f7 = (insn >> 25) & 0x7Fu;

                switch (op) {
                    case 0x37: if (rd) { set_c(rd, (uint64_t)rv_imm_u(insn)); kill_stlf_r(rd); } cnt++; break;
                    case 0x17: if (rd) { set_c(rd, (uint64_t)((int64_t)d.phys_pc + rv_imm_u(insn))); kill_stlf_r(rd); } cnt++; break;
                    case 0x13: {
                        int64_t imm = rv_imm_i(insn);
                        if (rd) {
                            if (is_c[rs1]) {
                                uint64_t a = cval[rs1], res = 0; uint32_t sh = (insn >> 20) & 63u;
                                switch (f3) {
                                    case 0: res = a + (uint64_t)imm; break; case 2: res = ((int64_t)a < imm) ? 1 : 0; break;
                                    case 3: res = (a < (uint64_t)imm) ? 1 : 0; break; case 4: res = a ^ (uint64_t)imm; break;
                                    case 6: res = a | (uint64_t)imm; break; case 7: res = a & (uint64_t)imm; break;
                                    case 1: res = a << sh; break;
                                    case 5: res = ((insn >> 26) == 0) ? (a >> sh) : (uint64_t)((int64_t)a >> sh); break;
                                }
                                set_c(rd, res);
                            } else {
                                std::string s1 = op_r(rs1);
                                switch (f3) {
                                    case 0:
                                        if (rs1 == 0) body_ss << "  mov.u64 " << rname(rd) << ", " << (uint64_t)imm << ";\n";
                                        else if (imm == 0) body_ss << "  mov.u64 " << rname(rd) << ", " << s1 << ";\n";
                                        else body_ss << "  add.u64 " << rname(rd) << ", " << s1 << ", " << (uint64_t)imm << ";\n";
                                        break;
                                    case 2: body_ss << "  setp.lt.s64 %p0, " << s1 << ", " << (uint64_t)imm << "; selp.u64 " << rname(rd) << ", 1, 0, %p0;\n"; break;
                                    case 3: body_ss << "  setp.lt.u64 %p0, " << s1 << ", " << (uint64_t)imm << "; selp.u64 " << rname(rd) << ", 1, 0, %p0;\n"; break;
                                    case 4: body_ss << "  xor.b64 " << rname(rd) << ", " << s1 << ", " << (uint64_t)imm << ";\n"; break;
                                    case 6: body_ss << "  or.b64  " << rname(rd) << ", " << s1 << ", " << (uint64_t)imm << ";\n"; break;
                                    case 7: body_ss << "  and.b64 " << rname(rd) << ", " << s1 << ", " << (uint64_t)imm << ";\n"; break;
                                    case 1: body_ss << "  shl.b64 " << rname(rd) << ", " << s1 << ", " << ((insn >> 20) & 63u) << ";\n"; break;
                                    case 5: body_ss << (((insn >> 26) == 0) ? "  shr.u64 " : "  shr.s64 ") << rname(rd) << ", " << s1 << ", " << ((insn >> 20) & 63u) << ";\n"; break;
                                }
                                kill_c(rd);
                            }
                            kill_stlf_r(rd);
                        }
                        cnt++; break;
                    }
                    case 0x1B: {
                        int32_t imm = (int32_t)rv_imm_i(insn);
                        if (rd) {
                            std::string s1 = op_r(rs1);
                            body_ss << "  cvt.u32.u64 %w0, " << s1 << ";\n";
                            if (f3 == 0) body_ss << "  add.u32 %w0, %w0, " << (uint32_t)imm << ";\n";
                            else if (f3 == 1) body_ss << "  shl.b32 %w0, %w0, " << (rs2 & 31u) << ";\n";
                            else if (f7 == 0) body_ss << "  shr.u32 %w0, %w0, " << (rs2 & 31u) << ";\n";
                            else body_ss << "  shr.s32 %w0, %w0, " << (rs2 & 31u) << ";\n";
                            body_ss << "  cvt.s64.s32 " << rname(rd) << ", %w0;\n";
                            kill_c(rd); kill_stlf_r(rd);
                        }
                        cnt++; break;
                    }
                    case 0x33: {
                        if (rd) {
                            std::string s1 = op_r(rs1), s2 = op_r(rs2);
                            if (f7 == 0x01 && f3 == 0) body_ss << "  mul.lo.u64 " << rname(rd) << ", " << s1 << ", " << s2 << ";\n";
                            else if (f7 == 0x20 && f3 == 0) body_ss << "  sub.u64 " << rname(rd) << ", " << s1 << ", " << s2 << ";\n";
                            else if (f7 == 0x20) body_ss << "  cvt.u32.u64 %w0, " << s2 << "; and.b32 %w0, %w0, 63; shr.s64 " << rname(rd) << ", " << s1 << ", %w0;\n";
                            else {
                                switch (f3) {
                                    case 0: body_ss << "  add.u64 " << rname(rd) << ", " << s1 << ", " << s2 << ";\n"; break;
                                    case 1: body_ss << "  cvt.u32.u64 %w0, " << s2 << "; and.b32 %w0, %w0, 63; shl.b64 " << rname(rd) << ", " << s1 << ", %w0;\n"; break;
                                    case 2: body_ss << "  setp.lt.s64 %p0, " << s1 << ", " << s2 << "; selp.u64 " << rname(rd) << ", 1, 0, %p0;\n"; break;
                                    case 3: body_ss << "  setp.lt.u64 %p0, " << s1 << ", " << s2 << "; selp.u64 " << rname(rd) << ", 1, 0, %p0;\n"; break;
                                    case 4: body_ss << "  xor.b64 " << rname(rd) << ", " << s1 << ", " << s2 << ";\n"; break;
                                    case 5: body_ss << "  cvt.u32.u64 %w0, " << s2 << "; and.b32 %w0, %w0, 63; shr.u64 " << rname(rd) << ", " << s1 << ", %w0;\n"; break;
                                    case 6: body_ss << "  or.b64  " << rname(rd) << ", " << s1 << ", " << s2 << ";\n"; break;
                                    case 7: body_ss << "  and.b64 " << rname(rd) << ", " << s1 << ", " << s2 << ";\n"; break;
                                }
                            }
                            kill_c(rd); kill_stlf_r(rd);
                        }
                        cnt++; break;
                    }
                    case 0x3B: {
                        if (rd) {
                            std::string s1 = op_r(rs1), s2 = op_r(rs2);
                            body_ss << "  cvt.u32.u64 %w0, " << s1 << "; cvt.u32.u64 %w1, " << s2 << ";\n";
                            if (f7 == 0x20 && f3 == 0) body_ss << "  sub.u32 %w0, %w0, %w1;\n";
                            else body_ss << "  add.u32 %w0, %w0, %w1;\n";
                            body_ss << "  cvt.s64.s32 " << rname(rd) << ", %w0;\n";
                            kill_c(rd); kill_stlf_r(rd);
                        }
                        cnt++; break;
                    }
                    case 0x03: {
                        int64_t imm = rv_imm_i(insn); uint32_t sz = 1u << (f3 & 3u);
                        int hit = -1;
                        if (f3 == 3) {
                            for (const auto& e : stlf) if (e.base == rs1 && e.imm == imm && e.sz == 8) { hit = e.slot; break; }
                        }
                        if (hit >= 0) {
                            if (rd) { body_ss << "  mov.u64 " << rname(rd) << ", %stlf" << hit << ";\n"; kill_c(rd); kill_stlf_r(rd); }
                        } else {
                            flush_r(rs1);
                            std::string bf = make_flush(true, true, true) + "  mov.u64 %pc, " + std::to_string(d.phys_pc) + ";\n";
                            emit_group_translate(body_ss, 0, 0, rname(rs1), imm, sz, sz, false, false, "%grp_host", bf);
                            if (rd) {
                                static const char* lops[7] = {"s8","s16","s32","u64","u8","u16","u32"};
                                body_ss << "  ld.global." << lops[f3] << " " << rname(rd) << ", [%grp_host];\n";
                                kill_c(rd); kill_stlf_r(rd);
                            } else body_ss << "  ld.global.u8 %w0, [%grp_host];\n";
                        }
                        cnt++; break;
                    }
                    case 0x23: {
                        int64_t imm = rv_imm_s(insn); uint32_t sz = 1u << f3;
                        flush_r(rs1); flush_r(rs2);
                        bool hit_coal = false; int64_t c_off = 0;
                        if (coal_valid && coal_base == rs1 && imm >= coal_min && imm + (int64_t)sz <= coal_max) {
                            hit_coal = true; c_off = imm - coal_min;
                        } else if (f3 == 3) {
                            int64_t mn = imm, mx = imm + 8; int cn = 1;
                            for (size_t k = ti + 1; k < ft.trace_insns.size(); ++k) {
                                uint32_t kin = ft.trace_insns[k].insn;
                                if ((kin & 0x7Fu) == 0x23u && ((kin >> 12) & 7u) == 3u && ((kin >> 15) & 31u) == rs1) {
                                    int64_t ko = rv_imm_s(kin);
                                    if (ko >= mn && ko + 8 - mn <= 256) { mn = std::min(mn, ko); mx = std::max(mx, ko + 8); cn++; }
                                    else break;
                                } else break;
                            }
                            if (cn >= 2) {
                                if (sstatus_ecall_pend && !tlb_ctx_dirty) {
                                    body_ss << "  mov.u32 %priv, 1; or.b64 %tlb_ctx, %tlb_ctx, 4; mov.u64 %l0_wtag, 18446744073709551615;\n";
                                    tlb_ctx_dirty = true;
                                }
                                std::string bf = make_flush(true, true, true) + "  mov.u64 %pc, " + std::to_string(d.phys_pc) + ";\n";
                                emit_group_translate(body_ss, 0, 0, rname(rs1), mn, mx - mn, 8, true, false, "%coal_ptr", bf);
                                coal_valid = true; coal_base = rs1; coal_min = mn; coal_max = mx;
                                hit_coal = true; c_off = imm - mn;
                            }
                        }
                        if (!hit_coal) {
                            if (sstatus_ecall_pend && !tlb_ctx_dirty) {
                                body_ss << "  mov.u32 %priv, 1; or.b64 %tlb_ctx, %tlb_ctx, 4; mov.u64 %l0_wtag, 18446744073709551615;\n";
                                tlb_ctx_dirty = true;
                            }
                            std::string bf = make_flush(true, true, true) + "  mov.u64 %pc, " + std::to_string(d.phys_pc) + ";\n";
                            emit_group_translate(body_ss, 0, 0, rname(rs1), imm, sz, sz, true, false, "%grp_host", bf);
                        }
                        bool do_sink = (f3 == 3 && hit_coal && next_stlf < 8 && can_sink(ti, rs1, imm));
                        if (!do_sink) {
                            std::string addr = hit_coal ? (c_off == 0 ? "[%coal_ptr]" : ("[%coal_ptr + " + std::to_string(c_off) + "]")) : "[%grp_host]";
                            static const char* sops[4] = {"u8","u16","u32","u64"};
                            body_ss << "  st.global." << sops[f3] << " " << addr << ", " << rname(rs2) << ";\n";
                        } else {
                            stats.sunk_trap_stores++;
                        }
                        stlf.erase(std::remove_if(stlf.begin(), stlf.end(), [&](const StlfE& e) {
                            if (e.sunk) return false;
                            if (e.base != rs1) return true;
                            return !(imm + (int64_t)sz <= e.imm || e.imm + (int64_t)e.sz <= imm);
                        }), stlf.end());
                        if (f3 == 3 && next_stlf < 8) {
                            int sl = next_stlf++;
                            body_ss << "  mov.u64 %stlf" << sl << ", " << rname(rs2) << ";\n";
                            stlf.push_back({rs1, imm, 8, sl, do_sink, c_off});
                        }
                        cnt++; break;
                    }
                    case 0x63: {
                        cnt++;
                        uint64_t tgt = (uint64_t)((int64_t)d.phys_pc + rv_imm_b(insn));
                        if (is_c[rs1] && is_c[rs2]) {
                            uint64_t a = cval[rs1], b = cval[rs2];
                            bool tk = (f3==0)?(a==b):(f3==1)?(a!=b):(f3==4)?((int64_t)a<(int64_t)b):(f3==5)?((int64_t)a>=(int64_t)b):(f3==6)?(a<b):(a>=b);
                            stats.folded_trap_branches++;
                            if (!tk) break; // Statically NOT taken -> 0 PTX insns!
                            body_ss << make_flush(true, true, true);
                            cnt = 0; pending_traps = 0; sepc_dirty = scause_dirty = stval_dirty = false;
                            sstatus_ecall_pend = tlb_ctx_dirty = false;
                            for (int r = 1; r < 32; ++r) dirty_c[r] = false;
                            emit_static_jump(body_ss, bb.start_pc, false, false, tgt, (int64_t)(tgt - bb.start_pc), 0, tgt <= d.phys_pc, true, -1);
                            term = true; break;
                        }
                        std::string s1 = op_r(rs1), s2 = op_r(rs2);
                        const char* cmp = (f3==0)?"eq.u64":(f3==1)?"ne.u64":(f3==4)?"lt.s64":(f3==5)?"ge.s64":(f3==6)?"lt.u64":"ge.u64";
                        body_ss << "  setp." << cmp << " %p0, " << s1 << ", " << s2 << ";\n";
                        if (tgt == bb.start_pc) {
                            // Self-loop back-edge! Flush sunk stores/CSRs ONLY on loop exit or budget/interrupt exit!
                            if (cnt > 0) { body_ss << "  add.u32 %w_insns, %w_insns, " << cnt << ";\n"; cnt = 0; }
                            if (pending_traps > 0) { body_ss << "  add.u64 %c_traps, %c_traps, " << pending_traps << ";\n"; pending_traps = 0; }
                            std::string l_re = nlbl("L_tf_re"), l_go = nlbl("L_tf_go");
                            body_ss << "  setp.lt.and.u32 %p1, %w_insns, %rem, %p0;\n"
                                    << "  @!%p1 bra " << l_re << ";\n"
                                    << "  add.u32 %chk, %chk, 1; and.b32 %w7, %chk, 4095; setp.ne.u32 %p2, %w7, 0; @%p2 bra " << licm_lbl << ";\n"
                                    << "  ld.global.u32 %w7, [%vm + " << offsetof(VmState, stop_gpu) << "];\n"
                                    << "  ld.global.u32 %w6, [%vm + " << offsetof(VmState, jit_irq_wake) << "]; or.b32 %w7, %w7, %w6;\n"
                                    << "  setp.ne.u32 %p2, %w7, 0; @%p2 bra " << l_re << ";\n"
                                    << "  ld.global.u32 %w7, [%vm + " << offsetof(VmState, tlb_epoch) << "]; setp.ne.u32 %p2, %w7, %tep; @%p2 bra " << l_re << ";\n"
                                    << "  bra " << licm_lbl << ";\n";
                            cold_mem_ss << l_re << ":\n"
                                        << make_flush(true, false, false)
                                        << "  @%p0 bra L_exit;\n"
                                        << "  bra " << l_go << ";\n";
                            body_ss << l_go << ":\n";
                            sepc_dirty = scause_dirty = stval_dirty = false;
                            sstatus_ecall_pend = tlb_ctx_dirty = false;
                            for (int r = 1; r < 32; ++r) dirty_c[r] = false;
                            for (auto& e : stlf) e.sunk = false;
                            emit_static_jump(body_ss, bb.start_pc, false, false, d.phys_pc + d.ilen,
                                             (int64_t)((d.phys_pc + d.ilen) - bb.start_pc), 0, false, true, next_emit_bid);
                            term = true;
                        } else {
                            // Forward side-exit (e.g. a7 == 999 exit from U-mode!)
                            std::string l_tk = nlbl("L_tf_tk");
                            body_ss << "  @%p0 bra " << l_tk << ";\n";
                            cold_mem_ss << l_tk << ":\n" << make_flush(true, true, true);
                            emit_static_jump(cold_mem_ss, bb.start_pc, false, false, tgt, (int64_t)(tgt - bb.start_pc), 0, tgt <= d.phys_pc, true, -1);
                        }
                        break;
                    }
                    case 0x73: {
                        if (insn == 0x00000073u) { // ECALL inside fused trace!
                            cnt++;
                            if (!licm_on) {
                                std::string l_sl = nlbl("L_ec_sl");
                                body_ss << "  and.b64 %t0, %c_stvec, 18446744073709551612;\n"
                                        << "  setp.ne.u32 %p0, %priv, 0;\n"
                                        << "  setp.ne.or.u64 %p0, %t0, " << ft.trap_entry_pc << ", %p0;\n"
                                        << "  ld.global.u32 %w0, [%vm + " << offsetof(VmState, linux_sbi_mode) << "];\n"
                                        << "  setp.eq.or.u32 %p0, %w0, 0, %p0;\n"
                                        << "  @%p0 bra " << l_sl << ";\n";
                                cold_mem_ss << l_sl << ":\n" << make_flush(true, false, true)
                                            << "  add.u32 %w_insns, %w_insns, " << (cnt - 1) << ";\n"
                                            << "  add.u64 %pc, %pc, " << (uint64_t)(d.phys_pc - bb.start_pc) << ";\n"
                                            << "  bra " << bail_lbl << ";\n";
                            }
                            in_fused = true; known_priv = 1;
                            sepc_known = true; known_sepc = d.phys_pc; sepc_dirty = true;
                            scause_known = true; known_scause = 8; scause_dirty = true;
                            stval_dirty = true; sstatus_ecall_pend = true;
                            pending_traps++;
                        } else if (insn == 0x10200073u) { // SRET inside fused trace!
                            cnt++;
                            if (!licm_on) {
                                body_ss << "  and.b64 %sst, %sst, " << ~MSTATUS_SPP << "; or.b64 %sst, %sst, " << MSTATUS_SPIE << ";\n";
                            }
                            if (tlb_ctx_dirty) {
                                body_ss << "  mov.u32 %priv, 0; and.b64 %tlb_ctx, %tlb_ctx, " << ~(3ULL << 2) << ";\n"
                                        << "  mov.u64 %l0_rtag, 18446744073709551615; mov.u64 %l0_wtag, 18446744073709551615; mov.u64 %sp_vpg, 18446744073709551615;\n";
                                tlb_ctx_dirty = false;
                            }
                            sstatus_ecall_pend = false; in_fused = false; known_priv = 0;
                        } else { // CSR inside fused trace!
                            uint32_t csr = (insn >> 20) & 0xFFFu;
                            uint32_t sub = f3 & 3u; bool is_imm = (f3 >= 5);
                            bool do_w = (sub == 1) || (rs1 != 0);
                            bool do_r = (sub != 1) || (rd != 0);
                            if (csr == 0x142u && !do_w && do_r && scause_known) {
                                if (rd) { set_c(rd, known_scause); kill_stlf_r(rd); }
                                cnt++; break;
                            }
                            if (csr == 0x141u && !do_w && do_r && sepc_known) {
                                if (rd) { set_c(rd, known_sepc); kill_stlf_r(rd); }
                                cnt++; break;
                            }
                            if (csr == 0x141u && sub == 1 && rd == 0 && !is_imm && is_c[rs1]) {
                                sepc_known = true; known_sepc = cval[rs1] & ~1ULL; sepc_dirty = true;
                                cnt++; break;
                            }
                            if (csr == 0x140u && sub == 1 && !is_imm) {
                                std::string s1 = op_r(rs1);
                                if (rd == rs1 && rd != 0) body_ss << "  mov.u64 %t7, %c_sscratch; mov.u64 %c_sscratch, " << s1 << "; mov.u64 " << rname(rd) << ", %t7;\n";
                                else {
                                    if (rd) body_ss << "  mov.u64 %t7, %c_sscratch;\n";
                                    body_ss << "  mov.u64 %c_sscratch, " << s1 << ";\n";
                                    if (rd) body_ss << "  mov.u64 " << rname(rd) << ", %t7;\n";
                                }
                                if (rd) {
                                    kill_c(rd);
                                    bool keep_c = (licm_on && rd == 2 && rs1 == 2 && coal_valid && coal_base == 2);
                                    for (auto& e : stlf) if (e.base == rd && e.sunk) e.base = 0;
                                    stlf.erase(std::remove_if(stlf.begin(), stlf.end(),
                                        [&](const StlfE& e) { return e.base == rd && !e.sunk; }), stlf.end());
                                    if (!keep_c && coal_valid && coal_base == rd) coal_valid = false;
                                }
                                cnt++; break;
                            }
                            // Generic fallback CSR inside trace
                            flush_sunk();
                            if (csr == 0x105u && do_r && !do_w && rd) { body_ss << "  mov.u64 " << rname(rd) << ", %c_stvec;\n"; kill_c(rd); kill_stlf_r(rd); }
                            cnt++;
                        }
                        break;
                    }
                    default:
                        flush_sunk();
                        cnt++; break;
                }
                if (term) break;
            }
            if (!term) {
                body_ss << make_flush(true, true, true);
                uint64_t epc = ft.trace_insns.back().phys_pc + ft.trace_insns.back().ilen;
                emit_static_jump(body_ss, bb.start_pc, false, false, epc, (int64_t)(epc - bb.start_pc), 0, false, true, next_emit_bid);
            }
            body_ss << "\n";
            continue;
        }

        // --------------------------------------------------------------------
        // PASS 1: Software OoO + Hyperblock + KnownBits v2.f32/v2.u64 Emitter!
        // --------------------------------------------------------------------
        if (ooo_plan.active && ooo_plan.blks[bid].eligible && (!enable_wt || !wt.bid_to_wt_idx.count(bid))) {
            const auto& ob = ooo_plan.blks[bid];
            body_ss << blbl(bid) << ":\n";

            // Self-Loop Unroll/Algebraic Burst OR Diamond-Latch Header Prologue!
            if (loop_plan.self_loops.count(bid)) {
                auto fit = reg.pc_to_bid.find(ob.end_pc);
                bool fall_in = (fit != reg.pc_to_bid.end() && oplan.bid_to_tmpl[fit->second] < 0 && !oplan.bid_omitted[fit->second]);
                std::string fall_lbl = fall_in ? blbl(fit->second) : "L_dispatch";
                bool fall_sp = fall_in && ((ob.start_pc & ~0xFFFULL) == (ob.end_pc & ~0xFFFULL));
                std::string epi_lbl = "L_lp_epi_" + std::to_string(canon_emit_id[bid]);
                if (apex::loop_opt::emit_self_loop_burst(body_ss, cold_mem_ss, loop_plan, bid, loop_env,
                                                         epi_lbl, fall_lbl, (int64_t)(ob.end_pc - ob.start_pc),
                                                         fall_sp, uid)) {
                    body_ss << epi_lbl << ":\n";
                }
            } else if (loop_plan.diamond_by_hdr.count(bid)) {
                apex::loop_opt::emit_diamond_hdr_prologue(body_ss, loop_plan, bid,
                                                          "L_dl_fast_" + std::to_string(canon_emit_id[bid]));
            }

            const auto& order = ob.sched_order;
            int N = (int)ob.ir.size();

            // Linear-scan virtual register allocator over `order`
            std::vector<int> last_use(N, -1);
            for (int pos = 0; pos < (int)order.size(); ++pos) {
                const auto& nd = ob.ir[order[pos]];
                for (int k = 0; k < nd.nargs; ++k)
                    if (nd.a[k] >= 0) last_use[nd.a[k]] = std::max(last_use[nd.a[k]], pos);
            }
            int end_pos = (int)order.size();
            for (int r = 1; r < 32; ++r) if (ob.final_gpr[r] >= 0) last_use[ob.final_gpr[r]] = end_pos;
            for (int r = 0; r < 32; ++r) if (ob.final_fpr[r] >= 0) last_use[ob.final_fpr[r]] = end_pos;
            if (ob.term_kind == OooBlock::OT_BR && ob.term_pred >= 0) last_use[ob.term_pred] = end_pos;
            if (ob.term_kind == OooBlock::OT_JALR && ob.term_jalr_rs1 >= 0) last_use[ob.term_jalr_rs1] = end_pos;
            if (ob.icnt_ssa >= 0) last_use[ob.icnt_ssa] = end_pos;

            std::vector<std::string> vreg(N), vreg_hi(N);
            std::vector<int> free_u, free_f, free_p, free_w;
            int next_u = 0, next_f = 0, next_p = 0, next_w = 0;
            std::vector<int> aslot(N, -1), aslot_hi(N, -1);

            auto alloc_r = [&](OooValType vt, int& sl_out) -> std::string {
                if (vt == OVT_U64) {
                    if (!free_u.empty()) { sl_out = free_u.back(); free_u.pop_back(); }
                    else { sl_out = next_u++; max_vu = std::max(max_vu, next_u); }
                    return "%vu" + std::to_string(sl_out);
                } else if (vt == OVT_F32) {
                    if (!free_f.empty()) { sl_out = free_f.back(); free_f.pop_back(); }
                    else { sl_out = next_f++; max_vf = std::max(max_vf, next_f); }
                    return "%vf" + std::to_string(sl_out);
                } else if (vt == OVT_PRED) {
                    if (!free_p.empty()) { sl_out = free_p.back(); free_p.pop_back(); }
                    else { sl_out = next_p++; max_vp = std::max(max_vp, next_p); }
                    return "%vp" + std::to_string(sl_out);
                } else {
                    if (!free_w.empty()) { sl_out = free_w.back(); free_w.pop_back(); }
                    else { sl_out = next_w++; max_vw = std::max(max_vw, next_w); }
                    return "%vw" + std::to_string(sl_out);
                }
            };
            auto rel_r = [&](OooValType vt, int sl) {
                if (sl < 0) return;
                if (vt == OVT_U64) free_u.push_back(sl);
                else if (vt == OVT_F32) free_f.push_back(sl);
                else if (vt == OVT_PRED) free_p.push_back(sl);
                else free_w.push_back(sl);
            };

            for (int32_t id : order) {
                const auto& nd = ob.ir[id];
                if (nd.op == ON_READ_GPR) vreg[id] = rname(nd.imm_u32);
                else if (nd.op == ON_READ_FPR) vreg[id] = fname(nd.imm_u32);
                else if (nd.op == ON_CONST_U64) vreg[id] = std::to_string(nd.imm_u64);
                else if (nd.op == ON_CONST_U32) vreg[id] = std::to_string(nd.imm_u32);
                else if (nd.op == ON_CONST_F32) {
                    char buf[32]; std::snprintf(buf, sizeof(buf), "0f%08X", nd.imm_u32); vreg[id] = buf;
                }
            }

            // Same-Base Memory Group Coalescing inside OoO block!
            // Key = (base_ssa, is_write) -> ONE host pointer `%hpK` per base+rw!
            // Precise-Exception Guarantee: if block has stores, ALL store groups are translated BEFORE
            // any store executes (Wait: we translate each group lazily before first use; and since DAG orders
            // all loads BEFORE stores, and we pre-translate all store groups at the first store, 0 partial writes!).
            struct OooMemGrp {
                int32_t  base_ssa = -1;
                bool     is_write = false;
                bool     is_sp    = false;
                int64_t  min_off  = 1000000000LL;
                int64_t  max_end  = -1000000000LL;
                uint32_t max_align = 1;
                std::string hp_reg;
                bool     emitted  = false;
            };
            std::map<std::pair<int32_t, bool>, OooMemGrp> mgrps;
            std::vector<int32_t> store_nodes;
            for (int32_t id : order) {
                const auto& nd = ob.ir[id];
                if (!is_ooo_load(nd.op) && !is_ooo_store(nd.op)) continue;
                bool is_w = is_ooo_store(nd.op);
                if (is_w) store_nodes.push_back(id);
                uint32_t sz = (nd.op == ON_LOAD_V2_U64) ? 16u :
                              (nd.op == ON_LOAD_V2_F32 || nd.op == ON_STORE_F64_BOX) ? 8u :
                              (nd.op == ON_LOAD_F32 || nd.op == ON_STORE_F32) ? 4u : (1u << (nd.imm_u32 & 3u));
                auto key = std::make_pair(nd.a[0], is_w);
                auto& g = mgrps[key];
                if (g.base_ssa < 0) {
                    g.base_ssa = nd.a[0]; g.is_write = is_w;
                    g.is_sp = (ob.ir[nd.a[0]].op == ON_READ_GPR && ob.ir[nd.a[0]].imm_u32 == 2);
                }
                g.min_off   = std::min(g.min_off, nd.imm_i64);
                g.max_end   = std::max(g.max_end, nd.imm_i64 + (int64_t)sz);
                g.max_align = std::max(g.max_align, sz);
            }
            int hp_idx = 0;
            for (auto& kv : mgrps) {
                auto& g = kv.second;
                if (g.max_end - g.min_off <= 128) {
                    // Check alignment compatibility across offsets in group
                    bool align_ok = true;
                    for (int32_t id : order) {
                        const auto& nd = ob.ir[id];
                        if ((!is_ooo_load(nd.op) && !is_ooo_store(nd.op)) || is_ooo_store(nd.op) != g.is_write || nd.a[0] != g.base_ssa) continue;
                        uint32_t sz = (nd.op == ON_LOAD_V2_U64) ? 16u :
                                      (nd.op == ON_LOAD_V2_F32 || nd.op == ON_STORE_F64_BOX) ? 8u :
                                      (nd.op == ON_LOAD_F32 || nd.op == ON_STORE_F32) ? 4u : (1u << (nd.imm_u32 & 3u));
                        if (((nd.imm_i64 - g.min_off) % (int64_t)sz) != 0) { align_ok = false; break; }
                    }
                    if (align_ok) {
                        g.hp_reg = "%hp" + std::to_string(hp_idx++);
                        max_hp = std::max(max_hp, hp_idx);
                    }
                }
            }

            // Coalesce Same-(base_ssa, pred_ssa) Predicated RAM Loads into ONE ultra-lean check!
            struct OooPredMemGrp {
                int32_t  base_ssa  = -1;
                int32_t  pred_ssa  = -1;
                int64_t  min_off   = 1000000000LL;
                int64_t  max_end   = -1000000000LL;
                uint32_t max_align = 1;
                uint32_t count     = 0;
                std::string hp_reg;
                bool     emitted   = false;
            };
            std::map<std::pair<int32_t, int32_t>, OooPredMemGrp> pmgrps;
            for (int32_t id : order) {
                const auto& nd = ob.ir[id];
                if (!is_ooo_pred_load(nd.op) || ob.ir[nd.a[0]].op == ON_CONST_U64) continue;
                uint32_t sz = (nd.op == ON_PRED_LOAD_F32) ? 4u : (1u << (nd.imm_u32 & 3u));
                auto& g = pmgrps[{nd.a[0], nd.a[1]}];
                if (g.base_ssa < 0) { g.base_ssa = nd.a[0]; g.pred_ssa = nd.a[1]; }
                g.min_off   = std::min(g.min_off, nd.imm_i64);
                g.max_end   = std::max(g.max_end, nd.imm_i64 + (int64_t)sz);
                g.max_align = std::max(g.max_align, sz);
                g.count++;
            }
            for (auto& kv : pmgrps) {
                auto& g = kv.second;
                if (g.count >= 2 && (g.max_end - g.min_off) <= 128) {
                    bool align_ok = true;
                    for (int32_t id : order) {
                        const auto& nd = ob.ir[id];
                        if (!is_ooo_pred_load(nd.op) || nd.a[0] != g.base_ssa || nd.a[1] != g.pred_ssa) continue;
                        uint32_t sz = (nd.op == ON_PRED_LOAD_F32) ? 4u : (1u << (nd.imm_u32 & 3u));
                        if (((nd.imm_i64 - g.min_off) % (int64_t)sz) != 0) { align_ok = false; break; }
                    }
                    if (align_ok) {
                        g.hp_reg = "%hp" + std::to_string(hp_idx++);
                        max_hp = std::max(max_hp, hp_idx);
                    }
                }
            }

            // Track if we need to pre-translate all store groups before emitting first store (precise faults!)
            bool pre_translated_stores = false;
            auto get_mem_addr = [&](const OooNode& nd, uint32_t sz, bool is_w) -> std::string {
                auto it = mgrps.find({nd.a[0], is_w});
                if (it != mgrps.end() && !it->second.hp_reg.empty()) {
                    auto& g = it->second;
                    if (!g.emitted) {
                        emit_group_translate(body_ss, 0, 0, vreg[nd.a[0]], g.min_off,
                                             g.max_end - g.min_off, g.max_align, is_w, g.is_sp, g.hp_reg);
                        g.emitted = true;
                    }
                    int64_t d_off = nd.imm_i64 - g.min_off;
                    return (d_off == 0) ? ("[" + g.hp_reg + "]") : ("[" + g.hp_reg + " + " + std::to_string(d_off) + "]");
                }
                bool is_sp = (ob.ir[nd.a[0]].op == ON_READ_GPR && ob.ir[nd.a[0]].imm_u32 == 2);
                emit_group_translate(body_ss, 0, 0, vreg[nd.a[0]], nd.imm_i64, sz, sz, is_w, is_sp, "%grp_host");
                return "[%grp_host]";
            };

            // Compiler-Guided Pointer-Chase Runahead Prefetch Analysis for OoO Block
            struct OooPfHint {
                int32_t  load_id  = -1;
                int      emit_pos = -1; // Emit right BEFORE this pos in `order` (or at end of `order`)
                uint32_t base_gpr = 0;  // 0 = direct pointer; >0 = base_gpr + (val << shift) + offset
                uint32_t shift    = 0;
                int64_t  offset   = 0;
                bool     is_recur = false;
            } ooo_pf;
            if (enable_runahead) {
                const bool is_lp_blk = ob.has_back_loop ||
                    (bid < is_loop_hdr.size() && is_loop_hdr[bid] != 0) ||
                    loop_plan.diamond_by_hdr.count(bid) || loop_plan.self_loops.count(bid);
                auto is_base_invar = [&](uint32_t r) -> bool {
                    if (r == 0 || r == 2) return false;
                    int32_t fg = ob.final_gpr[r];
                    return (fg < 0) || (ob.ir[fg].op == ON_READ_GPR && ob.ir[fg].imm_u32 == r);
                };
                auto find_first_use_pos = [&](int load_pos, int32_t lid) -> int {
                    for (int p = load_pos + 1; p < (int)order.size(); ++p) {
                        const auto& u = ob.ir[order[p]];
                        for (int k = 0; k < u.nargs; ++k) {
                            if (u.a[k] == lid) return p;
                        }
                    }
                    return (int)order.size();
                };
                for (int lp = 0; lp < (int)order.size() && !ooo_pf.is_recur; ++lp) {
                    int32_t lid = order[lp];
                    const auto& lnd = ob.ir[lid];
                    if (lnd.op != ON_LOAD_INT) continue;
                    // Pattern 1: Self-recurrent pointer load in loop block: p = *(p + off)
                    if (is_lp_blk && lnd.imm_u32 == 3) {
                        int32_t base_id = lnd.a[0];
                        uint32_t ptr_r = 0;
                        int64_t extra_off = 0;
                        if (base_id >= 0 && ob.ir[base_id].op == ON_READ_GPR) {
                            ptr_r = ob.ir[base_id].imm_u32;
                        } else if (base_id >= 0 && ob.ir[base_id].op == ON_ADD64) {
                            int32_t a0 = ob.ir[base_id].a[0], a1 = ob.ir[base_id].a[1];
                            if (a0 >= 0 && a1 >= 0 && ob.ir[a0].op == ON_READ_GPR && ob.ir[a1].op == ON_CONST_U64) {
                                ptr_r = ob.ir[a0].imm_u32; extra_off = (int64_t)ob.ir[a1].imm_u64;
                            } else if (a0 >= 0 && a1 >= 0 && ob.ir[a1].op == ON_READ_GPR && ob.ir[a0].op == ON_CONST_U64) {
                                ptr_r = ob.ir[a1].imm_u32; extra_off = (int64_t)ob.ir[a0].imm_u64;
                            }
                        }
                        if (ptr_r != 0 && ptr_r != 2 && ob.final_gpr[ptr_r] == lid) {
                            int ep = find_first_use_pos(lp, lid);
                            int post_ops = (int)order.size() - ep;
                            if (post_ops >= 8 || !store_nodes.empty()) {
                                ooo_pf = {lid, ep, 0, 0, lnd.imm_i64 + extra_off, true};
                                break;
                            }
                        }
                    }
                    // Pattern 2: Scaled-index pointer-chase recurrence: idx = *(base + (idx << S) + off)
                    if (is_lp_blk && (lnd.imm_u32 == 3 || lnd.imm_u32 == 6)) {
                        int32_t base_id = lnd.a[0];
                        if (base_id >= 0 && ob.ir[base_id].op == ON_ADD64) {
                            for (int side = 0; side < 2 && !ooo_pf.is_recur; ++side) {
                                int32_t b_id = ob.ir[base_id].a[side];
                                int32_t s_id = ob.ir[base_id].a[1 - side];
                                if (b_id < 0 || s_id < 0 || ob.ir[b_id].op != ON_READ_GPR) continue;
                                uint32_t b_gpr = ob.ir[b_id].imm_u32;
                                if (!is_base_invar(b_gpr)) continue;
                                uint32_t idx_gpr = 0, sh = 0;
                                if (ob.ir[s_id].op == ON_SHL64) {
                                    int32_t x_id = ob.ir[s_id].a[0], c_id = ob.ir[s_id].a[1];
                                    if (x_id >= 0 && c_id >= 0 && ob.ir[x_id].op == ON_READ_GPR &&
                                        ob.ir[c_id].op == ON_CONST_U64 && ob.ir[c_id].imm_u64 <= 12ULL) {
                                        idx_gpr = ob.ir[x_id].imm_u32;
                                        sh = (uint32_t)ob.ir[c_id].imm_u64;
                                    }
                                } else if (ob.ir[s_id].op == ON_READ_GPR) {
                                    idx_gpr = ob.ir[s_id].imm_u32; sh = 0;
                                }
                                if (idx_gpr != 0 && idx_gpr != 2 && ob.final_gpr[idx_gpr] == lid) {
                                    int ep = find_first_use_pos(lp, lid);
                                    int post_ops = (int)order.size() - ep;
                                    if (post_ops >= 8 || !store_nodes.empty()) {
                                        ooo_pf = {lid, ep, b_gpr, sh, lnd.imm_i64, true};
                                    }
                                }
                            }
                        }
                    }
                    // Pattern 3: Intra-block two-level dependent pointer load: rB = *(rA + off1); ...; _ = *(rB + off2)
                    if (lnd.imm_u32 == 3 && ooo_pf.load_id < 0) {
                        for (int p2 = lp + 4; p2 < (int)order.size(); ++p2) {
                            const auto& nd2 = ob.ir[order[p2]];
                            if (!is_ooo_load(nd2.op)) continue;
                            int32_t b2 = nd2.a[0];
                            int64_t off2 = nd2.imm_i64;
                            bool dep = (b2 == lid);
                            if (!dep && b2 >= 0 && ob.ir[b2].op == ON_ADD64) {
                                int32_t x0 = ob.ir[b2].a[0], x1 = ob.ir[b2].a[1];
                                if (x0 == lid && x1 >= 0 && ob.ir[x1].op == ON_CONST_U64) { dep = true; off2 += (int64_t)ob.ir[x1].imm_u64; }
                                else if (x1 == lid && x0 >= 0 && ob.ir[x0].op == ON_CONST_U64) { dep = true; off2 += (int64_t)ob.ir[x0].imm_u64; }
                            }
                            if (dep) {
                                // Emit right after sibling loads before p2, only if >=4 ops of lead time remain
                                int ep = lp + 1;
                                while (ep < p2 && is_ooo_load(ob.ir[order[ep]].op)) ++ep;
                                if (p2 - ep >= 4) {
                                    ooo_pf = {lid, ep, 0, 0, off2, false};
                                }
                                break;
                            }
                        }
                    }
                }
            }
            auto emit_ooo_pf_now = [&]() {
                if (ooo_pf.load_id < 0 || vreg[ooo_pf.load_id].empty()) return;
                const std::string& pv = vreg[ooo_pf.load_id];
                if (ooo_pf.base_gpr == 0) {
                    if (ooo_pf.offset == 0) body_ss << "  mov.u64 %t0, " << pv << ";\n";
                    else                    body_ss << "  add.u64 %t0, " << pv << ", " << (uint64_t)ooo_pf.offset << ";\n";
                } else {
                    std::string br = rname(ooo_pf.base_gpr);
                    if (ooo_pf.shift == 0) body_ss << "  add.u64 %t0, " << br << ", " << pv << ";\n";
                    else                   body_ss << "  shl.b64 %t0, " << pv << ", " << ooo_pf.shift << "; add.u64 %t0, " << br << ", %t0;\n";
                    if (ooo_pf.offset != 0) body_ss << "  add.u64 %t0, %t0, " << (uint64_t)ooo_pf.offset << ";\n";
                }
                apex::warp_dtlb::emit_runahead_prefetch_from_t0_ptx(body_ss, cfg.smp_coherent, ooo_pf.is_recur);
                ooo_pf.load_id = -1;
            };

            // Emit scheduled SSA nodes!
            for (int pos = 0; pos < (int)order.size(); ++pos) {
                if (ooo_pf.load_id >= 0 && pos == ooo_pf.emit_pos) emit_ooo_pf_now();
                int32_t id = order[pos];
                const auto& nd = ob.ir[id];
                if (nd.op == ON_READ_GPR || nd.op == ON_READ_FPR || nd.op == ON_CONST_U64 ||
                    nd.op == ON_CONST_U32 || nd.op == ON_CONST_F32) continue;

                // Before FIRST store, pre-translate all other coalesced store groups whose bases are already ready!
                if (is_ooo_store(nd.op) && !pre_translated_stores && store_nodes.size() >= 2) {
                    pre_translated_stores = true;
                    for (auto& kv : mgrps) {
                        auto& g = kv.second;
                        if (g.is_write && !g.emitted && !g.hp_reg.empty() && !vreg[g.base_ssa].empty()) {
                            emit_group_translate(body_ss, 0, 0, vreg[g.base_ssa], g.min_off,
                                                 g.max_end - g.min_off, g.max_align, true, g.is_sp, g.hp_reg);
                            g.emitted = true;
                        }
                    }
                }

                if (nd.op == ON_EXTRACT_V2_F32_HI || nd.op == ON_EXTRACT_V2_U64_HI) {
                    vreg[id] = vreg_hi[nd.a[0]];
                    aslot[id] = aslot_hi[nd.a[0]];
                    aslot_hi[nd.a[0]] = -1;
                    continue;
                }

                std::string dst;
                if (nd.vt != OVT_VOID) dst = alloc_r(nd.vt, aslot[id]);
                vreg[id] = dst;

                auto arg = [&](int k) -> const std::string& { return vreg[nd.a[k]]; };
                const char* rm  = ptx_fp_rm(nd.imm_u32);
                const char* irm = ptx_f2i_rm(nd.imm_u32);

                switch (nd.op) {
                    case ON_CONST_PRED: body_ss << "  setp.ne.u32 " << dst << ", " << nd.imm_u32 << ", 0;\n"; break;
                    case ON_PC_REL:
                        if (nd.imm_i64 == 0) body_ss << "  mov.u64 " << dst << ", %pc;\n";
                        else                 body_ss << "  add.u64 " << dst << ", %pc, " << (uint64_t)nd.imm_i64 << ";\n";
                        break;
                    case ON_ADD64: body_ss << "  add.u64 " << dst << ", " << arg(0) << ", " << arg(1) << ";\n"; break;
                    case ON_SUB64: body_ss << "  sub.u64 " << dst << ", " << arg(0) << ", " << arg(1) << ";\n"; break;
                    case ON_AND64: body_ss << "  and.b64 " << dst << ", " << arg(0) << ", " << arg(1) << ";\n"; break;
                    case ON_OR64:  body_ss << "  or.b64  " << dst << ", " << arg(0) << ", " << arg(1) << ";\n"; break;
                    case ON_XOR64: body_ss << "  xor.b64 " << dst << ", " << arg(0) << ", " << arg(1) << ";\n"; break;
                    case ON_SHL64:
                        if (ob.ir[nd.a[1]].op == ON_CONST_U64) body_ss << "  shl.b64 " << dst << ", " << arg(0) << ", " << (ob.ir[nd.a[1]].imm_u64 & 63u) << ";\n";
                        else body_ss << "  cvt.u32.u64 %w0, " << arg(1) << "; and.b32 %w0, %w0, 63; shl.b64 " << dst << ", " << arg(0) << ", %w0;\n";
                        break;
                    case ON_SRL64:
                        if (ob.ir[nd.a[1]].op == ON_CONST_U64) body_ss << "  shr.u64 " << dst << ", " << arg(0) << ", " << (ob.ir[nd.a[1]].imm_u64 & 63u) << ";\n";
                        else body_ss << "  cvt.u32.u64 %w0, " << arg(1) << "; and.b32 %w0, %w0, 63; shr.u64 " << dst << ", " << arg(0) << ", %w0;\n";
                        break;
                    case ON_SRA64:
                        if (ob.ir[nd.a[1]].op == ON_CONST_U64) body_ss << "  shr.s64 " << dst << ", " << arg(0) << ", " << (ob.ir[nd.a[1]].imm_u64 & 63u) << ";\n";
                        else body_ss << "  cvt.u32.u64 %w0, " << arg(1) << "; and.b32 %w0, %w0, 63; shr.s64 " << dst << ", " << arg(0) << ", %w0;\n";
                        break;
                    case ON_MUL64: body_ss << "  mul.lo.u64 " << dst << ", " << arg(0) << ", " << arg(1) << ";\n"; break;
                    case ON_DIVS64:
                        body_ss << "  setp.eq.u64 %p0, " << arg(1) << ", 0; setp.eq.u64 %p1, " << arg(0) << ", 9223372036854775808; setp.eq.and.u64 %p1, " << arg(1) << ", 18446744073709551615, %p1; or.pred %p2, %p0, %p1;\n"
                                << "  selp.u64 %t1, 1, " << arg(1) << ", %p2; div.s64 %t0, " << arg(0) << ", %t1; selp.u64 %t0, 9223372036854775808, %t0, %p1; selp.u64 " << dst << ", 18446744073709551615, %t0, %p0;\n";
                        break;
                    case ON_DIVU64:
                        body_ss << "  setp.eq.u64 %p0, " << arg(1) << ", 0; selp.u64 %t1, 1, " << arg(1) << ", %p0; div.u64 %t0, " << arg(0) << ", %t1; selp.u64 " << dst << ", 18446744073709551615, %t0, %p0;\n";
                        break;
                    case ON_REMS64:
                        body_ss << "  setp.eq.u64 %p0, " << arg(1) << ", 0; setp.eq.u64 %p1, " << arg(0) << ", 9223372036854775808; setp.eq.and.u64 %p1, " << arg(1) << ", 18446744073709551615, %p1; or.pred %p2, %p0, %p1;\n"
                                << "  selp.u64 %t1, 1, " << arg(1) << ", %p2; rem.s64 %t0, " << arg(0) << ", %t1; selp.u64 %t0, 0, %t0, %p1; selp.u64 " << dst << ", " << arg(0) << ", %t0, %p0;\n";
                        break;
                    case ON_REMU64:
                        body_ss << "  setp.eq.u64 %p0, " << arg(1) << ", 0; selp.u64 %t1, 1, " << arg(1) << ", %p0; rem.u64 %t0, " << arg(0) << ", %t1; selp.u64 " << dst << ", " << arg(0) << ", %t0, %p0;\n";
                        break;
                    case ON_ADD32_SEXT:
                        if (ob.ir[nd.a[1]].op == ON_CONST_U64) body_ss << "  cvt.u32.u64 %w0, " << arg(0) << "; add.u32 %w0, %w0, " << (uint32_t)ob.ir[nd.a[1]].imm_u64 << "; cvt.s64.s32 " << dst << ", %w0;\n";
                        else body_ss << "  cvt.u32.u64 %w0, " << arg(0) << "; cvt.u32.u64 %w1, " << arg(1) << "; add.u32 %w0, %w0, %w1; cvt.s64.s32 " << dst << ", %w0;\n";
                        break;
                    case ON_SUB32_SEXT:
                        body_ss << "  cvt.u32.u64 %w0, " << arg(0) << "; cvt.u32.u64 %w1, " << arg(1) << "; sub.u32 %w0, %w0, %w1; cvt.s64.s32 " << dst << ", %w0;\n"; break;
                    case ON_SHL32_SEXT:
                        if (ob.ir[nd.a[1]].op == ON_CONST_U64) body_ss << "  cvt.u32.u64 %w0, " << arg(0) << "; shl.b32 %w0, %w0, " << (ob.ir[nd.a[1]].imm_u64 & 31u) << "; cvt.s64.s32 " << dst << ", %w0;\n";
                        else body_ss << "  cvt.u32.u64 %w0, " << arg(0) << "; cvt.u32.u64 %w1, " << arg(1) << "; and.b32 %w1, %w1, 31; shl.b32 %w0, %w0, %w1; cvt.s64.s32 " << dst << ", %w0;\n";
                        break;
                    case ON_SRL32_SEXT:
                        if (ob.ir[nd.a[1]].op == ON_CONST_U64) body_ss << "  cvt.u32.u64 %w0, " << arg(0) << "; shr.u32 %w0, %w0, " << (ob.ir[nd.a[1]].imm_u64 & 31u) << "; cvt.s64.s32 " << dst << ", %w0;\n";
                        else body_ss << "  cvt.u32.u64 %w0, " << arg(0) << "; cvt.u32.u64 %w1, " << arg(1) << "; and.b32 %w1, %w1, 31; shr.u32 %w0, %w0, %w1; cvt.s64.s32 " << dst << ", %w0;\n";
                        break;
                    case ON_SRA32_SEXT:
                        if (ob.ir[nd.a[1]].op == ON_CONST_U64) body_ss << "  cvt.u32.u64 %w0, " << arg(0) << "; shr.s32 %w0, %w0, " << (ob.ir[nd.a[1]].imm_u64 & 31u) << "; cvt.s64.s32 " << dst << ", %w0;\n";
                        else body_ss << "  cvt.u32.u64 %w0, " << arg(0) << "; cvt.u32.u64 %w1, " << arg(1) << "; and.b32 %w1, %w1, 31; shr.s32 %w0, %w0, %w1; cvt.s64.s32 " << dst << ", %w0;\n";
                        break;
                    case ON_MUL32_SEXT:
                        body_ss << "  cvt.u32.u64 %w0, " << arg(0) << "; cvt.u32.u64 %w1, " << arg(1) << "; mul.lo.u32 %w0, %w0, %w1; cvt.s64.s32 " << dst << ", %w0;\n"; break;
                    case ON_DIVS32_SEXT:
                        body_ss << "  cvt.u32.u64 %w0, " << arg(0) << "; cvt.u32.u64 %w1, " << arg(1) << ";\n"
                                << "  setp.eq.u32 %p0, %w1, 0; setp.eq.u32 %p1, %w0, 2147483648; setp.eq.and.u32 %p1, %w1, 4294967295, %p1; or.pred %p2, %p0, %p1;\n"
                                << "  selp.u32 %w2, 1, %w1, %p2; div.s32 %w0, %w0, %w2; selp.u32 %w0, 2147483648, %w0, %p1; selp.u32 %w0, 4294967295, %w0, %p0; cvt.s64.s32 " << dst << ", %w0;\n";
                        break;
                    case ON_DIVU32_SEXT:
                        body_ss << "  cvt.u32.u64 %w0, " << arg(0) << "; cvt.u32.u64 %w1, " << arg(1) << ";\n"
                                << "  setp.eq.u32 %p0, %w1, 0; selp.u32 %w2, 1, %w1, %p0; div.u32 %w0, %w0, %w2; selp.u32 %w0, 4294967295, %w0, %p0; cvt.s64.s32 " << dst << ", %w0;\n";
                        break;
                    case ON_REMS32_SEXT:
                        body_ss << "  cvt.u32.u64 %w0, " << arg(0) << "; cvt.u32.u64 %w1, " << arg(1) << ";\n"
                                << "  setp.eq.u32 %p0, %w1, 0; setp.eq.u32 %p1, %w0, 2147483648; setp.eq.and.u32 %p1, %w1, 4294967295, %p1; or.pred %p2, %p0, %p1;\n"
                                << "  selp.u32 %w2, 1, %w1, %p2; rem.s32 %w2, %w0, %w2; selp.u32 %w2, 0, %w2, %p1; selp.u32 %w0, %w0, %w2, %p0; cvt.s64.s32 " << dst << ", %w0;\n";
                        break;
                    case ON_REMU32_SEXT:
                        body_ss << "  cvt.u32.u64 %w0, " << arg(0) << "; cvt.u32.u64 %w1, " << arg(1) << ";\n"
                                << "  setp.eq.u32 %p0, %w1, 0; selp.u32 %w2, 1, %w1, %p0; rem.u32 %w2, %w0, %w2; selp.u32 %w0, %w0, %w2, %p0; cvt.s64.s32 " << dst << ", %w0;\n";
                        break;
                    case ON_SEXT32:     body_ss << "  cvt.u32.u64 %w0, " << arg(0) << "; cvt.s64.s32 " << dst << ", %w0;\n"; break;
                    case ON_ZEXT32:     body_ss << "  and.b64 " << dst << ", " << arg(0) << ", 4294967295;\n"; break;
                    // Native 32-bit OVT_U32 SSA operations!
                    case ON_TRUNC32:
                        if (ob.ir[nd.a[0]].op == ON_CONST_U64) body_ss << "  mov.u32 " << dst << ", " << (uint32_t)ob.ir[nd.a[0]].imm_u64 << ";\n";
                        else body_ss << "  cvt.u32.u64 " << dst << ", " << arg(0) << ";\n";
                        break;
                    case ON_SEXT32_W:
                        if (ob.ir[nd.a[0]].op == ON_CONST_U32) body_ss << "  mov.u64 " << dst << ", " << (uint64_t)(int64_t)(int32_t)ob.ir[nd.a[0]].imm_u32 << ";\n";
                        else body_ss << "  cvt.s64.s32 " << dst << ", " << arg(0) << ";\n";
                        break;
                    case ON_ZEXT32_W:
                        if (ob.ir[nd.a[0]].op == ON_CONST_U32) body_ss << "  mov.u64 " << dst << ", " << (uint64_t)ob.ir[nd.a[0]].imm_u32 << ";\n";
                        else body_ss << "  cvt.u64.u32 " << dst << ", " << arg(0) << ";\n";
                        break;
                    case ON_ADD32: body_ss << "  add.u32 " << dst << ", " << arg(0) << ", " << arg(1) << ";\n"; break;
                    case ON_SUB32: body_ss << "  sub.u32 " << dst << ", " << arg(0) << ", " << arg(1) << ";\n"; break;
                    case ON_AND32: body_ss << "  and.b32 " << dst << ", " << arg(0) << ", " << arg(1) << ";\n"; break;
                    case ON_OR32:  body_ss << "  or.b32  " << dst << ", " << arg(0) << ", " << arg(1) << ";\n"; break;
                    case ON_XOR32: body_ss << "  xor.b32 " << dst << ", " << arg(0) << ", " << arg(1) << ";\n"; break;
                    case ON_MUL32: body_ss << "  mul.lo.u32 " << dst << ", " << arg(0) << ", " << arg(1) << ";\n"; break;
                    case ON_SHL32: case ON_SRL32: case ON_SRA32: {
                        const char* sop = (nd.op == ON_SHL32) ? "shl.b32" : (nd.op == ON_SRL32 ? "shr.u32" : "shr.s32");
                        std::string s0 = arg(0);
                        if (ob.ir[nd.a[0]].op == ON_CONST_U32) { body_ss << "  mov.u32 %w0, " << s0 << ";\n"; s0 = "%w0"; }
                        if (ob.ir[nd.a[1]].op == ON_CONST_U32)
                            body_ss << "  " << sop << " " << dst << ", " << s0 << ", " << (ob.ir[nd.a[1]].imm_u32 & 31u) << ";\n";
                        else
                            body_ss << "  and.b32 %w1, " << arg(1) << ", 31; " << sop << " " << dst << ", " << s0 << ", %w1;\n";
                        break;
                    }
                    case ON_DIVS32: {
                        std::string s0 = arg(0), s1 = arg(1);
                        if (ob.ir[nd.a[0]].op == ON_CONST_U32) { body_ss << "  mov.u32 %w0, " << s0 << ";\n"; s0 = "%w0"; }
                        if (ob.ir[nd.a[1]].op == ON_CONST_U32) { body_ss << "  mov.u32 %w1, " << s1 << ";\n"; s1 = "%w1"; }
                        body_ss << "  setp.eq.u32 %p0, " << s1 << ", 0; setp.eq.u32 %p1, " << s0 << ", 2147483648; setp.eq.and.u32 %p1, " << s1 << ", 4294967295, %p1; or.pred %p2, %p0, %p1;\n"
                                << "  selp.u32 %w2, 1, " << s1 << ", %p2; div.s32 %w3, " << s0 << ", %w2; selp.u32 %w3, 2147483648, %w3, %p1; selp.u32 " << dst << ", 4294967295, %w3, %p0;\n";
                        break;
                    }
                    case ON_DIVU32: {
                        std::string s0 = arg(0), s1 = arg(1);
                        if (ob.ir[nd.a[0]].op == ON_CONST_U32) { body_ss << "  mov.u32 %w0, " << s0 << ";\n"; s0 = "%w0"; }
                        if (ob.ir[nd.a[1]].op == ON_CONST_U32) { body_ss << "  mov.u32 %w1, " << s1 << ";\n"; s1 = "%w1"; }
                        body_ss << "  setp.eq.u32 %p0, " << s1 << ", 0; selp.u32 %w2, 1, " << s1 << ", %p0; div.u32 %w3, " << s0 << ", %w2; selp.u32 " << dst << ", 4294967295, %w3, %p0;\n";
                        break;
                    }
                    case ON_REMS32: {
                        std::string s0 = arg(0), s1 = arg(1);
                        if (ob.ir[nd.a[0]].op == ON_CONST_U32) { body_ss << "  mov.u32 %w0, " << s0 << ";\n"; s0 = "%w0"; }
                        if (ob.ir[nd.a[1]].op == ON_CONST_U32) { body_ss << "  mov.u32 %w1, " << s1 << ";\n"; s1 = "%w1"; }
                        body_ss << "  setp.eq.u32 %p0, " << s1 << ", 0; setp.eq.u32 %p1, " << s0 << ", 2147483648; setp.eq.and.u32 %p1, " << s1 << ", 4294967295, %p1; or.pred %p2, %p0, %p1;\n"
                                << "  selp.u32 %w2, 1, " << s1 << ", %p2; rem.s32 %w3, " << s0 << ", %w2; selp.u32 %w3, 0, %w3, %p1; selp.u32 " << dst << ", " << s0 << ", %w3, %p0;\n";
                        break;
                    }
                    case ON_REMU32: {
                        std::string s0 = arg(0), s1 = arg(1);
                        if (ob.ir[nd.a[0]].op == ON_CONST_U32) { body_ss << "  mov.u32 %w0, " << s0 << ";\n"; s0 = "%w0"; }
                        if (ob.ir[nd.a[1]].op == ON_CONST_U32) { body_ss << "  mov.u32 %w1, " << s1 << ";\n"; s1 = "%w1"; }
                        body_ss << "  setp.eq.u32 %p0, " << s1 << ", 0; selp.u32 %w2, 1, " << s1 << ", %p0; rem.u32 %w3, " << s0 << ", %w2; selp.u32 " << dst << ", " << s0 << ", %w3, %p0;\n";
                        break;
                    }
                    case ON_ICMP32: {
                        static const char* cmps32[6] = {"eq.u32","ne.u32","lt.s32","ge.s32","lt.u32","ge.u32"};
                        std::string s0 = arg(0);
                        if (ob.ir[nd.a[0]].op == ON_CONST_U32 && ob.ir[nd.a[1]].op == ON_CONST_U32) {
                            body_ss << "  mov.u32 %w0, " << s0 << ";\n"; s0 = "%w0";
                        }
                        body_ss << "  setp." << cmps32[nd.imm_u32] << " " << dst << ", " << s0 << ", " << arg(1) << ";\n";
                        break;
                    }
                    case ON_FCVT_S_W32: {
                        std::string s0 = arg(0);
                        if (ob.ir[nd.a[0]].op == ON_CONST_U32) { body_ss << "  mov.u32 %w0, " << s0 << ";\n"; s0 = "%w0"; }
                        body_ss << "  cvt." << rm << ".f32.s32 " << dst << ", " << s0 << ";\n";
                        break;
                    }
                    case ON_FCVT_S_WU32: {
                        std::string s0 = arg(0);
                        if (ob.ir[nd.a[0]].op == ON_CONST_U32) { body_ss << "  mov.u32 %w0, " << s0 << ";\n"; s0 = "%w0"; }
                        body_ss << "  cvt." << rm << ".f32.u32 " << dst << ", " << s0 << ";\n";
                        break;
                    }
                    case ON_FCVT_W_S32: {
                        std::string s0 = arg(0);
                        if (ob.ir[nd.a[0]].op == ON_CONST_F32) { body_ss << "  mov.f32 %fs0, " << s0 << ";\n"; s0 = "%fs0"; }
                        body_ss << "  testp.notanumber.f32 %p0, " << s0 << "; cvt." << irm << ".s32.f32 %w1, " << s0 << "; selp.u32 " << dst << ", 2147483647, %w1, %p0;\n";
                        break;
                    }
                    case ON_FCVT_WU_S32: {
                        std::string s0 = arg(0);
                        if (ob.ir[nd.a[0]].op == ON_CONST_F32) { body_ss << "  mov.f32 %fs0, " << s0 << ";\n"; s0 = "%fs0"; }
                        body_ss << "  testp.notanumber.f32 %p0, " << s0 << "; cvt." << irm << ".u32.f32 %w1, " << s0 << "; selp.u32 " << dst << ", 4294967295, %w1, %p0;\n";
                        break;
                    }
                    case ON_FMV_X_W32: {
                        std::string s0 = arg(0);
                        if (ob.ir[nd.a[0]].op == ON_CONST_F32) { body_ss << "  mov.f32 %fs0, " << s0 << ";\n"; s0 = "%fs0"; }
                        body_ss << "  mov.b32 " << dst << ", " << s0 << ";\n";
                        break;
                    }
                    case ON_FMV_W_X32: {
                        std::string s0 = arg(0);
                        if (ob.ir[nd.a[0]].op == ON_CONST_U32) { body_ss << "  mov.u32 %w0, " << s0 << ";\n"; s0 = "%w0"; }
                        body_ss << "  mov.b32 " << dst << ", " << s0 << ";\n";
                        break;
                    }
                    case ON_LOAD_INT32: {
                        uint32_t sz = 1u << (nd.imm_u32 & 3u);
                        std::string addr = get_mem_addr(nd, sz, false);
                        static const char* lops[7] = {"s8","s16","s32","u64","u8","u16","u32"};
                        body_ss << "  ld.global." << lops[nd.imm_u32] << " " << dst << ", " << addr << ";\n";
                        break;
                    }
                    case ON_STORE_INT32: {
                        uint32_t sz = 1u << (nd.imm_u32 & 3u);
                        std::string addr = get_mem_addr(nd, sz, true);
                        static const char* sops[3] = {"u8","u16","u32"};
                        if (ob.ir[nd.a[1]].op == ON_CONST_U32)
                            body_ss << "  mov.u32 %w0, " << arg(1) << "; st.global." << sops[nd.imm_u32] << " " << addr << ", %w0;\n";
                        else
                            body_ss << "  st.global." << sops[nd.imm_u32] << " " << addr << ", " << arg(1) << ";\n";
                        break;
                    }
                    case ON_ADD_ICNT32: body_ss << "  add.u32 " << dst << ", " << arg(0) << ", " << arg(1) << ";\n"; break;
                    case ON_ICMP: {
                        static const char* cmps[6] = {"eq.u64","ne.u64","lt.s64","ge.s64","lt.u64","ge.u64"};
                        body_ss << "  setp." << cmps[nd.imm_u32] << " " << dst << ", " << arg(0) << ", " << arg(1) << ";\n";
                        break;
                    }
                    case ON_FCMP: {
                        static const char* fcmps[3] = {"eq.f32","lt.f32","le.f32"};
                        body_ss << "  setp." << fcmps[nd.imm_u32] << " " << dst << ", " << arg(0) << ", " << arg(1) << ";\n";
                        break;
                    }
                    case ON_PRED_NOT: body_ss << "  not.pred " << dst << ", " << arg(0) << ";\n"; break;
                    case ON_PRED_AND: body_ss << "  and.pred " << dst << ", " << arg(0) << ", " << arg(1) << ";\n"; break;
                    case ON_PRED_OR:  body_ss << "  or.pred  " << dst << ", " << arg(0) << ", " << arg(1) << ";\n"; break;
                    case ON_SELP_U64: body_ss << "  selp.u64 " << dst << ", " << arg(1) << ", " << arg(2) << ", " << arg(0) << ";\n"; break;
                    case ON_SELP_F32: body_ss << "  selp.f32 " << dst << ", " << arg(1) << ", " << arg(2) << ", " << arg(0) << ";\n"; break;
                    case ON_SELP_U32: body_ss << "  selp.u32 " << dst << ", " << arg(1) << ", " << arg(2) << ", " << arg(0) << ";\n"; break;
                    case ON_FADD:     body_ss << "  add." << rm << ".f32 " << dst << ", " << arg(0) << ", " << arg(1) << ";\n"; break;
                    case ON_FSUB:     body_ss << "  sub." << rm << ".f32 " << dst << ", " << arg(0) << ", " << arg(1) << ";\n"; break;
                    case ON_FMUL:     body_ss << "  mul." << rm << ".f32 " << dst << ", " << arg(0) << ", " << arg(1) << ";\n"; break;
                    case ON_FDIV:     body_ss << "  div." << rm << ".f32 " << dst << ", " << arg(0) << ", " << arg(1) << ";\n"; break;
                    case ON_FSQRT:    body_ss << "  sqrt." << rm << ".f32 " << dst << ", " << arg(0) << ";\n"; break;
                    case ON_FMA:      body_ss << "  fma." << rm << ".f32 " << dst << ", " << arg(0) << ", " << arg(1) << ", " << arg(2) << ";\n"; break;
                    case ON_FMSUB:    body_ss << "  neg.f32 %fs2, " << arg(2) << "; fma." << rm << ".f32 " << dst << ", " << arg(0) << ", " << arg(1) << ", %fs2;\n"; break;
                    case ON_FNMSUB:   body_ss << "  neg.f32 %fs0, " << arg(0) << "; fma." << rm << ".f32 " << dst << ", %fs0, " << arg(1) << ", " << arg(2) << ";\n"; break;
                    case ON_FNMADD:   body_ss << "  neg.f32 %fs0, " << arg(0) << "; neg.f32 %fs2, " << arg(2) << "; fma." << rm << ".f32 " << dst << ", %fs0, " << arg(1) << ", %fs2;\n"; break;
                    case ON_FNEG:     body_ss << "  neg.f32 " << dst << ", " << arg(0) << ";\n"; break;
                    case ON_FABS:     body_ss << "  abs.f32 " << dst << ", " << arg(0) << ";\n"; break;
                    case ON_FSGNJ:    body_ss << "  mov.b32 %w0, " << arg(0) << "; mov.b32 %w1, " << arg(1) << "; and.b32 %w0, %w0, 2147483647; and.b32 %w1, %w1, 2147483648; or.b32 %w0, %w0, %w1; mov.b32 " << dst << ", %w0;\n"; break;
                    case ON_FSGNJN:   body_ss << "  mov.b32 %w0, " << arg(0) << "; mov.b32 %w1, " << arg(1) << "; and.b32 %w0, %w0, 2147483647; not.b32 %w1, %w1; and.b32 %w1, %w1, 2147483648; or.b32 %w0, %w0, %w1; mov.b32 " << dst << ", %w0;\n"; break;
                    case ON_FSGNJX:   body_ss << "  mov.b32 %w0, " << arg(0) << "; mov.b32 %w1, " << arg(1) << "; and.b32 %w1, %w1, 2147483648; xor.b32 %w0, %w0, %w1; mov.b32 " << dst << ", %w0;\n"; break;
                    case ON_FCVT_S_W:  body_ss << "  cvt.u32.u64 %w0, " << arg(0) << "; cvt." << rm << ".f32.s32 " << dst << ", %w0;\n"; break;
                    case ON_FCVT_S_WU: body_ss << "  cvt.u32.u64 %w0, " << arg(0) << "; cvt." << rm << ".f32.u32 " << dst << ", %w0;\n"; break;
                    case ON_FCVT_S_L:  body_ss << "  cvt." << rm << ".f32.s64 " << dst << ", " << arg(0) << ";\n"; break;
                    case ON_FCVT_S_LU: body_ss << "  cvt." << rm << ".f32.u64 " << dst << ", " << arg(0) << ";\n"; break;
                    case ON_FCVT_W_S:  body_ss << "  testp.notanumber.f32 %p0, " << arg(0) << "; cvt." << irm << ".s32.f32 %w1, " << arg(0) << "; selp.u32 %w1, 2147483647, %w1, %p0; cvt.s64.s32 " << dst << ", %w1;\n"; break;
                    case ON_FCVT_WU_S: body_ss << "  testp.notanumber.f32 %p0, " << arg(0) << "; cvt." << irm << ".u32.f32 %w1, " << arg(0) << "; selp.u32 %w1, 4294967295, %w1, %p0; cvt.s64.s32 " << dst << ", %w1;\n"; break;
                    case ON_FCVT_L_S:  body_ss << "  testp.notanumber.f32 %p0, " << arg(0) << "; cvt." << irm << ".s64.f32 %t0, " << arg(0) << "; selp.u64 " << dst << ", 9223372036854775807, %t0, %p0;\n"; break;
                    case ON_FCVT_LU_S: body_ss << "  testp.notanumber.f32 %p0, " << arg(0) << "; cvt." << irm << ".u64.f32 %t0, " << arg(0) << "; selp.u64 " << dst << ", 18446744073709551615, %t0, %p0;\n"; break;
                    case ON_FMV_X_W:   body_ss << "  mov.b32 %w0, " << arg(0) << "; cvt.s64.s32 " << dst << ", %w0;\n"; break;
                    case ON_FMV_W_X:   body_ss << "  cvt.u32.u64 %w0, " << arg(0) << "; mov.b32 " << dst << ", %w0;\n"; break;
                    case ON_LOAD_INT: {
                        uint32_t sz = 1u << (nd.imm_u32 & 3u);
                        std::string addr = get_mem_addr(nd, sz, false);
                        static const char* lops[7] = {"s8","s16","s32","u64","u8","u16","u32"};
                        body_ss << "  ld.global." << lops[nd.imm_u32] << " " << dst << ", " << addr << ";\n";
                        break;
                    }
                    case ON_LOAD_F32: {
                        std::string addr = get_mem_addr(nd, 4, false);
                        body_ss << "  ld.global.f32 " << dst << ", " << addr << ";\n";
                        break;
                    }
                    case ON_PRED_LOAD_INT:
                    case ON_PRED_LOAD_INT32:
                    case ON_PRED_LOAD_F32: { // Ultra-lean coalesced non-faulting predicated RAM load in OooBlock!
                        const bool is_fp = (nd.op == ON_PRED_LOAD_F32);
                        const bool is_u32 = (nd.op == ON_PRED_LOAD_INT32);
                        const uint32_t f3_ld = is_fp ? 2u : nd.imm_u32;
                        const uint32_t sz = is_fp ? 4u : (1u << (f3_ld & 3u));
                        auto pgit = pmgrps.find({nd.a[0], nd.a[1]});
                        if (pgit != pmgrps.end() && !pgit->second.hp_reg.empty()) {
                            auto& g = pgit->second;
                            if (!g.emitted) {
                                std::string lmiss = nlbl("L_pldm");
                                std::string ldone = nlbl("L_pldd");
                                uint32_t gspan = (uint32_t)(g.max_end - g.min_off);
                                apex::subwarp::emit_pred_ram_translate_ptx(
                                    body_ss, cold_mem_ss, arg(0), g.min_off, gspan, g.max_align,
                                    g.hp_reg, arg(1), true, true, "g" + std::to_string(uid++), lmiss);
                                body_ss << ldone << ":\n";
                                cold_mem_ss << lmiss << ":\n";
                                if (g.max_align > 1u) {
                                    cold_mem_ss << "  cvt.u32.u64 %w0, %va; and.b32 %w1, %w0, " << (g.max_align - 1u) << "; setp.ne.u32 %p0, %w1, 0; @%p0 bra " << bail_lbl << ";\n";
                                }
                                if (gspan > g.max_align) {
                                    cold_mem_ss << "  cvt.u32.u64 %w0, %va; and.b32 %w1, %w0, 4095; setp.gt.u32 %p0, %w1, " << (4096u - gspan) << "; @%p0 bra " << bail_lbl << ";\n";
                                }
                                if (use_inline_brx_walk) {
                                    uint32_t wid = next_wret_id++;
                                    cold_mem_ss << "  mov.u32 %w_acc, 1; mov.u32 %w_ret, " << wid << "; bra L_tlb_walk;\n"
                                                << "L_wret_" << wid << ":\n"
                                                << "  setp.eq.u64 %p0, %w_tag, 2048; @%p0 bra " << bail_lbl << ";\n"
                                                << "  mov.u64 %l0_rtag, %vpg; mov.u64 %l0_rdelta, %w_delta;\n"
                                                << "  add.u64 " << g.hp_reg << ", %va, %w_delta; bra " << ldone << ";\n";
                                } else {
                                    cold_mem_ss << "  mov.u32 %w_rjt, 1; bra L_zb_fill_r;\n";
                                }
                                g.emitted = true;
                            }
                            int64_t d_off = nd.imm_i64 - g.min_off;
                            std::string addr = (d_off == 0) ? ("[" + g.hp_reg + "]") : ("[" + g.hp_reg + " + " + std::to_string(d_off) + "]");
                            apex::subwarp::emit_pred_ram_load_from_ptr_ptx(
                                body_ss, addr, f3_ld, is_fp, fp32_native, is_u32, true, dst, arg(1));
                            break;
                        }
                        std::string base_e = arg(0);
                        int64_t imm_ld = nd.imm_i64;
                        if (ob.ir[nd.a[0]].op == ON_CONST_U64) {
                            body_ss << "  mov.u64 %t3, " << (ob.ir[nd.a[0]].imm_u64 + (uint64_t)imm_ld) << ";\n";
                            base_e = "%t3"; imm_ld = 0;
                        }
                        std::string lmiss = nlbl("L_pldm");
                        std::string ldone = nlbl("L_pldd");
                        apex::subwarp::emit_pred_ram_load_ptx(
                            body_ss, cold_mem_ss, base_e, imm_ld, f3_ld, is_fp, fp32_native, is_u32, true,
                            dst, arg(1), true, true, "s" + std::to_string(uid++), lmiss);
                        body_ss << ldone << ":\n";
                        cold_mem_ss << lmiss << ":\n";
                        if (sz > 1u) {
                            cold_mem_ss << "  cvt.u32.u64 %w0, %va; and.b32 %w1, %w0, " << (sz - 1u) << "; setp.ne.u32 %p0, %w1, 0; @%p0 bra " << bail_lbl << ";\n";
                        }
                        if (use_inline_brx_walk) {
                            uint32_t wid = next_wret_id++;
                            cold_mem_ss << "  mov.u32 %w_acc, 1; mov.u32 %w_ret, " << wid << "; bra L_tlb_walk;\n"
                                        << "L_wret_" << wid << ":\n"
                                        << "  setp.eq.u64 %p0, %w_tag, 2048; @%p0 bra " << bail_lbl << ";\n"
                                        << "  mov.u64 %l0_rtag, %vpg; mov.u64 %l0_rdelta, %w_delta;\n"
                                        << "  add.u64 %gptr, %va, %w_delta;\n";
                            if (is_fp) {
                                cold_mem_ss << "  ld.global.f32 " << dst << ", [%gptr]; mov.u32 %fp_dirty, 1;\n";
                            } else {
                                static const char* lops[7] = {"s8","s16","s32","u64","u8","u16","u32"};
                                cold_mem_ss << "  ld.global." << lops[f3_ld] << " " << dst << ", [%gptr];\n";
                            }
                            cold_mem_ss << "  bra " << ldone << ";\n";
                        } else {
                            cold_mem_ss << "  mov.u32 %w_rjt, 1; bra L_zb_fill_r;\n";
                        }
                        break;
                    }
                    case ON_LOAD_V2_F32: {
                        std::string addr = get_mem_addr(nd, 8, false);
                        vreg_hi[id] = alloc_r(OVT_F32, aslot_hi[id]);
                        body_ss << "  ld.global.v2.f32 {" << dst << ", " << vreg_hi[id] << "}, " << addr << ";\n";
                        break;
                    }
                    case ON_LOAD_V2_U64: {
                        std::string addr = get_mem_addr(nd, 16, false);
                        vreg_hi[id] = alloc_r(OVT_U64, aslot_hi[id]);
                        body_ss << "  ld.global.v2.u64 {" << dst << ", " << vreg_hi[id] << "}, " << addr << ";\n";
                        break;
                    }
                    case ON_STORE_INT: {
                        uint32_t sz = 1u << (nd.imm_u32 & 3u);
                        std::string addr = get_mem_addr(nd, sz, true);
                        static const char* sops[4] = {"u8","u16","u32","u64"};
                        if (ob.ir[nd.a[1]].op == ON_CONST_U64)
                            body_ss << "  mov.u64 %t0, " << arg(1) << "; st.global." << sops[nd.imm_u32] << " " << addr << ", %t0;\n";
                        else
                            body_ss << "  st.global." << sops[nd.imm_u32] << " " << addr << ", " << arg(1) << ";\n";
                        break;
                    }
                    case ON_STORE_F32: {
                        std::string addr = get_mem_addr(nd, 4, true);
                        if (ob.ir[nd.a[1]].op == ON_CONST_F32)
                            body_ss << "  mov.f32 %fs0, " << arg(1) << "; st.global.f32 " << addr << ", %fs0;\n";
                        else
                            body_ss << "  st.global.f32 " << addr << ", " << arg(1) << ";\n";
                        break;
                    }
                    case ON_STORE_F64_BOX: {
                        std::string addr = get_mem_addr(nd, 8, true);
                        body_ss << "  mov.b32 %w0, " << arg(1) << "; cvt.u64.u32 %t0, %w0; or.b64 %t0, %t0, 18446744069414584320; st.global.u64 " << addr << ", %t0;\n";
                        break;
                    }
                    default: break;
                }

                for (int k = 0; k < nd.nargs; ++k) {
                    int32_t a_id = nd.a[k];
                    if (a_id >= 0 && last_use[a_id] == pos && aslot[a_id] >= 0) {
                        rel_r(ob.ir[a_id].vt, aslot[a_id]);
                        aslot[a_id] = -1;
                    }
                }
            }
            if (ooo_pf.load_id >= 0) emit_ooo_pf_now();

            // Compute JALR target BEFORE committing architectural registers (in case rd == rs1!)
            if (ob.term_kind == OooBlock::OT_JALR) {
                if (ob.term_jalr_imm == 0) body_ss << "  and.b64 %ret_pc, " << vreg[ob.term_jalr_rs1] << ", 18446744073709551614;\n";
                else body_ss << "  add.u64 %t0, " << vreg[ob.term_jalr_rs1] << ", " << (uint64_t)ob.term_jalr_imm << "; and.b64 %ret_pc, %t0, 18446744073709551614;\n";
            }

            // Commit live-out architectural GPRs & FPRs!
            // Handle any cyclic arch-to-arch moves (e.g. swap a0<->a1) safely via temp if needed!
            std::vector<std::pair<uint32_t, std::string>> g_commits, f_commits;
            for (int r = 1; r < 32; ++r)
                if (ob.final_gpr[r] >= 0 && vreg[ob.final_gpr[r]] != rname(r))
                    g_commits.push_back({(uint32_t)r, vreg[ob.final_gpr[r]]});
            for (int r = 0; r < 32; ++r)
                if (ob.final_fpr[r] >= 0 && vreg[ob.final_fpr[r]] != fname(r))
                    f_commits.push_back({(uint32_t)r, vreg[ob.final_fpr[r]]});

            // Safe commit: copy any arch-reg source that is also a destination into a temp first!
            auto emit_safe_commits = [&](std::vector<std::pair<uint32_t, std::string>>& cm, bool is_fp) {
                std::unordered_set<std::string> dsts;
                for (const auto& kv : cm) dsts.insert(is_fp ? fname(kv.first) : rname(kv.first));
                // Check if any src is in dsts -> save into temp %t2/%t3/%fs2/%fs3 or allocate vu/vf
                for (auto& kv : cm) {
                    if (dsts.count(kv.second)) {
                        int tmp_sl = -1;
                        std::string tmp = alloc_r(is_fp ? OVT_F32 : OVT_U64, tmp_sl);
                        body_ss << (is_fp ? "  mov.f32 " : "  mov.u64 ") << tmp << ", " << kv.second << ";\n";
                        kv.second = tmp;
                    }
                }
                for (const auto& kv : cm) {
                    body_ss << (is_fp ? "  mov.f32 " : "  mov.u64 ") << (is_fp ? fname(kv.first) : rname(kv.first)) << ", " << kv.second << ";\n";
                }
            };
            emit_safe_commits(g_commits, false);
            emit_safe_commits(f_commits, true);
            if (ob.has_fp_write && use_fp) body_ss << "  mov.u32 %fp_dirty, 1;\n";

            // Update exact instret (%w_insns += static + dynamic arm delta!)
            if (ob.icnt_static > 0) body_ss << "  add.u32 %w_insns, %w_insns, " << ob.icnt_static << ";\n";
            if (ob.icnt_ssa >= 0)   body_ss << "  add.u32 %w_insns, %w_insns, " << vreg[ob.icnt_ssa] << ";\n";

            // Diamond-Latch / 2-Block Tight Loop Inline Latch Helper for OoO Blocks!
            auto try_ooo_inline_latch = [&](uint64_t dst_pc) -> bool {
                uint32_t hdr_b = UINT32_MAX;
                if (loop_plan.diamond_by_hdr.count(bid)) hdr_b = bid;
                else {
                    auto sit = loop_plan.side_to_hdr.find(bid);
                    if (sit != loop_plan.side_to_hdr.end()) hdr_b = sit->second;
                }
                if (hdr_b == UINT32_MAX) return false;
                const auto& dp = loop_plan.diamond_by_hdr.at(hdr_b);
                if (dst_pc != dp.latch_start) return false;
                auto fit = reg.pc_to_bid.find(dp.latch_end);
                bool fall_in = (fit != reg.pc_to_bid.end() && oplan.bid_to_tmpl[fit->second] < 0);
                std::string fall_lbl = fall_in ? blbl(fit->second) : "L_dispatch";
                bool fall_sp = fall_in && ((dp.hdr_start & ~0xFFFULL) == (dp.latch_end & ~0xFFFULL));
                std::string hfast = "L_dl_fast_" + std::to_string(canon_emit_id[hdr_b]);
                return apex::loop_opt::emit_diamond_inline_latch(
                    body_ss, cold_mem_ss, dp, ob.start_pc, 0u, hfast, fall_lbl, fall_in, fall_sp, loop_env, uid);
            };

            // Emit terminator!
            if (ob.term_kind == OooBlock::OT_FALL) {
                if (!try_ooo_inline_latch(ob.term_fall)) {
                    emit_static_jump(body_ss, ob.start_pc, ob.has_back_loop, false, ob.term_fall,
                                     (int64_t)(ob.term_fall - ob.start_pc), 0, false, true, next_emit_bid);
                }
            } else if (ob.term_kind == OooBlock::OT_JMP) {
                // Direct JAL call inside SSA OoO block -> push 16-entry Virtual-PC RAS!
                if (cfg.use_ras && (ob.term_jalr_rd == 1 || ob.term_jalr_rd == 5)) {
                    auto rit = reg.pc_to_bid.find(ob.term_jalr_ret_pc);
                    if (rit != reg.pc_to_bid.end() && oplan.bid_to_jt_idx[rit->second] >= 0 && oplan.bid_to_tmpl[rit->second] < 0) {
                        uint32_t rjt = (uint32_t)oplan.bid_to_jt_idx[rit->second] + 1u;
                        bool same_pg_ret = ((ob.start_pc & ~0xFFFULL) == (ob.term_jalr_ret_pc & ~0xFFFULL));
                        if (same_pg_ret) {
                            body_ss << "  setp.ne.and.u32 %p1, %ras_slot0, 0, %p_pred;\n"
                                    << "  @%p1 shl.b64 %t0, %ras_pc0, 16; @%p1 cvt.u64.u32 %t1, %ras_slot0; @%p1 or.b64 %t0, %t0, %t1;\n"
                                    << "  @%p1 shl.b32 %soff, %ras_sp, 3; @%p1 add.u32 %soff, %soff, %spred;\n"
                                    << "  @%p1 st.shared.u64 [%soff + " << PRED_RAS_OFF << "], %t0;\n"
                                    << "  @%p1 add.u32 %ras_sp, %ras_sp, 1; @%p1 and.b32 %ras_sp, %ras_sp, 15;\n"
                                    << "  @%p1 add.u32 %ras_cnt, %ras_cnt, 1; @%p1 min.u32 %ras_cnt, %ras_cnt, 16;\n"
                                    << "  mov.u64 %ras_pc0, " << rname(ob.term_jalr_rd) << "; mov.u32 %ras_slot0, " << rjt << ";\n";
                        } else {
                            body_ss << "  setp.ne.and.u32 %p1, %ras_slot0, 0, %p_pred; and.pred %p1, %p1, %p_bare;\n"
                                    << "  @%p1 shl.b64 %t0, %ras_pc0, 16; @%p1 cvt.u64.u32 %t1, %ras_slot0; @%p1 or.b64 %t0, %t0, %t1;\n"
                                    << "  @%p1 shl.b32 %soff, %ras_sp, 3; @%p1 add.u32 %soff, %soff, %spred;\n"
                                    << "  @%p1 st.shared.u64 [%soff + " << PRED_RAS_OFF << "], %t0;\n"
                                    << "  @%p1 add.u32 %ras_sp, %ras_sp, 1; @%p1 and.b32 %ras_sp, %ras_sp, 15;\n"
                                    << "  @%p1 add.u32 %ras_cnt, %ras_cnt, 1; @%p1 min.u32 %ras_cnt, %ras_cnt, 16;\n"
                                    << "  @%p_bare mov.u64 %ras_pc0, " << rname(ob.term_jalr_rd) << "; @%p_bare mov.u32 %ras_slot0, " << rjt << ";\n";
                        }
                    }
                }
                if (!try_ooo_inline_latch(ob.term_tgt)) {
                    bool is_bk = (ob.term_tgt <= ob.start_pc);
                    emit_static_jump(body_ss, ob.start_pc, ob.has_back_loop, false, ob.term_tgt,
                                     (int64_t)(ob.term_tgt - ob.start_pc), 0, is_bk, true, next_emit_bid);
                }
            } else if (ob.term_kind == OooBlock::OT_BR) {
                bool is_bk = (ob.term_tgt <= ob.start_pc);
                const char* taken_guard = ob.term_inv ? "@!%p0" : "@%p0";
                const char* nt_guard    = ob.term_inv ? "@%p0"  : "@!%p0";
                std::string p_reg = vreg[ob.term_pred];
                if (p_reg != "%p0") body_ss << "  mov.pred %p0, " << p_reg << ";\n";
                // Diamond-Latch inline on Header's direct-to-Latch branch arm!
                bool hdr_is_dl = (loop_plan.diamond_by_hdr.count(bid) > 0);
                if (hdr_is_dl && ob.term_tgt == loop_plan.diamond_by_hdr.at(bid).latch_start) {
                    std::string lside = nlbl("L_dl_side");
                    body_ss << "  " << nt_guard << " bra " << lside << ";\n";
                    try_ooo_inline_latch(ob.term_tgt);
                    body_ss << lside << ":\n";
                    emit_static_jump(body_ss, ob.start_pc, false, false, ob.term_fall,
                                     (int64_t)(ob.term_fall - ob.start_pc), 0, false, true, next_emit_bid);
                } else if (hdr_is_dl && ob.term_fall == loop_plan.diamond_by_hdr.at(bid).latch_start) {
                    std::string lside = nlbl("L_dl_side");
                    body_ss << "  " << taken_guard << " bra " << lside << ";\n";
                    try_ooo_inline_latch(ob.term_fall);
                    body_ss << lside << ":\n";
                    emit_static_jump(body_ss, ob.start_pc, ob.has_back_loop, false, ob.term_tgt,
                                     (int64_t)(ob.term_tgt - ob.start_pc), 0, is_bk, true, next_emit_bid);
                } else {
                    auto tit = reg.pc_to_bid.find(ob.term_tgt);
                    bool fast_fwd = (!is_bk && tit != reg.pc_to_bid.end() &&
                                     oplan.bid_to_tmpl[tit->second] < 0 && !oplan.bid_omitted[tit->second] &&
                                     ((ob.start_pc & ~0xFFFULL) == (ob.term_tgt & ~0xFFFULL)));
                    if (fast_fwd) {
                        body_ss << "  " << taken_guard << " add.u64 %pc, %pc, " << (uint64_t)(ob.term_tgt - ob.start_pc) << ";\n"
                                << "  " << taken_guard << " bra " << blbl(tit->second) << ";\n";
                        emit_static_jump(body_ss, ob.start_pc, false, false, ob.term_fall,
                                         (int64_t)(ob.term_fall - ob.start_pc), 0, false, true, next_emit_bid);
                    } else {
                        std::string lnt = nlbl("L_obnt");
                        body_ss << "  " << nt_guard << " bra " << lnt << ";\n";
                        emit_static_jump(body_ss, ob.start_pc, ob.has_back_loop, false, ob.term_tgt,
                                         (int64_t)(ob.term_tgt - ob.start_pc), 0, is_bk, true, -1);
                        body_ss << lnt << ":\n";
                        emit_static_jump(body_ss, ob.start_pc, false, false, ob.term_fall,
                                         (int64_t)(ob.term_fall - ob.start_pc), 0, false, true, next_emit_bid);
                    }
                }
            } else { // OT_JALR ( 16-entry RAS + Hybrid Reg-PIC/BTB!)
                bool push_ras = false; uint32_t rjt = 0;
                bool same_pg_ret = ((ob.start_pc & ~0xFFFULL) == (ob.term_jalr_ret_pc & ~0xFFFULL));
                if (cfg.use_ras && (ob.term_jalr_rd == 1 || ob.term_jalr_rd == 5)) {
                    auto rit = reg.pc_to_bid.find(ob.term_jalr_ret_pc);
                    if (rit != reg.pc_to_bid.end() && oplan.bid_to_jt_idx[rit->second] >= 0 && oplan.bid_to_tmpl[rit->second] < 0) {
                        push_ras = true;
                        rjt = (uint32_t)oplan.bid_to_jt_idx[rit->second] + 1u;
                    }
                }
                body_ss << "  mov.u64 %pc, %ret_pc;\n";
                if (push_ras) {
                    body_ss << "  mov.u64 %t7, " << rname(ob.term_jalr_rd) << ";\n";
                    if (same_pg_ret) body_ss << "  mov.u32 %w_rjt, " << rjt << "; bra L_call_ras;\n";
                    else             body_ss << "  selp.u32 %w_rjt, " << rjt << ", 0, %p_bare; bra L_call_ras;\n";
                } else if (cfg.use_ras && ob.term_jalr_rd == 0 && ob.term_jalr_imm == 0 &&
                         ob.ir[ob.term_jalr_rs1].op == ON_READ_GPR &&
                         (ob.ir[ob.term_jalr_rs1].imm_u32 == 1 || ob.ir[ob.term_jalr_rs1].imm_u32 == 5))
                    body_ss << "  bra L_ras_ret;\n";
                else body_ss << "  bra L_jalr_ind;\n";
            }
            body_ss << "\n";
            continue;
        }

        // --------------------------------------------------------------------
        // STANDARD APEX IN-ORDER BLOCK EMITTER (System/Atomic/FP64/Non-OoO!)
        // (Updated to use register-resident CSRs when `reg_csrs == true`!)
        // --------------------------------------------------------------------
        const auto& groups = all_groups[bid];
        const auto& i2g    = all_i2g[bid];
        std::vector<bool> grp_emitted(groups.size(), false);
        body_ss << blbl(bid) << ":\n";
        if (bb.crosses_page_insn) body_ss << "  @!%p_bare bra " << bail_lbl << ";\n";
        // Self-Loop Burst OR Diamond-Latch Prologue for Standard In-Order Block!
        if (!enable_wt || !wt.bid_to_wt_idx.count(bid)) {
            if (loop_plan.self_loops.count(bid)) {
                auto fit = reg.pc_to_bid.find(bb.end_pc);
                bool fall_in = (fit != reg.pc_to_bid.end() && oplan.bid_to_tmpl[fit->second] < 0 && !oplan.bid_omitted[fit->second]);
                std::string fall_lbl = fall_in ? blbl(fit->second) : "L_dispatch";
                bool fall_sp = fall_in && ((bb.start_pc & ~0xFFFULL) == (bb.end_pc & ~0xFFFULL));
                std::string epi_lbl = "L_lp_epi_" + std::to_string(canon_emit_id[bid]);
                if (apex::loop_opt::emit_self_loop_burst(body_ss, cold_mem_ss, loop_plan, bid, loop_env,
                                                         epi_lbl, fall_lbl, (int64_t)(bb.end_pc - bb.start_pc),
                                                         fall_sp, uid)) {
                    body_ss << epi_lbl << ":\n";
                }
            } else if (loop_plan.diamond_by_hdr.count(bid)) {
                apex::loop_opt::emit_diamond_hdr_prologue(body_ss, loop_plan, bid,
                                                          "L_dl_fast_" + std::to_string(canon_emit_id[bid]));
            }
        }
        if (wt.has_warp_turbo) {
            auto wtit = wt.bid_to_wt_idx.find(bid);
            if (wtit != wt.bid_to_wt_idx.end()) {
                uint32_t widx = wtit->second;
                emit_wt_block_prologue(body_ss, cold_mem_ss, wt.memops[widx], widx, false, 0,
                                       next_wret_id, "L_tlb_walk", "L_wret_", cfg.use_warp_turbo2);
            }
        }

        struct StlfSlot { bool valid = false; uint32_t base = 0; int64_t off = 0; uint32_t sz = 0; uint32_t val_reg = 0; };
        StlfSlot stlf[2];
        // Intra-block Narrow 32-bit SSA & Register Promotion tracker
        apex::narrow::BlockNarrowTracker nw;
        // Pointer-chase runahead prefetch analysis for standard in-order block
        const apex::warp_dtlb::BbPrefetchHint bb_pf = enable_runahead
            ? apex::warp_dtlb::analyze_bb_pointer_chase(bb, bb.has_back_loop || (bid < is_loop_hdr.size() && is_loop_hdr[bid] != 0))
            : apex::warp_dtlb::BbPrefetchHint{};
        auto stlf_clear = [&]() { stlf[0].valid = false; stlf[1].valid = false; };
        auto stlf_kill  = [&](uint32_t r) {
            if (!r) return;
            for (int k = 0; k < 2; ++k) if (stlf[k].valid && (stlf[k].base == r || stlf[k].val_reg == r)) stlf[k].valid = false;
        };
        auto ensure_mem_ptr = [&](size_t i, uint32_t off, int64_t imm, std::string& addr_expr) {
            int gid = i2g[i];
            const auto& g = groups[gid];
            const char* breg = g.is_sp ? "%sp_host" : "%grp_host";
            if (!grp_emitted[gid]) {
                nw.flush_all(body_ss); // Precise exception state before potential fault/bail
                emit_group_translate(body_ss, off, (uint32_t)i, rname(g.rs1), g.min_off,
                                     g.max_end - g.min_off, g.max_align, g.has_write, g.is_sp, breg);
                grp_emitted[gid] = true;
            }
            int64_t d_off = imm - g.min_off;
            addr_expr = (d_off == 0) ? (std::string("[") + breg + "]") : (std::string("[") + breg + " + " + std::to_string(d_off) + "]");
        };

        bool emitted_term = false;
        for (size_t i = 0; i < bb.insns.size(); ++i) {
            uint32_t off = bb.insns[i].off, ilen = bb.insns[i].ilen, insn = bb.insns[i].insn;
            uint32_t op = insn & 0x7Fu, rd = (insn >> 7) & 31u, f3 = (insn >> 12) & 7u;
            uint32_t rs1 = (insn >> 15) & 31u, rs2 = (insn >> 20) & 31u, rs3 = (insn >> 27) & 31u, f7 = (insn >> 25) & 0x7Fu;

            switch (op) {
                case 0x37: if (rd) { stlf_kill(rd); nw.emit_lui(body_ss, rd, rv_imm_u(insn)); } break;
                case 0x17: if (rd) { stlf_kill(rd); nw.kill(rd); body_ss << "  add.u64 " << rname(rd) << ", %pc, " << (uint64_t)((int64_t)off + rv_imm_u(insn)) << ";\n"; } break;
                case 0x0F:
                    stlf_clear(); nw.flush_all(body_ss); body_ss << "  membar.gl;\n";
                    if (f3 == 1) {
                        body_ss << "  atom.global.add.u32 %w0, [%vm + " << offsetof(VmState, uop_epoch) << "], 1;\n";
                    }
                    break;
                case 0x2F: {
                    stlf_clear();
                    nw.flush_all(body_ss);
                    uint32_t sz = (f3 == 2) ? 4u : 8u, f5 = f7 >> 2;
                    emit_group_translate(body_ss, off, (uint32_t)i, rname(rs1), 0, sz, sz, (f5 != 0x02), false, "%gptr");
                    if (f5 == 0x02) {
                        body_ss << "  membar.gl;\n";
                        if (sz == 4) { body_ss << "  ld.global.u32 %w0, [%gptr]; cvt.u64.u32 %t0, %w0;\n"; if (rd) { nw.kill(rd); body_ss << "  cvt.s64.s32 " << rname(rd) << ", %w0;\n"; } }
                        else { body_ss << "  ld.global.u64 %t0, [%gptr];\n"; if (rd) { nw.kill(rd); body_ss << "  mov.u64 " << rname(rd) << ", %t0;\n"; } }
                        body_ss << "  sub.u64 %t1, %gptr, %ram; add.u64 %t1, %t1, " << PHYS_RAM_BASE << ";\n"
                                << "  st.global.u64 [%cpu + " << offsetof(CpuState, lr_addr) << "], %t1;\n"
                                << "  st.global.u64 [%cpu + " << offsetof(CpuState, lr_val)  << "], %t0;\n";
                        if (reg_csrs) body_ss << "  mov.u32 %lr_sz, " << sz << ";\n";
                        else          body_ss << "  st.global.u32 [%cpu + " << offsetof(CpuState, lr_size) << "], " << sz << ";\n";
                    } else if (f5 == 0x03) {
                        std::string lf = nlbl("L_scf"), ld = nlbl("L_scd");
                        if (reg_csrs) body_ss << "  mov.u32 %w0, %lr_sz; mov.u32 %lr_sz, 0;\n";
                        else body_ss << "  ld.global.u32 %w0, [%cpu + " << offsetof(CpuState, lr_size) << "]; st.global.u32 [%cpu + " << offsetof(CpuState, lr_size) << "], 0;\n";
                        body_ss << "  setp.ne.u32 %p0, %w0, " << sz << "; @%p0 bra " << lf << ";\n"
                                << "  sub.u64 %t1, %gptr, %ram; add.u64 %t1, %t1, " << PHYS_RAM_BASE << ";\n"
                                << "  ld.global.u64 %t2, [%cpu + " << offsetof(CpuState, lr_addr) << "]; setp.ne.u64 %p0, %t1, %t2; @%p0 bra " << lf << ";\n"
                                << "  ld.global.u64 %t0, [%cpu + " << offsetof(CpuState, lr_val) << "];\n";
                        if (sz == 4) body_ss << "  cvt.u32.u64 %w0, %t0; cvt.u32.u64 %w1, " << rname(rs2) << "; atom.global.cas.b32 %w2, [%gptr], %w0, %w1; membar.gl; setp.ne.u32 %p0, %w2, %w0; @%p0 bra " << lf << ";\n";
                        else         body_ss << "  atom.global.cas.b64 %t1, [%gptr], %t0, " << rname(rs2) << "; membar.gl; setp.ne.u64 %p0, %t1, %t0; @%p0 bra " << lf << ";\n";
                        if (rd) { nw.kill(rd); body_ss << "  mov.u64 " << rname(rd) << ", 0;\n"; }
                        body_ss << "  bra " << ld << ";\n" << lf << ":\n";
                        if (rd) body_ss << "  mov.u64 " << rname(rd) << ", 1;\n";
                        body_ss << ld << ":\n";
                    } else {
                        const char* aop = (f5==0)?"add":(f5==1)?"exch":(f5==4)?"xor":(f5==8)?"or":(f5==0xC)?"and":(f5==0x10||f5==0x18)?"min":"max";
                        const char* t32 = (f5==0||f5==0x18||f5==0x1C)?"u32":(f5==0x10||f5==0x14)?"s32":"b32";
                        const char* t64 = (f5==0||f5==0x18||f5==0x1C)?"u64":(f5==0x10||f5==0x14)?"s64":"b64";
                        body_ss << "  membar.gl;\n";
                        if (sz == 4) { body_ss << "  cvt.u32.u64 %w0, " << rname(rs2) << "; atom.global." << aop << "." << t32 << " %w1, [%gptr], %w0;\n"; if (rd) { nw.kill(rd); body_ss << "  cvt.s64.s32 " << rname(rd) << ", %w1;\n"; } }
                        else { body_ss << "  atom.global." << aop << "." << t64 << " %t0, [%gptr], " << rname(rs2) << ";\n"; if (rd) { nw.kill(rd); body_ss << "  mov.u64 " << rname(rd) << ", %t0;\n"; } }
                        body_ss << "  membar.gl;\n";
                    }
                    break;
                }
                case 0x13: {
                    int64_t imm = rv_imm_i(insn);
                    if (rd) {
                        stlf_kill(rd);
                        nw.emit_op_imm(body_ss, insn, rd, f3, rs1, imm);
                    }
                    break;
                }
                case 0x1B: {
                    int32_t imm = (int32_t)rv_imm_i(insn);
                    if (rd) {
                        stlf_kill(rd);
                        nw.emit_op_imm32(body_ss, rd, f3, rs1, rs2, f7, imm);
                    }
                    break;
                }
                case 0x33: {
                    if (rd) {
                        stlf_kill(rd);
                        nw.emit_op_rr(body_ss, rd, f3, rs1, rs2, f7);
                    }
                    break;
                }
                case 0x3B: {
                    if (rd) {
                        stlf_kill(rd);
                        nw.emit_op_rr32(body_ss, rd, f3, rs1, rs2, f7);
                    }
                    break;
                }
                case 0x03: {
                    int64_t imm = rv_imm_i(insn); int hk = -1;
                    if (cfg.use_stlf && f3 == 3 && !bb.has_back_loop)
                        for (int k = 0; k < 2; ++k) if (stlf[k].valid && stlf[k].base == rs1 && stlf[k].off == imm && stlf[k].sz == 8) { hk = k; break; }
                    if (hk >= 0 && rd) {
                        uint32_t sr = stlf[hk].val_reg; stlf_kill(rd);
                        nw.materialize(body_ss, sr);
                        nw.kill(rd);
                        if (rd != sr) body_ss << "  mov.u64 " << rname(rd) << ", " << rname(sr) << ";\n";
                    } else {
                        std::string addr; ensure_mem_ptr(i, off, imm, addr);
                        const char* lm = bb.is_spin_wait ? "ld.volatile.global." : "ld.global.";
                        if (rd) {
                            stlf_kill(rd);
                            nw.emit_load(body_ss, lm, f3, rd, addr);
                            if (bb_pf.after_insn_idx == (int)i) {
                                nw.materialize(body_ss, rd);
                                if (bb_pf.base_reg) nw.materialize(body_ss, bb_pf.base_reg);
                                apex::warp_dtlb::emit_bb_runahead_prefetch_ptx(body_ss, bb_pf, cfg.smp_coherent, true);
                            }
                        } else body_ss << "  " << lm << "u8 %w0, " << addr << ";\n";
                    }
                    break;
                }
                case 0x23: {
                    int64_t imm = rv_imm_s(insn); std::string addr; ensure_mem_ptr(i, off, imm, addr);
                    nw.emit_store(body_ss, f3, rs2, addr);
                    if (cfg.use_stlf && f3 == 3 && !bb.has_back_loop) {
                        for (int k = 0; k < 2; ++k) if (stlf[k].valid && (stlf[k].base != rs1 || (stlf[k].off < imm + 8 && imm < stlf[k].off + 8))) stlf[k].valid = false;
                        stlf[1] = stlf[0]; stlf[0] = {true, rs1, imm, 8, rs2};
                    } else stlf_clear();
                    break;
                }
                case 0x07: {
                    if (f3 != 2u && f3 != 3u) {
                        stlf_clear(); nw.flush_all(body_ss);
                        rvv::RvvJitDesc vd;
                        rvv::classify_rvv_jit(insn, vd);
                        uint32_t ruid = rvv_uid++;
                        std::string rlbl = "L_rvv_ret_" + std::to_string(ruid);
                        uint32_t ret_idx = (uint32_t)wt.memops.size() + (uint32_t)rvv_ret_labels.size();
                        if (vd.needs_warp) rvv_ret_labels.push_back(rlbl);
                        rvv::emit_rvv_insn_ptx(body_ss, cold_mem_ss, vd, ruid, off, (uint32_t)i, false,
                                               ret_idx, 0, rlbl, next_wret_id, "L_tlb_walk", "L_wret_", bail_lbl);
                        break;
                    }
                    int64_t imm = rv_imm_i(insn); std::string addr; ensure_mem_ptr(i, off, imm, addr);
                    if (fp32_native) body_ss << "  ld.global.f32 " << fname(rd) << ", " << addr << ";\n";
                    else if (f3 == 2) body_ss << "  ld.global.u32 %w0, " << addr << "; cvt.u64.u32 %t0, %w0; or.b64 " << fname(rd) << ", %t0, 18446744069414584320;\n";
                    else body_ss << "  ld.global.u64 " << fname(rd) << ", " << addr << ";\n";
                    body_ss << "  mov.u32 %fp_dirty, 1;\n";
                    break;
                }
                case 0x27: {
                    stlf_clear();
                    if (f3 != 2u && f3 != 3u) {
                        nw.flush_all(body_ss);
                        rvv::RvvJitDesc vd;
                        rvv::classify_rvv_jit(insn, vd);
                        uint32_t ruid = rvv_uid++;
                        std::string rlbl = "L_rvv_ret_" + std::to_string(ruid);
                        uint32_t ret_idx = (uint32_t)wt.memops.size() + (uint32_t)rvv_ret_labels.size();
                        if (vd.needs_warp) rvv_ret_labels.push_back(rlbl);
                        rvv::emit_rvv_insn_ptx(body_ss, cold_mem_ss, vd, ruid, off, (uint32_t)i, false,
                                               ret_idx, 0, rlbl, next_wret_id, "L_tlb_walk", "L_wret_", bail_lbl);
                        break;
                    }
                    int64_t imm = rv_imm_s(insn); std::string addr; ensure_mem_ptr(i, off, imm, addr);
                    if (fp32_native) {
                        if (f3 == 2) body_ss << "  st.global.f32 " << addr << ", " << fname(rs2) << ";\n";
                        else body_ss << "  mov.b32 %w0, " << fname(rs2) << "; cvt.u64.u32 %t0, %w0; or.b64 %t0, %t0, 18446744069414584320; st.global.u64 " << addr << ", %t0;\n";
                    } else {
                        body_ss << (f3 == 2 ? "  st.global.u32 " : "  st.global.u64 ") << addr << ", " << fname(rs2) << ";\n";
                    }
                    break;
                }
                case 0x57: {
                    stlf_clear(); nw.flush_all(body_ss);
                    rvv::RvvJitDesc vd;
                    rvv::classify_rvv_jit(insn, vd);
                    uint32_t ruid = rvv_uid++;
                    std::string rlbl = "L_rvv_ret_" + std::to_string(ruid);
                    uint32_t ret_idx = (uint32_t)wt.memops.size() + (uint32_t)rvv_ret_labels.size();
                    if (vd.needs_warp) rvv_ret_labels.push_back(rlbl);
                    rvv::emit_rvv_insn_ptx(body_ss, cold_mem_ss, vd, ruid, off, (uint32_t)i, false,
                                           ret_idx, 0, rlbl, next_wret_id, "L_tlb_walk", "L_wret_", bail_lbl);
                    if (vd.vd != 0u && (vd.kind == rvv::RvvJitKind::VSETVLI || vd.kind == rvv::RvvJitKind::VSETIVLI || vd.kind == rvv::RvvJitKind::VMV_X_S)) {
                        nw.kill(vd.vd);
                    }
                    break;
                }
                case 0x43: case 0x47: case 0x4B: case 0x4F: {
                    uint32_t fmt = (insn >> 25) & 3u; const char* rm = ptx_fp_rm(f3);
                    if (fp32_native) {
                        if (op == 0x43) body_ss << "  fma." << rm << ".f32 " << fname(rd) << ", " << fname(rs1) << ", " << fname(rs2) << ", " << fname(rs3) << ";\n";
                        else if (op == 0x47) body_ss << "  neg.f32 %fs2, " << fname(rs3) << "; fma." << rm << ".f32 " << fname(rd) << ", " << fname(rs1) << ", " << fname(rs2) << ", %fs2;\n";
                        else if (op == 0x4B) body_ss << "  neg.f32 %fs0, " << fname(rs1) << "; fma." << rm << ".f32 " << fname(rd) << ", %fs0, " << fname(rs2) << ", " << fname(rs3) << ";\n";
                        else body_ss << "  neg.f32 %fs0, " << fname(rs1) << "; neg.f32 %fs2, " << fname(rs3) << "; fma." << rm << ".f32 " << fname(rd) << ", %fs0, " << fname(rs2) << ", %fs2;\n";
                    } else if (fmt == 0) {
                        body_ss << "  cvt.u32.u64 %w0, " << fname(rs1) << "; mov.b32 %fs0, %w0; cvt.u32.u64 %w1, " << fname(rs2) << "; mov.b32 %fs1, %w1; cvt.u32.u64 %w2, " << fname(rs3) << "; mov.b32 %fs2, %w2;\n";
                        if (op == 0x47) body_ss << "  neg.f32 %fs2, %fs2;\n"; else if (op == 0x4B) body_ss << "  neg.f32 %fs0, %fs0;\n"; else if (op == 0x4F) body_ss << "  neg.f32 %fs0, %fs0; neg.f32 %fs2, %fs2;\n";
                        body_ss << "  fma." << rm << ".f32 %fs0, %fs0, %fs1, %fs2; mov.b32 %w0, %fs0; cvt.u64.u32 %t0, %w0; or.b64 " << fname(rd) << ", %t0, 18446744069414584320;\n";
                    } else {
                        body_ss << "  mov.b64 %fd0, " << fname(rs1) << "; mov.b64 %fd1, " << fname(rs2) << "; mov.b64 %fd2, " << fname(rs3) << ";\n";
                        if (op == 0x47) body_ss << "  neg.f64 %fd2, %fd2;\n"; else if (op == 0x4B) body_ss << "  neg.f64 %fd0, %fd0;\n"; else if (op == 0x4F) body_ss << "  neg.f64 %fd0, %fd0; neg.f64 %fd2, %fd2;\n";
                        body_ss << "  fma." << rm << ".f64 %fd0, %fd0, %fd1, %fd2; mov.b64 " << fname(rd) << ", %fd0;\n";
                    }
                    body_ss << "  mov.u32 %fp_dirty, 1;\n"; break;
                }
                case 0x53: {
                    const char* rm = ptx_fp_rm(f3); const char* irm = ptx_f2i_rm(f3);
                    if (fp32_native) {
                        if (f7 == 0x00) body_ss << "  add." << rm << ".f32 " << fname(rd) << ", " << fname(rs1) << ", " << fname(rs2) << ";\n";
                        else if (f7 == 0x04) body_ss << "  sub." << rm << ".f32 " << fname(rd) << ", " << fname(rs1) << ", " << fname(rs2) << ";\n";
                        else if (f7 == 0x08) body_ss << "  mul." << rm << ".f32 " << fname(rd) << ", " << fname(rs1) << ", " << fname(rs2) << ";\n";
                        else if (f7 == 0x0C) body_ss << "  div." << rm << ".f32 " << fname(rd) << ", " << fname(rs1) << ", " << fname(rs2) << ";\n";
                        else if (f7 == 0x2C) body_ss << "  sqrt." << rm << ".f32 " << fname(rd) << ", " << fname(rs1) << ";\n";
                        else if (f7 == 0x10) {
                            if (f3 == 0 && rs1 == rs2) body_ss << "  mov.f32 " << fname(rd) << ", " << fname(rs1) << ";\n";
                            else if (f3 == 1 && rs1 == rs2) body_ss << "  neg.f32 " << fname(rd) << ", " << fname(rs1) << ";\n";
                            else if (f3 == 2 && rs1 == rs2) body_ss << "  abs.f32 " << fname(rd) << ", " << fname(rs1) << ";\n";
                            else {
                                body_ss << "  mov.b32 %w0, " << fname(rs1) << "; mov.b32 %w1, " << fname(rs2) << ";\n";
                                if (f3 == 0) body_ss << "  and.b32 %w0, %w0, 2147483647; and.b32 %w1, %w1, 2147483648; or.b32 %w0, %w0, %w1;\n";
                                else if (f3 == 1) body_ss << "  and.b32 %w0, %w0, 2147483647; not.b32 %w1, %w1; and.b32 %w1, %w1, 2147483648; or.b32 %w0, %w0, %w1;\n";
                                else body_ss << "  and.b32 %w1, %w1, 2147483648; xor.b32 %w0, %w0, %w1;\n";
                                body_ss << "  mov.b32 " << fname(rd) << ", %w0;\n";
                            }
                        } else if (f7 == 0x14) {
                            body_ss << "  " << (f3 == 0 ? "min" : "max") << ".NaN.f32 %fs2, " << fname(rs1) << ", " << fname(rs2) << ";\n"
                                    << "  testp.notanumber.f32 %p0, " << fname(rs1) << "; testp.notanumber.f32 %p1, " << fname(rs2) << ";\n"
                                    << "  selp.f32 %fs2, " << fname(rs2) << ", %fs2, %p0; selp.f32 %fs2, " << fname(rs1) << ", %fs2, %p1;\n"
                                    << "  and.pred %p2, %p0, %p1; mov.b32 %w0, %fs2; selp.u32 %w0, 2143289344, %w0, %p2; mov.b32 " << fname(rd) << ", %w0;\n";
                        } else if (f7 == 0x50 && rd) {
                            stlf_kill(rd);
                            int d_sl = nw.alloc_slot(body_ss, rd);
                            body_ss << "  setp." << ((f3==2)?"eq":((f3==1)?"lt":"le")) << ".f32 %p0, " << fname(rs1) << ", " << fname(rs2) << "; selp.u32 " << apex::narrow::BlockNarrowTracker::nw_name(d_sl) << ", 1, 0, %p0;\n";
                            nw.commit_slot(rd, d_sl, apex::narrow::NK_BOTH32);
                        } else if (f7 == 0x60 && rd) {
                            stlf_kill(rd); body_ss << "  testp.notanumber.f32 %p0, " << fname(rs1) << ";\n";
                            if (rs2 == 0) { int d_sl = nw.alloc_slot(body_ss, rd); body_ss << "  cvt." << irm << ".s32.f32 %w1, " << fname(rs1) << "; selp.u32 " << apex::narrow::BlockNarrowTracker::nw_name(d_sl) << ", 2147483647, %w1, %p0;\n"; nw.commit_slot(rd, d_sl, apex::narrow::NK_SEXT32); }
                            else if (rs2 == 1) { int d_sl = nw.alloc_slot(body_ss, rd); body_ss << "  cvt." << irm << ".u32.f32 %w1, " << fname(rs1) << "; selp.u32 " << apex::narrow::BlockNarrowTracker::nw_name(d_sl) << ", 4294967295, %w1, %p0;\n"; nw.commit_slot(rd, d_sl, apex::narrow::NK_SEXT32); }
                            else if (rs2 == 2) { nw.kill(rd); body_ss << "  cvt." << irm << ".s64.f32 %t0, " << fname(rs1) << "; selp.u64 " << rname(rd) << ", 9223372036854775807, %t0, %p0;\n"; }
                            else { nw.kill(rd); body_ss << "  cvt." << irm << ".u64.f32 %t0, " << fname(rs1) << "; selp.u64 " << rname(rd) << ", 18446744073709551615, %t0, %p0;\n"; }
                        } else if (f7 == 0x68) {
                            if (rs2 == 0) { std::string s1 = nw.get_src32_reg(body_ss, rs1, "%w0"); body_ss << "  cvt." << rm << ".f32.s32 " << fname(rd) << ", " << s1 << ";\n"; }
                            else if (rs2 == 1) { std::string s1 = nw.get_src32_reg(body_ss, rs1, "%w0"); body_ss << "  cvt." << rm << ".f32.u32 " << fname(rd) << ", " << s1 << ";\n"; }
                            else if (rs2 == 2) { nw.materialize(body_ss, rs1); body_ss << "  cvt." << rm << ".f32.s64 " << fname(rd) << ", " << rname(rs1) << ";\n"; }
                            else { nw.materialize(body_ss, rs1); body_ss << "  cvt." << rm << ".f32.u64 " << fname(rd) << ", " << rname(rs1) << ";\n"; }
                        } else if (f7 == 0x70 && rd) { stlf_kill(rd); int d_sl = nw.alloc_slot(body_ss, rd); body_ss << "  mov.b32 " << apex::narrow::BlockNarrowTracker::nw_name(d_sl) << ", " << fname(rs1) << ";\n"; nw.commit_slot(rd, d_sl, apex::narrow::NK_SEXT32); }
                        else if (f7 == 0x78) { std::string s1 = nw.get_src32_reg(body_ss, rs1, "%w0"); body_ss << "  mov.b32 " << fname(rd) << ", " << s1 << ";\n"; }
                    } else {
                        if (f7 == 0x00 || f7 == 0x04 || f7 == 0x08 || f7 == 0x0C || f7 == 0x2C) {
                            body_ss << "  cvt.u32.u64 %w0, " << fname(rs1) << "; mov.b32 %fs0, %w0;\n";
                            if (f7 != 0x2C) body_ss << "  cvt.u32.u64 %w1, " << fname(rs2) << "; mov.b32 %fs1, %w1;\n";
                            if (f7 == 0x00) body_ss << "  add." << rm << ".f32 %fs0, %fs0, %fs1;\n";
                            else if (f7 == 0x04) body_ss << "  sub." << rm << ".f32 %fs0, %fs0, %fs1;\n";
                            else if (f7 == 0x08) body_ss << "  mul." << rm << ".f32 %fs0, %fs0, %fs1;\n";
                            else if (f7 == 0x0C) body_ss << "  div." << rm << ".f32 %fs0, %fs0, %fs1;\n";
                            else body_ss << "  sqrt." << rm << ".f32 %fs0, %fs0;\n";
                            body_ss << "  mov.b32 %w0, %fs0; cvt.u64.u32 %t0, %w0; or.b64 " << fname(rd) << ", %t0, 18446744069414584320;\n";
                        } else if (f7 == 0x01 || f7 == 0x05 || f7 == 0x09 || f7 == 0x0D || f7 == 0x2D) {
                            body_ss << "  mov.b64 %fd0, " << fname(rs1) << ";\n";
                            if (f7 != 0x2D) body_ss << "  mov.b64 %fd1, " << fname(rs2) << ";\n";
                            if (f7 == 0x01) body_ss << "  add." << rm << ".f64 %fd0, %fd0, %fd1;\n";
                            else if (f7 == 0x05) body_ss << "  sub." << rm << ".f64 %fd0, %fd0, %fd1;\n";
                            else if (f7 == 0x09) body_ss << "  mul." << rm << ".f64 %fd0, %fd0, %fd1;\n";
                            else if (f7 == 0x0D) body_ss << "  div." << rm << ".f64 %fd0, %fd0, %fd1;\n";
                            else body_ss << "  sqrt." << rm << ".f64 %fd0, %fd0;\n";
                            body_ss << "  mov.b64 " << fname(rd) << ", %fd0;\n";
                        } else if (f7 == 0x10) {
                            body_ss << "  cvt.u32.u64 %w0, " << fname(rs1) << "; cvt.u32.u64 %w1, " << fname(rs2) << ";\n";
                            if (f3 == 0) body_ss << "  and.b32 %w0, %w0, 2147483647; and.b32 %w1, %w1, 2147483648; or.b32 %w0, %w0, %w1;\n";
                            else if (f3 == 1) body_ss << "  and.b32 %w0, %w0, 2147483647; not.b32 %w1, %w1; and.b32 %w1, %w1, 2147483648; or.b32 %w0, %w0, %w1;\n";
                            else body_ss << "  and.b32 %w1, %w1, 2147483648; xor.b32 %w0, %w0, %w1;\n";
                            body_ss << "  cvt.u64.u32 %t0, %w0; or.b64 " << fname(rd) << ", %t0, 18446744069414584320;\n";
                        } else if (f7 == 0x11) {
                            if (f3 == 0) body_ss << "  and.b64 %t0, " << fname(rs1) << ", 9223372036854775807; and.b64 %t1, " << fname(rs2) << ", 9223372036854775808; or.b64 " << fname(rd) << ", %t0, %t1;\n";
                            else if (f3 == 1) body_ss << "  and.b64 %t0, " << fname(rs1) << ", 9223372036854775807; not.b64 %t1, " << fname(rs2) << "; and.b64 %t1, %t1, 9223372036854775808; or.b64 " << fname(rd) << ", %t0, %t1;\n";
                            else body_ss << "  and.b64 %t1, " << fname(rs2) << ", 9223372036854775808; xor.b64 " << fname(rd) << ", " << fname(rs1) << ", %t1;\n";
                        } else if (f7 == 0x14) {
                            body_ss << "  cvt.u32.u64 %w0, " << fname(rs1) << "; mov.b32 %fs0, %w0; cvt.u32.u64 %w1, " << fname(rs2) << "; mov.b32 %fs1, %w1;\n"
                                    << "  " << (f3 == 0 ? "min" : "max") << ".NaN.f32 %fs2, %fs0, %fs1; testp.notanumber.f32 %p0, %fs0; testp.notanumber.f32 %p1, %fs1;\n"
                                    << "  selp.f32 %fs2, %fs1, %fs2, %p0; selp.f32 %fs2, %fs0, %fs2, %p1; and.pred %p2, %p0, %p1; mov.b32 %w0, %fs2; selp.u32 %w0, 2143289344, %w0, %p2; cvt.u64.u32 %t0, %w0; or.b64 " << fname(rd) << ", %t0, 18446744069414584320;\n";
                        } else if (f7 == 0x15) {
                            body_ss << "  mov.b64 %fd0, " << fname(rs1) << "; mov.b64 %fd1, " << fname(rs2) << ";\n"
                                    << "  " << (f3 == 0 ? "min" : "max") << ".NaN.f64 %fd2, %fd0, %fd1; testp.notanumber.f64 %p0, %fd0; testp.notanumber.f64 %p1, %fd1;\n"
                                    << "  selp.f64 %fd2, %fd1, %fd2, %p0; selp.f64 %fd2, %fd0, %fd2, %p1; and.pred %p2, %p0, %p1; mov.b64 %t0, %fd2; selp.u64 " << fname(rd) << ", 9221120237041090560, %t0, %p2;\n";
                        } else if (f7 == 0x50 && rd) {
                            stlf_kill(rd);
                            int d_sl = nw.alloc_slot(body_ss, rd);
                            body_ss << "  cvt.u32.u64 %w0, " << fname(rs1) << "; mov.b32 %fs0, %w0; cvt.u32.u64 %w1, " << fname(rs2) << "; mov.b32 %fs1, %w1; setp." << ((f3==2)?"eq":((f3==1)?"lt":"le")) << ".f32 %p0, %fs0, %fs1; selp.u32 " << apex::narrow::BlockNarrowTracker::nw_name(d_sl) << ", 1, 0, %p0;\n";
                            nw.commit_slot(rd, d_sl, apex::narrow::NK_BOTH32);
                        } else if (f7 == 0x51 && rd) {
                            stlf_kill(rd);
                            int d_sl = nw.alloc_slot(body_ss, rd);
                            body_ss << "  mov.b64 %fd0, " << fname(rs1) << "; mov.b64 %fd1, " << fname(rs2) << "; setp." << ((f3==2)?"eq":((f3==1)?"lt":"le")) << ".f64 %p0, %fd0, %fd1; selp.u32 " << apex::narrow::BlockNarrowTracker::nw_name(d_sl) << ", 1, 0, %p0;\n";
                            nw.commit_slot(rd, d_sl, apex::narrow::NK_BOTH32);
                        } else if (f7 == 0x20) {
                            body_ss << "  mov.b64 %fd0, " << fname(rs1) << "; cvt." << rm << ".f32.f64 %fs0, %fd0; mov.b32 %w0, %fs0; cvt.u64.u32 %t0, %w0; or.b64 " << fname(rd) << ", %t0, 18446744069414584320;\n";
                        } else if (f7 == 0x21) {
                            body_ss << "  cvt.u32.u64 %w0, " << fname(rs1) << "; mov.b32 %fs0, %w0; cvt.f64.f32 %fd0, %fs0; mov.b64 " << fname(rd) << ", %fd0;\n";
                        } else if (f7 == 0x60 && rd) {
                            stlf_kill(rd); body_ss << "  cvt.u32.u64 %w0, " << fname(rs1) << "; mov.b32 %fs0, %w0; testp.notanumber.f32 %p0, %fs0;\n";
                            if (rs2 == 0) { int d_sl = nw.alloc_slot(body_ss, rd); body_ss << "  cvt." << irm << ".s32.f32 %w1, %fs0; selp.u32 " << apex::narrow::BlockNarrowTracker::nw_name(d_sl) << ", 2147483647, %w1, %p0;\n"; nw.commit_slot(rd, d_sl, apex::narrow::NK_SEXT32); }
                            else if (rs2 == 1) { int d_sl = nw.alloc_slot(body_ss, rd); body_ss << "  cvt." << irm << ".u32.f32 %w1, %fs0; selp.u32 " << apex::narrow::BlockNarrowTracker::nw_name(d_sl) << ", 4294967295, %w1, %p0;\n"; nw.commit_slot(rd, d_sl, apex::narrow::NK_SEXT32); }
                            else if (rs2 == 2) { nw.kill(rd); body_ss << "  cvt." << irm << ".s64.f32 %t0, %fs0; selp.u64 " << rname(rd) << ", 9223372036854775807, %t0, %p0;\n"; }
                            else { nw.kill(rd); body_ss << "  cvt." << irm << ".u64.f32 %t0, %fs0; selp.u64 " << rname(rd) << ", 18446744073709551615, %t0, %p0;\n"; }
                        } else if (f7 == 0x61 && rd) {
                            stlf_kill(rd); body_ss << "  mov.b64 %fd0, " << fname(rs1) << "; testp.notanumber.f64 %p0, %fd0;\n";
                            if (rs2 == 0) { int d_sl = nw.alloc_slot(body_ss, rd); body_ss << "  cvt." << irm << ".s32.f64 %w1, %fd0; selp.u32 " << apex::narrow::BlockNarrowTracker::nw_name(d_sl) << ", 2147483647, %w1, %p0;\n"; nw.commit_slot(rd, d_sl, apex::narrow::NK_SEXT32); }
                            else if (rs2 == 1) { int d_sl = nw.alloc_slot(body_ss, rd); body_ss << "  cvt." << irm << ".u32.f64 %w1, %fd0; selp.u32 " << apex::narrow::BlockNarrowTracker::nw_name(d_sl) << ", 4294967295, %w1, %p0;\n"; nw.commit_slot(rd, d_sl, apex::narrow::NK_SEXT32); }
                            else if (rs2 == 2) { nw.kill(rd); body_ss << "  cvt." << irm << ".s64.f64 %t0, %fd0; selp.u64 " << rname(rd) << ", 9223372036854775807, %t0, %p0;\n"; }
                            else { nw.kill(rd); body_ss << "  cvt." << irm << ".u64.f64 %t0, %fd0; selp.u64 " << rname(rd) << ", 18446744073709551615, %t0, %p0;\n"; }
                        } else if (f7 == 0x68) {
                            if (rs2 == 0) { std::string s1 = nw.get_src32_reg(body_ss, rs1, "%w0"); body_ss << "  cvt." << rm << ".f32.s32 %fs0, " << s1 << ";\n"; }
                            else if (rs2 == 1) { std::string s1 = nw.get_src32_reg(body_ss, rs1, "%w0"); body_ss << "  cvt." << rm << ".f32.u32 %fs0, " << s1 << ";\n"; }
                            else if (rs2 == 2) { nw.materialize(body_ss, rs1); body_ss << "  cvt." << rm << ".f32.s64 %fs0, " << rname(rs1) << ";\n"; }
                            else { nw.materialize(body_ss, rs1); body_ss << "  cvt." << rm << ".f32.u64 %fs0, " << rname(rs1) << ";\n"; }
                            body_ss << "  mov.b32 %w0, %fs0; cvt.u64.u32 %t0, %w0; or.b64 " << fname(rd) << ", %t0, 18446744069414584320;\n";
                        } else if (f7 == 0x69) {
                            if (rs2 == 0) { std::string s1 = nw.get_src32_reg(body_ss, rs1, "%w0"); body_ss << "  cvt." << rm << ".f64.s32 %fd0, " << s1 << ";\n"; }
                            else if (rs2 == 1) { std::string s1 = nw.get_src32_reg(body_ss, rs1, "%w0"); body_ss << "  cvt." << rm << ".f64.u32 %fd0, " << s1 << ";\n"; }
                            else if (rs2 == 2) { nw.materialize(body_ss, rs1); body_ss << "  cvt." << rm << ".f64.s64 %fd0, " << rname(rs1) << ";\n"; }
                            else { nw.materialize(body_ss, rs1); body_ss << "  cvt." << rm << ".f64.u64 %fd0, " << rname(rs1) << ";\n"; }
                            body_ss << "  mov.b64 " << fname(rd) << ", %fd0;\n";
                        } else if (f7 == 0x70 && rd) { stlf_kill(rd); int d_sl = nw.alloc_slot(body_ss, rd); body_ss << "  cvt.u32.u64 " << apex::narrow::BlockNarrowTracker::nw_name(d_sl) << ", " << fname(rs1) << ";\n"; nw.commit_slot(rd, d_sl, apex::narrow::NK_SEXT32); }
                        else if (f7 == 0x71 && rd) { stlf_kill(rd); nw.kill(rd); body_ss << "  mov.u64 " << rname(rd) << ", " << fname(rs1) << ";\n"; }
                        else if (f7 == 0x78) { std::string s1 = nw.get_src32_reg(body_ss, rs1, "%w0"); body_ss << "  cvt.u64.u32 %t0, " << s1 << "; or.b64 " << fname(rd) << ", %t0, 18446744069414584320;\n"; }
                        else if (f7 == 0x79) { nw.materialize(body_ss, rs1); body_ss << "  mov.u64 " << fname(rd) << ", " << rname(rs1) << ";\n"; }
                    }
                    if (f7 != 0x50 && f7 != 0x51 && f7 != 0x60 && f7 != 0x61 && f7 != 0x70 && f7 != 0x71)
                        body_ss << "  mov.u32 %fp_dirty, 1;\n";
                    break;
                }
                case 0x73: {
                    stlf_clear();
                    nw.flush_all(body_ss);
                    if (insn == 0x00000073u) {
                        std::string lbail = nlbl("L_ecb");
                        body_ss << "  setp.ne.u32 %p0, %priv, 0; @%p0 bra " << lbail << ";\n"
                                << "  ld.global.u32 %w0, [%vm + " << offsetof(VmState, linux_sbi_mode) << "];\n"
                                << "  setp.eq.u32 %p0, %w0, 0; @%p0 bra " << lbail << ";\n";
                        if (reg_csrs) {
                            body_ss << "  add.u64 %c_traps, %c_traps, 1; mov.u32 %lr_sz, 0;\n"
                                    << "  add.u64 %c_sepc, %pc, " << off << "; mov.u64 %c_scause, 8; mov.u64 %c_stval, 0;\n";
                        } else {
                            body_ss << "  ld.global.u64 %t0, [%cpu + " << offsetof(CpuState, traps) << "]; add.u64 %t0, %t0, 1; st.global.u64 [%cpu + " << offsetof(CpuState, traps) << "], %t0;\n"
                                    << "  st.global.u32 [%cpu + " << offsetof(CpuState, lr_size) << "], 0;\n"
                                    << "  add.u64 %t1, %pc, " << off << "; st.global.u64 [%cpu + " << offsetof(CpuState, sepc) << "], %t1;\n"
                                    << "  st.global.u64 [%cpu + " << offsetof(CpuState, scause) << "], 8; st.global.u64 [%cpu + " << offsetof(CpuState, stval) << "], 0;\n";
                        }
                        body_ss << "  and.b64 %t1, %sst, " << MSTATUS_SIE << "; shl.b64 %t1, %t1, 4;\n"
                                << "  and.b64 %sst, %sst, " << ~(MSTATUS_SIE | MSTATUS_SPIE | MSTATUS_SPP) << "; or.b64 %sst, %sst, %t1;\n";
                        if (!reg_csrs) body_ss << "  st.global.u64 [%cpu + " << offsetof(CpuState, sstatus) << "], %sst;\n";
                        body_ss << "  mov.u32 %priv, 1;\n";
                        if (!reg_csrs) body_ss << "  st.global.u32 [%cpu + " << offsetof(CpuState, priv) << "], 1;\n";
                        body_ss << "  and.b64 %tlb_ctx, %tlb_ctx, " << ~(3ULL << 2) << "; or.b64 %tlb_ctx, %tlb_ctx, 4;\n"
                                << "  mov.u64 %l0_rtag, 18446744073709551615; mov.u64 %l0_wtag, 18446744073709551615; mov.u64 %sp_vpg, 18446744073709551615;\n";
                        apex::emit_spred_inval_ptx(body_ss, nlbl("L_ecp"), cfg.use_ras, true, false);
                        if (reg_csrs) body_ss << "  and.b64 %pc, %c_stvec, 18446744073709551612;\n";
                        else          body_ss << "  ld.global.u64 %t2, [%cpu + " << offsetof(CpuState, stvec) << "]; and.b64 %pc, %t2, 18446744073709551612;\n";
                        body_ss << "  add.u32 %w_insns, %w_insns, " << (i + 1) << ";\n"
                                << "  setp.ge.u32 %p7, %w_insns, %rem; @%p7 bra L_exit;\n"
                                << "  bra L_dispatch;\n";
                        cold_mem_ss << lbail << ":\n  add.u64 %pc, %pc, " << off << "; add.u32 %w_insns, %w_insns, " << i << "; bra " << bail_lbl << ";\n";
                        emitted_term = true;
                    } else if (insn == 0x10200073u) {
                        std::string lbail = nlbl("L_srb");
                        body_ss << "  setp.eq.u32 %p0, %priv, 0; @%p0 bra " << lbail << ";\n"
                                << "  and.b64 %t1, %sst, " << (1ULL << 22) << "; setp.ne.u64 %p0, %t1, 0; @%p0 bra " << lbail << ";\n"
                                << "  shr.u64 %t1, %sst, 8; and.b64 %t1, %t1, 1; cvt.u32.u64 %priv, %t1;\n";
                        if (reg_csrs) body_ss << "  mov.u32 %lr_sz, 0;\n";
                        else body_ss << "  st.global.u32 [%cpu + " << offsetof(CpuState, priv) << "], %priv; st.global.u32 [%cpu + " << offsetof(CpuState, lr_size) << "], 0;\n";
                        body_ss << "  and.b64 %t2, %sst, " << MSTATUS_SPIE << "; shr.u64 %t2, %t2, 4;\n"
                                << "  and.b64 %sst, %sst, " << ~(MSTATUS_SIE | MSTATUS_SPIE | MSTATUS_SPP) << "; or.b64 %sst, %sst, %t2; or.b64 %sst, %sst, " << MSTATUS_SPIE << ";\n";
                        if (!reg_csrs) body_ss << "  st.global.u64 [%cpu + " << offsetof(CpuState, sstatus) << "], %sst;\n";
                        body_ss << "  shl.b64 %t1, %t1, 2; and.b64 %tlb_ctx, %tlb_ctx, " << ~(3ULL << 2) << "; or.b64 %tlb_ctx, %tlb_ctx, %t1;\n"
                                << "  mov.u64 %l0_rtag, 18446744073709551615; mov.u64 %l0_wtag, 18446744073709551615; mov.u64 %sp_vpg, 18446744073709551615;\n";
                        apex::emit_spred_inval_ptx(body_ss, nlbl("L_srp"), cfg.use_ras, true, false);
                        if (reg_csrs) body_ss << "  mov.u64 %pc, %c_sepc;\n";
                        else          body_ss << "  ld.global.u64 %pc, [%cpu + " << offsetof(CpuState, sepc) << "];\n";
                        body_ss << "  add.u32 %w_insns, %w_insns, " << (i + 1) << ";\n"
                                << "  setp.ge.u32 %p7, %w_insns, %rem; @%p7 bra L_exit;\n"
                                << "  bra L_dispatch;\n";
                        cold_mem_ss << lbail << ":\n  add.u64 %pc, %pc, " << off << "; add.u32 %w_insns, %w_insns, " << i << "; bra " << bail_lbl << ";\n";
                        emitted_term = true;
                    } else if (is_sfence_vma(insn)) {
                        std::string lbail = nlbl("L_sfb"), lclr = nlbl("L_sfc");
                        body_ss << "  setp.eq.u32 %p0, %priv, 0; @%p0 bra " << lbail << ";\n"
                                << "  mov.u64 %l0_rtag, 18446744073709551615; mov.u64 %l0_wtag, 18446744073709551615; mov.u64 %sp_vpg, 18446744073709551615;\n";
                        apex::emit_spred_inval_ptx(body_ss, nlbl("L_sfp"), cfg.use_ras, true, false);
                        body_ss << "  atom.global.add.u32 %w0, [%vm + " << offsetof(VmState, tlb_epoch) << "], 1; add.u32 %tep, %w0, 1;\n";
                        apex::emit_l2_tlb_inval_ptx(body_ss, nlbl("L_sfinv"));
                        if (enable_wdtlb) apex::warp_dtlb::emit_wdtlb_flush_call(body_ss, next_wdt_fret);
                        body_ss << "  mov.u32 %ci, 0;\n" << lclr << ":\n"
                                << "  add.u32 %soff, %tlb_sbase, %ci; st.shared.v2.u64 [%soff], {%inv_tag, %rz};\n"
                                << "  add.u32 %ci, %ci, 16; setp.lt.u32 %p0, %ci, %tlb_bytes; @%p0 bra " << lclr << ";\n"
                                << "  add.u64 %pc, %pc, " << (uint64_t)(off + ilen) << "; add.u32 %w_insns, %w_insns, " << (i + 1) << "; bra L_dispatch;\n";
                        cold_mem_ss << lbail << ":\n  add.u64 %pc, %pc, " << off << "; add.u32 %w_insns, %w_insns, " << i << "; bra " << bail_lbl << ";\n";
                        emitted_term = true;
                    } else {
                        uint32_t csr = (insn >> 20) & 0xFFFu;
                        bool is_imm = (f3 >= 5); uint32_t op2 = f3 & 3u;
                        bool do_w = (op2 == 1) || (rs1 != 0);
                        std::string lbail = nlbl("L_csb"), lok = nlbl("L_cso");
                        if (csr == 0xC00 || csr == 0xC01 || csr == 0xC02) {
                            if (do_w) body_ss << "  bra " << lbail << ";\n";
                            else {
                                std::string lco = nlbl("L_cnt");
                                body_ss << "  setp.ne.u32 %p0, %priv, 0; @%p0 bra " << lco << ";\n"
                                        << "  ld.global.u64 %t1, [%cpu + " << offsetof(CpuState, scounteren) << "]; and.b64 %t1, %t1, " << (1ULL << (csr - 0xC00)) << "; setp.eq.u64 %p0, %t1, 0; @%p0 bra " << lbail << ";\n"
                                        << lco << ":\n";
                                if (csr == 0xC01) {
                                    body_ss << "  mov.u64 %t0, %globaltimer; ld.global.u64 %t1, [%vm + " << offsetof(VmState, boot_globaltimer_ns) << "]; sub.u64 %t0, %t0, %t1; ld.global.u32 %w0, [%vm + " << offsetof(VmState, time_shift) << "]; shr.u64 %t0, %t0, %w0; ld.global.u64 %t1, [%vm + " << offsetof(VmState, time_warp_ticks) << "]; add.u64 %t0, %t0, %t1;\n";
                                } else {
                                    body_ss << "  ld.global.u64 %t0, [%cpu + " << offsetof(CpuState, instret) << "]; cvt.u64.u32 %t1, %w_insns; add.u64 %t0, %t0, %tot_insns; add.u64 %t0, %t0, %t1; add.u64 %t0, %t0, " << i << ";\n";
                                }
                                if (rd) { stlf_kill(rd); nw.kill(rd); body_ss << "  mov.u64 " << rname(rd) << ", %t0;\n"; }
                            }
                            cold_mem_ss << lbail << ":\n  add.u64 %pc, %pc, " << off << "; add.u32 %w_insns, %w_insns, " << i << "; bra " << bail_lbl << ";\n";
                            break;
                        }
                        if (csr == 0xC20 || csr == 0xC21 || csr == 0xC22) {
                            body_ss << "  and.b64 %t1, %sst, " << MSTATUS_VS_MASK << "; setp.eq.u64 %p0, %t1, 0; @%p0 bra " << lbail << ";\n";
                            if (csr == 0xC22)      body_ss << "  mov.u64 %t0, " << (uint64_t)RVV_VLENB << ";\n";
                            else if (csr == 0xC20) body_ss << "  ld.global.u64 %t0, [%cpu + " << offsetof(CpuState, vl) << "];\n";
                            else                   body_ss << "  ld.global.u64 %t0, [%cpu + " << offsetof(CpuState, vtype) << "];\n";
                            if (rd) { stlf_kill(rd); nw.kill(rd); body_ss << "  mov.u64 " << rname(rd) << ", %t0;\n"; }
                            cold_mem_ss << lbail << ":\n  add.u64 %pc, %pc, " << off << "; add.u32 %w_insns, %w_insns, " << i << "; bra " << bail_lbl << ";\n";
                            break;
                        }
                        body_ss << "  setp.eq.u32 %p0, %priv, 0; @%p0 bra " << lbail << ";\n";
                        if (csr == 0x100) {
                            body_ss << "  and.b64 %t0, %sst, " << (SSTATUS_WRITE_MASK | MSTATUS_UXL_64) << "; or.b64 %t0, %t0, " << MSTATUS_UXL_64 << ";\n"
                                    << "  and.b64 %t1, %t0, " << MSTATUS_FS_MASK << "; setp.eq.u64 %p0, %t1, " << MSTATUS_FS_MASK << ";\n"
                                    << "  and.b64 %t2, %t0, " << MSTATUS_VS_MASK << "; setp.eq.or.u64 %p0, %t2, " << MSTATUS_VS_MASK << ", %p0;\n"
                                    << "  or.b64 %t2, %t0, " << MSTATUS_SD << "; selp.u64 %t0, %t2, %t0, %p0;\n";
                        } else if (csr == 0x180) {
                            body_ss << "  mov.u64 %t0, %satp;\n";
                        } else if (reg_csrs && (csr == 0x105 || csr == 0x140 || csr == 0x141 || csr == 0x142 || csr == 0x143)) {
                            const char* cr = (csr==0x105)?"%c_stvec":(csr==0x140)?"%c_sscratch":(csr==0x141)?"%c_sepc":(csr==0x142)?"%c_scause":"%c_stval";
                            body_ss << "  mov.u64 %t0, " << cr << ";\n";
                        } else {
                            size_t co = (csr==0x104)?offsetof(CpuState,sie):(csr==0x105)?offsetof(CpuState,stvec):(csr==0x140)?offsetof(CpuState,sscratch):(csr==0x141)?offsetof(CpuState,sepc):(csr==0x142)?offsetof(CpuState,scause):(csr==0x143)?offsetof(CpuState,stval):offsetof(CpuState,stimecmp);
                            body_ss << "  ld.global.u64 %t0, [%cpu + " << co << "];\n";
                            if (csr == 0x104) body_ss << "  and.b64 %t0, %t0, " << (IRQ_BIT_SEIP | IRQ_BIT_STIP | IRQ_BIT_SSIP) << ";\n";
                        }
                        if (do_w) {
                            body_ss << "  mov.u64 %t1, " << (is_imm ? std::to_string(rs1) : rname(rs1)) << ";\n";
                            if (op2 == 1) body_ss << "  mov.u64 %t2, %t1;\n";
                            else if (op2 == 2) body_ss << "  or.b64 %t2, %t0, %t1;\n";
                            else body_ss << "  not.b64 %t1, %t1; and.b64 %t2, %t0, %t1;\n";
                            if (csr == 0x100) {
                                body_ss << "  and.b64 %t3, %sst, " << ~SSTATUS_WRITE_MASK << "; and.b64 %t2, %t2, " << SSTATUS_WRITE_MASK << "; or.b64 %sst, %t2, %t3; or.b64 %sst, %sst, " << MSTATUS_UXL_64 << ";\n"
                                        << "  and.b64 %t3, %sst, " << MSTATUS_FS_MASK << "; setp.eq.u64 %p0, %t3, " << MSTATUS_FS_MASK << ";\n"
                                        << "  and.b64 %t4, %sst, " << MSTATUS_VS_MASK << "; setp.eq.or.u64 %p0, %t4, " << MSTATUS_VS_MASK << ", %p0;\n"
                                        << "  or.b64 %t4, %sst, " << MSTATUS_SD << "; and.b64 %t5, %sst, " << ~MSTATUS_SD << "; selp.u64 %sst, %t4, %t5, %p0;\n";
                                if (!reg_csrs) body_ss << "  st.global.u64 [%cpu + " << offsetof(CpuState, sstatus) << "], %sst;\n";
                                body_ss << "  and.b64 %tlb_ctx, %tlb_ctx, " << ~((1ULL << 4) | (1ULL << 5)) << ";\n"
                                        << "  and.b64 %t3, %sst, " << MSTATUS_SUM << "; setp.ne.u64 %p0, %t3, 0; selp.u64 %t3, 16, 0, %p0; or.b64 %tlb_ctx, %tlb_ctx, %t3;\n"
                                        << "  and.b64 %t3, %sst, " << MSTATUS_MXR << "; setp.ne.u64 %p0, %t3, 0; selp.u64 %t3, 32, 0, %p0; or.b64 %tlb_ctx, %tlb_ctx, %t3;\n"
                                        << "  mov.u64 %l0_rtag, 18446744073709551615; mov.u64 %l0_wtag, 18446744073709551615; mov.u64 %sp_vpg, 18446744073709551615;\n";
                            } else if (csr == 0x180) {
                                std::string lclr = nlbl("L_satpc");
                                body_ss << "  shr.u64 %t3, %t2, 60; cvt.u32.u64 %w0, %t3; setp.eq.u32 %p0, %w0, 0; setp.eq.or.u32 %p0, %w0, 8, %p0; setp.eq.or.u32 %p0, %w0, 9, %p0; @!%p0 bra " << lok << ";\n"
                                        << "  mov.u64 %satp, %t2; mov.u32 %w_mode, %w0; st.global.u64 [%cpu + " << offsetof(CpuState, satp) << "], %satp;\n"
                                        << "  and.b64 %satp_root, %satp, 17592186044415; shl.b64 %satp_root, %satp_root, 12;\n"
                                        << "  setp.eq.u32 %p_bare, %w_mode, 0; setp.eq.or.u32 %p_bare, %priv, " << PRIV_M << ", %p_bare;\n"
                                        << "  mov.u64 %l0_rtag, 18446744073709551615; mov.u64 %l0_wtag, 18446744073709551615; mov.u64 %sp_vpg, 18446744073709551615;\n";
                                apex::emit_spred_inval_ptx(body_ss, nlbl("L_satpp"), cfg.use_ras, true, false);
                                body_ss << "  atom.global.add.u32 %w0, [%vm + " << offsetof(VmState, tlb_epoch) << "], 1; add.u32 %tep, %w0, 1;\n";
                                if (rd) body_ss << "  mov.u64 %t6, %t0;\n";
                                apex::emit_l2_tlb_inval_ptx(body_ss, nlbl("L_satpinv"));
                                if (enable_wdtlb) apex::warp_dtlb::emit_wdtlb_flush_call(body_ss, next_wdt_fret);
                                if (rd) body_ss << "  mov.u64 %t0, %t6;\n";
                                body_ss << "  mov.u32 %ci, 0;\n"
                                        << lclr << ":\n  add.u32 %soff, %tlb_sbase, %ci; st.shared.v2.u64 [%soff], {%inv_tag, %rz}; add.u32 %ci, %ci, 16; setp.lt.u32 %p0, %ci, %tlb_bytes; @%p0 bra " << lclr << ";\n";
                            } else if (reg_csrs && (csr == 0x105 || csr == 0x140 || csr == 0x141 || csr == 0x142 || csr == 0x143)) {
                                if (csr == 0x105) body_ss << "  and.b64 %c_stvec, %t2, 18446744073709551613;\n";
                                else if (csr == 0x140) body_ss << "  mov.u64 %c_sscratch, %t2;\n";
                                else if (csr == 0x141) body_ss << "  and.b64 %c_sepc, %t2, 18446744073709551614;\n";
                                else if (csr == 0x142) body_ss << "  mov.u64 %c_scause, %t2;\n";
                                else body_ss << "  mov.u64 %c_stval, %t2;\n";
                            } else {
                                size_t co = (csr==0x104)?offsetof(CpuState,sie):(csr==0x105)?offsetof(CpuState,stvec):(csr==0x140)?offsetof(CpuState,sscratch):(csr==0x141)?offsetof(CpuState,sepc):(csr==0x142)?offsetof(CpuState,scause):(csr==0x143)?offsetof(CpuState,stval):offsetof(CpuState,stimecmp);
                                if (csr == 0x104) body_ss << "  and.b64 %t2, %t2, " << (IRQ_BIT_SEIP | IRQ_BIT_STIP | IRQ_BIT_SSIP) << ";\n";
                                else if (csr == 0x105) body_ss << "  and.b64 %t2, %t2, 18446744073709551613;\n";
                                else if (csr == 0x141) body_ss << "  and.b64 %t2, %t2, 18446744073709551614;\n";
                                body_ss << "  st.global.u64 [%cpu + " << co << "], %t2;\n";
                            }
                        }
                        body_ss << lok << ":\n";
                        if (rd) { stlf_kill(rd); nw.kill(rd); body_ss << "  mov.u64 " << rname(rd) << ", %t0;\n"; }
                        if (do_w && (csr == 0x100 || csr == 0x104)) {
                            std::string lnoirq = nlbl("L_csrn");
                            body_ss << "  and.b64 %t3, %sst, " << MSTATUS_SIE << "; setp.eq.u64 %p0, %t3, 0; @%p0 bra " << lnoirq << ";\n"
                                    << "  ld.global.u64 %t4, [%cpu + " << offsetof(CpuState, sie) << "]; setp.eq.u64 %p0, %t4, 0; @%p0 bra " << lnoirq << ";\n"
                                    << "  ld.global.u32 %w0, [%cpu + " << offsetof(CpuState, pending_sip) << "]; cvt.u64.u32 %t5, %w0;\n"
                                    << "  and.b64 %t5, %t5, %t4; setp.ne.u64 %p0, %t5, 0;\n"
                                    << "  ld.global.u32 %w0, [%vm + " << offsetof(VmState, jit_irq_wake) << "]; setp.ne.or.u32 %p0, %w0, 0, %p0;\n"
                                    << "  @%p0 add.u64 %pc, %pc, " << (off + ilen) << "; @%p0 add.u32 %w_insns, %w_insns, " << (i + 1) << "; @%p0 bra " << bail_lbl << ";\n"
                                    << lnoirq << ":\n";
                        }
                        if (csr == 0x180) {
                            body_ss << "  add.u64 %pc, %pc, " << (uint64_t)(off + ilen) << "; add.u32 %w_insns, %w_insns, " << (i + 1) << "; bra L_dispatch;\n";
                            emitted_term = true;
                        }
                        cold_mem_ss << lbail << ":\n  add.u64 %pc, %pc, " << off << "; add.u32 %w_insns, %w_insns, " << i << "; bra " << bail_lbl << ";\n";
                    }
                    break;
                }
                case 0x63: { // [P2-D + P3-B] Narrow 32-bit branch comparison + Sub-Warp Multi-Arm Speculation!
                    if (enable_subwarp && i + 1 == bb.insns.size()) {
                        auto swit = sw_plan.hdr_bid_to_site.find(bid);
                        if (swit != sw_plan.hdr_bid_to_site.end()) {
                            nw.flush_all(body_ss);
                            const auto& sws = sw_plan.sites[swit->second];
                            apex::subwarp::emit_subwarp_site_call_ptx(
                                body_ss, sws, blbl(sws.join_bid),
                                "L_sw_simt_" + std::to_string(sws.site_id));
                        }
                    }
                    int64_t td = (int64_t)off + rv_imm_b(insn);
                    uint64_t tp = (uint64_t)((int64_t)bb.start_pc + td);
                    bool is_bk = (td <= (int64_t)off);
                    body_ss << "  add.u32 %w_insns, %w_insns, " << (i + 1) << ";\n";
                    nw.emit_cmp_p0(body_ss, apex::narrow::rv_br_f3_to_cmp_op(f3), rs1, rs2);
                    nw.flush_all(body_ss);
                    // Diamond-Latch inline on Header's direct-to-Latch branch arm!
                    bool hdr_is_dl = (loop_plan.diamond_by_hdr.count(bid) > 0);
                    if (hdr_is_dl && (tp == loop_plan.diamond_by_hdr.at(bid).latch_start || bb.end_pc == loop_plan.diamond_by_hdr.at(bid).latch_start)) {
                        const auto& dp = loop_plan.diamond_by_hdr.at(bid);
                        auto fit = reg.pc_to_bid.find(dp.latch_end);
                        bool fall_in = (fit != reg.pc_to_bid.end() && oplan.bid_to_tmpl[fit->second] < 0 && !oplan.bid_omitted[fit->second]);
                        std::string fall_lbl = fall_in ? blbl(fit->second) : "L_dispatch";
                        bool fall_sp = fall_in && ((dp.hdr_start & ~0xFFFULL) == (dp.latch_end & ~0xFFFULL));
                        std::string hfast = "L_dl_fast_" + std::to_string(canon_emit_id[bid]);
                        std::string lside = nlbl("L_dl_side");
                        if (tp == dp.latch_start) {
                            body_ss << "  @!%p0 bra " << lside << ";\n";
                            apex::loop_opt::emit_diamond_inline_latch(body_ss, cold_mem_ss, dp, bb.start_pc, 0u, hfast, fall_lbl, fall_in, fall_sp, loop_env, uid);
                            body_ss << lside << ":\n";
                            emit_static_jump(body_ss, bb.start_pc, false, false, bb.end_pc, (int64_t)(off + ilen), (uint32_t)(i + 1), false, true, next_emit_bid);
                        } else {
                            body_ss << "  @%p0 bra " << lside << ";\n";
                            apex::loop_opt::emit_diamond_inline_latch(body_ss, cold_mem_ss, dp, bb.start_pc, 0u, hfast, fall_lbl, fall_in, fall_sp, loop_env, uid);
                            body_ss << lside << ":\n";
                            emit_static_jump(body_ss, bb.start_pc, bb.has_back_loop, bb.is_spin_wait, tp, td, (uint32_t)(i + 1), is_bk, true, next_emit_bid);
                        }
                        emitted_term = true; break;
                    }
                    auto tit = reg.pc_to_bid.find(tp);
                    bool fast_fwd = (!is_bk && tit != reg.pc_to_bid.end() && oplan.bid_to_tmpl[tit->second] < 0 &&
                                     !oplan.bid_omitted[tit->second] &&
                                     ((bb.start_pc & ~0xFFFULL) == (tp & ~0xFFFULL)));
                    if (fast_fwd) {
                        body_ss << "  @%p0 add.u64 %pc, %pc, " << (uint64_t)td << "; @%p0 bra " << blbl(tit->second) << ";\n";
                        emit_static_jump(body_ss, bb.start_pc, false, false, bb.end_pc, (int64_t)(off + ilen), (uint32_t)(i + 1), false, true, next_emit_bid);
                    } else {
                        std::string lnt = nlbl("L_bnt");
                        body_ss << "  @!%p0 bra " << lnt << ";\n";
                        emit_static_jump(body_ss, bb.start_pc, bb.has_back_loop, bb.is_spin_wait, tp, td, (uint32_t)(i + 1), is_bk, true, -1);
                        body_ss << lnt << ":\n";
                        emit_static_jump(body_ss, bb.start_pc, false, false, bb.end_pc, (int64_t)(off + ilen), (uint32_t)(i + 1), false, true, next_emit_bid);
                    }
                    emitted_term = true; break;
                }
                case 0x6F: { // JAL with 16-entry Virtual-PC RAS push (rd=x1/x5) +
                    int64_t td = (int64_t)off + rv_imm_j(insn);
                    uint64_t tp = (uint64_t)((int64_t)bb.start_pc + td);
                    if (rd) {
                        stlf_kill(rd);
                        nw.kill(rd);
                        body_ss << "  add.u64 " << rname(rd) << ", %pc, " << (uint64_t)(off + ilen) << ";\n";
                        if (cfg.use_ras && (rd == 1 || rd == 5)) {
                            auto rit = reg.pc_to_bid.find(bb.end_pc);
                            if (rit != reg.pc_to_bid.end() && oplan.bid_to_jt_idx[rit->second] >= 0 && oplan.bid_to_tmpl[rit->second] < 0) {
                                uint32_t rjt = (uint32_t)oplan.bid_to_jt_idx[rit->second] + 1u;
                                bool same_pg_ret = ((bb.start_pc & ~0xFFFULL) == (bb.end_pc & ~0xFFFULL));
                                if (same_pg_ret) {
                                    body_ss << "  setp.ne.and.u32 %p1, %ras_slot0, 0, %p_pred;\n"
                                            << "  @%p1 shl.b64 %t0, %ras_pc0, 16; @%p1 cvt.u64.u32 %t1, %ras_slot0; @%p1 or.b64 %t0, %t0, %t1;\n"
                                            << "  @%p1 shl.b32 %soff, %ras_sp, 3; @%p1 add.u32 %soff, %soff, %spred;\n"
                                            << "  @%p1 st.shared.u64 [%soff + " << PRED_RAS_OFF << "], %t0;\n"
                                            << "  @%p1 add.u32 %ras_sp, %ras_sp, 1; @%p1 and.b32 %ras_sp, %ras_sp, 15;\n"
                                            << "  @%p1 add.u32 %ras_cnt, %ras_cnt, 1; @%p1 min.u32 %ras_cnt, %ras_cnt, 16;\n"
                                            << "  mov.u64 %ras_pc0, " << rname(rd) << "; mov.u32 %ras_slot0, " << rjt << ";\n";
                                } else {
                                    body_ss << "  setp.ne.and.u32 %p1, %ras_slot0, 0, %p_pred; and.pred %p1, %p1, %p_bare;\n"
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
                    nw.flush_all(body_ss);
                    emit_static_jump(body_ss, bb.start_pc, bb.has_back_loop, bb.is_spin_wait, tp, td, (uint32_t)(i + 1), td <= (int64_t)off, false, next_emit_bid);
                    emitted_term = true; break;
                }
                case 0x67: { // JALR with 16-entry RAS + Hybrid Reg-PIC/4-way SMEM BTB! +
                    int64_t imm = rv_imm_i(insn);
                    nw.materialize(body_ss, rs1);
                    if (imm == 0) body_ss << "  and.b64 %ret_pc, " << rname(rs1) << ", 18446744073709551614;\n";
                    else          body_ss << "  add.u64 %t0, " << rname(rs1) << ", " << (uint64_t)imm << "; and.b64 %ret_pc, %t0, 18446744073709551614;\n";
                    bool push_ras = false; uint32_t rjt = 0;
                    bool same_pg_ret = ((bb.start_pc & ~0xFFFULL) == (bb.end_pc & ~0xFFFULL));
                    if (rd) {
                        stlf_kill(rd);
                        nw.kill(rd);
                        body_ss << "  add.u64 " << rname(rd) << ", %pc, " << (uint64_t)(off + ilen) << ";\n";
                        if (cfg.use_ras && (rd == 1 || rd == 5)) {
                            auto rit = reg.pc_to_bid.find(bb.end_pc);
                            if (rit != reg.pc_to_bid.end() && oplan.bid_to_jt_idx[rit->second] >= 0 && oplan.bid_to_tmpl[rit->second] < 0) {
                                push_ras = true; rjt = (uint32_t)oplan.bid_to_jt_idx[rit->second] + 1u;
                            }
                        }
                    }
                    nw.flush_all(body_ss);
                    body_ss << "  mov.u64 %pc, %ret_pc; add.u32 %w_insns, %w_insns, " << (i + 1) << ";\n";
                    if (push_ras) {
                        body_ss << "  mov.u64 %t7, " << rname(rd) << ";\n";
                        if (same_pg_ret) body_ss << "  mov.u32 %w_rjt, " << rjt << "; bra L_call_ras;\n";
                        else             body_ss << "  selp.u32 %w_rjt, " << rjt << ", 0, %p_bare; bra L_call_ras;\n";
                    } else if (cfg.use_ras && rd == 0 && (rs1 == 1 || rs1 == 5) && imm == 0) body_ss << "  bra L_ras_ret;\n";
                    else body_ss << "  bra L_jalr_ind;\n";
                    emitted_term = true; break;
                }
            }
            if (emitted_term) break;
        }
        if (!emitted_term) {
            nw.flush_all(body_ss);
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
                bool fall_in = (fit != reg.pc_to_bid.end() && oplan.bid_to_tmpl[fit->second] < 0 && !oplan.bid_omitted[fit->second]);
                std::string fall_lbl = fall_in ? blbl(fit->second) : "L_dispatch";
                bool fall_sp = fall_in && ((dp.hdr_start & ~0xFFFULL) == (dp.latch_end & ~0xFFFULL));
                std::string hfast = "L_dl_fast_" + std::to_string(canon_emit_id[hdr_b]);
                inlined_dl = apex::loop_opt::emit_diamond_inline_latch(
                    body_ss, cold_mem_ss, dp, bb.start_pc, (uint32_t)bb.insns.size(), hfast, fall_lbl, fall_in, fall_sp, loop_env, uid);
            }
            if (!inlined_dl) {
                emit_static_jump(body_ss, bb.start_pc, false, false, bb.end_pc, (int64_t)(bb.end_pc - bb.start_pc),
                                 (uint32_t)bb.insns.size(), false, false, next_emit_bid);
            }
        }
        body_ss << "\n";
    }

    // ========================================================================
    // Assemble Complete PTX Module (Header + .const c_ptbl + Prologue + Body + Walker + Exit)
    // ========================================================================
    std::ostringstream ss;
    ss << ".version 8.0\n"
       << ".target sm_" << cfg.sm_major << cfg.sm_minor << "\n"
       << ".address_size 64\n\n"
       << ".extern .shared .align 16 .b8 s_dyn[];\n"
       << ".shared .align 16 .b8 s_pred[" << PRED_TOTAL_BYTES << "];\n";

    if (has_out && oplan.param_rows > 0) {
        ss << ".visible .const .align 16 .u64 c_ptbl[" << ((size_t)R3_MAX_CONST_ROWS * R3_PARAM_STRIDE) << "];\n";
    }
    if (use_mk) {
        ss << ".extern .func (.param .u64 out_info) __apex_megakernel_fallback(\n"
           << "  .param .u64 p_vm, .param .u64 p_cpu, .param .u32 p_sregs,\n"
           << "  .param .u32 p_tlb_base, .param .u32 p_tlb_mask, .param .u64 p_pc, .param .u32 p_rem);\n";
    }

    ss << "\n.visible .entry kernel_apex_jit(\n"
       << "  .param .u64 p_vm,\n"
       << "  .param .u64 p_smem_ht,\n"
       << "  .param .u64 p_subbmap,\n"
       << "  .param .u32 p_max_steps,\n"
       << "  .param .u32 p_simt_mode,\n"
       << "  .param .u32 p_vcpus_per_cta,\n"
       << "  .param .u32 p_use_helper\n"
       << ")\n{\n";

    ss << "  .reg .pred %p<8>, %p_bare;\n"
       << "  .reg .u32  %w<8>, %nw<4>, %rtid, %rctaid, %rntid, %lane, %hart, %ncpu, %simt, %vpcta, %use_hlp, %vslot;\n"
       << "  .reg .u32  %rem, %jep, %jpub, %tep, %priv, %fp_dirty, %chk, %bid, %ci, %soff, %s_dyn_base, %s_ht_base, %tlb_sbase, %tlb_mask, %tlb_bytes, %w_insns, %w_rjt;\n"
       << "  .reg .u32  %w_acc, %w_ret, %w_lvl, %w_sh, %w_mode;\n"
       << "  .reg .u64  %vm, %ram, %rsz, %rsz_guard, %ram_bias, %bmap, %cpus_base, %cpu, %jtbl, %sht_ptr, %bridge;\n"
       << "  .reg .u64  %pc, %ret_pc, %tot_insns, %satp, %satp_root, %sst, %tlb_ctx, %inv_tag, %rz;\n"
       << "  .reg .u64  %l0_rtag, %l0_rdelta, %l0_wtag, %l0_wdelta, %sp_vpg, %sp_delta, %sp_host, %grp_host;\n"
       << "  .reg .u64  %va, %vpg, %vpg_ctx, %gptr, %tag, %delta, %chk64, %t<8>;\n"
       << "  .reg .u64  %w_a, %w_pte, %w_pa, %w_rpage, %w_tag, %w_delta;\n";
    // 1-reg TOS + 16-entry SMEM RAS + Hybrid Reg-PIC + 4-way SMEM BTB
    ss << "  .reg .pred %p_pred;\n"
       << "  .reg .u32  %spred, %pic_slot0;\n"
       << "  .reg .u64  %pic_va0;\n";
    if (cfg.use_ras) ss << "  .reg .u32  %ras_slot0, %ras_sp, %ras_cnt;\n  .reg .u64  %ras_pc0;\n";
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
    if (has_out)       ss << "  .reg .u32  %prow;\n  .reg .u64  %pbase;\n";
    if (has_leaf)      ss << "  .reg .u64  %lf<4>;\n";
    if (reg_csrs)      ss << "  .reg .u32  %lr_sz;\n  .reg .u64  %c_stvec, %c_sscratch, %c_sepc, %c_scause, %c_stval, %c_traps;\n";
    if (has_traps)     ss << "  .reg .u64  %coal_ptr, %stlf<8>;\n";
    if (max_vu > 0)    ss << "  .reg .u64  %vu<" << max_vu << ">;\n";
    if (max_vf > 0)    ss << "  .reg .f32  %vf<" << max_vf << ">;\n";
    if (max_vp > 0)    ss << "  .reg .pred %vp<" << max_vp << ">;\n";
    if (max_vw > 0)    ss << "  .reg .u32  %vw<" << max_vw << ">;\n";
    if (max_hp > 0)    ss << "  .reg .u64  %hp<" << max_hp << ">;\n";
    apex::loop_opt::emit_loop_opt_reg_decls(ss, loop_plan);

    uint32_t gpr_mask = reg.gpr_used_mask | (1u << 2) | (cfg.use_ras ? (1u << 1) : 0u);
    if (has_out) gpr_mask |= (1u << 15); // Alpha-canonicalization may use x15
    for (uint32_t r = 1; r < 32; ++r)
        if (gpr_mask & (1u << r)) ss << "  .reg .u64 %gx" << r << ";\n";
    if (use_fp) {
        if (fp32_native) ss << "  .reg .f32 %gf<32>;\n  .reg .f32 %fs<4>;\n";
        else             ss << "  .reg .u64 %gf<32>;\n  .reg .f32 %fs<4>;\n  .reg .f64 %fd<4>;\n";
    }

    // Kernel prologue (identical cooperative SMEM init + Companion Helper Warp + Hart setup!)
    ss << "\n  mov.u64 %rz, 0; mov.u64 %inv_tag, 2048;\n"
       << "  ld.param.u64 %vm,      [p_vm];\n"
       << "  ld.param.u64 %sht_ptr, [p_smem_ht];\n"
       << "  ld.param.u64 %bmap,    [p_subbmap];\n"
       << "  ld.param.u32 %rem,     [p_max_steps];\n"
       << "  ld.param.u32 %simt,    [p_simt_mode];\n"
       << "  ld.param.u32 %vpcta,   [p_vcpus_per_cta];\n"
       << "  ld.param.u32 %use_hlp, [p_use_helper];\n"
       << "  mov.u32 %rtid, %tid.x; mov.u32 %rctaid, %ctaid.x; mov.u32 %rntid, %ntid.x;\n";
    apex::emit_cta_early_cull_ptx(ss, use_mk);
    ss << "  mov.u32 %w0, s_dyn; add.u32 %w1, %w0, " << s_done_off << ";\n"
       << "  setp.eq.u32 %p0, %rtid, 0; @%p0 st.shared.u32 [%w1], 0;\n";
    apex::emit_coop_l2_tlb_init_ptx(ss, cfg.smem_tlb_bytes, "L_init_tlb_");
    apex::emit_coop_pred_init_ptx(ss, "L_init_pred_");

    if (cfg.use_smem_ht) {
        ss << "  mov.u32 %w0, s_dyn; add.u32 %w0, %w0, " << s_ht_off << "; mov.u32 %ci, %rtid;\n"
           << "L_init_ht:\n"
           << "  setp.ge.u32 %p0, %ci, " << SMEM_HT_SIZE << "; @%p0 bra L_init_ht_done;\n"
           << "  mul.wide.u32 %t0, %ci, 8; add.u64 %t1, %sht_ptr, %t0; ld.global.u64 %t2, [%t1];\n"
           << "  shl.b32 %w1, %ci, 3; add.u32 %soff, %w0, %w1; st.shared.u64 [%soff], %t2;\n"
           << "  add.u32 %ci, %ci, %rntid; bra L_init_ht;\n"
           << "L_init_ht_done:\n";
    }
    ss << "  bar.sync 0;\n";

    // Converged CTA-Uniform Datapath Hoisting!
    // Load all CTA-uniform VmState/SMEM base pointers, sizes, masks & epochs BEFORE
    // any divergent %tid.x / %lane branches so ptxas promotes them into Ampere UR0..UR63!
    ss << "  mov.u32 %s_dyn_base, s_dyn;\n"
       << "  add.u32 %s_ht_base, %s_dyn_base, " << s_ht_off << ";\n"
       << "  div.u32 %w0, " << smem_tlb_entries << ", %vpcta;\n"
       << "  sub.u32 %tlb_mask, %w0, 1;\n"
       << "  shl.b32 %tlb_bytes, %w0, 4;\n"
       << "  ld.global.u32 %ncpu,      [%vm + " << offsetof(VmState, num_cpus) << "];\n"
       << "  ld.global.u64 %ram,       [%vm + " << offsetof(VmState, ram) << "];\n"
       << "  ld.global.u64 %rsz,       [%vm + " << offsetof(VmState, ram_size) << "];\n"
       << "  ld.global.u64 %jtbl,      [%vm + " << offsetof(VmState, jit_table) << "];\n"
       << "  ld.global.u64 %cpus_base, [%vm + " << offsetof(VmState, cpus) << "];\n"
       << "  ld.global.u32 %jep,       [%vm + " << offsetof(VmState, jit_epoch) << "];\n"
       << "  ld.global.u32 %jpub,      [%vm + " << offsetof(VmState, jit_pub_epoch) << "];\n"
       << "  ld.global.u32 %tep,       [%vm + " << offsetof(VmState, tlb_epoch) << "];\n"
       << "  sub.u64 %ram_bias,  %ram, " << PHYS_RAM_BASE << ";\n"
       << "  sub.u64 %rsz_guard, %rsz, 128;\n";

    if (cfg.use_helper_warp) {
        ss << "  setp.ne.u32 %p0, %use_hlp, 0; setp.eq.and.u32 %p0, %rctaid, 0, %p0; setp.eq.and.u32 %p0, %simt, 0, %p0; @!%p0 bra L_not_helper;\n"
           << "  shl.b32 %w0, %vpcta, 5; setp.ge.u32 %p1, %rtid, %w0; @!%p1 bra L_not_helper; setp.ne.u32 %p2, %rtid, %w0; @%p2 ret;\n"
           << "  ld.global.u64 %bridge, [%vm + " << offsetof(VmState, bridge) << "]; setp.eq.u64 %p0, %bridge, 0; @%p0 ret;\n"
           << "  add.u32 %w3, %s_dyn_base, " << s_done_off << ";\n"
           << "L_hlp_loop:\n"
           << "  ld.volatile.shared.u32 %w0, [%w3]; setp.ge.u32 %p0, %w0, %vpcta; @%p0 ret;\n"
           << "  ld.global.cv.u32 %w1, [%bridge + " << offsetof(HostBridge, force_exit) << "];\n"
           << "  ld.global.cv.u32 %w2, [%bridge + " << offsetof(HostBridge, shutdown_flag) << "];\n"
           << "  or.b32 %w1, %w1, %w2; setp.ne.u32 %p0, %w1, 0; @%p0 st.global.u32 [%vm + " << offsetof(VmState, stop_gpu) << "], 1; @%p0 ret;\n";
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
        ss << "  nanosleep.u32 4096; bra L_hlp_loop;\nL_not_helper:\n";
    }

    // Keep MIMD warps converged across %vslot/%hart/%cpu/%tlb_sbase setup!
    // Every MIMD warp computes the exact same warp-uniform %vslot, %hart, %cpu, %tlb_sbase
    // BEFORE lanes 1..31 exit (or park for Warp-Turbo), unlocking Ampere UR promotion!
    ss << "  and.b32 %lane, %rtid, 31;\n"
       << "  setp.ne.u32 %p0, %simt, 0; @%p0 bra L_mode_simt;\n"
       << "  shr.u32 %vslot, %rtid, 5; setp.ge.u32 %p1, %vslot, %vpcta; @%p1 ret;\n"
       << "  mad.lo.u32 %hart, %rctaid, %vpcta, %vslot;\n"
       << "  setp.ge.u32 %p1, %hart, %ncpu; @%p1 bra L_early_ret;\n";
    if (enable_warp_workers) {
        ss << "  add.u32 %w0, %s_dyn_base, " << s_wt_off << ";\n"
           << "  mad.lo.u32 %wtbase, %vslot, " << WT_MAILBOX_BYTES << ", %w0;\n"
           << "  setp.eq.u32 %p_wt_en, %simt, 0;\n";
    }
    ss << "  bra L_hart_ready;\nL_mode_simt:\n"
       << "  mov.u32 %vslot, %rtid; mad.lo.u32 %hart, %rctaid, %rntid, %rtid;\n"
       << "  setp.ge.u32 %p1, %hart, %ncpu; @%p1 ret;\n";
    if (enable_warp_workers) ss << "  setp.ne.u32 %p_wt_en, 0, 0;\n";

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
    ss << "  ld.global.u64 %pc,   [%cpu + " << offsetof(CpuState, pc) << "];\n"
       << "  ld.global.u32 %priv, [%cpu + " << offsetof(CpuState, priv) << "];\n"
       << "  ld.global.u64 %satp, [%cpu + " << offsetof(CpuState, satp) << "];\n"
       << "  ld.global.u64 %sst,  [%cpu + " << offsetof(CpuState, sstatus) << "];\n";
    if (use_fp) {
        const char* fp_bail = use_mk ? "L_early_ret_bridge" : "L_early_ret";
        ss << "  and.b64 %t0, %sst, " << MSTATUS_FS_MASK << "; setp.eq.u64 %p0, %t0, 0; @%p0 bra " << fp_bail << ";\n";
        if (reg.has_dyn_rm) {
            ss << "  ld.global.u32 %w0, [%cpu + " << offsetof(CpuState, fcsr) << "]; and.b32 %w0, %w0, 224; setp.ne.u32 %p0, %w0, 0; @%p0 bra " << fp_bail << ";\n";
        }
    }
    if (enable_warp_workers) {
        if (enable_wdtlb) apex::warp_dtlb::emit_wdtlb_reg_init(ss, wdtlb_ways);
        ss << "  setp.ne.and.u32 %p0, %lane, 0, %p_wt_en; @%p0 bra L_wt_worker_park;\n";
    } else {
        ss << "  setp.eq.u32 %p0, %simt, 0; setp.ne.and.u32 %p0, %lane, 0, %p0; @%p0 ret;\n";
    }
    ss << "  shr.u64 %t0, %satp, 60; cvt.u32.u64 %w_mode, %t0;\n"
       << "  and.b64 %satp_root, %satp, 17592186044415; shl.b64 %satp_root, %satp_root, 12;\n"
       << "  setp.eq.u32 %p_bare, %w_mode, 0; setp.eq.or.u32 %p_bare, %priv, " << PRIV_M << ", %p_bare;\n"
       << "  and.b32 %w0, %priv, 3; cvt.u64.u32 %tlb_ctx, %w0; shl.b64 %tlb_ctx, %tlb_ctx, 2;\n"
       << "  and.b64 %t0, %sst, " << MSTATUS_SUM << "; setp.ne.u64 %p0, %t0, 0; selp.u64 %t0, 16, 0, %p0; or.b64 %tlb_ctx, %tlb_ctx, %t0;\n"
       << "  and.b64 %t0, %sst, " << MSTATUS_MXR << "; setp.ne.u64 %p0, %t0, 0; selp.u64 %t0, 32, 0, %p0; or.b64 %tlb_ctx, %tlb_ctx, %t0;\n"
       << "  mov.u64 %l0_rtag, 18446744073709551615; mov.u64 %l0_wtag, 18446744073709551615; mov.u64 %l0_rdelta, 0; mov.u64 %l0_wdelta, 0;\n"
       << "  mov.u64 %sp_vpg, 18446744073709551615; mov.u64 %sp_delta, 0;\n"
       << "  mov.u64 %tot_insns, 0; mov.u32 %w_insns, 0; mov.u32 %chk, 0; mov.u32 %fp_dirty, 0;\n";
    // Initialize per-hart SMEM predictor slice + 1-reg TOS RAS + Reg-PIC
    ss << "  setp.eq.u32 %p_pred, %simt, 0; setp.lt.and.u32 %p_pred, %vslot, " << PRED_MAX_SLOTS << ", %p_pred;\n"
       << "  mov.u32 %w0, s_pred; mad.lo.u32 %spred, %vslot, " << PRED_SLOT_BYTES << ", %w0;\n"
       << "  mov.u64 %pic_va0, 1; mov.u32 %pic_slot0, 0;\n";
    if (cfg.use_ras) ss << "  mov.u64 %ras_pc0, 0; mov.u32 %ras_slot0, 0; mov.u32 %ras_sp, 0; mov.u32 %ras_cnt, 0;\n";
    if (has_out)     ss << "  mov.u32 %prow, 0;\n";
    if (reg_csrs) {
        ss << "  ld.global.u32 %lr_sz,      [%cpu + " << offsetof(CpuState, lr_size) << "];\n"
           << "  ld.global.u64 %c_stvec,    [%cpu + " << offsetof(CpuState, stvec) << "];\n"
           << "  ld.global.u64 %c_sscratch, [%cpu + " << offsetof(CpuState, sscratch) << "];\n"
           << "  ld.global.u64 %c_sepc,     [%cpu + " << offsetof(CpuState, sepc) << "];\n"
           << "  ld.global.u64 %c_scause,   [%cpu + " << offsetof(CpuState, scause) << "];\n"
           << "  ld.global.u64 %c_stval,    [%cpu + " << offsetof(CpuState, stval) << "];\n"
           << "  mov.u64 %c_traps, 0;\n";
    }
    for (uint32_t r = 1; r < 32; ++r)
        if (gpr_mask & (1u << r)) ss << "  ld.global.u64 %gx" << r << ", [%cpu + " << (r * 8) << "];\n";

    // Safely pre-seed %sp_vpg / %sp_delta in prologue for (sp - 16) page (Bare + warm Sv39 SMEM!)
    ss << "  sub.u64 %t3, %gx2, 16;\n"
       << "  @!%p_bare bra L_sp_seed_sv;\n"
       << "  sub.u64 %t0, %t3, " << PHYS_RAM_BASE << "; setp.ge.u64 %p0, %t0, %rsz; @%p0 bra L_skip_sp_seed;\n"
       << "  setp.eq.u64 %p0, %bmap, 0; @%p0 bra L_do_sp_seed;\n"
       << "  shr.u64 %t1, %t0, 12; shr.u64 %t2, %t1, 1; shl.b64 %t2, %t2, 2; add.u64 %t2, %bmap, %t2;\n"
       << "  ld.global.u32 %w0, [%t2]; cvt.u32.u64 %w1, %t1; and.b32 %w1, %w1, 1; shl.b32 %w1, %w1, 4;\n"
       << "  shr.u32 %w0, %w0, %w1; and.b32 %w0, %w0, 65535; setp.ne.u32 %p0, %w0, 0; @%p0 bra L_skip_sp_seed;\n"
       << "L_do_sp_seed:\n"
       << "  and.b64 %sp_vpg, %t3, 18446744073709547520; mov.u64 %sp_delta, %ram_bias;\n"
       << "  mov.u64 %l0_wtag, %sp_vpg; mov.u64 %l0_wdelta, %ram_bias; bra L_skip_sp_seed;\n"
       << "L_sp_seed_sv:\n"
       << "  cvt.u32.u64 %w0, %t3; shr.u32 %w1, %w0, 12; shr.u32 %w2, %w1, 11; xor.b32 %w1, %w1, %w2; and.b32 %w1, %w1, %tlb_mask;\n"
       << "  shl.b32 %soff, %w1, 4; add.u32 %soff, %tlb_sbase, %soff; ld.shared.v2.u64 {%tag, %delta}, [%soff];\n"
       << "  and.b64 %vpg, %t3, 18446744073709547520; or.b64 %vpg_ctx, %vpg, %tlb_ctx;\n"
       << "  and.b64 %chk64, %tag, 18446744073709551549; setp.ne.u64 %p0, %chk64, %vpg_ctx; @%p0 bra L_skip_sp_seed;\n"
       << "  mov.u64 %sp_vpg, %vpg; mov.u64 %sp_delta, %delta; mov.u64 %l0_wtag, %vpg; mov.u64 %l0_wdelta, %delta;\n"
       << "L_skip_sp_seed:\n";

    if (use_fp) {
        for (uint32_t r = 0; r < 32; ++r) {
            if (fp32_native) ss << "  ld.global.f32 %gf" << r << ", [%cpu + " << (256 + r * 8) << "];\n";
            else             ss << "  ld.global.u64 %gf" << r << ", [%cpu + " << (256 + r * 8) << "];\n";
        }
    }

    // Top-Level Indirect Dispatch (unpacks param_row + jt_idx when has_out!)
    ss << "\nL_dispatch:\n"
       << "  add.u32 %chk, %chk, 1; and.b32 %w0, %chk, 4095; setp.ne.u32 %p0, %w0, 0; @%p0 bra L_disp_go;\n"
       << "  ld.global.u32 %w0, [%vm + " << offsetof(VmState, stop_gpu) << "];\n";
    if (use_mk) {
        ss << "  ld.global.u32 %w1, [%vm + " << offsetof(VmState, jit_swap_gpu) << "]; or.b32 %w0, %w0, %w1; setp.ne.u32 %p0, %w0, 0; @%p0 bra L_exit;\n"
           << "  ld.global.u32 %w0, [%vm + " << offsetof(VmState, jit_irq_wake) << "]; setp.ne.u32 %p0, %w0, 0; @%p0 bra " << bail_lbl << ";\n";
    } else {
        ss << "  ld.global.u32 %w1, [%vm + " << offsetof(VmState, jit_irq_wake) << "]; or.b32 %w0, %w0, %w1; setp.ne.u32 %p0, %w0, 0; @%p0 bra L_exit;\n";
    }
    ss << "  ld.global.u32 %w0, [%vm + " << offsetof(VmState, tlb_epoch) << "]; setp.ne.u32 %p0, %w0, %tep; @%p0 bra " << bail_lbl << ";\n"
       << "  ld.global.u32 %w0, [%vm + " << offsetof(VmState, jit_epoch) << "]; setp.ne.u32 %p0, %w0, %jep; @%p0 bra L_exit;\n"
       << "  setp.eq.u32 %p0, %priv, " << PRIV_M << "; @%p0 bra L_disp_go;\n"
       << "  and.b64 %t0, %sst, " << MSTATUS_SIE << "; setp.ne.u64 %p0, %t0, 0; setp.eq.or.u32 %p0, %priv, 0, %p0; @!%p0 bra L_disp_go;\n"
       << "  ld.global.u64 %t1, [%cpu + " << offsetof(CpuState, sie) << "]; setp.eq.u64 %p0, %t1, 0; @%p0 bra L_disp_go;\n"
       << "  ld.global.u32 %w0, [%cpu + " << offsetof(CpuState, pending_sip) << "]; cvt.u64.u32 %t2, %w0; and.b64 %t2, %t2, %t1; setp.ne.u64 %p0, %t2, 0; @%p0 bra " << bail_lbl << ";\n"
       << "  and.b64 %t2, %t1, " << IRQ_BIT_STIP << "; setp.eq.u64 %p0, %t2, 0; @%p0 bra L_disp_go;\n"
       << "  ld.global.u64 %t3, [%cpu + " << offsetof(CpuState, stimecmp) << "]; mov.u64 %t4, %globaltimer; ld.global.u64 %t5, [%vm + " << offsetof(VmState, boot_globaltimer_ns) << "]; sub.u64 %t4, %t4, %t5; ld.global.u32 %w0, [%vm + " << offsetof(VmState, time_shift) << "]; shr.u64 %t4, %t4, %w0; ld.global.u64 %t5, [%vm + " << offsetof(VmState, time_warp_ticks) << "]; add.u64 %t4, %t4, %t5; setp.ge.u64 %p0, %t4, %t3; @%p0 bra " << bail_lbl << ";\n"
       << "L_disp_go:\n"
       << "  @%p_bare mov.u64 %t4, %pc; @%p_bare bra L_disp_hash;\n"
       << "  and.b64 %vpg, %pc, 18446744073709547520; or.b64 %vpg_ctx, %vpg, %tlb_ctx;\n"
       << "  cvt.u32.u64 %w0, %pc; shr.u32 %w0, %w0, 12; shr.u32 %w1, %w0, 11; xor.b32 %w0, %w0, %w1; and.b32 %w0, %w0, %tlb_mask;\n"
       << "  shl.b32 %soff, %w0, 4; add.u32 %soff, %tlb_sbase, %soff; ld.shared.v2.u64 {%tag, %delta}, [%soff];\n"
       << "  and.b64 %chk64, %tag, 18446744073709551550; setp.ne.u64 %p0, %chk64, %vpg_ctx; @%p0 bra L_itlb_miss;\n"
       << "  add.u64 %t4, %pc, %delta; sub.u64 %t4, %t4, %ram_bias; bra L_disp_hash;\n"
       << "L_itlb_miss:\n"
       << "  mov.u64 %va, %pc; mov.u32 %w_acc, 0; mov.u32 %w_ret, 0; bra L_tlb_walk;\n"
       << "L_wret_0:\n"
       << "  setp.eq.u64 %p0, %w_tag, 2048; @%p0 bra " << bail_lbl << ";\n"
       << "  add.u64 %t4, %pc, %w_delta; sub.u64 %t4, %t4, %ram_bias;\n"
       << "L_disp_hash:\n";

    if (cfg.use_smem_ht) {
        // 2-way linear-probing SMEM s_ht (h and (h+1)&MASK) + Bare victim 4-way SMEM BTB!
        ss << "  sub.u64 %t0, %t4, " << PHYS_RAM_BASE << ";\n"
           << "  shr.u64 %t1, %t0, 1; shr.u64 %t2, %t0, 12; xor.b64 %t1, %t1, %t2;\n"
           << "  cvt.u32.u64 %w0, %t1; and.b32 %w0, %w0, " << SMEM_HT_MASK << ";\n"
           << "  shl.b32 %soff, %w0, 3; add.u32 %soff, %s_ht_base, %soff;\n"
           << "  ld.shared.u64 %t3, [%soff];\n";
        if (has_out) {
            ss << "  shr.u64 %t5, %t3, 28; shr.u64 %t6, %t0, 1; setp.eq.u64 %p0, %t5, %t6; @%p0 bra L_disp_ht_hit;\n"
               << "  add.u32 %w0, %w0, 1; and.b32 %w0, %w0, " << SMEM_HT_MASK << ";\n"
               << "  shl.b32 %soff, %w0, 3; add.u32 %soff, %s_ht_base, %soff; ld.shared.u64 %t3, [%soff];\n"
               << "  shr.u64 %t5, %t3, 28; setp.ne.u64 %p0, %t5, %t6; @%p0 bra L_disp_bare_vic;\n"
               << "L_disp_ht_hit:\n"
               << "  cvt.u32.u64 %w2, %t3; and.b32 %bid, %w2, 16383; setp.eq.u32 %p0, %bid, 0; @%p0 bra L_disp_bare_vic;\n"
               << "  shr.u32 %prow, %w2, 14; and.b32 %prow, %prow, 16383;\n"
               << "  shl.b32 %w2, %prow, 16; or.b32 %w2, %w2, %bid;\n"
               << "  mov.u64 %pic_va0, %pc; mov.u32 %pic_slot0, %w2;\n"
               << "  sub.u32 %bid, %bid, 1;\n"
               << "  @%p_bare bra L_jt_go; @!%p_pred bra L_jt_go; bra L_disp_btb_ins;\n"
               << "L_disp_bare_vic:\n"
               << "  and.pred %p0, %p_bare, %p_pred; @!%p0 bra L_disp_vram_ht;\n"
               << "  cvt.u32.u64 %w0, %pc; shr.u32 %w1, %w0, 2; shr.u32 %w2, %w0, 10; xor.b32 %w1, %w1, %w2; and.b32 %w1, %w1, 3;\n"
               << "  shl.b32 %soff, %w1, 6; add.u32 %soff, %soff, %spred;\n"
               << "  ld.shared.v2.u64 {%t0, %t1}, [%soff + " << PRED_BTB_OFF << "]; setp.eq.u64 %p0, %t0, %pc; @%p0 mov.u64 %t6, %t1; @%p0 bra L_disp_vic_hit;\n"
               << "  ld.shared.v2.u64 {%t0, %t1}, [%soff + " << (PRED_BTB_OFF + 16u) << "]; setp.eq.u64 %p0, %t0, %pc; @%p0 mov.u64 %t6, %t1; @%p0 bra L_disp_vic_hit;\n"
               << "  ld.shared.v2.u64 {%t0, %t1}, [%soff + " << (PRED_BTB_OFF + 32u) << "]; setp.eq.u64 %p0, %t0, %pc; @%p0 mov.u64 %t6, %t1; @%p0 bra L_disp_vic_hit;\n"
               << "  ld.shared.v2.u64 {%t0, %t1}, [%soff + " << (PRED_BTB_OFF + 48u) << "]; setp.ne.u64 %p0, %t0, %pc; @%p0 bra L_disp_vram_ht;\n"
               << "  mov.u64 %t6, %t1;\n"
               << "L_disp_vic_hit:\n"
               << "  cvt.u32.u64 %w2, %t6; setp.eq.u32 %p0, %w2, 0; @%p0 bra L_disp_vram_ht;\n"
               << "  mov.u64 %pic_va0, %pc; mov.u32 %pic_slot0, %w2;\n"
               << "  and.b32 %bid, %w2, 65535; sub.u32 %bid, %bid, 1; shr.u32 %prow, %w2, 16; bra L_jt_go;\n";
        } else {
            ss << "  shr.u64 %t5, %t3, 16; setp.eq.u64 %p0, %t5, %t0; @%p0 bra L_disp_ht_hit;\n"
               << "  add.u32 %w0, %w0, 1; and.b32 %w0, %w0, " << SMEM_HT_MASK << ";\n"
               << "  shl.b32 %soff, %w0, 3; add.u32 %soff, %s_ht_base, %soff; ld.shared.u64 %t3, [%soff];\n"
               << "  shr.u64 %t5, %t3, 16; setp.ne.u64 %p0, %t5, %t0; @%p0 bra L_disp_bare_vic;\n"
               << "L_disp_ht_hit:\n"
               << "  cvt.u32.u64 %w2, %t3; and.b32 %w2, %w2, 65535; setp.eq.u32 %p0, %w2, 0; @%p0 bra L_disp_bare_vic;\n"
               << "  mov.u64 %pic_va0, %pc; mov.u32 %pic_slot0, %w2;\n"
               << "  sub.u32 %bid, %w2, 1;\n"
               << "  @%p_bare bra L_jt_go; @!%p_pred bra L_jt_go; bra L_disp_btb_ins;\n"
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
               << "  sub.u32 %bid, %w2, 1; bra L_jt_go;\n";
        }
        ss << "L_disp_vram_ht:\n";
    }
    // Route VRAM JIT-table misses through L_miss_prof so indirect JALR targets
    // executed from Native SASS are always profiled at their true function entry PC!
    ss << "  ld.global.u32 %w0, [%vm + " << offsetof(VmState, jit_hash_mask) << "]; cvt.u64.u32 %t1, %w0;\n"
       << "  shr.u64 %t0, %t4, 1; and.b64 %t0, %t0, %t1; mul.lo.u64 %t0, %t0, " << sizeof(JitSlot) << "; add.u64 %t0, %jtbl, %t0;\n"
       << "  ld.global.u64 %t1, [%t0 + " << offsetof(JitSlot, phys_pc) << "]; setp.ne.u64 %p0, %t1, %t4; @%p0 bra L_miss_prof;\n"
       << "  ld.global.u32 %w0, [%t0 + " << offsetof(JitSlot, epoch) << "]; setp.ne.u32 %p0, %w0, %jep; @%p0 bra L_exit;\n"
       << "  ld.global.u32 %w2, [%t0 + " << offsetof(JitSlot, block_id) << "];\n";
    if (has_out) {
        ss << "  and.b32 %bid, %w2, 65535; shr.u32 %prow, %w2, 16;\n";
    } else {
        ss << "  mov.u32 %bid, %w2;\n";
    }
    ss << "  setp.eq.u32 %p0, %bid, 0; @%p0 bra L_miss_prof; sub.u32 %bid, %bid, 1;\n"
       << "  setp.ge.u32 %p0, %bid, " << oplan.jt_targets.size() << "; @%p0 bra " << bail_lbl << ";\n"
       << "  mov.u64 %pic_va0, %pc; mov.u32 %pic_slot0, %w2;\n"
       << "  @!%p_pred bra L_jt_go;\n"
       << "L_disp_btb_ins:\n";
    if (has_out) {
        ss << "  cvt.u32.u64 %w0, %pc; shr.u32 %w1, %w0, 2; shr.u32 %w3, %w0, 10; xor.b32 %w1, %w1, %w3; and.b32 %w1, %w1, 3;\n"
           << "  and.b32 %w3, %chk, 3; shl.b32 %soff, %w1, 6; shl.b32 %w3, %w3, 4; add.u32 %soff, %soff, %w3; add.u32 %soff, %soff, %spred;\n"
           << "  cvt.u64.u32 %t1, %w2; st.shared.v2.u64 [%soff + " << PRED_BTB_OFF << "], {%pc, %t1};\n";
    } else {
        ss << "  cvt.u32.u64 %w0, %pc; shr.u32 %w1, %w0, 2; shr.u32 %w3, %w0, 10; xor.b32 %w1, %w1, %w3; and.b32 %w1, %w1, 7;\n"
           << "  and.b32 %w3, %chk, 3; shl.b32 %soff, %w1, 5; shl.b32 %w3, %w3, 3; add.u32 %soff, %soff, %w3; add.u32 %soff, %soff, %spred;\n"
           << "  shl.b64 %t0, %pc, 16; cvt.u64.u32 %t1, %w2; or.b64 %t0, %t0, %t1;\n"
           << "  st.shared.u64 [%soff + " << PRED_BTB_OFF << "], %t0;\n";
    }

    ss << "L_jt_go:\n";
    // Adaptive Template PIC fast path when largest template captures >= 50% of outlined functions
    if (has_out && !oplan.templates.empty()) {
        size_t top_ti = 0;
        for (size_t ti = 1; ti < oplan.templates.size(); ++ti) {
            if (oplan.templates[ti].func_indices.size() > oplan.templates[top_ti].func_indices.size())
                top_ti = ti;
        }
        if (oplan.templates[top_ti].func_indices.size() * 2 >= oplan.outlined_funcs) {
            ss << "  setp.eq.u32 %p0, %bid, " << oplan.templates[top_ti].jt_idx
               << "; @%p0 bra L_tmpl_" << oplan.templates[top_ti].tmpl_id << "_0;\n";
        }
    }
    ss << "L_jt: .branchtargets ";
    for (size_t i = 0; i < oplan.jt_targets.size(); ++i) {
        if (i > 0) ss << ", ";
        uint32_t v = oplan.jt_targets[i];
        if (v & 0x40000000u) ss << "L_tmpl_" << (v & 0x3FFFFFFFu) << "_0";
        else                 ss << blbl(v);
    }
    ss << ";\n  brx.idx %bid, L_jt;\n\n";

    // Body (Templates + Leaf Epilogues + Fused Traps + OoO Blocks + Standard Blocks)
    ss << body_ss.str();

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
       << "  add.u32 %chk, %chk, 1; and.b32 %w0, %chk, 4095; setp.eq.u32 %p0, %w0, 0; @%p0 bra L_dispatch;\n";
    if (has_out) {
        ss << "  and.b32 %bid, %pic_slot0, 65535; sub.u32 %bid, %bid, 1; shr.u32 %prow, %pic_slot0, 16; bra L_jt_go;\n"
           << "L_jalr_btb:\n"
           << "  @%p_bare bra L_dispatch;\n"
           << "  @!%p_pred bra L_dispatch;\n"
           << "  cvt.u32.u64 %w0, %pc; shr.u32 %w1, %w0, 2; shr.u32 %w2, %w0, 10; xor.b32 %w1, %w1, %w2; and.b32 %w1, %w1, 3;\n"
           << "  shl.b32 %soff, %w1, 6; add.u32 %soff, %soff, %spred;\n"
           << "  ld.shared.v2.u64 {%t0, %t1}, [%soff + " << PRED_BTB_OFF << "]; setp.eq.u64 %p0, %t0, %pc; @%p0 mov.u64 %t6, %t1; @%p0 bra L_btb_hit;\n"
           << "  ld.shared.v2.u64 {%t0, %t1}, [%soff + " << (PRED_BTB_OFF + 16u) << "]; setp.eq.u64 %p0, %t0, %pc; @%p0 mov.u64 %t6, %t1; @%p0 bra L_btb_hit;\n"
           << "  ld.shared.v2.u64 {%t0, %t1}, [%soff + " << (PRED_BTB_OFF + 32u) << "]; setp.eq.u64 %p0, %t0, %pc; @%p0 mov.u64 %t6, %t1; @%p0 bra L_btb_hit;\n"
           << "  ld.shared.v2.u64 {%t0, %t1}, [%soff + " << (PRED_BTB_OFF + 48u) << "]; setp.ne.u64 %p0, %t0, %pc; @%p0 bra L_dispatch;\n"
           << "  mov.u64 %t6, %t1;\n"
           << "L_btb_hit:\n"
           << "  cvt.u32.u64 %w2, %t6; setp.eq.u32 %p0, %w2, 0; @%p0 bra L_dispatch;\n"
           << "  mov.u64 %pic_va0, %pc; mov.u32 %pic_slot0, %w2;\n"
           << "  add.u32 %chk, %chk, 1; and.b32 %w0, %chk, 4095; setp.eq.u32 %p0, %w0, 0; @%p0 bra L_dispatch;\n"
           << "  and.b32 %bid, %w2, 65535; sub.u32 %bid, %bid, 1; shr.u32 %prow, %w2, 16; bra L_jt_go;\n\n";
    } else {
        ss << "  sub.u32 %bid, %pic_slot0, 1; bra L_jt_go;\n"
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
    }

    // Cold stubs
    ss << cold_mem_ss.str() << "\n" << cold_bail_ss.str() << "\n";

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
                    if (it != reg.pc_to_bid.end() &&
                        (it->second >= oplan.bid_to_tmpl.size() || (oplan.bid_to_tmpl[it->second] < 0 && !oplan.bid_omitted[it->second]))) {
                        uint32_t cbid = (it->second < oplan.canon_id.size()) ? oplan.canon_id[it->second] : it->second;
                        bool same_page = ((hbb.start_pc & ~0xFFFULL) == (tgt_phys & ~0xFFFULL));
                        if (same_page) ss << "  bra " << blbl(cbid) << ";\n";
                        else           apex::emit_sv39_xpage_chain_ptx(ss, tgt_phys, blbl(cbid), "L_dispatch");
                    } else {
                        ss << "  bra L_dispatch;\n";
                    }
                });
        }
    }

    // Inline Zero-Call Sv39/Sv48/Bare + 256B Fine SMC + Framebuffer Walker (identical to mainline!)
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
       << "  sub.u64 %w_pa, %va, " << PHYS_RAM_BASE << "; setp.ge.u64 %p0, %w_pa, %rsz; @%p0 bra L_wk_fail;\n"
       << "  and.b64 %w_rpage, %w_pa, 18446744073709547520; bra L_wk_smc;\n"
       << "L_wk_paging:\n"
       << "  setp.eq.u32 %p0, %w_mode, 8; @%p0 bra L_wk_sv39; setp.eq.u32 %p0, %w_mode, 9; @%p0 bra L_wk_sv48; bra L_wk_fail;\n"
       << "L_wk_sv39:\n"
       << "  shl.b64 %t0, %va, 25; shr.s64 %t0, %t0, 25; setp.ne.u64 %p0, %t0, %va; @%p0 bra L_wk_fail; mov.u32 %w_lvl, 2; bra L_wk_init;\n"
       << "L_wk_sv48:\n"
       << "  shl.b64 %t0, %va, 16; shr.s64 %t0, %t0, 16; setp.ne.u64 %p0, %t0, %va; @%p0 bra L_wk_fail; mov.u32 %w_lvl, 3;\n"
       << "L_wk_init:\n  mov.u64 %w_a, %satp_root;\nL_wk_loop:\n"
       << "  mul.lo.u32 %w_sh, %w_lvl, 9; add.u32 %w_sh, %w_sh, 12; shr.u64 %t0, %va, %w_sh; and.b64 %t0, %t0, 511;\n"
       << "  shl.b64 %t0, %t0, 3; add.u64 %t1, %w_a, %t0; setp.lt.u64 %p0, %t1, " << PHYS_RAM_BASE << "; @%p0 bra L_wk_fail;\n"
       << "  sub.u64 %t2, %t1, " << PHYS_RAM_BASE << "; add.u64 %t3, %t2, 8; setp.gt.u64 %p0, %t3, %rsz; @%p0 bra L_wk_fail;\n"
       << "  add.u64 %t3, %ram, %t2; ld.global.u64 %w_pte, [%t3];\n"
       << "  and.b64 %t0, %w_pte, 1; setp.eq.u64 %p0, %t0, 0; @%p0 bra L_wk_fail;\n"
       << "  and.b64 %t0, %w_pte, 6; setp.eq.u64 %p0, %t0, 4; @%p0 bra L_wk_fail;\n"
       << "  and.b64 %t0, %w_pte, 10; setp.ne.u64 %p0, %t0, 0; @%p0 bra L_wk_leaf;\n"
       << "  setp.eq.u32 %p0, %w_lvl, 0; @%p0 bra L_wk_fail; and.b64 %t0, %w_pte, 208; setp.ne.u64 %p0, %t0, 0; @%p0 bra L_wk_fail;\n"
       << "  shr.u64 %w_a, %w_pte, 10; and.b64 %w_a, %w_a, 17592186044415; shl.b64 %w_a, %w_a, 12; sub.u32 %w_lvl, %w_lvl, 1; bra L_wk_loop;\n"
       << "L_wk_leaf:\n"
       << "  and.b64 %t0, %w_pte, 16; setp.ne.u64 %p1, %t0, 0; setp.eq.u32 %p0, %priv, 0; @!%p0 bra L_wk_chk_s; @!%p1 bra L_wk_fail; bra L_wk_chk_perm;\n"
       << "L_wk_chk_s:\n"
       << "  @!%p1 bra L_wk_chk_perm; setp.eq.u32 %p0, %w_acc, 0; @%p0 bra L_wk_fail; and.b64 %t0, %sst, " << MSTATUS_SUM << "; setp.eq.u64 %p0, %t0, 0; @%p0 bra L_wk_fail;\n"
       << "L_wk_chk_perm:\n"
       << "  setp.eq.u32 %p0, %w_acc, 0; @%p0 bra L_wk_p0; setp.eq.u32 %p0, %w_acc, 1; @%p0 bra L_wk_p1;\n"
       << "  and.b64 %t0, %w_pte, 4; setp.eq.u64 %p0, %t0, 0; @%p0 bra L_wk_fail; bra L_wk_chk_ad;\n"
       << "L_wk_p0:\n  and.b64 %t0, %w_pte, 8; setp.eq.u64 %p0, %t0, 0; @%p0 bra L_wk_fail; bra L_wk_chk_ad;\n"
       << "L_wk_p1:\n  and.b64 %t0, %w_pte, 2; setp.ne.u64 %p0, %t0, 0; @%p0 bra L_wk_chk_ad; and.b64 %t0, %sst, " << MSTATUS_MXR << "; setp.eq.u64 %p0, %t0, 0; @%p0 bra L_wk_fail; and.b64 %t0, %w_pte, 8; setp.eq.u64 %p0, %t0, 0; @%p0 bra L_wk_fail;\n"
       << "L_wk_chk_ad:\n  and.b64 %t0, %w_pte, 64; setp.eq.u64 %p0, %t0, 0; @%p0 bra L_wk_fail; setp.ne.u32 %p0, %w_acc, 2; @%p0 bra L_wk_pa; and.b64 %t0, %w_pte, 128; setp.eq.u64 %p0, %t0, 0; @%p0 bra L_wk_fail;\n"
       << "L_wk_pa:\n  shr.u64 %t0, %w_pte, 10; and.b64 %t0, %t0, 17592186044415; setp.eq.u32 %p0, %w_lvl, 0; @%p0 bra L_wk_l0;\n"
       << "  mul.lo.u32 %w0, %w_lvl, 9; mov.u64 %t1, 1; shl.b64 %t1, %t1, %w0; sub.u64 %t1, %t1, 1; and.b64 %t2, %t0, %t1; setp.ne.u64 %p0, %t2, 0; @%p0 bra L_wk_fail;\n"
       << "  shr.u64 %t2, %va, 12; and.b64 %t2, %t2, %t1; or.b64 %t0, %t0, %t2;\n"
       << "L_wk_l0:\n  shl.b64 %w_pa, %t0, 12; setp.lt.u64 %p0, %w_pa, " << PHYS_RAM_BASE << "; @%p0 bra L_wk_chk_fb;\n"
       << "  sub.u64 %w_rpage, %w_pa, " << PHYS_RAM_BASE << "; add.u64 %t1, %w_rpage, 4096; setp.gt.u64 %p0, %t1, %rsz; @%p0 bra L_wk_fail; bra L_wk_smc;\n"
       << "L_wk_chk_fb:\n  setp.eq.u32 %p0, %w_acc, 0; @%p0 bra L_wk_fail; setp.lt.u64 %p0, %w_pa, " << PHYS_FB_BASE << "; @%p0 bra L_wk_fail;\n"
       << "  sub.u64 %t1, %w_pa, " << PHYS_FB_BASE << "; ld.global.u64 %t2, [%vm + " << offsetof(VmState, fb) << "]; setp.eq.u64 %p0, %t2, 0; @%p0 bra L_wk_fail;\n"
       << "  ld.global.u32 %w0, [%vm + " << offsetof(VmState, fb_width) << "]; ld.global.u32 %w1, [%vm + " << offsetof(VmState, fb_height) << "]; mul.wide.u32 %t3, %w0, %w1; shl.b64 %t3, %t3, 2; add.u64 %t4, %t1, 4096; setp.gt.u64 %p0, %t4, %t3; @%p0 bra L_wk_fail;\n"
       << "  setp.eq.u32 %p0, %w_acc, 2; @%p0 st.global.u32 [%vm + " << offsetof(VmState, fb_dirty_gpu) << "], 1;\n"
       << "  and.b64 %t0, %va, 18446744073709547520; or.b64 %w_tag, %t0, %tlb_ctx;\n"
       << "  and.b64 %t3, %w_pte, 4; setp.ne.u64 %p2, %t3, 0; @!%p_bare and.b64 %t3, %w_pte, 128; @!%p_bare setp.ne.and.u64 %p2, %t3, 0, %p2;\n"
       << "  selp.u64 %t3, 0, 1, %p2; or.b64 %w_tag, %w_tag, %t3; or.b64 %w_tag, %w_tag, 2; add.u64 %w_delta, %t2, %t1; sub.u64 %w_delta, %w_delta, %t0; bra L_wk_store;\n"
       << "L_wk_smc:\n  and.b64 %t0, %w_pte, 4; setp.ne.u64 %p2, %t0, 0; @!%p2 bra L_wk_build_tag;\n"
       << "  @!%p_bare and.b64 %t0, %w_pte, 128; @!%p_bare setp.ne.and.u64 %p2, %t0, 0, %p2; @!%p2 bra L_wk_build_tag;\n"
       << "  setp.eq.u64 %p0, %bmap, 0; @%p0 bra L_wk_build_tag;\n"
       << "  shr.u64 %t0, %w_rpage, 12; shr.u64 %t1, %t0, 1; shl.b64 %t1, %t1, 2; add.u64 %t1, %bmap, %t1;\n"
       << "  ld.global.u32 %w0, [%t1]; cvt.u32.u64 %w1, %t0; and.b32 %w1, %w1, 1; shl.b32 %w1, %w1, 4; shr.u32 %w0, %w0, %w1; and.b32 %w0, %w0, 65535; setp.eq.u32 %p0, %w0, 0; @%p0 bra L_wk_build_tag;\n"
       << "  setp.ne.u32 %p2, %w0, %w0; setp.ne.u32 %p0, %w_acc, 2; @%p0 bra L_wk_build_tag;\n"
       << "  cvt.u32.u64 %w2, %va; shr.u32 %w2, %w2, 8; and.b32 %w2, %w2, 15; shr.u32 %w0, %w0, %w2; and.b32 %w0, %w0, 1; setp.ne.u32 %p0, %w0, 0; @%p0 bra L_wk_fail;\n"
       << "L_wk_build_tag:\n  and.b64 %t0, %va, 18446744073709547520; or.b64 %w_tag, %t0, %tlb_ctx;\n"
       << "  selp.u64 %t1, 0, 1, %p2; or.b64 %w_tag, %w_tag, %t1; and.b64 %t1, %w_pte, 8; setp.ne.u64 %p3, %t1, 0; selp.u64 %t1, 0, 2, %p3; or.b64 %w_tag, %w_tag, %t1;\n"
       << "  and.b64 %t1, %w_pte, 2; setp.ne.u64 %p4, %t1, 0; and.b64 %t2, %sst, " << MSTATUS_MXR << "; setp.ne.and.u64 %p5, %t2, 0, %p3; or.pred %p4, %p4, %p5;\n"
       << "  selp.u64 %t1, 0, 64, %p4; or.b64 %w_tag, %w_tag, %t1; add.u64 %w_delta, %ram, %w_rpage; sub.u64 %w_delta, %w_delta, %t0;\n"
       << "L_wk_store:\n";
    if (enable_skewed_smem) {
        apex::warp_dtlb::emit_skewed_victim_store_ptx(ss, "L_wk_", enable_wdtlb);
    } else {
        ss << "  cvt.u32.u64 %w0, %va; shr.u32 %w0, %w0, 12; shr.u32 %w1, %w0, 11; xor.b32 %w0, %w0, %w1; and.b32 %w0, %w0, %tlb_mask;\n"
           << "  shl.b32 %soff, %w0, 4; add.u32 %soff, %tlb_sbase, %soff; st.shared.v2.u64 [%soff], {%w_tag, %w_delta};\n";
    }
    apex::emit_l2_tlb_write_through_ptx(ss, "L_wk_wt_skip");
    ss << "  bra L_wk_ret;\n"
       << "L_wk_fail:\n  mov.u64 %w_tag, 2048; mov.u64 %w_delta, 0;\nL_wk_ret:\n";

    if (next_wret_id > 2) {
        ss << "L_wret_jt: .branchtargets L_wret_0";
        for (uint32_t k = 1; k < next_wret_id; ++k) ss << ", L_wret_" << k;
        ss << ";\n  brx.idx %w_ret, L_wret_jt;\n\n";
    } else if (next_wret_id == 2) {
        ss << "  setp.eq.u32 %p0, %w_ret, 0; @%p0 bra L_wret_0;\n"
           << "  bra L_wret_1;\n\n";
    } else {
        ss << "  bra L_wret_0;\n\n";
    }

    // Cold JIT-dispatch miss profiler: submits true entry PC %t4 on indirect-call misses, then enters bail_lbl ( Megakernel or L_exit)!
    ss << "L_miss_prof:\n"
       << "  cvt.u64.u32 %t0, %w_insns; or.b64 %t0, %t0, %tot_insns; setp.eq.u64 %p0, %t0, 0; @%p0 bra " << bail_lbl << ";\n"
       << "  ld.global.u64 %t0, [%vm + " << offsetof(VmState, prof_counts) << "]; setp.eq.u64 %p0, %t0, 0; @%p0 bra " << bail_lbl << ";\n"
       << "  ld.global.u32 %w0, [%vm + " << offsetof(VmState, jit_hash_mask) << "]; cvt.u64.u32 %t2, %w0;\n"
       << "  shr.u64 %t1, %t4, 1; and.b64 %t1, %t1, %t2; shl.b64 %t1, %t1, 2; add.u64 %t0, %t0, %t1;\n"
       << "  atom.global.add.u32 %w0, [%t0], 1; add.u32 %w0, %w0, 1;\n"
       << "  ld.global.u32 %w1, [%vm + " << offsetof(VmState, jit_hot_thresh) << "];\n"
       << "  setp.eq.u32 %p0, %w0, %w1; setp.gt.u32 %p1, %w0, %w1; and.b32 %w2, %w0, 4095; setp.eq.and.u32 %p1, %w2, 0, %p1;\n"
       << "  or.pred %p0, %p0, %p1; @!%p0 bra " << bail_lbl << ";\n"
       << "  ld.global.u64 %t2, [%vm + " << offsetof(VmState, bridge) << "]; setp.eq.u64 %p0, %t2, 0; @%p0 bra " << bail_lbl << ";\n"
       << "  add.u64 %t3, %t2, " << offsetof(HostBridge, hot_queue_tail) << ";\n"
       << "  atom.sys.global.add.u32 %w1, [%t3], 1;\n"
       << "  ld.global.cv.u32 %w2, [%t2 + " << offsetof(HostBridge, hot_queue_head) << "];\n"
       << "  sub.u32 %w3, %w1, %w2; setp.ge.u32 %p0, %w3, " << (HOT_QUEUE_SIZE - 1u) << "; @%p0 bra " << bail_lbl << ";\n"
       << "  and.b32 %w1, %w1, " << (HOT_QUEUE_SIZE - 1u) << "; mul.wide.u32 %t1, %w1, 8;\n"
       << "  add.u64 %t1, %t2, %t1; st.global.wt.u64 [%t1 + " << offsetof(HostBridge, hot_queue_pcs) << "], %t4;\n"
       << "  membar.sys;\n";
    if (!use_mk) ss << "  bra L_exit;\n\n";

    // In-Kernel Persistent Megakernel Fallback Trampoline (MIMD only!)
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
            if (gpr_mask & (1u << r)) ss << "  st.shared.u64 [%w7 + " << (r * 8) << "], %gx" << r << ";\n";
            else                      ss << "  ld.global.u64 %t0, [%cpu + " << (r * 8) << "]; st.shared.u64 [%w7 + " << (r * 8) << "], %t0;\n";
        }
        if (reg_csrs) {
            ss << "  st.global.u32 [%cpu + " << offsetof(CpuState, priv) << "], %priv;\n"
               << "  st.global.u32 [%cpu + " << offsetof(CpuState, lr_size) << "], %lr_sz;\n"
               << "  st.global.u64 [%cpu + " << offsetof(CpuState, sstatus) << "], %sst;\n"
               << "  st.global.u64 [%cpu + " << offsetof(CpuState, stvec) << "], %c_stvec;\n"
               << "  st.global.u64 [%cpu + " << offsetof(CpuState, sscratch) << "], %c_sscratch;\n"
               << "  st.global.u64 [%cpu + " << offsetof(CpuState, sepc) << "], %c_sepc;\n"
               << "  st.global.u64 [%cpu + " << offsetof(CpuState, scause) << "], %c_scause;\n"
               << "  st.global.u64 [%cpu + " << offsetof(CpuState, stval) << "], %c_stval;\n"
               << "  ld.global.u64 %t0, [%cpu + " << offsetof(CpuState, traps) << "]; add.u64 %t0, %t0, %c_traps; st.global.u64 [%cpu + " << offsetof(CpuState, traps) << "], %t0; mov.u64 %c_traps, 0;\n";
        }
        if (use_fp) {
            for (uint32_t r = 0; r < 32; ++r) {
                if (fp32_native) ss << "  mov.b32 %w0, %gf" << r << "; cvt.u64.u32 %t0, %w0; or.b64 %t0, %t0, 18446744069414584320; st.global.u64 [%cpu + " << (256 + r * 8) << "], %t0;\n";
                else             ss << "  st.global.u64 [%cpu + " << (256 + r * 8) << "], %gf" << r << ";\n";
            }
            ss << "  setp.eq.u32 %p0, %fp_dirty, 0; @%p0 bra L_mk_fp_cl;\n"
               << "  or.b64 %sst, %sst, " << ((3ULL << MSTATUS_FS_SHIFT) | MSTATUS_SD) << ";\n"
               << "  st.global.u64 [%cpu + " << offsetof(CpuState, sstatus) << "], %sst; mov.u32 %fp_dirty, 0;\nL_mk_fp_cl:\n";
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
            if (!(gpr_mask & (1u << r))) ss << "  ld.shared.u64 %t0, [%w7 + " << (r * 8) << "]; st.global.u64 [%cpu + " << (r * 8) << "], %t0;\n";
        }
        ss << "  cvt.u32.u64 %w0, %t7; and.b32 %w1, %w0, 1073741823; shr.u32 %w2, %w0, 30;\n"
           << "  setp.eq.u32 %p0, %w2, 0; setp.ge.or.u32 %p0, %w1, %rem, %p0; @%p0 bra L_mk_bail_exit;\n"
           << "  sub.u32 %rem, %rem, %w1;\n";
        for (uint32_t r = 1; r < 32; ++r) {
            if (gpr_mask & (1u << r)) ss << "  ld.shared.u64 %gx" << r << ", [%w7 + " << (r * 8) << "];\n";
        }
        if (reg_csrs) {
            ss << "  ld.global.u32 %priv,       [%cpu + " << offsetof(CpuState, priv) << "];\n"
               << "  ld.global.u32 %lr_sz,      [%cpu + " << offsetof(CpuState, lr_size) << "];\n"
               << "  ld.global.u64 %sst,        [%cpu + " << offsetof(CpuState, sstatus) << "];\n"
               << "  ld.global.u64 %c_stvec,    [%cpu + " << offsetof(CpuState, stvec) << "];\n"
               << "  ld.global.u64 %c_sscratch, [%cpu + " << offsetof(CpuState, sscratch) << "];\n"
               << "  ld.global.u64 %c_sepc,     [%cpu + " << offsetof(CpuState, sepc) << "];\n"
               << "  ld.global.u64 %c_scause,   [%cpu + " << offsetof(CpuState, scause) << "];\n"
               << "  ld.global.u64 %c_stval,    [%cpu + " << offsetof(CpuState, stval) << "];\n";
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
        ss << "  ld.global.u32 %tep,  [%vm + " << offsetof(VmState, tlb_epoch) << "];\n"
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
            if (gpr_mask & (1u << r)) ss << "  ld.shared.u64 %t0, [%w7 + " << (r * 8) << "]; st.global.u64 [%cpu + " << (r * 8) << "], %t0;\n";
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
            apex::subwarp::emit_subwarp_worker_engine_ptx(ss, reg, sw_plan, true, false);
        }
    }

    // Clean Exit & Architectural Writeback (including register-resident S-CSRs!)
    ss << "L_exit:\n";
    for (uint32_t r = 1; r < 32; ++r)
        if (gpr_mask & (1u << r)) ss << "  st.global.u64 [%cpu + " << (r * 8) << "], %gx" << r << ";\n";
    if (reg_csrs) {
        ss << "  st.global.u32 [%cpu + " << offsetof(CpuState, priv) << "], %priv;\n"
           << "  st.global.u32 [%cpu + " << offsetof(CpuState, lr_size) << "], %lr_sz;\n"
           << "  st.global.u64 [%cpu + " << offsetof(CpuState, sstatus) << "], %sst;\n"
           << "  st.global.u64 [%cpu + " << offsetof(CpuState, stvec) << "], %c_stvec;\n"
           << "  st.global.u64 [%cpu + " << offsetof(CpuState, sscratch) << "], %c_sscratch;\n"
           << "  st.global.u64 [%cpu + " << offsetof(CpuState, sepc) << "], %c_sepc;\n"
           << "  st.global.u64 [%cpu + " << offsetof(CpuState, scause) << "], %c_scause;\n"
           << "  st.global.u64 [%cpu + " << offsetof(CpuState, stval) << "], %c_stval;\n"
           << "  ld.global.u64 %t0, [%cpu + " << offsetof(CpuState, traps) << "]; add.u64 %t0, %t0, %c_traps; st.global.u64 [%cpu + " << offsetof(CpuState, traps) << "], %t0;\n";
    }
    if (use_fp) {
        for (uint32_t r = 0; r < 32; ++r) {
            if (fp32_native) ss << "  mov.b32 %w0, %gf" << r << "; cvt.u64.u32 %t0, %w0; or.b64 %t0, %t0, 18446744069414584320; st.global.u64 [%cpu + " << (256 + r * 8) << "], %t0;\n";
            else             ss << "  st.global.u64 [%cpu + " << (256 + r * 8) << "], %gf" << r << ";\n";
        }
        ss << "  setp.eq.u32 %p0, %fp_dirty, 0; @%p0 bra L_skip_fpd;\n"
           << "  or.b64 %sst, %sst, " << ((3ULL << MSTATUS_FS_SHIFT) | MSTATUS_SD) << ";\n"
           << "  st.global.u64 [%cpu + " << offsetof(CpuState, sstatus) << "], %sst;\nL_skip_fpd:\n";
    }
    ss << "L_exit_tail:\n"
       << "  st.global.u64 [%cpu + " << offsetof(CpuState, pc) << "], %pc;\n"
       << "  cvt.u64.u32 %t1, %w_insns; add.u64 %tot_insns, %tot_insns, %t1;\n"
       << "  ld.global.u64 %t0, [%cpu + " << offsetof(CpuState, instret)   << "]; add.u64 %t0, %t0, %tot_insns; st.global.u64 [%cpu + " << offsetof(CpuState, instret)   << "], %t0;\n"
       << "  ld.global.u64 %t0, [%cpu + " << offsetof(CpuState, cycles)    << "]; add.u64 %t0, %t0, %tot_insns; st.global.u64 [%cpu + " << offsetof(CpuState, cycles)    << "], %t0;\n"
       << "  ld.global.u64 %t0, [%cpu + " << offsetof(CpuState, jit_insts) << "]; add.u64 %t0, %t0, %tot_insns; st.global.u64 [%cpu + " << offsetof(CpuState, jit_insts) << "], %t0;\n";
    if (enable_warp_workers) {
        ss << "  @%p_wt_en st.shared.u64 [%wtbase + 0], %rz;\n"
           << "  @%p_wt_en bar.warp.sync 0xffffffff;\n";
    }
    if (use_mk && use_fp) {
        ss << "  bra L_early_ret;\n"
           << "L_early_ret_bridge:\n"
           << "  setp.eq.u32 %p0, %lane, 0; setp.ne.or.u32 %p0, %simt, 0, %p0; @!%p0 bra L_early_ret;\n"
           << "  st.global.u32 [%cpu + " << offsetof(CpuState, fb_need_bridge) << "], 1;\n"
           << "  ld.global.u64 %t0, [%vm + " << offsetof(VmState, bridge) << "];\n"
           << "  setp.ne.u64 %p0, %t0, 0; @%p0 st.global.wt.u32 [%t0 + " << offsetof(HostBridge, fb_need_bridge) << "], 1;\n";
    }
    ss << "L_early_ret:\n";
    if (cfg.use_helper_warp) {
        // Always gate s_done atomic on lane 0 because all 32 MIMD lanes stay converged until L_hart_ready!
        ss << "  setp.ne.u32 %p0, %use_hlp, 0; setp.eq.and.u32 %p0, %rctaid, 0, %p0; setp.eq.and.u32 %p0, %simt, 0, %p0;\n"
           << "  setp.eq.and.u32 %p0, %lane, 0, %p0;\n"
           << "  add.u32 %w1, %s_dyn_base, " << s_done_off << "; @%p0 atom.shared.add.u32 %w0, [%w1], 1;\n";
    }
    ss << "  ret;\n}\n";
    return ss.str();
}

} // namespace r3
} // namespace apex
