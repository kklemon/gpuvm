#pragma once
// ============================================================================
// General-Purpose RV64GC Loop Unrolling, Trip-Count Hoisting,
//        Algebraic Recurrence Composition, Reduction Splitting,
//        Same-Page Strided Memory Burst & Diamond-Latch Optimizer
// ============================================================================
// 100% general-purpose compiler pass operating purely on decoded RV64GC
// basic blocks & SSA dataflow. ZERO hardcoded PCs, ZERO symbol inspection,
// 100% bit-exact RV64GC + Sv39/Sv48 + 256B-SMC + SMP (1..4,096 cores).

#include "apex_cfg.hpp"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <map>
#include <sstream>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

namespace apex {
namespace loop_opt {

using namespace gpuvm;

// ----------------------------------------------------------------------------
// Emitter Environment Adapter (shared cleanly by R3-Flat, Flat, Macro-Shard)
// ----------------------------------------------------------------------------
struct EmitTargetEnv {
    bool is_macro_shard = false; // true: macro_shard (L_sh_ret / L_sh_bail, no %tep, no %l0_rtag/wtag)
    bool has_l0_cache   = true;  // true: R3-Flat & Flat have %l0_rtag/%l0_wtag
    bool fp32_native    = false; // true: %gf<r> is .f32
    const char* exit_budget_lbl = "L_exit";
    const char* exit_irq_lbl    = "L_exit";
};

struct LoopOptStats {
    uint32_t self_loops_opt      = 0;
    uint32_t counted_loops       = 0;
    uint32_t affine_collapsed    = 0;
    uint32_t affine_parallel     = 0;
    uint32_t reductions_split    = 0;
    uint32_t strided_mem_loops   = 0;
    uint32_t diamond_latch_loops = 0;
};

// ----------------------------------------------------------------------------
// Section 1: Lightweight SSA IR for Single-Block Self-Loop Analysis & Unroll
// ----------------------------------------------------------------------------
enum LpOp : uint8_t {
    LP_NOP = 0,
    LP_CONST_U64,
    LP_READ_GPR,
    LP_READ_FPR,
    LP_PC_REL,      // %pc + imm_i64 (constant inside self-loop!)
    // 64-bit integer ALU
    LP_ADD64, LP_SUB64, LP_AND64, LP_OR64, LP_XOR64,
    LP_SHL64, LP_SRL64, LP_SRA64,
    LP_SLT64, LP_SLTU64,
    LP_MUL64, LP_MULH64, LP_MULHSU64, LP_MULHU64,
    // 32-bit sign-extended ALU (*W)
    LP_ADD32, LP_SUB32, LP_SHL32, LP_SRL32, LP_SRA32, LP_MUL32,
    // FP32 (only when fp32_native)
    LP_FADD_S, LP_FSUB_S, LP_FMUL_S, LP_FDIV_S, LP_FSQRT_S,
    LP_FMA_S, LP_FMSUB_S, LP_FNMSUB_S, LP_FNMADD_S,
    LP_FSGNJ_S, LP_FSGNJN_S, LP_FSGNJX_S,
    // Memory (strided / invariant base)
    LP_LOAD_INT,    // imm_u32 = f3 (0..6), a[0]=base_ssa, imm_i64=off
    LP_STORE_INT,   // imm_u32 = f3 (0..3), a[0]=base_ssa, a[1]=val_ssa, imm_i64=off
    LP_LOAD_F32,    // a[0]=base_ssa, imm_i64=off
    LP_STORE_F32    // a[0]=base_ssa, a[1]=val_ssa, imm_i64=off
};

struct LpNode {
    int32_t  id = -1;
    LpOp     op = LP_NOP;
    bool     is_fp = false;
    int32_t  a[3] = {-1, -1, -1};
    uint8_t  nargs = 0;
    uint64_t imm_u64 = 0;
    int64_t  imm_i64 = 0;
    uint32_t imm_u32 = 0; // gpr/fpr idx, f3, or rm
    int32_t  mem_grp = -1;
    int64_t  mem_rel_off = 0; // offset relative to group's base_0 + min_off
};

static inline bool lp_is_load(LpOp op)  { return op == LP_LOAD_INT || op == LP_LOAD_F32; }
static inline bool lp_is_store(LpOp op) { return op == LP_STORE_INT || op == LP_STORE_F32; }
static inline bool lp_is_mem(LpOp op)   { return lp_is_load(op) || lp_is_store(op); }

static inline const char* lp_fp_rm(uint32_t f3) {
    switch (f3) {
        case 0: return "rn";
        case 1: return "rz";
        case 2: return "rm";
        case 3: return "rp";
        default: return "rn"; // rm == 7 already guarded == 0 in prologue
    }
}

static inline bool is_pow2_u64(uint64_t v) { return v != 0 && (v & (v - 1ULL)) == 0; }
static inline uint32_t log2_pow2_u64(uint64_t v) {
    uint32_t s = 0;
    while (v > 1ULL) { v >>= 1; s++; }
    return s;
}
static inline uint32_t ceil_log2_u32(uint32_t v) {
    uint32_t s = 0, p = 1;
    while (p < v) { p <<= 1; s++; }
    return s;
}

// ----------------------------------------------------------------------------
// Induction Variable, Branch Bound, Algebraic Recurrence, Reduction, Memory
// ----------------------------------------------------------------------------
struct IvVar {
    uint32_t gpr      = 0;
    int64_t  step     = 0;     // nonzero constant step
    bool     is_32bit = false; // true if updated via ADDIW / ADDW (sext32)
    int32_t  new_node = -1;
};

enum BranchRel : uint8_t {
    BR_EQ = 0, BR_NE = 1, BR_LT = 2, BR_GE = 3, BR_LTU = 4, BR_GEU = 5,
    BR_GT = 6, BR_LE = 7, BR_GTU = 8, BR_LEU = 9 // normalized swapped forms
};

static inline BranchRel f3_to_brel(uint32_t f3) {
    switch (f3) {
        case 0: return BR_EQ;
        case 1: return BR_NE;
        case 4: return BR_LT;
        case 5: return BR_GE;
        case 6: return BR_LTU;
        case 7: return BR_GEU;
        default: return BR_EQ;
    }
}

static inline BranchRel swap_brel(BranchRel r) {
    switch (r) {
        case BR_EQ:  return BR_EQ;
        case BR_NE:  return BR_NE;
        case BR_LT:  return BR_GT;
        case BR_GE:  return BR_LE;
        case BR_LTU: return BR_GTU;
        case BR_GEU: return BR_LEU;
        case BR_GT:  return BR_LT;
        case BR_LE:  return BR_GE;
        case BR_GTU: return BR_LTU;
        case BR_LEU: return BR_GEU;
    }
    return BR_EQ;
}

struct CountedBound {
    bool      valid       = false;
    uint32_t  iv_gpr      = 0;
    int64_t   step        = 0;
    bool      iv_is_32bit = false;
    bool      cmp_on_new  = true; // true: compares post-update iv; false: pre-update iv
    BranchRel rel         = BR_NE;
    bool      lim_is_const = false;
    uint64_t  lim_const   = 0;
    uint32_t  lim_gpr     = 0;    // valid when !lim_is_const
};

// Lightweight Loop-Invariant Expression for Algebraic Recurrence Coefficients
struct InvExpr {
    enum Kind : uint8_t { IE_ZERO = 0, IE_CONST, IE_GPR, IE_NODE } kind = IE_ZERO;
    uint64_t cval = 0;
    uint32_t gpr  = 0;
    int32_t  nid  = -1; // references an invariant LpNode in SelfLoopPlan::nodes
};

struct AffRec {
    uint32_t gpr       = 0;
    bool     is_32bit  = false;
    bool     has_a     = false; // multiplier A (if !has_a, A == 1)
    bool     a_is_const = true;
    uint64_t a_const   = 1;
    int32_t  a_node    = -1;    // invariant LpNode for A (if !a_is_const)

    bool     has_c     = false; // linear IV term C * iv_t
    uint32_t c_iv_gpr  = 0;
    int64_t  c_iv_step = 0;
    bool     c_is_const = true;
    uint64_t c_const   = 0;
    int32_t  c_node    = -1;

    bool     has_d     = false; // additive term D
    bool     d_is_const = true;
    uint64_t d_const   = 0;
    int32_t  d_node    = -1;

    bool     standalone = false; // true: nothing else in loop reads gpr -> collapse K steps to O(1)!
    bool     parallel   = false; // true: other ops read gpr -> expand x_1..x_K in parallel!
};

enum RedKind : uint8_t { RED_NONE = 0, RED_ADD64, RED_XOR64, RED_OR64, RED_AND64, RED_ADD32 };

struct RedVar {
    uint32_t gpr      = 0;
    RedKind  kind     = RED_NONE;
    int32_t  rhs_node = -1; // SSA node computing per-iteration contribution (independent of gpr!)
};

struct StridedMemGroup {
    bool     is_write    = false;
    bool     is_indexed  = false; // false: base = GPR(base_gpr); true: base = GPR(inv_base) + (GPR(idx_iv) << idx_sh)
    uint32_t base_gpr    = 0;     // direct pointer IV or invariant base GPR
    uint32_t idx_iv_gpr  = 0;     // when is_indexed: IV register
    uint32_t idx_sh      = 0;     // shift 0..3
    bool     idx_is_32   = false;
    int64_t  stride      = 0;     // bytes per iteration (may be 0 for invariant pointer!)
    int64_t  off_lo      = 1000000000LL;
    int64_t  off_hi      = -1000000000LL;
    uint32_t max_align   = 1;
};

struct SelfLoopPlan {
    bool     eligible   = false;
    uint32_t bid        = 0;
    uint64_t start_pc   = 0;
    uint64_t end_pc     = 0;
    uint32_t n_insns    = 0;
    uint32_t unroll_k   = 1; // 4 or 8
    bool     is_counted = false;
    bool     has_mem    = false;
    bool     has_stores = false;
    bool     has_fp_wr  = false;
    bool     has_other_scratch_wr = false; // written GPR not IV/aff/red (needs exactness on exit!)

    std::vector<LpNode> nodes;
    int32_t  final_gpr[32];
    int32_t  final_fpr[32];
    uint32_t gpr_read_mask  = 0;
    uint32_t gpr_write_mask = 0;
    uint32_t fpr_read_mask  = 0;
    uint32_t fpr_write_mask = 0;
    uint32_t inv_gpr_mask   = 0;

    // Terminating branch info (for uncounted Kx burst)
    uint32_t br_f3  = 0;
    int32_t  br_lhs = -1;
    int32_t  br_rhs = -1;

    std::vector<IvVar>           ivs;
    CountedBound                 bound;
    std::vector<AffRec>          aff_recs;
    std::vector<RedVar>          reds;
    std::vector<StridedMemGroup> mem_groups;

    // Required scratch register counts for this loop
    uint32_t req_u = 0;
    uint32_t req_f = 0;
    uint32_t req_hp = 0;

    SelfLoopPlan() {
        for (int i = 0; i < 32; ++i) { final_gpr[i] = -1; final_fpr[i] = -1; }
    }
};

// ----------------------------------------------------------------------------
// Section 2: 2-Block & Diamond-Latch Tight Loop Plan
// ----------------------------------------------------------------------------
struct DiamondLatchPlan {
    bool     valid       = false;
    uint32_t hdr_bid     = 0;
    int32_t  side_bid    = -1; // -1 for pure 2-block loop H -> L -> H
    uint32_t latch_bid   = 0;
    uint64_t hdr_start   = 0;
    uint64_t latch_start = 0;
    uint64_t latch_end   = 0;
    uint32_t max_iter_insns = 1;
    uint32_t burst_shift = 0; // ceil_log2(max_iter_insns)
    std::vector<DecInsn> latch_insns; // 1..6 pure ALU + final BRANCH back to hdr_start
};

struct LoopRegionPlan {
    std::unordered_map<uint32_t, SelfLoopPlan>     self_loops;       // key = canonical bid
    std::unordered_map<uint32_t, DiamondLatchPlan> diamond_by_hdr;   // key = header bid
    std::unordered_map<uint32_t, uint32_t>         latch_to_hdr;     // key = latch bid -> hdr bid
    std::unordered_map<uint32_t, uint32_t>         side_to_hdr;      // key = side bid -> hdr bid

    uint32_t max_lp_u   = 0;
    uint32_t max_lp_f   = 0;
    uint32_t max_lp_hp  = 0;
    bool     has_self   = false;
    bool     has_diamond = false;
    LoopOptStats stats;
};

// ----------------------------------------------------------------------------
// Section 3: Self-Loop SSA Builder & Algebraic/IV/Reduction/Memory Analyzer
// ----------------------------------------------------------------------------
namespace detail {

static inline bool is_const_node(const std::vector<LpNode>& nodes, int32_t id, uint64_t& out) {
    if (id < 0) return false;
    if (nodes[id].op == LP_CONST_U64) { out = nodes[id].imm_u64; return true; }
    return false;
}

static inline bool node_is_invariant(const std::vector<LpNode>& nodes, int32_t id,
                                     uint32_t inv_gpr_mask, uint32_t inv_fpr_mask,
                                     std::vector<int8_t>& memo) {
    if (id < 0) return true;
    if (memo[id] != -1) return memo[id] == 1;
    const auto& n = nodes[id];
    bool ok = false;
    if (n.op == LP_CONST_U64 || n.op == LP_PC_REL) ok = true;
    else if (n.op == LP_READ_GPR) ok = ((inv_gpr_mask & (1u << n.imm_u32)) != 0);
    else if (n.op == LP_READ_FPR) ok = ((inv_fpr_mask & (1u << n.imm_u32)) != 0);
    else if (lp_is_mem(n.op)) ok = false;
    else {
        ok = true;
        for (int k = 0; k < n.nargs; ++k) {
            if (!node_is_invariant(nodes, n.a[k], inv_gpr_mask, inv_fpr_mask, memo)) {
                ok = false; break;
            }
        }
    }
    memo[id] = ok ? 1 : 0;
    return ok;
}

static inline bool node_depends_on_gpr(const std::vector<LpNode>& nodes, int32_t id,
                                       uint32_t gpr, std::vector<int8_t>& memo) {
    if (id < 0) return false;
    if (memo[id] != -1) return memo[id] == 1;
    const auto& n = nodes[id];
    bool dep = false;
    if (n.op == LP_READ_GPR && n.imm_u32 == gpr) dep = true;
    else {
        for (int k = 0; k < n.nargs; ++k) {
            if (node_depends_on_gpr(nodes, n.a[k], gpr, memo)) { dep = true; break; }
        }
    }
    memo[id] = dep ? 1 : 0;
    return dep;
}

// Check if an SSA node computes an affine form over (x, optional iv) mod 2^64 (or mod 2^32)
// Only allows loop-invariant multipliers & addends, so composition across K steps is exact!
struct SymAff {
    bool     ok = false;
    bool     is_32 = false;
    // x coeff: either const (cx_node < 0) or invariant LpNode (cx_node >= 0)
    int32_t  cx_node = -1;
    uint64_t cx_const = 0;
    // iv coeff
    int32_t  ci_node = -1;
    uint64_t ci_const = 0;
    // additive invariant term
    int32_t  d_node = -1;
    uint64_t d_const = 0;
    bool     cx_nonzero = false;
    bool     ci_nonzero = false;
    bool     d_nonzero  = false;
};

static inline bool sym_is_inv_only(const SymAff& s) {
    return s.ok && !s.cx_nonzero && !s.ci_nonzero;
}

// Try to recognize simple, exact affine recurrence:
//   x_{t+1} = A * x_t + C * iv_t + D  (mod 2^64 or mod 2^32)
// Handles arbitrary compositions of ADD/SUB/MUL/SHL-const over x_t, iv_t, and loop invariants!
static inline bool analyze_affine_gpr(
    const SelfLoopPlan& pl, uint32_t target_gpr,
    int32_t iv_gpr_opt, int64_t iv_step_opt, bool iv_is_32_opt,
    uint32_t inv_gpr_mask, uint32_t inv_fpr_mask,
    AffRec& out)
{
    int32_t root = pl.final_gpr[target_gpr];
    if (root < 0) return false;

    const auto& nodes = pl.nodes;
    size_t N = nodes.size();
    std::vector<int8_t> inv_memo(N, -1);

    // Check target_gpr's root does not depend on any load or any non-invariant GPR except {target_gpr, iv_gpr_opt}
    std::vector<uint8_t> vis(N, 0);
    bool has_32 = false, has_64_nonadd = false;
    auto check_deps = [&](auto&& self, int32_t id) -> bool {
        if (id < 0) return true;
        if (vis[id]) return true;
        vis[id] = 1;
        const auto& n = nodes[id];
        if (lp_is_mem(n.op) || n.is_fp) return false;
        if (n.op == LP_READ_GPR) {
            uint32_t r = n.imm_u32;
            if (r == target_gpr) return true;
            if (iv_gpr_opt > 0 && (int32_t)r == iv_gpr_opt) return true;
            return (inv_gpr_mask & (1u << r)) != 0;
        }
        if (n.op == LP_CONST_U64 || n.op == LP_PC_REL) return true;
        if (n.op == LP_ADD32 || n.op == LP_SUB32 || n.op == LP_MUL32 || n.op == LP_SHL32) {
            has_32 = true;
            if (n.op == LP_SHL32) {
                uint64_t sh = 0;
                if (!is_const_node(nodes, n.a[1], sh)) return false;
            }
            for (int k = 0; k < n.nargs; ++k) if (!self(self, n.a[k])) return false;
            return true;
        }
        if (n.op == LP_ADD64 || n.op == LP_SUB64 || n.op == LP_MUL64 || n.op == LP_SHL64) {
            if (n.op == LP_SHL64) {
                uint64_t sh = 0;
                if (!is_const_node(nodes, n.a[1], sh)) return false;
            }
            has_64_nonadd = true;
            for (int k = 0; k < n.nargs; ++k) if (!self(self, n.a[k])) return false;
            return true;
        }
        // Any other op (XOR, SRL, SRA, AND, OR, SLT, etc.): if entire subexpr is loop-invariant, OK!
        return node_is_invariant(nodes, id, inv_gpr_mask, inv_fpr_mask, inv_memo);
    };
    if (!check_deps(check_deps, root)) return false;
    // Don't mix 32-bit sign-extended ops with 64-bit ops in the same affine recurrence!
    if (has_32 && has_64_nonadd) return false;
    if (has_32 && iv_gpr_opt > 0 && !iv_is_32_opt) {
        // Check if root actually depends on iv_gpr_opt
        std::vector<int8_t> dm(N, -1);
        if (node_depends_on_gpr(nodes, root, (uint32_t)iv_gpr_opt, dm)) return false;
    }
    if (!has_32 && iv_gpr_opt > 0 && iv_is_32_opt) {
        std::vector<int8_t> dm(N, -1);
        if (node_depends_on_gpr(nodes, root, (uint32_t)iv_gpr_opt, dm)) return false;
    }

    // Symbolic affine evaluator over ring Z/2^64 (or Z/2^32):
    // Track exact (A, C, D) where each coeff is either a compile-time constant OR a single invariant LpNode!
    // (For clean PTX emission with zero expression bloat, if combining two non-const invariant nodes
    //  would require building a new invariant AST, bail cleanly unless it's a single node or const.)
    auto mask_val = [&](uint64_t v) -> uint64_t { return has_32 ? (v & 0xFFFFFFFFULL) : v; };

    struct Coeff {
        bool     ok = true;
        bool     is_const = true;
        uint64_t c = 0;
        int32_t  node = -1; // invariant LpNode when !is_const
        bool is_zero() const { return is_const && c == 0; }
        bool is_one()  const { return is_const && c == 1; }
    };
    auto c_add = [&](Coeff u, Coeff v) -> Coeff {
        if (!u.ok || !v.ok) return {false};
        if (u.is_zero()) return v;
        if (v.is_zero()) return u;
        if (u.is_const && v.is_const) return {true, true, mask_val(u.c + v.c), -1};
        return {false};
    };
    auto c_sub = [&](Coeff u, Coeff v) -> Coeff {
        if (!u.ok || !v.ok) return {false};
        if (v.is_zero()) return u;
        if (u.is_const && v.is_const) return {true, true, mask_val(u.c - v.c), -1};
        return {false};
    };
    auto c_mul = [&](Coeff u, Coeff v) -> Coeff {
        if (!u.ok || !v.ok) return {false};
        if (u.is_zero() || v.is_zero()) return {true, true, 0, -1};
        if (u.is_one()) return v;
        if (v.is_one()) return u;
        if (u.is_const && v.is_const) return {true, true, mask_val(u.c * v.c), -1};
        return {false};
    };

    struct Form { bool ok = false; Coeff a, c, d; };
    std::vector<Form> fm(N);
    std::vector<uint8_t> fdone(N, 0);

    auto eval = [&](auto&& self, int32_t id) -> Form {
        if (id < 0) return {false};
        if (fdone[id]) return fm[id];
        fdone[id] = 1;
        const auto& n = nodes[id];
        Form r;
        if (n.op == LP_CONST_U64) {
            r = {true, {true, true, 0, -1}, {true, true, 0, -1}, {true, true, mask_val(n.imm_u64), -1}};
        } else if (n.op == LP_READ_GPR && n.imm_u32 == target_gpr) {
            r = {true, {true, true, 1, -1}, {true, true, 0, -1}, {true, true, 0, -1}};
        } else if (n.op == LP_READ_GPR && iv_gpr_opt > 0 && (int32_t)n.imm_u32 == iv_gpr_opt) {
            r = {true, {true, true, 0, -1}, {true, true, 1, -1}, {true, true, 0, -1}};
        } else if (node_is_invariant(nodes, id, inv_gpr_mask, inv_fpr_mask, inv_memo)) {
            r = {true, {true, true, 0, -1}, {true, true, 0, -1}, {true, false, 0, id}};
        } else if (n.op == LP_ADD64 || n.op == LP_ADD32) {
            Form u = self(self, n.a[0]), v = self(self, n.a[1]);
            if (u.ok && v.ok) {
                r.a = c_add(u.a, v.a); r.c = c_add(u.c, v.c); r.d = c_add(u.d, v.d);
                r.ok = r.a.ok && r.c.ok && r.d.ok;
            }
        } else if (n.op == LP_SUB64 || n.op == LP_SUB32) {
            Form u = self(self, n.a[0]), v = self(self, n.a[1]);
            if (u.ok && v.ok) {
                r.a = c_sub(u.a, v.a); r.c = c_sub(u.c, v.c); r.d = c_sub(u.d, v.d);
                r.ok = r.a.ok && r.c.ok && r.d.ok;
            }
        } else if (n.op == LP_SHL64 || n.op == LP_SHL32) {
            uint64_t sh = 0;
            Form u = self(self, n.a[0]);
            if (u.ok && is_const_node(nodes, n.a[1], sh)) {
                uint64_t mulc = has_32 ? ((sh < 32) ? (1ULL << sh) : 0ULL) : ((sh < 64) ? (1ULL << sh) : 0ULL);
                Coeff mc{true, true, mulc, -1};
                r.a = c_mul(u.a, mc); r.c = c_mul(u.c, mc); r.d = c_mul(u.d, mc);
                r.ok = r.a.ok && r.c.ok && r.d.ok;
            }
        } else if (n.op == LP_MUL64 || n.op == LP_MUL32) {
            Form u = self(self, n.a[0]), v = self(self, n.a[1]);
            if (u.ok && v.ok) {
                bool u_inv = u.a.is_zero() && u.c.is_zero();
                bool v_inv = v.a.is_zero() && v.c.is_zero();
                if (u_inv) {
                    r.a = c_mul(v.a, u.d); r.c = c_mul(v.c, u.d); r.d = c_mul(v.d, u.d);
                    r.ok = r.a.ok && r.c.ok && r.d.ok;
                } else if (v_inv) {
                    r.a = c_mul(u.a, v.d); r.c = c_mul(u.c, v.d); r.d = c_mul(u.d, v.d);
                    r.ok = r.a.ok && r.c.ok && r.d.ok;
                }
            }
        }
        fm[id] = r;
        return r;
    };

    Form f = eval(eval, root);
    if (!f.ok) return false;
    // Must actually depend on x_t (or iv_t with nontrivial recurrence; exclude trivial A=0 invariant assignment)
    if (f.a.is_zero()) return false;
    // Exclude trivial IV (A==1, C==0, D==const) already handled by IV analysis
    if (f.a.is_one() && f.c.is_zero() && f.d.is_const) return false;
    // Require nontrivial recurrence: either A != 1 (LCG / geometric!) OR C != 0 (quadratic sum of IV!)
    // (Pure A==1, C==0, D==inv_gpr is just x += D -> handled cleanly here too: x_K = x_0 + K * D!)
    out = AffRec{};
    out.gpr        = target_gpr;
    out.is_32bit   = has_32;
    out.has_a      = !f.a.is_one();
    out.a_is_const = f.a.is_const;
    out.a_const    = f.a.c;
    out.a_node     = f.a.node;
    out.has_c      = !f.c.is_zero();
    out.c_iv_gpr   = (iv_gpr_opt > 0) ? (uint32_t)iv_gpr_opt : 0u;
    out.c_iv_step  = iv_step_opt;
    out.c_is_const = f.c.is_const;
    out.c_const    = f.c.c;
    out.c_node     = f.c.node;
    out.has_d      = !f.d.is_zero();
    out.d_is_const = f.d.is_const;
    out.d_const    = f.d.c;
    out.d_node     = f.d.node;
    return true;
}

// Check if `target_gpr` is an associative/commutative reduction:
//   acc' = OP(acc, rhs) where rhs does not depend on acc.
static inline bool analyze_reduction_gpr(
    const SelfLoopPlan& pl, uint32_t target_gpr, RedVar& out)
{
    int32_t root = pl.final_gpr[target_gpr];
    if (root < 0) return false;
    const auto& nodes = pl.nodes;
    const auto& rn = nodes[root];

    RedKind rk = RED_NONE;
    if (rn.op == LP_ADD64)      rk = RED_ADD64;
    else if (rn.op == LP_XOR64) rk = RED_XOR64;
    else if (rn.op == LP_OR64)  rk = RED_OR64;
    else if (rn.op == LP_AND64) rk = RED_AND64;
    else if (rn.op == LP_ADD32) rk = RED_ADD32;
    else return false;

    int32_t l = rn.a[0], r = rn.a[1];
    int32_t rhs = -1;
    if (l >= 0 && nodes[l].op == LP_READ_GPR && nodes[l].imm_u32 == target_gpr) rhs = r;
    else if (r >= 0 && nodes[r].op == LP_READ_GPR && nodes[r].imm_u32 == target_gpr) rhs = l;
    else return false;

    // Ensure rhs does NOT depend on target_gpr!
    std::vector<int8_t> dm(nodes.size(), -1);
    if (node_depends_on_gpr(nodes, rhs, target_gpr, dm)) return false;

    // Ensure NO other live-out, memory op, or branch depends on target_gpr!
    for (uint32_t g = 1; g < 32; ++g) {
        if (g == target_gpr || pl.final_gpr[g] < 0) continue;
        std::fill(dm.begin(), dm.end(), -1);
        if (node_depends_on_gpr(nodes, pl.final_gpr[g], target_gpr, dm)) return false;
    }
    for (uint32_t f = 0; f < 32; ++f) {
        if (pl.final_fpr[f] < 0) continue;
        std::fill(dm.begin(), dm.end(), -1);
        if (node_depends_on_gpr(nodes, pl.final_fpr[f], target_gpr, dm)) return false;
    }
    for (const auto& nd : nodes) {
        if (lp_is_mem(nd.op)) {
            for (int k = 0; k < nd.nargs; ++k) {
                std::fill(dm.begin(), dm.end(), -1);
                if (node_depends_on_gpr(nodes, nd.a[k], target_gpr, dm)) return false;
            }
        }
    }
    std::fill(dm.begin(), dm.end(), -1);
    if (node_depends_on_gpr(nodes, pl.br_lhs, target_gpr, dm)) return false;
    std::fill(dm.begin(), dm.end(), -1);
    if (node_depends_on_gpr(nodes, pl.br_rhs, target_gpr, dm)) return false;

    out.gpr = target_gpr;
    out.kind = rk;
    out.rhs_node = rhs;
    return true;
}

} // namespace detail

// ----------------------------------------------------------------------------
// Analyze a single basic block for Self-Loop Unrolling & Algebraic Optimization
// ----------------------------------------------------------------------------
inline SelfLoopPlan analyze_self_loop(const BasicBlock& bb, bool fp32_native) {
    SelfLoopPlan pl;
    if (bb.term != TermKind::BRANCH || bb.target_pc != bb.start_pc) return pl;
    if (bb.is_spin_wait || bb.crosses_page_insn) return pl;
    if (bb.insns.size() < 2 || bb.insns.size() > 32) return pl;

    pl.bid      = bb.id;
    pl.start_pc = bb.start_pc;
    pl.end_pc   = bb.end_pc;
    pl.n_insns  = (uint32_t)bb.insns.size();

    auto add_node = [&](LpOp op, bool is_fp, int32_t a0 = -1, int32_t a1 = -1, int32_t a2 = -1,
                        uint64_t iu64 = 0, int64_t ii64 = 0, uint32_t iu32 = 0) -> int32_t {
        LpNode nd;
        nd.id = (int32_t)pl.nodes.size();
        nd.op = op;
        nd.is_fp = is_fp;
        nd.a[0] = a0; nd.a[1] = a1; nd.a[2] = a2;
        nd.nargs = (a2 >= 0) ? 3 : ((a1 >= 0) ? 2 : ((a0 >= 0) ? 1 : 0));
        nd.imm_u64 = iu64; nd.imm_i64 = ii64; nd.imm_u32 = iu32;
        pl.nodes.push_back(nd);
        return nd.id;
    };

    int32_t cur_g[32], cur_f[32];
    int32_t zero_id = add_node(LP_CONST_U64, false, -1, -1, -1, 0ULL);
    cur_g[0] = zero_id;
    for (uint32_t r = 1; r < 32; ++r) cur_g[r] = -1;
    for (uint32_t r = 0; r < 32; ++r) cur_f[r] = -1;

    auto read_g = [&](uint32_t r) -> int32_t {
        if (r == 0) return zero_id;
        if (cur_g[r] < 0) {
            pl.gpr_read_mask |= (1u << r);
            cur_g[r] = add_node(LP_READ_GPR, false, -1, -1, -1, 0, 0, r);
        }
        return cur_g[r];
    };
    auto read_f = [&](uint32_t r) -> int32_t {
        if (cur_f[r] < 0) {
            pl.fpr_read_mask |= (1u << r);
            cur_f[r] = add_node(LP_READ_FPR, true, -1, -1, -1, 0, 0, r);
        }
        return cur_f[r];
    };

    // Constant-folding 64-bit / 32-bit additive helper (exposes multi-step IVs!)
    auto mk_add64 = [&](int32_t lhs, int64_t imm) -> int32_t {
        if (imm == 0) return lhs;
        uint64_t c = 0;
        if (detail::is_const_node(pl.nodes, lhs, c)) {
            return add_node(LP_CONST_U64, false, -1, -1, -1, c + (uint64_t)imm);
        }
        // Fold (x + c1) + c2 -> x + (c1 + c2)
        if (pl.nodes[lhs].op == LP_ADD64 && detail::is_const_node(pl.nodes, pl.nodes[lhs].a[1], c)) {
            uint64_t nc = c + (uint64_t)imm;
            if (nc == 0) return pl.nodes[lhs].a[0];
            int32_t cid = add_node(LP_CONST_U64, false, -1, -1, -1, nc);
            return add_node(LP_ADD64, false, pl.nodes[lhs].a[0], cid);
        }
        int32_t cid = add_node(LP_CONST_U64, false, -1, -1, -1, (uint64_t)imm);
        return add_node(LP_ADD64, false, lhs, cid);
    };
    auto mk_add32 = [&](int32_t lhs, int64_t imm) -> int32_t {
        uint64_t c = 0;
        if (detail::is_const_node(pl.nodes, lhs, c)) {
            int32_t r32 = (int32_t)((uint32_t)c + (uint32_t)imm);
            return add_node(LP_CONST_U64, false, -1, -1, -1, (uint64_t)(int64_t)r32);
        }
        if (pl.nodes[lhs].op == LP_ADD32 && detail::is_const_node(pl.nodes, pl.nodes[lhs].a[1], c)) {
            int32_t nc = (int32_t)((uint32_t)c + (uint32_t)imm);
            int32_t cid = add_node(LP_CONST_U64, false, -1, -1, -1, (uint64_t)(int64_t)nc);
            return add_node(LP_ADD32, false, pl.nodes[lhs].a[0], cid);
        }
        int32_t cid = add_node(LP_CONST_U64, false, -1, -1, -1, (uint64_t)(int64_t)(int32_t)imm);
        return add_node(LP_ADD32, false, lhs, cid);
    };

    // Lift body instructions 0 .. N-2
    for (size_t i = 0; i + 1 < bb.insns.size(); ++i) {
        uint32_t in = bb.insns[i].insn;
        uint32_t op = in & 0x7Fu, rd = (in >> 7) & 31u, f3 = (in >> 12) & 7u;
        uint32_t rs1 = (in >> 15) & 31u, rs2 = (in >> 20) & 31u, rs3 = (in >> 27) & 31u, f7 = (in >> 25) & 0x7Fu;

        switch (op) {
            case 0x37: // LUI
                if (rd) { pl.gpr_write_mask |= (1u << rd); cur_g[rd] = add_node(LP_CONST_U64, false, -1, -1, -1, (uint64_t)rv_imm_u(in)); }
                break;
            case 0x17: // AUIPC
                if (rd) { pl.gpr_write_mask |= (1u << rd); cur_g[rd] = add_node(LP_PC_REL, false, -1, -1, -1, 0, (int64_t)bb.insns[i].off + rv_imm_u(in)); }
                break;
            case 0x13: { // OP-IMM
                int64_t imm = rv_imm_i(in);
                int32_t s1 = read_g(rs1);
                if (!rd) break;
                pl.gpr_write_mask |= (1u << rd);
                if (f3 == 0) cur_g[rd] = mk_add64(s1, imm);
                else if (f3 == 1) {
                    int32_t cid = add_node(LP_CONST_U64, false, -1, -1, -1, (uint64_t)((in >> 20) & 63u));
                    cur_g[rd] = add_node(LP_SHL64, false, s1, cid);
                } else if (f3 == 5) {
                    int32_t cid = add_node(LP_CONST_U64, false, -1, -1, -1, (uint64_t)((in >> 20) & 63u));
                    cur_g[rd] = add_node(((in >> 30) & 1u) ? LP_SRA64 : LP_SRL64, false, s1, cid);
                } else {
                    int32_t cid = add_node(LP_CONST_U64, false, -1, -1, -1, (uint64_t)imm);
                    LpOp lo = (f3 == 2) ? LP_SLT64 : (f3 == 3) ? LP_SLTU64 : (f3 == 4) ? LP_XOR64 : (f3 == 6) ? LP_OR64 : LP_AND64;
                    cur_g[rd] = add_node(lo, false, s1, cid);
                }
                break;
            }
            case 0x1B: { // OP-IMM-32
                int64_t imm = rv_imm_i(in);
                int32_t s1 = read_g(rs1);
                if (!rd) break;
                pl.gpr_write_mask |= (1u << rd);
                if (f3 == 0) cur_g[rd] = mk_add32(s1, imm);
                else if (f3 == 1) {
                    int32_t cid = add_node(LP_CONST_U64, false, -1, -1, -1, (uint64_t)(rs2 & 31u));
                    cur_g[rd] = add_node(LP_SHL32, false, s1, cid);
                } else if (f3 == 5) {
                    int32_t cid = add_node(LP_CONST_U64, false, -1, -1, -1, (uint64_t)(rs2 & 31u));
                    cur_g[rd] = add_node((f7 == 0) ? LP_SRL32 : LP_SRA32, false, s1, cid);
                } else return pl;
                break;
            }
            case 0x33: { // OP
                int32_t s1 = read_g(rs1), s2 = read_g(rs2);
                if (!rd) break;
                pl.gpr_write_mask |= (1u << rd);
                if (f7 == 0x01) {
                    if (f3 == 0) cur_g[rd] = add_node(LP_MUL64, false, s1, s2);
                    else if (f3 == 1) cur_g[rd] = add_node(LP_MULH64, false, s1, s2);
                    else if (f3 == 2) cur_g[rd] = add_node(LP_MULHSU64, false, s1, s2);
                    else if (f3 == 3) cur_g[rd] = add_node(LP_MULHU64, false, s1, s2);
                    else return pl; // div/rem rare in tight loops -> skip SSA unroll
                } else if (f7 == 0x20) {
                    if (f3 == 0) cur_g[rd] = add_node(LP_SUB64, false, s1, s2);
                    else if (f3 == 5) cur_g[rd] = add_node(LP_SRA64, false, s1, s2);
                    else return pl;
                } else if (f7 == 0x00) {
                    static const LpOp kOps[8] = {LP_ADD64, LP_SHL64, LP_SLT64, LP_SLTU64, LP_XOR64, LP_SRL64, LP_OR64, LP_AND64};
                    cur_g[rd] = add_node(kOps[f3], false, s1, s2);
                } else return pl;
                break;
            }
            case 0x3B: { // OP-32
                int32_t s1 = read_g(rs1), s2 = read_g(rs2);
                if (!rd) break;
                pl.gpr_write_mask |= (1u << rd);
                if (f7 == 0x01 && f3 == 0) cur_g[rd] = add_node(LP_MUL32, false, s1, s2);
                else if (f7 == 0x20 && f3 == 0) cur_g[rd] = add_node(LP_SUB32, false, s1, s2);
                else if (f7 == 0x20 && f3 == 5) cur_g[rd] = add_node(LP_SRA32, false, s1, s2);
                else if (f7 == 0x00 && f3 == 0) cur_g[rd] = add_node(LP_ADD32, false, s1, s2);
                else if (f7 == 0x00 && f3 == 1) cur_g[rd] = add_node(LP_SHL32, false, s1, s2);
                else if (f7 == 0x00 && f3 == 5) cur_g[rd] = add_node(LP_SRL32, false, s1, s2);
                else return pl;
                break;
            }
            case 0x03: { // LOAD
                if (f3 > 6) return pl;
                pl.has_mem = true;
                int32_t base = read_g(rs1);
                int32_t lid = add_node(LP_LOAD_INT, false, base, -1, -1, 0, rv_imm_i(in), f3);
                if (rd) { pl.gpr_write_mask |= (1u << rd); cur_g[rd] = lid; }
                break;
            }
            case 0x23: { // STORE
                if (f3 > 3) return pl;
                pl.has_mem = true;
                pl.has_stores = true;
                int32_t base = read_g(rs1), val = read_g(rs2);
                add_node(LP_STORE_INT, false, base, val, -1, 0, rv_imm_s(in), f3);
                break;
            }
            case 0x07: { // FLW
                if (!fp32_native || f3 != 2) return pl;
                pl.has_mem = true;
                pl.has_fp_wr = true;
                int32_t base = read_g(rs1);
                int32_t lid = add_node(LP_LOAD_F32, true, base, -1, -1, 0, rv_imm_i(in), f3);
                pl.fpr_write_mask |= (1u << rd);
                cur_f[rd] = lid;
                break;
            }
            case 0x27: { // FSW
                if (!fp32_native || f3 != 2) return pl;
                pl.has_mem = true;
                pl.has_stores = true;
                int32_t base = read_g(rs1), val = read_f(rs2);
                add_node(LP_STORE_F32, true, base, val, -1, 0, rv_imm_s(in), f3);
                break;
            }
            case 0x43: case 0x47: case 0x4B: case 0x4F: { // FMA.S
                if (!fp32_native || ((in >> 25) & 3u) != 0) return pl;
                pl.has_fp_wr = true;
                pl.fpr_write_mask |= (1u << rd);
                int32_t a1 = read_f(rs1), a2 = read_f(rs2), a3 = read_f(rs3);
                LpOp lo = (op == 0x43) ? LP_FMA_S : (op == 0x47) ? LP_FMSUB_S : (op == 0x4B) ? LP_FNMSUB_S : LP_FNMADD_S;
                cur_f[rd] = add_node(lo, true, a1, a2, a3, 0, 0, f3);
                break;
            }
            case 0x53: { // FP32 ALU
                if (!fp32_native) return pl;
                LpOp lo = LP_NOP;
                int32_t a1 = -1, a2 = -1;
                if (f7 == 0x00) { lo = LP_FADD_S; a1 = read_f(rs1); a2 = read_f(rs2); }
                else if (f7 == 0x04) { lo = LP_FSUB_S; a1 = read_f(rs1); a2 = read_f(rs2); }
                else if (f7 == 0x08) { lo = LP_FMUL_S; a1 = read_f(rs1); a2 = read_f(rs2); }
                else if (f7 == 0x0C) { lo = LP_FDIV_S; a1 = read_f(rs1); a2 = read_f(rs2); }
                else if (f7 == 0x2C && rs2 == 0) { lo = LP_FSQRT_S; a1 = read_f(rs1); }
                else if (f7 == 0x10 && f3 <= 2) {
                    lo = (f3 == 0) ? LP_FSGNJ_S : (f3 == 1) ? LP_FSGNJN_S : LP_FSGNJX_S;
                    a1 = read_f(rs1); a2 = read_f(rs2);
                } else return pl;
                pl.has_fp_wr = true;
                pl.fpr_write_mask |= (1u << rd);
                cur_f[rd] = add_node(lo, true, a1, a2, -1, 0, 0, f3);
                break;
            }
            default:
                return pl; // unsupported insn in self-loop body
        }
    }

    // Terminating branch (insn N-1)
    {
        uint32_t bin = bb.insns.back().insn;
        if ((bin & 0x7Fu) != 0x63u) return pl;
        pl.br_f3  = (bin >> 12) & 7u;
        pl.br_lhs = read_g((bin >> 15) & 31u);
        pl.br_rhs = read_g((bin >> 20) & 31u);
    }

    for (uint32_t r = 1; r < 32; ++r) pl.final_gpr[r] = cur_g[r];
    for (uint32_t r = 0; r < 32; ++r) pl.final_fpr[r] = cur_f[r];

    pl.inv_gpr_mask = (~pl.gpr_write_mask) & ~1u;
    uint32_t inv_fpr_mask = ~pl.fpr_write_mask;

    // Step 1: Detect ALL linear induction variables (64-bit & 32-bit)!
    std::unordered_map<uint32_t, IvVar> iv_map;
    for (uint32_t r = 1; r < 32; ++r) {
        if (!(pl.gpr_write_mask & (1u << r)) || pl.final_gpr[r] < 0) continue;
        const auto& fn = pl.nodes[pl.final_gpr[r]];
        if (fn.op == LP_ADD64 || fn.op == LP_ADD32) {
            uint64_t step_u = 0;
            int32_t base_id = -1;
            if (detail::is_const_node(pl.nodes, fn.a[1], step_u)) base_id = fn.a[0];
            else if (detail::is_const_node(pl.nodes, fn.a[0], step_u)) base_id = fn.a[1];
            if (base_id >= 0 && pl.nodes[base_id].op == LP_READ_GPR && pl.nodes[base_id].imm_u32 == r) {
                int64_t st = (fn.op == LP_ADD32) ? (int64_t)(int32_t)step_u : (int64_t)step_u;
                if (st != 0) {
                    IvVar iv{r, st, (fn.op == LP_ADD32), pl.final_gpr[r]};
                    pl.ivs.push_back(iv);
                    iv_map[r] = iv;
                }
            }
        }
    }

    // Step 2: Check if terminating branch forms a Counted Induction Bound!
    {
        BranchRel rel = f3_to_brel(pl.br_f3);
        auto try_bound = [&](int32_t lhs, int32_t rhs, BranchRel r) -> bool {
            if (lhs < 0 || rhs < 0) return false;
            // Check if lhs is either iv.new_node (cmp_on_new=true) or READ_GPR(iv) (cmp_on_new=false)
            IvVar matched_iv{};
            bool matched = false, on_new = true;
            for (const auto& iv : pl.ivs) {
                if (lhs == iv.new_node) { matched_iv = iv; matched = true; on_new = true; break; }
                if (pl.nodes[lhs].op == LP_READ_GPR && pl.nodes[lhs].imm_u32 == iv.gpr) {
                    matched_iv = iv; matched = true; on_new = false; break;
                }
            }
            if (!matched) return false;
            // Check rhs is either constant or invariant GPR
            bool rhs_const = false;
            uint64_t rc = 0;
            uint32_t rg = 0;
            if (detail::is_const_node(pl.nodes, rhs, rc)) {
                rhs_const = true;
            } else if (pl.nodes[rhs].op == LP_READ_GPR && (pl.inv_gpr_mask & (1u << pl.nodes[rhs].imm_u32))) {
                rg = pl.nodes[rhs].imm_u32;
            } else {
                return false;
            }
            // Verify relation matches step sign so loop progresses toward termination!
            int64_t st = matched_iv.step;
            uint64_t ast = (st > 0) ? (uint64_t)st : (uint64_t)(-st);
            if (ast == 0 || ast > 4096ULL) return false;
            bool rel_ok = false;
            if (r == BR_NE) {
                // BNE works for any nonzero step (power-of-2 step avoids division!)
                rel_ok = is_pow2_u64(ast);
            } else if (st > 0 && (r == BR_LT || r == BR_LTU || r == BR_LE || r == BR_LEU)) {
                rel_ok = is_pow2_u64(ast);
            } else if (st < 0 && (r == BR_GT || r == BR_GTU || r == BR_GE || r == BR_GEU)) {
                rel_ok = is_pow2_u64(ast);
            }
            if (!rel_ok) return false;

            pl.bound.valid        = true;
            pl.bound.iv_gpr       = matched_iv.gpr;
            pl.bound.step         = st;
            pl.bound.iv_is_32bit  = matched_iv.is_32bit;
            pl.bound.cmp_on_new   = on_new;
            pl.bound.rel          = r;
            pl.bound.lim_is_const = rhs_const;
            pl.bound.lim_const    = rc;
            pl.bound.lim_gpr      = rg;
            return true;
        };

        if (!try_bound(pl.br_lhs, pl.br_rhs, rel)) {
            try_bound(pl.br_rhs, pl.br_lhs, swap_brel(rel));
        }
        pl.is_counted = pl.bound.valid;
    }

    // Step 3: If loop has memory ops, verify ALL memory ops fit Same-Page Strided Memory Burst!
    if (pl.has_mem) {
        if (!pl.is_counted) return pl; // Uncounted memory loops: skip (keep 100% safe & minimal code size)
        // Analyze each memory op's address expression:
        //   Case A: base = READ_GPR(r) where r is invariant (stride=0) or 64-bit IV (stride=iv.step)
        //   Case B: base = ADD64(READ_GPR(inv_b), SHL64(READ_GPR(iv), const_sh)) or ADD64(READ_GPR(inv_b), READ_GPR(iv))
        //           (including + const offset folded into base!)
        struct MemKey {
            bool is_write, is_indexed;
            uint32_t base_gpr, idx_iv_gpr, idx_sh;
            bool operator<(const MemKey& o) const {
                return std::tie(is_write, is_indexed, base_gpr, idx_iv_gpr, idx_sh) <
                       std::tie(o.is_write, o.is_indexed, o.base_gpr, o.idx_iv_gpr, o.idx_sh);
            }
        };
        std::map<MemKey, int32_t> grp_map;
        std::vector<int32_t> mem_node_ids;

        for (auto& nd : pl.nodes) {
            if (!lp_is_mem(nd.op)) continue;
            mem_node_ids.push_back(nd.id);
            bool is_w = lp_is_store(nd.op);
            uint32_t sz = (nd.op == LP_LOAD_F32 || nd.op == LP_STORE_F32) ? 4u : (1u << (nd.imm_u32 & 3u));
            int32_t b_id = nd.a[0];
            int64_t extra_off = 0;

            // Peel off constant offset: ADD64(x, const)
            if (b_id >= 0 && pl.nodes[b_id].op == LP_ADD64) {
                uint64_t oc = 0;
                if (detail::is_const_node(pl.nodes, pl.nodes[b_id].a[1], oc)) {
                    extra_off += (int64_t)oc; b_id = pl.nodes[b_id].a[0];
                } else if (detail::is_const_node(pl.nodes, pl.nodes[b_id].a[0], oc)) {
                    extra_off += (int64_t)oc; b_id = pl.nodes[b_id].a[1];
                }
            }

            MemKey mk{};
            mk.is_write = is_w;
            int64_t stride = 0;
            bool idx_32 = false;
            bool addr_ok = false;

            if (b_id >= 0 && pl.nodes[b_id].op == LP_READ_GPR) {
                uint32_t r = pl.nodes[b_id].imm_u32;
                if (pl.inv_gpr_mask & (1u << r)) {
                    mk.is_indexed = false; mk.base_gpr = r; stride = 0; addr_ok = true;
                } else if (iv_map.count(r) && !iv_map[r].is_32bit) {
                    mk.is_indexed = false; mk.base_gpr = r; stride = iv_map[r].step; addr_ok = true;
                }
            } else if (b_id >= 0 && pl.nodes[b_id].op == LP_ADD64) {
                // Try inv_base + (iv << sh) or inv_base + iv
                auto try_idx = [&](int32_t base_c, int32_t idx_c) -> bool {
                    if (base_c < 0 || idx_c < 0) return false;
                    if (pl.nodes[base_c].op != LP_READ_GPR) return false;
                    uint32_t br = pl.nodes[base_c].imm_u32;
                    if (!(pl.inv_gpr_mask & (1u << br))) return false;
                    uint32_t sh = 0;
                    int32_t iv_c = idx_c;
                    if (pl.nodes[idx_c].op == LP_SHL64) {
                        uint64_t shc = 0;
                        if (!detail::is_const_node(pl.nodes, pl.nodes[idx_c].a[1], shc) || shc > 3) return false;
                        sh = (uint32_t)shc;
                        iv_c = pl.nodes[idx_c].a[0];
                    }
                    if (iv_c < 0 || pl.nodes[iv_c].op != LP_READ_GPR) return false;
                    uint32_t ir = pl.nodes[iv_c].imm_u32;
                    if (!iv_map.count(ir)) return false;
                    // If 32-bit IV, only allow if it's the bounded IV (whose non-wrapping is checked at burst entry!)
                    if (iv_map[ir].is_32bit && (!pl.bound.valid || pl.bound.iv_gpr != ir)) return false;
                    mk.is_indexed = true;
                    mk.base_gpr   = br;
                    mk.idx_iv_gpr = ir;
                    mk.idx_sh     = sh;
                    idx_32        = iv_map[ir].is_32bit;
                    stride        = iv_map[ir].step * (1LL << sh);
                    return true;
                };
                addr_ok = try_idx(pl.nodes[b_id].a[0], pl.nodes[b_id].a[1]) ||
                          try_idx(pl.nodes[b_id].a[1], pl.nodes[b_id].a[0]);
            }

            if (!addr_ok) return pl;
            int64_t eff_off = nd.imm_i64 + extra_off;
            int64_t astr = (stride >= 0) ? stride : -stride;
            if (astr > 64 || (astr > 0 && (astr % sz) != 0)) return pl;

            auto it = grp_map.find(mk);
            int32_t gid = -1;
            if (it == grp_map.end()) {
                if (pl.mem_groups.size() >= 4) return pl;
                gid = (int32_t)pl.mem_groups.size();
                grp_map[mk] = gid;
                StridedMemGroup g;
                g.is_write   = is_w;
                g.is_indexed = mk.is_indexed;
                g.base_gpr   = mk.base_gpr;
                g.idx_iv_gpr = mk.idx_iv_gpr;
                g.idx_sh     = mk.idx_sh;
                g.idx_is_32  = idx_32;
                g.stride     = stride;
                pl.mem_groups.push_back(g);
            } else {
                gid = it->second;
            }
            auto& g = pl.mem_groups[gid];
            g.off_lo = std::min(g.off_lo, eff_off);
            g.off_hi = std::max(g.off_hi, eff_off + (int64_t)sz);
            g.max_align = std::max(g.max_align, sz);
            nd.mem_grp = gid;
            nd.mem_rel_off = eff_off; // shifted by -g.off_lo below
        }

        // Normalize mem_rel_off and verify stride alignment & span
        for (const auto& g : pl.mem_groups) {
            int64_t astr = (g.stride >= 0) ? g.stride : -g.stride;
            if (astr > 0 && ((astr % g.max_align) != 0 || !is_pow2_u64((uint64_t)astr))) return pl;
            if (g.off_hi - g.off_lo > 256) return pl;
        }
        for (int32_t id : mem_node_ids) {
            pl.nodes[id].mem_rel_off -= pl.mem_groups[pl.nodes[id].mem_grp].off_lo;
        }
    }

    // Choose unroll factor K cleanly based on body size & register budget:
    // - Pure small counted loops (<= 10 insns): K = 8!
    // - Medium counted loops (11..20 insns) or strided mem loops (<= 12 insns, <= 2 grps): K = 8 (pure/1grp) or K = 4
    // - Larger counted loops (21..32 insns) or uncounted pure loops (<= 16 insns): K = 4
    if (pl.is_counted) {
        if (!pl.has_mem && pl.n_insns <= 12) pl.unroll_k = 8;
        else if (pl.has_mem && !pl.has_stores && pl.n_insns <= 10 && pl.mem_groups.size() <= 2) pl.unroll_k = 8;
        else pl.unroll_k = 4;
    } else {
        if (pl.has_mem || pl.n_insns > 16) return pl;
        pl.unroll_k = 4;
    }

    // If pure-load loop with >3 loads, cap K=4 to keep preloaded register count compact
    uint32_t n_loads = 0;
    for (const auto& nd : pl.nodes) if (lp_is_load(nd.op)) n_loads++;
    if (n_loads > 3 && pl.unroll_k > 4) pl.unroll_k = 4;
    if (n_loads * pl.unroll_k > 24) return pl;

    // Re-check strided memory span with chosen K: (K-1)*|stride| + (off_hi - off_lo) <= 512
    for (const auto& g : pl.mem_groups) {
        int64_t astr = (g.stride >= 0) ? g.stride : -g.stride;
        int64_t span = (int64_t)(pl.unroll_k - 1) * astr + (g.off_hi - g.off_lo);
        if (span > 512) {
            pl.unroll_k = 4;
            span = (int64_t)(pl.unroll_k - 1) * astr + (g.off_hi - g.off_lo);
            if (span > 512) return pl;
        }
    }

    // Step 4: Detect Algebraic Affine Recurrences & Associative Reductions (ONLY on counted loops!)
    if (pl.is_counted) {
        int32_t primary_iv = (int32_t)pl.bound.iv_gpr;
        int64_t primary_step = pl.bound.step;
        bool    primary_32 = pl.bound.iv_is_32bit;

        uint32_t handled_mask = 0;
        for (const auto& iv : pl.ivs) handled_mask |= (1u << iv.gpr);

        // 4a. Affine / LCG Recurrences
        for (uint32_t r = 1; r < 32; ++r) {
            if (!(pl.gpr_write_mask & (1u << r)) || (handled_mask & (1u << r))) continue;
            AffRec ar;
            if (!detail::analyze_affine_gpr(pl, r, primary_iv, primary_step, primary_32,
                                            pl.inv_gpr_mask, inv_fpr_mask, ar))
                continue;
            // Check if any OTHER final_gpr / final_fpr / mem / branch reads r
            bool other_reads = false;
            std::vector<int8_t> dm(pl.nodes.size(), -1);
            for (uint32_t g = 1; g < 32 && !other_reads; ++g) {
                if (g == r || pl.final_gpr[g] < 0) continue;
                std::fill(dm.begin(), dm.end(), -1);
                if (detail::node_depends_on_gpr(pl.nodes, pl.final_gpr[g], r, dm)) other_reads = true;
            }
            for (uint32_t f = 0; f < 32 && !other_reads; ++f) {
                if (pl.final_fpr[f] < 0) continue;
                std::fill(dm.begin(), dm.end(), -1);
                if (detail::node_depends_on_gpr(pl.nodes, pl.final_fpr[f], r, dm)) other_reads = true;
            }
            for (const auto& nd : pl.nodes) {
                if (lp_is_mem(nd.op)) {
                    for (int k = 0; k < nd.nargs; ++k) {
                        std::fill(dm.begin(), dm.end(), -1);
                        if (detail::node_depends_on_gpr(pl.nodes, nd.a[k], r, dm)) other_reads = true;
                    }
                }
            }
            std::fill(dm.begin(), dm.end(), -1);
            if (detail::node_depends_on_gpr(pl.nodes, pl.br_lhs, r, dm)) other_reads = true;
            std::fill(dm.begin(), dm.end(), -1);
            if (detail::node_depends_on_gpr(pl.nodes, pl.br_rhs, r, dm)) other_reads = true;

            if (!other_reads) {
                ar.standalone = true;
                pl.aff_recs.push_back(ar);
                handled_mask |= (1u << r);
            } else if (pl.aff_recs.size() < 2 && pl.unroll_k <= 8 && !ar.has_c) {
                // Parallel expansion of x_1 .. x_K (for LCG fed into a reduction or store!)
                ar.parallel = true;
                pl.aff_recs.push_back(ar);
                handled_mask |= (1u << r);
            }
        }

        // 4b. Associative / Commutative Reduction Splitting (max 2 accumulators to keep reg pressure tiny!)
        for (uint32_t r = 1; r < 32; ++r) {
            if (pl.reds.size() >= 2) break;
            if (!(pl.gpr_write_mask & (1u << r)) || (handled_mask & (1u << r))) continue;
            RedVar rv;
            if (detail::analyze_reduction_gpr(pl, r, rv)) {
                pl.reds.push_back(rv);
                handled_mask |= (1u << r);
            }
        }
        // If we have 2 split reductions, cap K to 4 to keep registers ultra-compact
        if (pl.reds.size() >= 2 && pl.unroll_k > 4) pl.unroll_k = 4;

        // Check if any OTHER scratch GPR is written in the loop (not IV/aff/red)
        pl.has_other_scratch_wr = ((pl.gpr_write_mask & ~handled_mask) != 0);
    }

    // Strict upper bound on scratch registers needed by emit_self_loop_burst (never under-declares!)
    pl.req_hp = (uint32_t)pl.mem_groups.size();
    uint32_t u_bound = (uint32_t)pl.aff_recs.size() * (pl.unroll_k * 3u + 4u) +
                       (uint32_t)pl.reds.size() * pl.unroll_k +
                       n_loads * pl.unroll_k +
                       (uint32_t)pl.nodes.size() * 2u +
                       (uint32_t)pl.ivs.size() +
                       (uint32_t)__builtin_popcount(pl.gpr_write_mask) + 16u;
    uint32_t f_bound = (pl.fpr_write_mask || pl.fpr_read_mask)
                           ? (n_loads * pl.unroll_k + (uint32_t)pl.nodes.size() +
                              (uint32_t)__builtin_popcount(pl.fpr_write_mask) + 12u)
                           : 0u;
    if (u_bound > 80u || f_bound > 48u) return pl;
    pl.req_u = u_bound;
    pl.req_f = f_bound;
    pl.eligible = true;
    return pl;
}

// ----------------------------------------------------------------------------
// Section 4: Analyze 2-Block & Diamond-Latch Tight Loops in Region
// ----------------------------------------------------------------------------
static inline bool is_pure_alu_latch_block(const BasicBlock& lb) {
    if (lb.insns.empty() || lb.insns.size() > 6) return false;
    if (lb.term != TermKind::BRANCH || lb.crosses_page_insn || lb.is_spin_wait) return false;
    for (size_t i = 0; i + 1 < lb.insns.size(); ++i) {
        uint32_t in = lb.insns[i].insn;
        uint32_t op = in & 0x7Fu, f3 = (in >> 12) & 7u, f7 = (in >> 25) & 0x7Fu;
        if (op == 0x37 || op == 0x13 || op == 0x1B) continue;
        if (op == 0x33 && (f7 == 0x00 || f7 == 0x20 || (f7 == 0x01 && f3 <= 3))) continue;
        if (op == 0x3B && (f7 == 0x00 || f7 == 0x20 || (f7 == 0x01 && f3 == 0))) continue;
        return false;
    }
    return true;
}

inline LoopRegionPlan analyze_loop_region(
    const RegionInfo& reg,
    bool fp32_native,
    const std::vector<uint32_t>* canon_id = nullptr,
    const std::vector<int32_t>* bid_to_tmpl = nullptr,
    const std::unordered_set<uint32_t>* skip_bids = nullptr,
    const std::unordered_set<uint32_t>* allowed_bids = nullptr)
{
    LoopRegionPlan plan;
    if (std::getenv("GPUVM_NO_LOOP_OPT")) return plan;
    const size_t NB = reg.blocks.size();

    auto is_avail = [&](uint32_t b) -> bool {
        if (b >= NB) return false;
        if (allowed_bids && !allowed_bids->count(b)) return false;
        if (canon_id && (*canon_id)[b] != b) return false;
        if (bid_to_tmpl && (*bid_to_tmpl)[b] >= 0) return false;
        if (skip_bids && skip_bids->count(b)) return false;
        return true;
    };

    // Pass 1: Single-Block Self-Loops
    for (size_t b = 0; b < NB; ++b) {
        if (!is_avail((uint32_t)b)) continue;
        const auto& bb = reg.blocks[b];
        if (!bb.has_back_loop) continue;
        SelfLoopPlan sp = analyze_self_loop(bb, fp32_native);
        if (!sp.eligible) continue;

        plan.has_self  = true;
        plan.max_lp_u  = std::max(plan.max_lp_u, sp.req_u);
        plan.max_lp_f  = std::max(plan.max_lp_f, sp.req_f);
        plan.max_lp_hp = std::max(plan.max_lp_hp, sp.req_hp);

        plan.stats.self_loops_opt++;
        if (sp.is_counted) plan.stats.counted_loops++;
        for (const auto& ar : sp.aff_recs) {
            if (ar.standalone) plan.stats.affine_collapsed++;
            else if (ar.parallel) plan.stats.affine_parallel++;
        }
        plan.stats.reductions_split += (uint32_t)sp.reds.size();
        if (!sp.mem_groups.empty()) plan.stats.strided_mem_loops++;

        plan.self_loops[(uint32_t)b] = std::move(sp);
    }

    // Pass 2: 2-Block & Diamond-Latch Tight Loops (Header -> [Optional Side] -> Tiny Pure-ALU Latch -> Header)
    for (size_t b = 0; b < NB; ++b) {
        uint32_t h = (uint32_t)b;
        if (!is_avail(h) || plan.self_loops.count(h)) continue;
        const auto& hb = reg.blocks[h];
        if (hb.has_back_loop || hb.is_spin_wait || hb.crosses_page_insn || hb.insns.empty()) continue;

        auto try_latch = [&](int32_t s_bid, uint32_t l_bid) -> bool {
            if (!is_avail(l_bid) || l_bid == h || plan.self_loops.count(l_bid)) return false;
            if (plan.latch_to_hdr.count(l_bid) || plan.diamond_by_hdr.count(l_bid)) return false;
            const auto& lb = reg.blocks[l_bid];
            if (lb.page_base != hb.page_base) return false;
            if (!is_pure_alu_latch_block(lb)) return false;
            if (lb.target_pc != hb.start_pc) return false;
            if (s_bid >= 0) {
                uint32_t sb_id = (uint32_t)s_bid;
                if (!is_avail(sb_id) || sb_id == h || sb_id == l_bid) return false;
                if (plan.side_to_hdr.count(sb_id) || plan.diamond_by_hdr.count(sb_id) || plan.self_loops.count(sb_id)) return false;
                const auto& sb = reg.blocks[sb_id];
                if (sb.page_base != hb.page_base || sb.crosses_page_insn || sb.is_spin_wait) return false;
                if (sb.in_degree != 1 || sb.is_seed || sb.is_indirect_entry) return false;
                if (sb.insns.empty() || sb.insns.size() > 8) return false;
                bool s_to_l = (sb.term == TermKind::FALLTHROUGH && sb.end_pc == lb.start_pc) ||
                              (sb.term == TermKind::JAL && ((sb.insns.back().insn >> 7) & 31u) == 0 && sb.target_pc == lb.start_pc);
                if (!s_to_l) return false;
            }
            DiamondLatchPlan dp;
            dp.valid       = true;
            dp.hdr_bid     = h;
            dp.side_bid    = s_bid;
            dp.latch_bid   = l_bid;
            dp.hdr_start   = hb.start_pc;
            dp.latch_start = lb.start_pc;
            dp.latch_end   = lb.end_pc;
            dp.latch_insns = lb.insns;
            uint32_t s_sz  = (s_bid >= 0) ? (uint32_t)reg.blocks[s_bid].insns.size() : 0u;
            dp.max_iter_insns = std::max<uint32_t>(1u, (uint32_t)hb.insns.size() + s_sz + (uint32_t)lb.insns.size());
            dp.burst_shift = ceil_log2_u32(dp.max_iter_insns);

            plan.diamond_by_hdr[h]   = std::move(dp);
            plan.latch_to_hdr[l_bid] = h;
            if (s_bid >= 0) plan.side_to_hdr[(uint32_t)s_bid] = h;
            plan.has_diamond = true;
            plan.stats.diamond_latch_loops++;
            return true;
        };

        if (hb.term == TermKind::BRANCH) {
            auto it_t = reg.pc_to_bid.find(hb.target_pc);
            auto it_f = reg.pc_to_bid.find(hb.end_pc);
            if (it_t != reg.pc_to_bid.end() && it_f != reg.pc_to_bid.end()) {
                uint32_t bt = it_t->second, bf = it_f->second;
                if (!try_latch((int32_t)bf, bt)) {
                    try_latch((int32_t)bt, bf);
                }
            }
        } else if (hb.term == TermKind::FALLTHROUGH) {
            auto it_f = reg.pc_to_bid.find(hb.end_pc);
            if (it_f != reg.pc_to_bid.end()) try_latch(-1, it_f->second);
        }
    }

    return plan;
}

// ----------------------------------------------------------------------------
// Section 5: PTX Register Declarations for Loop Optimizer
// ----------------------------------------------------------------------------
inline void emit_loop_opt_reg_decls(std::ostringstream& ss, const LoopRegionPlan& plan) {
    if (!plan.has_self && !plan.has_diamond) return;
    if (plan.has_self) {
        ss << "  .reg .u32  %lp_cnt, %lp_m, %lp_m0;\n";
        if (plan.max_lp_u > 0)  ss << "  .reg .u64  %lp_u<" << plan.max_lp_u << ">;\n";
        if (plan.max_lp_f > 0)  ss << "  .reg .f32  %lp_f<" << plan.max_lp_f << ">;\n";
        if (plan.max_lp_hp > 0) ss << "  .reg .u64  %lp_hp<" << plan.max_lp_hp << ">;\n";
    }
    if (plan.has_diamond) {
        ss << "  .reg .u32  %lp_burst;\n";
    }
}

// ----------------------------------------------------------------------------
// Section 6: Shared IRQ / Epoch / Stop Check Helper (Cold Path)
// ----------------------------------------------------------------------------
static inline void emit_loop_irq_check_ptx(
    std::ostringstream& cold_ss,
    const EmitTargetEnv& env,
    const std::string& lcont)
{
    if (!env.is_macro_shard) {
        cold_ss << "  ld.global.u32 %w7, [%vm + " << offsetof(VmState, stop_gpu) << "];\n"
                << "  ld.global.u32 %w6, [%vm + " << offsetof(VmState, jit_swap_gpu) << "]; or.b32 %w7, %w7, %w6;\n"
                << "  setp.ne.u32 %p7, %w7, 0; @%p7 bra " << env.exit_budget_lbl << ";\n"
                << "  ld.global.u32 %w7, [%vm + " << offsetof(VmState, jit_irq_wake) << "]; setp.ne.u32 %p7, %w7, 0; @%p7 bra " << env.exit_irq_lbl << ";\n"
                << "  ld.global.u32 %w7, [%vm + " << offsetof(VmState, tlb_epoch) << "]; setp.ne.u32 %p7, %w7, %tep; @%p7 bra " << env.exit_irq_lbl << ";\n";
    } else {
        cold_ss << "  ld.shared.v2.u64 {%vm, %cpu}, [%sregs + 256];\n"
                << "  ld.global.u32 %w7, [%vm + " << offsetof(VmState, stop_gpu) << "];\n"
                << "  ld.global.u32 %w6, [%vm + " << offsetof(VmState, jit_swap_gpu) << "]; or.b32 %w7, %w7, %w6;\n"
                << "  ld.global.u32 %w6, [%vm + " << offsetof(VmState, jit_irq_wake) << "]; or.b32 %w7, %w7, %w6;\n"
                << "  setp.ne.u32 %p7, %w7, 0; @%p7 bra " << env.exit_irq_lbl << ";\n"
                << "  ld.shared.u64 %t1, [%sregs + 328]; cvt.u32.u64 %w6, %t1; shr.u64 %t1, %t1, 32; cvt.u32.u64 %w5, %t1;\n"
                << "  ld.global.u32 %w7, [%vm + " << offsetof(VmState, jit_epoch) << "]; setp.ne.u32 %p7, %w7, %w6; @%p7 bra " << env.exit_irq_lbl << ";\n"
                << "  ld.global.u32 %w7, [%vm + " << offsetof(VmState, tlb_epoch) << "]; setp.ne.u32 %p7, %w7, %w5; @%p7 bra " << env.exit_irq_lbl << ";\n"
                << "  ld.shared.u64 %t0, [%sregs + 312]; shr.u64 %t0, %t0, 40; cvt.u32.u64 %priv, %t0; and.b32 %priv, %priv, 255;\n"
                << "  ld.shared.u64 %sst, [%sregs + 344];\n";
    }
    cold_ss << "  setp.eq.u32 %p7, %priv, " << PRIV_M << "; @%p7 bra " << lcont << ";\n"
            << "  and.b64 %t0, %sst, " << MSTATUS_SIE << "; setp.ne.u64 %p7, %t0, 0; setp.eq.or.u32 %p7, %priv, 0, %p7; @!%p7 bra " << lcont << ";\n"
            << "  ld.global.u64 %t1, [%cpu + " << offsetof(CpuState, sie) << "]; setp.eq.u64 %p7, %t1, 0; @%p7 bra " << lcont << ";\n"
            << "  ld.global.u32 %w7, [%cpu + " << offsetof(CpuState, pending_sip) << "]; cvt.u64.u32 %t2, %w7; and.b64 %t2, %t2, %t1; setp.ne.u64 %p7, %t2, 0; @%p7 bra " << env.exit_irq_lbl << ";\n"
            << "  and.b64 %t2, %t1, " << IRQ_BIT_STIP << "; setp.eq.u64 %p7, %t2, 0; @%p7 bra " << lcont << ";\n"
            << "  ld.global.u64 %t3, [%cpu + " << offsetof(CpuState, stimecmp) << "];\n"
            << "  mov.u64 %t4, %globaltimer; ld.global.u64 %t5, [%vm + " << offsetof(VmState, boot_globaltimer_ns) << "];\n"
            << "  sub.u64 %t4, %t4, %t5; ld.global.u32 %w7, [%vm + " << offsetof(VmState, time_shift) << "]; shr.u64 %t4, %t4, %w7;\n"
            << "  ld.global.u64 %t5, [%vm + " << offsetof(VmState, time_warp_ticks) << "]; add.u64 %t4, %t4, %t5;\n"
            << "  setp.ge.u64 %p7, %t4, %t3; @%p7 bra " << env.exit_irq_lbl << ";\n"
            << "  bra " << lcont << ";\n";
}

// ----------------------------------------------------------------------------
// Section 7: Emit Single-Block Self-Loop Fast Burst Prologue + Inner Kx Loop
// ----------------------------------------------------------------------------
inline bool emit_self_loop_burst(
    std::ostringstream& s,
    std::ostringstream& cold_ss,
    const LoopRegionPlan& plan,
    uint32_t bid,
    const EmitTargetEnv& env,
    const std::string& epi_label,
    const std::string& fall_label,
    int64_t fall_pc_delta,
    bool fall_same_page,
    uint32_t& uid)
{
    auto it = plan.self_loops.find(bid);
    if (it == plan.self_loops.end() || !it->second.eligible) return false;
    const SelfLoopPlan& pl = it->second;
    const uint32_t K = pl.unroll_k;

    auto rname = [](uint32_t r) -> std::string { return (r == 0) ? "%rz" : ("%gx" + std::to_string(r)); };
    auto fname = [](uint32_t r) -> std::string { return "%gf" + std::to_string(r); };
    auto nlbl  = [&](const char* p) { return std::string(p) + "_lp" + std::to_string(bid) + "_" + std::to_string(uid++); };

    // Scratch allocator inside %lp_u<..> / %lp_f<..>
    uint32_t next_u = 0, next_f = 0;
    auto alloc_u = [&]() -> std::string { return "%lp_u" + std::to_string(next_u++); };
    auto alloc_f = [&]() -> std::string { return "%lp_f" + std::to_string(next_f++); };

    // Helper: emit a single LpNode given operand PTX strings!
    auto emit_lp_node = [&](std::ostringstream& os, const LpNode& nd,
                            const std::string& dst,
                            const std::string& a0, const std::string& a1, const std::string& a2,
                            int32_t iter_k = 0) {
        switch (nd.op) {
            case LP_CONST_U64: os << "  mov.u64 " << dst << ", " << nd.imm_u64 << ";\n"; break;
            case LP_PC_REL:    os << "  add.u64 " << dst << ", %pc, " << (uint64_t)nd.imm_i64 << ";\n"; break;
            case LP_ADD64:     os << "  add.u64 " << dst << ", " << a0 << ", " << a1 << ";\n"; break;
            case LP_SUB64:     os << "  sub.u64 " << dst << ", " << a0 << ", " << a1 << ";\n"; break;
            case LP_AND64:     os << "  and.b64 " << dst << ", " << a0 << ", " << a1 << ";\n"; break;
            case LP_OR64:      os << "  or.b64  " << dst << ", " << a0 << ", " << a1 << ";\n"; break;
            case LP_XOR64:     os << "  xor.b64 " << dst << ", " << a0 << ", " << a1 << ";\n"; break;
            case LP_SHL64: {
                uint64_t sh = 0;
                if (detail::is_const_node(pl.nodes, nd.a[1], sh))
                    os << "  shl.b64 " << dst << ", " << a0 << ", " << (sh & 63u) << ";\n";
                else
                    os << "  cvt.u32.u64 %w0, " << a1 << "; and.b32 %w0, %w0, 63; shl.b64 " << dst << ", " << a0 << ", %w0;\n";
                break;
            }
            case LP_SRL64: {
                uint64_t sh = 0;
                if (detail::is_const_node(pl.nodes, nd.a[1], sh))
                    os << "  shr.u64 " << dst << ", " << a0 << ", " << (sh & 63u) << ";\n";
                else
                    os << "  cvt.u32.u64 %w0, " << a1 << "; and.b32 %w0, %w0, 63; shr.u64 " << dst << ", " << a0 << ", %w0;\n";
                break;
            }
            case LP_SRA64: {
                uint64_t sh = 0;
                if (detail::is_const_node(pl.nodes, nd.a[1], sh))
                    os << "  shr.s64 " << dst << ", " << a0 << ", " << (sh & 63u) << ";\n";
                else
                    os << "  cvt.u32.u64 %w0, " << a1 << "; and.b32 %w0, %w0, 63; shr.s64 " << dst << ", " << a0 << ", %w0;\n";
                break;
            }
            case LP_SLT64:     os << "  setp.lt.s64 %p0, " << a0 << ", " << a1 << "; selp.u64 " << dst << ", 1, 0, %p0;\n"; break;
            case LP_SLTU64:    os << "  setp.lt.u64 %p0, " << a0 << ", " << a1 << "; selp.u64 " << dst << ", 1, 0, %p0;\n"; break;
            case LP_MUL64:     os << "  mul.lo.u64 " << dst << ", " << a0 << ", " << a1 << ";\n"; break;
            case LP_MULH64:    os << "  mul.hi.s64 " << dst << ", " << a0 << ", " << a1 << ";\n"; break;
            case LP_MULHU64:   os << "  mul.hi.u64 " << dst << ", " << a0 << ", " << a1 << ";\n"; break;
            case LP_MULHSU64:
                os << "  mul.hi.u64 %t0, " << a0 << ", " << a1 << ";\n"
                   << "  setp.lt.s64 %p0, " << a0 << ", 0; sub.u64 %t1, %t0, " << a1 << "; selp.u64 " << dst << ", %t1, %t0, %p0;\n";
                break;
            case LP_ADD32: {
                uint64_t c = 0;
                os << "  cvt.u32.u64 %w0, " << a0 << "; ";
                if (detail::is_const_node(pl.nodes, nd.a[1], c))
                    os << "add.u32 %w0, %w0, " << (uint32_t)c << "; ";
                else
                    os << "cvt.u32.u64 %w1, " << a1 << "; add.u32 %w0, %w0, %w1; ";
                os << "cvt.s64.s32 " << dst << ", %w0;\n";
                break;
            }
            case LP_SUB32:
                os << "  cvt.u32.u64 %w0, " << a0 << "; cvt.u32.u64 %w1, " << a1 << "; sub.u32 %w0, %w0, %w1; cvt.s64.s32 " << dst << ", %w0;\n";
                break;
            case LP_MUL32:
                os << "  cvt.u32.u64 %w0, " << a0 << "; cvt.u32.u64 %w1, " << a1 << "; mul.lo.u32 %w0, %w0, %w1; cvt.s64.s32 " << dst << ", %w0;\n";
                break;
            case LP_SHL32: {
                uint64_t sh = 0;
                os << "  cvt.u32.u64 %w0, " << a0 << "; ";
                if (detail::is_const_node(pl.nodes, nd.a[1], sh))
                    os << "shl.b32 %w0, %w0, " << (sh & 31u) << "; ";
                else
                    os << "cvt.u32.u64 %w1, " << a1 << "; and.b32 %w1, %w1, 31; shl.b32 %w0, %w0, %w1; ";
                os << "cvt.s64.s32 " << dst << ", %w0;\n";
                break;
            }
            case LP_SRL32: {
                uint64_t sh = 0;
                os << "  cvt.u32.u64 %w0, " << a0 << "; ";
                if (detail::is_const_node(pl.nodes, nd.a[1], sh))
                    os << "shr.u32 %w0, %w0, " << (sh & 31u) << "; ";
                else
                    os << "cvt.u32.u64 %w1, " << a1 << "; and.b32 %w1, %w1, 31; shr.u32 %w0, %w0, %w1; ";
                os << "cvt.s64.s32 " << dst << ", %w0;\n";
                break;
            }
            case LP_SRA32: {
                uint64_t sh = 0;
                os << "  cvt.u32.u64 %w0, " << a0 << "; ";
                if (detail::is_const_node(pl.nodes, nd.a[1], sh))
                    os << "shr.s32 %w0, %w0, " << (sh & 31u) << "; ";
                else
                    os << "cvt.u32.u64 %w1, " << a1 << "; and.b32 %w1, %w1, 31; shr.s32 %w0, %w0, %w1; ";
                os << "cvt.s64.s32 " << dst << ", %w0;\n";
                break;
            }
            case LP_FADD_S:  os << "  add." << lp_fp_rm(nd.imm_u32) << ".f32 " << dst << ", " << a0 << ", " << a1 << ";\n"; break;
            case LP_FSUB_S:  os << "  sub." << lp_fp_rm(nd.imm_u32) << ".f32 " << dst << ", " << a0 << ", " << a1 << ";\n"; break;
            case LP_FMUL_S:  os << "  mul." << lp_fp_rm(nd.imm_u32) << ".f32 " << dst << ", " << a0 << ", " << a1 << ";\n"; break;
            case LP_FDIV_S:  os << "  div." << lp_fp_rm(nd.imm_u32) << ".f32 " << dst << ", " << a0 << ", " << a1 << ";\n"; break;
            case LP_FSQRT_S: os << "  sqrt." << lp_fp_rm(nd.imm_u32) << ".f32 " << dst << ", " << a0 << ";\n"; break;
            case LP_FMA_S:   os << "  fma." << lp_fp_rm(nd.imm_u32) << ".f32 " << dst << ", " << a0 << ", " << a1 << ", " << a2 << ";\n"; break;
            case LP_FMSUB_S: os << "  neg.f32 %fs0, " << a2 << "; fma." << lp_fp_rm(nd.imm_u32) << ".f32 " << dst << ", " << a0 << ", " << a1 << ", %fs0;\n"; break;
            case LP_FNMSUB_S:os << "  neg.f32 %fs0, " << a0 << "; fma." << lp_fp_rm(nd.imm_u32) << ".f32 " << dst << ", %fs0, " << a1 << ", " << a2 << ";\n"; break;
            case LP_FNMADD_S:os << "  neg.f32 %fs0, " << a0 << "; neg.f32 %fs1, " << a2 << "; fma." << lp_fp_rm(nd.imm_u32) << ".f32 " << dst << ", %fs0, " << a1 << ", %fs1;\n"; break;
            case LP_FSGNJ_S:
                os << "  mov.b32 %w0, " << a0 << "; mov.b32 %w1, " << a1 << "; and.b32 %w0, %w0, 2147483647; and.b32 %w1, %w1, 2147483648; or.b32 %w0, %w0, %w1; mov.b32 " << dst << ", %w0;\n";
                break;
            case LP_FSGNJN_S:
                os << "  mov.b32 %w0, " << a0 << "; mov.b32 %w1, " << a1 << "; and.b32 %w0, %w0, 2147483647; xor.b32 %w1, %w1, 2147483648; and.b32 %w1, %w1, 2147483648; or.b32 %w0, %w0, %w1; mov.b32 " << dst << ", %w0;\n";
                break;
            case LP_FSGNJX_S:
                os << "  mov.b32 %w0, " << a0 << "; mov.b32 %w1, " << a1 << "; and.b32 %w1, %w1, 2147483648; xor.b32 %w0, %w0, %w1; mov.b32 " << dst << ", %w0;\n";
                break;
            case LP_LOAD_INT: {
                const auto& g = pl.mem_groups[nd.mem_grp];
                int64_t boff = nd.mem_rel_off + (int64_t)iter_k * g.stride;
                std::string hp = "%lp_hp" + std::to_string(nd.mem_grp);
                std::string addr = (boff == 0) ? ("[" + hp + "]") : ("[" + hp + " + " + std::to_string(boff) + "]");
                static const char* kLd[7] = {"s8", "s16", "s32", "u64", "u8", "u16", "u32"};
                if (!dst.empty()) os << "  ld.global." << kLd[nd.imm_u32] << " " << dst << ", " << addr << ";\n";
                else              os << "  ld.global.u8 %w0, " << addr << ";\n";
                break;
            }
            case LP_LOAD_F32: {
                const auto& g = pl.mem_groups[nd.mem_grp];
                int64_t boff = nd.mem_rel_off + (int64_t)iter_k * g.stride;
                std::string hp = "%lp_hp" + std::to_string(nd.mem_grp);
                std::string addr = (boff == 0) ? ("[" + hp + "]") : ("[" + hp + " + " + std::to_string(boff) + "]");
                os << "  ld.global.f32 " << dst << ", " << addr << ";\n";
                break;
            }
            case LP_STORE_INT: {
                const auto& g = pl.mem_groups[nd.mem_grp];
                int64_t boff = nd.mem_rel_off + (int64_t)iter_k * g.stride;
                std::string hp = "%lp_hp" + std::to_string(nd.mem_grp);
                std::string addr = (boff == 0) ? ("[" + hp + "]") : ("[" + hp + " + " + std::to_string(boff) + "]");
                static const char* kSt[4] = {"u8", "u16", "u32", "u64"};
                os << "  st.global." << kSt[nd.imm_u32] << " " << addr << ", " << a1 << ";\n";
                break;
            }
            case LP_STORE_F32: {
                const auto& g = pl.mem_groups[nd.mem_grp];
                int64_t boff = nd.mem_rel_off + (int64_t)iter_k * g.stride;
                std::string hp = "%lp_hp" + std::to_string(nd.mem_grp);
                std::string addr = (boff == 0) ? ("[" + hp + "]") : ("[" + hp + " + " + std::to_string(boff) + "]");
                os << "  st.global.f32 " << addr << ", " << a1 << ";\n";
                break;
            }
            default: break;
        }
    };

    // Helper: emit an invariant LpNode (for affine coefficients) into `dst`
    std::unordered_map<int32_t, std::string> inv_cache;
    auto eval_inv_node = [&](auto&& self, std::ostringstream& os, int32_t nid) -> std::string {
        const auto& nd = pl.nodes[nid];
        if (nd.op == LP_CONST_U64) return std::to_string(nd.imm_u64);
        if (nd.op == LP_READ_GPR)  return rname(nd.imm_u32);
        auto cit = inv_cache.find(nid);
        if (cit != inv_cache.end()) return cit->second;
        std::string a0 = (nd.nargs >= 1) ? self(self, os, nd.a[0]) : "";
        std::string a1 = (nd.nargs >= 2) ? self(self, os, nd.a[1]) : "";
        std::string a2 = (nd.nargs >= 3) ? self(self, os, nd.a[2]) : "";
        std::string dst = alloc_u();
        emit_lp_node(os, nd, dst, a0, a1, a2, 0);
        inv_cache[nid] = dst;
        return dst;
    };

    // ========================================================================
    // PATH A: UNCOUNTED PURE COMPUTE SELF-LOOP (Bounded 4x Burst Unrolling!)
    // ========================================================================
    if (!pl.is_counted) {
        std::string lbody = nlbl("L_uc_body"), lchk = nlbl("L_uc_chk"), lcont = nlbl("L_uc_cont");
        uint32_t k_insns = K * pl.n_insns;
        // Pre-check: need (%rem - %w_insns) > K * n_insns
        s << "  setp.lt.u32 %p0, %w_insns, %rem; @!%p0 bra " << epi_label << ";\n"
          << "  sub.u32 %w0, %rem, %w_insns; setp.le.u32 %p0, %w0, " << k_insns << "; @%p0 bra " << epi_label << ";\n"
          << "  mov.u32 %lp_cnt, 1024;\n"
          << lbody << ":\n";

        auto emit_one_uncounted_copy = [&](uint32_t k) {
            std::vector<std::string> vreg(pl.nodes.size());
            uint32_t saved_u = next_u, saved_f = next_f;
            for (const auto& nd : pl.nodes) {
                if (nd.op == LP_CONST_U64) { vreg[nd.id] = std::to_string(nd.imm_u64); continue; }
                if (nd.op == LP_READ_GPR)  { vreg[nd.id] = rname(nd.imm_u32); continue; }
                if (nd.op == LP_READ_FPR)  { vreg[nd.id] = fname(nd.imm_u32); continue; }
                std::string a0 = (nd.nargs >= 1) ? vreg[nd.a[0]] : "";
                std::string a1 = (nd.nargs >= 2) ? vreg[nd.a[1]] : "";
                std::string a2 = (nd.nargs >= 3) ? vreg[nd.a[2]] : "";
                std::string dst = nd.is_fp ? alloc_f() : alloc_u();
                emit_lp_node(s, nd, dst, a0, a1, a2, (int32_t)k);
                vreg[nd.id] = dst;
            }
            // 1) Evaluate branch predicate %p0 BEFORE overwriting live %gx<r> (br_lhs/br_rhs may reference pre-update LP_READ_GPR!)
            const char* cc = (pl.br_f3==0)?"eq.u64":(pl.br_f3==1)?"ne.u64":(pl.br_f3==4)?"lt.s64":
                             (pl.br_f3==5)?"ge.s64":(pl.br_f3==6)?"lt.u64":"ge.u64";
            std::string lex = nlbl("L_uc_ex");
            s << "  setp." << cc << " %p0, " << vreg[pl.br_lhs] << ", " << vreg[pl.br_rhs] << ";\n";

            // 2) Swap-safe commit of all written GPRs/FPRs (mov.u64/mov.f32 never clobber %p0!)
            std::vector<std::pair<uint32_t, std::string>> g_up, f_up;
            for (uint32_t r = 1; r < 32; ++r) {
                if ((pl.gpr_write_mask & (1u << r)) && pl.final_gpr[r] >= 0 && vreg[pl.final_gpr[r]] != rname(r))
                    g_up.push_back({r, vreg[pl.final_gpr[r]]});
            }
            for (uint32_t r = 0; r < 32; ++r) {
                if ((pl.fpr_write_mask & (1u << r)) && pl.final_fpr[r] >= 0 && vreg[pl.final_fpr[r]] != fname(r))
                    f_up.push_back({r, vreg[pl.final_fpr[r]]});
            }
            auto emit_uc_safe_commits = [&](std::vector<std::pair<uint32_t, std::string>>& cm, bool is_fp) {
                std::unordered_set<std::string> dsts;
                for (const auto& kv : cm) dsts.insert(is_fp ? fname(kv.first) : rname(kv.first));
                for (auto& kv : cm) {
                    if (dsts.count(kv.second)) {
                        std::string tmp = is_fp ? alloc_f() : alloc_u();
                        s << (is_fp ? "  mov.f32 " : "  mov.u64 ") << tmp << ", " << kv.second << ";\n";
                        kv.second = tmp;
                    }
                }
                for (const auto& kv : cm) {
                    s << (is_fp ? "  mov.f32 " : "  mov.u64 ") << (is_fp ? fname(kv.first) : rname(kv.first)) << ", " << kv.second << ";\n";
                }
            };
            emit_uc_safe_commits(g_up, false);
            emit_uc_safe_commits(f_up, true);
            if (pl.has_fp_wr) s << "  mov.u32 %fp_dirty, 1;\n";

            s << "  @!%p0 bra " << lex << ";\n";
            cold_ss << lex << ":\n"
                    << "  add.u32 %w_insns, %w_insns, " << ((k + 1) * pl.n_insns) << ";\n"
                    << "  add.u64 %pc, %pc, " << (uint64_t)fall_pc_delta << ";\n";
            if (fall_same_page) cold_ss << "  bra " << fall_label << ";\n";
            else                cold_ss << "  @%p_bare bra " << fall_label << "; bra " << (env.is_macro_shard ? "L_sh_chain" : "L_dispatch") << ";\n";
            next_u = saved_u; next_f = saved_f;
        };

        for (uint32_t k = 0; k < K; ++k) emit_one_uncounted_copy(k);
        s << "  add.u32 %w_insns, %w_insns, " << k_insns << ";\n"
          << "  sub.u32 %lp_cnt, %lp_cnt, 1;\n"
          << "  setp.ne.u32 %p0, %lp_cnt, 0;\n"
          << "  add.u32 %w0, %w_insns, " << k_insns << ";\n"
          << "  setp.lt.and.u32 %p0, %w0, %rem, %p0;\n"
          << "  @%p0 bra " << lbody << ";\n"
          << "  bra " << lchk << ";\n";
        cold_ss << lchk << ":\n"
                << "  setp.ge.u32 %p7, %w_insns, %rem; @%p7 bra " << env.exit_budget_lbl << ";\n";
        emit_loop_irq_check_ptx(cold_ss, env, lcont);
        cold_ss << lcont << ":\n"
                << "  bra " << epi_label << ";\n";
        return true;
    }

    // ========================================================================
    // PATH B: COUNTED INDUCTION SELF-LOOP!
    //   - Exact Trip-Count Hoisting (ZERO intermediate branch checks!)
    //   - Algebraic Affine/LCG Recurrence Collapse & Parallel Expansion
    //   - Associative/Commutative K-Way Accumulator Splitting
    //   - Same-Page Strided Memory Burst (ONE TLB lookup per 4KB page!)
    // ========================================================================
    const uint32_t k_insns = K * pl.n_insns;
    const uint32_t k_shift = log2_pow2_u64(K);
    const uint32_t max_bursts_per_chunk = 4096u / K; // 512 for K=8, 1024 for K=4 -> IRQ every <=4096 iters!

    std::string lhead  = nlbl("L_cb_head");
    std::string lbody  = nlbl("L_cb_body");
    std::string ldone  = nlbl("L_cb_done");
    std::string lirq   = nlbl("L_cb_irq");
    std::string lcont  = nlbl("L_cb_cont");

    s << lhead << ":\n";

    // 1. Compute slice-budget burst cap: m_rem = (%rem > %w_insns) ? ((%rem - %w_insns - 1) / (K * n_insns)) : 0
    //    Fast safe floor-div via power-of-2 shift ceil_log2(k_insns) (ZERO div.u32!)
    uint32_t ki_shift = ceil_log2_u32(k_insns);
    s << "  setp.le.u32 %p0, %rem, %w_insns; @%p0 bra " << epi_label << ";\n"
      << "  sub.u32 %w0, %rem, %w_insns; sub.u32 %w0, %w0, 1;\n"
      << "  shr.u32 %lp_m, %w0, " << ki_shift << ";\n"
      << "  setp.eq.u32 %p0, %lp_m, 0; @%p0 bra " << epi_label << ";\n"
      << "  min.u32 %lp_m, %lp_m, " << max_bursts_per_chunk << ";\n";

    // 2. Compute exact IV burst cap `m_iv` (guaranteed m_iv * K < total_iters_to_exit -> ZERO mid-burst exits!)
    {
        const auto& b = pl.bound;
        std::string iv_r  = rname(b.iv_gpr);
        std::string lim_s = b.lim_is_const ? std::to_string(b.lim_const) : rname(b.lim_gpr);
        uint64_t astep    = (b.step > 0) ? (uint64_t)b.step : (uint64_t)(-b.step);
        uint32_t st_sh    = log2_pow2_u64(astep);

        if (b.iv_is_32bit) {
            // 32-bit sign-extended IV: verify BOTH iv and lim are sign-extended 32-bit & non-wrapping!
            s << "  cvt.u32.u64 %w1, " << iv_r << "; cvt.s64.s32 %t0, %w1; setp.ne.u64 %p0, %t0, " << iv_r << "; @%p0 bra " << epi_label << ";\n";
            if (!b.lim_is_const) {
                s << "  cvt.u32.u64 %w2, " << lim_s << "; cvt.s64.s32 %t0, %w2; setp.ne.u64 %p0, %t0, " << lim_s << "; @%p0 bra " << epi_label << ";\n";
            } else {
                int64_t se = (int64_t)(int32_t)b.lim_const;
                if ((uint64_t)se != b.lim_const) {
                    // Impossible for sext32 IV to equal non-sext32 constant -> skip burst safely
                    s << "  bra " << epi_label << ";\n";
                }
                s << "  mov.u32 %w2, " << (uint32_t)b.lim_const << ";\n";
            }
            if (b.step > 0) {
                if (b.rel == BR_LTU || b.rel == BR_LEU) {
                    // Require 0 <= iv < lim (signed 32-bit) so unsigned order matches signed non-wrapping order!
                    s << "  setp.lt.s32 %p0, %w1, 0; @%p0 bra " << epi_label << ";\n";
                }
                s << "  setp.ge.s32 %p0, %w1, %w2; @%p0 bra " << epi_label << ";\n"
                  << "  sub.u32 %w0, %w2, %w1;\n"; // exact positive distance in [1, 2^31-1]
                if (b.rel == BR_NE && astep > 1) {
                    s << "  and.b32 %w3, %w0, " << (astep - 1) << "; setp.ne.u32 %p0, %w3, 0; @%p0 bra " << epi_label << ";\n";
                }
                // safe_taken = (dist - 1) / astep (for NE/LT/LTU; for LE/LEU, dist / astep, so (dist-1)/astep is safe lower bound!)
                s << "  sub.u32 %w0, %w0, 1;\n";
                if (st_sh + k_shift > 0) s << "  shr.u32 %w0, %w0, " << (st_sh + k_shift) << ";\n";
            } else {
                // b.step < 0
                if (b.rel == BR_GTU || b.rel == BR_GEU) {
                    s << "  setp.lt.s32 %p0, %w2, 0; @%p0 bra " << epi_label << ";\n";
                }
                s << "  setp.le.s32 %p0, %w1, %w2; @%p0 bra " << epi_label << ";\n"
                  << "  sub.u32 %w0, %w1, %w2;\n";
                if (b.rel == BR_NE && astep > 1) {
                    s << "  and.b32 %w3, %w0, " << (astep - 1) << "; setp.ne.u32 %p0, %w3, 0; @%p0 bra " << epi_label << ";\n";
                }
                s << "  sub.u32 %w0, %w0, 1;\n";
                if (st_sh + k_shift > 0) s << "  shr.u32 %w0, %w0, " << (st_sh + k_shift) << ";\n";
            }
            s << "  setp.eq.u32 %p0, %w0, 0; @%p0 bra " << epi_label << ";\n"
              << "  min.u32 %lp_m, %lp_m, %w0;\n";
        } else {
            // 64-bit IV: exact wraparound-safe / overflow-safe distance!
            if (b.step > 0) {
                if (b.rel == BR_NE) {
                    s << "  sub.u64 %t0, " << lim_s << ", " << iv_r << ";\n"
                      << "  setp.le.u64 %p0, %t0, " << (astep * K) << "; @%p0 bra " << epi_label << ";\n";
                    if (astep > 1) {
                        s << "  and.b64 %t1, %t0, " << (astep - 1) << "; setp.ne.u64 %p0, %t1, 0; @%p0 bra " << epi_label << ";\n";
                    }
                    s << "  sub.u64 %t0, %t0, 1;\n";
                } else {
                    const char* fail_cc = (b.rel == BR_LT || b.rel == BR_LE) ? "ge.s64" : "ge.u64";
                    s << "  setp." << fail_cc << " %p0, " << iv_r << ", " << lim_s << "; @%p0 bra " << epi_label << ";\n"
                      << "  sub.u64 %t0, " << lim_s << ", " << iv_r << ";\n"
                      << "  sub.u64 %t0, %t0, 1;\n";
                }
            } else {
                // b.step < 0
                if (b.rel == BR_NE) {
                    s << "  sub.u64 %t0, " << iv_r << ", " << lim_s << ";\n"
                      << "  setp.le.u64 %p0, %t0, " << (astep * K) << "; @%p0 bra " << epi_label << ";\n";
                    if (astep > 1) {
                        s << "  and.b64 %t1, %t0, " << (astep - 1) << "; setp.ne.u64 %p0, %t1, 0; @%p0 bra " << epi_label << ";\n";
                    }
                    s << "  sub.u64 %t0, %t0, 1;\n";
                } else {
                    const char* fail_cc = (b.rel == BR_GT || b.rel == BR_GE) ? "le.s64" : "le.u64";
                    s << "  setp." << fail_cc << " %p0, " << iv_r << ", " << lim_s << "; @%p0 bra " << epi_label << ";\n"
                      << "  sub.u64 %t0, " << iv_r << ", " << lim_s << ";\n"
                      << "  sub.u64 %t0, %t0, 1;\n";
                }
            }
            if (st_sh + k_shift > 0) s << "  shr.u64 %t0, %t0, " << (st_sh + k_shift) << ";\n";
            s << "  setp.eq.u64 %p0, %t0, 0; @%p0 bra " << epi_label << ";\n"
              << "  min.u64 %t0, %t0, " << max_bursts_per_chunk << ";\n"
              << "  cvt.u32.u64 %w0, %t0;\n"
              << "  min.u32 %lp_m, %lp_m, %w0;\n";
        }
    }

    // 3. Same-Page Strided Memory Groups: clamp %lp_m by m_page & perform ONE TLB/Bare+SMC translation!
    //    On ANY unaligned / page-boundary / TLB miss / SMC-protected page -> fall straight to epi_label!
    for (size_t gi = 0; gi < pl.mem_groups.size(); ++gi) {
        const auto& g = pl.mem_groups[gi];
        std::string hp = "%lp_hp" + std::to_string(gi);
        int64_t astr = (g.stride >= 0) ? g.stride : -g.stride;
        int64_t per_span = g.off_hi - g.off_lo;
        int64_t single_span = (int64_t)(K - 1) * astr + per_span;

        // Compute base_start = addr_0 + off_lo into %va
        if (!g.is_indexed) {
            if (g.off_lo == 0) s << "  mov.u64 %va, " << rname(g.base_gpr) << ";\n";
            else               s << "  add.u64 %va, " << rname(g.base_gpr) << ", " << (uint64_t)g.off_lo << ";\n";
        } else {
            if (g.idx_sh == 0) s << "  add.u64 %va, " << rname(g.base_gpr) << ", " << rname(g.idx_iv_gpr) << ";\n";
            else               s << "  shl.b64 %t0, " << rname(g.idx_iv_gpr) << ", " << g.idx_sh << "; add.u64 %va, " << rname(g.base_gpr) << ", %t0;\n";
            if (g.off_lo != 0) s << "  add.u64 %va, %va, " << (uint64_t)g.off_lo << ";\n";
        }
        s << "  cvt.u32.u64 %w0, %va;\n";
        if (g.max_align > 1) {
            s << "  and.b32 %w1, %w0, " << (g.max_align - 1) << "; setp.ne.u32 %p0, %w1, 0; @%p0 bra " << epi_label << ";\n";
        }
        // Page bound & m_page calculation
        if (g.stride > 0) {
            uint32_t bstr_sh = log2_pow2_u64((uint64_t)g.stride * K);
            s << "  and.b32 %w1, %w0, 4095;\n"
              << "  setp.gt.u32 %p0, %w1, " << (4096 - single_span) << "; @%p0 bra " << epi_label << ";\n"
              << "  sub.u32 %w2, " << (4096 - single_span) << ", %w1;\n"
              << "  shr.u32 %w2, %w2, " << bstr_sh << "; add.u32 %w2, %w2, 1;\n"
              << "  min.u32 %lp_m, %lp_m, %w2;\n";
        } else if (g.stride < 0) {
            uint32_t bstr_sh = log2_pow2_u64((uint64_t)astr * K);
            // Highest byte accessed is addr_0 + off_hi - 1 = %va + per_span - 1
            s << "  add.u32 %w1, %w0, " << (uint32_t)(per_span - 1) << "; and.b32 %w1, %w1, 4095; add.u32 %w1, %w1, 1;\n"
              << "  setp.lt.u32 %p0, %w1, " << (uint32_t)single_span << "; @%p0 bra " << epi_label << ";\n"
              << "  sub.u32 %w2, %w1, " << (uint32_t)single_span << ";\n"
              << "  shr.u32 %w2, %w2, " << bstr_sh << "; add.u32 %w2, %w2, 1;\n"
              << "  min.u32 %lp_m, %lp_m, %w2;\n";
        } else {
            // Invariant pointer: just verify [off_lo, off_hi) fits in 1 page
            if (per_span > (int64_t)g.max_align) {
                s << "  and.b32 %w1, %w0, 4095; setp.gt.u32 %p0, %w1, " << (4096 - per_span) << "; @%p0 bra " << epi_label << ";\n";
            }
        }
        // Single fast translation of %va (100% Bare + 256B-SMC + Sv39/Sv48 exact; miss -> epi_label!)
        std::string ltok = nlbl("L_mtok");
        s << "  and.b64 %vpg, %va, 18446744073709547520;\n";
        if (!g.is_write) {
            if (env.has_l0_cache) {
                s << "  setp.eq.u64 %p0, %vpg, %l0_rtag; mov.u64 %delta, %l0_rdelta; @%p0 bra " << ltok << ";\n";
            }
            s << "  sub.u64 %t1, %va, " << PHYS_RAM_BASE << "; add.u64 %t2, %t1, 4096;\n"
              << "  setp.ge.and.u64 %p0, %va, " << PHYS_RAM_BASE << ", %p_bare;\n"
              << "  setp.le.and.u64 %p0, %t2, %rsz, %p0;\n"
              << "  mov.u64 %delta, %ram_bias; @%p0 bra " << ltok << ";\n"
              << "  shr.u32 %w1, %w0, 12; shr.u32 %w2, %w1, 11; xor.b32 %w1, %w1, %w2; and.b32 %w1, %w1, %tlb_mask;\n"
              << "  shl.b32 %soff, %w1, 4; add.u32 %soff, %tlb_sbase, %soff; ld.shared.v2.u64 {%tag, %delta}, [%soff];\n"
              << "  or.b64 %vpg_ctx, %vpg, %tlb_ctx; and.b64 %chk64, %tag, 18446744073709551612;\n"
              << "  setp.ne.u64 %p0, %chk64, %vpg_ctx; @%p0 bra " << epi_label << ";\n"
              << ltok << ":\n"
              << "  add.u64 " << hp << ", %va, %delta;\n";
        } else {
            std::string lsv = nlbl("L_msv"), lsmcok = nlbl("L_msmc");
            if (env.has_l0_cache) {
                s << "  setp.eq.u64 %p0, %vpg, %l0_wtag; mov.u64 %delta, %l0_wdelta; @%p0 bra " << ltok << ";\n";
            }
            s << "  @!%p_bare bra " << lsv << ";\n"
              << "  sub.u64 %t1, %va, " << PHYS_RAM_BASE << "; add.u64 %t2, %t1, 4096;\n"
              << "  setp.lt.u64 %p0, %va, " << PHYS_RAM_BASE << "; setp.gt.or.u64 %p0, %t2, %rsz, %p0; @%p0 bra " << epi_label << ";\n";
            if (env.is_macro_shard) {
                s << "  ld.shared.u64 %bmap, [%sregs + 352];\n";
            }
            s << "  setp.eq.u64 %p0, %bmap, 0; @%p0 bra " << lsmcok << ";\n"
              << "  shr.u64 %t2, %t1, 12; shr.u64 %t3, %t2, 1; shl.b64 %t3, %t3, 2; add.u64 %t3, %bmap, %t3;\n"
              << "  ld.global.u32 %w1, [%t3]; cvt.u32.u64 %w2, %t2; and.b32 %w2, %w2, 1; shl.b32 %w2, %w2, 4;\n"
              << "  shr.u32 %w1, %w1, %w2; and.b32 %w1, %w1, 65535; setp.ne.u32 %p0, %w1, 0; @%p0 bra " << epi_label << ";\n"
              << lsmcok << ":\n"
              << "  mov.u64 %delta, %ram_bias;\n";
            if (env.has_l0_cache) s << "  mov.u64 %l0_wtag, %vpg; mov.u64 %l0_wdelta, %ram_bias;\n";
            s << "  bra " << ltok << ";\n"
              << lsv << ":\n"
              << "  shr.u32 %w1, %w0, 12; shr.u32 %w2, %w1, 11; xor.b32 %w1, %w1, %w2; and.b32 %w1, %w1, %tlb_mask;\n"
              << "  shl.b32 %soff, %w1, 4; add.u32 %soff, %tlb_sbase, %soff; ld.shared.v2.u64 {%tag, %delta}, [%soff];\n"
              << "  or.b64 %vpg_ctx, %vpg, %tlb_ctx; and.b64 %chk64, %tag, 18446744073709551549;\n"
              << "  setp.ne.u64 %p0, %chk64, %vpg_ctx; @%p0 bra " << epi_label << ";\n"
              << ltok << ":\n"
              << "  add.u64 " << hp << ", %va, %delta;\n";
        }
    }

    // Save initial burst count %lp_m0 = %lp_m; %lp_cnt = %lp_m
    s << "  mov.u32 %lp_m0, %lp_m; mov.u32 %lp_cnt, %lp_m;\n";

    // 4. Preheader: Precompute Algebraic Affine Recurrence Powers & Initialize Split Reduction Accumulators!
    struct AffRegs {
        const AffRec* rec = nullptr;
        // For standalone: single (ak, ck, dk) for step K
        std::string ak, ck, dk;
        bool ak_is_const = true, ck_is_const = true, dk_is_const = true;
        uint64_t ak_c = 1, ck_c = 0, dk_c = 0;
        // For parallel: arrays [1..K] of (a_j, d_j)
        std::vector<std::string> pa, pd;
        std::vector<bool> pa_c_ok, pd_c_ok;
        std::vector<uint64_t> pa_c, pd_c;
    };
    std::unordered_map<uint32_t, AffRegs> aff_regs;

    for (const auto& ar : pl.aff_recs) {
        AffRegs reg_info;
        reg_info.rec = &ar;
        auto msk = [&](uint64_t v) { return ar.is_32bit ? (v & 0xFFFFFFFFULL) : v; };

        if (ar.standalone) {
            bool all_const = ar.a_is_const && ar.c_is_const && ar.d_is_const;
            if (all_const) {
                // Compile-time exact O(log K) doubling! ZERO runtime preheader instructions!
                uint64_t A = ar.has_a ? msk(ar.a_const) : 1ULL;
                uint64_t C = ar.has_c ? msk(ar.c_const) : 0ULL;
                uint64_t D = ar.has_d ? msk(ar.d_const) : 0ULL;
                uint64_t S = msk((uint64_t)ar.c_iv_step);
                for (uint32_t p = 1; p < K; p <<= 1) {
                    uint64_t nA = msk(A * A);
                    uint64_t nC = msk(A * C + C);
                    uint64_t nD = msk(A * D + C * S + D);
                    uint64_t nS = msk(S + S);
                    A = nA; C = nC; D = nD; S = nS;
                }
                reg_info.ak_is_const = true; reg_info.ak_c = A;
                reg_info.ck_is_const = true; reg_info.ck_c = C;
                reg_info.dk_is_const = true; reg_info.dk_c = D;
            } else {
                // Runtime O(log K) doubling ONCE in the burst preheader!
                std::string rA = alloc_u(), rD = alloc_u(), rC;
                if (!ar.has_a)          s << "  mov.u64 " << rA << ", 1;\n";
                else if (ar.a_is_const) s << "  mov.u64 " << rA << ", " << msk(ar.a_const) << ";\n";
                else {
                    std::string ae = eval_inv_node(eval_inv_node, s, ar.a_node);
                    s << "  mov.u64 " << rA << ", " << ae << ";\n";
                }
                if (!ar.has_d)          s << "  mov.u64 " << rD << ", 0;\n";
                else if (ar.d_is_const) s << "  mov.u64 " << rD << ", " << msk(ar.d_const) << ";\n";
                else {
                    std::string de = eval_inv_node(eval_inv_node, s, ar.d_node);
                    s << "  mov.u64 " << rD << ", " << de << ";\n";
                }
                if (ar.has_c) {
                    rC = alloc_u();
                    if (ar.c_is_const) s << "  mov.u64 " << rC << ", " << msk(ar.c_const) << ";\n";
                    else {
                        std::string ce = eval_inv_node(eval_inv_node, s, ar.c_node);
                        s << "  mov.u64 " << rC << ", " << ce << ";\n";
                    }
                }
                uint64_t S = (uint64_t)ar.c_iv_step;
                for (uint32_t p = 1; p < K; p <<= 1) {
                    if (ar.has_c) {
                        s << "  mad.lo.u64 %t0, " << rA << ", " << rD << ", " << rD << ";\n"
                          << "  mad.lo.u64 " << rD << ", " << rC << ", " << S << ", %t0;\n"
                          << "  mad.lo.u64 " << rC << ", " << rA << ", " << rC << ", " << rC << ";\n";
                    } else {
                        s << "  mad.lo.u64 " << rD << ", " << rA << ", " << rD << ", " << rD << ";\n";
                    }
                    if (ar.has_a) s << "  mul.lo.u64 " << rA << ", " << rA << ", " << rA << ";\n";
                    S += S;
                }
                reg_info.ak_is_const = !ar.has_a; reg_info.ak_c = 1; reg_info.ak = rA;
                reg_info.ck_is_const = !ar.has_c; reg_info.ck_c = 0; reg_info.ck = rC;
                reg_info.dk_is_const = false;     reg_info.dk = rD;
            }
        } else if (ar.parallel) {
            // Parallel expansion: precompute (A^j, D_j) for j = 1 .. K so x_1..x_K compute in O(1) depth!
            reg_info.pa.resize(K + 1); reg_info.pd.resize(K + 1);
            reg_info.pa_c_ok.assign(K + 1, false); reg_info.pd_c_ok.assign(K + 1, false);
            reg_info.pa_c.assign(K + 1, 0); reg_info.pd_c.assign(K + 1, 0);
            if (ar.a_is_const && ar.d_is_const) {
                uint64_t A1 = ar.has_a ? msk(ar.a_const) : 1ULL;
                uint64_t D1 = ar.has_d ? msk(ar.d_const) : 0ULL;
                uint64_t Aj = 1ULL, Dj = 0ULL;
                for (uint32_t j = 1; j <= K; ++j) {
                    Dj = msk(A1 * Dj + D1);
                    Aj = msk(A1 * Aj);
                    reg_info.pa_c_ok[j] = true; reg_info.pa_c[j] = Aj;
                    reg_info.pd_c_ok[j] = true; reg_info.pd_c[j] = Dj;
                }
            } else {
                std::string a1 = !ar.has_a ? "1" : (ar.a_is_const ? std::to_string(msk(ar.a_const)) : eval_inv_node(eval_inv_node, s, ar.a_node));
                std::string d1 = !ar.has_d ? "0" : (ar.d_is_const ? std::to_string(msk(ar.d_const)) : eval_inv_node(eval_inv_node, s, ar.d_node));
                reg_info.pa[1] = alloc_u(); reg_info.pd[1] = alloc_u();
                s << "  mov.u64 " << reg_info.pa[1] << ", " << a1 << ";\n"
                  << "  mov.u64 " << reg_info.pd[1] << ", " << d1 << ";\n";
                for (uint32_t j = 2; j <= K; ++j) {
                    reg_info.pa[j] = alloc_u(); reg_info.pd[j] = alloc_u();
                    s << "  mul.lo.u64 " << reg_info.pa[j] << ", " << reg_info.pa[j - 1] << ", " << reg_info.pa[1] << ";\n"
                      << "  mad.lo.u64 " << reg_info.pd[j] << ", " << reg_info.pa[1] << ", " << reg_info.pd[j - 1] << ", " << reg_info.pd[1] << ";\n";
                }
            }
        }
        aff_regs[ar.gpr] = std::move(reg_info);
    }

    // Initialize K independent accumulators for each split reduction
    struct RedRegs {
        const RedVar* rv = nullptr;
        std::vector<std::string> acc; // size K: acc[0] = %gx<r>, acc[1..K-1] = %lp_u..
    };
    std::unordered_map<uint32_t, RedRegs> red_regs;
    for (const auto& rv : pl.reds) {
        RedRegs rr;
        rr.rv = &rv;
        rr.acc.resize(K);
        rr.acc[0] = rname(rv.gpr);
        uint64_t id_val = (rv.kind == RED_AND64) ? ~0ULL : 0ULL;
        for (uint32_t k = 1; k < K; ++k) {
            rr.acc[k] = alloc_u();
            s << "  mov.u64 " << rr.acc[k] << ", " << id_val << ";\n";
        }
        red_regs[rv.gpr] = std::move(rr);
    }

    // Build sets for fast lookup during K-copy body emission
    std::unordered_map<uint32_t, IvVar> iv_by_gpr;
    for (const auto& iv : pl.ivs) iv_by_gpr[iv.gpr] = iv;

    // ========================================================================
    // 5. INNER BURST LOOP BODY (`L_cb_body`): K unrolled iterations, ZERO branches!
    // ========================================================================
    s << lbody << ":\n";

    // Track per-copy values for parallel affine vars (computed upfront in O(1) depth!)
    std::unordered_map<uint32_t, std::vector<std::string>> par_aff_vals;

    for (const auto& kv : aff_regs) {
        const auto& ar_info = kv.second;
        if (!ar_info.rec->parallel) continue;
        uint32_t r = kv.first;
        std::vector<std::string> xs(K + 1);
        xs[0] = rname(r);
        for (uint32_t j = 1; j <= K; ++j) {
            xs[j] = alloc_u();
            std::string aj = ar_info.pa_c_ok[j] ? std::to_string(ar_info.pa_c[j]) : ar_info.pa[j];
            std::string dj = ar_info.pd_c_ok[j] ? std::to_string(ar_info.pd_c[j]) : ar_info.pd[j];
            if (ar_info.rec->is_32bit) {
                s << "  cvt.u32.u64 %w0, " << xs[0] << ";\n";
                if (ar_info.pa_c_ok[j] && ar_info.pd_c_ok[j])
                    s << "  mad.lo.u32 %w0, %w0, " << (uint32_t)ar_info.pa_c[j] << ", " << (uint32_t)ar_info.pd_c[j] << ";\n";
                else
                    s << "  cvt.u32.u64 %w1, " << aj << "; cvt.u32.u64 %w2, " << dj << "; mad.lo.u32 %w0, %w0, %w1, %w2;\n";
                s << "  cvt.s64.s32 " << xs[j] << ", %w0;\n";
            } else {
                s << "  mad.lo.u64 " << xs[j] << ", " << xs[0] << ", " << aj << ", " << dj << ";\n";
            }
        }
        par_aff_vals[r] = std::move(xs);
    }

    // If pure-load loop (has_mem && !has_stores), issue ALL K copies' loads upfront for maximum MLP!
    std::vector<std::vector<std::string>> preloaded(K);
    if (pl.has_mem && !pl.has_stores) {
        for (uint32_t k = 0; k < K; ++k) {
            preloaded[k].resize(pl.nodes.size());
            for (const auto& nd : pl.nodes) {
                if (!lp_is_load(nd.op)) continue;
                std::string dst = nd.is_fp ? alloc_f() : alloc_u();
                emit_lp_node(s, nd, dst, "", "", "", (int32_t)k);
                preloaded[k][nd.id] = dst;
            }
        }
    }

    // Determine which nodes are actually needed for non-collapsed, non-IV computations!
    std::vector<uint8_t> need_in_copy(pl.nodes.size(), 0);
    auto mark_need = [&](auto&& self, int32_t id) -> void {
        if (id < 0 || need_in_copy[id]) return;
        need_in_copy[id] = 1;
        for (int k = 0; k < pl.nodes[id].nargs; ++k) self(self, pl.nodes[id].a[k]);
    };
    for (uint32_t r = 1; r < 32; ++r) {
        if (!(pl.gpr_write_mask & (1u << r))) continue;
        if (iv_by_gpr.count(r)) continue;
        if (aff_regs.count(r)) continue;
        if (red_regs.count(r)) { mark_need(mark_need, red_regs[r].rv->rhs_node); continue; }
        mark_need(mark_need, pl.final_gpr[r]);
    }
    for (uint32_t r = 0; r < 32; ++r) {
        if (pl.fpr_write_mask & (1u << r)) mark_need(mark_need, pl.final_fpr[r]);
    }
    for (const auto& nd : pl.nodes) {
        if (lp_is_store(nd.op)) mark_need(mark_need, nd.id);
    }

    // Check if any needed node reads an IV (so we supply iv_0 + k*step!)
    uint32_t iv_read_in_copy = 0;
    for (const auto& nd : pl.nodes) {
        if (need_in_copy[nd.id] && nd.op == LP_READ_GPR && iv_by_gpr.count(nd.imm_u32)) {
            iv_read_in_copy |= (1u << nd.imm_u32);
        }
    }

    // Track current SSA register for non-IV, non-aff, non-red GPRs & FPRs across copies 0..K-1
    std::string live_g[32], live_f[32];
    for (uint32_t r = 1; r < 32; ++r) live_g[r] = rname(r);
    for (uint32_t r = 0; r < 32; ++r) live_f[r] = fname(r);

    // Emit copies k = 0 .. K-1 (skipping completely if EVERYTHING is collapsed into standalone affine + IVs!)
    bool any_copy_work = !pl.reds.empty() || pl.has_stores || (pl.fpr_write_mask != 0);
    for (uint32_t r = 1; r < 32; ++r) {
        if ((pl.gpr_write_mask & (1u << r)) && !iv_by_gpr.count(r) && !aff_regs.count(r) && !red_regs.count(r))
            any_copy_work = true;
    }

    if (any_copy_work) {
        for (uint32_t k = 0; k < K; ++k) {
            uint32_t iter_u = next_u, iter_f = next_f;
            std::vector<std::string> vreg(pl.nodes.size());

            // Pre-compute shifted IVs for copy k if read by body!
            std::unordered_map<uint32_t, std::string> iv_k_reg;
            for (const auto& iv : pl.ivs) {
                if (!(iv_read_in_copy & (1u << iv.gpr))) continue;
                if (k == 0) {
                    iv_k_reg[iv.gpr] = rname(iv.gpr);
                } else {
                    std::string tmp = alloc_u();
                    int64_t delta = (int64_t)k * iv.step;
                    if (iv.is_32bit) {
                        s << "  cvt.u32.u64 %w0, " << rname(iv.gpr) << "; add.u32 %w0, %w0, " << (uint32_t)(int32_t)delta << "; cvt.s64.s32 " << tmp << ", %w0;\n";
                    } else {
                        s << "  add.u64 " << tmp << ", " << rname(iv.gpr) << ", " << (uint64_t)delta << ";\n";
                    }
                    iv_k_reg[iv.gpr] = tmp;
                }
            }

            // Count node uses in this copy so last-writer can target %gx<r> directly (zero redundant movs!)
            for (const auto& nd : pl.nodes) {
                if (!need_in_copy[nd.id]) continue;
                if (nd.op == LP_CONST_U64) { vreg[nd.id] = std::to_string(nd.imm_u64); continue; }
                if (nd.op == LP_READ_GPR) {
                    uint32_t r = nd.imm_u32;
                    if (iv_k_reg.count(r)) vreg[nd.id] = iv_k_reg[r];
                    else if (par_aff_vals.count(r)) vreg[nd.id] = par_aff_vals[r][k];
                    else vreg[nd.id] = live_g[r];
                    continue;
                }
                if (nd.op == LP_READ_FPR) { vreg[nd.id] = live_f[nd.imm_u32]; continue; }
                if (lp_is_load(nd.op) && !preloaded[k].empty() && !preloaded[k][nd.id].empty()) {
                    vreg[nd.id] = preloaded[k][nd.id];
                    continue;
                }
                std::string a0 = (nd.nargs >= 1 && nd.a[0] >= 0) ? vreg[nd.a[0]] : "";
                std::string a1 = (nd.nargs >= 2 && nd.a[1] >= 0) ? vreg[nd.a[1]] : "";
                std::string a2 = (nd.nargs >= 3 && nd.a[2] >= 0) ? vreg[nd.a[2]] : "";
                std::string dst;
                if (!lp_is_store(nd.op)) {
                    // Use %t2/%t3 or %lp_u for intermediates
                    dst = nd.is_fp ? alloc_f() : alloc_u();
                }
                emit_lp_node(s, nd, dst, a0, a1, a2, (int32_t)k);
                vreg[nd.id] = dst;
            }

            // Update split reduction accumulators for copy k!
            for (const auto& rv : pl.reds) {
                const std::string& acc_r = red_regs[rv.gpr].acc[k];
                const std::string& rhs_s = vreg[rv.rhs_node];
                switch (rv.kind) {
                    case RED_ADD64: s << "  add.u64 " << acc_r << ", " << acc_r << ", " << rhs_s << ";\n"; break;
                    case RED_XOR64: s << "  xor.b64 " << acc_r << ", " << acc_r << ", " << rhs_s << ";\n"; break;
                    case RED_OR64:  s << "  or.b64  " << acc_r << ", " << acc_r << ", " << rhs_s << ";\n"; break;
                    case RED_AND64: s << "  and.b64 " << acc_r << ", " << acc_r << ", " << rhs_s << ";\n"; break;
                    case RED_ADD32: s << "  add.u64 " << acc_r << ", " << acc_r << ", " << rhs_s << ";\n"; break; // sext32 once on merge!
                    default: break;
                }
            }

            // Update serial GPRs / FPRs (skipping dead-between-copies scratch GPRs on copies 0..K-2,
            // committing ALL written GPRs cleanly on copy K-1 so architectural state is 100% exact!)
            bool is_last = (k + 1 == K);
            // Collect updates (handle swap safely)
            std::vector<std::pair<uint32_t, std::string>> g_up, f_up;
            for (uint32_t r = 1; r < 32; ++r) {
                if (!(pl.gpr_write_mask & (1u << r))) continue;
                if (iv_by_gpr.count(r) || aff_regs.count(r) || red_regs.count(r)) continue;
                if (!is_last && !(pl.gpr_read_mask & (1u << r))) continue; // scratch overwritten next copy!
                if (pl.final_gpr[r] >= 0 && vreg[pl.final_gpr[r]] != rname(r))
                    g_up.push_back({r, vreg[pl.final_gpr[r]]});
            }
            for (uint32_t r = 0; r < 32; ++r) {
                if (!(pl.fpr_write_mask & (1u << r))) continue;
                if (!is_last && !(pl.fpr_read_mask & (1u << r))) continue;
                if (pl.final_fpr[r] >= 0 && vreg[pl.final_fpr[r]] != fname(r))
                    f_up.push_back({r, vreg[pl.final_fpr[r]]});
            }
            // Safe commit: copy any arch-reg source that is also a destination into a temp first!
            auto emit_safe_commits = [&](std::vector<std::pair<uint32_t, std::string>>& cm, bool is_fp) {
                std::unordered_set<std::string> dsts;
                for (const auto& kv : cm) dsts.insert(is_fp ? fname(kv.first) : rname(kv.first));
                for (auto& kv : cm) {
                    if (dsts.count(kv.second)) {
                        std::string tmp = is_fp ? alloc_f() : alloc_u();
                        s << (is_fp ? "  mov.f32 " : "  mov.u64 ") << tmp << ", " << kv.second << ";\n";
                        kv.second = tmp;
                    }
                }
                for (const auto& kv : cm) {
                    s << (is_fp ? "  mov.f32 " : "  mov.u64 ") << (is_fp ? fname(kv.first) : rname(kv.first)) << ", " << kv.second << ";\n";
                }
            };
            emit_safe_commits(g_up, false);
            emit_safe_commits(f_up, true);

            next_u = iter_u; next_f = iter_f;
        }
    }

    // Update standalone & parallel affine recurrences ONCE per K iterations!
    for (const auto& kv : aff_regs) {
        uint32_t r = kv.first;
        const auto& ai = kv.second;
        const auto& ar = *ai.rec;
        if (ar.standalone) {
            if (ar.is_32bit) {
                s << "  cvt.u32.u64 %w0, " << rname(r) << ";\n";
                if (ai.ak_is_const && ai.dk_is_const && !ar.has_c) {
                    if (ai.ak_c == 1) s << "  add.u32 %w0, %w0, " << (uint32_t)ai.dk_c << ";\n";
                    else              s << "  mad.lo.u32 %w0, %w0, " << (uint32_t)ai.ak_c << ", " << (uint32_t)ai.dk_c << ";\n";
                } else {
                    std::string ak_s = ai.ak_is_const ? std::to_string((uint32_t)ai.ak_c) : "%w1";
                    std::string dk_s = ai.dk_is_const ? std::to_string((uint32_t)ai.dk_c) : "%w2";
                    if (!ai.ak_is_const) s << "  cvt.u32.u64 %w1, " << ai.ak << ";\n";
                    if (!ai.dk_is_const) s << "  cvt.u32.u64 %w2, " << ai.dk << ";\n";
                    s << "  mad.lo.u32 %w0, %w0, " << ak_s << ", " << dk_s << ";\n";
                    if (ar.has_c) {
                        s << "  cvt.u32.u64 %w3, " << rname(ar.c_iv_gpr) << ";\n";
                        if (ai.ck_is_const) s << "  mad.lo.u32 %w0, %w3, " << (uint32_t)ai.ck_c << ", %w0;\n";
                        else                s << "  cvt.u32.u64 %w4, " << ai.ck << "; mad.lo.u32 %w0, %w3, %w4, %w0;\n";
                    }
                }
                s << "  cvt.s64.s32 " << rname(r) << ", %w0;\n";
            } else {
                std::string ak_s = ai.ak_is_const ? std::to_string(ai.ak_c) : ai.ak;
                std::string dk_s = ai.dk_is_const ? std::to_string(ai.dk_c) : ai.dk;
                if (ai.ak_is_const && ai.ak_c == 1) {
                    if (!ai.dk_is_const || ai.dk_c != 0)
                        s << "  add.u64 " << rname(r) << ", " << rname(r) << ", " << dk_s << ";\n";
                } else {
                    s << "  mad.lo.u64 " << rname(r) << ", " << rname(r) << ", " << ak_s << ", " << dk_s << ";\n";
                }
                if (ar.has_c) {
                    std::string ck_s = ai.ck_is_const ? std::to_string(ai.ck_c) : ai.ck;
                    s << "  mad.lo.u64 " << rname(r) << ", " << rname(ar.c_iv_gpr) << ", " << ck_s << ", " << rname(r) << ";\n";
                }
            }
        } else if (ar.parallel) {
            s << "  mov.u64 " << rname(r) << ", " << par_aff_vals[r][K] << ";\n";
        }
    }

    // Advance ALL linear IVs by K * step ONCE per burst!
    for (const auto& iv : pl.ivs) {
        int64_t kstep = (int64_t)K * iv.step;
        if (iv.is_32bit) {
            s << "  cvt.u32.u64 %w0, " << rname(iv.gpr) << "; add.u32 %w0, %w0, " << (uint32_t)(int32_t)kstep
              << "; cvt.s64.s32 " << rname(iv.gpr) << ", %w0;\n";
        } else {
            s << "  add.u64 " << rname(iv.gpr) << ", " << rname(iv.gpr) << ", " << (uint64_t)kstep << ";\n";
        }
    }

    // Advance strided host pointers by K * stride ONCE per burst!
    for (size_t gi = 0; gi < pl.mem_groups.size(); ++gi) {
        if (pl.mem_groups[gi].stride != 0) {
            int64_t kstr = (int64_t)K * pl.mem_groups[gi].stride;
            s << "  add.u64 %lp_hp" << gi << ", %lp_hp" << gi << ", " << (uint64_t)kstr << ";\n";
        }
    }

    // Single tight 32-bit inner loop backedge (ZERO BSSY, ZERO BSYNC, ZERO %rem/%chk!)
    s << "  sub.u32 %lp_cnt, %lp_cnt, 1;\n"
      << "  setp.ne.u32 %p0, %lp_cnt, 0;\n"
      << "  @%p0 bra " << lbody << ";\n";

    // ========================================================================
    // 6. BURST CHUNK EXIT (`L_cb_done`): Merge Split Accumulators & Account Once!
    // ========================================================================
    s << ldone << ":\n";
    if (pl.has_fp_wr) s << "  mov.u32 %fp_dirty, 1;\n";

    // Balanced binary tree merge of split reduction accumulators back into %gx<r>!
    for (const auto& rv : pl.reds) {
        const auto& acc = red_regs[rv.gpr].acc;
        const char* op_str = (rv.kind == RED_XOR64) ? "xor.b64" :
                             (rv.kind == RED_OR64)  ? "or.b64"  :
                             (rv.kind == RED_AND64) ? "and.b64" : "add.u64";
        for (uint32_t stride = K / 2; stride >= 1; stride >>= 1) {
            for (uint32_t j = 0; j < stride; ++j) {
                s << "  " << op_str << " " << acc[j] << ", " << acc[j] << ", " << acc[j + stride] << ";\n";
            }
        }
        if (rv.kind == RED_ADD32) {
            s << "  cvt.u32.u64 %w0, " << rname(rv.gpr) << "; cvt.s64.s32 " << rname(rv.gpr) << ", %w0;\n";
        }
    }

    // Commit exact %w_insns += %lp_m0 * (K * n_insns) and %chk += %lp_m0 * K ONCE!
    s << "  mad.lo.u32 %w_insns, %lp_m0, " << k_insns << ", %w_insns;\n"
      << "  setp.ge.u32 %p7, %w_insns, %rem; @%p7 bra " << env.exit_budget_lbl << ";\n"
      << "  shl.b32 %w0, %lp_m0, " << k_shift << "; add.u32 %chk, %chk, %w0;\n"
      << "  setp.ge.u32 %p7, %lp_m0, " << max_bursts_per_chunk << "; @%p7 bra " << lirq << ";\n";
    if (!pl.mem_groups.empty()) {
        // If we stopped early due to 4KB page boundary, run 1 epilogue iter to cross page cleanly!
        s << "  bra " << epi_label << ";\n";
    } else {
        // Pure compute chunk finished < max_bursts_per_chunk -> < K+1 iters remain, fall straight to epilogue!
        s << "  bra " << epi_label << ";\n";
    }

    // Cold IRQ / Epoch check block (runs once every 4,096 RV64 iterations -> jumps back to lhead!)
    cold_ss << lirq << ":\n";
    emit_loop_irq_check_ptx(cold_ss, env, lcont);
    cold_ss << lcont << ":\n"
            << "  bra " << lhead << ";\n";

    return true;
}

// ----------------------------------------------------------------------------
// Section 8: Emit Diamond-Latch / 2-Block Tight Loop Header Prologue & Inline Latch
// ----------------------------------------------------------------------------
// Emitted right after `L_blk_<hdr>:` and BEFORE `L_blk_<hdr>_fast:`
inline bool emit_diamond_hdr_prologue(
    std::ostringstream& s,
    const LoopRegionPlan& plan,
    uint32_t hdr_bid,
    const std::string& fast_label)
{
    auto it = plan.diamond_by_hdr.find(hdr_bid);
    if (it == plan.diamond_by_hdr.end() || !it->second.valid) return false;
    const auto& dp = it->second;
    s << "  setp.lt.u32 %p7, %w_insns, %rem;\n"
      << "  sub.u32 %w7, %rem, %w_insns;\n"
      << "  selp.u32 %w7, %w7, 0, %p7;\n"
      << "  shr.u32 %lp_burst, %w7, " << dp.burst_shift << ";\n"
      << "  min.u32 %lp_burst, %lp_burst, 1024;\n"
      << "  max.u32 %lp_burst, %lp_burst, 1;\n"
      << fast_label << ":\n";
    return true;
}

// Inline the pure-ALU Latch instructions + burst-counter backedge directly!
// `src_pc_at_entry` is the exact value of `%pc` right when this inlined latch begins:
//   - When inlined from Header's direct edge to Latch: `src_pc_at_entry == dp.hdr_start` (0 %pc update on backedge!)
//   - When inlined from Side-arm's fallthrough to Latch: `src_pc_at_entry == side.start_pc` (adjusts %pc back to hdr_start on backedge!)
inline bool emit_diamond_inline_latch(
    std::ostringstream& s,
    std::ostringstream& cold_ss,
    const DiamondLatchPlan& dp,
    uint64_t src_pc_at_entry,
    uint32_t extra_insns_before_latch, // 0 if already added to %w_insns
    const std::string& hdr_fast_label,
    const std::string& fall_label,
    bool fall_in_region,
    bool fall_same_page,
    const EmitTargetEnv& env,
    uint32_t& uid)
{
    auto rname = [](uint32_t r) -> std::string { return (r == 0) ? "%rz" : ("%gx" + std::to_string(r)); };
    auto nlbl  = [&](const char* p) { return std::string(p) + "_dl" + std::to_string(dp.hdr_bid) + "_" + std::to_string(uid++); };

    // Emit latch's 0..5 pure ALU instructions
    for (size_t i = 0; i + 1 < dp.latch_insns.size(); ++i) {
        uint32_t in = dp.latch_insns[i].insn;
        uint32_t op = in & 0x7Fu, rd = (in >> 7) & 31u, f3 = (in >> 12) & 7u;
        uint32_t rs1 = (in >> 15) & 31u, rs2 = (in >> 20) & 31u, f7 = (in >> 25) & 0x7Fu;
        if (!rd) continue;
        if (op == 0x37) {
            s << "  mov.u64 " << rname(rd) << ", " << (uint64_t)rv_imm_u(in) << ";\n";
        } else if (op == 0x13) {
            int64_t imm = rv_imm_i(in);
            switch (f3) {
                case 0:
                    if (rs1 == 0) s << "  mov.u64 " << rname(rd) << ", " << (uint64_t)imm << ";\n";
                    else if (imm == 0) s << "  mov.u64 " << rname(rd) << ", " << rname(rs1) << ";\n";
                    else s << "  add.u64 " << rname(rd) << ", " << rname(rs1) << ", " << (uint64_t)imm << ";\n";
                    break;
                case 1: s << "  shl.b64 " << rname(rd) << ", " << rname(rs1) << ", " << ((in >> 20) & 63u) << ";\n"; break;
                case 2: s << "  setp.lt.s64 %p0, " << rname(rs1) << ", " << (uint64_t)imm << "; selp.u64 " << rname(rd) << ", 1, 0, %p0;\n"; break;
                case 3: s << "  setp.lt.u64 %p0, " << rname(rs1) << ", " << (uint64_t)imm << "; selp.u64 " << rname(rd) << ", 1, 0, %p0;\n"; break;
                case 4: s << "  xor.b64 " << rname(rd) << ", " << rname(rs1) << ", " << (uint64_t)imm << ";\n"; break;
                case 5: s << "  shr." << (((in >> 30) & 1u) ? "s64 " : "u64 ") << rname(rd) << ", " << rname(rs1) << ", " << ((in >> 20) & 63u) << ";\n"; break;
                case 6: s << "  or.b64  " << rname(rd) << ", " << rname(rs1) << ", " << (uint64_t)imm << ";\n"; break;
                case 7: s << "  and.b64 " << rname(rd) << ", " << rname(rs1) << ", " << (uint64_t)imm << ";\n"; break;
            }
        } else if (op == 0x1B) {
            int64_t imm = rv_imm_i(in);
            s << "  cvt.u32.u64 %w0, " << rname(rs1) << "; ";
            if (f3 == 0)      s << "add.u32 %w0, %w0, " << (uint32_t)imm << "; ";
            else if (f3 == 1) s << "shl.b32 %w0, %w0, " << (rs2 & 31u) << "; ";
            else if (f7 == 0) s << "shr.u32 %w0, %w0, " << (rs2 & 31u) << "; ";
            else              s << "shr.s32 %w0, %w0, " << (rs2 & 31u) << "; ";
            s << "cvt.s64.s32 " << rname(rd) << ", %w0;\n";
        } else if (op == 0x33) {
            if (f7 == 0x01) {
                if (f3 == 0) s << "  mul.lo.u64 " << rname(rd) << ", " << rname(rs1) << ", " << rname(rs2) << ";\n";
                else if (f3 == 1) s << "  mul.hi.s64 " << rname(rd) << ", " << rname(rs1) << ", " << rname(rs2) << ";\n";
                else if (f3 == 3) s << "  mul.hi.u64 " << rname(rd) << ", " << rname(rs1) << ", " << rname(rs2) << ";\n";
                else s << "  mul.hi.u64 %t0, " << rname(rs1) << ", " << rname(rs2) << "; setp.lt.s64 %p0, " << rname(rs1) << ", 0; sub.u64 %t1, %t0, " << rname(rs2) << "; selp.u64 " << rname(rd) << ", %t1, %t0, %p0;\n";
            } else if (f7 == 0x20) {
                if (f3 == 0) s << "  sub.u64 " << rname(rd) << ", " << rname(rs1) << ", " << rname(rs2) << ";\n";
                else s << "  cvt.u32.u64 %w0, " << rname(rs2) << "; and.b32 %w0, %w0, 63; shr.s64 " << rname(rd) << ", " << rname(rs1) << ", %w0;\n";
            } else {
                switch (f3) {
                    case 0: s << "  add.u64 " << rname(rd) << ", " << rname(rs1) << ", " << rname(rs2) << ";\n"; break;
                    case 1: s << "  cvt.u32.u64 %w0, " << rname(rs2) << "; and.b32 %w0, %w0, 63; shl.b64 " << rname(rd) << ", " << rname(rs1) << ", %w0;\n"; break;
                    case 2: s << "  setp.lt.s64 %p0, " << rname(rs1) << ", " << rname(rs2) << "; selp.u64 " << rname(rd) << ", 1, 0, %p0;\n"; break;
                    case 3: s << "  setp.lt.u64 %p0, " << rname(rs1) << ", " << rname(rs2) << "; selp.u64 " << rname(rd) << ", 1, 0, %p0;\n"; break;
                    case 4: s << "  xor.b64 " << rname(rd) << ", " << rname(rs1) << ", " << rname(rs2) << ";\n"; break;
                    case 5: s << "  cvt.u32.u64 %w0, " << rname(rs2) << "; and.b32 %w0, %w0, 63; shr.u64 " << rname(rd) << ", " << rname(rs1) << ", %w0;\n"; break;
                    case 6: s << "  or.b64  " << rname(rd) << ", " << rname(rs1) << ", " << rname(rs2) << ";\n"; break;
                    case 7: s << "  and.b64 " << rname(rd) << ", " << rname(rs1) << ", " << rname(rs2) << ";\n"; break;
                }
            }
        } else if (op == 0x3B) {
            s << "  cvt.u32.u64 %w0, " << rname(rs1) << "; cvt.u32.u64 %w1, " << rname(rs2) << "; ";
            if (f7 == 0x01) s << "mul.lo.u32 %w0, %w0, %w1; ";
            else if (f7 == 0x20 && f3 == 0) s << "sub.u32 %w0, %w0, %w1; ";
            else if (f7 == 0x20) s << "and.b32 %w1, %w1, 31; shr.s32 %w0, %w0, %w1; ";
            else if (f3 == 0) s << "add.u32 %w0, %w0, %w1; ";
            else if (f3 == 1) s << "and.b32 %w1, %w1, 31; shl.b32 %w0, %w0, %w1; ";
            else s << "and.b32 %w1, %w1, 31; shr.u32 %w0, %w0, %w1; ";
            s << "cvt.s64.s32 " << rname(rd) << ", %w0;\n";
        }
    }

    // Fused exact instret update!
    uint32_t add_i = extra_insns_before_latch + (uint32_t)dp.latch_insns.size();
    if (add_i > 0) s << "  add.u32 %w_insns, %w_insns, " << add_i << ";\n";

    // Latch terminating branch back to hdr_start
    uint32_t bin = dp.latch_insns.back().insn;
    uint32_t f3 = (bin >> 12) & 7u, rs1 = (bin >> 15) & 31u, rs2 = (bin >> 20) & 31u;
    const char* cc = (f3==0)?"eq.u64":(f3==1)?"ne.u64":(f3==4)?"lt.s64":
                     (f3==5)?"ge.s64":(f3==6)?"lt.u64":"ge.u64";

    std::string lexit_loop = nlbl("L_dl_ex");
    std::string lrefill    = nlbl("L_dl_rf");
    std::string lrf_go     = nlbl("L_dl_go");

    int64_t back_pc_delta = (int64_t)(dp.hdr_start - src_pc_at_entry);
    int64_t exit_pc_delta = (int64_t)(dp.latch_end - src_pc_at_entry);

    // Hot path: fuse branch condition + burst counter into ONE single taken branch when back_pc_delta == 0!
    s << "  setp." << cc << " %p0, " << rname(rs1) << ", " << rname(rs2) << ";\n";
    if (back_pc_delta == 0) {
        s << "  sub.u32 %lp_burst, %lp_burst, 1;\n"
          << "  setp.ne.and.u32 %p7, %lp_burst, 0, %p0;\n"
          << "  @%p7 bra " << hdr_fast_label << ";\n"
          << "  @!%p0 bra " << lexit_loop << ";\n"
          << "  bra " << lrefill << ";\n";
    } else {
        s << "  @!%p0 bra " << lexit_loop << ";\n"
          << "  add.u64 %pc, %pc, " << (uint64_t)back_pc_delta << ";\n"
          << "  sub.u32 %lp_burst, %lp_burst, 1;\n"
          << "  setp.ne.u32 %p7, %lp_burst, 0;\n"
          << "  @%p7 bra " << hdr_fast_label << ";\n"
          << "  bra " << lrefill << ";\n";
    }

    // Cold path 1: Loop Exit (branch NOT taken)
    cold_ss << lexit_loop << ":\n";
    if (exit_pc_delta != 0) cold_ss << "  add.u64 %pc, %pc, " << (uint64_t)exit_pc_delta << ";\n";
    if (fall_in_region && fall_same_page) {
        cold_ss << "  bra " << fall_label << ";\n";
    } else if (fall_in_region) {
        cold_ss << "  @%p_bare bra " << fall_label << "; bra " << (env.is_macro_shard ? "L_sh_chain" : "L_dispatch") << ";\n";
    } else {
        cold_ss << "  bra " << (env.is_macro_shard ? "L_sh_chain" : "L_dispatch") << ";\n";
    }

    // Cold path 2: Burst Counter Refill (runs once per <= 1024 iterations!)
    cold_ss << lrefill << ":\n"
            << "  setp.ge.u32 %p7, %w_insns, %rem; @%p7 bra " << env.exit_budget_lbl << ";\n"
            << "  add.u32 %chk, %chk, 1024;\n";
    emit_loop_irq_check_ptx(cold_ss, env, lrf_go);
    cold_ss << lrf_go << ":\n"
            << "  sub.u32 %w7, %rem, %w_insns;\n"
            << "  shr.u32 %lp_burst, %w7, " << dp.burst_shift << ";\n"
            << "  min.u32 %lp_burst, %lp_burst, 1024;\n"
            << "  max.u32 %lp_burst, %lp_burst, 1;\n"
            << "  bra " << hdr_fast_label << ";\n";
    return true;
}

} // namespace loop_opt
} // namespace apex
