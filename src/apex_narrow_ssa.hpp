#pragma once

// ============================================================================
// Exact Narrow 32-Bit SSA Provenance & Intra-Block Promotion Engine
//
// 100% General-Purpose RV64GC Optimization for NVIDIA Ampere (sm_86):
//   - Tracks exact (is_sext32, is_zext32) provenance per register / SSA value.
//   - Executes *W ops, sub-64-bit loads/stores, SLT/SLTU, narrow bitwise ops,
//     32-bit constants (LUI / ADDI x0 / LUI+ADDIW), narrow FP<->INT converts,
//     and proven-narrow branches directly on single 32-bit .u32/.s32 PTX regs.
//   - Materializes 64-bit %gxN lazily via cvt.s64.s32 / cvt.u64.u32 ONLY when
//     consumed by a genuine 64-bit op, potential faulting translation, or exit.
//   - Strictly guards sext32 vs zext32 comparisons (e.g. LWU vs ADDIW/LW).
// ============================================================================

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <sstream>
#include <string>

namespace apex {
namespace narrow {

// Exact 32-bit extension provenance of a 64-bit RV64 register or SSA value:
//   NK_FULL64 (0): Arbitrary 64-bit value (upper 32 bits unconstrained)
//   NK_SEXT32 (1): Bits 31..63 are all equal to bit 31 ([-2^31, 2^31-1])
//   NK_ZEXT32 (2): Bits 32..63 are all 0 ([0, 2^32-1])
//   NK_BOTH32 (3): Bits 31..63 are all 0 ([0, 2^31-1]) — valid as BOTH sext32 & zext32!
enum NarrowKind : uint8_t {
    NK_FULL64 = 0,
    NK_SEXT32 = 1,
    NK_ZEXT32 = 2,
    NK_BOTH32 = 3
};

static inline NarrowKind narrow_kind_of_const(uint64_t v) {
    uint8_t k = 0;
    if ((int64_t)v == (int64_t)(int32_t)v) k |= NK_SEXT32;
    if (v <= 0xFFFFFFFFULL)                k |= NK_ZEXT32;
    return static_cast<NarrowKind>(k);
}

static inline NarrowKind narrow_kind_from_u32_sext(uint32_t v) {
    return ((v & 0x80000000u) != 0u) ? NK_SEXT32 : NK_BOTH32;
}

static inline NarrowKind narrow_kind_from_u32_zext(uint32_t v) {
    return ((v & 0x80000000u) != 0u) ? NK_ZEXT32 : NK_BOTH32;
}

static inline uint64_t extend_const32_to_u64(uint32_t v, NarrowKind k) {
    if (k == NK_SEXT32) return (uint64_t)(int64_t)(int32_t)v;
    return (uint64_t)v; // NK_ZEXT32 or NK_BOTH32
}

// Merge two NarrowKinds at a control-flow join / selp: intersection of proven properties
static inline NarrowKind narrow_kind_meet(NarrowKind a, NarrowKind b) {
    return static_cast<NarrowKind>((uint8_t)a & (uint8_t)b);
}

// Map RISC-V branch funct3 (0=BEQ, 1=BNE, 4=BLT, 5=BGE, 6=BLTU, 7=BGEU) to cmp_op (0..5)
static inline uint32_t rv_br_f3_to_cmp_op(uint32_t f3) {
    switch (f3) {
        case 0: return 0u; // EQ
        case 1: return 1u; // NE
        case 4: return 2u; // LT_S
        case 5: return 3u; // GE_S
        case 6: return 4u; // LT_U
        default: return 5u; // GE_U
    }
}

// Exact Soundness Oracle for narrowing a 64-bit RV64 comparison to 32-bit PTX `setp`:
//   cmp_op: 0=EQ, 1=NE, 2=LT_S, 3=GE_S, 4=LT_U, 5=GE_U
//   Returns true and sets ptx_cmp32_out ONLY when the 32-bit comparison produces the
//   bit-exact same boolean result as the 64-bit RV64 comparison for ALL bit patterns
//   satisfying (k1, k2)!
//   In particular, mixed (NK_SEXT32, NK_ZEXT32) ALWAYS returns false!
static inline bool can_narrow_cmp(uint32_t cmp_op, NarrowKind k1, NarrowKind k2,
                                  const char*& ptx_cmp32_out, uint32_t* cmp32_code_out = nullptr) {
    const bool both_s = ((k1 & NK_SEXT32) != 0) && ((k2 & NK_SEXT32) != 0);
    const bool both_z = ((k1 & NK_ZEXT32) != 0) && ((k2 & NK_ZEXT32) != 0);
    if (!both_s && !both_z) return false;
    switch (cmp_op) {
        case 0u: // EQ
            ptx_cmp32_out = "eq.u32";
            if (cmp32_code_out) *cmp32_code_out = 0u;
            return true;
        case 1u: // NE
            ptx_cmp32_out = "ne.u32";
            if (cmp32_code_out) *cmp32_code_out = 1u;
            return true;
        case 2u: // LT_S
            if (both_s) {
                ptx_cmp32_out = "lt.s32";
                if (cmp32_code_out) *cmp32_code_out = 2u;
                return true;
            }
            // Both are zext32 ([0, 2^32-1]): signed 64-bit order == unsigned 32-bit order!
            ptx_cmp32_out = "lt.u32";
            if (cmp32_code_out) *cmp32_code_out = 4u;
            return true;
        case 3u: // GE_S
            if (both_s) {
                ptx_cmp32_out = "ge.s32";
                if (cmp32_code_out) *cmp32_code_out = 3u;
                return true;
            }
            ptx_cmp32_out = "ge.u32";
            if (cmp32_code_out) *cmp32_code_out = 5u;
            return true;
        case 4u: // LT_U (both sext32 and both zext32 preserve unsigned order!)
            ptx_cmp32_out = "lt.u32";
            if (cmp32_code_out) *cmp32_code_out = 4u;
            return true;
        case 5u: // GE_U
            ptx_cmp32_out = "ge.u32";
            if (cmp32_code_out) *cmp32_code_out = 5u;
            return true;
        default:
            return false;
    }
}

// ============================================================================
// Intra-Block Narrow 32-Bit Shadow Register Promoter (`%nw0..%nw7`)
// Used by Flat (`apex_ptx_emitter.hpp`), Macro-Shards (`apex_macro_shard.hpp`),
// and R3-Flat in-order fallback (`apex_r3_opt.hpp`).
// ============================================================================
class BlockNarrowTracker {
public:
    static constexpr int NUM_SLOTS = 4; // Compact 4-slot shadow pool avoids spilling 254-reg shards

    struct RegState {
        NarrowKind kind       = NK_FULL64;
        bool       has_shadow = false; // %gxR is stale; true value is in %nw<slot> or cval
        bool       is_const   = false; // True value is compile-time 32-bit constant cval
        int8_t     slot       = -1;    // Attached %nw<slot> holding low 32 bits (or -1)
        uint32_t   cval       = 0;
    };

    RegState st[32];
    int8_t   slot_owner[NUM_SLOTS];
    uint32_t rr_cursor = 0;
    bool     disabled  = false;

    BlockNarrowTracker() { reset(); }

    void reset() {
        static const bool kNoNarrow = (std::getenv("GPUVM_NO_NARROW") != nullptr);
        disabled = kNoNarrow;
        for (int r = 0; r < 32; ++r) {
            st[r] = RegState{};
        }
        st[0].kind     = NK_BOTH32;
        st[0].is_const = true;
        st[0].cval     = 0u;
        for (int s = 0; s < NUM_SLOTS; ++s) slot_owner[s] = -1;
        rr_cursor = 0;
    }

    static inline std::string rname64(uint32_t r) {
        return (r == 0) ? "%rz" : ("%gx" + std::to_string(r));
    }

    static inline std::string nw_name(int slot) {
        return "%nw" + std::to_string(slot);
    }

    bool has_u32_fast(uint32_t r) const {
        if (r == 0) return true;
        return st[r].is_const || st[r].slot >= 0;
    }

    NarrowKind kind_of(uint32_t r) const {
        if (disabled) return NK_FULL64;
        return (r == 0) ? NK_BOTH32 : st[r].kind;
    }

    // Materialize %gx<r> from %nw<slot> or constant if stale; immediately frees %nw<slot>
    // so %nw and %gx live ranges NEVER overlap, while retaining `kind` & `is_const`!
    void materialize(std::ostringstream& ss, uint32_t r) {
        if (r == 0 || !st[r].has_shadow) return;
        if (st[r].is_const) {
            uint64_t v64 = extend_const32_to_u64(st[r].cval, st[r].kind);
            ss << "  mov.u64 " << rname64(r) << ", " << v64 << ";\n";
        } else if (st[r].slot >= 0) {
            if (st[r].kind == NK_SEXT32) {
                ss << "  cvt.s64.s32 " << rname64(r) << ", " << nw_name(st[r].slot) << ";\n";
            } else {
                ss << "  cvt.u64.u32 " << rname64(r) << ", " << nw_name(st[r].slot) << ";\n";
            }
            slot_owner[st[r].slot] = -1;
            st[r].slot = -1;
        }
        st[r].has_shadow = false;
    }

    // Flush ALL deferred shadows into %gx1..%gx31 before potential bailout, atomic, CSR, or exit.
    // Preserves `kind`, `slot`, and `is_const` so subsequent narrow ops in the same block still benefit!
    void flush_all(std::ostringstream& ss) {
        for (uint32_t r = 1; r < 32; ++r) {
            if (st[r].has_shadow) materialize(ss, r);
        }
    }

    // Kill old shadow/provenance when a 64-bit op writes %gx<r> directly (call AFTER materializing sources!)
    void kill(uint32_t r, NarrowKind new_kind = NK_FULL64) {
        if (r == 0) return;
        if (st[r].slot >= 0) {
            slot_owner[st[r].slot] = -1;
            st[r].slot = -1;
        }
        st[r].has_shadow = false;
        st[r].is_const   = false;
        st[r].kind       = new_kind;
    }

    // Record a compile-time 32-bit constant into r (0 PTX emitted until consumed/flushed!)
    void set_const32(uint32_t r, uint32_t v, NarrowKind k) {
        if (r == 0) return;
        if (st[r].slot >= 0) {
            slot_owner[st[r].slot] = -1;
            st[r].slot = -1;
        }
        st[r].kind       = k;
        st[r].has_shadow = true;
        st[r].is_const   = true;
        st[r].cval       = v;
    }

    // Get a .u32 operand expression (literal, %nw<slot>, or converted into tmp_w)
    std::string get_src32(std::ostringstream& ss, uint32_t r, const char* tmp_w) const {
        if (r == 0) return "0";
        if (st[r].is_const) return std::to_string(st[r].cval);
        if (st[r].slot >= 0) return nw_name(st[r].slot);
        ss << "  cvt.u32.u64 " << tmp_w << ", " << rname64(r) << ";\n";
        return std::string(tmp_w);
    }

    // Get store data operand for SB/SH/SW (uses %nw<slot> or literal if available, else %gx<r>)
    std::string get_store32_operand(uint32_t r) const {
        if (r == 0) return "0";
        if (st[r].is_const) return std::to_string(st[r].cval);
        if (st[r].slot >= 0) return nw_name(st[r].slot);
        return rname64(r);
    }

    // Allocate or reuse a %nw<slot> for destination register `rd` without evicting `keep1`/`keep2`.
    // Returns slot index. Call `commit_slot(rd, slot, kind)` after emitting the defining instruction!
    int alloc_slot(std::ostringstream& ss, uint32_t rd, uint32_t keep1 = 0, uint32_t keep2 = 0) {
        if (st[rd].slot >= 0) return st[rd].slot;
        for (int s = 0; s < NUM_SLOTS; ++s) {
            if (slot_owner[s] < 0) return s;
        }
        // Prefer evicting an already-materialized slot (!has_shadow)
        for (int i = 0; i < NUM_SLOTS; ++i) {
            int s = (int)((rr_cursor + i) % NUM_SLOTS);
            int own = slot_owner[s];
            if (own > 0 && (uint32_t)own != keep1 && (uint32_t)own != keep2 && !st[own].has_shadow) {
                rr_cursor = (uint32_t)(s + 1);
                st[own].slot = -1;
                slot_owner[s] = -1;
                return s;
            }
        }
        // Evict & materialize a deferred slot not in {keep1, keep2}
        for (int i = 0; i < NUM_SLOTS; ++i) {
            int s = (int)((rr_cursor + i) % NUM_SLOTS);
            int own = slot_owner[s];
            if (own > 0 && (uint32_t)own != keep1 && (uint32_t)own != keep2) {
                rr_cursor = (uint32_t)(s + 1);
                materialize(ss, (uint32_t)own);
                st[own].slot = -1;
                slot_owner[s] = -1;
                return s;
            }
        }
        // Fallback (should never happen since NUM_SLOTS == 8 > 2)
        int s = 0;
        int own = slot_owner[s];
        if (own > 0) {
            materialize(ss, (uint32_t)own);
            st[own].slot = -1;
            slot_owner[s] = -1;
        }
        return s;
    }

    // Bind `slot` as the live deferred .u32 shadow for `rd`
    void commit_slot(uint32_t rd, int slot, NarrowKind k) {
        if (rd == 0) return;
        if (st[rd].slot >= 0 && st[rd].slot != slot) {
            slot_owner[st[rd].slot] = -1;
        }
        slot_owner[slot] = (int8_t)rd;
        st[rd].slot       = (int8_t)slot;
        st[rd].kind       = k;
        st[rd].has_shadow = true;
        st[rd].is_const   = false;
    }

    // Get a .u32 register operand (ALWAYS returns a register, never a literal — safe for st.global/div/fcvt!)
    std::string get_src32_reg(std::ostringstream& ss, uint32_t r, const char* tmp_w) const {
        if (r == 0) {
            ss << "  mov.u32 " << tmp_w << ", 0;\n";
            return std::string(tmp_w);
        }
        if (st[r].slot >= 0) return nw_name(st[r].slot);
        if (st[r].is_const) {
            ss << "  mov.u32 " << tmp_w << ", " << st[r].cval << ";\n";
            return std::string(tmp_w);
        }
        ss << "  cvt.u32.u64 " << tmp_w << ", " << rname64(r) << ";\n";
        return std::string(tmp_w);
    }

    // Emit comparison predicate `%p0` for branch (f3: 0/1/4/5/6/7) or SLT/SLTU (cmp_op: 2/4).
    // Uses 32-bit `setp.*.u32/s32` whenever proven exact, else materializes and uses 64-bit `setp`.
    void emit_cmp_p0(std::ostringstream& ss, uint32_t cmp_op, uint32_t rs1, uint32_t rs2) {
        const char* cmp32 = nullptr;
        if (can_narrow_cmp(cmp_op, kind_of(rs1), kind_of(rs2), cmp32)) {
            std::string s1 = get_src32(ss, rs1, "%w0");
            std::string s2 = get_src32(ss, rs2, "%w1");
            ss << "  setp." << cmp32 << " %p0, " << s1 << ", " << s2 << ";\n";
            materialize(ss, rs1);
            materialize(ss, rs2);
            return;
        }
        materialize(ss, rs1);
        materialize(ss, rs2);
        static const char* kCmp64[6] = {"eq.u64", "ne.u64", "lt.s64", "ge.s64", "lt.u64", "ge.u64"};
        ss << "  setp." << kCmp64[cmp_op] << " %p0, " << rname64(rs1) << ", " << rname64(rs2) << ";\n";
    }

    // Emit comparison against immediate (`SLTI` cmp_op=2, `SLTIU` cmp_op=4) into `%p0`
    void emit_cmp_imm_p0(std::ostringstream& ss, uint32_t cmp_op, uint32_t rs1, int64_t imm) {
        const char* cmp32 = nullptr;
        NarrowKind ki = narrow_kind_of_const((uint64_t)imm);
        if (can_narrow_cmp(cmp_op, kind_of(rs1), ki, cmp32)) {
            std::string s1 = get_src32(ss, rs1, "%w0");
            ss << "  setp." << cmp32 << " %p0, " << s1 << ", " << (uint32_t)imm << ";\n";
            materialize(ss, rs1);
            return;
        }
        materialize(ss, rs1);
        const char* c64 = (cmp_op == 2u) ? "lt.s64" : "lt.u64";
        ss << "  setp." << c64 << " %p0, " << rname64(rs1) << ", " << (uint64_t)imm << ";\n";
    }

    // Emit LUI (0x37) lazily into narrow 32-bit constant state
    void emit_lui(std::ostringstream& ss, uint32_t rd, int64_t imm_u) {
        if (!rd) return;
        if (disabled) {
            ss << "  mov.u64 " << rname64(rd) << ", " << (uint64_t)imm_u << ";\n";
            kill(rd, NK_FULL64);
            return;
        }
        uint32_t u32 = (uint32_t)imm_u;
        set_const32(rd, u32, narrow_kind_from_u32_sext(u32));
    }

    // Emit OP-IMM (0x13) with exact narrow 32-bit promotion & constant folding
    void emit_op_imm(std::ostringstream& ss, uint32_t insn, uint32_t rd, uint32_t f3, uint32_t rs1, int64_t imm) {
        if (!rd) return;
        switch (f3) {
            case 0: // ADDI
                if (rs1 == 0) {
                    uint32_t u32 = (uint32_t)imm;
                    set_const32(rd, u32, narrow_kind_from_u32_sext(u32));
                } else if (imm == 0) {
                    if (rd == rs1) return;
                    if (st[rs1].is_const) {
                        set_const32(rd, st[rs1].cval, st[rs1].kind);
                    } else if (st[rs1].has_shadow && st[rs1].slot >= 0) {
                        int s_src = st[rs1].slot;
                        NarrowKind k = st[rs1].kind;
                        int d_sl = alloc_slot(ss, rd, rs1, 0);
                        ss << "  mov.u32 " << nw_name(d_sl) << ", " << nw_name(s_src) << ";\n";
                        commit_slot(rd, d_sl, k);
                    } else {
                        materialize(ss, rs1);
                        NarrowKind k = kind_of(rs1);
                        ss << "  mov.u64 " << rname64(rd) << ", " << rname64(rs1) << ";\n";
                        kill(rd, k);
                    }
                } else if (st[rs1].is_const) {
                    uint64_t sum = extend_const32_to_u64(st[rs1].cval, st[rs1].kind) + (uint64_t)imm;
                    NarrowKind sk = narrow_kind_of_const(sum);
                    if (sk != NK_FULL64) set_const32(rd, (uint32_t)sum, sk);
                    else { ss << "  mov.u64 " << rname64(rd) << ", " << sum << ";\n"; kill(rd, NK_FULL64); }
                } else {
                    materialize(ss, rs1);
                    ss << "  add.u64 " << rname64(rd) << ", " << rname64(rs1) << ", " << (uint64_t)imm << ";\n";
                    kill(rd, NK_FULL64);
                }
                break;
            case 2: // SLTI
            case 3: // SLTIU
                if (st[rs1].is_const) {
                    uint64_t v1 = extend_const32_to_u64(st[rs1].cval, st[rs1].kind);
                    bool res = (f3 == 2) ? ((int64_t)v1 < imm) : (v1 < (uint64_t)imm);
                    set_const32(rd, res ? 1u : 0u, NK_BOTH32);
                } else {
                    emit_cmp_imm_p0(ss, (f3 == 2) ? 2u : 4u, rs1, imm);
                    int d_sl = alloc_slot(ss, rd, 0, 0);
                    ss << "  selp.u32 " << nw_name(d_sl) << ", 1, 0, %p0;\n";
                    commit_slot(rd, d_sl, NK_BOTH32);
                }
                break;
            case 7: // ANDI
                if (st[rs1].is_const) {
                    uint64_t res = extend_const32_to_u64(st[rs1].cval, st[rs1].kind) & (uint64_t)imm;
                    NarrowKind rk = narrow_kind_of_const(res);
                    if (rk != NK_FULL64) set_const32(rd, (uint32_t)res, rk);
                    else { ss << "  mov.u64 " << rname64(rd) << ", " << res << ";\n"; kill(rd, NK_FULL64); }
                } else if (imm >= 0 && imm <= 0x7FFFFFFFLL) {
                    std::string s1 = get_src32(ss, rs1, "%w0");
                    int d_sl = alloc_slot(ss, rd, rs1, 0);
                    ss << "  and.b32 " << nw_name(d_sl) << ", " << s1 << ", " << (uint32_t)imm << ";\n";
                    commit_slot(rd, d_sl, NK_BOTH32);
                } else if ((kind_of(rs1) & NK_SEXT32) != 0) {
                    NarrowKind k1 = kind_of(rs1);
                    std::string s1 = get_src32(ss, rs1, "%w0");
                    int d_sl = alloc_slot(ss, rd, rs1, 0);
                    ss << "  and.b32 " << nw_name(d_sl) << ", " << s1 << ", " << (uint32_t)imm << ";\n";
                    commit_slot(rd, d_sl, (k1 == NK_BOTH32) ? NK_BOTH32 : NK_SEXT32);
                } else if ((kind_of(rs1) & NK_ZEXT32) != 0) {
                    std::string s1 = get_src32(ss, rs1, "%w0");
                    int d_sl = alloc_slot(ss, rd, rs1, 0);
                    ss << "  and.b32 " << nw_name(d_sl) << ", " << s1 << ", " << (uint32_t)imm << ";\n";
                    commit_slot(rd, d_sl, NK_ZEXT32);
                } else {
                    materialize(ss, rs1);
                    ss << "  and.b64 " << rname64(rd) << ", " << rname64(rs1) << ", " << (uint64_t)imm << ";\n";
                    kill(rd, NK_FULL64);
                }
                break;
            case 4: // XORI
            case 6: // ORI
                if (st[rs1].is_const) {
                    uint64_t v1 = extend_const32_to_u64(st[rs1].cval, st[rs1].kind);
                    uint64_t res = (f3 == 4) ? (v1 ^ (uint64_t)imm) : (v1 | (uint64_t)imm);
                    NarrowKind rk = narrow_kind_of_const(res);
                    if (rk != NK_FULL64) set_const32(rd, (uint32_t)res, rk);
                    else { ss << "  mov.u64 " << rname64(rd) << ", " << res << ";\n"; kill(rd, NK_FULL64); }
                } else if ((kind_of(rs1) & NK_SEXT32) != 0) {
                    NarrowKind k1 = kind_of(rs1);
                    std::string s1 = get_src32(ss, rs1, "%w0");
                    int d_sl = alloc_slot(ss, rd, rs1, 0);
                    ss << (f3 == 4 ? "  xor.b32 " : "  or.b32  ") << nw_name(d_sl) << ", " << s1 << ", " << (uint32_t)imm << ";\n";
                    commit_slot(rd, d_sl, (imm >= 0 && k1 == NK_BOTH32) ? NK_BOTH32 : NK_SEXT32);
                } else if (imm >= 0 && (kind_of(rs1) & NK_ZEXT32) != 0) {
                    std::string s1 = get_src32(ss, rs1, "%w0");
                    int d_sl = alloc_slot(ss, rd, rs1, 0);
                    ss << (f3 == 4 ? "  xor.b32 " : "  or.b32  ") << nw_name(d_sl) << ", " << s1 << ", " << (uint32_t)imm << ";\n";
                    commit_slot(rd, d_sl, NK_ZEXT32);
                } else {
                    materialize(ss, rs1);
                    ss << (f3 == 4 ? "  xor.b64 " : "  or.b64  ") << rname64(rd) << ", " << rname64(rs1) << ", " << (uint64_t)imm << ";\n";
                    kill(rd, NK_FULL64);
                }
                break;
            case 1: { // SLLI
                uint32_t sh = (insn >> 20) & 63u;
                if (st[rs1].is_const) {
                    uint64_t res = extend_const32_to_u64(st[rs1].cval, st[rs1].kind) << sh;
                    NarrowKind rk = narrow_kind_of_const(res);
                    if (rk != NK_FULL64) set_const32(rd, (uint32_t)res, rk);
                    else { ss << "  mov.u64 " << rname64(rd) << ", " << res << ";\n"; kill(rd, NK_FULL64); }
                } else {
                    materialize(ss, rs1);
                    ss << "  shl.b64 " << rname64(rd) << ", " << rname64(rs1) << ", " << sh << ";\n";
                    kill(rd, NK_FULL64);
                }
                break;
            }
            case 5: { // SRLI / SRAI
                uint32_t sh = (insn >> 20) & 63u;
                bool is_srl = ((insn >> 26) == 0);
                if (st[rs1].is_const) {
                    uint64_t v1 = extend_const32_to_u64(st[rs1].cval, st[rs1].kind);
                    uint64_t res = is_srl ? (v1 >> sh) : (uint64_t)((int64_t)v1 >> sh);
                    NarrowKind rk = narrow_kind_of_const(res);
                    if (rk != NK_FULL64) set_const32(rd, (uint32_t)res, rk);
                    else { ss << "  mov.u64 " << rname64(rd) << ", " << res << ";\n"; kill(rd, NK_FULL64); }
                } else if (is_srl) {
                    if (sh < 32u && (kind_of(rs1) & NK_ZEXT32) != 0) {
                        NarrowKind k1 = kind_of(rs1);
                        std::string s1 = get_src32(ss, rs1, "%w0");
                        int d_sl = alloc_slot(ss, rd, rs1, 0);
                        ss << "  shr.u32 " << nw_name(d_sl) << ", " << s1 << ", " << sh << ";\n";
                        commit_slot(rd, d_sl, (sh > 0u) ? NK_BOTH32 : k1);
                    } else {
                        materialize(ss, rs1);
                        ss << "  shr.u64 " << rname64(rd) << ", " << rname64(rs1) << ", " << sh << ";\n";
                        kill(rd, (sh >= 33u) ? NK_BOTH32 : (sh == 32u ? NK_ZEXT32 : NK_FULL64));
                    }
                } else {
                    if (sh < 32u && (kind_of(rs1) & NK_SEXT32) != 0) {
                        NarrowKind k1 = kind_of(rs1);
                        std::string s1 = get_src32(ss, rs1, "%w0");
                        int d_sl = alloc_slot(ss, rd, rs1, 0);
                        ss << "  shr.s32 " << nw_name(d_sl) << ", " << s1 << ", " << sh << ";\n";
                        commit_slot(rd, d_sl, (k1 == NK_BOTH32) ? NK_BOTH32 : NK_SEXT32);
                    } else {
                        materialize(ss, rs1);
                        ss << "  shr.s64 " << rname64(rd) << ", " << rname64(rs1) << ", " << sh << ";\n";
                        kill(rd, (sh >= 32u) ? NK_SEXT32 : NK_FULL64);
                    }
                }
                break;
            }
        }
        if (disabled) { materialize(ss, rd); kill(rd, NK_FULL64); }
    }

    // Emit OP-IMM-32 (0x1B: ADDIW, SLLIW, SRLIW, SRAIW) directly on .u32 shadow regs!
    void emit_op_imm32(std::ostringstream& ss, uint32_t rd, uint32_t f3, uint32_t rs1, uint32_t rs2, uint32_t f7, int32_t imm) {
        if (!rd) return;
        uint32_t sh = rs2 & 31u;
        if (st[rs1].is_const) {
            uint32_t v1 = st[rs1].cval;
            uint32_t res = 0;
            if (f3 == 0)      res = v1 + (uint32_t)imm;
            else if (f3 == 1) res = v1 << sh;
            else if (f7 == 0) res = v1 >> sh;
            else              res = (uint32_t)((int32_t)v1 >> sh);
            set_const32(rd, res, narrow_kind_from_u32_sext(res));
            if (disabled) { materialize(ss, rd); kill(rd, NK_FULL64); }
            return;
        }
        std::string s1 = get_src32(ss, rs1, "%w0");
        int d_sl = alloc_slot(ss, rd, rs1, 0);
        std::string dst = nw_name(d_sl);
        NarrowKind rk = NK_SEXT32;
        if (f3 == 0) {
            if (imm == 0) {
                if (dst != s1) ss << "  mov.u32 " << dst << ", " << s1 << ";\n";
            } else {
                ss << "  add.u32 " << dst << ", " << s1 << ", " << (uint32_t)imm << ";\n";
            }
        } else if (f3 == 1) {
            if (sh == 0) { if (dst != s1) ss << "  mov.u32 " << dst << ", " << s1 << ";\n"; }
            else         ss << "  shl.b32 " << dst << ", " << s1 << ", " << sh << ";\n";
        } else if (f7 == 0) {
            if (sh == 0) { if (dst != s1) ss << "  mov.u32 " << dst << ", " << s1 << ";\n"; }
            else {
                ss << "  shr.u32 " << dst << ", " << s1 << ", " << sh << ";\n";
                rk = NK_BOTH32; // bit 31 is guaranteed 0!
            }
        } else {
            if (sh == 0) { if (dst != s1) ss << "  mov.u32 " << dst << ", " << s1 << ";\n"; }
            else         ss << "  shr.s32 " << dst << ", " << s1 << ", " << sh << ";\n";
        }
        commit_slot(rd, d_sl, rk);
        if (disabled) { materialize(ss, rd); kill(rd, NK_FULL64); }
    }

    // Emit OP (0x33) with narrow 32-bit promotion for SLT/SLTU and narrow bitwise AND/OR/XOR!
    void emit_op_rr(std::ostringstream& ss, uint32_t rd, uint32_t f3, uint32_t rs1, uint32_t rs2, uint32_t f7) {
        if (!rd) return;
        if (f7 == 0x01) {
            materialize(ss, rs1);
            materialize(ss, rs2);
            switch (f3) {
                case 0: ss << "  mul.lo.u64 " << rname64(rd) << ", " << rname64(rs1) << ", " << rname64(rs2) << ";\n"; break;
                case 1: ss << "  mul.hi.s64 " << rname64(rd) << ", " << rname64(rs1) << ", " << rname64(rs2) << ";\n"; break;
                case 2:
                    ss << "  mul.hi.u64 %t0, " << rname64(rs1) << ", " << rname64(rs2) << ";\n"
                       << "  setp.lt.s64 %p0, " << rname64(rs1) << ", 0; sub.u64 %t1, %t0, " << rname64(rs2) << "; selp.u64 " << rname64(rd) << ", %t1, %t0, %p0;\n";
                    break;
                case 3: ss << "  mul.hi.u64 " << rname64(rd) << ", " << rname64(rs1) << ", " << rname64(rs2) << ";\n"; break;
                case 4:
                    ss << "  setp.eq.u64 %p0, " << rname64(rs2) << ", 0; setp.eq.u64 %p1, " << rname64(rs1) << ", 9223372036854775808; setp.eq.and.u64 %p1, " << rname64(rs2) << ", 18446744073709551615, %p1; or.pred %p2, %p0, %p1;\n"
                       << "  selp.u64 %t1, 1, " << rname64(rs2) << ", %p2; div.s64 %t0, " << rname64(rs1) << ", %t1; selp.u64 %t0, 9223372036854775808, %t0, %p1; selp.u64 " << rname64(rd) << ", 18446744073709551615, %t0, %p0;\n";
                    break;
                case 5:
                    ss << "  setp.eq.u64 %p0, " << rname64(rs2) << ", 0; selp.u64 %t1, 1, " << rname64(rs2) << ", %p0; div.u64 %t0, " << rname64(rs1) << ", %t1; selp.u64 " << rname64(rd) << ", 18446744073709551615, %t0, %p0;\n";
                    break;
                case 6:
                    ss << "  setp.eq.u64 %p0, " << rname64(rs2) << ", 0; setp.eq.u64 %p1, " << rname64(rs1) << ", 9223372036854775808; setp.eq.and.u64 %p1, " << rname64(rs2) << ", 18446744073709551615, %p1; or.pred %p2, %p0, %p1;\n"
                       << "  selp.u64 %t1, 1, " << rname64(rs2) << ", %p2; rem.s64 %t0, " << rname64(rs1) << ", %t1; selp.u64 %t0, 0, %t0, %p1; selp.u64 " << rname64(rd) << ", " << rname64(rs1) << ", %t0, %p0;\n";
                    break;
                case 7:
                    ss << "  setp.eq.u64 %p0, " << rname64(rs2) << ", 0; selp.u64 %t1, 1, " << rname64(rs2) << ", %p0; rem.u64 %t0, " << rname64(rs1) << ", %t1; selp.u64 " << rname64(rd) << ", " << rname64(rs1) << ", %t0, %p0;\n";
                    break;
            }
            kill(rd, NK_FULL64);
            return;
        }
        if (f7 == 0x20) {
            if (f3 == 0) {
                materialize(ss, rs1); materialize(ss, rs2);
                ss << "  sub.u64 " << rname64(rd) << ", " << rname64(rs1) << ", " << rname64(rs2) << ";\n";
                kill(rd, NK_FULL64);
            } else {
                materialize(ss, rs1);
                std::string s2 = get_src32(ss, rs2, "%w0");
                ss << "  and.b32 %w0, " << s2 << ", 63; shr.s64 " << rname64(rd) << ", " << rname64(rs1) << ", %w0;\n";
                kill(rd, NK_FULL64);
            }
            return;
        }
        switch (f3) {
            case 0: // ADD
                materialize(ss, rs1); materialize(ss, rs2);
                ss << "  add.u64 " << rname64(rd) << ", " << rname64(rs1) << ", " << rname64(rs2) << ";\n";
                kill(rd, NK_FULL64);
                break;
            case 1: { // SLL
                materialize(ss, rs1);
                std::string s2 = get_src32(ss, rs2, "%w0");
                ss << "  and.b32 %w0, " << s2 << ", 63; shl.b64 " << rname64(rd) << ", " << rname64(rs1) << ", %w0;\n";
                kill(rd, NK_FULL64);
                break;
            }
            case 2: // SLT
            case 3: // SLTU
                if (st[rs1].is_const && st[rs2].is_const) {
                    uint64_t v1 = extend_const32_to_u64(st[rs1].cval, st[rs1].kind);
                    uint64_t v2 = extend_const32_to_u64(st[rs2].cval, st[rs2].kind);
                    bool res = (f3 == 2) ? ((int64_t)v1 < (int64_t)v2) : (v1 < v2);
                    set_const32(rd, res ? 1u : 0u, NK_BOTH32);
                } else {
                    emit_cmp_p0(ss, (f3 == 2) ? 2u : 4u, rs1, rs2);
                    int d_sl = alloc_slot(ss, rd, 0, 0);
                    ss << "  selp.u32 " << nw_name(d_sl) << ", 1, 0, %p0;\n";
                    commit_slot(rd, d_sl, NK_BOTH32);
                }
                break;
            case 5: { // SRL
                materialize(ss, rs1);
                std::string s2 = get_src32(ss, rs2, "%w0");
                ss << "  and.b32 %w0, " << s2 << ", 63; shr.u64 " << rname64(rd) << ", " << rname64(rs1) << ", %w0;\n";
                kill(rd, NK_FULL64);
                break;
            }
            case 4: // XOR
            case 6: // OR
            case 7: { // AND
                NarrowKind k1 = kind_of(rs1), k2 = kind_of(rs2);
                bool both_s = ((k1 & NK_SEXT32) != 0) && ((k2 & NK_SEXT32) != 0);
                bool both_z = ((k1 & NK_ZEXT32) != 0) && ((k2 & NK_ZEXT32) != 0);
                bool and_z  = (f3 == 7) && (((k1 & NK_ZEXT32) != 0) || ((k2 & NK_ZEXT32) != 0));
                if (both_s || both_z || and_z) {
                    if (st[rs1].is_const && st[rs2].is_const) {
                        uint64_t v1 = extend_const32_to_u64(st[rs1].cval, st[rs1].kind);
                        uint64_t v2 = extend_const32_to_u64(st[rs2].cval, st[rs2].kind);
                        uint64_t res = (f3 == 4) ? (v1 ^ v2) : (f3 == 6 ? (v1 | v2) : (v1 & v2));
                        set_const32(rd, (uint32_t)res, narrow_kind_of_const(res));
                    } else {
                        std::string s1 = get_src32(ss, rs1, "%w0");
                        std::string s2 = get_src32(ss, rs2, "%w1");
                        int d_sl = alloc_slot(ss, rd, rs1, rs2);
                        const char* mop = (f3 == 4) ? "xor.b32 " : (f3 == 6 ? "or.b32  " : "and.b32 ");
                        ss << "  " << mop << nw_name(d_sl) << ", " << s1 << ", " << s2 << ";\n";
                        NarrowKind rk = NK_SEXT32;
                        if (both_s && both_z) rk = NK_BOTH32;
                        else if (f3 == 7 && (k1 == NK_BOTH32 || k2 == NK_BOTH32)) rk = NK_BOTH32;
                        else if (both_z || and_z) rk = NK_ZEXT32;
                        else rk = NK_SEXT32;
                        commit_slot(rd, d_sl, rk);
                    }
                } else {
                    materialize(ss, rs1); materialize(ss, rs2);
                    const char* mop = (f3 == 4) ? "xor.b64 " : (f3 == 6 ? "or.b64  " : "and.b64 ");
                    ss << "  " << mop << rname64(rd) << ", " << rname64(rs1) << ", " << rname64(rs2) << ";\n";
                    kill(rd, NK_FULL64);
                }
                break;
            }
        }
        if (disabled) { materialize(ss, rd); kill(rd, NK_FULL64); }
    }

    // Emit OP-32 (0x3B: ADDW, SUBW, SLLW, SRLW, SRAW, MULW, DIVW, DIVUW, REMW, REMUW) directly on .u32!
    void emit_op_rr32(std::ostringstream& ss, uint32_t rd, uint32_t f3, uint32_t rs1, uint32_t rs2, uint32_t f7) {
        if (!rd) return;
        std::string s1 = (f7 == 0x01 && f3 >= 4) ? get_src32_reg(ss, rs1, "%w0") : get_src32(ss, rs1, "%w0");
        std::string s2 = (f7 == 0x01 && f3 >= 4) ? get_src32_reg(ss, rs2, "%w1") : get_src32(ss, rs2, "%w1");
        int d_sl = alloc_slot(ss, rd, rs1, rs2);
        std::string dst = nw_name(d_sl);
        if (f7 == 0x01) {
            if (f3 == 0) {
                ss << "  mul.lo.u32 " << dst << ", " << s1 << ", " << s2 << ";\n";
            } else if (f3 == 4) {
                ss << "  setp.eq.u32 %p0, " << s2 << ", 0; setp.eq.u32 %p1, " << s1 << ", 2147483648; setp.eq.and.u32 %p1, " << s2 << ", 4294967295, %p1; or.pred %p2, %p0, %p1;\n"
                   << "  selp.u32 %w2, 1, " << s2 << ", %p2; div.s32 %w3, " << s1 << ", %w2; selp.u32 %w3, 2147483648, %w3, %p1; selp.u32 " << dst << ", 4294967295, %w3, %p0;\n";
            } else if (f3 == 5) {
                ss << "  setp.eq.u32 %p0, " << s2 << ", 0; selp.u32 %w2, 1, " << s2 << ", %p0; div.u32 %w3, " << s1 << ", %w2; selp.u32 " << dst << ", 4294967295, %w3, %p0;\n";
            } else if (f3 == 6) {
                ss << "  setp.eq.u32 %p0, " << s2 << ", 0; setp.eq.u32 %p1, " << s1 << ", 2147483648; setp.eq.and.u32 %p1, " << s2 << ", 4294967295, %p1; or.pred %p2, %p0, %p1;\n"
                   << "  selp.u32 %w2, 1, " << s2 << ", %p2; rem.s32 %w3, " << s1 << ", %w2; selp.u32 %w3, 0, %w3, %p1; selp.u32 " << dst << ", " << s1 << ", %w3, %p0;\n";
            } else {
                ss << "  setp.eq.u32 %p0, " << s2 << ", 0; selp.u32 %w2, 1, " << s2 << ", %p0; rem.u32 %w3, " << s1 << ", %w2; selp.u32 " << dst << ", " << s1 << ", %w3, %p0;\n";
            }
        } else if (f7 == 0x20) {
            if (f3 == 0) ss << "  sub.u32 " << dst << ", " << s1 << ", " << s2 << ";\n";
            else         ss << "  and.b32 %w1, " << s2 << ", 31; shr.s32 " << dst << ", " << s1 << ", %w1;\n";
        } else {
            if (f3 == 0)      ss << "  add.u32 " << dst << ", " << s1 << ", " << s2 << ";\n";
            else if (f3 == 1) ss << "  and.b32 %w1, " << s2 << ", 31; shl.b32 " << dst << ", " << s1 << ", %w1;\n";
            else              ss << "  and.b32 %w1, " << s2 << ", 31; shr.u32 " << dst << ", " << s1 << ", %w1;\n";
        }
        commit_slot(rd, d_sl, NK_SEXT32);
        if (disabled) { materialize(ss, rd); kill(rd, NK_FULL64); }
    }

    // Emit sub-64-bit LOAD (LB/LH/LW/LBU/LHU/LWU) directly into a .u32 shadow reg, or LD into %gx<rd>!
    void emit_load(std::ostringstream& ss, const char* ld_mod, uint32_t f3, uint32_t rd, const std::string& addr) {
        if (!rd) {
            ss << "  " << ld_mod << "u8 %w0, " << addr << ";\n";
            return;
        }
        if (f3 == 3) {
            ss << "  " << ld_mod << "u64 " << rname64(rd) << ", " << addr << ";\n";
            kill(rd, NK_FULL64);
            return;
        }
        int d_sl = alloc_slot(ss, rd, 0, 0);
        std::string dst = nw_name(d_sl);
        NarrowKind rk = NK_SEXT32;
        switch (f3) {
            case 0: ss << "  " << ld_mod << "s8  " << dst << ", " << addr << ";\n"; rk = NK_SEXT32; break;
            case 1: ss << "  " << ld_mod << "s16 " << dst << ", " << addr << ";\n"; rk = NK_SEXT32; break;
            case 2: ss << "  " << ld_mod << "s32 " << dst << ", " << addr << ";\n"; rk = NK_SEXT32; break;
            case 4: ss << "  " << ld_mod << "u8  " << dst << ", " << addr << ";\n"; rk = NK_BOTH32; break;
            case 5: ss << "  " << ld_mod << "u16 " << dst << ", " << addr << ";\n"; rk = NK_BOTH32; break;
            case 6: ss << "  " << ld_mod << "u32 " << dst << ", " << addr << ";\n"; rk = NK_ZEXT32; break;
        }
        commit_slot(rd, d_sl, rk);
        if (disabled) { materialize(ss, rd); kill(rd, NK_FULL64); }
    }

    // Emit STORE (SB/SH/SW directly from .u32 shadow reg, SD from materialized %gx<rs2>!)
    void emit_store(std::ostringstream& ss, uint32_t f3, uint32_t rs2, const std::string& addr) {
        if (f3 == 3) {
            materialize(ss, rs2);
            ss << "  st.global.u64 " << addr << ", " << rname64(rs2) << ";\n";
            return;
        }
        static const char* sops[3] = {"u8", "u16", "u32"};
        if (rs2 == 0) {
            ss << "  st.global." << sops[f3] << " " << addr << ", %rz;\n";
        } else if (st[rs2].slot >= 0) {
            ss << "  st.global." << sops[f3] << " " << addr << ", " << nw_name(st[rs2].slot) << ";\n";
        } else if (st[rs2].is_const) {
            ss << "  mov.u32 %w0, " << st[rs2].cval << "; st.global." << sops[f3] << " " << addr << ", %w0;\n";
        } else {
            ss << "  st.global." << sops[f3] << " " << addr << ", " << rname64(rs2) << ";\n";
        }
    }
};

} // namespace narrow
} // namespace apex
