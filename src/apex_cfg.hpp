#pragma once

#include "common.cuh"
#include "rv64_decode.cuh"
#include "apex_rvv.hpp"

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <queue>
#include <set>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace apex {

using namespace gpuvm;

struct DecInsn {
    uint64_t phys_pc;
    uint32_t off;   // offset from block start_pc
    uint32_t ilen;  // 2 or 4
    uint32_t insn;  // expanded 32-bit RV64GC instruction
};

enum class TermKind : uint8_t {
    FALLTHROUGH = 0,
    BRANCH      = 1, // B-type: taken=target_pc, fallthrough=end_pc
    JAL         = 2, // unconditional static jump/call
    JALR        = 3, // indirect jump/call/ret
    ECALL       = 4,
    SRET        = 5,
    SFENCE_VMA  = 6,
    CSRW_SATP   = 7,
    BAIL        = 8  // unsupported instruction (wfi, M-mode CSR, etc.)
};

struct BasicBlock {
    uint32_t id = 0;
    uint64_t start_pc = 0;
    uint64_t end_pc   = 0;
    uint64_t page_base = 0;
    std::vector<DecInsn> insns;
    std::unordered_map<uint32_t, size_t> off_to_idx; // for merged straight-line / internal jumps
    TermKind term = TermKind::FALLTHROUGH;
    uint64_t target_pc = 0;      // for BRANCH / JAL
    bool     is_seed = false;
    bool     is_indirect_entry = false; // seed, ret-site, or cross-page entry -> needs brx.idx slot
    bool     crosses_page_insn = false; // true if last insn is a 4-byte insn at offset 0xFFE
    int32_t  jt_idx = -1;        // compact index into brx.idx jump table (or -1 if static-only)
    uint32_t in_degree = 0;
    bool     has_back_loop = false;
    bool     is_spin_wait  = false;
    bool     has_rvv       = false;
};

struct RegionInfo {
    std::vector<BasicBlock> blocks;
    std::unordered_map<uint64_t, uint32_t> pc_to_bid;
    std::vector<uint32_t> jt_blocks; // block IDs present in brx.idx table
    std::unordered_set<uint64_t> pages; // 4KB pfn = (phys_pc - PHYS_RAM_BASE) >> 12
    std::unordered_set<uint64_t> subpages256; // 256B subpage = (phys_pc - PHYS_RAM_BASE) >> 8
    uint32_t gpr_used_mask = 0; // bit r = 1 if x[r] read or written
    bool     has_fp = false;
    bool     has_fp64_arith = false; // true if any .d arithmetic/cvt/cmp (not just fld/fsd stack save!)
    bool     has_fp_write = false;
    bool     has_dyn_rm = false;
    bool     has_rvv = false;        // any JIT-supported RVV 1.0 instruction in region
    bool     has_rvv_warp = false;   // any 32-lane warp-dispatched RVV 1.0 instruction in region
    uint32_t total_insns = 0;
    uint32_t total_mem_ops = 0;
    uint32_t merged_count = 0;
};

static inline bool is_valid_rm(uint32_t f3) {
    return (f3 == 0 || f3 == 1 || f3 == 2 || f3 == 3 || f3 == 7);
}

static inline bool is_fast_s_csr(uint32_t csr) {
    return (csr == 0x100 || csr == 0x104 || csr == 0x105 ||
            csr == 0x140 || csr == 0x141 || csr == 0x142 || csr == 0x143 ||
            csr == 0x14D || csr == 0x180); // includes satp (0x180)!
}

static inline bool is_fp_insn(uint32_t insn) {
    uint32_t op = insn & 0x7Fu;
    uint32_t f3 = (insn >> 12) & 7u;
    if (op == 0x07 || op == 0x27) return (f3 == 2u || f3 == 3u);
    return (op == 0x43 || op == 0x47 || op == 0x4B || op == 0x4F || op == 0x53);
}

static inline bool is_fp64_arith(uint32_t insn) {
    uint32_t op = insn & 0x7Fu;
    uint32_t f3 = (insn >> 12) & 7u;
    uint32_t f7 = (insn >> 25) & 0x7Fu;
    if ((op == 0x07 || op == 0x27) && f3 == 3u) return true; // fld / fsd!
    if (op == 0x43 || op == 0x47 || op == 0x4B || op == 0x4F) {
        return (((insn >> 25) & 3u) == 1u);
    }
    if (op == 0x53) {
        // Any .d operation (odd f7 except fmv.w.x=0x78/fmv.x.w=0x70, plus fcvt.s.d=0x20 / fcvt.d.s=0x21)
        if (f7 == 0x20 || f7 == 0x21) return true;
        if (f7 == 0x01 || f7 == 0x05 || f7 == 0x09 || f7 == 0x0D || f7 == 0x2D ||
            f7 == 0x11 || f7 == 0x15 || f7 == 0x51 || f7 == 0x61 || f7 == 0x69 ||
            f7 == 0x71 || f7 == 0x79)
            return true;
    }
    return false;
}

static inline bool fp_uses_dyn_rm(uint32_t insn) {
    uint32_t op = insn & 0x7Fu;
    uint32_t f3 = (insn >> 12) & 7u;
    uint32_t f7 = (insn >> 25) & 0x7Fu;
    if (op == 0x43 || op == 0x47 || op == 0x4B || op == 0x4F) return (f3 == 7);
    if (op == 0x53) {
        if (f7 == 0x00 || f7 == 0x04 || f7 == 0x08 || f7 == 0x0C || f7 == 0x2C ||
            f7 == 0x01 || f7 == 0x05 || f7 == 0x09 || f7 == 0x0D || f7 == 0x2D ||
            f7 == 0x20 || f7 == 0x21 || f7 == 0x60 || f7 == 0x61 || f7 == 0x68 || f7 == 0x69)
            return (f3 == 7);
    }
    return false;
}

static inline bool is_sfence_vma(uint32_t insn) {
    return ((insn & 0x7Fu) == 0x73u) && (((insn >> 12) & 7u) == 0u) && ((insn >> 25) == 0x09u);
}

static inline bool is_apex_supported(uint32_t insn) {
    if (insn == 0) return false;
    uint32_t op = insn & 0x7Fu;
    uint32_t f3 = (insn >> 12) & 7u;
    uint32_t f7 = (insn >> 25) & 0x7Fu;
    uint32_t rs2 = (insn >> 20) & 31u;
    switch (op) {
        case 0x37: case 0x17: return true;
        case 0x6F: return true;
        case 0x67: return (f3 == 0);
        case 0x63: return (f3 != 2 && f3 != 3);
        case 0x03: return (f3 <= 6);
        case 0x23: return (f3 <= 3);
        case 0x0F: return (f3 == 0); // FENCE
        case 0x2F: {
            uint32_t f5 = f7 >> 2;
            return (f3 == 2 || f3 == 3) &&
                   (f5 == 0x00 || f5 == 0x01 || f5 == 0x02 || f5 == 0x03 ||
                    f5 == 0x04 || f5 == 0x08 || f5 == 0x0C ||
                    f5 == 0x10 || f5 == 0x14 || f5 == 0x18 || f5 == 0x1C);
        }
        case 0x13:
            if (f3 == 1) return ((insn >> 26) == 0);
            if (f3 == 5) return ((insn >> 26) == 0 || (insn >> 26) == 0x10);
            return true;
        case 0x1B:
            if (f3 == 0) return true;
            if (f3 == 1) return (f7 == 0);
            if (f3 == 5) return (f7 == 0 || f7 == 0x20);
            return false;
        case 0x33:
            if (f7 == 0x00 || f7 == 0x01) return true;
            if (f7 == 0x20) return (f3 == 0 || f3 == 5);
            return false;
        case 0x3B:
            if (f7 == 0x00) return (f3 == 0 || f3 == 1 || f3 == 5);
            if (f7 == 0x20) return (f3 == 0 || f3 == 5);
            if (f7 == 0x01) return (f3 == 0 || f3 >= 4);
            return false;
        case 0x07: {
            if (f3 == 2 || f3 == 3) return true;
            rvv::RvvJitDesc vd; return rvv::classify_rvv_jit(insn, vd);
        }
        case 0x27: {
            if (f3 == 2 || f3 == 3) return true;
            rvv::RvvJitDesc vd; return rvv::classify_rvv_jit(insn, vd);
        }
        case 0x57: {
            rvv::RvvJitDesc vd; return rvv::classify_rvv_jit(insn, vd);
        }
        case 0x43: case 0x47: case 0x4B: case 0x4F: {
            uint32_t fmt = (insn >> 25) & 3u;
            return (fmt == 0 || fmt == 1) && is_valid_rm(f3);
        }
        case 0x53: {
            if (f7 == 0x00 || f7 == 0x04 || f7 == 0x08 || f7 == 0x0C || f7 == 0x2C ||
                f7 == 0x01 || f7 == 0x05 || f7 == 0x09 || f7 == 0x0D || f7 == 0x2D)
                return is_valid_rm(f3);
            if (f7 == 0x10 || f7 == 0x11) return (f3 <= 2);
            if (f7 == 0x14 || f7 == 0x15) return (f3 <= 1);
            if (f7 == 0x50 || f7 == 0x51) return (f3 <= 2);
            if (f7 == 0x20 || f7 == 0x21) return is_valid_rm(f3);
            if (f7 == 0x60 || f7 == 0x61) return (rs2 <= 3 && is_valid_rm(f3));
            if (f7 == 0x68 || f7 == 0x69) return (rs2 <= 3 && is_valid_rm(f3));
            if (f7 == 0x70 || f7 == 0x71) return (f3 == 0);
            if (f7 == 0x78 || f7 == 0x79) return (f3 == 0);
            return false;
        }
        case 0x73: {
            if (insn == 0x00000073u) return true; // ECALL
            if (insn == 0x10200073u) return true; // SRET
            if (is_sfence_vma(insn)) return true; // SFENCE.VMA
            if (f3 >= 1 && f3 <= 7 && f3 != 4) {
                uint32_t csr = (insn >> 20) & 0xFFFu;
                uint32_t rs1 = (insn >> 15) & 31u;
                if (csr == 0xC00 || csr == 0xC01 || csr == 0xC02) {
                    return ((f3 & 3u) >= 2u && rs1 == 0u); // read-only rdcycle/rdtime/rdinstret!
                }
                if (rvv::rvv_jit_enabled_env() && (csr == 0xC20 || csr == 0xC21 || csr == 0xC22)) {
                    return ((f3 & 3u) >= 2u && rs1 == 0u); // read-only vl/vtype/vlenb!
                }
                return is_fast_s_csr(csr);
            }
            return false;
        }
        default: return false;
    }
}

// ============================================================================
// General-Purpose Non-Overlapping Basic-Block CFG Discovery + Linear-Chain Merge
// Reads ONLY raw guest RAM bytes via `read_ram_u16(phys_pc, out)` — ZERO ELF hacks!
// ============================================================================
template <typename ReadU16Fn>
inline void discover_non_overlapping_cfg(
    const std::vector<uint64_t>& seed_pcs,
    uint64_t ram_size,
    uint32_t max_blocks,
    bool do_linear_merge,
    ReadU16Fn&& read_u16,
    RegionInfo& out,
    const std::unordered_set<uint64_t>* skip_pcs = nullptr,
    uint32_t max_call_depth_override = UINT32_MAX)
{
    out = RegionInfo{};
    auto valid_pc = [&](uint64_t pc) -> bool {
        return pc >= PHYS_RAM_BASE && (pc - PHYS_RAM_BASE) + 2 <= ram_size && ((pc & 1ULL) == 0);
    };
    auto is_skipped = [&](uint64_t pc) -> bool {
        return skip_pcs && (skip_pcs->count(pc) > 0);
    };

    // Bounded BFS Static CFG Closure to discover ALL reachable leader PCs
    // and instruction boundaries WITHOUT duplicating any instruction!
    std::set<uint64_t> leaders;
    std::unordered_set<uint64_t> indirect_entries;
    std::unordered_set<uint64_t> seed_set;
    std::queue<std::pair<uint64_t, uint32_t>> q; // (pc, call_depth)
    const uint32_t max_call_depth = (max_call_depth_override != UINT32_MAX)
                                  ? max_call_depth_override
                                  : ((seed_pcs.size() > 16 || skip_pcs != nullptr) ? 1u : 64u);

    for (uint64_t s : seed_pcs) {
        if (!valid_pc(s) || is_skipped(s)) continue;
        if (leaders.insert(s).second) {
            q.push({s, 0u});
        }
        seed_set.insert(s);
        indirect_entries.insert(s);
    }

    // Track visited instruction PCs so we don't re-scan the same basic block endlessly
    std::unordered_set<uint64_t> scanned_starts;
    const uint32_t MAX_INSNS_RAW_BB = 128;

    while (!q.empty() && leaders.size() < max_blocks) {
        uint64_t start = q.front().first;
        uint32_t depth = q.front().second;
        q.pop();
        if (!scanned_starts.insert(start).second) continue;

        uint64_t page_end = (start & ~0xFFFULL) + 4096ULL;
        uint64_t pc = start;
        uint32_t cnt = 0;

        while (cnt < MAX_INSNS_RAW_BB && pc + 2 <= page_end && valid_pc(pc)) {
            // Stop if we hit another already-discovered or already-compiled leader mid-block
            if (cnt > 0 && (leaders.count(pc) || is_skipped(pc))) break;

            uint16_t lo = 0;
            if (!read_u16(pc, lo)) break;
            uint32_t ilen = ((lo & 3u) != 3u) ? 2u : 4u;
            bool straddles_page = (pc + ilen > page_end);
            if (straddles_page) {
                // Allow 4-byte instruction at offset 0xFFE (guarded by @%p_bare at runtime!)
                if (!(ilen == 4 && pc + 2 == page_end && valid_pc(pc + 2))) break;
            } else if (!valid_pc(pc + ilen - 2)) break;

            uint32_t raw = lo;
            if (ilen == 4) {
                uint16_t hi = 0;
                if (!read_u16(pc + 2, hi)) break;
                raw |= ((uint32_t)hi << 16);
            }
            uint32_t insn = (ilen == 2) ? rv64_expand_rvc(lo) : raw;
            if (!is_apex_supported(insn)) break;

            uint64_t next_pc = pc + ilen;
            uint32_t op = insn & 0x7Fu;
            uint32_t rd = (insn >> 7) & 31u;
            cnt++;

            if (op == 0x63) { // Conditional branch -> ALWAYS terminate BB!
                uint64_t tgt = (uint64_t)((int64_t)pc + rv_imm_b(insn));
                if (valid_pc(tgt) && !is_skipped(tgt) && leaders.size() < max_blocks && leaders.insert(tgt).second) q.push({tgt, depth});
                if (valid_pc(next_pc) && !is_skipped(next_pc) && leaders.size() < max_blocks && leaders.insert(next_pc).second) q.push({next_pc, depth});
                break;
            } else if (op == 0x6F) { // JAL -> terminate BB!
                uint64_t tgt = (uint64_t)((int64_t)pc + rv_imm_j(insn));
                uint32_t next_depth = (rd != 0) ? (depth + 1u) : depth;
                if (next_depth <= max_call_depth && valid_pc(tgt) && !is_skipped(tgt) && leaders.size() < max_blocks && leaders.insert(tgt).second)
                    q.push({tgt, next_depth});
                if (rd != 0 && valid_pc(next_pc) && !is_skipped(next_pc)) {
                    indirect_entries.insert(next_pc); // Return site of direct call!
                    if (leaders.size() < max_blocks && leaders.insert(next_pc).second) q.push({next_pc, depth});
                }
                break;
            } else if (op == 0x67) { // JALR -> terminate BB!
                if (rd != 0 && valid_pc(next_pc) && !is_skipped(next_pc)) {
                    indirect_entries.insert(next_pc); // Return site of indirect call!
                    if (leaders.size() < max_blocks && leaders.insert(next_pc).second) q.push({next_pc, depth});
                }
                break;
            } else if (op == 0x73) {
                if (insn == 0x00000073u || insn == 0x10200073u) { // ECALL / SRET
                    if (valid_pc(next_pc) && !is_skipped(next_pc)) {
                        indirect_entries.insert(next_pc); // ecall return address (sepc+4)
                        if (leaders.size() < max_blocks && leaders.insert(next_pc).second) q.push({next_pc, depth});
                    }
                    break;
                } else if (is_sfence_vma(insn) || (((insn >> 20) & 0xFFFu) == 0x180u)) {
                    if (valid_pc(next_pc) && !is_skipped(next_pc)) {
                        indirect_entries.insert(next_pc); // Dispatch re-entry after satp/sfence!
                        if (leaders.size() < max_blocks && leaders.insert(next_pc).second) q.push({next_pc, depth});
                    }
                    break;
                }
            }
            pc = next_pc;
            if (straddles_page) {
                if (valid_pc(next_pc) && !is_skipped(next_pc)) {
                    indirect_entries.insert(next_pc);
                    if (leaders.size() < max_blocks && leaders.insert(next_pc).second) q.push({next_pc, depth});
                }
                break;
            }
        }
        // If we fell off a 4KB page boundary, add next page start as a leader
        if (cnt > 0 && pc == page_end && valid_pc(pc) && !is_skipped(pc)) {
            indirect_entries.insert(pc);
            if (leaders.size() < max_blocks && leaders.insert(pc).second) q.push({pc, depth});
        }
    }

    // Build STRICTLY NON-OVERLAPPING Basic Blocks from sorted leaders!
    // Each leader decodes up to the next leader (or terminator or page boundary).
    std::vector<uint64_t> lv(leaders.begin(), leaders.end());
    std::vector<BasicBlock> raw_blocks;
    raw_blocks.reserve(lv.size());
    std::unordered_map<uint64_t, uint32_t> raw_pc_to_bid;
    raw_pc_to_bid.reserve(lv.size() * 2);

    for (size_t i = 0; i < lv.size(); ++i) {
        uint64_t start = lv[i];
        uint64_t page_end = (start & ~0xFFFULL) + 4096ULL;
        uint64_t next_leader = (i + 1 < lv.size()) ? lv[i + 1] : UINT64_MAX;
        uint64_t limit = std::min(page_end, next_leader);

        BasicBlock bb;
        bb.start_pc  = start;
        bb.page_base = (start - PHYS_RAM_BASE) & ~0xFFFULL;
        bb.is_seed   = (seed_set.count(start) > 0);
        bb.is_indirect_entry = (indirect_entries.count(start) > 0);

        uint64_t pc = start;
        TermKind tk = TermKind::FALLTHROUGH;
        uint64_t tgt = 0;

        while (bb.insns.size() < MAX_INSNS_RAW_BB && pc + 2 <= limit && valid_pc(pc)) {
            if (!bb.insns.empty() && is_skipped(pc)) break;
            uint16_t lo = 0;
            if (!read_u16(pc, lo)) { tk = TermKind::BAIL; break; }
            uint32_t ilen = ((lo & 3u) != 3u) ? 2u : 4u;
            bool straddles_page = (pc + ilen > page_end);
            if (straddles_page) {
                if (!(ilen == 4 && pc + 2 == page_end && valid_pc(pc + 2))) { tk = TermKind::BAIL; break; }
            } else if (!valid_pc(pc + ilen - 2)) { tk = TermKind::BAIL; break; }
            // Never overlap next_leader!
            if (pc + ilen > next_leader) break;

            uint32_t raw = lo;
            if (ilen == 4) {
                uint16_t hi = 0;
                if (!read_u16(pc + 2, hi)) { tk = TermKind::BAIL; break; }
                raw |= ((uint32_t)hi << 16);
            }
            uint32_t insn = (ilen == 2) ? rv64_expand_rvc(lo) : raw;
            if (!is_apex_supported(insn)) { tk = TermKind::BAIL; break; }

            if (straddles_page) bb.crosses_page_insn = true;
            bb.insns.push_back({pc, (uint32_t)(pc - start), ilen, insn});
            uint32_t op = insn & 0x7Fu;
            uint64_t next_pc = pc + ilen;

            if (op == 0x63) {
                tk = TermKind::BRANCH;
                tgt = (uint64_t)((int64_t)pc + rv_imm_b(insn));
                pc = next_pc;
                break;
            } else if (op == 0x6F) {
                tk = TermKind::JAL;
                tgt = (uint64_t)((int64_t)pc + rv_imm_j(insn));
                pc = next_pc;
                break;
            } else if (op == 0x67) {
                tk = TermKind::JALR;
                pc = next_pc;
                break;
            } else if (op == 0x73) {
                if (insn == 0x00000073u) { tk = TermKind::ECALL; pc = next_pc; break; }
                if (insn == 0x10200073u) { tk = TermKind::SRET;  pc = next_pc; break; }
                if (is_sfence_vma(insn)) { tk = TermKind::SFENCE_VMA; pc = next_pc; break; }
                if (((insn >> 20) & 0xFFFu) == 0x180u) { tk = TermKind::CSRW_SATP; pc = next_pc; break; }
            }
            pc = next_pc;
            if (straddles_page) break;
        }

        if (bb.insns.empty()) continue;
        bb.end_pc    = pc;
        bb.term      = tk;
        bb.target_pc = tgt;
        bb.id        = (uint32_t)raw_blocks.size();
        raw_pc_to_bid[bb.start_pc] = bb.id;
        raw_blocks.push_back(std::move(bb));
    }

    // Compute in-degrees for every raw block
    for (const auto& bb : raw_blocks) {
        if (bb.term == TermKind::FALLTHROUGH || bb.term == TermKind::BRANCH ||
            bb.term == TermKind::SFENCE_VMA  || bb.term == TermKind::CSRW_SATP) {
            auto it = raw_pc_to_bid.find(bb.end_pc);
            if (it != raw_pc_to_bid.end()) raw_blocks[it->second].in_degree++;
        }
        if (bb.term == TermKind::BRANCH || bb.term == TermKind::JAL) {
            auto it = raw_pc_to_bid.find(bb.target_pc);
            if (it != raw_pc_to_bid.end()) raw_blocks[it->second].in_degree++;
        }
    }

    // Zero-Duplication Linear-Chain & Forward JAL-x0 Merge!
    // Merge A -> B ONLY if:
    //   - A ends in FALLTHROUGH, OR forward same-page unconditional `JAL x0, B` (B.start_pc >= A.end_pc)
    //   - B is on the same 4KB page as A, neither straddles a page boundary
    //   - B.in_degree == 1 and !B.is_indirect_entry and !B.is_seed
    //   - Combined insns <= MAX_INSNS_RAW_BB
    // When folding `JAL x0, B`, the trailing `JAL x0` is replaced by an architectural NOP
    // (`0x00000013` keeping its exact phys_pc/off/ilen) so `instret`, fault `%pc`, AUIPC,
    // and 256B SMC subpage coverage remain 100% bit-exact with ZERO instruction duplication!
    std::vector<bool> absorbed(raw_blocks.size(), false);
    uint32_t merged_cnt = 0;

    if (do_linear_merge) {
        for (size_t i = 0; i < raw_blocks.size(); ++i) {
            if (absorbed[i]) continue;
            auto& A = raw_blocks[i];
            while (A.insns.size() < MAX_INSNS_RAW_BB) {
                bool can_fall = (A.term == TermKind::FALLTHROUGH);
                bool can_jmp  = (A.term == TermKind::JAL &&
                                 !A.insns.empty() &&
                                 ((A.insns.back().insn >> 7) & 31u) == 0 &&
                                 A.target_pc >= A.end_pc &&
                                 !A.crosses_page_insn);
                if (!can_fall && !can_jmp) break;

                uint64_t next_target_pc = can_fall ? A.end_pc : A.target_pc;
                auto it = raw_pc_to_bid.find(next_target_pc);
                if (it == raw_pc_to_bid.end()) break;
                uint32_t bid_b = it->second;
                if (bid_b == i || absorbed[bid_b]) break;

                auto& B = raw_blocks[bid_b];
                if (B.page_base != A.page_base) break;
                if (B.in_degree != 1 || B.is_indirect_entry || B.is_seed) break;
                if (can_jmp && (B.crosses_page_insn || B.term == TermKind::BAIL)) break;
                if (A.insns.size() + B.insns.size() > MAX_INSNS_RAW_BB) break;

                if (can_jmp) {
                    // Replace folded `JAL x0, B` with NOP (`addi x0, x0, 0`) to preserve exact instret & 256B SMC!
                    A.insns.back().insn = 0x00000013u;
                }

                for (const auto& d : B.insns) {
                    DecInsn nd = d;
                    nd.off = (uint32_t)(d.phys_pc - A.start_pc);
                    A.insns.push_back(nd);
                }
                A.end_pc    = B.end_pc;
                A.term      = B.term;
                A.target_pc = B.target_pc;
                A.crosses_page_insn = A.crosses_page_insn || B.crosses_page_insn;
                absorbed[bid_b] = true;
                merged_cnt++;
            }
        }
    }

    // Compact surviving blocks into RegionInfo
    out.blocks.reserve(raw_blocks.size());
    out.merged_count = merged_cnt;
    for (size_t i = 0; i < raw_blocks.size(); ++i) {
        if (absorbed[i]) continue;
        BasicBlock bb = std::move(raw_blocks[i]);
        bb.id = (uint32_t)out.blocks.size();
        bb.off_to_idx.clear();
        for (size_t k = 0; k < bb.insns.size(); ++k) {
            bb.off_to_idx[bb.insns[k].off] = k;
        }
        // Detect tight self-loop (backward branch/jal to start_pc) & pure SMP spin-wait
        if ((bb.term == TermKind::BRANCH || bb.term == TermKind::JAL) &&
            bb.target_pc == bb.start_pc) {
            bb.has_back_loop = true;
            if (bb.insns.size() <= 6) {
                bool has_load = false, has_store = false, writes_base = false;
                uint32_t load_bases = 0;
                for (const auto& d : bb.insns) {
                    uint32_t op = d.insn & 0x7Fu;
                    if (op == 0x03) { has_load = true; load_bases |= (1u << ((d.insn >> 15) & 31u)); }
                    if (op == 0x23 || op == 0x27) has_store = true;
                }
                if (has_load && !has_store) {
                    for (const auto& d : bb.insns) {
                        uint32_t op = d.insn & 0x7Fu, rd = (d.insn >> 7) & 31u;
                        if (rd != 0 && (op == 0x13 || op == 0x1B || op == 0x33 || op == 0x3B || op == 0x03 || op == 0x17 || op == 0x37)) {
                            if (load_bases & (1u << rd)) writes_base = true;
                        }
                    }
                    if (!writes_base) bb.is_spin_wait = true;
                }
            }
        }
        out.pc_to_bid[bb.start_pc] = bb.id;
        out.pages.insert(bb.page_base >> 12);
        for (const auto& d : bb.insns) {
            out.subpages256.insert((d.phys_pc - PHYS_RAM_BASE) >> 8);
            if (d.ilen == 4) out.subpages256.insert(((d.phys_pc + 2) - PHYS_RAM_BASE) >> 8);
        }
        out.blocks.push_back(std::move(bb));
    }

    // Recompute in-degrees & mark cross-page static targets as indirect-entry (for Sv39 safety!)
    for (auto& bb : out.blocks) bb.in_degree = 0;
    for (const auto& bb : out.blocks) {
        if (bb.term == TermKind::FALLTHROUGH || bb.term == TermKind::BRANCH ||
            bb.term == TermKind::SFENCE_VMA  || bb.term == TermKind::CSRW_SATP) {
            auto it = out.pc_to_bid.find(bb.end_pc);
            if (it != out.pc_to_bid.end()) {
                out.blocks[it->second].in_degree++;
                if (out.blocks[it->second].page_base != bb.page_base)
                    out.blocks[it->second].is_indirect_entry = true;
            }
        }
        if (bb.term == TermKind::BRANCH || bb.term == TermKind::JAL) {
            auto it = out.pc_to_bid.find(bb.target_pc);
            if (it != out.pc_to_bid.end()) {
                out.blocks[it->second].in_degree++;
                if (out.blocks[it->second].page_base != bb.page_base)
                    out.blocks[it->second].is_indirect_entry = true;
            }
        }
    }

    // Populate COMPACT jump table entries:
    // ONLY indirect-reachable blocks (seeds, indirect call/ret targets, trap vectors,
    // cross-page entries, or entry blocks with in_degree == 0) need brx.idx slots!
    // Cuts L_jt CFG hub size by 5x-10x -> dramatically faster ptxas compile!
    for (auto& bb : out.blocks) {
        bool need_jt = bb.is_seed || bb.is_indirect_entry || (bb.in_degree == 0);
        if (need_jt) {
            bb.jt_idx = (int32_t)out.jt_blocks.size();
            out.jt_blocks.push_back(bb.id);
        } else {
            bb.jt_idx = -1;
        }

        out.total_insns += (uint32_t)bb.insns.size();
        for (const auto& d : bb.insns) {
            uint32_t in = d.insn;
            uint32_t op = in & 0x7Fu;
            uint32_t rd = (in >> 7) & 31u;
            uint32_t rs1 = (in >> 15) & 31u;
            uint32_t rs2 = (in >> 20) & 31u;
            uint32_t f7  = (in >> 25) & 0x7Fu;

            if (op == 0x03 || op == 0x23 || op == 0x07 || op == 0x27 || op == 0x2F) {
                out.total_mem_ops++;
            }
            if (rvv::is_rvv_insn(in)) {
                bb.has_rvv = true;
                out.has_rvv = true;
                rvv::RvvJitDesc vd;
                if (rvv::classify_rvv_jit(in, vd)) {
                    if (vd.needs_warp) out.has_rvv_warp = true;
                    if (vd.uses_fp) {
                        out.has_fp = true;
                        out.has_fp64_arith = true; // Keep %gf* as .u64 for uniform RVV f32/f64!
                        if (vd.writes_fp) out.has_fp_write = true;
                    }
                    if (vd.kind == rvv::RvvJitKind::VSETVLI) {
                        out.gpr_used_mask |= (1u << vd.vs1) | (1u << vd.vd);
                    } else if (vd.kind == rvv::RvvJitKind::VSETIVLI || vd.kind == rvv::RvvJitKind::VMV_X_S) {
                        out.gpr_used_mask |= (1u << vd.vd);
                    } else if (vd.kind == rvv::RvvJitKind::VMV_S_X ||
                               vd.kind == rvv::RvvJitKind::WARP_VLE ||
                               vd.kind == rvv::RvvJitKind::WARP_VSE ||
                               (vd.kind == rvv::RvvJitKind::WARP_IALU && vd.src_kind == 1u)) {
                        out.gpr_used_mask |= (1u << vd.vs1);
                    }
                }
            }
            if (is_fp_insn(in)) {
                out.has_fp = true;
                if (is_fp64_arith(in)) out.has_fp64_arith = true;
                if (fp_uses_dyn_rm(in)) out.has_dyn_rm = true;
                if (op == 0x07 || op == 0x43 || op == 0x47 || op == 0x4B || op == 0x4F) out.has_fp_write = true;
                else if (op == 0x53 && f7 != 0x50 && f7 != 0x51 && f7 != 0x60 && f7 != 0x61 && f7 != 0x70 && f7 != 0x71)
                    out.has_fp_write = true;
            }
            switch (op) {
                case 0x37: case 0x17: case 0x6F: out.gpr_used_mask |= (1u << rd); break;
                case 0x67: case 0x03: case 0x13: case 0x1B: out.gpr_used_mask |= (1u << rs1) | (1u << rd); break;
                case 0x63: case 0x23: out.gpr_used_mask |= (1u << rs1) | (1u << rs2); break;
                case 0x33: case 0x3B: case 0x2F: out.gpr_used_mask |= (1u << rs1) | (1u << rs2) | (1u << rd); break;
                case 0x07: case 0x27: out.gpr_used_mask |= (1u << rs1); break;
                case 0x53:
                    if (f7 == 0x50 || f7 == 0x51 || f7 == 0x60 || f7 == 0x61 || f7 == 0x70 || f7 == 0x71)
                        out.gpr_used_mask |= (1u << rd);
                    else if (f7 == 0x68 || f7 == 0x69 || f7 == 0x78 || f7 == 0x79)
                        out.gpr_used_mask |= (1u << rs1);
                    break;
                case 0x73:
                    out.gpr_used_mask |= (1u << rs1) | (1u << rd);
                    break;
            }
        }
    }
    if (out.has_rvv && out.has_fp) out.has_fp64_arith = true;
    out.gpr_used_mask &= ~1u; // x0 is always 0
}

} // namespace apex
