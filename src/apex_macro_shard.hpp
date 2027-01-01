#pragma once

#include "apex_cfg.hpp"
#include "apex_loop_opt.hpp"
#include "apex_ptx_emitter.hpp"
#include "apex_warp_turbo.hpp"
#include "apex_warp_dtlb.hpp"
#include "apex_jit_cache.hpp"
#include "apex_narrow_ssa.hpp"
#include "apex_subwarp_spec.hpp"
#include <cuda.h>
#include <nvPTXCompiler.h>
#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <mutex>
#include <sstream>
#include <string>
#include <thread>
#include <tuple>
#include <unordered_map>
#include <vector>

namespace apex {

using namespace gpuvm;

// ============================================================================
// Apex-PTX Parallel Macro-Shard Compiler (Production Full-System Linux + Bare)
//
// Features:
//   - Contiguous PC-space partitioning (~160 blocks/shard, up to 126 shards = 20,160 blks)
//   - Parallel nvPTXCompiler compilation across all host CPU threads (~120-300 ms!)
//   - Liveness-pruned vectorized `ld.shared.v2.u64` / `st.shared.v2.u64` (LDS.128/STS.128)
//   - Full Sv39 / Sv48 / Bare + Direct-VRAM FB + 256B Fine SMC inline zero-call walker
//     inside BOTH Macro-Shards AND Dispatcher (ZERO kernel exits on D-TLB / I-TLB misses!)
//   - XOR-Folded SMEM TLB indexing `((vpn ^ (vpn >> 11)) & tlb_mask)`
//   - Direct intra-shard `bra L_blk_X` + intra-shard `s_ht` lookup (Bare & Sv39!)
//   - Speculative next-slot forwarding (`out_next_slot`) -> ZERO redundant hash lookup
//   - Full RV64FD FP32/FP64 with lazy `sstatus.FS` dirty tracking
//   - Periodic Linux Interrupt/Timer check + Companion Helper Warp (`jit_irq_wake`)
// ============================================================================

static constexpr uint32_t MACRO_SREGS_STRIDE = 432u; // 16-byte aligned (368B ctx + 64B WT mailbox)

// Process-wide concurrency gate for nvPTXCompilerCompile: prevents 15+ concurrent VMs
// from spawning 1,000+ simultaneous ptxas threads and deduplicates identical shards via cache!
struct PtxCompileGate {
    std::mutex              mtx;
    std::condition_variable cv;
    int                     permits = 16;
    void acquire() {
        std::unique_lock<std::mutex> lk(mtx);
        cv.wait(lk, [this]() { return permits > 0; });
        --permits;
    }
    void release() {
        {
            std::lock_guard<std::mutex> lk(mtx);
            ++permits;
        }
        cv.notify_one();
    }
};
inline PtxCompileGate& global_ptx_compile_gate() {
    static PtxCompileGate gate;
    return gate;
}
struct PtxCompilePermit {
    PtxCompileGate& g;
    PtxCompilePermit() : g(global_ptx_compile_gate()) { g.acquire(); }
    ~PtxCompilePermit() { g.release(); }
    PtxCompilePermit(const PtxCompilePermit&) = delete;
    PtxCompilePermit& operator=(const PtxCompilePermit&) = delete;
};

struct MacroShardDesc {
    uint32_t shard_id = 0;
    std::vector<uint32_t> block_ids;      // global indices into RegionInfo::blocks
    std::vector<uint32_t> local_jt_bids;  // local block indices (0..block_ids.size()-1) in brx.idx
    std::unordered_map<uint64_t, uint32_t> local_pc_to_lid;
    std::unordered_map<uint32_t, int32_t>  lid_to_ljt;
    uint32_t gpr_read_mask  = 0;
    uint32_t gpr_write_mask = 0;
    uint32_t fpr_read_mask  = 0;
    uint32_t fpr_write_mask = 0;
    bool     has_mem_ops     = false;
    bool     has_sp_ops      = false;
    bool     has_nonsp_mem   = false;
    bool     has_nonsp_read  = false;
    bool     has_nonsp_write = false;
    bool     has_back_loop   = false;
    bool     has_fp         = false;
    bool     has_fp64_arith = false;
    bool     has_dyn_rm     = false;
    uint8_t  div64_mask     = 0; // bit0=DIV, bit1=DIVU, bit2=REM, bit3=REMU (64-bit)
};

static constexpr uint32_t MAX_MACRO_SHARDS       = 508u;
static constexpr uint32_t MACRO_VALID_MASK_WORDS = 8u;
static constexpr uint32_t MACRO_SLOT_SHIFT       = 7u;
static constexpr uint32_t MACRO_SLOT_LJT_MASK    = 127u;
static constexpr uint32_t NURSERY_SEAL_BLOCKS    = 96u;
static constexpr uint32_t NURSERY_SEAL_SLOTS     = 104u;
static constexpr uint32_t FIFO_EVICT_WINDOW      = 16u;

struct MacroCompileResult {
    bool ok = false;
    std::vector<uint8_t> linked_cubin;
    std::vector<DeferredLinkPart> deferred_parts;
    bool deferred_add_mk = false;
    std::vector<uint64_t> smem_ht_image;
    std::vector<std::tuple<uint64_t, uint32_t>> jit_table_entries; // (phys_pc, packed_slot = (sid<<7)|(ljt+1))
    uint32_t num_shards         = 0;
    uint32_t num_dispatch_slots = 0;
    uint64_t valid_mask[MACRO_VALID_MASK_WORDS] = {0ULL, 0ULL, 0ULL, 0ULL, 0ULL, 0ULL, 0ULL, 0ULL};
    std::vector<uint32_t> evicted_shard_ids;
    double emit_ms      = 0.0;
    double par_comp_ms  = 0.0;
    double link_ms      = 0.0;
    int    max_regs     = 0;
    int    max_spills   = 0;
    int    disp_regs    = 0;
    int    disp_stack   = 0;
    std::string err;
};

static inline void analyze_shard_gpr_rw(
    const RegionInfo& reg, MacroShardDesc& sh)
{
    uint32_t rmask = 0, wmask = 0;
    uint32_t frmask = 0, fwmask = 0;
    for (uint32_t gbid : sh.block_ids) {
        const auto& bb = reg.blocks[gbid];
        if (bb.has_back_loop) sh.has_back_loop = true;
        for (const auto& d : bb.insns) {
            uint32_t in = d.insn, op = in & 0x7Fu;
            uint32_t rd = (in >> 7) & 31u, rs1 = (in >> 15) & 31u, rs2 = (in >> 20) & 31u, rs3 = (in >> 27) & 31u;
            uint32_t f7 = (in >> 25) & 0x7Fu;
            uint32_t f3 = (in >> 12) & 7u;
            if (op == 0x33 && f7 == 0x01 && f3 >= 4u && rd != 0u) {
                sh.div64_mask |= (uint8_t)(1u << (f3 - 4u));
            }
            if (op == 0x03 || op == 0x23 || op == 0x07 || op == 0x27 || op == 0x2F) {
                sh.has_mem_ops = true;
                if (op != 0x2F && rs1 == 2) sh.has_sp_ops = true;
                else {
                    sh.has_nonsp_mem = true;
                    if (op == 0x03 || op == 0x07 || op == 0x2F) sh.has_nonsp_read = true;
                    if (op == 0x23 || op == 0x27 || op == 0x2F) sh.has_nonsp_write = true;
                }
            }
            if (op == 0x63 && rv_imm_b(in) <= 0) sh.has_back_loop = true;
            if (op == 0x6F && rv_imm_j(in) <= 0) sh.has_back_loop = true;
            if (rvv::is_rvv_insn(in)) {
                rvv::RvvJitDesc vd;
                if (rvv::classify_rvv_jit(in, vd)) {
                    if (vd.uses_fp) {
                        sh.has_fp = true;
                        sh.has_fp64_arith = true;
                        if (vd.kind == rvv::RvvJitKind::VFMV_F_S) fwmask |= (1u << vd.vd);
                        else if (vd.kind == rvv::RvvJitKind::VFMV_S_F ||
                                 (vd.kind == rvv::RvvJitKind::WARP_FALU && vd.src_kind == 1u))
                            frmask |= (1u << vd.vs1);
                    }
                    if (vd.kind == rvv::RvvJitKind::VSETVLI) { rmask |= (1u << vd.vs1); wmask |= (1u << vd.vd); }
                    else if (vd.kind == rvv::RvvJitKind::VSETIVLI || vd.kind == rvv::RvvJitKind::VMV_X_S) wmask |= (1u << vd.vd);
                    else if (vd.kind == rvv::RvvJitKind::VMV_S_X ||
                             vd.kind == rvv::RvvJitKind::WARP_VLE ||
                             vd.kind == rvv::RvvJitKind::WARP_VSE ||
                             (vd.kind == rvv::RvvJitKind::WARP_IALU && vd.src_kind == 1u))
                        rmask |= (1u << vd.vs1);
                }
            }
            if (is_fp_insn(in)) {
                sh.has_fp = true;
                if (is_fp64_arith(in)) sh.has_fp64_arith = true;
                if (fp_uses_dyn_rm(in)) sh.has_dyn_rm = true;
            }
            switch (op) {
                case 0x37: case 0x17: case 0x6F: wmask |= (1u << rd); break;
                case 0x67: case 0x03: case 0x13: case 0x1B: rmask |= (1u << rs1); wmask |= (1u << rd); break;
                case 0x63: case 0x23: rmask |= (1u << rs1) | (1u << rs2); break;
                case 0x33: case 0x3B: case 0x2F: rmask |= (1u << rs1) | (1u << rs2); wmask |= (1u << rd); break;
                case 0x07: rmask |= (1u << rs1); if (f3 == 2u || f3 == 3u) fwmask |= (1u << rd); break;
                case 0x27: rmask |= (1u << rs1); if (f3 == 2u || f3 == 3u) frmask |= (1u << rs2); break;
                case 0x43: case 0x47: case 0x4B: case 0x4F:
                    frmask |= (1u << rs1) | (1u << rs2) | (1u << rs3);
                    fwmask |= (1u << rd);
                    break;
                case 0x53:
                    if (f7 == 0x50 || f7 == 0x51) {
                        frmask |= (1u << rs1) | (1u << rs2); wmask |= (1u << rd);
                    } else if (f7 == 0x60 || f7 == 0x61 || f7 == 0x70 || f7 == 0x71) {
                        frmask |= (1u << rs1); wmask |= (1u << rd);
                    } else if (f7 == 0x68 || f7 == 0x69 || f7 == 0x78 || f7 == 0x79) {
                        rmask |= (1u << rs1); fwmask |= (1u << rd);
                    } else if (f7 == 0x2C || f7 == 0x2D || f7 == 0x20 || f7 == 0x21) {
                        frmask |= (1u << rs1); fwmask |= (1u << rd);
                    } else {
                        frmask |= (1u << rs1) | (1u << rs2); fwmask |= (1u << rd);
                    }
                    break;
                case 0x73:
                    rmask |= (1u << rs1); wmask |= (1u << rd);
                    break;
            }
        }
    }
    rmask &= ~1u;
    wmask &= ~1u;
    sh.gpr_read_mask  = rmask;
    sh.gpr_write_mask = wmask;
    sh.fpr_read_mask  = frmask;
    sh.fpr_write_mask = fwmask;
}

// Emit shared inline Sv39 / Sv48 / Bare + Direct-VRAM FB + 256B Fine SMC Page-Table Walker
// (Used inside BOTH Macro-Shards AND the Macro-Shard Dispatcher!)
static inline void emit_inline_tlb_walker_body(
    std::ostringstream& ss, const char* pfx)
{
    auto L = [&](const char* name) { return std::string(pfx) + name; };
    ss << L("walk") << ":\n";
    if (apex::warp_dtlb::is_warp_dtlb_enabled()) {
        // Pure-SMEM 2-Way Skewed Victim Probe (idx1 = idx0 ^ 1) — ZERO warp barriers inside .func!
        apex::warp_dtlb::emit_skewed_victim_probe_ptx(ss, pfx, L("ret"), L("store"), false);
    }
    ss << "  @!%p_bare bra " << L("paging") << ";\n"
       << "  mov.u64 %w_pa, %va; mov.u64 %w_pte, 15;\n"
       << "  setp.lt.u64 %p0, %va, " << PHYS_RAM_BASE << "; @%p0 bra " << L("chk_fb") << ";\n"
       << "  sub.u64 %w_pa, %va, " << PHYS_RAM_BASE << ";\n"
       << "  setp.ge.u64 %p0, %w_pa, %rsz; @%p0 bra " << L("fail") << ";\n"
       << "  and.b64 %w_rpage, %w_pa, 18446744073709547520;\n"
       << "  bra " << L("smc") << ";\n"
       << L("paging") << ":\n"
       << "  setp.eq.u32 %p0, %w_mode, 8; @%p0 bra " << L("sv39") << ";\n"
       << "  setp.eq.u32 %p0, %w_mode, 9; @%p0 bra " << L("sv48") << ";\n"
       << "  bra " << L("fail") << ";\n"
       << L("sv39") << ":\n"
       << "  shl.b64 %t0, %va, 25; shr.s64 %t0, %t0, 25;\n"
       << "  setp.ne.u64 %p0, %t0, %va; @%p0 bra " << L("fail") << ";\n"
       << "  mov.u32 %w_lvl, 2; bra " << L("init") << ";\n"
       << L("sv48") << ":\n"
       << "  shl.b64 %t0, %va, 16; shr.s64 %t0, %t0, 16;\n"
       << "  setp.ne.u64 %p0, %t0, %va; @%p0 bra " << L("fail") << ";\n"
       << "  mov.u32 %w_lvl, 3;\n"
       << L("init") << ":\n"
       << "  mov.u64 %w_a, %satp_root;\n"
       << L("loop") << ":\n"
       << "  mul.lo.u32 %w_sh, %w_lvl, 9; add.u32 %w_sh, %w_sh, 12;\n"
       << "  shr.u64 %t0, %va, %w_sh; and.b64 %t0, %t0, 511;\n"
       << "  shl.b64 %t0, %t0, 3; add.u64 %t1, %w_a, %t0;\n"
       << "  setp.lt.u64 %p0, %t1, " << PHYS_RAM_BASE << "; @%p0 bra " << L("fail") << ";\n"
       << "  sub.u64 %t2, %t1, " << PHYS_RAM_BASE << ";\n"
       << "  add.u64 %t3, %t2, 8; setp.gt.u64 %p0, %t3, %rsz; @%p0 bra " << L("fail") << ";\n"
       << "  add.u64 %t3, %ram, %t2;\n"
       << "  ld.global.u64 %w_pte, [%t3];\n"
       << "  and.b64 %t0, %w_pte, 1; setp.eq.u64 %p0, %t0, 0; @%p0 bra " << L("fail") << ";\n"
       << "  and.b64 %t0, %w_pte, 6; setp.eq.u64 %p0, %t0, 4; @%p0 bra " << L("fail") << ";\n"
       << "  and.b64 %t0, %w_pte, 10; setp.ne.u64 %p0, %t0, 0; @%p0 bra " << L("leaf") << ";\n"
       << "  setp.eq.u32 %p0, %w_lvl, 0; @%p0 bra " << L("fail") << ";\n"
       << "  and.b64 %t0, %w_pte, 208; setp.ne.u64 %p0, %t0, 0; @%p0 bra " << L("fail") << ";\n"
       << "  shr.u64 %w_a, %w_pte, 10; and.b64 %w_a, %w_a, 17592186044415; shl.b64 %w_a, %w_a, 12;\n"
       << "  sub.u32 %w_lvl, %w_lvl, 1; bra " << L("loop") << ";\n"
       << L("leaf") << ":\n"
       << "  and.b64 %t0, %w_pte, 16; setp.ne.u64 %p1, %t0, 0;\n"
       << "  setp.eq.u32 %p0, %priv, 0; @!%p0 bra " << L("chk_s") << ";\n"
       << "  @!%p1 bra " << L("fail") << "; bra " << L("chk_perm") << ";\n"
       << L("chk_s") << ":\n"
       << "  @!%p1 bra " << L("chk_perm") << ";\n"
       << "  setp.eq.u32 %p0, %w_acc, 0; @%p0 bra " << L("fail") << ";\n"
       << "  and.b64 %t0, %sst, " << MSTATUS_SUM << "; setp.eq.u64 %p0, %t0, 0; @%p0 bra " << L("fail") << ";\n"
       << L("chk_perm") << ":\n"
       << "  setp.eq.u32 %p0, %w_acc, 0; @%p0 bra " << L("p0") << ";\n"
       << "  setp.eq.u32 %p0, %w_acc, 1; @%p0 bra " << L("p1") << ";\n"
       << "  and.b64 %t0, %w_pte, 4; setp.eq.u64 %p0, %t0, 0; @%p0 bra " << L("fail") << "; bra " << L("chk_ad") << ";\n"
       << L("p0") << ":\n"
       << "  and.b64 %t0, %w_pte, 8; setp.eq.u64 %p0, %t0, 0; @%p0 bra " << L("fail") << "; bra " << L("chk_ad") << ";\n"
       << L("p1") << ":\n"
       << "  and.b64 %t0, %w_pte, 2; setp.ne.u64 %p0, %t0, 0; @%p0 bra " << L("chk_ad") << ";\n"
       << "  and.b64 %t0, %sst, " << MSTATUS_MXR << "; setp.eq.u64 %p0, %t0, 0; @%p0 bra " << L("fail") << ";\n"
       << "  and.b64 %t0, %w_pte, 8; setp.eq.u64 %p0, %t0, 0; @%p0 bra " << L("fail") << ";\n"
       << L("chk_ad") << ":\n"
       << "  and.b64 %t0, %w_pte, 64; setp.eq.u64 %p0, %t0, 0; @%p0 bra " << L("fail") << ";\n"
       << "  setp.ne.u32 %p0, %w_acc, 2; @%p0 bra " << L("pa") << ";\n"
       << "  and.b64 %t0, %w_pte, 128; setp.eq.u64 %p0, %t0, 0; @%p0 bra " << L("fail") << ";\n"
       << L("pa") << ":\n"
       << "  shr.u64 %t0, %w_pte, 10; and.b64 %t0, %t0, 17592186044415;\n"
       << "  setp.eq.u32 %p0, %w_lvl, 0; @%p0 bra " << L("l0") << ";\n"
       << "  mul.lo.u32 %w0, %w_lvl, 9;\n"
       << "  mov.u64 %t1, 1; shl.b64 %t1, %t1, %w0; sub.u64 %t1, %t1, 1;\n"
       << "  and.b64 %t2, %t0, %t1; setp.ne.u64 %p0, %t2, 0; @%p0 bra " << L("fail") << ";\n"
       << "  shr.u64 %t2, %va, 12; and.b64 %t2, %t2, %t1; or.b64 %t0, %t0, %t2;\n"
       << L("l0") << ":\n"
       << "  shl.b64 %w_pa, %t0, 12;\n"
       << "  setp.lt.u64 %p0, %w_pa, " << PHYS_RAM_BASE << "; @%p0 bra " << L("chk_fb") << ";\n"
       << "  sub.u64 %w_rpage, %w_pa, " << PHYS_RAM_BASE << ";\n"
       << "  add.u64 %t1, %w_rpage, 4096; setp.gt.u64 %p0, %t1, %rsz; @%p0 bra " << L("fail") << ";\n"
       << "  bra " << L("smc") << ";\n"
       << L("chk_fb") << ":\n"
       << "  setp.eq.u32 %p0, %w_acc, 0; @%p0 bra " << L("fail") << ";\n"
       << "  setp.lt.u64 %p0, %w_pa, " << PHYS_FB_BASE << "; @%p0 bra " << L("fail") << ";\n"
       << "  sub.u64 %t1, %w_pa, " << PHYS_FB_BASE << ";\n"
       << "  ld.global.u64 %t2, [%vm + " << offsetof(VmState, fb) << "];\n"
       << "  setp.eq.u64 %p0, %t2, 0; @%p0 bra " << L("fail") << ";\n"
       << "  ld.global.u32 %w0, [%vm + " << offsetof(VmState, fb_width) << "];\n"
       << "  ld.global.u32 %w1, [%vm + " << offsetof(VmState, fb_height) << "];\n"
       << "  mul.wide.u32 %t3, %w0, %w1; shl.b64 %t3, %t3, 2;\n"
       << "  add.u64 %t4, %t1, 4096; setp.gt.u64 %p0, %t4, %t3; @%p0 bra " << L("fail") << ";\n"
       << "  setp.eq.u32 %p0, %w_acc, 2; @%p0 st.global.u32 [%vm + " << offsetof(VmState, fb_dirty_gpu) << "], 1;\n"
       << "  and.b64 %t0, %va, 18446744073709547520; or.b64 %w_tag, %t0, %tlb_ctx;\n"
       << "  and.b64 %t3, %w_pte, 4; setp.ne.u64 %p2, %t3, 0;\n"
       << "  @!%p_bare and.b64 %t3, %w_pte, 128; @!%p_bare setp.ne.and.u64 %p2, %t3, 0, %p2;\n"
       << "  selp.u64 %t3, 0, 1, %p2; or.b64 %w_tag, %w_tag, %t3;\n"
       << "  or.b64 %w_tag, %w_tag, 2;\n"
       << "  add.u64 %w_delta, %t2, %t1; sub.u64 %w_delta, %w_delta, %t0;\n"
       << "  bra " << L("store") << ";\n"
       << L("smc") << ":\n"
       << "  and.b64 %t0, %w_pte, 4; setp.ne.u64 %p2, %t0, 0;\n"
       << "  @!%p2 bra " << L("btag") << ";\n"
       << "  @!%p_bare and.b64 %t0, %w_pte, 128; @!%p_bare setp.ne.and.u64 %p2, %t0, 0, %p2;\n"
       << "  @!%p2 bra " << L("btag") << ";\n"
       << "  setp.eq.u64 %p0, %bmap, 0; @%p0 bra " << L("btag") << ";\n"
       << "  shr.u64 %t0, %w_rpage, 12; shr.u64 %t1, %t0, 1; shl.b64 %t1, %t1, 2; add.u64 %t1, %bmap, %t1;\n"
       << "  ld.global.u32 %w0, [%t1]; cvt.u32.u64 %w1, %t0; and.b32 %w1, %w1, 1; shl.b32 %w1, %w1, 4;\n"
       << "  shr.u32 %w0, %w0, %w1; and.b32 %w0, %w0, 65535;\n"
       << "  setp.eq.u32 %p0, %w0, 0; @%p0 bra " << L("btag") << ";\n"
       << "  setp.ne.u32 %p2, %w0, %w0;\n"
       << "  setp.ne.u32 %p0, %w_acc, 2; @%p0 bra " << L("btag") << ";\n"
       << "  cvt.u32.u64 %w2, %va; shr.u32 %w2, %w2, 8; and.b32 %w2, %w2, 15;\n"
       << "  shr.u32 %w0, %w0, %w2; and.b32 %w0, %w0, 1; setp.ne.u32 %p0, %w0, 0; @%p0 bra " << L("fail") << ";\n"
       << L("btag") << ":\n"
       << "  and.b64 %t0, %va, 18446744073709547520; or.b64 %w_tag, %t0, %tlb_ctx;\n"
       << "  selp.u64 %t1, 0, 1, %p2; or.b64 %w_tag, %w_tag, %t1;\n"
       << "  and.b64 %t1, %w_pte, 8; setp.ne.u64 %p3, %t1, 0; selp.u64 %t1, 0, 2, %p3; or.b64 %w_tag, %w_tag, %t1;\n"
       << "  and.b64 %t1, %w_pte, 2; setp.ne.u64 %p4, %t1, 0;\n"
       << "  and.b64 %t2, %sst, " << MSTATUS_MXR << "; setp.ne.and.u64 %p5, %t2, 0, %p3; or.pred %p4, %p4, %p5;\n"
       << "  selp.u64 %t1, 0, 64, %p4; or.b64 %w_tag, %w_tag, %t1;\n"
       << "  add.u64 %w_delta, %ram, %w_rpage; sub.u64 %w_delta, %w_delta, %t0;\n"
       << L("store") << ":\n";
    if (apex::warp_dtlb::is_warp_dtlb_enabled()) {
        apex::warp_dtlb::emit_skewed_victim_store_ptx(ss, pfx, false);
    } else {
        ss << "  cvt.u32.u64 %w0, %va; shr.u32 %w0, %w0, 12; shr.u32 %w1, %w0, 11; xor.b32 %w0, %w0, %w1; and.b32 %w0, %w0, %tlb_mask;\n"
           << "  shl.b32 %soff, %w0, 4; add.u32 %soff, %tlb_sbase, %soff;\n"
           << "  st.shared.v2.u64 [%soff], {%w_tag, %w_delta};\n";
    }
    emit_l2_tlb_write_through_ptx(ss, L("wt_skip"));
    ss << "  bra " << L("ret") << ";\n"
       << L("fail") << ":\n"
       << "  mov.u64 %w_tag, 2048; mov.u64 %w_delta, 0;\n"
       << L("ret") << ":\n";
}

// Partition RegionInfo::blocks into ~target_blocks Macro-Shards using
// Call-Graph & Control-Flow Affinity Clustering (keeping intra-function branches,
// loops, and hot direct call-return clusters inside the SAME shard so static
// jumps emit direct `bra L_blk_X` instead of bouncing through the Dispatcher!).
// Incremental Nursery append stays O(1) because already-sealed shards are never re-partitioned!
inline std::vector<MacroShardDesc> partition_into_macro_shards(
    const RegionInfo& reg, uint32_t target_blocks = 80, uint32_t base_shard_id = 0,
    uint32_t max_insns_per_shard = 0)
{
    std::vector<MacroShardDesc> shards;
    uint32_t n = (uint32_t)reg.blocks.size();
    if (n == 0) return shards;

    // Mark loop headers (targets of backward branches/jumps) so any bailout inside a loop
    // re-enters Native SASS immediately on the next iteration!
    std::vector<uint8_t> is_loop_hdr(n, 0);
    std::vector<std::vector<std::pair<uint32_t, uint8_t>>> adj(n);
    auto add_undir_edge = [&](uint32_t u, uint32_t v, uint8_t w) {
        if (u == v || u >= n || v >= n) return;
        adj[u].emplace_back(v, w);
        adj[v].emplace_back(u, w);
    };

    for (uint32_t u = 0; u < n; ++u) {
        const auto& bb = reg.blocks[u];
        if ((bb.term == TermKind::BRANCH || bb.term == TermKind::JAL) && bb.target_pc <= bb.start_pc) {
            auto it = reg.pc_to_bid.find(bb.target_pc);
            if (it != reg.pc_to_bid.end() && it->second < n) is_loop_hdr[it->second] = 1;
        }
        if (bb.term == TermKind::FALLTHROUGH || bb.term == TermKind::BRANCH) {
            auto it = reg.pc_to_bid.find(bb.end_pc);
            if (it != reg.pc_to_bid.end() && it->second < n) {
                uint8_t w = (reg.blocks[it->second].page_base == bb.page_base) ? 4u : 3u;
                add_undir_edge(u, it->second, w);
            }
        }
        if (bb.term == TermKind::BRANCH) {
            auto it = reg.pc_to_bid.find(bb.target_pc);
            if (it != reg.pc_to_bid.end() && it->second < n) {
                uint8_t w = (reg.blocks[it->second].page_base == bb.page_base) ? 4u : 3u;
                add_undir_edge(u, it->second, w);
            }
        } else if (bb.term == TermKind::JAL) {
            uint32_t rd = bb.insns.empty() ? 0u : ((bb.insns.back().insn >> 7) & 31u);
            auto it = reg.pc_to_bid.find(bb.target_pc);
            if (it != reg.pc_to_bid.end() && it->second < n) {
                uint8_t w = (rd == 0u) ? ((reg.blocks[it->second].page_base == bb.page_base) ? 4u : 3u) : 2u;
                add_undir_edge(u, it->second, w);
            }
            if (rd != 0u) {
                auto rit = reg.pc_to_bid.find(bb.end_pc);
                if (rit != reg.pc_to_bid.end() && rit->second < n) {
                    add_undir_edge(u, rit->second, 3u);
                }
            }
        } else if (bb.term == TermKind::JALR) {
            uint32_t rd = bb.insns.empty() ? 0u : ((bb.insns.back().insn >> 7) & 31u);
            if (rd != 0u) {
                auto rit = reg.pc_to_bid.find(bb.end_pc);
                if (rit != reg.pc_to_bid.end() && rit->second < n) {
                    add_undir_edge(u, rit->second, 3u);
                }
            }
        }
    }

    auto block_needs_jt = [&](uint32_t k) -> bool {
        const auto& bb = reg.blocks[k];
        return (bb.jt_idx >= 0) || bb.is_seed || bb.is_indirect_entry || (bb.in_degree == 0) || (is_loop_hdr[k] != 0);
    };

    const uint32_t max_blks_cap = std::min<uint32_t>(std::max<uint32_t>(target_blocks, 1u), 160u);
    std::vector<uint8_t>  assigned(n, 0);
    std::vector<uint32_t> q_stamp(n, 0);
    uint32_t cur_stamp = 0;
    uint32_t next_unassigned = 0;

    std::vector<uint32_t> q4, q3, q2;
    q4.reserve(256); q3.reserve(256); q2.reserve(256);

    while ((base_shard_id + shards.size()) < MAX_MACRO_SHARDS) {
        while (next_unassigned < n && assigned[next_unassigned]) ++next_unassigned;
        if (next_unassigned >= n) break;

        MacroShardDesc sh;
        sh.shard_id = base_shard_id + (uint32_t)shards.size();

        std::vector<uint32_t> selected;
        selected.reserve(max_blks_cap);
        uint32_t cur_insns = 0;
        uint32_t cur_jt    = 0;
        ++cur_stamp;
        q4.clear(); q3.clear(); q2.clear();
        size_t h4 = 0, h3 = 0, h2 = 0;

        auto can_fit = [&](uint32_t u) -> bool {
            if (assigned[u]) return false;
            if (selected.size() >= max_blks_cap) return false;
            uint32_t bi = (uint32_t)reg.blocks[u].insns.size();
            if (max_insns_per_shard > 0 && !selected.empty() && cur_insns + bi > max_insns_per_shard) return false;
            if (block_needs_jt(u) && cur_jt >= 112u) return false;
            return true;
        };

        auto accept = [&](uint32_t u) {
            assigned[u] = 1;
            selected.push_back(u);
            cur_insns += (uint32_t)reg.blocks[u].insns.size();
            if (block_needs_jt(u)) cur_jt++;
            for (const auto& e : adj[u]) {
                uint32_t v = e.first;
                if (assigned[v] || q_stamp[v] == cur_stamp) continue;
                q_stamp[v] = cur_stamp;
                if (e.second >= 4u)      q4.push_back(v);
                else if (e.second == 3u) q3.push_back(v);
                else                     q2.push_back(v);
            }
        };

        accept(next_unassigned);
        uint32_t scan_cursor = next_unassigned + 1u;

        while (selected.size() < max_blks_cap) {
            uint32_t cand = UINT32_MAX;
            while (h4 < q4.size()) { uint32_t v = q4[h4++]; if (!assigned[v]) { cand = v; break; } }
            if (cand == UINT32_MAX) {
                while (h3 < q3.size()) { uint32_t v = q3[h3++]; if (!assigned[v]) { cand = v; break; } }
            }
            if (cand == UINT32_MAX) {
                while (h2 < q2.size()) { uint32_t v = q2[h2++]; if (!assigned[v]) { cand = v; break; } }
            }
            if (cand != UINT32_MAX) {
                if (can_fit(cand)) accept(cand);
                continue;
            }
            // Current affinity component exhausted — pack next unassigned PC component if room remains!
            if (max_insns_per_shard > 0 && cur_insns >= (max_insns_per_shard * 7u) / 8u) break;
            if (selected.size() >= (max_blks_cap * 7u) / 8u) break;
            while (scan_cursor < n && assigned[scan_cursor]) ++scan_cursor;
            if (scan_cursor >= n || !can_fit(scan_cursor)) break;
            accept(scan_cursor++);
        }

        // Keep blocks inside each shard sorted by start_pc ascending for maximal 0-insn fallthroughs
        // AND deterministic PTX SHA-256 caching!
        std::sort(selected.begin(), selected.end(), [&](uint32_t a, uint32_t b) {
            return reg.blocks[a].start_pc < reg.blocks[b].start_pc;
        });

        for (uint32_t k : selected) {
            const auto& bb = reg.blocks[k];
            bool need_jt = block_needs_jt(k);
            uint32_t lid = (uint32_t)sh.block_ids.size();
            sh.block_ids.push_back(k);
            sh.local_pc_to_lid[bb.start_pc] = lid;
            if (need_jt) {
                int32_t ljt = (int32_t)sh.local_jt_bids.size();
                sh.lid_to_ljt[lid] = ljt;
                sh.local_jt_bids.push_back(lid);
            } else {
                sh.lid_to_ljt[lid] = -1;
            }
        }
        if (sh.local_jt_bids.empty() && !sh.block_ids.empty()) {
            sh.lid_to_ljt[0] = 0;
            sh.local_jt_bids.push_back(0);
        }
        analyze_shard_gpr_rw(reg, sh);
        shards.push_back(std::move(sh));
    }

    // Also mark any cross-shard static branch/call targets as local_jt entries in their target shard!
    std::unordered_map<uint64_t, std::pair<uint32_t, uint32_t>> pc_to_sh_lid;
    for (const auto& sh : shards) {
        for (const auto& kv : sh.local_pc_to_lid) pc_to_sh_lid[kv.first] = {sh.shard_id, kv.second};
    }
    for (const auto& sh : shards) {
        for (uint32_t gbid : sh.block_ids) {
            const auto& bb = reg.blocks[gbid];
            uint64_t tgts[2] = { bb.end_pc, bb.target_pc };
            for (uint64_t tpc : tgts) {
                if (tpc < PHYS_RAM_BASE) continue;
                auto it = pc_to_sh_lid.find(tpc);
                if (it != pc_to_sh_lid.end() && it->second.first != sh.shard_id) {
                    auto& tsh = shards[it->second.first - base_shard_id];
                    uint32_t tlid = it->second.second;
                    if (tsh.lid_to_ljt[tlid] < 0 && tsh.local_jt_bids.size() < 120u) {
                        tsh.lid_to_ljt[tlid] = (int32_t)tsh.local_jt_bids.size();
                        tsh.local_jt_bids.push_back(tlid);
                    }
                }
            }
        }
    }

    return shards;
}

// ============================================================================
// Emit ONE Relocatable Macro-Shard `.func macro_shard_S`
// ============================================================================
inline std::string emit_macro_shard_ptx(
    const RegionInfo& reg,
    const MacroShardDesc& sh,
    const std::unordered_map<uint64_t, uint32_t>& global_pc_to_packed_slot,
    const ApexEmitConfig& cfg,
    uint32_t s_ht_off,
    const WtRegionAnalysis* wt_opt = nullptr,
    bool allow_fp32_native = false)
{
    const uint32_t sid = sh.shard_id;
    const uint32_t gpr_used = sh.gpr_read_mask | sh.gpr_write_mask;
    const uint32_t fpr_used = sh.fpr_read_mask | sh.fpr_write_mask;
    const bool use_fp      = sh.has_fp && (fpr_used != 0);
    // Incremental Linux Macro-Shards keep `allow_fp32_native = false` so FP32-only shards never
    // clobber live FP64 values from other shards; stateless pure-FP32 Tier-2 regions (`!reg.has_fp64_arith`)
    // safely enable `fp32_native = true` for 3-4x faster FP32 SASS & 2.5x smaller PTX!
    const bool fp32_native = allow_fp32_native && use_fp && !reg.has_fp64_arith;

    // Collect Warp-Turbo memops belonging to THIS shard (0 cost if none!)
    std::vector<WtMemop> sh_wt_memops;
    std::unordered_map<uint32_t, uint32_t> lid_to_sh_wt;
    if (wt_opt && wt_opt->has_warp_turbo) {
        for (size_t li = 0; li < sh.block_ids.size(); ++li) {
            uint32_t gbid = sh.block_ids[li];
            auto it = wt_opt->bid_to_wt_idx.find(gbid);
            if (it == wt_opt->bid_to_wt_idx.end()) continue;
            const auto& m = wt_opt->memops[it->second];
            // For 2-BB/3-BB WT loops, require body2_bid in same shard so gpr_write_mask includes all updated regs!
            if ((m.kind == WtMemopKind::STRLEN_BYTE_2BB ||
                 m.kind == WtMemopKind::MEMCMP_BYTE_2BB ||
                 m.kind == WtMemopKind::STRCMP_BYTE     ||
                 m.kind == WtMemopKind::MEMCHR_BYTE_2BB) &&
                sh.local_pc_to_lid.find(reg.blocks[m.body2_bid].start_pc) == sh.local_pc_to_lid.end())
                continue;
            if (sh.local_jt_bids.size() + sh_wt_memops.size() >= 126u) break;
            lid_to_sh_wt[(uint32_t)li] = (uint32_t)sh_wt_memops.size();
            sh_wt_memops.push_back(m);
        }
    }
    // Pre-count warp-dispatched RVV instructions in this shard for L_sjt resume slots
    uint32_t sh_rvv_warp_cnt = 0;
    if (cfg.use_rvv_jit && reg.has_rvv_warp) {
        for (size_t li = 0; li < sh.block_ids.size(); ++li) {
            const auto& bb = reg.blocks[sh.block_ids[li]];
            if (!bb.has_rvv) continue;
            for (const auto& di : bb.insns) {
                rvv::RvvJitDesc vd;
                if (rvv::classify_rvv_jit(di.insn, vd) && vd.needs_warp) {
                    if (sh.local_jt_bids.size() + sh_wt_memops.size() + sh_rvv_warp_cnt < 126u)
                        sh_rvv_warp_cnt++;
                }
            }
        }
    }
    const bool sh_has_wt = !sh_wt_memops.empty() || (sh_rvv_warp_cnt > 0u);

    auto rname = [](uint32_t r) -> std::string {
        return (r == 0) ? "%rz" : ("%gx" + std::to_string(r));
    };
    auto fname = [](uint32_t r) -> std::string {
        return "%gf" + std::to_string(r);
    };

    uint64_t code_min_256 = UINT64_MAX, code_max_256 = 0;
    for (uint64_t sp : reg.subpages256) {
        uint64_t lo = PHYS_RAM_BASE + (sp << 8);
        uint64_t hi = lo + 256ULL;
        if (lo < code_min_256) code_min_256 = lo;
        if (hi > code_max_256) code_max_256 = hi;
    }

    // Pre-analyze memory groups across shard blocks to decide inline Sv39 walker!
    std::vector<std::vector<MemGroup>> all_groups(sh.block_ids.size());
    std::vector<std::vector<int>>      all_i2g(sh.block_ids.size());
    uint32_t shard_mem_groups = 0;
    for (size_t li = 0; li < sh.block_ids.size(); ++li) {
        const auto& bb = reg.blocks[sh.block_ids[li]];
        analyze_block_mem_groups(bb, cfg.use_coalesce, all_groups[li], all_i2g[li]);
        shard_mem_groups += (uint32_t)all_groups[li].size();
        for (const auto& d : bb.insns) {
            if ((d.insn & 0x7Fu) == 0x2Fu) shard_mem_groups++;
        }
    }
    const bool emit_shard_walker = (shard_mem_groups > 0);
    const bool no_l0             = (std::getenv("GPUVM_NO_L0_TLB") != nullptr);
    const bool use_l0_r          = !no_l0 && sh.has_nonsp_read;
    const bool use_l0_w          = !no_l0 && sh.has_nonsp_write;

    // Pre-analyze Single-Diamond & Triangle Hyperblock If-Conversion (`selp`) inside this shard!
    // Upgraded with 100% Safe Non-Faulting Predicated RAM-Load Arms (up to 10 insns, 2 int/FP32 loads)!
    struct ShHbPlan {
        bool     valid    = false;
        bool     has_t    = false;
        bool     has_f    = false;
        bool     t_has_ld = false;
        bool     f_has_ld = false;
        uint32_t li_t     = 0;
        uint32_t li_f     = 0;
        uint32_t join_li  = 0;
        uint32_t wr_t     = 0;
        uint32_t wr_f     = 0;
        uint32_t fwr_t    = 0;
        uint32_t fwr_f    = 0;
        uint32_t cnt_t    = 0;
        uint32_t cnt_f    = 0;
    };
    std::vector<ShHbPlan> hb_plans(sh.block_ids.size());
    std::vector<uint8_t>  skip_dead_blk(sh.block_ids.size(), 0);
    bool shard_has_fp_hb = false;
    const bool allow_p3b_mem_hb = apex::subwarp::subwarp_spec_enabled();

    if (!std::getenv("GPUVM_NO_HB")) {
        // Count intra-shard predecessors to identify dead if-converted arms safely
        std::vector<uint32_t> loc_preds(sh.block_ids.size(), 0);
        for (size_t li = 0; li < sh.block_ids.size(); ++li) {
            const auto& bb = reg.blocks[sh.block_ids[li]];
            if (bb.term == TermKind::FALLTHROUGH || bb.term == TermKind::BRANCH) {
                auto it = sh.local_pc_to_lid.find(bb.end_pc);
                if (it != sh.local_pc_to_lid.end()) loc_preds[it->second]++;
            }
            if (bb.term == TermKind::BRANCH || bb.term == TermKind::JAL) {
                auto it = sh.local_pc_to_lid.find(bb.target_pc);
                if (it != sh.local_pc_to_lid.end()) loc_preds[it->second]++;
            }
        }

        auto is_pure_hb_arm = [&](uint32_t arm_li, uint32_t& wr_mask, uint32_t& fwr_mask, bool& has_ld, uint64_t& join_pc, uint32_t& arm_cnt) -> bool {
            if (sh_has_wt && lid_to_sh_wt.count(arm_li)) return false;
            const auto& ab = reg.blocks[sh.block_ids[arm_li]];
            const size_t max_insns = allow_p3b_mem_hb ? apex::subwarp::HB_MAX_ARM_INSNS : 6u;
            if (ab.insns.empty() || ab.crosses_page_insn) return false;
            size_t ncheck = ab.insns.size();
            if (ab.term == TermKind::FALLTHROUGH) {
                join_pc = ab.end_pc;
            } else if (ab.term == TermKind::JAL && ((ab.insns.back().insn >> 7) & 31u) == 0u) {
                join_pc = ab.target_pc;
                ncheck  = ab.insns.size() - 1;
            } else {
                return false;
            }
            if (ncheck == 0 || ncheck > max_insns) return false;
            wr_mask = 0; fwr_mask = 0; has_ld = false;
            uint32_t n_loads = 0;
            for (size_t k = 0; k < ncheck; ++k) {
                uint32_t in = ab.insns[k].insn;
                uint32_t op = in & 0x7Fu, rd = (in >> 7) & 31u;
                if (apex::subwarp::is_hb_int_alu(in)) {
                    if (rd) wr_mask |= (1u << rd);
                } else if (allow_p3b_mem_hb && apex::subwarp::is_hb_load(in, use_fp)) {
                    n_loads++;
                    if (n_loads > apex::subwarp::HB_MAX_ARM_LOADS) return false;
                    has_ld = true;
                    if (op == 0x07u) fwr_mask |= (1u << rd);
                    else if (rd)     wr_mask  |= (1u << rd);
                } else {
                    return false;
                }
            }
            arm_cnt = (uint32_t)ab.insns.size();
            return true;
        };

        std::vector<uint8_t> arm_used(sh.block_ids.size(), 0);
        for (size_t li = 0; li < sh.block_ids.size(); ++li) {
            if (arm_used[li]) continue;
            const auto& bb = reg.blocks[sh.block_ids[li]];
            if (bb.term != TermKind::BRANCH || bb.insns.empty() || bb.has_back_loop || bb.crosses_page_insn) continue;
            uint32_t last_in = bb.insns.back().insn;
            if ((last_in & 0x7Fu) != 0x63u) continue;
            int64_t tgt_delta = (int64_t)bb.insns.back().off + rv_imm_b(last_in);
            if (tgt_delta <= (int64_t)bb.insns.back().off) continue; // Forward branches only!

            auto it_t = sh.local_pc_to_lid.find(bb.target_pc);
            auto it_f = sh.local_pc_to_lid.find(bb.end_pc);
            if (it_t == sh.local_pc_to_lid.end() || it_f == sh.local_pc_to_lid.end()) continue;
            uint32_t lt = it_t->second, lf = it_f->second;
            if (lt == lf || lt == li || lf == li) continue;
            uint64_t pg = bb.start_pc & ~0xFFFULL;
            if ((reg.blocks[sh.block_ids[lt]].start_pc & ~0xFFFULL) != pg ||
                (reg.blocks[sh.block_ids[lf]].start_pc & ~0xFFFULL) != pg) continue;

            uint32_t wt = 0, wf = 0, fwt = 0, fwf = 0, ct = 0, cf = 0;
            bool ldt = false, ldf = false;
            uint64_t jt = 0, jf = 0;
            bool ok_t = is_pure_hb_arm(lt, wt, fwt, ldt, jt, ct);
            bool ok_f = is_pure_hb_arm(lf, wf, fwf, ldf, jf, cf);

            ShHbPlan p;
            if (ok_f && jf == reg.blocks[sh.block_ids[lt]].start_pc &&
                __builtin_popcount(wf) <= 3 && __builtin_popcount(fwf) <= 2) {
                p.valid = true; p.has_f = true; p.f_has_ld = ldf; p.li_f = lf; p.join_li = lt;
                p.wr_f = wf; p.fwr_f = fwf; p.cnt_f = cf;
            } else if (ok_t && jt == reg.blocks[sh.block_ids[lf]].start_pc &&
                       __builtin_popcount(wt) <= 3 && __builtin_popcount(fwt) <= 2) {
                p.valid = true; p.has_t = true; p.t_has_ld = ldt; p.li_t = lt; p.join_li = lf;
                p.wr_t = wt; p.fwr_t = fwt; p.cnt_t = ct;
            } else if (ok_t && ok_f && jt == jf &&
                       __builtin_popcount(wt | wf) <= 3 && __builtin_popcount(fwt | fwf) <= 2) {
                auto it_j = sh.local_pc_to_lid.find(jt);
                if (it_j != sh.local_pc_to_lid.end() && it_j->second != li &&
                    it_j->second != lt && it_j->second != lf &&
                    (reg.blocks[sh.block_ids[it_j->second]].start_pc & ~0xFFFULL) == pg) {
                    p.valid = true; p.has_t = true; p.has_f = true;
                    p.t_has_ld = ldt; p.f_has_ld = ldf;
                    p.li_t = lt; p.li_f = lf; p.join_li = it_j->second;
                    p.wr_t = wt; p.wr_f = wf; p.fwr_t = fwt; p.fwr_f = fwf;
                    p.cnt_t = ct; p.cnt_f = cf;
                }
            }
            if (p.valid) {
                hb_plans[li] = p;
                if (p.fwr_t || p.fwr_f) shard_has_fp_hb = true;
                auto try_dead = [&](uint32_t ali, bool has_load) {
                    arm_used[ali] = 1;
                    if (has_load) return; // Keep L_blk_<ali> alive as exact cold slow-path fallback on s_tlb miss!
                    const auto& ab = reg.blocks[sh.block_ids[ali]];
                    auto jtit = sh.lid_to_ljt.find(ali);
                    if ((jtit == sh.lid_to_ljt.end() || jtit->second < 0) &&
                        loc_preds[ali] == 1u && ab.in_degree == 1u && !ab.is_seed && !ab.is_indirect_entry) {
                        skip_dead_blk[ali] = 1;
                    }
                };
                if (p.has_t) try_dead(p.li_t, p.t_has_ld);
                if (p.has_f) try_dead(p.li_f, p.f_has_ld);
            }
        }
    }

    // Analyze hot intra-shard self-loops & 2-block/diamond-latch tight loops!
    std::unordered_set<uint32_t> sh_allowed_bids(sh.block_ids.begin(), sh.block_ids.end());
    std::unordered_set<uint32_t> sh_skip_bids;
    if (sh_has_wt) {
        for (const auto& kv : lid_to_sh_wt) sh_skip_bids.insert(sh.block_ids[kv.first]);
    }
    for (size_t li = 0; li < sh.block_ids.size(); ++li) {
        if (skip_dead_blk[li] || hb_plans[li].valid) {
            sh_skip_bids.insert(sh.block_ids[li]);
            if (hb_plans[li].has_t) sh_skip_bids.insert(sh.block_ids[hb_plans[li].li_t]);
            if (hb_plans[li].has_f) sh_skip_bids.insert(sh.block_ids[hb_plans[li].li_f]);
            if (hb_plans[li].valid) sh_skip_bids.insert(sh.block_ids[hb_plans[li].join_li]);
        }
    }
    const apex::loop_opt::LoopRegionPlan loop_plan =
        apex::loop_opt::analyze_loop_region(reg, fp32_native, nullptr, nullptr, &sh_skip_bids, &sh_allowed_bids);
    apex::loop_opt::EmitTargetEnv loop_env{};
    loop_env.is_macro_shard  = true;
    loop_env.has_l0_cache    = false;
    loop_env.fp32_native     = fp32_native;
    loop_env.exit_budget_lbl = "L_sh_ret";
    loop_env.exit_irq_lbl    = "L_sh_bail";
    uint32_t lp_uid = 0;
    std::unordered_map<uint32_t, uint32_t> gbid_to_lid;
    for (size_t li = 0; li < sh.block_ids.size(); ++li) gbid_to_lid[sh.block_ids[li]] = (uint32_t)li;

    std::ostringstream ss;
    ss << ".version 8.0\n.target sm_" << cfg.sm_major << cfg.sm_minor << "\n.address_size 64\n\n";
    ss << ".extern .shared .align 16 .b8 s_dyn[];\n\n";
    ss << ".visible .func (.param .u64 out_res) macro_shard_" << sid << "(\n"
       << "  .param .u64 in_pc, .param .u32 in_ljt_bare, .param .u32 in_rem, .param .u32 in_sregs_off\n"
       << ")\n{\n";

    ss << "  .reg .pred %p<8>, %p_bare, %p_pred" << (sh_has_wt ? ", %p_wt_en" : "") << ";\n"
       << "  .reg .u32  %w<8>, %nw<4>, %ljt, %rem, %w_insns, %sregs, %spred, %w_rslot, %tlb_sbase, %tlb_mask, %soff, %next_slot, %bail_flag, %chk, %fp_dirty;\n" // [P2-A + P2-D]
       << "  .reg .u32  %w_acc, %w_ret, %w_lvl, %w_sh, %w_mode, %priv, %sp_dirty;\n"
       << "  .reg .u64  %vm, %cpu, %ram, %ram_bias, %rsz, %bmap, %satp_root, %sst, %pc, %ret_pc, %sp_vpg, %sp_delta, %sp_host, %grp_host;\n"
       << "  .reg .u64  %tlb_ctx, %va, %vpg, %vpg_ctx, %gptr, %tag, %delta, %chk64, %w_a, %w_pte, %w_pa, %w_rpage, %w_tag, %w_delta, %t<8>, %rz;\n";
    if (use_l0_r)  ss << "  .reg .u64  %l0_rtag, %l0_rdelta;\n";
    if (use_l0_w)  ss << "  .reg .u64  %l0_wtag, %l0_wdelta;\n";
    apex::loop_opt::emit_loop_opt_reg_decls(ss, loop_plan);

    uint32_t pair_decl_mask = 0;
    for (uint32_t r = 1; r < 32; ++r) {
        if (gpr_used & (1u << r)) {
            uint32_t p0 = r & ~1u;
            pair_decl_mask |= (1u << p0) | (1u << (p0 + 1));
        }
    }
    pair_decl_mask &= ~1u;
    for (uint32_t r = 1; r < 32; ++r) {
        if (pair_decl_mask & (1u << r)) ss << "  .reg .u64 %gx" << r << ";\n";
    }
    if (use_fp) {
        for (uint32_t r = 0; r < 32; ++r) {
            if (fpr_used & (1u << r)) {
                ss << "  .reg " << (fp32_native ? ".f32" : ".u64") << " %gf" << r << ";\n";
            }
        }
        if (fp32_native) ss << "  .reg .f32 %fs<4>;\n";
        else             ss << "  .reg .f32 %fs<4>; .reg .f64 %fd<4>;\n";
        if (shard_has_fp_hb) {
            ss << "  .reg " << (fp32_native ? ".f32" : ".u64") << " %fhb<4>;\n";
        }
    }

    ss << "\n  mov.u64 %rz, 0; mov.u32 %w_insns, 0; mov.u32 %next_slot, 0; mov.u32 %bail_flag, 0; mov.u32 %chk, 0; mov.u32 %fp_dirty, 0; mov.u32 %sp_dirty, 0;\n";
    if (use_l0_r) ss << "  mov.u64 %l0_rtag, 18446744073709551615; mov.u64 %l0_rdelta, 0;\n";
    if (use_l0_w) ss << "  mov.u64 %l0_wtag, 18446744073709551615; mov.u64 %l0_wdelta, 0;\n";
    ss << "  ld.param.u64 %pc,    [in_pc];\n"
       << "  ld.param.u32 %w0,    [in_ljt_bare];\n"
       << "  ld.param.u32 %rem,   [in_rem];\n"
       << "  ld.param.u32 %sregs, [in_sregs_off];\n"
       << "  and.b32 %ljt, %w0, 65535; shr.u32 %w1, %w0, 31; setp.ne.u32 %p_bare, %w1, 0;\n";
    if (sh_has_wt) {
        ss << "  and.b32 %w1, %w0, " << WT_REQ_BIT << "; setp.ne.u32 %p_wt_en, %w1, 0;\n";
    }

    // Load ONLY hot core context in prologue (cold %vm/%cpu/%satp_root/%sst/%bmap/%ram/%w_mode/%priv
    // are reloaded lazily inside cold walker/CSR/periodic paths -> frees 14+ registers across ALL hot blocks!)
    ss << "  ld.shared.v2.u64 {%ram_bias, %rsz},   [%sregs + 272];\n"
       << "  ld.shared.v2.u64 {%sp_vpg, %sp_delta},[%sregs + 288];\n"
       << "  ld.shared.v2.u64 {%tlb_ctx, %t0},     [%sregs + 304];\n"
       << "  cvt.u32.u64 %w0, %t0; and.b32 %tlb_sbase, %w0, 65535; shr.u32 %tlb_mask, %w0, 16;\n"
       << "  shr.u64 %t1, %t0, 48; cvt.u32.u64 %w2, %t1; setp.ne.u32 %p_pred, %w2, 0; sub.u32 %spred, %w2, 1; shl.b32 %spred, %spred, 4;\n";

    // If this shard uses FP, check sstatus.FS != 0 (and fcsr.frm == 0 if dynamic rm) BEFORE running!
    if (use_fp) {
        ss << "  ld.shared.u64 %cpu, [%sregs + 264]; ld.shared.u64 %sst, [%sregs + 344];\n"
           << "  and.b64 %t0, %sst, " << MSTATUS_FS_MASK << "; setp.eq.u64 %p0, %t0, 0; @%p0 bra L_sh_bail_early;\n";
        if (sh.has_dyn_rm) {
            ss << "  ld.global.u32 %w0, [%cpu + " << offsetof(CpuState, fcsr) << "];\n"
               << "  and.b32 %w0, %w0, 224; setp.ne.u32 %p0, %w0, 0; @%p0 bra L_sh_bail_early;\n";
        }
    }

    // Liveness-Pruned Vectorized `ld.shared.v2.u64` (LDS.128!)
    // MUST load ALL regs in `gpr_used` (read OR written) so paths that don't write a reg preserve it on exit!
    if (gpr_used & (1u << 1)) {
        ss << "  ld.shared.u64 %gx1, [%sregs + 8];\n";
    }
    for (uint32_t r = 2; r < 32; r += 2) {
        bool r0 = (gpr_used & (1u << r)) != 0;
        bool r1 = (gpr_used & (1u << (r + 1))) != 0;
        if (r0 && r1) {
            ss << "  ld.shared.v2.u64 {%gx" << r << ", %gx" << (r + 1) << "}, [%sregs + " << (r * 8) << "];\n";
        } else if (r0) {
            ss << "  ld.shared.u64 %gx" << r << ", [%sregs + " << (r * 8) << "];\n";
        } else if (r1) {
            ss << "  ld.shared.u64 %gx" << (r + 1) << ", [%sregs + " << ((r + 1) * 8) << "];\n";
        }
    }
    if (use_fp) {
        for (uint32_t r = 0; r < 32; ++r) {
            if (!(fpr_used & (1u << r))) continue;
            if (fp32_native) ss << "  ld.global.f32 %gf" << r << ", [%cpu + " << (256 + r * 8) << "];\n";
            else             ss << "  ld.global.u64 %gf" << r << ", [%cpu + " << (256 + r * 8) << "];\n";
        }
    }

    // Local jump table (plus Warp-Turbo commit slots if sh_has_wt)
    ss << "L_sjt_go:\n"
       << "L_sjt: .branchtargets ";
    for (size_t i = 0; i < sh.local_jt_bids.size(); ++i) {
        if (i > 0) ss << ", ";
        ss << "L_blk_" << sh.local_jt_bids[i];
    }
    for (size_t k = 0; k < sh_wt_memops.size(); ++k) {
        ss << ", L_wt_commit_" << k;
    }
    for (uint32_t k = 0; k < sh_rvv_warp_cnt; ++k) {
        ss << ", L_rvv_ret_" << k;
    }
    ss << ";\n  brx.idx %ljt, L_sjt;\n\n";

    uint32_t next_swret  = 0;
    uint32_t next_divret = 0;
    uint32_t sh_rvv_uid  = 0;
    uint32_t sh_rvv_warp_emitted = 0;
    std::ostringstream cold_ss;

    for (size_t li = 0; li < sh.block_ids.size(); ++li) {
        if (skip_dead_blk[li]) continue;
        uint32_t gbid = sh.block_ids[li];
        const auto& bb = reg.blocks[gbid];
        const auto& groups = all_groups[li];
        const auto& i2g    = all_i2g[li];
        std::vector<bool> grp_emitted(groups.size(), false);
        apex::narrow::BlockNarrowTracker nw; // Intra-block narrow 32-bit shadow promoter

        // Next emitted block index for 0-instruction fallthrough check!
        int64_t next_emitted_li = -1;
        for (size_t nj = li + 1; nj < sh.block_ids.size(); ++nj) {
            if (!skip_dead_blk[nj]) { next_emitted_li = (int64_t)nj; break; }
        }

        // 4-Slot Intra-Block RVWMO Store-to-Load Forwarding (STLF) table!
        struct ShStlfSlot { bool valid = false; uint32_t base = 0; int64_t off = 0; uint32_t sz = 0; uint32_t val_reg = 0; bool is_fp = false; };
        ShStlfSlot stlf[4];
        auto stlf_clear = [&]() { for (int k = 0; k < 4; ++k) stlf[k].valid = false; };
        auto stlf_kill_gpr = [&](uint32_t r) {
            if (!r) return;
            for (int k = 0; k < 4; ++k)
                if (stlf[k].valid && (stlf[k].base == r || (!stlf[k].is_fp && stlf[k].val_reg == r)))
                    stlf[k].valid = false;
        };
        auto stlf_kill_fpr = [&](uint32_t r) {
            for (int k = 0; k < 4; ++k)
                if (stlf[k].valid && stlf[k].is_fp && stlf[k].val_reg == r)
                    stlf[k].valid = false;
        };
        auto stlf_record = [&](uint32_t base, int64_t off, uint32_t sz, uint32_t vreg, bool is_fp) {
            if (!cfg.use_stlf || bb.has_back_loop || bb.is_spin_wait) { stlf_clear(); return; }
            for (int k = 0; k < 4; ++k) {
                if (stlf[k].valid && (stlf[k].base != base ||
                    (stlf[k].off < off + (int64_t)sz && off < stlf[k].off + (int64_t)stlf[k].sz))) {
                    stlf[k].valid = false;
                }
            }
            for (int k = 3; k > 0; --k) stlf[k] = stlf[k - 1];
            stlf[0] = {true, base, off, sz, vreg, is_fp};
        };
        auto stlf_find = [&](uint32_t base, int64_t off, uint32_t sz, bool is_fp) -> int {
            if (!cfg.use_stlf || bb.has_back_loop || bb.is_spin_wait) return -1;
            for (int k = 0; k < 4; ++k) {
                if (stlf[k].valid && stlf[k].base == base && stlf[k].off == off &&
                    stlf[k].sz == sz && stlf[k].is_fp == is_fp) return k;
            }
            return -1;
        };

        ss << "L_blk_" << li << ":\n";
        if (bb.crosses_page_insn) {
            ss << "  @!%p_bare bra L_sh_bail;\n";
        }
        // Emit Warp-Turbo fast-path guard at head of detected bulk memop loops!
        if (sh_has_wt) {
            auto wtit = lid_to_sh_wt.find((uint32_t)li);
            if (wtit != lid_to_sh_wt.end()) {
                uint32_t k = wtit->second;
                uint32_t commit_ljt = (uint32_t)sh.local_jt_bids.size() + k;
                uint32_t commit_packed = (sid << MACRO_SLOT_SHIFT) | (commit_ljt + 1u);
                ss << "  ld.shared.u64 %vm, [%sregs + 256]; ld.shared.u64 %ram, [%sregs + 360];\n";
                emit_wt_block_prologue(ss, cold_ss, sh_wt_memops[k], k, true, commit_packed,
                                       next_swret, "L_swk_pre", "L_swret_", cfg.use_warp_turbo2);
            }
        }
        // Intra-Shard Self-Loop Burst OR Diamond-Latch Header Prologue!
        if (!sh_has_wt || !lid_to_sh_wt.count((uint32_t)li)) {
            if (loop_plan.self_loops.count(gbid)) {
                auto fit = sh.local_pc_to_lid.find(bb.end_pc);
                bool fall_in = (fit != sh.local_pc_to_lid.end());
                std::string fall_lbl = fall_in ? ("L_blk_" + std::to_string(fit->second)) : "L_sh_chain";
                bool fall_sp = fall_in && ((bb.start_pc & ~0xFFFULL) == (bb.end_pc & ~0xFFFULL));
                std::string epi_lbl = "L_lp_epi_" + std::to_string(li);
                if (apex::loop_opt::emit_self_loop_burst(ss, cold_ss, loop_plan, gbid, loop_env,
                                                         epi_lbl, fall_lbl, (int64_t)(bb.end_pc - bb.start_pc),
                                                         fall_sp, lp_uid)) {
                    ss << epi_lbl << ":\n";
                }
            } else if (loop_plan.diamond_by_hdr.count(gbid)) {
                apex::loop_opt::emit_diamond_hdr_prologue(ss, loop_plan, gbid, "L_dl_fast_" + std::to_string(li));
            }
        }

        auto lbl = [&](const char* kind, uint32_t idx) {
            return "L_b" + std::to_string(li) + "_" + kind + "_" + std::to_string(idx);
        };

        auto emit_static_jump = [&](uint64_t tgt_phys, int64_t pc_delta, uint32_t cnt,
                                    bool is_back, bool count_added, int64_t next_li) {
            if (!count_added) ss << "  add.u32 %w_insns, %w_insns, " << cnt << ";\n";
            ss << "  add.u64 %pc, %pc, " << (uint64_t)pc_delta << ";\n";
            auto lit = sh.local_pc_to_lid.find(tgt_phys);
            if (lit != sh.local_pc_to_lid.end()) {
                uint32_t tgt_li = lit->second;
                bool same_page = ((bb.start_pc & ~0xFFFULL) == (tgt_phys & ~0xFFFULL));
                if (is_back) {
                    ss << "  setp.ge.u32 %p7, %w_insns, %rem; @%p7 bra L_sh_ret;\n";
                    // [P2-C + P2-B + P2-E] Route cold backedge IRQ check directly to target block when non-spin same-page (with lazy cold-context reloads!)
                    bool direct_cold_tgt = (!bb.is_spin_wait && same_page);
                    std::string lchk = lbl("bchk", tgt_li);
                    std::string lc   = direct_cold_tgt ? ("L_blk_" + std::to_string(tgt_li)) : lbl("bc", tgt_li);
                    ss << "  add.u32 %chk, %chk, 1; and.b32 %w7, %chk, 4095; setp.eq.u32 %p7, %w7, 0; @%p7 bra " << lchk << ";\n";
                    if (!direct_cold_tgt) ss << lc << ":\n";
                    cold_ss << lchk << ":\n"
                            << "  ld.shared.v2.u64 {%vm, %cpu}, [%sregs + 256];\n"
                            << "  ld.global.u32 %w7, [%vm + " << offsetof(VmState, stop_gpu) << "];\n"
                            << "  ld.global.u32 %w6, [%vm + " << offsetof(VmState, jit_swap_gpu) << "]; or.b32 %w7, %w7, %w6;\n"
                            << "  ld.global.u32 %w6, [%vm + " << offsetof(VmState, jit_irq_wake) << "]; or.b32 %w7, %w7, %w6;\n"
                            << "  setp.ne.u32 %p7, %w7, 0; @%p7 bra L_sh_bail;\n"
                            << "  ld.shared.u64 %t1, [%sregs + 328]; cvt.u32.u64 %w6, %t1; shr.u64 %t1, %t1, 32; cvt.u32.u64 %w5, %t1;\n"
                            << "  ld.global.u32 %w7, [%vm + " << offsetof(VmState, jit_epoch) << "]; setp.ne.u32 %p7, %w7, %w6; @%p7 bra L_sh_bail;\n"
                            << "  ld.global.u32 %w7, [%vm + " << offsetof(VmState, tlb_epoch) << "]; setp.ne.u32 %p7, %w7, %w5; @%p7 bra L_sh_bail;\n";
                    if (bb.has_back_loop) {
                        cold_ss << "  ld.shared.u64 %t0, [%sregs + 312]; shr.u64 %t0, %t0, 40; cvt.u32.u64 %priv, %t0; and.b32 %priv, %priv, 255;\n"
                                << "  setp.eq.u32 %p7, %priv, " << PRIV_M << "; @%p7 bra " << lc << ";\n"
                                << "  ld.shared.u64 %sst, [%sregs + 344];\n"
                                << "  and.b64 %t0, %sst, " << MSTATUS_SIE << "; setp.ne.u64 %p7, %t0, 0; setp.eq.or.u32 %p7, %priv, 0, %p7; @!%p7 bra " << lc << ";\n"
                                << "  ld.global.u64 %t1, [%cpu + " << offsetof(CpuState, sie) << "]; setp.eq.u64 %p7, %t1, 0; @%p7 bra " << lc << ";\n"
                                << "  ld.global.u32 %w7, [%cpu + " << offsetof(CpuState, pending_sip) << "]; cvt.u64.u32 %t2, %w7; and.b64 %t2, %t2, %t1; setp.ne.u64 %p7, %t2, 0; @%p7 bra L_sh_bail;\n"
                                << "  and.b64 %t2, %t1, " << IRQ_BIT_STIP << "; setp.eq.u64 %p7, %t2, 0; @%p7 bra " << lc << ";\n"
                                << "  ld.global.u64 %t3, [%cpu + " << offsetof(CpuState, stimecmp) << "];\n"
                                << "  mov.u64 %t4, %globaltimer; ld.global.u64 %t5, [%vm + " << offsetof(VmState, boot_globaltimer_ns) << "];\n"
                                << "  sub.u64 %t4, %t4, %t5; ld.global.u32 %w7, [%vm + " << offsetof(VmState, time_shift) << "]; shr.u64 %t4, %t4, %w7;\n"
                                << "  ld.global.u64 %t5, [%vm + " << offsetof(VmState, time_warp_ticks) << "]; add.u64 %t4, %t4, %t5;\n"
                                << "  setp.ge.u64 %p7, %t4, %t3; @%p7 bra L_sh_bail;\n";
                    }
                    cold_ss << "  bra " << lc << ";\n";
                    if (bb.is_spin_wait) {
                        ss << "  nanosleep.u32 64;\n"
                           << "  add.u32 %chk, %chk, 1; setp.ge.u32 %p7, %chk, 8192; @%p7 bra L_sh_bail;\n";
                    }
                }
                if (same_page) {
                    if (!is_back && (int64_t)tgt_li == next_li) {
                        // Direct fallthrough!
                    } else {
                        ss << "  bra L_blk_" << tgt_li << ";\n";
                    }
                } else {
                    emit_sv39_xpage_chain_ptx(ss, tgt_phys, "L_blk_" + std::to_string(tgt_li), "L_sh_chain");
                }
            } else {
                // Always route cross-shard jumps through L_sh_chain (SMEM s_ht -> VRAM d_jit_table)
                // so per-shard SMC eviction, nursery compaction, and shard_id recycling never leave
                // stale hardcoded (sid, ljt) pairs inside cached shard CUBINs!
                (void)global_pc_to_packed_slot;
                ss << "  bra L_sh_chain;\n";
            }
        };

        // Fast XOR-Folded SMEM TLB + Inline Zero-Call Sv39/Sv48/FB Walker on miss!
        auto emit_group_translate = [&](uint32_t tag_idx, uint32_t insn_off, uint32_t insns_before,
                                        uint32_t rs1, int64_t min_off, int64_t span,
                                        uint32_t align, bool is_write, bool is_sp_grp,
                                        const char* out_ptr_reg) {
            std::string lgo   = lbl("tgo", tag_idx);
            std::string lwalk = lbl("twk", tag_idx);
            uint32_t wid = next_swret++;

            if (min_off == 0) ss << "  mov.u64 %va, " << rname(rs1) << ";\n";
            else              ss << "  add.u64 %va, " << rname(rs1) << ", " << (uint64_t)min_off << ";\n";
            ss << "  and.b64 %vpg, %va, 18446744073709547520; cvt.u32.u64 %w0, %va;\n";

            if (is_sp_grp) {
                ss << "  setp.eq.u64 %p0, %vpg, %sp_vpg; mov.u64 %delta, %sp_delta;\n";
                if (align > 1)    ss << "  and.b32 %w1, %w0, " << (align - 1) << "; setp.eq.and.u32 %p0, %w1, 0, %p0;\n";
                if (span > align) ss << "  and.b32 %w1, %w0, 4095; setp.le.and.u32 %p0, %w1, " << (4096 - span) << ", %p0;\n";
                ss << "  @!%p0 bra " << lwalk << ";\n"
                   << "  add.u64 " << out_ptr_reg << ", %va, %delta;\n"
                   << lgo << ":\n";
            } else if (!is_write) {
                if (use_l0_r) {
                    ss << "  setp.eq.u64 %p0, %vpg, %l0_rtag;\n"
                       << "  selp.u64 %delta, %l0_rdelta, %ram_bias, %p0;\n"
                       << "  sub.u64 %t1, %va, " << PHYS_RAM_BASE << "; add.u64 %t2, %t1, " << span << ";\n"
                       << "  setp.le.and.u64 %p1, %t2, %rsz, %p_bare; setp.ge.and.u64 %p1, %va, " << PHYS_RAM_BASE << ", %p1;\n"
                       << "  or.pred %p0, %p0, %p1;\n"
                       << "  @!%p0 shr.u32 %w1, %w0, 12; @!%p0 shr.u32 %w2, %w1, 11; @!%p0 xor.b32 %w1, %w1, %w2; @!%p0 and.b32 %w1, %w1, %tlb_mask;\n"
                       << "  @!%p0 shl.b32 %soff, %w1, 4; @!%p0 add.u32 %soff, %tlb_sbase, %soff;\n"
                       << "  @!%p0 ld.shared.v2.u64 {%tag, %delta}, [%soff];\n"
                       << "  @!%p0 or.b64 %vpg_ctx, %vpg, %tlb_ctx; @!%p0 and.b64 %chk64, %tag, 18446744073709551612;\n"
                       << "  @!%p0 setp.eq.u64 %p0, %chk64, %vpg_ctx;\n"
                       << "  not.pred %p2, %p1; and.pred %p2, %p0, %p2;\n"
                       << "  @%p2 mov.u64 %l0_rtag, %vpg; @%p2 mov.u64 %l0_rdelta, %delta;\n";
                } else {
                    ss << "  sub.u64 %t1, %va, " << PHYS_RAM_BASE << "; add.u64 %t2, %t1, " << span << ";\n"
                       << "  setp.le.and.u64 %p0, %t2, %rsz, %p_bare; setp.ge.and.u64 %p0, %va, " << PHYS_RAM_BASE << ", %p0;\n"
                       << "  mov.u64 %delta, %ram_bias; mov.pred %p1, %p0;\n"
                       << "  @!%p0 shr.u32 %w1, %w0, 12; @!%p0 shr.u32 %w2, %w1, 11; @!%p0 xor.b32 %w1, %w1, %w2; @!%p0 and.b32 %w1, %w1, %tlb_mask;\n"
                       << "  @!%p0 shl.b32 %soff, %w1, 4; @!%p0 add.u32 %soff, %tlb_sbase, %soff;\n"
                       << "  @!%p0 ld.shared.v2.u64 {%tag, %delta}, [%soff];\n"
                       << "  @!%p0 or.b64 %vpg_ctx, %vpg, %tlb_ctx; @!%p0 and.b64 %chk64, %tag, 18446744073709551612;\n"
                       << "  @!%p0 setp.eq.u64 %p0, %chk64, %vpg_ctx;\n";
                }
                if (align > 1)    ss << "  and.b32 %w1, %w0, " << (align - 1) << "; setp.eq.and.u32 %p0, %w1, 0, %p0;\n";
                if (span > align) ss << "  @!%p1 and.b32 %w1, %w0, 4095; @!%p1 setp.le.and.u32 %p0, %w1, " << (4096 - span) << ", %p0;\n";
                ss << "  @!%p0 bra " << lwalk << ";\n"
                   << "  add.u64 " << out_ptr_reg << ", %va, %delta;\n"
                   << lgo << ":\n";
            } else {
                // Live-SMC-safe write translation (1-entry Reg L0 Write D-TLB -> XOR-folded SMEM TLB -> live d_sub_bmap walker)
                if (use_l0_w) {
                    ss << "  setp.eq.u64 %p0, %vpg, %l0_wtag; mov.u64 %delta, %l0_wdelta;\n"
                       << "  @!%p0 shr.u32 %w1, %w0, 12; @!%p0 shr.u32 %w2, %w1, 11; @!%p0 xor.b32 %w1, %w1, %w2; @!%p0 and.b32 %w1, %w1, %tlb_mask;\n"
                       << "  @!%p0 shl.b32 %soff, %w1, 4; @!%p0 add.u32 %soff, %tlb_sbase, %soff;\n"
                       << "  @!%p0 ld.shared.v2.u64 {%tag, %delta}, [%soff];\n"
                       << "  @!%p0 or.b64 %vpg_ctx, %vpg, %tlb_ctx; @!%p0 and.b64 %chk64, %tag, 18446744073709551549;\n"
                       << "  @!%p0 setp.eq.u64 %p0, %chk64, %vpg_ctx;\n"
                       << "  @%p0 mov.u64 %l0_wtag, %vpg; @%p0 mov.u64 %l0_wdelta, %delta;\n";
                } else {
                    ss << "  shr.u32 %w1, %w0, 12; shr.u32 %w2, %w1, 11; xor.b32 %w1, %w1, %w2; and.b32 %w1, %w1, %tlb_mask;\n"
                       << "  shl.b32 %soff, %w1, 4; add.u32 %soff, %tlb_sbase, %soff;\n"
                       << "  ld.shared.v2.u64 {%tag, %delta}, [%soff];\n"
                       << "  or.b64 %vpg_ctx, %vpg, %tlb_ctx; and.b64 %chk64, %tag, 18446744073709551549;\n"
                       << "  setp.eq.u64 %p0, %chk64, %vpg_ctx;\n";
                }
                if (align > 1)    ss << "  and.b32 %w1, %w0, " << (align - 1) << "; setp.eq.and.u32 %p0, %w1, 0, %p0;\n";
                if (span > align) ss << "  and.b32 %w1, %w0, 4095; setp.le.and.u32 %p0, %w1, " << (4096 - span) << ", %p0;\n";
                ss << "  @!%p0 bra " << lwalk << ";\n"
                   << "  add.u64 " << out_ptr_reg << ", %va, %delta;\n"
                   << lgo << ":\n";
            }

            // Cold inline walker stub
            cold_ss << lwalk << ":\n";
            if (align > 1) {
                cold_ss << "  cvt.u32.u64 %w0, %va; and.b32 %w1, %w0, " << (align - 1) << "; setp.ne.u32 %p0, %w1, 0;\n";
                if (insn_off > 0)     cold_ss << "  @%p0 add.u64 %pc, %pc, " << insn_off << ";\n";
                if (insns_before > 0) cold_ss << "  @%p0 add.u32 %w_insns, %w_insns, " << insns_before << ";\n";
                cold_ss << "  @%p0 bra L_sh_bail;\n";
            }
            if (span > align) {
                cold_ss << "  cvt.u32.u64 %w0, %va; and.b32 %w1, %w0, 4095; setp.gt.u32 %p0, %w1, " << (4096 - span) << ";\n";
                if (insn_off > 0)     cold_ss << "  @%p0 add.u64 %pc, %pc, " << insn_off << ";\n";
                if (insns_before > 0) cold_ss << "  @%p0 add.u32 %w_insns, %w_insns, " << insns_before << ";\n";
                cold_ss << "  @%p0 bra L_sh_bail;\n";
            }
            cold_ss << "  mov.u32 %w_acc, " << (is_write ? 2 : 1) << ";\n"
                    << "  mov.u32 %w_ret, " << wid << ";\n"
                    << "  bra L_swk_pre;\n"
                    << "L_swret_" << wid << ":\n"
                    << "  setp.eq.u64 %p0, %w_tag, 2048;\n";
            if (insn_off > 0)     cold_ss << "  @%p0 add.u64 %pc, %pc, " << insn_off << ";\n";
            if (insns_before > 0) cold_ss << "  @%p0 add.u32 %w_insns, %w_insns, " << insns_before << ";\n";
            cold_ss << "  @%p0 bra L_sh_bail;\n";
            if (is_sp_grp) {
                cold_ss << "  and.b64 %t0, %w_tag, 1; setp.eq.u64 %p0, %t0, 0;\n"
                        << "  @%p0 mov.u64 %sp_vpg, %vpg; @%p0 mov.u64 %sp_delta, %w_delta; @%p0 mov.u32 %sp_dirty, 1;\n";
            } else if (!is_write && use_l0_r) {
                cold_ss << "  mov.u64 %l0_rtag, %vpg; mov.u64 %l0_rdelta, %w_delta;\n";
            } else if (is_write && use_l0_w) {
                cold_ss << "  and.b64 %t0, %w_tag, 1; setp.eq.u64 %p0, %t0, 0;\n"
                        << "  @%p0 mov.u64 %l0_wtag, %vpg; @%p0 mov.u64 %l0_wdelta, %w_delta;\n";
            }
            cold_ss << "  add.u64 " << out_ptr_reg << ", %va, %w_delta; bra " << lgo << ";\n";
        };

        auto ensure_mem_ptr_info = [&](size_t i, uint32_t off, int64_t imm,
                                       std::string& addr_expr, const char*& base_reg_out, int64_t& delta_off_out) {
            int gid = i2g[i];
            const auto& g = groups[gid];
            const char* base_reg = g.is_sp ? "%sp_host" : "%grp_host";
            if (!grp_emitted[gid]) {
                nw.flush_all(ss);
                emit_group_translate((uint32_t)i, off, (uint32_t)i, g.rs1, g.min_off,
                                     g.max_end - g.min_off, g.max_align, g.has_write, g.is_sp, base_reg);
                grp_emitted[gid] = true;
            }
            int64_t delta_off = imm - g.min_off;
            base_reg_out  = base_reg;
            delta_off_out = delta_off;
            if (delta_off == 0) addr_expr = std::string("[") + base_reg + "]";
            else                addr_expr = std::string("[") + base_reg + " + " + std::to_string(delta_off) + "]";
        };
        auto ensure_mem_ptr = [&](size_t i, uint32_t off, int64_t imm, std::string& addr_expr) {
            const char* dummy_b = nullptr; int64_t dummy_d = 0;
            ensure_mem_ptr_info(i, off, imm, addr_expr, dummy_b, dummy_d);
        };

        // Pure non-trapping integer ALU emitter (used by Hyperblock If-Conversion; never touches %p6!)
        auto emit_pure_hb_alu = [&](const DecInsn& d, uint64_t hdr_start_pc) {
            uint32_t in = d.insn, op = in & 0x7Fu, rd = (in >> 7) & 31u;
            uint32_t f3 = (in >> 12) & 7u, rs1 = (in >> 15) & 31u, rs2 = (in >> 20) & 31u, f7 = (in >> 25) & 0x7Fu;
            if (!rd) return;
            switch (op) {
                case 0x37: ss << "  mov.u64 " << rname(rd) << ", " << (uint64_t)rv_imm_u(in) << ";\n"; break;
                case 0x17: ss << "  add.u64 " << rname(rd) << ", %pc, " << (uint64_t)((int64_t)(d.phys_pc - hdr_start_pc) + rv_imm_u(in)) << ";\n"; break;
                case 0x13: {
                    int64_t imm = rv_imm_i(in);
                    switch (f3) {
                        case 0:
                            if (rs1 == 0) ss << "  mov.u64 " << rname(rd) << ", " << (uint64_t)imm << ";\n";
                            else if (imm == 0) ss << "  mov.u64 " << rname(rd) << ", " << rname(rs1) << ";\n";
                            else ss << "  add.u64 " << rname(rd) << ", " << rname(rs1) << ", " << (uint64_t)imm << ";\n";
                            break;
                        case 2: ss << "  setp.lt.s64 %p0, " << rname(rs1) << ", " << (uint64_t)imm << "; selp.u64 " << rname(rd) << ", 1, 0, %p0;\n"; break;
                        case 3: ss << "  setp.lt.u64 %p0, " << rname(rs1) << ", " << (uint64_t)imm << "; selp.u64 " << rname(rd) << ", 1, 0, %p0;\n"; break;
                        case 4: ss << "  xor.b64 " << rname(rd) << ", " << rname(rs1) << ", " << (uint64_t)imm << ";\n"; break;
                        case 6: ss << "  or.b64  " << rname(rd) << ", " << rname(rs1) << ", " << (uint64_t)imm << ";\n"; break;
                        case 7: ss << "  and.b64 " << rname(rd) << ", " << rname(rs1) << ", " << (uint64_t)imm << ";\n"; break;
                        case 1: ss << "  shl.b64 " << rname(rd) << ", " << rname(rs1) << ", " << ((in >> 20) & 63u) << ";\n"; break;
                        case 5:
                            if ((in >> 26) == 0) ss << "  shr.u64 " << rname(rd) << ", " << rname(rs1) << ", " << ((in >> 20) & 63u) << ";\n";
                            else                 ss << "  shr.s64 " << rname(rd) << ", " << rname(rs1) << ", " << ((in >> 20) & 63u) << ";\n";
                            break;
                    }
                    break;
                }
                case 0x1B: {
                    int32_t imm = (int32_t)rv_imm_i(in);
                    ss << "  cvt.u32.u64 %w0, " << rname(rs1) << ";\n";
                    if (f3 == 0)      ss << "  add.u32 %w0, %w0, " << (uint32_t)imm << ";\n";
                    else if (f3 == 1) ss << "  shl.b32 %w0, %w0, " << (rs2 & 31u) << ";\n";
                    else if (f7 == 0) ss << "  shr.u32 %w0, %w0, " << (rs2 & 31u) << ";\n";
                    else              ss << "  shr.s32 %w0, %w0, " << (rs2 & 31u) << ";\n";
                    ss << "  cvt.s64.s32 " << rname(rd) << ", %w0;\n";
                    break;
                }
                case 0x33: {
                    if (f7 == 0x01) {
                        switch (f3) {
                            case 0: ss << "  mul.lo.u64 " << rname(rd) << ", " << rname(rs1) << ", " << rname(rs2) << ";\n"; break;
                            case 1: ss << "  mul.hi.s64 " << rname(rd) << ", " << rname(rs1) << ", " << rname(rs2) << ";\n"; break;
                            case 2: ss << "  mul.hi.u64 %t0, " << rname(rs1) << ", " << rname(rs2) << "; setp.lt.s64 %p0, " << rname(rs1) << ", 0; sub.u64 %t1, %t0, " << rname(rs2) << "; selp.u64 " << rname(rd) << ", %t1, %t0, %p0;\n"; break;
                            case 3: ss << "  mul.hi.u64 " << rname(rd) << ", " << rname(rs1) << ", " << rname(rs2) << ";\n"; break;
                        }
                    } else if (f7 == 0x20) {
                        if (f3 == 0) ss << "  sub.u64 " << rname(rd) << ", " << rname(rs1) << ", " << rname(rs2) << ";\n";
                        else ss << "  cvt.u32.u64 %w0, " << rname(rs2) << "; and.b32 %w0, %w0, 63; shr.s64 " << rname(rd) << ", " << rname(rs1) << ", %w0;\n";
                    } else {
                        switch (f3) {
                            case 0: ss << "  add.u64 " << rname(rd) << ", " << rname(rs1) << ", " << rname(rs2) << ";\n"; break;
                            case 1: ss << "  cvt.u32.u64 %w0, " << rname(rs2) << "; and.b32 %w0, %w0, 63; shl.b64 " << rname(rd) << ", " << rname(rs1) << ", %w0;\n"; break;
                            case 2: ss << "  setp.lt.s64 %p0, " << rname(rs1) << ", " << rname(rs2) << "; selp.u64 " << rname(rd) << ", 1, 0, %p0;\n"; break;
                            case 3: ss << "  setp.lt.u64 %p0, " << rname(rs1) << ", " << rname(rs2) << "; selp.u64 " << rname(rd) << ", 1, 0, %p0;\n"; break;
                            case 4: ss << "  xor.b64 " << rname(rd) << ", " << rname(rs1) << ", " << rname(rs2) << ";\n"; break;
                            case 5: ss << "  cvt.u32.u64 %w0, " << rname(rs2) << "; and.b32 %w0, %w0, 63; shr.u64 " << rname(rd) << ", " << rname(rs1) << ", %w0;\n"; break;
                            case 6: ss << "  or.b64  " << rname(rd) << ", " << rname(rs1) << ", " << rname(rs2) << ";\n"; break;
                            case 7: ss << "  and.b64 " << rname(rd) << ", " << rname(rs1) << ", " << rname(rs2) << ";\n"; break;
                        }
                    }
                    break;
                }
                case 0x3B: {
                    ss << "  cvt.u32.u64 %w0, " << rname(rs1) << "; cvt.u32.u64 %w1, " << rname(rs2) << ";\n";
                    if (f7 == 0x01)      ss << "  mul.lo.u32 %w0, %w0, %w1;\n";
                    else if (f7 == 0x20) {
                        if (f3 == 0) ss << "  sub.u32 %w0, %w0, %w1;\n";
                        else         ss << "  and.b32 %w1, %w1, 31; shr.s32 %w0, %w0, %w1;\n";
                    } else {
                        if (f3 == 0)      ss << "  add.u32 %w0, %w0, %w1;\n";
                        else if (f3 == 1) ss << "  and.b32 %w1, %w1, 31; shl.b32 %w0, %w0, %w1;\n";
                        else              ss << "  and.b32 %w1, %w1, 31; shr.u32 %w0, %w0, %w1;\n";
                    }
                    ss << "  cvt.s64.s32 " << rname(rd) << ", %w0;\n";
                    break;
                }
            }
        };

        // Pointer-chase runahead prefetch analysis for Macro-Shard block
        const uint32_t pf_gbid = sh.block_ids[li];
        const apex::warp_dtlb::BbPrefetchHint bb_pf = apex::warp_dtlb::is_runahead_enabled()
            ? apex::warp_dtlb::analyze_bb_pointer_chase(bb, bb.has_back_loop || loop_plan.diamond_by_hdr.count(pf_gbid) || loop_plan.self_loops.count(pf_gbid))
            : apex::warp_dtlb::BbPrefetchHint{};

        bool emitted_term = false;
        for (size_t i = 0; i < bb.insns.size(); ++i) {
            uint32_t off = bb.insns[i].off, ilen = bb.insns[i].ilen, insn = bb.insns[i].insn;
            uint32_t op = insn & 0x7Fu, rd = (insn >> 7) & 31u, f3 = (insn >> 12) & 7u;
            uint32_t rs1 = (insn >> 15) & 31u, rs2 = (insn >> 20) & 31u, rs3 = (insn >> 27) & 31u, f7 = (insn >> 25) & 0x7Fu;

            switch (op) {
                case 0x37: if (rd) { stlf_kill_gpr(rd); nw.emit_lui(ss, rd, rv_imm_u(insn)); } break; // [P2-B + P2-D]
                case 0x17: if (rd) { stlf_kill_gpr(rd); ss << "  add.u64 " << rname(rd) << ", %pc, " << (uint64_t)((int64_t)off + rv_imm_u(insn)) << ";\n"; nw.kill(rd); } break; // [P2-B + P2-D]
                case 0x0F:
                    stlf_clear(); nw.flush_all(ss); ss << "  membar.gl;\n";
                    if (f3 == 1) {
                        ss << "  ld.shared.u64 %t0, [%sregs + 256]; atom.global.add.u32 %w0, [%t0 + " << offsetof(VmState, uop_epoch) << "], 1;\n";
                    }
                    break; // [P2-B + P2-D]
                case 0x2F: { // Full RV64A Atomics [P2-B + P2-D]
                    stlf_clear();
                    nw.flush_all(ss);
                    uint32_t sz = (f3 == 2) ? 4u : 8u;
                    uint32_t f5 = f7 >> 2;
                    emit_group_translate((uint32_t)i, off, (uint32_t)i, rs1, 0, sz, sz, (f5 != 0x02), false, "%gptr");
                    if (f5 == 0x02) { // LR.W / LR.D
                        ss << "  ld.shared.u64 %cpu, [%sregs + 264]; ld.shared.u64 %ram, [%sregs + 360];\n"
                           << "  membar.gl;\n";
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
                    } else if (f5 == 0x03) { // SC.W / SC.D
                        std::string lfail = lbl("scfail", (uint32_t)i);
                        std::string ldone = lbl("scdone", (uint32_t)i);
                        ss << "  ld.shared.u64 %cpu, [%sregs + 264]; ld.shared.u64 %ram, [%sregs + 360];\n"
                           << "  ld.global.u32 %w0, [%cpu + " << offsetof(CpuState, lr_size) << "];\n"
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
                        const char* t32 = (f5 == 0x00 || f5 == 0x18 || f5 == 0x1C) ? "u32" :
                                          (f5 == 0x10 || f5 == 0x14) ? "s32" : "b32";
                        const char* t64 = (f5 == 0x00 || f5 == 0x18 || f5 == 0x1C) ? "u64" :
                                          (f5 == 0x10 || f5 == 0x14) ? "s64" : "b64";
                        ss << "  membar.gl;\n";
                        if (sz == 4) {
                            ss << "  cvt.u32.u64 %w0, " << rname(rs2) << "; atom.global." << aop << "." << t32 << " %w1, [%gptr], %w0;\n";
                            if (rd) ss << "  cvt.s64.s32 " << rname(rd) << ", %w1;\n";
                        } else {
                            ss << "  atom.global." << aop << "." << t64 << " %t0, [%gptr], " << rname(rs2) << ";\n";
                            if (rd) ss << "  mov.u64 " << rname(rd) << ", %t0;\n";
                        }
                        ss << "  membar.gl;\n";
                    }
                    if (rd) nw.kill(rd, (f5 == 0x03) ? apex::narrow::NK_BOTH32 : (sz == 4 ? apex::narrow::NK_SEXT32 : apex::narrow::NK_FULL64));
                    break;
                }
                case 0x13: // [P2-B + P2-D]
                    if (rd) { stlf_kill_gpr(rd); nw.emit_op_imm(ss, insn, rd, f3, rs1, rv_imm_i(insn)); }
                    break;
                case 0x1B: // [P2-B + P2-D]
                    if (rd) { stlf_kill_gpr(rd); nw.emit_op_imm32(ss, rd, f3, rs1, rs2, f7, (int32_t)rv_imm_i(insn)); }
                    break;
                case 0x33: // [P2-B + P2-D]
                    if (rd) {
                        stlf_kill_gpr(rd);
                        if (f7 == 0x01 && f3 >= 4) {
                            // Pure-leaf shard-local shared 64-bit DIV/REM subroutine (ZERO `CAL` ABI penalty!)
                            nw.materialize(ss, rs1);
                            nw.materialize(ss, rs2);
                            uint32_t did = next_divret++;
                            ss << "  mov.u64 %t6, " << rname(rs1) << "; mov.u64 %t7, " << rname(rs2)
                               << "; mov.u32 %w6, " << (f3 - 4u) << "; mov.u32 %w7, " << did
                               << "; bra L_sh_div64;\n"
                               << "L_divret_" << did << ":\n"
                               << "  mov.u64 " << rname(rd) << ", %t7;\n";
                            nw.kill(rd);
                        } else {
                            nw.emit_op_rr(ss, rd, f3, rs1, rs2, f7);
                        }
                    }
                    break;
                case 0x3B: // [P2-B + P2-D]
                    if (rd) { stlf_kill_gpr(rd); nw.emit_op_rr32(ss, rd, f3, rs1, rs2, f7); }
                    break;
                case 0x03: { // [P2-B + P2-D]
                    int64_t imm = rv_imm_i(insn);
                    // 1) Intra-Block RVWMO Store-to-Load Forwarding (SD->LD, SW->LW/LWU)
                    if (rd && (f3 == 3 || f3 == 2 || f3 == 6)) {
                        uint32_t lsz = (f3 == 3) ? 8u : 4u;
                        int hk = stlf_find(rs1, imm, lsz, false);
                        if (hk >= 0) {
                            uint32_t src_r = stlf[hk].val_reg;
                            nw.materialize(ss, src_r);
                            stlf_kill_gpr(rd);
                            if (f3 == 3) {
                                if (rd != src_r) ss << "  mov.u64 " << rname(rd) << ", " << rname(src_r) << ";\n";
                                nw.kill(rd);
                            } else if (f3 == 2) {
                                ss << "  cvt.u32.u64 %w0, " << rname(src_r) << "; cvt.s64.s32 " << rname(rd) << ", %w0;\n";
                                nw.kill(rd, apex::narrow::NK_SEXT32);
                            } else {
                                ss << "  cvt.u32.u64 %w0, " << rname(src_r) << "; cvt.u64.u32 " << rname(rd) << ", %w0;\n";
                                nw.kill(rd, apex::narrow::NK_ZEXT32);
                            }
                            break;
                        }
                    }
                    // 2) Same-Base Runtime-Alignment-Guarded `v2.u64` Vector Load Coalescing (LD+LD, asc & desc!)
                    if (cfg.use_coalesce && !bb.is_spin_wait && !bb.has_back_loop &&
                        f3 == 3 && rd != 0 && rd != rs1 && i + 1 < bb.insns.size() &&
                        i2g[i] >= 0 && i2g[i + 1] == i2g[i]) {
                        uint32_t nins = bb.insns[i + 1].insn;
                        uint32_t nop = nins & 0x7Fu, nrd = (nins >> 7) & 31u, nf3 = (nins >> 12) & 7u, nrs1 = (nins >> 15) & 31u;
                        if (nop == 0x03 && nf3 == 3 && nrd != 0 && nrd != rd && nrs1 == rs1) {
                            int64_t nimm = rv_imm_i(nins);
                            if ((nimm == imm + 8 || imm == nimm + 8) && stlf_find(nrs1, nimm, 8u, false) < 0) {
                                int64_t base_imm = std::min(imm, nimm);
                                uint32_t r_lo = (imm < nimm) ? rd : nrd;
                                uint32_t r_hi = (imm < nimm) ? nrd : rd;
                                std::string addr_lo;
                                const char* breg = nullptr; int64_t doff = 0;
                                ensure_mem_ptr_info(i, off, base_imm, addr_lo, breg, doff);
                                std::string addr_hi = std::string("[") + breg + " + " + std::to_string(doff + 8) + "]";
                                ss << "  cvt.u32.u64 %w0, " << breg << ";";
                                if (doff != 0) ss << " add.u32 %w0, %w0, " << (uint32_t)doff << ";";
                                ss << " and.b32 %w0, %w0, 15; setp.eq.u32 %p0, %w0, 0;\n"
                                   << "  @%p0 ld.global.v2.u64 {" << rname(r_lo) << ", " << rname(r_hi) << "}, " << addr_lo << ";\n"
                                   << "  @!%p0 ld.global.u64 " << rname(r_lo) << ", " << addr_lo << ";\n"
                                   << "  @!%p0 ld.global.u64 " << rname(r_hi) << ", " << addr_hi << ";\n";
                                stlf_kill_gpr(rd); stlf_kill_gpr(nrd);
                                nw.kill(rd); nw.kill(nrd);
                                ++i;
                                break;
                            }
                        }
                    }
                    std::string addr;
                    ensure_mem_ptr(i, off, imm, addr);
                    const char* lm = bb.is_spin_wait ? "ld.volatile.global." : "ld.global.";
                    if (rd) stlf_kill_gpr(rd);
                    nw.emit_load(ss, lm, f3, rd, addr);
                    if (rd && bb_pf.after_insn_idx == (int)i) {
                        nw.materialize(ss, rd);
                        if (bb_pf.base_reg) nw.materialize(ss, bb_pf.base_reg);
                        apex::warp_dtlb::emit_bb_runahead_prefetch_ptx(ss, bb_pf, cfg.smp_coherent, use_l0_r);
                    }
                    break;
                }
                case 0x23: { // [P2-B + P2-D]
                    int64_t imm = rv_imm_s(insn);
                    // Same-Base Runtime-Alignment-Guarded `v2.u64` Vector Store Coalescing (SD+SD, asc & desc!)
                    if (cfg.use_coalesce && !bb.is_spin_wait && !bb.has_back_loop &&
                        f3 == 3 && i + 1 < bb.insns.size() &&
                        i2g[i] >= 0 && i2g[i + 1] == i2g[i]) {
                        uint32_t nins = bb.insns[i + 1].insn;
                        uint32_t nop = nins & 0x7Fu, nf3 = (nins >> 12) & 7u, nrs1 = (nins >> 15) & 31u, nrs2 = (nins >> 20) & 31u;
                        if (nop == 0x23 && nf3 == 3 && nrs1 == rs1) {
                            int64_t nimm = rv_imm_s(nins);
                            if (nimm == imm + 8 || imm == nimm + 8) {
                                int64_t base_imm = std::min(imm, nimm);
                                uint32_t r_lo = (imm < nimm) ? rs2 : nrs2;
                                uint32_t r_hi = (imm < nimm) ? nrs2 : rs2;
                                std::string addr_lo;
                                const char* breg = nullptr; int64_t doff = 0;
                                ensure_mem_ptr_info(i, off, base_imm, addr_lo, breg, doff);
                                nw.materialize(ss, rs2);
                                nw.materialize(ss, nrs2);
                                std::string addr_hi = std::string("[") + breg + " + " + std::to_string(doff + 8) + "]";
                                ss << "  cvt.u32.u64 %w0, " << breg << ";";
                                if (doff != 0) ss << " add.u32 %w0, %w0, " << (uint32_t)doff << ";";
                                ss << " and.b32 %w0, %w0, 15; setp.eq.u32 %p0, %w0, 0;\n"
                                   << "  @%p0 st.global.v2.u64 " << addr_lo << ", {" << rname(r_lo) << ", " << rname(r_hi) << "};\n"
                                   << "  @!%p0 st.global.u64 " << addr_lo << ", " << rname(r_lo) << ";\n"
                                   << "  @!%p0 st.global.u64 " << addr_hi << ", " << rname(r_hi) << ";\n";
                                stlf_record(rs1, imm, 8u, rs2, false);
                                stlf_record(nrs1, nimm, 8u, nrs2, false);
                                ++i;
                                break;
                            }
                        }
                    }
                    std::string addr;
                    ensure_mem_ptr(i, off, imm, addr);
                    if (cfg.use_stlf && !bb.has_back_loop && !bb.is_spin_wait && (f3 == 2 || f3 == 3)) {
                        nw.materialize(ss, rs2);
                    }
                    nw.emit_store(ss, f3, rs2, addr);
                    if (f3 == 2)      stlf_record(rs1, imm, 4u, rs2, false);
                    else if (f3 == 3) stlf_record(rs1, imm, 8u, rs2, false);
                    else              stlf_clear();
                    break;
                }
                case 0x07: { // FLW / FLD + RVV Vector Loads
                    if (f3 != 2u && f3 != 3u) {
                        stlf_clear(); nw.flush_all(ss);
                        rvv::RvvJitDesc vd;
                        rvv::classify_rvv_jit(insn, vd);
                        if (vd.needs_warp && sh_rvv_warp_emitted < sh_rvv_warp_cnt) {
                            uint32_t k = sh_rvv_warp_emitted++;
                            uint32_t rljt = (uint32_t)sh.local_jt_bids.size() + (uint32_t)sh_wt_memops.size() + k;
                            uint32_t rpacked = (sid << MACRO_SLOT_SHIFT) | (rljt + 1u);
                            ss << "  ld.shared.v2.u64 {%vm, %cpu}, [%sregs + 256]; ld.shared.u64 %sst, [%sregs + 344]; ld.shared.u64 %ram, [%sregs + 360];\n";
                            rvv::emit_rvv_insn_ptx(ss, cold_ss, vd, sh_rvv_uid++, off, (uint32_t)i, true,
                                                   0, rpacked, "L_rvv_ret_" + std::to_string(k),
                                                   next_swret, "L_swk_pre", "L_swret_", "L_sh_bail");
                            ss << "  st.shared.u64 [%sregs + 344], %sst;\n";
                        } else {
                            if (off > 0) ss << "  add.u64 %pc, %pc, " << off << ";\n";
                            if (i > 0)   ss << "  add.u32 %w_insns, %w_insns, " << i << ";\n";
                            ss << "  bra L_sh_bail;\n";
                        }
                        break;
                    }
                    int64_t imm = rv_imm_i(insn);
                    if (fp32_native && f3 == 2) {
                        int hk = stlf_find(rs1, imm, 4u, true);
                        if (hk >= 0) {
                            uint32_t src_f = stlf[hk].val_reg;
                            stlf_kill_fpr(rd);
                            if (rd != src_f) ss << "  mov.f32 " << fname(rd) << ", " << fname(src_f) << ";\n";
                            ss << "  mov.u32 %fp_dirty, 1;\n";
                            break;
                        }
                    }
                    // Same-Base Runtime-Alignment-Guarded `v2.f32` (fp32_native FLW+FLW) & `v2.u64` (FLD+FLD)!
                    if (cfg.use_coalesce && !bb.is_spin_wait && !bb.has_back_loop &&
                        i + 1 < bb.insns.size() && i2g[i] >= 0 && i2g[i + 1] == i2g[i]) {
                        uint32_t nins = bb.insns[i + 1].insn;
                        uint32_t nop = nins & 0x7Fu, nrd = (nins >> 7) & 31u, nf3 = (nins >> 12) & 7u, nrs1 = (nins >> 15) & 31u;
                        if (nop == 0x07 && nf3 == f3 && nrd != rd && nrs1 == rs1) {
                            int64_t nimm = rv_imm_i(nins);
                            if (fp32_native && f3 == 2 && (nimm == imm + 4 || imm == nimm + 4) &&
                                stlf_find(nrs1, nimm, 4u, true) < 0) {
                                int64_t base_imm = std::min(imm, nimm);
                                uint32_t f_lo = (imm < nimm) ? rd : nrd;
                                uint32_t f_hi = (imm < nimm) ? nrd : rd;
                                std::string addr_lo;
                                const char* breg = nullptr; int64_t doff = 0;
                                ensure_mem_ptr_info(i, off, base_imm, addr_lo, breg, doff);
                                std::string addr_hi = std::string("[") + breg + " + " + std::to_string(doff + 4) + "]";
                                ss << "  cvt.u32.u64 %w0, " << breg << ";";
                                if (doff != 0) ss << " add.u32 %w0, %w0, " << (uint32_t)doff << ";";
                                ss << " and.b32 %w0, %w0, 7; setp.eq.u32 %p0, %w0, 0;\n"
                                   << "  @%p0 ld.global.v2.f32 {" << fname(f_lo) << ", " << fname(f_hi) << "}, " << addr_lo << ";\n"
                                   << "  @!%p0 ld.global.f32 " << fname(f_lo) << ", " << addr_lo << ";\n"
                                   << "  @!%p0 ld.global.f32 " << fname(f_hi) << ", " << addr_hi << ";\n"
                                   << "  mov.u32 %fp_dirty, 1;\n";
                                stlf_kill_fpr(rd); stlf_kill_fpr(nrd);
                                ++i;
                                break;
                            } else if (!fp32_native && f3 == 3 && (nimm == imm + 8 || imm == nimm + 8)) {
                                int64_t base_imm = std::min(imm, nimm);
                                uint32_t f_lo = (imm < nimm) ? rd : nrd;
                                uint32_t f_hi = (imm < nimm) ? nrd : rd;
                                std::string addr_lo;
                                const char* breg = nullptr; int64_t doff = 0;
                                ensure_mem_ptr_info(i, off, base_imm, addr_lo, breg, doff);
                                std::string addr_hi = std::string("[") + breg + " + " + std::to_string(doff + 8) + "]";
                                ss << "  cvt.u32.u64 %w0, " << breg << ";";
                                if (doff != 0) ss << " add.u32 %w0, %w0, " << (uint32_t)doff << ";";
                                ss << " and.b32 %w0, %w0, 15; setp.eq.u32 %p0, %w0, 0;\n"
                                   << "  @%p0 ld.global.v2.u64 {" << fname(f_lo) << ", " << fname(f_hi) << "}, " << addr_lo << ";\n"
                                   << "  @!%p0 ld.global.u64 " << fname(f_lo) << ", " << addr_lo << ";\n"
                                   << "  @!%p0 ld.global.u64 " << fname(f_hi) << ", " << addr_hi << ";\n"
                                   << "  mov.u32 %fp_dirty, 1;\n";
                                stlf_kill_fpr(rd); stlf_kill_fpr(nrd);
                                ++i;
                                break;
                            }
                        }
                    }
                    std::string addr;
                    ensure_mem_ptr(i, off, imm, addr);
                    stlf_kill_fpr(rd);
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
                    if (f3 != 2u && f3 != 3u) {
                        stlf_clear(); nw.flush_all(ss);
                        rvv::RvvJitDesc vd;
                        rvv::classify_rvv_jit(insn, vd);
                        if (vd.needs_warp && sh_rvv_warp_emitted < sh_rvv_warp_cnt) {
                            uint32_t k = sh_rvv_warp_emitted++;
                            uint32_t rljt = (uint32_t)sh.local_jt_bids.size() + (uint32_t)sh_wt_memops.size() + k;
                            uint32_t rpacked = (sid << MACRO_SLOT_SHIFT) | (rljt + 1u);
                            ss << "  ld.shared.v2.u64 {%vm, %cpu}, [%sregs + 256]; ld.shared.u64 %sst, [%sregs + 344]; ld.shared.u64 %ram, [%sregs + 360];\n";
                            rvv::emit_rvv_insn_ptx(ss, cold_ss, vd, sh_rvv_uid++, off, (uint32_t)i, true,
                                                   0, rpacked, "L_rvv_ret_" + std::to_string(k),
                                                   next_swret, "L_swk_pre", "L_swret_", "L_sh_bail");
                        } else {
                            if (off > 0) ss << "  add.u64 %pc, %pc, " << off << ";\n";
                            if (i > 0)   ss << "  add.u32 %w_insns, %w_insns, " << i << ";\n";
                            ss << "  bra L_sh_bail;\n";
                        }
                        break;
                    }
                    int64_t imm = rv_imm_s(insn);
                    if (cfg.use_coalesce && !bb.is_spin_wait && !bb.has_back_loop &&
                        i + 1 < bb.insns.size() && i2g[i] >= 0 && i2g[i + 1] == i2g[i]) {
                        uint32_t nins = bb.insns[i + 1].insn;
                        uint32_t nop = nins & 0x7Fu, nf3 = (nins >> 12) & 7u, nrs1 = (nins >> 15) & 31u, nrs2 = (nins >> 20) & 31u;
                        if (nop == 0x27 && nf3 == f3 && nrs1 == rs1) {
                            int64_t nimm = rv_imm_s(nins);
                            if (fp32_native && f3 == 2 && (nimm == imm + 4 || imm == nimm + 4)) {
                                int64_t base_imm = std::min(imm, nimm);
                                uint32_t f_lo = (imm < nimm) ? rs2 : nrs2;
                                uint32_t f_hi = (imm < nimm) ? nrs2 : rs2;
                                std::string addr_lo;
                                const char* breg = nullptr; int64_t doff = 0;
                                ensure_mem_ptr_info(i, off, base_imm, addr_lo, breg, doff);
                                std::string addr_hi = std::string("[") + breg + " + " + std::to_string(doff + 4) + "]";
                                ss << "  cvt.u32.u64 %w0, " << breg << ";";
                                if (doff != 0) ss << " add.u32 %w0, %w0, " << (uint32_t)doff << ";";
                                ss << " and.b32 %w0, %w0, 7; setp.eq.u32 %p0, %w0, 0;\n"
                                   << "  @%p0 st.global.v2.f32 " << addr_lo << ", {" << fname(f_lo) << ", " << fname(f_hi) << "};\n"
                                   << "  @!%p0 st.global.f32 " << addr_lo << ", " << fname(f_lo) << ";\n"
                                   << "  @!%p0 st.global.f32 " << addr_hi << ", " << fname(f_hi) << ";\n";
                                stlf_record(rs1, imm, 4u, rs2, true);
                                stlf_record(nrs1, nimm, 4u, nrs2, true);
                                ++i;
                                break;
                            } else if (!fp32_native && f3 == 3 && (nimm == imm + 8 || imm == nimm + 8)) {
                                int64_t base_imm = std::min(imm, nimm);
                                uint32_t f_lo = (imm < nimm) ? rs2 : nrs2;
                                uint32_t f_hi = (imm < nimm) ? nrs2 : rs2;
                                std::string addr_lo;
                                const char* breg = nullptr; int64_t doff = 0;
                                ensure_mem_ptr_info(i, off, base_imm, addr_lo, breg, doff);
                                std::string addr_hi = std::string("[") + breg + " + " + std::to_string(doff + 8) + "]";
                                ss << "  cvt.u32.u64 %w0, " << breg << ";";
                                if (doff != 0) ss << " add.u32 %w0, %w0, " << (uint32_t)doff << ";";
                                ss << " and.b32 %w0, %w0, 15; setp.eq.u32 %p0, %w0, 0;\n"
                                   << "  @%p0 st.global.v2.u64 " << addr_lo << ", {" << fname(f_lo) << ", " << fname(f_hi) << "};\n"
                                   << "  @!%p0 st.global.u64 " << addr_lo << ", " << fname(f_lo) << ";\n"
                                   << "  @!%p0 st.global.u64 " << addr_hi << ", " << fname(f_hi) << ";\n";
                                stlf_clear();
                                ++i;
                                break;
                            }
                        }
                    }
                    std::string addr;
                    ensure_mem_ptr(i, off, imm, addr);
                    if (fp32_native) {
                        if (f3 == 2) { ss << "  st.global.f32 " << addr << ", " << fname(rs2) << ";\n"; stlf_record(rs1, imm, 4u, rs2, true); }
                        else         { ss << "  mov.b32 %w0, " << fname(rs2) << "; cvt.u64.u32 %t0, %w0; or.b64 %t0, %t0, 18446744069414584320; st.global.u64 " << addr << ", %t0;\n"; stlf_clear(); }
                    } else {
                        if (f3 == 2) ss << "  st.global.u32 " << addr << ", " << fname(rs2) << ";\n";
                        else         ss << "  st.global.u64 " << addr << ", " << fname(rs2) << ";\n";
                        stlf_clear();
                    }
                    break;
                }
                case 0x43: case 0x47: case 0x4B: case 0x4F: {
                    stlf_kill_fpr(rd);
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
                    if (f7 == 0x50 || f7 == 0x51 || f7 == 0x60 || f7 == 0x61 || f7 == 0x70 || f7 == 0x71)
                        stlf_kill_gpr(rd);
                    else
                        stlf_kill_fpr(rd);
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
                                const char* cmp = (f3 == 2) ? "eq" : ((f3 == 1) ? "lt" : "le");
                                int d_sl = nw.alloc_slot(ss, rd);
                                ss << "  setp." << cmp << ".f32 %p0, " << fname(rs1) << ", " << fname(rs2) << "; selp.u32 " << apex::narrow::BlockNarrowTracker::nw_name(d_sl) << ", 1, 0, %p0;\n";
                                nw.commit_slot(rd, d_sl, apex::narrow::NK_BOTH32);
                            }
                        } else if (f7 == 0x60) {
                            if (rd) {
                                ss << "  testp.notanumber.f32 %p0, " << fname(rs1) << ";\n";
                                if (rs2 == 0)      { int d_sl = nw.alloc_slot(ss, rd); ss << "  cvt." << irm << ".s32.f32 %w1, " << fname(rs1) << "; selp.u32 " << apex::narrow::BlockNarrowTracker::nw_name(d_sl) << ", 2147483647, %w1, %p0;\n"; nw.commit_slot(rd, d_sl, apex::narrow::NK_SEXT32); }
                                else if (rs2 == 1) { int d_sl = nw.alloc_slot(ss, rd); ss << "  cvt." << irm << ".u32.f32 %w1, " << fname(rs1) << "; selp.u32 " << apex::narrow::BlockNarrowTracker::nw_name(d_sl) << ", 4294967295, %w1, %p0;\n"; nw.commit_slot(rd, d_sl, apex::narrow::NK_SEXT32); }
                                else if (rs2 == 2) { ss << "  cvt." << irm << ".s64.f32 %t0, " << fname(rs1) << "; selp.u64 " << rname(rd) << ", 9223372036854775807, %t0, %p0;\n"; nw.kill(rd); }
                                else               { ss << "  cvt." << irm << ".u64.f32 %t0, " << fname(rs1) << "; selp.u64 " << rname(rd) << ", 18446744073709551615, %t0, %p0;\n"; nw.kill(rd); }
                            }
                        } else if (f7 == 0x68) {
                            if (rs2 == 0)      { std::string s1 = nw.get_src32_reg(ss, rs1, "%w0"); ss << "  cvt." << rm << ".f32.s32 " << fname(rd) << ", " << s1 << ";\n"; }
                            else if (rs2 == 1) { std::string s1 = nw.get_src32_reg(ss, rs1, "%w0"); ss << "  cvt." << rm << ".f32.u32 " << fname(rd) << ", " << s1 << ";\n"; }
                            else if (rs2 == 2) { nw.materialize(ss, rs1); ss << "  cvt." << rm << ".f32.s64 " << fname(rd) << ", " << rname(rs1) << ";\n"; }
                            else               { nw.materialize(ss, rs1); ss << "  cvt." << rm << ".f32.u64 " << fname(rd) << ", " << rname(rs1) << ";\n"; }
                        } else if (f7 == 0x70) {
                            if (rd) { int d_sl = nw.alloc_slot(ss, rd); ss << "  mov.b32 " << apex::narrow::BlockNarrowTracker::nw_name(d_sl) << ", " << fname(rs1) << ";\n"; nw.commit_slot(rd, d_sl, apex::narrow::NK_SEXT32); }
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
                                ss << "  cvt.u32.u64 %w0, " << fname(rs1) << "; mov.b32 %fs0, %w0; cvt.u32.u64 %w1, " << fname(rs2) << "; mov.b32 %fs1, %w1;\n";
                                const char* cmp = (f3 == 2) ? "eq" : ((f3 == 1) ? "lt" : "le");
                                int d_sl = nw.alloc_slot(ss, rd);
                                ss << "  setp." << cmp << ".f32 %p0, %fs0, %fs1; selp.u32 " << apex::narrow::BlockNarrowTracker::nw_name(d_sl) << ", 1, 0, %p0;\n";
                                nw.commit_slot(rd, d_sl, apex::narrow::NK_BOTH32);
                            }
                        } else if (f7 == 0x51) {
                            if (rd) {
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
                                ss << "  cvt.u32.u64 %w0, " << fname(rs1) << "; mov.b32 %fs0, %w0; testp.notanumber.f32 %p0, %fs0;\n";
                                if (rs2 == 0)      { int d_sl = nw.alloc_slot(ss, rd); ss << "  cvt." << irm << ".s32.f32 %w1, %fs0; selp.u32 " << apex::narrow::BlockNarrowTracker::nw_name(d_sl) << ", 2147483647, %w1, %p0;\n"; nw.commit_slot(rd, d_sl, apex::narrow::NK_SEXT32); }
                                else if (rs2 == 1) { int d_sl = nw.alloc_slot(ss, rd); ss << "  cvt." << irm << ".u32.f32 %w1, %fs0; selp.u32 " << apex::narrow::BlockNarrowTracker::nw_name(d_sl) << ", 4294967295, %w1, %p0;\n"; nw.commit_slot(rd, d_sl, apex::narrow::NK_SEXT32); }
                                else if (rs2 == 2) { ss << "  cvt." << irm << ".s64.f32 %t0, %fs0; selp.u64 " << rname(rd) << ", 9223372036854775807, %t0, %p0;\n"; nw.kill(rd); }
                                else               { ss << "  cvt." << irm << ".u64.f32 %t0, %fs0; selp.u64 " << rname(rd) << ", 18446744073709551615, %t0, %p0;\n"; nw.kill(rd); }
                            }
                        } else if (f7 == 0x61) {
                            if (rd) {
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
                            if (rd) { int d_sl = nw.alloc_slot(ss, rd); ss << "  cvt.u32.u64 " << apex::narrow::BlockNarrowTracker::nw_name(d_sl) << ", " << fname(rs1) << ";\n"; nw.commit_slot(rd, d_sl, apex::narrow::NK_SEXT32); }
                        } else if (f7 == 0x71) {
                            if (rd) { ss << "  mov.u64 " << rname(rd) << ", " << fname(rs1) << ";\n"; nw.kill(rd); }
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
                case 0x57: { // RVV 1.0 OP-V in Macro-Shard
                    stlf_clear(); nw.flush_all(ss);
                    rvv::RvvJitDesc vd;
                    rvv::classify_rvv_jit(insn, vd);
                    if (!vd.needs_warp) {
                        uint32_t ruid = sh_rvv_uid++;
                        ss << "  ld.shared.v2.u64 {%vm, %cpu}, [%sregs + 256]; ld.shared.u64 %sst, [%sregs + 344];\n";
                        rvv::emit_rvv_insn_ptx(ss, cold_ss, vd, ruid, off, (uint32_t)i, true,
                                               0, 0, "L_rvv_in_" + std::to_string(ruid),
                                               next_swret, "L_swk_pre", "L_swret_", "L_sh_bail");
                        ss << "  st.shared.u64 [%sregs + 344], %sst;\n";
                        if (vd.vd != 0u && (vd.kind == rvv::RvvJitKind::VSETVLI || vd.kind == rvv::RvvJitKind::VSETIVLI || vd.kind == rvv::RvvJitKind::VMV_X_S)) {
                            nw.kill(vd.vd);
                        }
                    } else if (sh_rvv_warp_emitted < sh_rvv_warp_cnt) {
                        uint32_t k = sh_rvv_warp_emitted++;
                        uint32_t rljt = (uint32_t)sh.local_jt_bids.size() + (uint32_t)sh_wt_memops.size() + k;
                        uint32_t rpacked = (sid << MACRO_SLOT_SHIFT) | (rljt + 1u);
                        ss << "  ld.shared.v2.u64 {%vm, %cpu}, [%sregs + 256]; ld.shared.u64 %sst, [%sregs + 344]; ld.shared.u64 %ram, [%sregs + 360];\n";
                        rvv::emit_rvv_insn_ptx(ss, cold_ss, vd, sh_rvv_uid++, off, (uint32_t)i, true,
                                               0, rpacked, "L_rvv_ret_" + std::to_string(k),
                                               next_swret, "L_swk_pre", "L_swret_", "L_sh_bail");
                        ss << "  st.shared.u64 [%sregs + 344], %sst;\n";
                    } else {
                        if (off > 0) ss << "  add.u64 %pc, %pc, " << off << ";\n";
                        if (i > 0)   ss << "  add.u32 %w_insns, %w_insns, " << i << ";\n";
                        ss << "  bra L_sh_bail;\n";
                    }
                    break;
                }
                case 0x73: { // SYSTEM: rdtime/rdcycle/rdinstret, Fast S-CSRs, SFENCE.VMA, U-mode ECALL, SRET! [P2-B + P2-D]
                    stlf_clear();
                    nw.flush_all(ss);
                    ss << "  ld.shared.v2.u64 {%vm, %cpu}, [%sregs + 256];\n"
                       << "  ld.shared.u64 %sst, [%sregs + 344];\n"
                       << "  ld.shared.u64 %t0, [%sregs + 312]; shr.u64 %t0, %t0, 40; cvt.u32.u64 %priv, %t0; and.b32 %priv, %priv, 255;\n";
                    if (insn == 0x00000073u) { // U-mode ECALL -> S-mode trap in-shard (0 kernel exit!)
                        std::string lbail = lbl("ecb", (uint32_t)i);
                        ss << "  setp.ne.u32 %p0, %priv, 0; @%p0 bra " << lbail << ";\n"
                           << "  ld.global.u32 %w0, [%vm + " << offsetof(VmState, linux_sbi_mode) << "];\n"
                           << "  setp.eq.u32 %p0, %w0, 0; @%p0 bra " << lbail << ";\n"
                           << "  ld.global.u64 %t0, [%cpu + " << offsetof(CpuState, traps) << "]; add.u64 %t0, %t0, 1; st.global.u64 [%cpu + " << offsetof(CpuState, traps) << "], %t0;\n"
                           << "  st.global.u32 [%cpu + " << offsetof(CpuState, lr_size) << "], 0;\n"
                           << "  add.u64 %t1, %pc, " << off << "; st.global.u64 [%cpu + " << offsetof(CpuState, sepc) << "], %t1;\n"
                           << "  st.global.u64 [%cpu + " << offsetof(CpuState, scause) << "], 8;\n"
                           << "  st.global.u64 [%cpu + " << offsetof(CpuState, stval) << "], 0;\n"
                           << "  and.b64 %t1, %sst, " << MSTATUS_SIE << "; shl.b64 %t1, %t1, 4;\n"
                           << "  and.b64 %sst, %sst, " << ~(MSTATUS_SIE | MSTATUS_SPIE | MSTATUS_SPP) << "; or.b64 %sst, %sst, %t1;\n"
                           << "  st.global.u64 [%cpu + " << offsetof(CpuState, sstatus) << "], %sst;\n"
                           << "  st.shared.u64 [%sregs + 344], %sst;\n"
                           << "  mov.u32 %priv, 1; st.global.u32 [%cpu + " << offsetof(CpuState, priv) << "], 1;\n"
                           << "  and.b64 %tlb_ctx, %tlb_ctx, " << ~(3ULL << 2) << "; or.b64 %tlb_ctx, %tlb_ctx, 4;\n"
                           << "  st.shared.u64 [%sregs + 304], %tlb_ctx;\n"
                           << "  ld.shared.u64 %t1, [%sregs + 312]; and.b64 %t1, %t1, 18446463698244468735; or.b64 %t1, %t1, 1099511627776; st.shared.u64 [%sregs + 312], %t1;\n"
                           << "  mov.u64 %sp_vpg, 18446744073709551615; mov.u32 %sp_dirty, 1;\n";
                        emit_spred_inval_ptx(ss, lbl("ecp", (uint32_t)i), false, false, true);
                        ss << "  ld.global.u64 %t2, [%cpu + " << offsetof(CpuState, stvec) << "]; and.b64 %pc, %t2, 18446744073709551612;\n"
                           << "  add.u32 %w_insns, %w_insns, " << (i + 1) << "; mov.u32 %next_slot, 0; bra L_sh_ret;\n";
                        cold_ss << lbail << ":\n"
                                << "  add.u64 %pc, %pc, " << off << "; add.u32 %w_insns, %w_insns, " << i << "; bra L_sh_bail;\n";
                        emitted_term = true;
                    } else if (insn == 0x10200073u) { // SRET in-shard (0 kernel exit!)
                        std::string lbail = lbl("srb", (uint32_t)i);
                        ss << "  setp.ne.u32 %p0, %priv, 1; @%p0 bra " << lbail << ";\n"
                           << "  and.b64 %t1, %sst, " << (1ULL << 22) << "; setp.ne.u64 %p0, %t1, 0; @%p0 bra " << lbail << ";\n"
                           << "  shr.u64 %t1, %sst, 8; and.b64 %t1, %t1, 1; cvt.u32.u64 %priv, %t1;\n"
                           << "  st.global.u32 [%cpu + " << offsetof(CpuState, priv) << "], %priv;\n"
                           << "  st.global.u32 [%cpu + " << offsetof(CpuState, lr_size) << "], 0;\n"
                           << "  and.b64 %t2, %sst, " << MSTATUS_SPIE << "; shr.u64 %t2, %t2, 4;\n"
                           << "  and.b64 %sst, %sst, " << ~(MSTATUS_SIE | MSTATUS_SPIE | MSTATUS_SPP) << ";\n"
                           << "  or.b64 %sst, %sst, %t2; or.b64 %sst, %sst, " << MSTATUS_SPIE << ";\n"
                           << "  st.global.u64 [%cpu + " << offsetof(CpuState, sstatus) << "], %sst;\n"
                           << "  st.shared.u64 [%sregs + 344], %sst;\n"
                           << "  shl.b64 %t2, %t1, 2; and.b64 %tlb_ctx, %tlb_ctx, " << ~(3ULL << 2) << "; or.b64 %tlb_ctx, %tlb_ctx, %t2;\n"
                           << "  st.shared.u64 [%sregs + 304], %tlb_ctx;\n"
                           << "  shl.b64 %t2, %t1, 40; ld.shared.u64 %t3, [%sregs + 312]; and.b64 %t3, %t3, 18446463698244468735; or.b64 %t3, %t3, %t2; st.shared.u64 [%sregs + 312], %t3;\n"
                           << "  mov.u64 %sp_vpg, 18446744073709551615; mov.u32 %sp_dirty, 1;\n";
                        emit_spred_inval_ptx(ss, lbl("srp", (uint32_t)i), false, false, true);
                        ss << "  ld.global.u64 %pc, [%cpu + " << offsetof(CpuState, sepc) << "];\n"
                           << "  add.u32 %w_insns, %w_insns, " << (i + 1) << "; mov.u32 %next_slot, 0; bra L_sh_ret;\n";
                        cold_ss << lbail << ":\n"
                                << "  add.u64 %pc, %pc, " << off << "; add.u32 %w_insns, %w_insns, " << i << "; bra L_sh_bail;\n";
                        emitted_term = true;
                    } else if (is_sfence_vma(insn)) { // SFENCE.VMA in-shard: clear SMEM TLB!
                        std::string lbail = lbl("sfb", (uint32_t)i);
                        std::string lclr  = lbl("sfc", (uint32_t)i);
                        ss << "  setp.eq.u32 %p0, %priv, 0; @%p0 bra " << lbail << ";\n"
                           << "  atom.global.add.u32 %w0, [%vm + " << offsetof(VmState, tlb_epoch) << "], 1; add.u32 %w0, %w0, 1;\n";
                        emit_l2_tlb_inval_ptx(ss, lbl("sfinv", (uint32_t)i));
                        ss << "  ld.shared.u64 %t1, [%sregs + 328]; and.b64 %t1, %t1, 4294967295; cvt.u64.u32 %t2, %w0; shl.b64 %t2, %t2, 32; or.b64 %t1, %t1, %t2; st.shared.u64 [%sregs + 328], %t1;\n"
                           << "  mov.u64 %sp_vpg, 18446744073709551615; mov.u32 %sp_dirty, 1;\n";
                        emit_spred_inval_ptx(ss, lbl("sfp", (uint32_t)i), false, false, true);
                        ss << "  mov.u64 %t0, 2048; add.u32 %w0, %tlb_mask, 1; shl.b32 %w0, %w0, 4; mov.u32 %w1, 0;\n"
                           << lclr << ":\n"
                           << "  add.u32 %soff, %tlb_sbase, %w1; st.shared.v2.u64 [%soff], {%t0, %rz};\n"
                           << "  add.u32 %w1, %w1, 16; setp.lt.u32 %p0, %w1, %w0; @%p0 bra " << lclr << ";\n"
                           << "  add.u64 %pc, %pc, " << (uint64_t)(off + ilen) << ";\n"
                           << "  add.u32 %w_insns, %w_insns, " << (i + 1) << "; mov.u32 %next_slot, 0; bra L_sh_ret;\n";
                        cold_ss << lbail << ":\n"
                                << "  add.u64 %pc, %pc, " << off << "; add.u32 %w_insns, %w_insns, " << i << "; bra L_sh_bail;\n";
                        emitted_term = true;
                    } else {
                        uint32_t csr = (insn >> 20) & 0xFFFu;
                        bool is_imm   = (f3 >= 5);
                        uint32_t op2  = f3 & 3u;
                        bool do_write = (op2 == 1) || (rs1 != 0);
                        if (csr == 0x180) {
                            // SATP write: bail cleanly so Dispatcher refreshes bare_u32 / satp_root!
                            ss << "  add.u64 %pc, %pc, " << off << "; add.u32 %w_insns, %w_insns, " << i << "; bra L_sh_bail;\n";
                            emitted_term = true;
                        } else if (csr == 0xC00 || csr == 0xC01 || csr == 0xC02) {
                            std::string lbail = lbl("cntb", (uint32_t)i);
                            std::string lok   = lbl("cntok", (uint32_t)i);
                            if (do_write) {
                                ss << "  bra " << lbail << ";\n";
                            } else {
                                ss << "  setp.ne.u32 %p0, %priv, 0; @%p0 bra " << lok << ";\n"
                                   << "  ld.global.u64 %t1, [%cpu + " << offsetof(CpuState, scounteren) << "];\n"
                                   << "  and.b64 %t1, %t1, " << (1ULL << (csr - 0xC00)) << "; setp.eq.u64 %p0, %t1, 0; @%p0 bra " << lbail << ";\n"
                                   << lok << ":\n";
                                if (csr == 0xC01) {
                                    ss << "  mov.u64 %t0, %globaltimer; ld.global.u64 %t1, [%vm + " << offsetof(VmState, boot_globaltimer_ns) << "];\n"
                                       << "  sub.u64 %t0, %t0, %t1; ld.global.u32 %w0, [%vm + " << offsetof(VmState, time_shift) << "]; shr.u64 %t0, %t0, %w0;\n"
                                       << "  ld.global.u64 %t1, [%vm + " << offsetof(VmState, time_warp_ticks) << "]; add.u64 %t0, %t0, %t1;\n";
                                } else {
                                    ss << "  ld.global.u64 %t0, [%cpu + " << offsetof(CpuState, instret) << "];\n"
                                       << "  cvt.u64.u32 %t1, %w_insns; add.u64 %t0, %t0, %t1; add.u64 %t0, %t0, " << i << ";\n";
                                }
                                if (rd) { stlf_kill_gpr(rd); ss << "  mov.u64 " << rname(rd) << ", %t0;\n"; nw.kill(rd); }
                            }
                            cold_ss << lbail << ":\n"
                                    << "  add.u64 %pc, %pc, " << off << "; add.u32 %w_insns, %w_insns, " << i << "; bra L_sh_bail;\n";
                        } else {
                            // Fast S-CSRs: sstatus (0x100), sie (0x104), stvec (0x105), sscratch (0x140),
                            // sepc (0x141), scause (0x142), stval (0x143), stimecmp (0x14D)!
                            std::string lbail = lbl("csrb", (uint32_t)i);
                            if (csr == 0xC20 || csr == 0xC21 || csr == 0xC22) {
                                ss << "  and.b64 %t1, %sst, " << MSTATUS_VS_MASK << "; setp.eq.u64 %p0, %t1, 0; @%p0 bra " << lbail << ";\n";
                                if (csr == 0xC22)      ss << "  mov.u64 %t0, " << (uint64_t)RVV_VLENB << ";\n";
                                else if (csr == 0xC20) ss << "  ld.global.u64 %t0, [%cpu + " << offsetof(CpuState, vl) << "];\n";
                                else                   ss << "  ld.global.u64 %t0, [%cpu + " << offsetof(CpuState, vtype) << "];\n";
                                if (rd) { stlf_kill_gpr(rd); ss << "  mov.u64 " << rname(rd) << ", %t0;\n"; nw.kill(rd); }
                                cold_ss << lbail << ":\n  add.u64 %pc, %pc, " << off << "; add.u32 %w_insns, %w_insns, " << i << "; bra L_sh_bail;\n";
                            } else {
                            ss << "  setp.eq.u32 %p0, %priv, 0; @%p0 bra " << lbail << ";\n";
                            if (csr == 0x100) {
                                ss << "  and.b64 %t0, %sst, " << (SSTATUS_WRITE_MASK | MSTATUS_UXL_64) << ";\n"
                                   << "  or.b64 %t0, %t0, " << MSTATUS_UXL_64 << ";\n"
                                   << "  and.b64 %t1, %t0, " << MSTATUS_FS_MASK << "; setp.eq.u64 %p0, %t1, " << MSTATUS_FS_MASK << ";\n"
                                   << "  and.b64 %t2, %t0, " << MSTATUS_VS_MASK << "; setp.eq.or.u64 %p0, %t2, " << MSTATUS_VS_MASK << ", %p0;\n"
                                   << "  or.b64 %t2, %t0, " << MSTATUS_SD << "; selp.u64 %t0, %t2, %t0, %p0;\n";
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
                                    ss << "  and.b64 %t3, %sst, " << ~SSTATUS_WRITE_MASK << "; and.b64 %t2, %t2, " << SSTATUS_WRITE_MASK << ";\n"
                                       << "  or.b64 %sst, %t2, %t3; or.b64 %sst, %sst, " << MSTATUS_UXL_64 << ";\n"
                                       << "  and.b64 %t3, %sst, " << MSTATUS_FS_MASK << "; setp.eq.u64 %p0, %t3, " << MSTATUS_FS_MASK << ";\n"
                                       << "  and.b64 %t4, %sst, " << MSTATUS_VS_MASK << "; setp.eq.or.u64 %p0, %t4, " << MSTATUS_VS_MASK << ", %p0;\n"
                                       << "  or.b64 %t4, %sst, " << MSTATUS_SD << "; and.b64 %t5, %sst, " << ~MSTATUS_SD << "; selp.u64 %sst, %t4, %t5, %p0;\n"
                                       << "  st.global.u64 [%cpu + " << offsetof(CpuState, sstatus) << "], %sst;\n"
                                       << "  st.shared.u64 [%sregs + 344], %sst;\n"
                                       << "  and.b64 %tlb_ctx, %tlb_ctx, " << ~((1ULL << 4) | (1ULL << 5)) << ";\n"
                                       << "  and.b64 %t3, %sst, " << MSTATUS_SUM << "; setp.ne.u64 %p0, %t3, 0; selp.u64 %t3, 16, 0, %p0; or.b64 %tlb_ctx, %tlb_ctx, %t3;\n"
                                       << "  and.b64 %t3, %sst, " << MSTATUS_MXR << "; setp.ne.u64 %p0, %t3, 0; selp.u64 %t3, 32, 0, %p0; or.b64 %tlb_ctx, %tlb_ctx, %t3;\n"
                                       << "  st.shared.u64 [%sregs + 304], %tlb_ctx;\n"
                                       << "  mov.u64 %sp_vpg, 18446744073709551615; mov.u32 %sp_dirty, 1;\n";
                                    if (use_l0_r) ss << "  mov.u64 %l0_rtag, 18446744073709551615;\n";
                                    if (use_l0_w) ss << "  mov.u64 %l0_wtag, 18446744073709551615;\n";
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
                            if (rd) { stlf_kill_gpr(rd); ss << "  mov.u64 " << rname(rd) << ", %t0;\n"; nw.kill(rd); }
                            if (do_write && (csr == 0x100 || csr == 0x104)) {
                                std::string lnoirq = lbl("csrn", (uint32_t)i);
                                ss << "  and.b64 %t3, %sst, " << MSTATUS_SIE << "; setp.eq.u64 %p0, %t3, 0; @%p0 bra " << lnoirq << ";\n"
                                   << "  ld.global.u64 %t4, [%cpu + " << offsetof(CpuState, sie) << "]; setp.eq.u64 %p0, %t4, 0; @%p0 bra " << lnoirq << ";\n"
                                   << "  ld.global.u32 %w0, [%cpu + " << offsetof(CpuState, pending_sip) << "]; cvt.u64.u32 %t5, %w0;\n"
                                   << "  and.b64 %t5, %t5, %t4; setp.ne.u64 %p0, %t5, 0;\n"
                                   << "  ld.global.u32 %w0, [%vm + " << offsetof(VmState, jit_irq_wake) << "]; setp.ne.or.u32 %p0, %w0, 0, %p0;\n"
                                   << "  @%p0 add.u64 %pc, %pc, " << (off + ilen) << "; @%p0 add.u32 %w_insns, %w_insns, " << (i + 1) << "; @%p0 bra L_sh_bail;\n"
                                   << "  and.b64 %t5, %t4, " << IRQ_BIT_STIP << "; setp.eq.u64 %p0, %t5, 0; @%p0 bra " << lnoirq << ";\n"
                                   << "  ld.global.u64 %t5, [%cpu + " << offsetof(CpuState, stimecmp) << "];\n"
                                   << "  mov.u64 %t3, %globaltimer; ld.global.u64 %t4, [%vm + " << offsetof(VmState, boot_globaltimer_ns) << "];\n"
                                   << "  sub.u64 %t3, %t3, %t4; ld.global.u32 %w0, [%vm + " << offsetof(VmState, time_shift) << "]; shr.u64 %t3, %t3, %w0;\n"
                                   << "  ld.global.u64 %t4, [%vm + " << offsetof(VmState, time_warp_ticks) << "]; add.u64 %t3, %t3, %t4;\n"
                                   << "  setp.ge.u64 %p0, %t3, %t5;\n"
                                   << "  @%p0 add.u64 %pc, %pc, " << (off + ilen) << "; @%p0 add.u32 %w_insns, %w_insns, " << (i + 1) << "; @%p0 bra L_sh_bail;\n"
                                   << lnoirq << ":\n";
                            }
                            cold_ss << lbail << ":\n"
                                    << "  add.u64 %pc, %pc, " << off << "; add.u32 %w_insns, %w_insns, " << i << "; bra L_sh_bail;\n";
                            }
                        }
                    }
                    break;
                }
                case 0x63: { // BRANCH (with Single-Diamond/Triangle Hyperblock + Diamond-Latch + Narrow Cmp!)
                    int64_t tgt_delta = (int64_t)off + rv_imm_b(insn);
                    uint64_t tgt_phys = (uint64_t)((int64_t)bb.start_pc + tgt_delta);
                    int64_t next_li = next_emitted_li;
                    if (hb_plans[li].valid && i + 1 == bb.insns.size()) {
                        nw.emit_cmp_p0(ss, apex::narrow::rv_br_f3_to_cmp_op(f3), rs1, rs2);
                        nw.flush_all(ss);
                        ss << "  mov.pred %p6, %p0;\n";
                        const auto& hb = hb_plans[li];
                        uint32_t w_all  = hb.wr_t  | hb.wr_f;
                        uint32_t fw_all = hb.fwr_t | hb.fwr_f;
                        std::vector<uint32_t> w_regs, fw_regs;
                        for (uint32_t r = 1; r < 32; ++r)
                            if (w_all & (1u << r)) w_regs.push_back(r);
                        for (uint32_t r = 0; r < 32; ++r)
                            if (fw_all & (1u << r)) fw_regs.push_back(r);
                        static const char* kHbS[3] = { "%w_a", "%w_pte", "%w_pa" };
                        static const char* kHbT[3] = { "%w_rpage", "%w_tag", "%w_delta" };
                        const char* f_ty = fp32_native ? "f32" : "u64";
                        for (size_t k = 0; k < w_regs.size(); ++k)
                            ss << "  mov.u64 " << kHbS[k] << ", " << rname(w_regs[k]) << ";\n";
                        for (size_t k = 0; k < fw_regs.size(); ++k)
                            ss << "  mov." << f_ty << " %fhb" << k << ", " << fname(fw_regs[k]) << ";\n";

                        auto emit_hb_arm_body = [&](const BasicBlock& ab, uint32_t arm_li, const char* pred_reg, bool arm_has_ld) {
                            size_t n_exec = (ab.term == TermKind::JAL) ? (ab.insns.size() - 1) : ab.insns.size();
                            std::string lcold;
                            if (arm_has_ld) {
                                lcold = lbl("hbc", (uint32_t)arm_li);
                                // Exact cold slow-path: restore original GPRs/FPRs and jump to standard block L_blk_<arm_li>!
                                cold_ss << lcold << ":\n";
                                for (size_t k = 0; k < w_regs.size(); ++k)
                                    cold_ss << "  mov.u64 " << rname(w_regs[k]) << ", " << kHbS[k] << ";\n";
                                for (size_t k = 0; k < fw_regs.size(); ++k)
                                    cold_ss << "  mov." << f_ty << " " << fname(fw_regs[k]) << ", %fhb" << k << ";\n";
                                int64_t adelta = (int64_t)(ab.start_pc - bb.start_pc);
                                if (adelta != 0) cold_ss << "  add.u64 %pc, %pc, " << (uint64_t)adelta << ";\n";
                                cold_ss << "  add.u32 %w_insns, %w_insns, " << (uint32_t)(i + 1) << ";\n"
                                        << "  bra L_blk_" << arm_li << ";\n";
                            }
                            for (size_t k = 0; k < n_exec; ++k) {
                                const auto& di = ab.insns[k];
                                uint32_t din = di.insn, dop = din & 0x7Fu;
                                if (dop == 0x03u || dop == 0x07u) {
                                    uint32_t drd = (din >> 7) & 31u, df3 = (din >> 12) & 7u, drs1 = (din >> 15) & 31u;
                                    int64_t dimm = rv_imm_i(din);
                                    bool is_fp = (dop == 0x07u);
                                    std::string dst = is_fp ? fname(drd) : (drd ? rname(drd) : std::string());
                                    apex::subwarp::emit_pred_ram_load_ptx(
                                        ss, cold_ss, rname(drs1), dimm, df3, is_fp, fp32_native, false, false,
                                        dst, pred_reg, use_l0_r, false,
                                        "s" + std::to_string(li) + "_" + std::to_string(arm_li) + "_" + std::to_string(k),
                                        lcold);
                                } else {
                                    emit_pure_hb_alu(di, bb.start_pc);
                                }
                            }
                        };

                        if (hb.has_t && !hb.has_f) {
                            const auto& tb = reg.blocks[sh.block_ids[hb.li_t]];
                            emit_hb_arm_body(tb, hb.li_t, "%p6", hb.t_has_ld);
                            for (size_t k = 0; k < w_regs.size(); ++k)
                                ss << "  selp.u64 " << rname(w_regs[k]) << ", " << rname(w_regs[k]) << ", " << kHbS[k] << ", %p6;\n";
                            for (size_t k = 0; k < fw_regs.size(); ++k)
                                ss << "  selp." << f_ty << " " << fname(fw_regs[k]) << ", " << fname(fw_regs[k]) << ", %fhb" << k << ", %p6;\n";
                            ss << "  selp.u32 %w0, " << ((uint32_t)(i + 1) + hb.cnt_t) << ", " << (uint32_t)(i + 1) << ", %p6;\n"
                               << "  add.u32 %w_insns, %w_insns, %w0;\n";
                        } else if (!hb.has_t && hb.has_f) {
                            const auto& fb = reg.blocks[sh.block_ids[hb.li_f]];
                            if (hb.f_has_ld) ss << "  not.pred %p7, %p6;\n";
                            emit_hb_arm_body(fb, hb.li_f, "%p7", hb.f_has_ld);
                            for (size_t k = 0; k < w_regs.size(); ++k)
                                ss << "  selp.u64 " << rname(w_regs[k]) << ", " << kHbS[k] << ", " << rname(w_regs[k]) << ", %p6;\n";
                            for (size_t k = 0; k < fw_regs.size(); ++k)
                                ss << "  selp." << f_ty << " " << fname(fw_regs[k]) << ", %fhb" << k << ", " << fname(fw_regs[k]) << ", %p6;\n";
                            ss << "  selp.u32 %w0, " << (uint32_t)(i + 1) << ", " << ((uint32_t)(i + 1) + hb.cnt_f) << ", %p6;\n"
                               << "  add.u32 %w_insns, %w_insns, %w0;\n";
                        } else {
                            const auto& tb = reg.blocks[sh.block_ids[hb.li_t]];
                            const auto& fb = reg.blocks[sh.block_ids[hb.li_f]];
                            emit_hb_arm_body(tb, hb.li_t, "%p6", hb.t_has_ld);
                            for (size_t k = 0; k < w_regs.size(); ++k)
                                ss << "  mov.u64 " << kHbT[k] << ", " << rname(w_regs[k]) << ";\n";
                            for (size_t k = 0; k < fw_regs.size(); ++k)
                                ss << "  mov." << f_ty << " %fhb" << (k + 2) << ", " << fname(fw_regs[k]) << ";\n";
                            for (size_t k = 0; k < w_regs.size(); ++k)
                                if (hb.wr_t & (1u << w_regs[k])) ss << "  mov.u64 " << rname(w_regs[k]) << ", " << kHbS[k] << ";\n";
                            for (size_t k = 0; k < fw_regs.size(); ++k)
                                if (hb.fwr_t & (1u << fw_regs[k])) ss << "  mov." << f_ty << " " << fname(fw_regs[k]) << ", %fhb" << k << ";\n";
                            if (hb.f_has_ld) ss << "  not.pred %p7, %p6;\n";
                            emit_hb_arm_body(fb, hb.li_f, "%p7", hb.f_has_ld);
                            for (size_t k = 0; k < w_regs.size(); ++k)
                                ss << "  selp.u64 " << rname(w_regs[k]) << ", " << kHbT[k] << ", " << rname(w_regs[k]) << ", %p6;\n";
                            for (size_t k = 0; k < fw_regs.size(); ++k)
                                ss << "  selp." << f_ty << " " << fname(fw_regs[k]) << ", %fhb" << (k + 2) << ", " << fname(fw_regs[k]) << ", %p6;\n";
                            if (hb.cnt_t == hb.cnt_f) {
                                ss << "  add.u32 %w_insns, %w_insns, " << ((uint32_t)(i + 1) + hb.cnt_t) << ";\n";
                            } else {
                                ss << "  selp.u32 %w0, " << ((uint32_t)(i + 1) + hb.cnt_t) << ", " << ((uint32_t)(i + 1) + hb.cnt_f) << ", %p6;\n"
                                   << "  add.u32 %w_insns, %w_insns, %w0;\n";
                            }
                        }
                        uint64_t j_pc = reg.blocks[sh.block_ids[hb.join_li]].start_pc;
                        emit_static_jump(j_pc, (int64_t)(j_pc - bb.start_pc), 0, (j_pc <= bb.start_pc), true, next_li);
                        emitted_term = true;
                        break;
                    }
                    bool is_back = (tgt_delta <= (int64_t)off);
                    auto lit = sh.local_pc_to_lid.find(tgt_phys);
                    bool fast_fwd = (!is_back && lit != sh.local_pc_to_lid.end() &&
                                     ((bb.start_pc & ~0xFFFULL) == (tgt_phys & ~0xFFFULL)));
                    ss << "  add.u32 %w_insns, %w_insns, " << (i + 1) << ";\n";
                    nw.emit_cmp_p0(ss, apex::narrow::rv_br_f3_to_cmp_op(f3), rs1, rs2);
                    nw.flush_all(ss);
                    // Intra-Shard Diamond-Latch inline on Header's direct-to-Latch arm!
                    if (loop_plan.diamond_by_hdr.count(gbid) &&
                        (tgt_phys == loop_plan.diamond_by_hdr.at(gbid).latch_start || bb.end_pc == loop_plan.diamond_by_hdr.at(gbid).latch_start)) {
                        const auto& dp = loop_plan.diamond_by_hdr.at(gbid);
                        auto fit = sh.local_pc_to_lid.find(dp.latch_end);
                        bool fall_in = (fit != sh.local_pc_to_lid.end() && !skip_dead_blk[fit->second]);
                        std::string fall_lbl = fall_in ? ("L_blk_" + std::to_string(fit->second)) : "L_sh_chain";
                        bool fall_sp = fall_in && ((dp.hdr_start & ~0xFFFULL) == (dp.latch_end & ~0xFFFULL));
                        std::string hfast = "L_dl_fast_" + std::to_string(li);
                        std::string lside = lbl("dlside", (uint32_t)i);
                        if (tgt_phys == dp.latch_start) {
                            ss << "  @!%p0 bra " << lside << ";\n";
                            apex::loop_opt::emit_diamond_inline_latch(ss, cold_ss, dp, bb.start_pc, 0u, hfast, fall_lbl, fall_in, fall_sp, loop_env, lp_uid);
                            ss << lside << ":\n";
                            emit_static_jump(bb.end_pc, (int64_t)(off + ilen), (uint32_t)(i + 1), false, true, next_li);
                        } else {
                            ss << "  @%p0 bra " << lside << ";\n";
                            apex::loop_opt::emit_diamond_inline_latch(ss, cold_ss, dp, bb.start_pc, 0u, hfast, fall_lbl, fall_in, fall_sp, loop_env, lp_uid);
                            ss << lside << ":\n";
                            emit_static_jump(tgt_phys, tgt_delta, (uint32_t)(i + 1), is_back, true, next_li);
                        }
                        emitted_term = true;
                        break;
                    }
                    if (fast_fwd) {
                        ss << "  @%p0 add.u64 %pc, %pc, " << (uint64_t)tgt_delta << ";\n"
                           << "  @%p0 bra L_blk_" << lit->second << ";\n";
                        emit_static_jump(bb.end_pc, (int64_t)(off + ilen), (uint32_t)(i + 1), false, true, next_li);
                    } else {
                        std::string lnt = lbl("bnt", (uint32_t)i);
                        ss << "  @!%p0 bra " << lnt << ";\n";
                        emit_static_jump(tgt_phys, tgt_delta, (uint32_t)(i + 1), is_back, true, -1);
                        ss << lnt << ":\n";
                        emit_static_jump(bb.end_pc, (int64_t)(off + ilen), (uint32_t)(i + 1), false, true, next_li);
                    }
                    emitted_term = true;
                    break;
                }
                case 0x6F: { // JAL ( 16-Entry Per-Warp SMEM RAS push on rd=x1/x5! +)
                    nw.flush_all(ss);
                    int64_t tgt_delta = (int64_t)off + rv_imm_j(insn);
                    uint64_t tgt_phys = (uint64_t)((int64_t)bb.start_pc + tgt_delta);
                    if (rd) {
                        ss << "  add.u64 " << rname(rd) << ", %pc, " << (uint64_t)(off + ilen) << ";\n";
                        if (cfg.use_ras && (rd == 1 || rd == 5)) {
                            auto rlit = sh.local_pc_to_lid.find(bb.end_pc);
                            if (rlit != sh.local_pc_to_lid.end()) {
                                auto rjit = sh.lid_to_ljt.find(rlit->second);
                                if (rjit != sh.lid_to_ljt.end() && rjit->second >= 0) {
                                    uint32_t rslot = (sid << MACRO_SLOT_SHIFT) | (uint32_t)(rjit->second + 1);
                                    bool same_pg_ret = ((bb.start_pc & ~0xFFFULL) == (bb.end_pc & ~0xFFFULL));
                                    const char* pr = same_pg_ret ? "%p_pred" : "%p1";
                                    if (!same_pg_ret) ss << "  and.pred %p1, %p_pred, %p_bare;\n";
                                    ss << "  @" << pr << " ld.shared.v2.u32 {%w0, %w1}, [%spred + 0];\n"
                                       << "  @" << pr << " and.b32 %w0, %w0, 15;\n"
                                       << "  @" << pr << " shl.b64 %t0, " << rname(rd) << ", 16; @" << pr << " or.b64 %t0, %t0, " << rslot << ";\n"
                                       << "  @" << pr << " shl.b32 %soff, %w0, 3; @" << pr << " add.u32 %soff, %soff, %spred;\n"
                                       << "  @" << pr << " st.shared.u64 [%soff + " << PRED_RAS_OFF << "], %t0;\n"
                                       << "  @" << pr << " add.u32 %w0, %w0, 1; @" << pr << " and.b32 %w0, %w0, 15;\n"
                                       << "  @" << pr << " add.u32 %w1, %w1, 1; @" << pr << " min.u32 %w1, %w1, 16;\n"
                                       << "  @" << pr << " st.shared.v2.u32 [%spred + 0], {%w0, %w1};\n";
                                }
                            }
                        }
                    }
                    emit_static_jump(tgt_phys, tgt_delta, (uint32_t)(i + 1), tgt_delta <= (int64_t)off, false, next_emitted_li);
                    emitted_term = true;
                    break;
                }
                case 0x67: { // JALR ( 16-Entry SMEM RAS + 4-Way SMEM PIC-4/BTB! +)
                    nw.flush_all(ss);
                    int64_t imm = rv_imm_i(insn);
                    if (imm == 0) ss << "  and.b64 %ret_pc, " << rname(rs1) << ", 18446744073709551614;\n";
                    else          ss << "  add.u64 %t0, " << rname(rs1) << ", " << (uint64_t)imm << "; and.b64 %ret_pc, %t0, 18446744073709551614;\n";
                    bool push_ras = false;
                    uint32_t rslot = 0;
                    bool same_pg_ret = ((bb.start_pc & ~0xFFFULL) == (bb.end_pc & ~0xFFFULL));
                    if (rd) {
                        ss << "  add.u64 " << rname(rd) << ", %pc, " << (uint64_t)(off + ilen) << ";\n";
                        if (cfg.use_ras && (rd == 1 || rd == 5)) {
                            auto rlit = sh.local_pc_to_lid.find(bb.end_pc);
                            if (rlit != sh.local_pc_to_lid.end()) {
                                auto rjit = sh.lid_to_ljt.find(rlit->second);
                                if (rjit != sh.lid_to_ljt.end() && rjit->second >= 0) {
                                    push_ras = true;
                                    rslot = (sid << MACRO_SLOT_SHIFT) | (uint32_t)(rjit->second + 1);
                                }
                            }
                        }
                    }
                    ss << "  mov.u64 %pc, %ret_pc;\n"
                       << "  add.u32 %w_insns, %w_insns, " << (i + 1) << ";\n";
                    if (push_ras) {
                        ss << "  mov.u64 %t7, " << rname(rd) << ";\n";
                        if (same_pg_ret) ss << "  mov.u32 %w_rslot, " << rslot << "; bra L_sh_call_ras;\n";
                        else             ss << "  selp.u32 %w_rslot, " << rslot << ", 0, %p_bare; bra L_sh_call_ras;\n";
                    } else if (cfg.use_ras && rd == 0 && (rs1 == 1 || rs1 == 5) && imm == 0) {
                        ss << "  bra L_sh_ras_ret;\n";
                    } else {
                        ss << "  bra L_sh_ind;\n";
                    }
                    emitted_term = true;
                    break;
                }
            }
            if (emitted_term) break;
        }

        if (!emitted_term) {
            nw.flush_all(ss);
            // Intra-Shard Inline Latch on fallthrough from Diamond-Latch Header or Side-arm!
            bool inlined_dl = false;
            uint32_t hdr_g = UINT32_MAX;
            if (loop_plan.diamond_by_hdr.count(gbid)) hdr_g = gbid;
            else {
                auto sit = loop_plan.side_to_hdr.find(gbid);
                if (sit != loop_plan.side_to_hdr.end()) hdr_g = sit->second;
            }
            if (hdr_g != UINT32_MAX && bb.end_pc == loop_plan.diamond_by_hdr.at(hdr_g).latch_start) {
                const auto& dp = loop_plan.diamond_by_hdr.at(hdr_g);
                auto fit = sh.local_pc_to_lid.find(dp.latch_end);
                bool fall_in = (fit != sh.local_pc_to_lid.end() && !skip_dead_blk[fit->second]);
                std::string fall_lbl = fall_in ? ("L_blk_" + std::to_string(fit->second)) : "L_sh_chain";
                bool fall_sp = fall_in && ((dp.hdr_start & ~0xFFFULL) == (dp.latch_end & ~0xFFFULL));
                std::string hfast = "L_dl_fast_" + std::to_string(gbid_to_lid.at(hdr_g));
                inlined_dl = apex::loop_opt::emit_diamond_inline_latch(
                    ss, cold_ss, dp, bb.start_pc, (uint32_t)bb.insns.size(), hfast, fall_lbl, fall_in, fall_sp, loop_env, lp_uid);
            }
            if (!inlined_dl) {
                emit_static_jump(bb.end_pc, (int64_t)(bb.end_pc - bb.start_pc), (uint32_t)bb.insns.size(), false, false, next_emitted_li);
            }
        }
        ss << "\n";
    }

    // 16-Entry Per-Warp SMEM RAS + 4-Way SMEM PIC-4/BTB + Intra-Shard 2-Way s_ht!
    if (cfg.use_ras) {
        ss << "L_sh_call_ras:\n"
           << "  setp.ne.and.u32 %p0, %w_rslot, 0, %p_pred; @!%p0 bra L_sh_ind;\n"
           << "  ld.shared.v2.u32 {%w0, %w1}, [%spred + 0];\n"
           << "  and.b32 %w0, %w0, 15;\n"
           << "  shl.b64 %t0, %t7, 16; cvt.u64.u32 %t1, %w_rslot; or.b64 %t0, %t0, %t1;\n"
           << "  shl.b32 %soff, %w0, 3; add.u32 %soff, %soff, %spred;\n"
           << "  st.shared.u64 [%soff + " << PRED_RAS_OFF << "], %t0;\n"
           << "  add.u32 %w0, %w0, 1; and.b32 %w0, %w0, 15;\n"
           << "  add.u32 %w1, %w1, 1; min.u32 %w1, %w1, 16;\n"
           << "  st.shared.v2.u32 [%spred + 0], {%w0, %w1};\n"
           << "  bra L_sh_ind;\n"
           << "L_sh_ras_ret:\n"
           << "  setp.ge.u32 %p0, %w_insns, %rem; @%p0 bra L_sh_ret;\n"
           << "  add.u32 %chk, %chk, 1; and.b32 %w0, %chk, 4095; setp.eq.u32 %p0, %w0, 0; @%p0 bra L_sh_ret;\n"
           << "  @!%p_pred bra L_sh_chain;\n"
           << "  ld.shared.v2.u32 {%w0, %w1}, [%spred + 0];\n"
           << "  setp.eq.u32 %p0, %w1, 0; @%p0 bra L_sh_chain;\n"
           << "  sub.u32 %w0, %w0, 1; and.b32 %w0, %w0, 15;\n"
           << "  shl.b32 %soff, %w0, 3; add.u32 %soff, %soff, %spred;\n"
           << "  ld.shared.u64 %t0, [%soff + " << PRED_RAS_OFF << "];\n"
           << "  shr.s64 %t1, %t0, 16; setp.ne.u64 %p0, %t1, %pc; @%p0 bra L_sh_chain;\n"
           << "  sub.u32 %w1, %w1, 1; st.shared.v2.u32 [%spred + 0], {%w0, %w1};\n"
           << "  cvt.u32.u64 %w2, %t0; and.b32 %w2, %w2, 65535;\n"
           << "  setp.eq.u32 %p0, %w2, 0; @%p0 bra L_sh_chain;\n"
           << "  shr.u32 %w3, %w2, 7;\n"
           << "  setp.ne.u32 %p0, %w3, " << sid << "; @%p0 mov.u32 %next_slot, %w2; @%p0 bra L_sh_ret;\n"
           << "  and.b32 %ljt, %w2, 127; sub.u32 %ljt, %ljt, 1; bra L_sjt_go;\n";
    }
    ss << "L_sh_ind:\n"
       << "  setp.ge.u32 %p0, %w_insns, %rem; @%p0 bra L_sh_ret;\n"
       << "  @%p_bare bra L_sh_chain;\n"
       << "  @!%p_pred bra L_sh_chain;\n"
       << "  cvt.u32.u64 %w0, %pc; shr.u32 %w1, %w0, 2; shr.u32 %w2, %w0, 10; xor.b32 %w1, %w1, %w2; and.b32 %w1, %w1, 7;\n"
       << "  shl.b32 %soff, %w1, 5; add.u32 %soff, %soff, %spred;\n"
       << "  ld.shared.v2.u64 {%t0, %t1}, [%soff + " << PRED_BTB_OFF << "];\n"
       << "  ld.shared.v2.u64 {%t2, %t3}, [%soff + " << (PRED_BTB_OFF + 16u) << "];\n"
       << "  shr.s64 %t4, %t0, 16; setp.eq.u64 %p0, %t4, %pc; @%p0 mov.u64 %t6, %t0; @%p0 bra L_sh_btb_hit;\n"
       << "  shr.s64 %t4, %t1, 16; setp.eq.u64 %p0, %t4, %pc; @%p0 mov.u64 %t6, %t1; @%p0 bra L_sh_btb_hit;\n"
       << "  shr.s64 %t4, %t2, 16; setp.eq.u64 %p0, %t4, %pc; @%p0 mov.u64 %t6, %t2; @%p0 bra L_sh_btb_hit;\n"
       << "  shr.s64 %t4, %t3, 16; setp.ne.u64 %p0, %t4, %pc; @%p0 bra L_sh_chain;\n"
       << "  mov.u64 %t6, %t3;\n"
       << "L_sh_btb_hit:\n"
       << "  add.u32 %chk, %chk, 1; and.b32 %w0, %chk, 4095; setp.eq.u32 %p0, %w0, 0; @%p0 bra L_sh_ret;\n"
       << "  cvt.u32.u64 %w2, %t6; and.b32 %w2, %w2, 65535; setp.eq.u32 %p0, %w2, 0; @%p0 bra L_sh_chain;\n"
       << "  shr.u32 %w3, %w2, 7;\n"
       << "  setp.ne.u32 %p0, %w3, " << sid << "; @%p0 mov.u32 %next_slot, %w2; @%p0 bra L_sh_ret;\n"
       << "  and.b32 %ljt, %w2, 127; sub.u32 %ljt, %ljt, 1; bra L_sjt_go;\n"
       // Intra-Shard Fast Indirect Chain (Works in BOTH Bare AND Sv39/Sv48 via XOR-Folded SMEM I-TLB!)
       << "L_sh_chain:\n"
       << "  setp.ge.u32 %p0, %w_insns, %rem; @%p0 bra L_sh_ret;\n"
       << "  @%p_bare mov.u64 %t4, %pc; @%p_bare bra L_sh_ht;\n"
       << "  and.b64 %vpg, %pc, 18446744073709547520; or.b64 %vpg_ctx, %vpg, %tlb_ctx;\n"
       << "  cvt.u32.u64 %w0, %pc; shr.u32 %w0, %w0, 12; shr.u32 %w1, %w0, 11; xor.b32 %w0, %w0, %w1; and.b32 %w0, %w0, %tlb_mask;\n"
       << "  shl.b32 %soff, %w0, 4; add.u32 %soff, %tlb_sbase, %soff;\n"
       << "  ld.shared.v2.u64 {%tag, %delta}, [%soff];\n"
       << "  and.b64 %chk64, %tag, 18446744073709551550; setp.ne.u64 %p0, %chk64, %vpg_ctx; @%p0 bra L_sh_ret;\n"
       << "  add.u64 %t4, %pc, %delta; sub.u64 %t4, %t4, %ram_bias;\n"
       << "L_sh_ht:\n"
       << "  sub.u64 %t0, %t4, " << PHYS_RAM_BASE << ";\n"
       << "  shr.u64 %t1, %t0, 1; shr.u64 %t2, %t0, 12; xor.b64 %t1, %t1, %t2;\n"
       << "  cvt.u32.u64 %w0, %t1; and.b32 %w0, %w0, " << SMEM_HT_MASK << ";\n"
       << "  mov.u32 %w1, s_dyn; add.u32 %w1, %w1, " << s_ht_off << ";\n"
       << "  shl.b32 %soff, %w0, 3; add.u32 %soff, %w1, %soff;\n"
       << "  ld.shared.u64 %t3, [%soff];\n"
       << "  shr.u64 %t5, %t3, 16; setp.eq.u64 %p0, %t5, %t0; @%p0 bra L_sh_ht_hit;\n"
       << "  add.u32 %w0, %w0, 1; and.b32 %w0, %w0, " << SMEM_HT_MASK << ";\n"
       << "  shl.b32 %soff, %w0, 3; add.u32 %soff, %w1, %soff;\n"
       << "  ld.shared.u64 %t3, [%soff];\n"
       << "  shr.u64 %t5, %t3, 16; setp.eq.u64 %p0, %t5, %t0; @%p0 bra L_sh_ht_hit;\n"
       // Bare-mode 4-way SMEM BTB victim cache on s_ht miss (avoids dispatcher + VRAM d_jit_table!)
       << "  and.pred %p0, %p_bare, %p_pred; @!%p0 bra L_sh_ret;\n"
       << "  cvt.u32.u64 %w0, %pc; shr.u32 %w1, %w0, 2; shr.u32 %w2, %w0, 10; xor.b32 %w1, %w1, %w2; and.b32 %w1, %w1, 7;\n"
       << "  shl.b32 %soff, %w1, 5; add.u32 %soff, %soff, %spred;\n"
       << "  ld.shared.v2.u64 {%t0, %t1}, [%soff + " << PRED_BTB_OFF << "];\n"
       << "  ld.shared.v2.u64 {%t2, %t3}, [%soff + " << (PRED_BTB_OFF + 16u) << "];\n"
       << "  shr.s64 %t5, %t0, 16; setp.eq.u64 %p0, %t5, %pc; @%p0 mov.u64 %t6, %t0; @%p0 bra L_sh_btb_hit;\n"
       << "  shr.s64 %t5, %t1, 16; setp.eq.u64 %p0, %t5, %pc; @%p0 mov.u64 %t6, %t1; @%p0 bra L_sh_btb_hit;\n"
       << "  shr.s64 %t5, %t2, 16; setp.eq.u64 %p0, %t5, %pc; @%p0 mov.u64 %t6, %t2; @%p0 bra L_sh_btb_hit;\n"
       << "  shr.s64 %t5, %t3, 16; setp.ne.u64 %p0, %t5, %pc; @%p0 bra L_sh_ret;\n"
       << "  mov.u64 %t6, %t3; bra L_sh_btb_hit;\n"
       << "L_sh_ht_hit:\n"
       << "  cvt.u32.u64 %w2, %t3; and.b32 %w2, %w2, 65535;\n"
       << "  setp.eq.u32 %p0, %w2, 0; @%p0 bra L_sh_ret;\n"
       << "  @%p_bare bra L_sh_ht_go;\n"
       << "  @!%p_pred bra L_sh_ht_go;\n"
       << "  cvt.u32.u64 %w0, %pc; shr.u32 %w1, %w0, 2; shr.u32 %w3, %w0, 10; xor.b32 %w1, %w1, %w3; and.b32 %w1, %w1, 7;\n"
       << "  and.b32 %w3, %chk, 3; shl.b32 %soff, %w1, 5; shl.b32 %w3, %w3, 3; add.u32 %soff, %soff, %w3; add.u32 %soff, %soff, %spred;\n"
       << "  shl.b64 %t0, %pc, 16; cvt.u64.u32 %t1, %w2; or.b64 %t0, %t0, %t1;\n"
       << "  st.shared.u64 [%soff + " << PRED_BTB_OFF << "], %t0;\n"
       << "L_sh_ht_go:\n"
       << "  shr.u32 %w3, %w2, 7;\n"
       << "  setp.ne.u32 %p0, %w3, " << sid << "; @%p0 mov.u32 %next_slot, %w2; @%p0 bra L_sh_ret;\n"
       << "  and.b32 %ljt, %w2, 127; sub.u32 %ljt, %ljt, 1;\n"
       << "  bra L_sjt_go;\n\n";

    // Cold bail / D-TLB miss stubs + Inline Zero-Call Sv39/Sv48/FB Walker!
    ss << cold_ss.str() << "\n";
    // Emit Macro-Shard Warp-Turbo Commit Blocks!
    if (sh_has_wt) {
        for (size_t k = 0; k < sh_wt_memops.size(); ++k) {
            const auto& m = sh_wt_memops[k];
            const auto& hbb = reg.blocks[m.hdr_bid];
            emit_wt_commit_block(ss, m, "L_wt_commit_" + std::to_string(k), true, "L_sh_ret",
                [&](uint64_t tgt_phys, int64_t pc_delta, bool is_back) {
                    if (pc_delta != 0) ss << "  add.u64 %pc, %pc, " << (uint64_t)pc_delta << ";\n";
                    auto lit = sh.local_pc_to_lid.find(tgt_phys);
                    if (lit != sh.local_pc_to_lid.end()) {
                        uint32_t tgt_li = lit->second;
                        bool same_page = ((hbb.start_pc & ~0xFFFULL) == (tgt_phys & ~0xFFFULL));
                        if (is_back) {
                            std::string lc = "L_wt_shbc_" + std::to_string(k);
                            ss << "  add.u32 %chk, %chk, 1; and.b32 %w7, %chk, 255; setp.ne.u32 %p7, %w7, 0; @%p7 bra " << lc << ";\n"
                               << "  ld.shared.u64 %vm, [%sregs + 256];\n"
                               << "  ld.global.u32 %w7, [%vm + " << offsetof(VmState, stop_gpu) << "];\n"
                               << "  ld.global.u32 %w6, [%vm + " << offsetof(VmState, jit_irq_wake) << "]; or.b32 %w7, %w7, %w6;\n"
                               << "  setp.ne.u32 %p7, %w7, 0; @%p7 bra L_sh_bail;\n"
                               << lc << ":\n";
                        }
                        if (same_page) ss << "  bra L_blk_" << tgt_li << ";\n";
                        else           emit_sv39_xpage_chain_ptx(ss, tgt_phys, "L_blk_" + std::to_string(tgt_li), "L_sh_chain");
                    } else {
                        ss << "  bra L_sh_chain;\n";
                    }
                });
        }
    }
    if ((emit_shard_walker || sh_has_wt) && next_swret > 0) {
        // Reload cold walker context lazily ONLY on D-TLB miss (keeps hot shard register pressure low!)
        ss << "L_swk_pre:\n"
           << "  ld.shared.v2.u64 {%vm, %cpu},        [%sregs + 256];\n"
           << "  ld.shared.u64 %t0, [%sregs + 312]; shr.u64 %t0, %t0, 32; cvt.u32.u64 %w1, %t0; and.b32 %w_mode, %w1, 255; shr.u32 %priv, %w1, 8; and.b32 %priv, %priv, 255;\n"
           << "  ld.shared.v2.u64 {%satp_root, %sst}, [%sregs + 336];\n"
           << "  ld.shared.v2.u64 {%bmap, %ram},      [%sregs + 352];\n";
        emit_inline_tlb_walker_body(ss, "L_swk_");
        if (next_swret == 1u) {
            ss << "  bra L_swret_0;\n\n";
        } else {
            ss << "L_swret_jt: .branchtargets ";
            for (uint32_t k = 0; k < next_swret; ++k) {
                if (k > 0) ss << ", ";
                ss << "L_swret_" << k;
            }
            ss << ";\n  brx.idx %w_ret, L_swret_jt;\n\n";
        }
    }
    if (next_divret > 0) {
        // Pure-leaf shared 64-bit DIV/DIVU/REM/REMU helper (inputs: %t6=a, %t7=b, %w6=op[0..3], %w7=ret; output: %t7=res)
        // Exact RV64M edge cases: /0 -> -1 (div) or a (rem); INT64_MIN / -1 -> INT64_MIN (div) or 0 (rem).
        // Zero PTX `div.s64`/`div.u64`/`rem.s64`/`rem.u64` & zero `CAL` -> keeps shard 100% LEAF with STACK:0!
        ss << "L_sh_div64:\n"
           << "  setp.eq.u64 %p0, %t7, 0; @!%p0 bra L_sh_div_nz;\n"
           << "  and.b32 %w0, %w6, 2; setp.ne.u32 %p0, %w0, 0;\n"
           << "  selp.u64 %t7, %t6, 18446744073709551615, %p0; bra L_sh_div_done;\n"
           << "L_sh_div_nz:\n"
           << "  and.b32 %w0, %w6, 1; setp.eq.u32 %p1, %w0, 0;\n"
           << "  setp.eq.and.u64 %p0, %t6, 9223372036854775808, %p1;\n"
           << "  setp.eq.and.u64 %p0, %t7, 18446744073709551615, %p0; @!%p0 bra L_sh_div_mag;\n"
           << "  and.b32 %w0, %w6, 2; setp.ne.u32 %p0, %w0, 0;\n"
           << "  selp.u64 %t7, 0, 9223372036854775808, %p0; bra L_sh_div_done;\n"
           << "L_sh_div_mag:\n"
           << "  setp.lt.and.s64 %p2, %t6, 0, %p1; setp.lt.and.s64 %p3, %t7, 0, %p1;\n"
           << "  neg.s64 %t2, %t6; selp.u64 %t0, %t2, %t6, %p2;\n"
           << "  neg.s64 %t3, %t7; selp.u64 %t1, %t3, %t7, %p3;\n"
           << "  xor.pred %p4, %p2, %p3;\n"
           << "  setp.lt.u64 %p0, %t0, %t1; @%p0 mov.u64 %t4, 0; @%p0 mov.u64 %t5, %t0; @%p0 bra L_sh_div_sign;\n"
           << "  clz.b64 %w0, %t0; clz.b64 %w1, %t1; sub.u32 %w2, %w1, %w0;\n"
           << "  shl.b64 %t1, %t1, %w2; mov.u64 %t4, 0; mov.u64 %t5, %t0;\n"
           << "L_sh_div_lp:\n"
           << "  shl.b64 %t4, %t4, 1; setp.ge.u64 %p0, %t5, %t1;\n"
           << "  @%p0 sub.u64 %t5, %t5, %t1; @%p0 or.b64 %t4, %t4, 1;\n"
           << "  shr.u64 %t1, %t1, 1; setp.eq.u32 %p0, %w2, 0; @%p0 bra L_sh_div_sign;\n"
           << "  sub.u32 %w2, %w2, 1; bra L_sh_div_lp;\n"
           << "L_sh_div_sign:\n"
           << "  neg.s64 %t2, %t4; selp.u64 %t4, %t2, %t4, %p4;\n"
           << "  neg.s64 %t3, %t5; selp.u64 %t5, %t3, %t5, %p2;\n"
           << "  and.b32 %w0, %w6, 2; setp.ne.u32 %p0, %w0, 0;\n"
           << "  selp.u64 %t7, %t5, %t4, %p0;\n"
           << "L_sh_div_done:\n";
        if (next_divret == 1u) {
            ss << "  bra L_divret_0;\n\n";
        } else {
            ss << "L_divret_jt: .branchtargets ";
            for (uint32_t k = 0; k < next_divret; ++k) {
                if (k > 0) ss << ", ";
                ss << "L_divret_" << k;
            }
            ss << ";\n  brx.idx %w7, L_divret_jt;\n\n";
        }
    }

    if (use_fp) {
        ss << "L_sh_bail_early:\n"
           << "  st.shared.u64 [%sregs + 0], %pc;\n"
           << "  mov.u64 %t0, 2147483648;\n"
           << "  st.param.u64 [out_res], %t0;\n"
           << "  ret;\n";
    }

    ss << "L_sh_bail:\n"
       << "  mov.u32 %bail_flag, 2147483648;\n"
       << "L_sh_ret:\n"
       << "  setp.ne.u32 %p0, %sp_dirty, 0; @%p0 st.shared.v2.u64 [%sregs + 288], {%sp_vpg, %sp_delta};\n";

    // Liveness-Pruned Vectorized `st.shared.v2.u64` (STS.128!) — stores ONLY regs WRITTEN in this shard!
    if (sh.gpr_write_mask & (1u << 1)) {
        ss << "  st.shared.u64 [%sregs + 8], %gx1;\n";
    }
    for (uint32_t r = 2; r < 32; r += 2) {
        bool w0 = (sh.gpr_write_mask & (1u << r)) != 0;
        bool w1 = (sh.gpr_write_mask & (1u << (r + 1))) != 0;
        if (w0 && w1) {
            ss << "  st.shared.v2.u64 [%sregs + " << (r * 8) << "], {%gx" << r << ", %gx" << (r + 1) << "};\n";
        } else if (w0) {
            ss << "  st.shared.u64 [%sregs + " << (r * 8) << "], %gx" << r << ";\n";
        } else if (w1) {
            ss << "  st.shared.u64 [%sregs + " << ((r + 1) * 8) << "], %gx" << (r + 1) << ";\n";
        }
    }
    if (use_fp) {
        ss << "  ld.shared.u64 %cpu, [%sregs + 264];\n";
        for (uint32_t r = 0; r < 32; ++r) {
            if (!(sh.fpr_write_mask & (1u << r))) continue;
            if (fp32_native) ss << "  mov.b32 %w0, %gf" << r << "; cvt.u64.u32 %t0, %w0; or.b64 %t0, %t0, 18446744069414584320; st.global.u64 [%cpu + " << (256 + r * 8) << "], %t0;\n";
            else             ss << "  st.global.u64 [%cpu + " << (256 + r * 8) << "], %gf" << r << ";\n";
        }
        ss << "  setp.eq.u32 %p0, %fp_dirty, 0; @%p0 bra L_sh_skip_fpd;\n"
           << "  ld.shared.u64 %sst, [%sregs + 344];\n"
           << "  or.b64 %sst, %sst, " << ((3ULL << MSTATUS_FS_SHIFT) | MSTATUS_SD) << ";\n"
           << "  st.global.u64 [%cpu + " << offsetof(CpuState, sstatus) << "], %sst;\n"
           << "  st.shared.u64 [%sregs + 344], %sst;\n"
           << "L_sh_skip_fpd:\n";
    }

    ss << "  st.shared.u64 [%sregs + 0], %pc;\n"
       << "  or.b32 %w_insns, %w_insns, %bail_flag;\n"
       << "  cvt.u64.u32 %t0, %next_slot; shl.b64 %t0, %t0, 32;\n"
       << "  cvt.u64.u32 %t1, %w_insns; or.b64 %t0, %t0, %t1;\n"
       << "  st.param.u64 [out_res], %t0;\n"
       << "  ret;\n}\n";
    return ss.str();
}

// ============================================================================
// Emit Full-System Macro-Shard Dispatcher Kernel (`kernel_apex_jit`)
//   - Full Sv39 / Sv48 / Bare I-TLB + Inline Walker + Prologue %sp_vpg Pre-Seed!
//   - Zero hash lookup when shard returns `out_next != 0`!
//   - Periodic Linux Interrupt/Timer check + Companion Helper Warp (`jit_irq_wake`)!
// ============================================================================
inline std::string emit_macro_dispatcher_ptx(
    uint32_t num_shards, const ApexEmitConfig& cfg,
    uint32_t s_ht_off, uint32_t s_regs_off, uint32_t s_done_off,
    bool enable_wt = false,
    const uint64_t* linked_mask = nullptr,
    bool enable_rvv = false)
{
    auto shard_linked = [&](uint32_t s) -> bool {
        if (s >= 512u) return false;
        if (!linked_mask) return true;
        return ((linked_mask[s >> 6] >> (s & 63u)) & 1ULL) != 0ULL;
    };
    const bool use_mk = cfg.use_megakernel;
    const char* bail_lbl = use_mk ? "L_mk_call" : "L_exit";
    const uint32_t smem_tlb_entries = cfg.smem_tlb_bytes / 16u;
    std::ostringstream ss;
    ss << ".version 8.0\n.target sm_" << cfg.sm_major << cfg.sm_minor << "\n.address_size 64\n\n"
       << ".extern .shared .align 16 .b8 s_dyn[];\n"
       << ".shared .align 16 .b8 s_pred[" << PRED_TOTAL_BYTES << "];\n\n";

    if (use_mk) {
        ss << ".extern .func (.param .u64 out_info) __apex_megakernel_fallback(\n"
           << "  .param .u64 p_vm, .param .u64 p_cpu, .param .u32 p_sregs,\n"
           << "  .param .u32 p_tlb_base, .param .u32 p_tlb_mask, .param .u64 p_pc, .param .u32 p_rem);\n\n";
    }

    for (uint32_t s = 0; s < num_shards; ++s) {
        if (!shard_linked(s)) continue;
        ss << ".extern .func (.param .u64 out_res) macro_shard_" << s << "(\n"
           << "  .param .u64 in_pc, .param .u32 in_ljt_bare, .param .u32 in_rem, .param .u32 in_sregs_off);\n";
    }

    ss << "\n.visible .entry kernel_apex_jit(\n"
       << "  .param .u64 p_vm,\n"
       << "  .param .u64 p_smem_ht,\n"
       << "  .param .u64 p_subbmap,\n"
       << "  .param .u32 p_max_steps,\n"
       << "  .param .u32 p_simt_mode,\n"
       << "  .param .u32 p_vcpus_per_cta,\n"
       << "  .param .u32 p_use_helper,\n"
       << "  .param .u64 p_valid_0,\n"
       << "  .param .u64 p_valid_1,\n"
       << "  .param .u64 p_valid_2,\n"
       << "  .param .u64 p_valid_3,\n"
       << "  .param .u64 p_valid_4,\n"
       << "  .param .u64 p_valid_5,\n"
       << "  .param .u64 p_valid_6,\n"
       << "  .param .u64 p_valid_7\n"
       << ")\n{\n"
       << "  .reg .pred %p<8>, %p_bare;\n"
       << "  .reg .u32  %w<8>, %rtid, %rctaid, %rntid, %lane, %hart, %ncpu, %simt, %vpcta, %use_hlp, %vslot;\n"
       << "  .reg .u32  %rem, %jep, %jpub, %tep, %priv, %w_mode, %bare_u32, %chk, %ci, %soff, %tlb_sbase, %tlb_mask, %tlb_bytes, %s_dyn_base, %sregs;\n"
       << "  .reg .u32  %slot, %sid, %ljt, %ins, %bail, %w_acc, %w_ret, %w_lvl, %w_sh" << (enable_wt ? ", %wtbase" : "") << ";\n"
       << "  .reg .u64  %vm, %ram, %rsz, %ram_bias, %bmap, %cpus_base, %cpu, %jtbl, %sht_ptr, %bridge;\n"
       << "  .reg .u64  %pc, %tot_insns, %satp, %satp_root, %sst, %tlb_ctx, %sp_vpg, %sp_delta, %inv_tag, %rz;\n"
       << "  .reg .u64  %va, %vpg, %vpg_ctx, %tag, %delta, %chk64, %w_a, %w_pte, %w_pa, %w_rpage, %w_tag, %w_delta, %t<8>;\n"
       << (enable_rvv ? "  .reg .f32  %rvf<4>;\n  .reg .f64  %rvd<4>;\n\n" : "\n");

    ss << "  mov.u64 %rz, 0; mov.u64 %inv_tag, 2048;\n"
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

    // Cooperative persistent L2 VRAM TLB -> SMEM load (or zero-init) + SMEM predictor + SMEM HT init
    emit_coop_l2_tlb_init_ptx(ss, cfg.smem_tlb_bytes, "L_itlb_");
    emit_coop_pred_init_ptx(ss, "L_ipred_");
    ss << "  mov.u32 %w0, s_dyn; add.u32 %w0, %w0, " << s_ht_off << "; mov.u32 %ci, %rtid;\n"
       << "L_iht: setp.ge.u32 %p0, %ci, " << SMEM_HT_SIZE << "; @%p0 bra L_iht_d;\n"
       << "  mul.wide.u32 %t0, %ci, 8; add.u64 %t1, %sht_ptr, %t0; ld.global.u64 %t2, [%t1];\n"
       << "  shl.b32 %w1, %ci, 3; add.u32 %soff, %w0, %w1; st.shared.u64 [%soff], %t2;\n"
       << "  add.u32 %ci, %ci, %rntid; bra L_iht;\n"
       << "L_iht_d: bar.sync 0;\n"
       // Converged CTA-Uniform Datapath Prologue BEFORE helper/SIMT/lane divergence!
       << "  div.u32 %w0, " << smem_tlb_entries << ", %vpcta; sub.u32 %tlb_mask, %w0, 1; shl.b32 %tlb_bytes, %w0, 4;\n"
       << "  mov.u32 %s_dyn_base, s_dyn;\n"
       << "  ld.global.u64 %ram,       [%vm + " << offsetof(VmState, ram) << "];\n"
       << "  ld.global.u64 %rsz,       [%vm + " << offsetof(VmState, ram_size) << "];\n"
       << "  ld.global.u64 %jtbl,      [%vm + " << offsetof(VmState, jit_table) << "];\n"
       << "  ld.global.u64 %cpus_base, [%vm + " << offsetof(VmState, cpus) << "];\n"
       << "  ld.global.u32 %jep,       [%vm + " << offsetof(VmState, jit_epoch) << "];\n"
       << "  ld.global.u32 %jpub,      [%vm + " << offsetof(VmState, jit_pub_epoch) << "];\n"
       << "  ld.global.u32 %tep,       [%vm + " << offsetof(VmState, tlb_epoch) << "];\n"
       << "  ld.global.u32 %ncpu,      [%vm + " << offsetof(VmState, num_cpus) << "];\n"
       << "  sub.u64 %ram_bias, %ram, " << PHYS_RAM_BASE << ";\n";

    // Companion Helper Warp (polls force_exit, shutdown_flag, AND VirtIO/UART host_irq_seq!)
    if (cfg.use_helper_warp) {
        ss << "  setp.ne.u32 %p0, %use_hlp, 0; setp.eq.and.u32 %p0, %rctaid, 0, %p0; setp.eq.and.u32 %p0, %simt, 0, %p0;\n"
           << "  @!%p0 bra L_nh; shl.b32 %w0, %vpcta, 5; setp.ge.u32 %p1, %rtid, %w0; @!%p1 bra L_nh;\n"
           << "  setp.ne.u32 %p2, %rtid, %w0; @%p2 ret;\n"
           << "  ld.global.u64 %bridge, [%vm + " << offsetof(VmState, bridge) << "]; setp.eq.u64 %p0, %bridge, 0; @%p0 ret;\n"
           << "  mov.u32 %w3, s_dyn; add.u32 %w3, %w3, " << s_done_off << ";\n"
           << "L_hlp: ld.volatile.shared.u32 %w0, [%w3]; setp.ge.u32 %p0, %w0, %vpcta; @%p0 ret;\n"
           << "  ld.global.cv.u32 %w1, [%bridge + " << offsetof(HostBridge, force_exit) << "];\n"
           << "  ld.global.cv.u32 %w2, [%bridge + " << offsetof(HostBridge, shutdown_flag) << "];\n"
           << "  or.b32 %w1, %w1, %w2; setp.ne.u32 %p0, %w1, 0; @%p0 st.global.u32 [%vm + " << offsetof(VmState, stop_gpu) << "], 1;\n"
           << "  @%p0 ret;\n";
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
        ss << "  nanosleep.u32 4096; bra L_hlp;\nL_nh:\n";
    }

    // Converged Thread -> Hart & SMEM slices (all 32 MIMD lanes stay converged until L_lr!)
    ss << "  and.b32 %lane, %rtid, 31;\n"
       << "  setp.ne.u32 %p0, %simt, 0; @%p0 bra L_msimt;\n"
       << "  shr.u32 %vslot, %rtid, 5; setp.ge.u32 %p1, %vslot, %vpcta; @%p1 ret;\n"
       << "  mad.lo.u32 %hart, %rctaid, %vpcta, %vslot;\n"
       << "  setp.ge.u32 %p1, %hart, %ncpu; @%p1 bra L_eret;\n"
       << "  bra L_hr;\n"
       << "L_msimt: mov.u32 %vslot, %rtid; mad.lo.u32 %hart, %rctaid, %rntid, %rtid;\n"
       << "  setp.ge.u32 %p1, %hart, %ncpu; @%p1 ret;\n";

    ss << "L_hr:\n"
       << "  mad.lo.u32 %tlb_sbase, %vslot, %tlb_bytes, %s_dyn_base;\n"
       << "  add.u32 %w1, %s_dyn_base, " << s_regs_off << "; mad.lo.u32 %sregs, %vslot, " << MACRO_SREGS_STRIDE << ", %w1;\n"
       << "  setp.ne.u32 %p0, %jep, %jpub; @%p0 bra L_eret;\n"
       << "  mul.wide.u32 %t1, %hart, " << sizeof(CpuState) << "; add.u64 %cpu, %cpus_base, %t1;\n"
       << "  ld.global.u32 %w0, [%cpu + " << offsetof(CpuState, state) << "];\n";
    if (use_mk) {
        // Inline WFI wakeup check in megakernel prologue (MIMD lanes still converged here per!)
        ss << "  setp.eq.u32 %p0, %w0, " << HART_RUNNING << "; @%p0 bra L_d_run;\n"
           << "  setp.ne.u32 %p0, %w0, " << HART_WFI << "; @%p0 bra L_eret;\n"
           << "  ld.global.u64 %t1, [%cpu + " << offsetof(CpuState, sie) << "];\n"
           << "  ld.global.u32 %w1, [%cpu + " << offsetof(CpuState, pending_sip) << "]; cvt.u64.u32 %t2, %w1;\n"
           << "  ld.global.u64 %t3, [%cpu + " << offsetof(CpuState, stimecmp) << "];\n"
           << "  mov.u64 %t4, %globaltimer; ld.global.u64 %t5, [%vm + " << offsetof(VmState, boot_globaltimer_ns) << "];\n"
           << "  sub.u64 %t4, %t4, %t5; ld.global.u32 %w2, [%vm + " << offsetof(VmState, time_shift) << "]; shr.u64 %t4, %t4, %w2;\n"
           << "  ld.global.u64 %t5, [%vm + " << offsetof(VmState, time_warp_ticks) << "]; add.u64 %t4, %t4, %t5;\n"
           << "  setp.ge.u64 %p0, %t4, %t3; @%p0 or.b64 %t2, %t2, " << IRQ_BIT_STIP << ";\n"
           << "  and.b64 %t2, %t2, %t1; setp.eq.u64 %p0, %t2, 0; @%p0 bra L_eret;\n"
           << "  add.u64 %t0, %cpu, " << offsetof(CpuState, state) << ";\n"
           << "  setp.eq.u32 %p1, %lane, 0; setp.ne.or.u32 %p1, %simt, 0, %p1; @%p1 atom.global.exch.b32 %w0, [%t0], " << HART_RUNNING << ";\n"
           << "L_d_run:\n";
    } else {
        ss << "  setp.ne.u32 %p0, %w0, " << HART_RUNNING << "; @%p0 bra L_eret;\n";
    }
    if (enable_wt) {
        // Park lanes 1..31 at call depth 0 AFTER uniform state check!
        ss << "  add.u32 %wtbase, %sregs, 368;\n"
           << "  setp.eq.u32 %p0, %simt, 0; setp.ne.and.u32 %p0, %lane, 0, %p0; @%p0 bra L_wt_worker_park;\n";
    } else {
        // Exit lanes 1..31 AFTER uniform state check (before L_lr st.shared!)
        ss << "  setp.eq.u32 %p0, %simt, 0; setp.ne.and.u32 %p0, %lane, 0, %p0; @%p0 ret;\n";
    }
    ss << "  mov.u32 %ci, 0;\n"
       << "L_lr: mul.wide.u32 %t1, %ci, 16; add.u64 %t2, %cpu, %t1; ld.global.v2.u64 {%t4, %t5}, [%t2];\n"
       << "  shl.b32 %w0, %ci, 4; add.u32 %soff, %sregs, %w0; st.shared.v2.u64 [%soff], {%t4, %t5};\n"
       << "  add.u32 %ci, %ci, 1; setp.lt.u32 %p0, %ci, 16; @%p0 bra L_lr;\n"
       << "  ld.global.u64 %pc,   [%cpu + " << offsetof(CpuState, pc) << "];\n"
       << "  ld.global.u32 %priv, [%cpu + " << offsetof(CpuState, priv) << "];\n"
       << "  ld.global.u64 %satp, [%cpu + " << offsetof(CpuState, satp) << "];\n"
       << "  ld.global.u64 %sst,  [%cpu + " << offsetof(CpuState, sstatus) << "];\n"
       << "  shr.u64 %t0, %satp, 60; cvt.u32.u64 %w_mode, %t0;\n"
       << "  and.b64 %satp_root, %satp, 17592186044415; shl.b64 %satp_root, %satp_root, 12;\n"
       << "  setp.eq.u32 %p_bare, %w_mode, 0; setp.eq.or.u32 %p_bare, %priv, " << PRIV_M << ", %p_bare;\n"
       << "  selp.u32 %bare_u32, 1, 0, %p_bare;\n"
       << "  and.b32 %w0, %priv, 3; cvt.u64.u32 %tlb_ctx, %w0; shl.b64 %tlb_ctx, %tlb_ctx, 2;\n"
       << "  and.b64 %t0, %sst, " << MSTATUS_SUM << "; setp.ne.u64 %p0, %t0, 0; selp.u64 %t0, 16, 0, %p0; or.b64 %tlb_ctx, %tlb_ctx, %t0;\n"
       << "  and.b64 %t0, %sst, " << MSTATUS_MXR << "; setp.ne.u64 %p0, %t0, 0; selp.u64 %t0, 32, 0, %p0; or.b64 %tlb_ctx, %tlb_ctx, %t0;\n"
       << "  mov.u64 %sp_vpg, 18446744073709551615; mov.u64 %sp_delta, 0; mov.u64 %tot_insns, 0; mov.u32 %chk, 0; mov.u32 %slot, 0;\n"
       // Pre-seed %sp_vpg / %sp_delta for (sp - 16) in BOTH Bare AND Sv39/Sv48 modes!
       << "  ld.shared.u64 %va, [%sregs + 16]; sub.u64 %va, %va, 16;\n"
       << "  mov.u32 %w_acc, 2; mov.u32 %w_ret, 0; bra L_dwk_walk;\n"
       << "L_dwret_0:\n"
       << "  setp.eq.u64 %p0, %w_tag, 2048; @%p0 bra L_d_init_ctx;\n"
       << "  and.b64 %t0, %w_tag, 1; setp.ne.u64 %p0, %t0, 0; @%p0 bra L_d_init_ctx;\n"
       << "  and.b64 %sp_vpg, %va, 18446744073709547520; mov.u64 %sp_delta, %w_delta;\n"
       // Store constant 112-byte context header ONCE into [%sregs + 256..367]!
       << "L_d_init_ctx:\n"
       << "  st.shared.v2.u64 [%sregs + 256], {%vm, %cpu};\n"
       << "  st.shared.v2.u64 [%sregs + 272], {%ram_bias, %rsz};\n"
       << "  st.shared.v2.u64 [%sregs + 288], {%sp_vpg, %sp_delta};\n"
       << "  shl.b32 %w0, %tlb_mask, 16; or.b32 %w0, %w0, %tlb_sbase; cvt.u64.u32 %t0, %w0;\n"
       << "  shl.b32 %w1, %priv, 8; or.b32 %w1, %w1, %w_mode;\n"
       << "  setp.eq.u32 %p0, %simt, 0; setp.lt.and.u32 %p0, %vslot, " << PRED_MAX_SLOTS << ", %p0;\n"
       << "  mov.u32 %w2, s_pred; mad.lo.u32 %w2, %vslot, " << PRED_SLOT_BYTES << ", %w2;\n"
       << "  shr.u32 %w2, %w2, 4; add.u32 %w2, %w2, 1; selp.u32 %w2, %w2, 0, %p0; shl.b32 %w2, %w2, 16; or.b32 %w1, %w1, %w2;\n"
       << "  cvt.u64.u32 %t1, %w1; shl.b64 %t1, %t1, 32; or.b64 %t0, %t0, %t1;\n"
       << "  st.shared.v2.u64 [%sregs + 304], {%tlb_ctx, %t0};\n"
       << "  cvt.u64.u32 %t0, %jep; cvt.u64.u32 %t1, %tep; shl.b64 %t1, %t1, 32; or.b64 %t0, %t0, %t1;\n"
       << "  st.shared.v2.u64 [%sregs + 320], {%jtbl, %t0};\n"
       << "  st.shared.v2.u64 [%sregs + 336], {%satp_root, %sst};\n"
       << "  st.shared.v2.u64 [%sregs + 352], {%bmap, %ram};\n"
       << "  shl.b32 %bare_u32, %bare_u32, 31;\n";
    if (enable_wt) {
        // Pack WT enable (simt == 0) into bit 30 of %bare_u32!
        ss << "  setp.eq.u32 %p0, %simt, 0; @%p0 or.b32 %bare_u32, %bare_u32, " << WT_REQ_BIT << ";\n";
    }
    ss << "\n";

    // Main Dispatcher Loop (ONLY lean state live across call.uni!)
    ss << "L_d_loop:\n"
       << "  setp.ne.u32 %p0, %slot, 0; @%p0 bra L_d_dispatch_slot;\n"
       << "L_d_lookup:\n"
       << "  setp.lt.s32 %p_bare, %bare_u32, 0;\n"
       << "  @%p_bare mov.u64 %t4, %pc; @%p_bare bra L_d_lookup_phys;\n"
       // Reload lightweight TLB ctx for Sv39/Sv48 I-TLB translation
       << "  ld.shared.v2.u64 {%tlb_ctx, %t0}, [%sregs + 304];\n"
       << "  cvt.u32.u64 %w0, %t0; and.b32 %tlb_sbase, %w0, 65535; shr.u32 %tlb_mask, %w0, 16;\n"
       << "  and.b64 %vpg, %pc, 18446744073709547520; or.b64 %vpg_ctx, %vpg, %tlb_ctx;\n"
       << "  cvt.u32.u64 %w0, %pc; shr.u32 %w0, %w0, 12; shr.u32 %w1, %w0, 11; xor.b32 %w0, %w0, %w1; and.b32 %w0, %w0, %tlb_mask;\n"
       << "  shl.b32 %soff, %w0, 4; add.u32 %soff, %tlb_sbase, %soff;\n"
       << "  ld.shared.v2.u64 {%tag, %delta}, [%soff];\n"
       << "  and.b64 %chk64, %tag, 18446744073709551550; setp.ne.u64 %p0, %chk64, %vpg_ctx; @%p0 bra L_d_itlb_miss;\n"
       << "  ld.shared.u64 %ram_bias, [%sregs + 272];\n"
       << "  add.u64 %t4, %pc, %delta; sub.u64 %t4, %t4, %ram_bias;\n"
       << "  bra L_d_lookup_phys;\n"
       << "L_d_itlb_miss:\n"
       << "  ld.shared.v2.u64 {%vm, %cpu},        [%sregs + 256];\n"
       << "  ld.shared.v2.u64 {%ram_bias, %rsz},  [%sregs + 272];\n"
       << "  shr.u64 %t1, %t0, 32; cvt.u32.u64 %w1, %t1; and.b32 %w_mode, %w1, 255; shr.u32 %priv, %w1, 8; and.b32 %priv, %priv, 255;\n"
       << "  ld.shared.v2.u64 {%satp_root, %sst}, [%sregs + 336];\n"
       << "  ld.shared.v2.u64 {%bmap, %ram},      [%sregs + 352];\n"
       << "  mov.u64 %va, %pc; mov.u32 %w_acc, 0; mov.u32 %w_ret, 1; bra L_dwk_walk;\n"
       << "L_dwret_1:\n"
       << "  setp.eq.u64 %p0, %w_tag, 2048; @%p0 bra " << bail_lbl << ";\n"
       << "  add.u64 %t4, %pc, %w_delta; sub.u64 %t4, %t4, %ram_bias;\n"
       << "L_d_lookup_phys:\n"
       << "  sub.u64 %t0, %t4, " << PHYS_RAM_BASE << ";\n"
       << "  shr.u64 %t1, %t0, 1; shr.u64 %t2, %t0, 12; xor.b64 %t1, %t1, %t2;\n"
       << "  cvt.u32.u64 %w0, %t1; and.b32 %w0, %w0, " << SMEM_HT_MASK << ";\n"
       << "  mov.u32 %w1, s_dyn; add.u32 %w1, %w1, " << s_ht_off << ";\n"
       << "  shl.b32 %soff, %w0, 3; add.u32 %soff, %w1, %soff;\n"
       << "  ld.shared.u64 %t3, [%soff];\n"
       << "  shr.u64 %t5, %t3, 16; setp.eq.u64 %p0, %t5, %t0; @%p0 bra L_d_ht_hit;\n"
       << "  add.u32 %w0, %w0, 1; and.b32 %w0, %w0, " << SMEM_HT_MASK << ";\n"
       << "  shl.b32 %soff, %w0, 3; add.u32 %soff, %w1, %soff;\n"
       << "  ld.shared.u64 %t3, [%soff];\n"
       << "  shr.u64 %t5, %t3, 16; setp.ne.u64 %p0, %t5, %t0; @%p0 bra L_d_vram;\n"
       << "L_d_ht_hit:\n"
       << "  cvt.u32.u64 %slot, %t3; and.b32 %slot, %slot, 65535;\n"
       << "  setp.ne.u32 %p0, %slot, 0; @%p0 bra L_d_dispatch_slot;\n"
       << "L_d_vram:\n"
       << "  ld.shared.v2.u64 {%t5, %t6}, [%sregs + 320]; cvt.u32.u64 %w2, %t6;\n"
       << "  ld.shared.u64 %t1, [%sregs + 256]; ld.global.u32 %w0, [%t1 + " << offsetof(VmState, jit_hash_mask) << "]; cvt.u64.u32 %t1, %w0;\n"
       << "  shr.u64 %t0, %t4, 1; and.b64 %t0, %t0, %t1;\n"
       << "  mul.lo.u64 %t0, %t0, " << sizeof(JitSlot) << "; add.u64 %t0, %t5, %t0;\n"
       << "  ld.global.u64 %t1, [%t0 + " << offsetof(JitSlot, phys_pc) << "]; setp.ne.u64 %p0, %t1, %t4; @%p0 bra L_d_miss_prof;\n"
       << "  ld.global.u32 %w0, [%t0 + " << offsetof(JitSlot, epoch) << "]; setp.ne.u32 %p0, %w0, %w2; @%p0 bra L_exit;\n"
       << "  ld.global.u32 %slot, [%t0 + " << offsetof(JitSlot, block_id) << "]; setp.eq.u32 %p0, %slot, 0; @%p0 bra L_d_miss_prof;\n"
       // Install VRAM d_jit_table overflow hit into per-vCPU 4-way SMEM BTB!
       << "  ld.shared.u64 %t1, [%sregs + 312]; shr.u64 %t1, %t1, 48; cvt.u32.u64 %w1, %t1;\n"
       << "  setp.eq.u32 %p0, %w1, 0; @%p0 bra L_d_dispatch_slot;\n"
       << "  sub.u32 %w1, %w1, 1; shl.b32 %w1, %w1, 4;\n"
       << "  cvt.u32.u64 %w0, %pc; shr.u32 %w2, %w0, 2; shr.u32 %w3, %w0, 10; xor.b32 %w2, %w2, %w3; and.b32 %w2, %w2, 7;\n"
       << "  and.b32 %w3, %chk, 3; shl.b32 %soff, %w2, 5; shl.b32 %w3, %w3, 3; add.u32 %soff, %soff, %w3; add.u32 %soff, %soff, %w1;\n"
       << "  shl.b64 %t0, %pc, 16; cvt.u64.u32 %t2, %slot; or.b64 %t0, %t0, %t2;\n"
       << "  st.shared.u64 [%soff + " << PRED_BTB_OFF << "], %t0;\n"
       << "L_d_dispatch_slot:\n"
       << "  add.u32 %chk, %chk, 1; and.b32 %w0, %chk, 255; setp.ne.u32 %p0, %w0, 0; @%p0 bra L_d_go;\n"
       << "  ld.shared.v2.u64 {%t0, %t6}, [%sregs + 256];\n"
       << "  ld.global.u32 %w0, [%t0 + " << offsetof(VmState, stop_gpu) << "];\n";
    if (use_mk) {
        ss << "  ld.global.u32 %w1, [%t0 + " << offsetof(VmState, jit_swap_gpu) << "]; or.b32 %w0, %w0, %w1;\n"
           << "  setp.ne.u32 %p0, %w0, 0; @%p0 bra L_exit;\n"
           << "  ld.global.u32 %w0, [%t0 + " << offsetof(VmState, jit_irq_wake) << "]; setp.ne.u32 %p0, %w0, 0; @%p0 bra " << bail_lbl << ";\n";
    } else {
        ss << "  ld.global.u32 %w1, [%t0 + " << offsetof(VmState, jit_irq_wake) << "]; or.b32 %w0, %w0, %w1;\n"
           << "  setp.ne.u32 %p0, %w0, 0; @%p0 bra L_exit;\n";
    }
    ss << "  ld.shared.u64 %t1, [%sregs + 328]; cvt.u32.u64 %w2, %t1; shr.u64 %t1, %t1, 32; cvt.u32.u64 %w3, %t1;\n"
       << "  ld.global.u32 %w0, [%t0 + " << offsetof(VmState, jit_epoch) << "]; setp.ne.u32 %p0, %w0, %w2; @%p0 bra L_exit;\n"
       << "  ld.global.u32 %w0, [%t0 + " << offsetof(VmState, tlb_epoch) << "]; setp.ne.u32 %p0, %w0, %w3; @%p0 bra " << bail_lbl << ";\n"
       // Periodic RISC-V S-mode / U-mode interrupt & timer check!
       << "  ld.shared.u64 %t1, [%sregs + 312]; shr.u64 %t1, %t1, 40; cvt.u32.u64 %w2, %t1; and.b32 %w2, %w2, 255;\n"
       << "  setp.eq.u32 %p0, %w2, " << PRIV_M << "; @%p0 bra L_d_go;\n"
       << "  ld.shared.u64 %t2, [%sregs + 344]; and.b64 %t2, %t2, " << MSTATUS_SIE << "; setp.ne.u64 %p0, %t2, 0;\n"
       << "  setp.eq.or.u32 %p0, %w2, 0, %p0; @!%p0 bra L_d_go;\n"
       << "  ld.global.u64 %t1, [%t6 + " << offsetof(CpuState, sie) << "]; setp.eq.u64 %p0, %t1, 0; @%p0 bra L_d_go;\n"
       << "  ld.global.u32 %w0, [%t6 + " << offsetof(CpuState, pending_sip) << "]; cvt.u64.u32 %t2, %w0;\n"
       << "  and.b64 %t2, %t2, %t1; setp.ne.u64 %p0, %t2, 0; @%p0 bra " << bail_lbl << ";\n"
       << "  and.b64 %t2, %t1, " << IRQ_BIT_STIP << "; setp.eq.u64 %p0, %t2, 0; @%p0 bra L_d_go;\n"
       << "  ld.global.u64 %t3, [%t6 + " << offsetof(CpuState, stimecmp) << "];\n"
       << "  mov.u64 %t4, %globaltimer; ld.global.u64 %t5, [%t0 + " << offsetof(VmState, boot_globaltimer_ns) << "];\n"
       << "  sub.u64 %t4, %t4, %t5; ld.global.u32 %w0, [%t0 + " << offsetof(VmState, time_shift) << "]; shr.u64 %t4, %t4, %w0;\n"
       << "  ld.global.u64 %t5, [%t0 + " << offsetof(VmState, time_warp_ticks) << "]; add.u64 %t4, %t4, %t5;\n"
       << "  setp.ge.u64 %p0, %t4, %t3; @%p0 bra " << bail_lbl << ";\n"
       << "L_d_go:\n"
       << "  shr.u32 %sid, %slot, 7; and.b32 %ljt, %slot, 127; sub.u32 %ljt, %ljt, 1;\n"
       << "  setp.ge.u32 %p0, %sid, " << num_shards << "; @%p0 bra " << bail_lbl << ";\n"
       << "  ld.param.u64 %t0, [p_valid_0];\n";
    if (num_shards > 64u) {
        uint32_t max_w = (num_shards - 1u) >> 6;
        ss << "  shr.u32 %w1, %sid, 6;\n";
        for (uint32_t k = 1u; k <= max_w && k < MACRO_VALID_MASK_WORDS; ++k) {
            if (k == max_w) ss << "  setp.ge.u32 %p0, %w1, " << k << "; @%p0 ld.param.u64 %t0, [p_valid_" << k << "];\n";
            else            ss << "  setp.eq.u32 %p0, %w1, " << k << "; @%p0 ld.param.u64 %t0, [p_valid_" << k << "];\n";
        }
    }
    ss << "  and.b32 %w0, %sid, 63; shr.u64 %t0, %t0, %w0; and.b64 %t0, %t0, 1;\n"
       << "  setp.eq.u64 %p0, %t0, 0; @%p0 bra " << bail_lbl << ";\n"
       << "L_djt: .branchtargets ";
    for (uint32_t s = 0; s < num_shards; ++s) {
        if (s > 0) ss << ", ";
        if (shard_linked(s)) ss << "L_c_" << s;
        else                 ss << bail_lbl;
    }
    ss << ";\n  brx.idx %sid, L_djt;\n";

    for (uint32_t s = 0; s < num_shards; ++s) {
        if (!shard_linked(s)) continue;
        ss << "L_c_" << s << ": {\n"
           << "  .param .u64 a0; .param .u32 a1; .param .u32 a2; .param .u32 a3; .param .u64 r0;\n"
           << "  or.b32 %w1, %ljt, %bare_u32;\n"
           << "  st.param.u64 [a0], %pc; st.param.u32 [a1], %w1; st.param.u32 [a2], %rem; st.param.u32 [a3], %sregs;\n"
           << "  call.uni (r0), macro_shard_" << s << ", (a0, a1, a2, a3);\n"
           << "  ld.param.u64 %t7, [r0];\n"
           << "} bra L_d_after;\n";
    }

    ss << "L_d_after:\n"
       << "  ld.shared.u64 %pc, [%sregs + 0];\n"
       << "  cvt.u32.u64 %w0, %t7; shr.u64 %t6, %t7, 32; cvt.u32.u64 %slot, %t6;\n"
       << "  and.b32 %ins, %w0, 1073741823; shr.u32 %bail, %w0, 31;\n"
       << "  cvt.u64.u32 %t0, %ins; add.u64 %tot_insns, %tot_insns, %t0;\n";
    if (enable_wt) {
        ss << "  and.b32 %w1, %w0, " << WT_REQ_BIT << "; setp.ne.u32 %p0, %w1, 0; @%p0 bra L_wt_exec;\n";
    }
    ss << "  setp.ge.u32 %p0, %ins, %rem; @%p0 bra L_exit;\n"
       << "  sub.u32 %rem, %rem, %ins;\n"
       << "  setp.ne.u32 %p0, %bail, 0; @%p0 bra " << bail_lbl << ";\n"
       << "  bra L_d_loop;\n";
    if (enable_wt) {
        // After L_wt_exec finishes, clamp %rem >= 1 so commit block executes cleanly!
        ss << "L_d_wt_resume:\n"
           << "  setp.ge.u32 %p0, %ins, %rem;\n"
           << "  sub.u32 %w0, %rem, %ins; selp.u32 %rem, 1, %w0, %p0;\n"
           << "  bra L_d_loop;\n";
    }
    ss << "\n";

    if (enable_wt) {
        emit_wt_worker_engine_ptx(ss, true, 0, cfg.use_warp_turbo2, enable_rvv);
    }

    // Inline Dispatcher Sv39/Sv48/Bare/FB Page-Table Walker (2 return targets: prologue SP + I-TLB!)
    emit_inline_tlb_walker_body(ss, "L_dwk_");
    ss << "  setp.eq.u32 %p0, %w_ret, 0; @%p0 bra L_dwret_0;\n"
       << "  bra L_dwret_1;\n\n";

    // Cold JIT-dispatch miss profiler: submits true entry PC %t4 on indirect-call misses, then enters bail_lbl ( Megakernel or L_exit)!
    ss << "L_d_miss_prof:\n"
       << "  setp.eq.u64 %p0, %tot_insns, 0; @%p0 bra " << bail_lbl << ";\n"
       << "  ld.shared.u64 %t5, [%sregs + 256];\n"
       << "  ld.global.u64 %t0, [%t5 + " << offsetof(VmState, prof_counts) << "]; setp.eq.u64 %p0, %t0, 0; @%p0 bra " << bail_lbl << ";\n"
       << "  ld.global.u32 %w0, [%t5 + " << offsetof(VmState, jit_hash_mask) << "]; cvt.u64.u32 %t2, %w0;\n"
       << "  shr.u64 %t1, %t4, 1; and.b64 %t1, %t1, %t2; shl.b64 %t1, %t1, 2; add.u64 %t0, %t0, %t1;\n"
       << "  atom.global.add.u32 %w0, [%t0], 1; add.u32 %w0, %w0, 1;\n"
       << "  ld.global.u32 %w1, [%t5 + " << offsetof(VmState, jit_hot_thresh) << "];\n"
       << "  setp.eq.u32 %p0, %w0, %w1; setp.gt.u32 %p1, %w0, %w1; and.b32 %w2, %w0, 4095; setp.eq.and.u32 %p1, %w2, 0, %p1;\n"
       << "  or.pred %p0, %p0, %p1; @!%p0 bra " << bail_lbl << ";\n"
       << "  ld.global.u64 %t2, [%t5 + " << offsetof(VmState, bridge) << "]; setp.eq.u64 %p0, %t2, 0; @%p0 bra " << bail_lbl << ";\n"
       << "  add.u64 %t3, %t2, " << offsetof(HostBridge, hot_queue_tail) << ";\n"
       << "  atom.sys.global.add.u32 %w1, [%t3], 1;\n"
       << "  ld.global.cv.u32 %w2, [%t2 + " << offsetof(HostBridge, hot_queue_head) << "];\n"
       << "  sub.u32 %w3, %w1, %w2; setp.ge.u32 %p0, %w3, " << (HOT_QUEUE_SIZE - 1u) << "; @%p0 bra " << bail_lbl << ";\n"
       << "  and.b32 %w1, %w1, " << (HOT_QUEUE_SIZE - 1u) << "; mul.wide.u32 %t1, %w1, 8;\n"
       << "  add.u64 %t1, %t2, %t1; st.global.wt.u64 [%t1 + " << offsetof(HostBridge, hot_queue_pcs) << "], %t4;\n"
       << "  membar.sys;\n";
    if (!use_mk) ss << "  bra L_exit;\n\n";

    // Zero-Flush In-Kernel Persistent Megakernel Fallback Trampoline (MIMD only!)
    if (use_mk) {
        ss << "L_mk_call:\n"
           << "  setp.ne.u32 %p0, %simt, 0; @%p0 bra L_exit;\n"
           << "  ld.shared.v2.u64 {%vm, %cpu}, [%sregs + 256];\n"
           << "  ld.global.u32 %w0, [%vm + " << offsetof(VmState, stop_gpu) << "];\n"
           << "  ld.global.u32 %w1, [%vm + " << offsetof(VmState, jit_swap_gpu) << "]; or.b32 %w0, %w0, %w1;\n"
           << "  setp.ne.u32 %p0, %w0, 0; @%p0 bra L_exit;\n"
           << "  ld.shared.u64 %t0, [%sregs + 312];\n"
           << "  cvt.u32.u64 %w0, %t0; and.b32 %tlb_sbase, %w0, 65535; shr.u32 %tlb_mask, %w0, 16;\n"
           << "  {\n"
           << "    .param .u64 m0; .param .u64 m1; .param .u32 m2; .param .u32 m3; .param .u32 m4; .param .u64 m5; .param .u32 m6;\n"
           << "    .param .u64 mr0;\n"
           << "    st.param.u64 [m0], %vm; st.param.u64 [m1], %cpu;\n"
           << "    st.param.u32 [m2], %sregs; st.param.u32 [m3], %tlb_sbase; st.param.u32 [m4], %tlb_mask;\n"
           << "    st.param.u64 [m5], %pc; st.param.u32 [m6], %rem;\n"
           << "    call.uni (mr0), __apex_megakernel_fallback, (m0, m1, m2, m3, m4, m5, m6);\n"
           << "    ld.param.u64 %t7, [mr0];\n"
           << "  }\n"
           << "  ld.shared.u64 %pc, [%sregs + 0];\n"
           << "  cvt.u32.u64 %w0, %t7; shr.u64 %t6, %t7, 32; cvt.u32.u64 %slot, %t6;\n"
           << "  and.b32 %ins, %w0, 1073741823; shr.u32 %w1, %w0, 30;\n"
           << "  setp.eq.u32 %p0, %w1, 0; @%p0 bra L_exit;\n"
           << "  setp.ge.u32 %p0, %ins, %rem; @%p0 bra L_exit;\n"
           << "  sub.u32 %rem, %rem, %ins;\n"
           // [P2-A + P2-E] Invalidate per-warp s_pred (16-entry RAS + 4-way BTB) after Megakernel fallback!
           << "  ld.shared.u64 %t0, [%sregs + 312]; shr.u64 %t1, %t0, 48; cvt.u32.u64 %w2, %t1;\n"
           << "  setp.eq.u32 %p0, %w2, 0; @%p0 bra L_mk_sp_dn;\n"
           << "  sub.u32 %w2, %w2, 1; shl.b32 %w2, %w2, 4;\n"
           << "  st.shared.u64 [%w2 + 0], %rz; mov.u32 %w3, 0;\n"
           << "L_mk_sp_lp:\n"
           << "  add.u32 %soff, %w2, %w3; st.shared.v2.u64 [%soff + " << PRED_BTB_OFF << "], {%rz, %rz};\n"
           << "  add.u32 %w3, %w3, 16; setp.lt.u32 %p0, %w3, " << PRED_BTB_BYTES << "; @%p0 bra L_mk_sp_lp;\n"
           << "L_mk_sp_dn:\n"
           << "  setp.eq.u32 %p0, %w1, 1; @%p0 bra L_d_loop;\n"
           // MK_ACTION_RELOAD_CTX_RESUME_JIT (%w1 == 2): refresh priv/satp/sstatus/tep in [%sregs + 288..351] (preserving bits [63:48] spred & bits [31:0] tlb_mask|tlb_sbase)!
           << "  ld.shared.v2.u64 {%vm, %cpu}, [%sregs + 256];\n"
           << "  ld.global.u32 %tep,  [%vm + " << offsetof(VmState, tlb_epoch) << "];\n"
           << "  ld.global.u32 %jep,  [%vm + " << offsetof(VmState, jit_epoch) << "];\n"
           << "  ld.global.u32 %priv, [%cpu + " << offsetof(CpuState, priv) << "];\n"
           << "  ld.global.u64 %satp, [%cpu + " << offsetof(CpuState, satp) << "];\n"
           << "  ld.global.u64 %sst,  [%cpu + " << offsetof(CpuState, sstatus) << "];\n"
           << "  shr.u64 %t0, %satp, 60; cvt.u32.u64 %w_mode, %t0;\n"
           << "  and.b64 %satp_root, %satp, 17592186044415; shl.b64 %satp_root, %satp_root, 12;\n"
           << "  setp.eq.u32 %p_bare, %w_mode, 0; setp.eq.or.u32 %p_bare, %priv, " << PRIV_M << ", %p_bare;\n"
           << "  selp.u32 %w2, 2147483648, 0, %p_bare;\n"
           << "  and.b32 %bare_u32, %bare_u32, 2147483647; or.b32 %bare_u32, %bare_u32, %w2;\n"
           << "  and.b32 %w0, %priv, 3; cvt.u64.u32 %tlb_ctx, %w0; shl.b64 %tlb_ctx, %tlb_ctx, 2;\n"
           << "  and.b64 %t0, %sst, " << MSTATUS_SUM << "; setp.ne.u64 %p0, %t0, 0; selp.u64 %t0, 16, 0, %p0; or.b64 %tlb_ctx, %tlb_ctx, %t0;\n"
           << "  and.b64 %t0, %sst, " << MSTATUS_MXR << "; setp.ne.u64 %p0, %t0, 0; selp.u64 %t0, 32, 0, %p0; or.b64 %tlb_ctx, %tlb_ctx, %t0;\n"
           << "  mov.u64 %sp_vpg, 18446744073709551615; mov.u64 %sp_delta, 0;\n"
           << "  st.shared.v2.u64 [%sregs + 288], {%sp_vpg, %sp_delta};\n"
           << "  ld.shared.u64 %t0, [%sregs + 312]; and.b64 %t0, %t0, " << 0xFFFF0000FFFFFFFFULL << ";\n"
           << "  and.b32 %w1, %priv, 255; shl.b32 %w1, %w1, 8; or.b32 %w1, %w1, %w_mode; cvt.u64.u32 %t1, %w1; shl.b64 %t1, %t1, 32; or.b64 %t0, %t0, %t1;\n"
           << "  st.shared.v2.u64 [%sregs + 304], {%tlb_ctx, %t0};\n"
           << "  cvt.u64.u32 %t0, %jep; cvt.u64.u32 %t1, %tep; shl.b64 %t1, %t1, 32; or.b64 %t0, %t0, %t1;\n"
           << "  st.shared.u64 [%sregs + 328], %t0;\n"
           << "  st.shared.v2.u64 [%sregs + 336], {%satp_root, %sst};\n"
           << "  bra L_d_loop;\n\n";
    }

    ss << "L_exit:\n"
       << "  ld.shared.u64 %t6, [%sregs + 264];\n"
       << "  mov.u32 %ci, 0;\n"
       << "L_sr: mul.wide.u32 %t1, %ci, 16; add.u64 %t2, %t6, %t1;\n"
       << "  shl.b32 %w0, %ci, 4; add.u32 %soff, %sregs, %w0; ld.shared.v2.u64 {%t4, %t5}, [%soff];\n"
       << "  setp.eq.u32 %p0, %ci, 0; @%p0 mov.u64 %t4, 0;\n"
       << "  st.global.v2.u64 [%t2], {%t4, %t5};\n"
       << "  add.u32 %ci, %ci, 1; setp.lt.u32 %p0, %ci, 16; @%p0 bra L_sr;\n"
       << "  st.global.u64 [%t6 + " << offsetof(CpuState, pc) << "], %pc;\n"
       << "  ld.global.u64 %t0, [%t6 + " << offsetof(CpuState, instret)   << "]; add.u64 %t0, %t0, %tot_insns; st.global.u64 [%t6 + " << offsetof(CpuState, instret)   << "], %t0;\n"
       << "  ld.global.u64 %t0, [%t6 + " << offsetof(CpuState, cycles)    << "]; add.u64 %t0, %t0, %tot_insns; st.global.u64 [%t6 + " << offsetof(CpuState, cycles)    << "], %t0;\n"
       << "  ld.global.u64 %t0, [%t6 + " << offsetof(CpuState, jit_insts) << "]; add.u64 %t0, %t0, %tot_insns; st.global.u64 [%t6 + " << offsetof(CpuState, jit_insts) << "], %t0;\n";
    if (enable_wt) {
        // Wake parked lanes 1..31 with cmd=0 so they exit cleanly!
        ss << "  and.b32 %w0, %bare_u32, " << WT_REQ_BIT << "; setp.ne.u32 %p0, %w0, 0;\n"
           << "  @%p0 st.shared.u64 [%wtbase + 0], %rz;\n"
           << "  @%p0 bar.warp.sync 0xffffffff;\n";
    }
    ss << "L_eret:\n";
    if (cfg.use_helper_warp) {
        // Always gate s_done atomic on %lane == 0 since all 32 MIMD lanes reach L_eret uniformly!
        ss << "  ld.param.u32 %w0, [p_use_helper]; ld.param.u32 %w1, [p_simt_mode]; mov.u32 %w2, %ctaid.x;\n"
           << "  setp.ne.u32 %p0, %w0, 0; setp.eq.and.u32 %p0, %w2, 0, %p0; setp.eq.and.u32 %p0, %w1, 0, %p0;\n"
           << "  setp.eq.and.u32 %p0, %lane, 0, %p0;\n"
           << "  mov.u32 %w3, s_dyn; add.u32 %w3, %w3, " << s_done_off << ";\n"
           << "  @%p0 atom.shared.add.u32 %w0, [%w3], 1;\n";
    }
    ss << "  ret;\n}\n";
    return ss.str();
}

// ============================================================================
// Compile ALL Macro-Shards + Dispatcher IN PARALLEL on Host CPU Threads + cuLink!
// ============================================================================
inline MacroCompileResult compile_apex_macro_sharded(
    const RegionInfo& reg,
    const ApexEmitConfig& cfg,
    uint32_t target_blocks_per_shard = 80,
    uint32_t max_vcpus_per_cta = 32,
    bool allow_fp32_native = false,
    uint32_t max_insns_per_shard = 0,
    bool defer_link = false,
    const std::atomic<bool>* cancel_flag = nullptr)
{
    MacroCompileResult out;
    auto t0 = std::chrono::steady_clock::now();

    auto shards = partition_into_macro_shards(reg, target_blocks_per_shard, 0, max_insns_per_shard);
    out.num_shards = (uint32_t)shards.size();
    out.num_dispatch_slots = (uint32_t)shards.size();
    for (uint32_t s = 0; s < (uint32_t)shards.size(); ++s) {
        if (s < 512u) out.valid_mask[s >> 6] |= (1ULL << (s & 63u));
    }

    std::unordered_map<uint64_t, uint32_t> global_pc_to_slot;
    out.smem_ht_image.assign(SMEM_HT_SIZE, 0ULL);

    // 2-pass prioritized 2-way SMEM s_ht population (indirect entries & seeds first!)
    for (const auto& sh : shards) {
        for (size_t lj = 0; lj < sh.local_jt_bids.size(); ++lj) {
            uint32_t gbid = sh.block_ids[sh.local_jt_bids[lj]];
            uint64_t ppc  = reg.blocks[gbid].start_pc;
            uint32_t packed = (sh.shard_id << MACRO_SLOT_SHIFT) | (uint32_t)(lj + 1u);
            global_pc_to_slot[ppc] = packed;
            out.jit_table_entries.emplace_back(ppc, packed);
        }
    }
    for (int pass = 0; pass < 2; ++pass) {
        for (const auto& sh : shards) {
            for (size_t lj = 0; lj < sh.local_jt_bids.size(); ++lj) {
                uint32_t gbid = sh.block_ids[sh.local_jt_bids[lj]];
                const auto& bb = reg.blocks[gbid];
                bool is_ind = bb.is_indirect_entry || bb.is_seed;
                if ((pass == 0 && !is_ind) || (pass == 1 && is_ind)) continue;
                uint64_t off = bb.start_pc - PHYS_RAM_BASE;
                uint32_t packed = (sh.shard_id << MACRO_SLOT_SHIFT) | (uint32_t)(lj + 1u);
                uint32_t h = (uint32_t)(((off >> 1) ^ (off >> 12)) & SMEM_HT_MASK);
                if (out.smem_ht_image[h] == 0ULL) {
                    out.smem_ht_image[h] = (off << 16) | (uint64_t)packed;
                } else if (out.smem_ht_image[(h + 1u) & SMEM_HT_MASK] == 0ULL) {
                    out.smem_ht_image[(h + 1u) & SMEM_HT_MASK] = (off << 16) | (uint64_t)packed;
                }
            }
        }
    }

    const uint32_t s_ht_off   = cfg.smem_tlb_bytes;
    const uint32_t s_regs_off = s_ht_off + SMEM_HT_SIZE * 8u;
    const uint32_t s_done_off = s_regs_off + max_vcpus_per_cta * MACRO_SREGS_STRIDE;

    const WtRegionAnalysis wt = cfg.use_warp_turbo ? analyze_warp_turbo(reg, cfg.use_warp_turbo2) : WtRegionAnalysis{};
    const bool disp_rvv       = cfg.use_rvv_jit && reg.has_rvv_warp;
    const bool disp_wt        = wt.has_warp_turbo || disp_rvv;
    const size_t disp_idx = shards.size();

    std::vector<std::string> ptxs(shards.size() + 1);
    for (size_t s = 0; s < shards.size(); ++s) {
        ptxs[s] = emit_macro_shard_ptx(reg, shards[s], global_pc_to_slot, cfg, s_ht_off, &wt, allow_fp32_native);
    }
    ptxs[disp_idx] = emit_macro_dispatcher_ptx((uint32_t)shards.size(), cfg, s_ht_off, s_regs_off, s_done_off, disp_wt,
                                               nullptr, disp_rvv);

    auto t1 = std::chrono::steady_clock::now();
    out.emit_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();

    std::vector<std::vector<uint8_t>> cubins(ptxs.size());
    std::vector<int> regs(ptxs.size(), 0), spills(ptxs.size(), 0), stacks(ptxs.size(), 0);
    std::vector<std::string> errs(ptxs.size());

    std::string arch_opt = "--gpu-name=sm_" + std::to_string(cfg.sm_major) + std::to_string(cfg.sm_minor);
    std::string opt_lvl  = "--opt-level=" + std::to_string(cfg.ptx_opt_level);

    std::atomic<size_t> next_idx{0};
    size_t n_workers = std::min<size_t>(ptxs.size(), 16u);
    std::vector<std::thread> workers;
    workers.reserve(n_workers);
    for (size_t w = 0; w < n_workers; ++w) {
        workers.emplace_back([&]() {
            while (true) {
                if (cancel_flag && cancel_flag->load(std::memory_order_acquire)) break;
                size_t i = next_idx.fetch_add(1u, std::memory_order_relaxed);
                if (i >= ptxs.size()) break;
                apex::cache::CacheMeta cm{};
                if (apex::cache::lookup_cubin(ptxs[i], cfg.sm_major, cfg.sm_minor, cfg.ptx_opt_level,
                                              true, cfg.disable_opt_const, cubins[i], &cm, cfg.smp_coherent)) {
                    regs[i]   = cm.regs_used;
                    spills[i] = cm.spill_stores + cm.spill_loads;
                    stacks[i] = cm.stack_bytes;
                    continue;
                }
                PtxCompilePermit permit;
                if (cancel_flag && cancel_flag->load(std::memory_order_acquire)) break;
                if (apex::cache::lookup_cubin(ptxs[i], cfg.sm_major, cfg.sm_minor, cfg.ptx_opt_level,
                                              true, cfg.disable_opt_const, cubins[i], &cm, cfg.smp_coherent)) {
                    regs[i]   = cm.regs_used;
                    spills[i] = cm.spill_stores + cm.spill_loads;
                    stacks[i] = cm.stack_bytes;
                    continue;
                }
                std::vector<const char*> opts = { arch_opt.c_str(), opt_lvl.c_str(), "--compile-only", "--verbose" };
                if (cfg.disable_opt_const) opts.push_back("--disable-optimizer-constants");
                if (cfg.smp_coherent) {
                    opts.push_back("--def-load-cache=cg");
                    opts.push_back("--def-store-cache=cg");
                }
                nvPTXCompilerHandle comp = nullptr;
                if (nvPTXCompilerCreate(&comp, ptxs[i].size(), ptxs[i].c_str()) == NVPTXCOMPILE_SUCCESS) {
                    if (nvPTXCompilerCompile(comp, (int)opts.size(), opts.data()) == NVPTXCOMPILE_SUCCESS) {
                        size_t sz = 0; nvPTXCompilerGetCompiledProgramSize(comp, &sz);
                        cubins[i].resize(sz);
                        nvPTXCompilerGetCompiledProgram(comp, cubins[i].data());
                        size_t isz = 0; nvPTXCompilerGetInfoLogSize(comp, &isz);
                        int st_sp = 0, ld_sp = 0;
                        if (isz > 0) {
                            std::string ilog(isz, '\0');
                            nvPTXCompilerGetInfoLog(comp, &ilog[0]);
                            if (const char* p = std::strstr(ilog.c_str(), "Used ")) std::sscanf(p, "Used %d registers", &regs[i]);
                            if (const char* p = std::strstr(ilog.c_str(), "bytes stack frame")) {
                                const char* q = p;
                                while (q > ilog.c_str() && *(q - 1) == ' ') --q;
                                while (q > ilog.c_str() && *(q - 1) >= '0' && *(q - 1) <= '9') --q;
                                std::sscanf(q, "%d bytes stack frame", &stacks[i]);
                            }
                            if (const char* p = std::strstr(ilog.c_str(), "bytes spill stores")) {
                                const char* q = p;
                                while (q > ilog.c_str() && *(q - 1) == ' ') --q;
                                while (q > ilog.c_str() && *(q - 1) >= '0' && *(q - 1) <= '9') --q;
                                std::sscanf(q, "%d bytes spill stores, %d bytes spill loads", &st_sp, &ld_sp);
                                spills[i] = st_sp + ld_sp;
                            }
                        }
                        cm.regs_used    = regs[i];
                        cm.spill_stores = st_sp;
                        cm.spill_loads  = ld_sp;
                        cm.stack_bytes  = stacks[i];
                        apex::cache::store_cubin(ptxs[i], cfg.sm_major, cfg.sm_minor, cfg.ptx_opt_level,
                                                 true, cfg.disable_opt_const, cubins[i], cm, cfg.smp_coherent);
                    } else {
                        size_t lsz = 0; nvPTXCompilerGetErrorLogSize(comp, &lsz);
                        if (lsz > 0) { errs[i].resize(lsz); nvPTXCompilerGetErrorLog(comp, &errs[i][0]); }
                    }
                    nvPTXCompilerDestroy(&comp);
                }
            }
        });
    }
    for (auto& th : workers) th.join();
    if (cancel_flag && cancel_flag->load(std::memory_order_acquire)) {
        out.err = "Cancelled";
        return out;
    }

    auto t2 = std::chrono::steady_clock::now();
    out.par_comp_ms = std::chrono::duration<double, std::milli>(t2 - t1).count();

    for (size_t i = 0; i < cubins.size(); ++i) {
        if (cubins[i].empty()) {
            out.err = "Shard " + std::to_string(i) + " failed: " + errs[i];
            return out;
        }
        out.max_regs   = std::max(out.max_regs, regs[i]);
        out.max_spills = std::max(out.max_spills, spills[i]);
    }
    out.disp_regs  = regs[disp_idx];
    out.disp_stack = stacks[disp_idx];

    if (defer_link) {
        if (cfg.use_megakernel && !apex::megakernel::get_precompiled_cubin(cfg.sm_major, cfg.sm_minor, cfg.smp_coherent)) {
            out.err = "megakernel cubin not ready";
            return out;
        }
        out.deferred_parts.reserve(shards.size() + 1);
        out.deferred_parts.push_back(DeferredLinkPart{"dispatcher", std::move(cubins[disp_idx])});
        for (size_t s = 0; s < shards.size(); ++s) {
            char nm[64]; std::snprintf(nm, sizeof(nm), "macro_shard_%zu", s);
            out.deferred_parts.push_back(DeferredLinkPart{nm, std::move(cubins[s])});
        }
        out.deferred_add_mk = cfg.use_megakernel;
        out.ok = true;
        out.link_ms = 0.0;
        return out;
    }

    char link_err[4096] = {};
    CUjit_option lopts[2] = { CU_JIT_ERROR_LOG_BUFFER, CU_JIT_ERROR_LOG_BUFFER_SIZE_BYTES };
    void*        lvals[2] = { link_err, (void*)(size_t)sizeof(link_err) };
    CUlinkState ls = nullptr;
    CUresult lr = cuLinkCreate(2, lopts, lvals, &ls);
    if (lr == CUDA_SUCCESS) {
        lr = cuLinkAddData(ls, CU_JIT_INPUT_CUBIN, cubins[disp_idx].data(), cubins[disp_idx].size(), "dispatcher", 0, nullptr, nullptr);
        for (size_t s = 0; s < shards.size() && lr == CUDA_SUCCESS; ++s) {
            char nm[64]; std::snprintf(nm, sizeof(nm), "macro_shard_%zu", s);
            lr = cuLinkAddData(ls, CU_JIT_INPUT_CUBIN, cubins[s].data(), cubins[s].size(), nm, 0, nullptr, nullptr);
        }
        if (cfg.use_megakernel && lr == CUDA_SUCCESS) {
            const auto* mk = apex::megakernel::get_precompiled_cubin(cfg.sm_major, cfg.sm_minor, cfg.smp_coherent);
            if (mk && !mk->empty()) {
                lr = cuLinkAddData(ls, CU_JIT_INPUT_CUBIN, (void*)mk->data(), mk->size(), "megakernel_fallback", 0, nullptr, nullptr);
            } else {
                lr = CUDA_ERROR_NOT_READY;
            }
        }
        void* linked = nullptr; size_t lsz = 0;
        if (lr == CUDA_SUCCESS) lr = cuLinkComplete(ls, &linked, &lsz);
        if (lr == CUDA_SUCCESS && linked && lsz > 0) {
            out.linked_cubin.resize(lsz);
            std::memcpy(out.linked_cubin.data(), linked, lsz);
            out.ok = true;
        } else {
            out.err = std::string("cuLink failed: ") + link_err;
        }
        cuLinkDestroy(ls);
    }
    auto t3 = std::chrono::steady_clock::now();
    out.link_ms = std::chrono::duration<double, std::milli>(t3 - t2).count();
    return out;
}

// ============================================================================
// Incremental Macro-Shard Engine with Nursery Tail-Shard Compaction,
// Free-Slot Reuse (SMC Holes), and FIFO Window Recycling (ZERO full wipes!):
//   - Compiles ONLY brand-new / compacted nursery shards in parallel (~40-120 ms!)
//   - Reuses ALL previously compiled untouched shard CUBINs (0.0 ms!)
//   - Links dispatcher + all live cached_shards via cuLinkComplete (~5-15 ms!)
//   - Populates SMEM s_ht & d_jit_table in DESCENDING seq_id order (newest wins!)
// ============================================================================
struct CachedMacroShard {
    bool     occupied       = false;
    uint32_t shard_id       = 0;
    uint32_t num_blocks     = 0;
    uint64_t seq_id         = 0;
    bool     has_warp_turbo = false;
    bool     has_rvv        = false;
    bool     is_sealed      = false;
    uint8_t  div64_mask     = 0;
    std::vector<uint8_t> cubin;
    std::vector<std::pair<uint64_t, uint32_t>> slots; // (phys_pc, packed_slot)
    std::vector<uint8_t> slot_is_ind;                 // 1 if indirect entry or seed (Pass-0 s_ht priority!)
    std::vector<uint64_t> all_block_pcs;
    std::vector<uint64_t> all_insn_pcs;
    std::vector<uint64_t> seed_pcs;
    std::vector<uint64_t> pages;
    std::vector<uint64_t> subpages256;

    void clear_slot(uint32_t sid) {
        occupied       = false;
        shard_id       = sid;
        num_blocks     = 0;
        seq_id         = 0;
        has_warp_turbo = false;
        has_rvv        = false;
        is_sealed      = false;
        div64_mask     = 0;
        cubin.clear();
        slots.clear();
        slot_is_ind.clear();
        all_block_pcs.clear();
        all_insn_pcs.clear();
        seed_pcs.clear();
        pages.clear();
        subpages256.clear();
    }
};

inline MacroCompileResult compile_append_macro_shards(
    const RegionInfo& new_reg,
    std::vector<CachedMacroShard>& cached_shards,
    uint64_t& next_seq_id,
    const ApexEmitConfig& cfg,
    uint32_t target_blocks_per_shard = 256,
    uint32_t max_vcpus_per_cta = 4,
    int32_t replace_sid = -1,
    std::vector<CachedMacroShard>* out_fifo_evicted = nullptr,
    bool defer_link = false,
    const std::atomic<bool>* cancel_flag = nullptr)
{
    MacroCompileResult out;
    auto t0 = std::chrono::steady_clock::now();

    auto new_shards = partition_into_macro_shards(new_reg, target_blocks_per_shard, 0, 850u);
    if (new_shards.empty()) {
        out.err = "No blocks to partition into macro shards";
        return out;
    }

    // Assign shard_ids:
    //   1) replace_sid first (in-place Nursery Tail-Shard Compaction!)
    //   2) Any unoccupied holes (from per-shard SMC eviction or prior FIFO window)
    //   3) Fresh slots up to MAX_MACRO_SHARDS (126)
    //   4) If all 126 slots are occupied, evict FIFO_EVICT_WINDOW oldest shards (NEVER full clear!)
    std::vector<uint32_t> assigned_sids;
    assigned_sids.reserve(new_shards.size());
    std::vector<uint32_t> fifo_evict_sids;

    if (replace_sid >= 0 && (size_t)replace_sid < cached_shards.size()) {
        assigned_sids.push_back((uint32_t)replace_sid);
    }
    for (uint32_t s = 0; s < (uint32_t)cached_shards.size() && assigned_sids.size() < new_shards.size(); ++s) {
        if (!cached_shards[s].occupied && (int32_t)s != replace_sid) {
            assigned_sids.push_back(s);
        }
    }
    uint32_t next_append_sid = (uint32_t)cached_shards.size();
    while (assigned_sids.size() < new_shards.size() && next_append_sid < MAX_MACRO_SHARDS) {
        assigned_sids.push_back(next_append_sid++);
    }
    if (assigned_sids.size() < new_shards.size()) {
        size_t need = new_shards.size() - assigned_sids.size();
        size_t ev_target = std::max<size_t>(FIFO_EVICT_WINDOW, need);
        std::vector<std::pair<uint64_t, uint32_t>> cand;
        cand.reserve(cached_shards.size());
        for (uint32_t s = 0; s < (uint32_t)cached_shards.size(); ++s) {
            if (cached_shards[s].occupied && (int32_t)s != replace_sid) {
                cand.emplace_back(cached_shards[s].seq_id, s);
            }
        }
        std::sort(cand.begin(), cand.end()); // smallest seq_id (oldest) first
        size_t take = std::min(ev_target, cand.size());
        for (size_t i = 0; i < take; ++i) {
            fifo_evict_sids.push_back(cand[i].second);
            if (assigned_sids.size() < new_shards.size()) {
                assigned_sids.push_back(cand[i].second);
            }
        }
    }
    if (assigned_sids.size() < new_shards.size()) {
        new_shards.resize(assigned_sids.size());
    }
    if (new_shards.empty()) {
        out.err = "No shard slots available";
        return out;
    }

    std::unordered_map<uint64_t, uint32_t> empty_global_map;
    std::vector<std::vector<std::pair<uint64_t, uint32_t>>> new_slots(new_shards.size());
    std::vector<std::vector<uint8_t>> new_slot_ind(new_shards.size());
    for (size_t s = 0; s < new_shards.size(); ++s) {
        new_shards[s].shard_id = assigned_sids[s];
        const auto& sh = new_shards[s];
        new_slots[s].reserve(sh.local_jt_bids.size());
        new_slot_ind[s].reserve(sh.local_jt_bids.size());
        for (size_t lj = 0; lj < sh.local_jt_bids.size(); ++lj) {
            uint32_t gbid = sh.block_ids[sh.local_jt_bids[lj]];
            const auto& bb = new_reg.blocks[gbid];
            uint64_t ppc  = bb.start_pc;
            uint32_t packed = (sh.shard_id << MACRO_SLOT_SHIFT) | (uint32_t)(lj + 1u);
            new_slots[s].emplace_back(ppc, packed);
            new_slot_ind[s].push_back((bb.is_indirect_entry || bb.is_seed) ? 1u : 0u);
        }
    }

    std::unordered_set<uint32_t> skip_existing;
    if (replace_sid >= 0) skip_existing.insert((uint32_t)replace_sid);
    for (uint32_t s : fifo_evict_sids) skip_existing.insert(s);
    for (uint32_t s : assigned_sids)   skip_existing.insert(s);

    // Analyze Warp-Turbo memops & RVV in new_reg & check if any surviving/new shard uses WT/RVV
    const WtRegionAnalysis wt = cfg.use_warp_turbo ? analyze_warp_turbo(new_reg, cfg.use_warp_turbo2) : WtRegionAnalysis{};
    bool any_rvv = cfg.use_rvv_jit && new_reg.has_rvv_warp;
    bool any_wt  = wt.has_warp_turbo || any_rvv;

    uint64_t linked_mask[MACRO_VALID_MASK_WORDS] = {0ULL, 0ULL, 0ULL, 0ULL, 0ULL, 0ULL, 0ULL, 0ULL};
    uint32_t max_live_sid = 0;
    bool any_live = false;
    auto mark_linked = [&](uint32_t s) {
        if (s < 512u) linked_mask[s >> 6] |= (1ULL << (s & 63u));
        if (!any_live || s > max_live_sid) max_live_sid = s;
        any_live = true;
    };
    for (uint32_t s = 0; s < (uint32_t)cached_shards.size(); ++s) {
        if (cached_shards[s].occupied && !skip_existing.count(s)) {
            mark_linked(s);
            any_rvv = any_rvv || cached_shards[s].has_rvv;
            any_wt  = any_wt  || cached_shards[s].has_warp_turbo || cached_shards[s].has_rvv;
        }
    }
    for (const auto& sh : new_shards) {
        mark_linked(sh.shard_id);
    }

    const uint32_t num_dispatch_slots = any_live ? (max_live_sid + 1u) : 0u;
    const uint32_t s_ht_off     = cfg.smem_tlb_bytes;
    const uint32_t s_regs_off   = s_ht_off + SMEM_HT_SIZE * 8u;
    const uint32_t s_done_off   = s_regs_off + max_vcpus_per_cta * MACRO_SREGS_STRIDE;

    // Emit PTX ONLY for the brand-new / compacted shards + the single tiny Dispatcher!
    const size_t disp_idx = new_shards.size();
    std::vector<std::string> ptxs(new_shards.size() + 1);
    for (size_t s = 0; s < new_shards.size(); ++s) {
        ptxs[s] = emit_macro_shard_ptx(new_reg, new_shards[s], empty_global_map, cfg, s_ht_off, &wt);
    }
    ptxs[disp_idx] = emit_macro_dispatcher_ptx(
        num_dispatch_slots, cfg, s_ht_off, s_regs_off, s_done_off, any_wt,
        linked_mask, any_rvv);

    auto t1 = std::chrono::steady_clock::now();
    out.emit_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();

    std::vector<std::vector<uint8_t>> cubins(ptxs.size());
    std::vector<int> regs(ptxs.size(), 0), spills(ptxs.size(), 0), stacks(ptxs.size(), 0);
    std::vector<std::string> errs(ptxs.size());
    std::string arch_opt = "--gpu-name=sm_" + std::to_string(cfg.sm_major) + std::to_string(cfg.sm_minor);
    std::string opt_lvl  = "--opt-level=" + std::to_string(cfg.ptx_opt_level);

    std::atomic<size_t> next_idx{0};
    size_t n_workers = std::min<size_t>(ptxs.size(), 16u);
    std::vector<std::thread> workers;
    workers.reserve(n_workers);
    for (size_t w = 0; w < n_workers; ++w) {
        workers.emplace_back([&]() {
            while (true) {
                if (cancel_flag && cancel_flag->load(std::memory_order_acquire)) break;
                size_t i = next_idx.fetch_add(1u, std::memory_order_relaxed);
                if (i >= ptxs.size()) break;
                apex::cache::CacheMeta cm{};
                if (apex::cache::lookup_cubin(ptxs[i], cfg.sm_major, cfg.sm_minor, cfg.ptx_opt_level,
                                              true, cfg.disable_opt_const, cubins[i], &cm, cfg.smp_coherent)) {
                    regs[i]   = cm.regs_used;
                    spills[i] = cm.spill_stores + cm.spill_loads;
                    stacks[i] = cm.stack_bytes;
                    continue;
                }
                PtxCompilePermit permit;
                if (cancel_flag && cancel_flag->load(std::memory_order_acquire)) break;
                if (apex::cache::lookup_cubin(ptxs[i], cfg.sm_major, cfg.sm_minor, cfg.ptx_opt_level,
                                              true, cfg.disable_opt_const, cubins[i], &cm, cfg.smp_coherent)) {
                    regs[i]   = cm.regs_used;
                    spills[i] = cm.spill_stores + cm.spill_loads;
                    stacks[i] = cm.stack_bytes;
                    continue;
                }
                std::vector<const char*> opts = { arch_opt.c_str(), opt_lvl.c_str(), "--compile-only", "--verbose" };
                if (cfg.disable_opt_const) opts.push_back("--disable-optimizer-constants");
                if (cfg.smp_coherent) {
                    opts.push_back("--def-load-cache=cg");
                    opts.push_back("--def-store-cache=cg");
                }
                nvPTXCompilerHandle comp = nullptr;
                if (nvPTXCompilerCreate(&comp, ptxs[i].size(), ptxs[i].c_str()) == NVPTXCOMPILE_SUCCESS) {
                    if (nvPTXCompilerCompile(comp, (int)opts.size(), opts.data()) == NVPTXCOMPILE_SUCCESS) {
                        size_t sz = 0; nvPTXCompilerGetCompiledProgramSize(comp, &sz);
                        cubins[i].resize(sz);
                        nvPTXCompilerGetCompiledProgram(comp, cubins[i].data());
                        size_t isz = 0; nvPTXCompilerGetInfoLogSize(comp, &isz);
                        int st_sp = 0, ld_sp = 0;
                        if (isz > 0) {
                            std::string ilog(isz, '\0');
                            nvPTXCompilerGetInfoLog(comp, &ilog[0]);
                            if (const char* p = std::strstr(ilog.c_str(), "Used ")) std::sscanf(p, "Used %d registers", &regs[i]);
                            if (const char* p = std::strstr(ilog.c_str(), "bytes stack frame")) {
                                const char* q = p;
                                while (q > ilog.c_str() && *(q - 1) == ' ') --q;
                                while (q > ilog.c_str() && *(q - 1) >= '0' && *(q - 1) <= '9') --q;
                                std::sscanf(q, "%d bytes stack frame", &stacks[i]);
                            }
                            if (const char* p = std::strstr(ilog.c_str(), "bytes spill stores")) {
                                const char* q = p;
                                while (q > ilog.c_str() && *(q - 1) == ' ') --q;
                                while (q > ilog.c_str() && *(q - 1) >= '0' && *(q - 1) <= '9') --q;
                                std::sscanf(q, "%d bytes spill stores, %d bytes spill loads", &st_sp, &ld_sp);
                                spills[i] = st_sp + ld_sp;
                            }
                        }
                        cm.regs_used    = regs[i];
                        cm.spill_stores = st_sp;
                        cm.spill_loads  = ld_sp;
                        cm.stack_bytes  = stacks[i];
                        apex::cache::store_cubin(ptxs[i], cfg.sm_major, cfg.sm_minor, cfg.ptx_opt_level,
                                                 true, cfg.disable_opt_const, cubins[i], cm, cfg.smp_coherent);
                    } else {
                        size_t lsz = 0; nvPTXCompilerGetErrorLogSize(comp, &lsz);
                        if (lsz > 0) { errs[i].resize(lsz); nvPTXCompilerGetErrorLog(comp, &errs[i][0]); }
                    }
                    nvPTXCompilerDestroy(&comp);
                }
            }
        });
    }
    for (auto& th : workers) th.join();
    if (cancel_flag && cancel_flag->load(std::memory_order_acquire)) {
        out.err = "Cancelled";
        return out;
    }

    auto t2 = std::chrono::steady_clock::now();
    out.par_comp_ms = std::chrono::duration<double, std::milli>(t2 - t1).count();

    for (size_t i = 0; i < cubins.size(); ++i) {
        if (cubins[i].empty()) {
            out.err = "Incr shard " + std::to_string(i) + " failed: " + errs[i];
            return out;
        }
        if (i < new_shards.size()) {
            out.max_regs   = std::max(out.max_regs, regs[i]);
            out.max_spills = std::max(out.max_spills, spills[i]);
        }
    }
    out.disp_regs  = regs[disp_idx];
    out.disp_stack = stacks[disp_idx];

    if (defer_link) {
        if (cfg.use_megakernel && !apex::megakernel::get_precompiled_cubin(cfg.sm_major, cfg.sm_minor, cfg.smp_coherent)) {
            out.err = "megakernel cubin not ready";
        } else {
            out.deferred_parts.reserve(cached_shards.size() + new_shards.size() + 1);
            out.deferred_parts.push_back(DeferredLinkPart{"dispatcher", std::move(cubins[disp_idx])});
            for (uint32_t s = 0; s < (uint32_t)cached_shards.size(); ++s) {
                if (!cached_shards[s].occupied || skip_existing.count(s)) continue;
                char nm[64]; std::snprintf(nm, sizeof(nm), "macro_shard_%u", s);
                out.deferred_parts.push_back(DeferredLinkPart{nm, cached_shards[s].cubin});
            }
            for (size_t s = 0; s < new_shards.size(); ++s) {
                char nm[64]; std::snprintf(nm, sizeof(nm), "macro_shard_%u", new_shards[s].shard_id);
                out.deferred_parts.push_back(DeferredLinkPart{nm, cubins[s]});
            }
            out.deferred_add_mk = cfg.use_megakernel;
            out.ok = true;
        }
    } else {
        // Link dispatcher + optional div64 helpers + ALL surviving cached_shards + brand-new/compacted shards!
        char link_err[4096] = {};
        CUjit_option lopts[2] = { CU_JIT_ERROR_LOG_BUFFER, CU_JIT_ERROR_LOG_BUFFER_SIZE_BYTES };
        void*        lvals[2] = { link_err, (void*)(size_t)sizeof(link_err) };
        CUlinkState ls = nullptr;
        CUresult lr = cuLinkCreate(2, lopts, lvals, &ls);
        if (lr == CUDA_SUCCESS) {
            lr = cuLinkAddData(ls, CU_JIT_INPUT_CUBIN, cubins[disp_idx].data(),
                               cubins[disp_idx].size(), "dispatcher", 0, nullptr, nullptr);
            for (uint32_t s = 0; s < (uint32_t)cached_shards.size() && lr == CUDA_SUCCESS; ++s) {
                if (!cached_shards[s].occupied || skip_existing.count(s)) continue;
                char nm[64]; std::snprintf(nm, sizeof(nm), "macro_shard_%u", s);
                lr = cuLinkAddData(ls, CU_JIT_INPUT_CUBIN, cached_shards[s].cubin.data(),
                                   cached_shards[s].cubin.size(), nm, 0, nullptr, nullptr);
            }
            for (size_t s = 0; s < new_shards.size() && lr == CUDA_SUCCESS; ++s) {
                char nm[64]; std::snprintf(nm, sizeof(nm), "macro_shard_%u", new_shards[s].shard_id);
                lr = cuLinkAddData(ls, CU_JIT_INPUT_CUBIN, cubins[s].data(),
                                   cubins[s].size(), nm, 0, nullptr, nullptr);
            }
            if (cfg.use_megakernel && lr == CUDA_SUCCESS) {
                const auto* mk = apex::megakernel::get_precompiled_cubin(cfg.sm_major, cfg.sm_minor, cfg.smp_coherent);
                if (mk && !mk->empty()) {
                    lr = cuLinkAddData(ls, CU_JIT_INPUT_CUBIN, (void*)mk->data(), mk->size(), "megakernel_fallback", 0, nullptr, nullptr);
                } else {
                    lr = CUDA_ERROR_NOT_READY;
                }
            }
            void* linked = nullptr; size_t lsz = 0;
            if (lr == CUDA_SUCCESS) lr = cuLinkComplete(ls, &linked, &lsz);
            if (lr == CUDA_SUCCESS && linked && lsz > 0) {
                out.linked_cubin.resize(lsz);
                std::memcpy(out.linked_cubin.data(), linked, lsz);
                out.ok = true;
            } else {
                out.err = std::string("cuLink failed: ") + link_err;
            }
            cuLinkDestroy(ls);
        }
    }

    if (out.ok) {
        // 1) Commit FIFO window evictions (if any)
        for (uint32_t ev_sid : fifo_evict_sids) {
            if (ev_sid < cached_shards.size() && cached_shards[ev_sid].occupied) {
                if (out_fifo_evicted) out_fifo_evicted->push_back(std::move(cached_shards[ev_sid]));
                out.evicted_shard_ids.push_back(ev_sid);
                cached_shards[ev_sid].clear_slot(ev_sid);
            }
        }
        // 2) Ensure slot table covers all assigned_sids
        while (cached_shards.size() < num_dispatch_slots) {
            CachedMacroShard empty_cm;
            empty_cm.clear_slot((uint32_t)cached_shards.size());
            cached_shards.push_back(std::move(empty_cm));
        }
        // 3) Commit brand-new / compacted shards into persistent slot table!
        for (size_t s = 0; s < new_shards.size(); ++s) {
            uint32_t sid = new_shards[s].shard_id;
            CachedMacroShard cm;
            cm.occupied       = true;
            cm.shard_id       = sid;
            cm.num_blocks     = (uint32_t)new_shards[s].block_ids.size();
            cm.seq_id         = ++next_seq_id;
            cm.has_warp_turbo = wt.has_warp_turbo;
            cm.has_rvv        = cfg.use_rvv_jit && new_reg.has_rvv_warp;
            cm.div64_mask     = new_shards[s].div64_mask;
            cm.cubin          = std::move(cubins[s]);
            cm.slots          = std::move(new_slots[s]);
            cm.slot_is_ind    = std::move(new_slot_ind[s]);
            cm.is_sealed      = (cm.num_blocks >= NURSERY_SEAL_BLOCKS) || (cm.slots.size() >= NURSERY_SEAL_SLOTS);
            std::unordered_set<uint64_t> pgs, spgs, seed_set;
            cm.all_block_pcs.reserve(cm.num_blocks);
            cm.seed_pcs.reserve(cm.slots.size());
            for (const auto& kv : cm.slots) {
                if (seed_set.insert(kv.first).second) cm.seed_pcs.push_back(kv.first);
            }
            for (uint32_t gbid : new_shards[s].block_ids) {
                const auto& bb = new_reg.blocks[gbid];
                cm.all_block_pcs.push_back(bb.start_pc);
                cm.all_insn_pcs.push_back(bb.start_pc);
                pgs.insert(bb.page_base >> 12);
                // Preserve any JAL call targets within this shard as seed_pcs for lossless nursery re-discovery
                if (bb.term == TermKind::JAL && new_shards[s].local_pc_to_lid.count(bb.target_pc)) {
                    if (seed_set.insert(bb.target_pc).second) cm.seed_pcs.push_back(bb.target_pc);
                }
                for (const auto& d : bb.insns) {
                    cm.all_insn_pcs.push_back(d.phys_pc);
                    spgs.insert((d.phys_pc - PHYS_RAM_BASE) >> 8);
                    if (d.ilen == 4) {
                        spgs.insert(((d.phys_pc + 2) - PHYS_RAM_BASE) >> 8);
                        if ((d.phys_pc & 0xFFFu) == 0xFFEu) {
                            pgs.insert(((d.phys_pc + 2) - PHYS_RAM_BASE) >> 12);
                        }
                    }
                }
            }
            cm.pages.assign(pgs.begin(), pgs.end());
            cm.subpages256.assign(spgs.begin(), spgs.end());
            cached_shards[sid] = std::move(cm);
        }
        while (!cached_shards.empty() && !cached_shards.back().occupied) {
            cached_shards.pop_back();
        }

        // 4) Build complete jit_table + SMEM s_ht in DESCENDING seq_id order (newest phase wins!)
        std::vector<uint32_t> live_sids;
        live_sids.reserve(cached_shards.size());
        for (uint32_t s = 0; s < (uint32_t)cached_shards.size(); ++s) {
            if (cached_shards[s].occupied) live_sids.push_back(s);
        }
        std::sort(live_sids.begin(), live_sids.end(), [&](uint32_t a, uint32_t b) {
            return cached_shards[a].seq_id > cached_shards[b].seq_id;
        });

        out.num_shards         = (uint32_t)live_sids.size();
        out.num_dispatch_slots = num_dispatch_slots;
        for (uint32_t k = 0; k < MACRO_VALID_MASK_WORDS; ++k) out.valid_mask[k] = linked_mask[k];
        // 2-pass prioritized 2-way SMEM s_ht population (indirect entries & seeds first!)
        out.smem_ht_image.assign(SMEM_HT_SIZE, 0ULL);
        for (uint32_t s : live_sids) {
            for (const auto& kv : cached_shards[s].slots) {
                out.jit_table_entries.emplace_back(kv.first, kv.second);
            }
        }
        for (int pass = 0; pass < 2; ++pass) {
            for (uint32_t s : live_sids) {
                const auto& cm = cached_shards[s];
                for (size_t k = 0; k < cm.slots.size(); ++k) {
                    bool is_ind = (k < cm.slot_is_ind.size()) ? (cm.slot_is_ind[k] != 0) : true;
                    if ((pass == 0 && !is_ind) || (pass == 1 && is_ind)) continue;
                    const auto& kv = cm.slots[k];
                    uint64_t off = kv.first - PHYS_RAM_BASE;
                    uint32_t h = (uint32_t)(((off >> 1) ^ (off >> 12)) & SMEM_HT_MASK);
                    if (out.smem_ht_image[h] == 0ULL) {
                        out.smem_ht_image[h] = (off << 16) | (uint64_t)kv.second;
                    } else if (out.smem_ht_image[(h + 1u) & SMEM_HT_MASK] == 0ULL) {
                        out.smem_ht_image[(h + 1u) & SMEM_HT_MASK] = (off << 16) | (uint64_t)kv.second;
                    }
                }
            }
        }
    }

    auto t3 = std::chrono::steady_clock::now();
    out.link_ms = std::chrono::duration<double, std::milli>(t3 - t2).count();
    return out;
}

} // namespace apex
