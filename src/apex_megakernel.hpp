#pragma once

// ============================================================================
// Persistent Full-System GPU Megakernel (`__apex_megakernel_fallback`)
//
// Precompiled ZERO-STACK relocatable device `.func` linked into BOTH
// Macro-Shard Dispatchers and Flat / R3-FLAT Native SASS JIT kernels!
//
// Eliminates CUDA kernel launch, VRAM GPR save/restore, SMEM TLB/HT reload,
// and `cudaStreamSynchronize` ping-pong across:
//   - Cold uncompiled blocks (inline RVC + RV64GC decode + uop_cache + fusion)
//   - Sv39 / Sv48 hardware PTE A/D atomic updates (`atom.global.or.b64`)
//   - Inline S-mode page faults (CAUSE 12/13/15) -> immediate SASS re-entry at stvec!
//   - Inline S/U-mode interrupts (SEIP/SSIP/STIP) -> immediate SASS re-entry at stvec!
//   - Inline `csrw satp`, `sfence.vma`, `sret`, `ecall`, `wfi`, `sip`/`scounteren`/`senvcfg`
//   - Inline Linux SBI calls (`SBI_EXT_TIME`, Legacy `SET_TIMER`/`PUTCHAR`, `DBCN`, `RFENCE`)
//   - Instant `<0.5ms` hot-swap exit on `HostBridge::jit_swap_ready`
//   - 100% general-purpose RV64GC + Sv39/Sv48 + 256B-SMC + SMP (1..4096 cores) sound!
//
// Opt-out via `GPUVM_NO_MEGAKERNEL=1`.
// ============================================================================

#include "common.cuh"
#include "apex_jit_cache.hpp"

#include <cuda.h>
#include <nvPTXCompiler.h>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

namespace apex {
namespace megakernel {

using namespace gpuvm;

static constexpr uint32_t MK_ACTION_EXIT_KERNEL           = 0u;
static constexpr uint32_t MK_ACTION_RESUME_JIT            = 1u;
static constexpr uint32_t MK_ACTION_RELOAD_CTX_RESUME_JIT = 2u;

// Must match `FastUopId` in `engine_arch_d.cu` 100% identically so `uop_cache` is shared!
enum MkFastUopId : uint8_t {
    MK_FU_SLOW = 0,
    MK_FU_ADDI, MK_FU_SLTI, MK_FU_SLTIU, MK_FU_XORI, MK_FU_ORI, MK_FU_ANDI,
    MK_FU_SLLI, MK_FU_SRLI, MK_FU_SRAI, MK_FU_ADDIW, MK_FU_SLLIW, MK_FU_SRLIW, MK_FU_SRAIW,
    MK_FU_ADD, MK_FU_SLL, MK_FU_SLT, MK_FU_SLTU, MK_FU_XOR, MK_FU_SRL, MK_FU_OR, MK_FU_AND,
    MK_FU_SUB, MK_FU_SRA,
    MK_FU_ADDW, MK_FU_SUBW, MK_FU_SLLW, MK_FU_SRLW, MK_FU_SRAW,
    MK_FU_MUL, MK_FU_MULH, MK_FU_MULHSU, MK_FU_MULHU, MK_FU_DIV, MK_FU_DIVU, MK_FU_REM, MK_FU_REMU,
    MK_FU_MULW, MK_FU_DIVW, MK_FU_DIVUW, MK_FU_REMW, MK_FU_REMUW,
    MK_FU_LUI, MK_FU_AUIPC, MK_FU_JAL, MK_FU_JALR,
    MK_FU_BEQ, MK_FU_BNE, MK_FU_BLT, MK_FU_BGE, MK_FU_BLTU, MK_FU_BGEU,
    MK_FU_LB, MK_FU_LH, MK_FU_LW, MK_FU_LD, MK_FU_LBU, MK_FU_LHU, MK_FU_LWU,
    MK_FU_FLW, MK_FU_FLD, MK_FU_AMO_LR,
    MK_FU_SB, MK_FU_SH, MK_FU_SW, MK_FU_SD,
    MK_FU_FSW, MK_FU_FSD, MK_FU_AMO_RW,
    MK_FU_LI32, MK_FU_AUIPC_ADDI, MK_FU_SLLI_ADDI, MK_FU_SLLI_ADD, MK_FU_ANDI_BEQZ, MK_FU_ANDI_BNEZ,
    MK_FU_ECALL, MK_FU_SRET, MK_FU_FAST_CSR, MK_FU_FENCE, MK_FU_FP_OP, MK_FU_FP_FMA,
    MK_FU_COUNT
};

inline bool is_megakernel_enabled() {
    const char* no = std::getenv("GPUVM_NO_MEGAKERNEL");
    if (no && no[0] != '\0' && std::strcmp(no, "0") != 0 && std::strcmp(no, "false") != 0) {
        return false;
    }
    return true;
}

// ============================================================================
// Emit Relocatable Zero-Stack Pure-PTX Device `.func` `__apex_megakernel_fallback`
// ============================================================================
inline std::string build_megakernel_fallback_ptx(int sm_major = 8, int sm_minor = 6) {
    std::ostringstream ss;
    ss << ".version 8.0\n"
       << ".target sm_" << sm_major << sm_minor << "\n"
       << ".address_size 64\n\n"
       // 128-entry x 2B x 4 warps = 1024B static SMEM profiler filter (zero barrier needed!)
       << ".shared .align 16 .b16 s_mk_prof[512];\n\n"
       << ".visible .func (.param .u64 out_info) __apex_megakernel_fallback(\n"
       << "  .param .u64 p_vm,\n"
       << "  .param .u64 p_cpu,\n"
       << "  .param .u32 p_sregs,\n"
       << "  .param .u32 p_tlb_base,\n"
       << "  .param .u32 p_tlb_mask,\n"
       << "  .param .u64 p_pc,\n"
       << "  .param .u32 p_rem\n"
       << ")\n{\n"
       << "  .reg .pred %p<8>, %p_pf, %p_cold, %p_prog;\n"
       << "  .reg .u32  %w<8>, %rem, %jep, %uep, %tep, %gen_hi, %uop_mask, %uop_base, %uop_tsh, %ci, %sbase, %pbase, %priv, %w_acc, %w_mode;\n"
       << "  .reg .u32  %bchk, %ctx_dirty, %ret_act, %ret_slot, %fl_ret;\n"
       << "  .reg .u32  %uw<4>, %nw<4>, %uid, %rd, %rs1, %rs2, %ilen, %has1, %has2, %last_rd, %exp_tag;\n"
       << "  .reg .u64  %vm, %ram, %cpu, %tlb, %uops, %jtbl, %rz;\n"
       << "  .reg .u64  %pc, %tlb_hi, %satp_root, %sst, %tot_insns;\n"
       << "  .reg .u64  %i_vpg, %i_rpage, %i_roff, %n_roff, %uptr, %nuptr;\n"
       << "  .reg .u64  %l0_r_vpg, %l0_r_delta, %l0_w_vpg, %l0_w_delta;\n"
       << "  .reg .u64  %va, %vb, %vres, %vimm, %last_val, %addr, %gptr, %t<8>;\n"
       << "  .reg .f32  %fs<4>;\n"
       << "  .reg .f64  %fd<4>;\n\n";

    // ---- Prologue ----
    ss << "  mov.u64 %rz, 0;\n"
       << "  ld.param.u64 %vm,       [p_vm];\n"
       << "  ld.param.u64 %cpu,      [p_cpu];\n"
       << "  ld.param.u32 %sbase,    [p_sregs];\n"
       << "  ld.param.u64 %pc,       [p_pc];\n"
       << "  ld.param.u32 %rem,      [p_rem];\n"
       << "  mov.u64 %tot_insns, 0;\n"
       << "  mov.u32 %ctx_dirty, 0; mov.u32 %ret_act, 0; mov.u32 %ret_slot, 0;\n"
       << "  setp.ne.u32 %p_cold, 0, 0; setp.ne.u32 %p_prog, 0, 0;\n"
       // Always zero sregs[0] (Macro-Shards store return PC there!)
       << "  st.shared.u64 [%sbase], %rz;\n"
       << "  setp.le.s32 %p0, %rem, 0; @%p0 bra L_exit;\n"
       << "  mov.u32 %w2, %tid.x; shr.u32 %w3, %w2, 5; and.b32 %w3, %w3, 3;\n"
       << "  mov.u32 %pbase, s_mk_prof; shl.b32 %w5, %w3, 8; add.u32 %pbase, %pbase, %w5;\n"
       << "  ld.global.u32 %w4,     [%cpu + " << offsetof(CpuState, hart_id) << "];\n"
       << "  ld.global.u64 %ram,    [%vm + " << offsetof(VmState, ram) << "];\n"
       << "  ld.global.u64 %uops,   [%vm + " << offsetof(VmState, uop_cache) << "];\n"
       << "  ld.global.u64 %jtbl,   [%vm + " << offsetof(VmState, jit_table) << "];\n"
       << "  setp.eq.u64 %p0, %uops, 0; @%p0 bra L_slow_exit;\n"
       << "  ld.global.u64 %t0,      [%vm + " << offsetof(VmState, tlbs) << "];\n"
       << "  mul.wide.u32  %t1, %w4, " << sizeof(CpuTlb) << "; add.u64 %tlb, %t0, %t1;\n"
       // Fast exit checks on entry (stop_gpu, jit_swap_gpu, jit_irq_wake, jit_epoch != pub_epoch)
       << "  ld.global.u32 %w0, [%vm + " << offsetof(VmState, stop_gpu) << "];\n"
       << "  ld.global.u32 %w1, [%vm + " << offsetof(VmState, jit_swap_gpu) << "]; or.b32 %w0, %w0, %w1;\n"
       << "  setp.ne.u32 %p0, %w0, 0; @%p0 bra L_exit;\n"
       << "  ld.global.u32 %w0, [%vm + " << offsetof(VmState, jit_irq_wake) << "];\n"
       << "  setp.ne.u32 %p0, %w0, 0; @%p0 bra L_slow_exit;\n"
       << "  ld.global.u32 %jep, [%vm + " << offsetof(VmState, jit_epoch) << "];\n"
       << "  ld.global.u32 %w0,  [%vm + " << offsetof(VmState, jit_pub_epoch) << "];\n"
       << "  setp.ne.u32 %p0, %jep, %w0; @%p0 bra L_exit;\n"
       << "  ld.global.u32 %uep, [%vm + " << offsetof(VmState, uop_epoch) << "];\n"
       << "  add.u32 %w0, %jep, %uep;\n"
       << "  and.b32 %gen_hi, %w0, 1023; shl.b32 %gen_hi, %gen_hi, 21; or.b32 %gen_hi, %gen_hi, 2147483648;\n"
       // Partition uop_cache cleanly per hart so 1..4096 SMP cores have 100% disjoint tear-free slices!
       << "  ld.global.u32 %uop_mask, [%vm + " << offsetof(VmState, uop_part_mask) << "];\n"
       << "  ld.global.u32 %w0,       [%vm + " << offsetof(VmState, uop_part_shift) << "];\n"
       << "  ld.global.u32 %uop_tsh,  [%vm + " << offsetof(VmState, uop_tag_shift) << "];\n"
       << "  setp.eq.u32 %p0, %uop_mask, 0; @%p0 mov.u32 %uop_mask, " << UOP_CACHE_MASK << ";\n"
       << "  setp.eq.u32 %p0, %uop_tsh,  0; @%p0 mov.u32 %uop_tsh, 13;\n"
       << "  setp.eq.u32 %p0, %w0, 0; shl.b32 %uop_base, %w4, %w0; @%p0 mov.u32 %uop_base, 0;\n"
       << "L_uop_part_ok:\n"
       // Load architectural CSRs & build TLB context
       << "  ld.global.u32 %priv, [%cpu + " << offsetof(CpuState, priv) << "];\n"
       << "  ld.global.u64 %sst,  [%cpu + " << offsetof(CpuState, sstatus) << "];\n"
       << "  ld.global.u64 %t3,   [%cpu + " << offsetof(CpuState, satp) << "];\n"
       << "  and.b64 %satp_root, %t3, 17592186044415; shl.b64 %satp_root, %satp_root, 12;\n"
       << "  and.b32 %w0, %priv, 3; cvt.u64.u32 %t0, %w0; shl.b64 %tlb_hi, %t0, 40;\n"
       << "  and.b64 %t2, %sst, " << MSTATUS_SUM << "; setp.ne.u64 %p0, %t2, 0; selp.u64 %t2, " << (1ULL << 42) << ", 0, %p0; or.b64 %tlb_hi, %tlb_hi, %t2;\n"
       << "  and.b64 %t2, %sst, " << MSTATUS_MXR << "; setp.ne.u64 %p0, %t2, 0; selp.u64 %t2, " << (1ULL << 43) << ", 0, %p0; or.b64 %tlb_hi, %tlb_hi, %t2;\n"
       << "  shr.u64 %t2, %t3, 44; and.b64 %t2, %t2, 65535; shl.b64 %t2, %t2, 44; or.b64 %tlb_hi, %tlb_hi, %t2;\n"
       << "  shr.u64 %t2, %t3, 60; cvt.u32.u64 %w_mode, %t2;\n"
       << "  setp.eq.u32 %p0, %w0, " << PRIV_M << "; @%p0 mov.u32 %w_mode, 0;\n"
       << "  setp.ne.u32 %p1, %w_mode, 0; setp.ne.and.u32 %p1, %w_mode, 8, %p1; setp.ne.and.u32 %p1, %w_mode, 9, %p1; @%p1 bra L_slow_exit;\n"
       << "  setp.ne.u32 %p0, %w_mode, 0; selp.u64 %t2, " << (1ULL << 60) << ", 0, %p0; or.b64 %tlb_hi, %tlb_hi, %t2;\n"
       << "  or.b64 %tlb_hi, %tlb_hi, 9223372036854775808;\n"
       << "  mov.u64 %i_vpg, 1; mov.u64 %i_rpage, 0; mov.u32 %bchk, 0;\n"
       << "  mov.u64 %l0_r_vpg, 1; mov.u64 %l0_w_vpg, 1; mov.u32 %last_rd, 0; mov.u64 %last_val, 0;\n"
       // Inline tlb_epoch != cpu->tlb_gen flush (flushes CpuTlb + caller SMEM s_tlb + L2 epoch!)
       << "  ld.global.u32 %tep, [%vm + " << offsetof(VmState, tlb_epoch) << "];\n"
       << "  ld.global.u32 %w1,  [%cpu + " << offsetof(CpuState, tlb_gen) << "];\n"
       << "  setp.eq.u32 %p0, %tep, %w1; @%p0 bra L_bt_irq2;\n"
       << "  st.global.u32 [%cpu + " << offsetof(CpuState, tlb_gen) << "], %tep;\n"
       << "  mov.u32 %fl_ret, 0; bra L_do_flush_all_tlbs;\n\n";

    // ---- Shared Zero-Stack Full TLB Flush Helper (CpuTlb + SMEM s_tlb + L2 epoch!) ----
    ss << "L_do_flush_all_tlbs:\n"
       << "  mov.u32 %ci, 0;\n"
       << "L_fl_sw:\n"
       << "  mul.wide.u32 %t0, %ci, 16; add.u64 %t1, %tlb, %t0;\n"
       << "  st.global.v2.u64 [%t1 + " << offsetof(CpuTlb, itag) << "], {%rz, %rz};\n"
       << "  st.global.v2.u64 [%t1 + " << offsetof(CpuTlb, rtag) << "], {%rz, %rz};\n"
       << "  st.global.v2.u64 [%t1 + " << offsetof(CpuTlb, wtag) << "], {%rz, %rz};\n"
       << "  add.u32 %ci, %ci, 1; setp.lt.u32 %p0, %ci, 128; @%p0 bra L_fl_sw;\n"
       // Invalidate caller's SMEM s_tlb (set tag = 2048 for 0..tlb_mask)
       << "  ld.param.u32 %w1, [p_tlb_base]; ld.param.u32 %w2, [p_tlb_mask];\n"
       << "  mov.u32 %ci, 0; mov.u64 %t2, 2048;\n"
       << "L_fl_sm:\n"
       << "  shl.b32 %w0, %ci, 4; add.u32 %w0, %w1, %w0;\n"
       << "  st.shared.u64 [%w0], %t2;\n"
       << "  add.u32 %ci, %ci, 1; setp.le.u32 %p0, %ci, %w2; @%p0 bra L_fl_sm;\n"
       // Invalidate persistent L2 VRAM TLB epoch stamp for this hart
       << "  ld.global.u64 %t0, [%vm + " << offsetof(VmState, jit_tlb_epoch) << "];\n"
       << "  setp.eq.u64 %p0, %t0, 0; @%p0 bra L_fl_done;\n"
       << "  ld.global.u32 %w0, [%cpu + " << offsetof(CpuState, hart_id) << "];\n"
       << "  mul.wide.u32 %t1, %w0, 16; add.u64 %t0, %t0, %t1;\n"
       << "  st.global.v2.u64 [%t0], {%rz, %rz};\n"
       << "L_fl_done:\n"
       << "  mov.u64 %i_vpg, 1; mov.u64 %l0_r_vpg, 1; mov.u64 %l0_w_vpg, 1; mov.u32 %ctx_dirty, 1;\n"
       << "  setp.eq.u32 %p0, %fl_ret, 0; @%p0 bra L_bt_irq2;\n"
       << "  setp.eq.u32 %p0, %fl_ret, 1; @%p0 bra L_bt_irq;\n"
       << "  setp.eq.u32 %p0, %fl_ret, 2; @%p0 bra L_satp_after_fl;\n"
       << "  setp.eq.u32 %p0, %fl_ret, 4; @%p0 bra L_rfence_after_fl;\n"
       << "  bra L_branch_target;\n\n";

    // ---- Main Branch Target / Periodic Checks / Inline IRQ / JIT Re-Entry ----
    ss << "L_branch_target:\n"
       << "  setp.le.s32 %p0, %rem, 0; @%p0 bra L_exit;\n"
       << "  add.u32 %bchk, %bchk, 1; and.b32 %w0, %bchk, 255; setp.ne.u32 %p0, %w0, 0; @%p0 bra L_bt_go;\n"
       << "  ld.global.u32 %w0, [%vm + " << offsetof(VmState, stop_gpu) << "];\n"
       << "  ld.global.u32 %w1, [%vm + " << offsetof(VmState, jit_swap_gpu) << "]; or.b32 %w0, %w0, %w1;\n"
       << "  setp.ne.u32 %p0, %w0, 0; @%p0 bra L_exit;\n"
       << "  and.b32 %w0, %bchk, 1023; setp.ne.u32 %p0, %w0, 0; @%p0 bra L_bt_nob;\n"
       << "  ld.global.u64 %t6, [%vm + " << offsetof(VmState, bridge) << "];\n"
       << "  setp.eq.u64 %p0, %t6, 0; @%p0 bra L_bt_nob;\n"
       << "  ld.global.cv.u32 %w0, [%t6 + " << offsetof(HostBridge, force_exit) << "];\n"
       << "  ld.global.cv.u32 %w1, [%t6 + " << offsetof(HostBridge, shutdown_flag) << "]; or.b32 %w0, %w0, %w1;\n"
       << "  ld.global.cv.u32 %w2, [%t6 + " << offsetof(HostBridge, jit_swap_ready) << "]; or.b32 %w0, %w0, %w2;\n"
       << "  setp.ne.u32 %p0, %w0, 0; @%p0 bra L_exit;\n"
       << "L_bt_nob:\n"
       << "  ld.global.u32 %w0, [%vm + " << offsetof(VmState, jit_irq_wake) << "];\n"
       << "  setp.ne.u32 %p0, %w0, 0; @%p0 bra L_slow_exit;\n"
       << "  ld.global.u32 %w0, [%vm + " << offsetof(VmState, jit_epoch) << "]; setp.ne.u32 %p0, %w0, %jep; @%p0 bra L_exit;\n"
       << "  ld.global.u32 %w0, [%vm + " << offsetof(VmState, uop_epoch) << "]; setp.eq.u32 %p0, %w0, %uep; @%p0 bra L_bt_uep_ok;\n"
       << "  mov.u32 %uep, %w0; add.u32 %w0, %jep, %uep;\n"
       << "  and.b32 %gen_hi, %w0, 1023; shl.b32 %gen_hi, %gen_hi, 21; or.b32 %gen_hi, %gen_hi, 2147483648;\n"
       << "  mov.u64 %i_vpg, 1;\n"
       << "L_bt_uep_ok:\n"
       // Mid-slice inline TLB epoch refresh
       << "  ld.global.u32 %w0, [%vm + " << offsetof(VmState, tlb_epoch) << "]; setp.eq.u32 %p0, %w0, %tep; @%p0 bra L_bt_irq;\n"
       << "  mov.u32 %tep, %w0; st.global.u32 [%cpu + " << offsetof(CpuState, tlb_gen) << "], %tep;\n"
       << "  mov.u32 %fl_ret, 1; bra L_do_flush_all_tlbs;\n"
       // Periodic Host->GPU IRQ poll (hart 0) + Inline RISC-V S/U Interrupt Delivery!
       << "L_bt_irq:\n"
       << "  ld.global.u32 %w0, [%cpu + " << offsetof(CpuState, hart_id) << "];\n"
       << "  setp.ne.u32 %p0, %w0, 0; @%p0 bra L_bt_irq2;\n"
       << "  and.b32 %w0, %bchk, 4095; setp.ne.u32 %p0, %w0, 0; @%p0 bra L_bt_irq2;\n"
       << "  ld.global.u64 %t6, [%vm + " << offsetof(VmState, bridge) << "];\n"
       << "  setp.eq.u64 %p0, %t6, 0; @%p0 bra L_bt_irq2;\n";
    static const uint32_t kPollIrqs[6] = {1u, 2u, 3u, 4u, 5u, 10u};
    for (uint32_t irq : kPollIrqs) {
        ss << "  ld.global.cv.u32 %w0, [%t6 + " << (offsetof(HostBridge, host_irq_seq) + irq * 4u) << "];\n"
           << "  ld.global.u32 %w1, [%vm + " << (offsetof(VmState, seen_irq_seq) + irq * 4u) << "];\n"
           << "  setp.ne.u32 %p0, %w0, %w1; @%p0 bra L_slow_exit;\n";
    }
    ss << "L_bt_irq2:\n"
       << "  setp.eq.u32 %p0, %priv, " << PRIV_M << "; @%p0 bra L_bt_go;\n"
       << "  and.b64 %t0, %sst, " << MSTATUS_SIE << "; setp.ne.u64 %p0, %t0, 0;\n"
       << "  setp.eq.or.u32 %p0, %priv, 0, %p0; @!%p0 bra L_bt_go;\n"
       << "  ld.global.u64 %t1, [%cpu + " << offsetof(CpuState, sie) << "]; setp.eq.u64 %p0, %t1, 0; @%p0 bra L_bt_go;\n"
       << "  ld.global.u32 %w0, [%cpu + " << offsetof(CpuState, pending_sip) << "]; cvt.u64.u32 %t2, %w0;\n"
       // Check stimecmp timer (STIP)
       << "  and.b64 %t3, %t1, " << IRQ_BIT_STIP << "; setp.eq.u64 %p0, %t3, 0; @%p0 bra L_irq_chk_pend;\n"
       << "  ld.global.u64 %t3, [%cpu + " << offsetof(CpuState, stimecmp) << "];\n"
       << "  mov.u64 %t4, %globaltimer; ld.global.u64 %t5, [%vm + " << offsetof(VmState, boot_globaltimer_ns) << "];\n"
       << "  sub.u64 %t4, %t4, %t5; ld.global.u32 %w0, [%vm + " << offsetof(VmState, time_shift) << "]; shr.u64 %t4, %t4, %w0;\n"
       << "  ld.global.u64 %t5, [%vm + " << offsetof(VmState, time_warp_ticks) << "]; add.u64 %t4, %t4, %t5;\n"
       << "  setp.ge.u64 %p0, %t4, %t3; @%p0 or.b64 %t2, %t2, " << IRQ_BIT_STIP << ";\n"
       << "L_irq_chk_pend:\n"
       << "  and.b64 %t2, %t2, %t1; and.b64 %t2, %t2, " << (IRQ_BIT_SEIP | IRQ_BIT_STIP | IRQ_BIT_SSIP) << ";\n"
       << "  setp.eq.u64 %p0, %t2, 0; @%p0 bra L_bt_go;\n"
       // Verify S-mode delegation (always true in linux_sbi_mode; otherwise check mideleg & no M-mode IRQ)
       << "  ld.global.u32 %w0, [%vm + " << offsetof(VmState, linux_sbi_mode) << "];\n"
       << "  setp.ne.u32 %p0, %w0, 0; @%p0 bra L_deliver_sirq;\n"
       << "  ld.global.u64 %t3, [%cpu + " << offsetof(CpuState, mideleg) << "];\n"
       << "  and.b64 %t4, %t2, %t3; setp.ne.u64 %p0, %t4, %t2; @%p0 bra L_slow_exit;\n"
       // Deliver S-mode interrupt inline (priority: SEIP=9 > SSIP=1 > STIP=5)!
       << "L_deliver_sirq:\n"
       << "  mov.u64 %t0, 5;\n"
       << "  and.b64 %t3, %t2, " << IRQ_BIT_SSIP << "; setp.ne.u64 %p0, %t3, 0; @%p0 mov.u64 %t0, 1;\n"
       << "  and.b64 %t3, %t2, " << IRQ_BIT_SEIP << "; setp.ne.u64 %p0, %t3, 0; @%p0 mov.u64 %t0, 9;\n"
       << "  shl.b64 %t1, %t0, 2; add.u64 %t1, %vm, %t1; add.u64 %t1, %t1, " << offsetof(VmState, diag_irq_cnt) << ";\n"
       << "  atom.global.add.u32 %w0, [%t1], 1;\n"
       << "  ld.global.u64 %t1, [%cpu + " << offsetof(CpuState, traps) << "]; add.u64 %t1, %t1, 1; st.global.u64 [%cpu + " << offsetof(CpuState, traps) << "], %t1;\n"
       << "  st.global.u32 [%cpu + " << offsetof(CpuState, lr_size) << "], 0;\n"
       << "  st.global.u64 [%cpu + " << offsetof(CpuState, sepc) << "], %pc;\n"
       << "  or.b64 %t3, %t0, " << CAUSE_INTERRUPT_BIT << "; st.global.u64 [%cpu + " << offsetof(CpuState, scause) << "], %t3;\n"
       << "  st.global.u64 [%cpu + " << offsetof(CpuState, stval) << "], %rz;\n"
       << "  and.b64 %t1, %sst, " << MSTATUS_SIE << "; shl.b64 %t1, %t1, 4;\n"
       << "  and.b32 %w0, %priv, 1; cvt.u64.u32 %t2, %w0; shl.b64 %t2, %t2, 8;\n"
       << "  and.b64 %sst, %sst, " << ~(MSTATUS_SIE | MSTATUS_SPIE | MSTATUS_SPP) << "; or.b64 %sst, %sst, %t1; or.b64 %sst, %sst, %t2;\n"
       << "  st.global.u64 [%cpu + " << offsetof(CpuState, sstatus) << "], %sst;\n"
       << "  mov.u32 %priv, 1; st.global.u32 [%cpu + " << offsetof(CpuState, priv) << "], 1;\n"
       << "  and.b64 %tlb_hi, %tlb_hi, " << ~(3ULL << 40) << "; or.b64 %tlb_hi, %tlb_hi, " << (1ULL << 40) << ";\n"
       << "  mov.u64 %i_vpg, 1; mov.u64 %l0_r_vpg, 1; mov.u64 %l0_w_vpg, 1; mov.u32 %ctx_dirty, 1;\n"
       << "  setp.eq.u32 %p_prog, 0, 0; setp.ne.u32 %p_cold, 0, 0;\n"
       << "  ld.global.u64 %t2, [%cpu + " << offsetof(CpuState, stvec) << "];\n"
       << "  and.b64 %pc, %t2, 18446744073709551612;\n"
       << "  and.b64 %t3, %t2, 3; setp.eq.u64 %p0, %t3, 1; shl.b64 %t0, %t0, 2; @%p0 add.u64 %pc, %pc, %t0;\n"
       // Proceed straight to I-TLB & JIT re-entry check at stvec!

       << "L_bt_go:\n"
       << "  and.b64 %t0, %pc, 18446744073709547520;\n"
       << "  setp.eq.u64 %p0, %t0, %i_vpg; @%p0 bra L_same_ipg;\n"
       << "  shr.u64 %t1, %pc, 12; and.b64 %t2, %t1, 1099511627775; or.b64 %t2, %t2, %tlb_hi;\n"
       << "  and.b64 %t3, %t1, " << SW_TLB_MASK << "; shl.b64 %t3, %t3, 3; add.u64 %t3, %tlb, %t3;\n"
       << "  ld.global.u64 %t4, [%t3 + " << offsetof(CpuTlb, itag) << "];\n"
       << "  setp.eq.u64 %p0, %t4, %t2; @%p0 bra L_itlb_hit;\n"
       << "  and.b64 %t5, %tlb_hi, " << (1ULL << 60) << "; setp.ne.u64 %p0, %t5, 0; @%p0 mov.u64 %addr, %pc; @%p0 mov.u32 %w_acc, 0; @%p0 bra L_sv39_walk;\n"
       << "  setp.lt.u64 %p0, %pc, " << PHYS_RAM_BASE << "; @%p0 bra L_slow_exit;\n"
       << "  ld.global.u64 %t5, [%vm + " << offsetof(VmState, ram_size) << "];\n"
       << "  sub.u64 %t4, %pc, " << PHYS_RAM_BASE << "; setp.ge.u64 %p0, %t4, %t5; @%p0 bra L_slow_exit;\n"
       << "  and.b64 %i_rpage, %t4, 18446744073709547520;\n"
       << "  st.global.u64 [%t3 + " << offsetof(CpuTlb, itag) << "], %t2;\n"
       << "  st.global.u64 [%t3 + " << offsetof(CpuTlb, ipa)  << "], %i_rpage;\n"
       << "  mov.u64 %i_vpg, %t0;\n"
       << "  shr.u64 %t1, %i_rpage, %uop_tsh; cvt.u32.u64 %w0, %t1; and.b32 %w0, %w0, 2097151; or.b32 %exp_tag, %gen_hi, %w0;\n"
       << "  bra L_same_ipg;\n"
       << "L_itlb_hit:\n"
       << "  ld.global.u64 %i_rpage, [%t3 + " << offsetof(CpuTlb, ipa) << "];\n"
       << "  mov.u64 %i_vpg, %t0;\n"
       << "  shr.u64 %t1, %i_rpage, %uop_tsh; cvt.u32.u64 %w0, %t1; and.b32 %w0, %w0, 2097151; or.b32 %exp_tag, %gen_hi, %w0;\n"
       << "L_same_ipg:\n"
       << "  and.b64 %t0, %pc, 1; setp.ne.u64 %p0, %t0, 0; @%p0 bra L_slow_exit;\n"
       << "  and.b64 %t0, %pc, 4095;\n"
       << "  add.u64 %i_roff, %i_rpage, %t0;\n"
       // Overlap 128-bit coherent per-hart uop_cache fetch with JIT lookup & profiling!
       << "  shr.u64 %t1, %i_roff, 1; cvt.u32.u64 %w0, %t1; and.b32 %w0, %w0, %uop_mask; or.b32 %w0, %w0, %uop_base;\n"
       << "  mul.wide.u32 %t1, %w0, 16; add.u64 %uptr, %uops, %t1;\n"
       << "  ld.global.v4.u32 {%uw0, %uw1, %uw2, %uw3}, [%uptr];\n"
       // Instant (<25 cycle!) in-kernel JIT re-entry as soon as %p_prog is true!
       << "  setp.eq.u64 %p0, %jtbl, 0; @%p0 bra L_have_uop;\n"
       << "  add.u64 %t5, %i_roff, " << PHYS_RAM_BASE << ";\n"
       << "  ld.global.u32 %w0, [%vm + " << offsetof(VmState, jit_hash_mask) << "]; cvt.u64.u32 %t7, %w0;\n"
       << "  shr.u64 %t6, %t5, 1; and.b64 %t6, %t6, %t7;\n"
       << "  shl.b64 %t7, %t6, 4; add.u64 %t7, %jtbl, %t7;\n"
       << "  ld.global.u64 %t4, [%t7 + 0];\n"
       << "  setp.ne.u64 %p0, %t4, %t5; @%p0 bra L_do_prof;\n"
       << "  ld.global.u32 %w0, [%t7 + 8]; ld.global.u32 %w1, [%t7 + 12];\n"
       << "  setp.gt.u32 %p0, %w0, 0; setp.eq.and.u32 %p0, %w1, %jep, %p0;\n"
       << "  @!%p0 bra L_do_prof;\n"
       << "  @!%p_prog bra L_have_uop;\n"
       // Compiled block hit AND forward progress made -> return straight to Native SASS!
       << "  mov.u32 %ret_slot, %w0;\n"
       << "  setp.ne.u32 %p0, %ctx_dirty, 0;\n"
       << "  selp.u32 %ret_act, " << MK_ACTION_RELOAD_CTX_RESUME_JIT << ", " << MK_ACTION_RESUME_JIT << ", %p0;\n"
       << "  bra L_exit;\n"
       << "L_do_prof:\n"
       << "  setp.eq.u32 %p_cold, 0, 0;\n"
       << "  ld.global.u64 %t4, [%vm + " << offsetof(VmState, prof_counts) << "];\n"
       << "  setp.eq.u64 %p0, %t4, 0; @%p0 bra L_have_uop;\n"
       << "  ld.global.u32 %w6, [%vm + " << offsetof(VmState, num_cpus) << "];\n"
       << "  ld.global.u32 %w7, [%vm + " << offsetof(VmState, last_active_harts) << "];\n"
       << "  setp.le.u32 %p0, %w7, 16; @%p0 bra L_prof_direct;\n"
       << "  cvt.u32.u64 %w2, %t6; and.b32 %w2, %w2, 127; shl.b32 %w2, %w2, 1; add.u32 %w2, %pbase, %w2;\n"
       << "  ld.shared.u16 %w3, [%w2]; add.u32 %w3, %w3, 1; st.shared.u16 [%w2], %w3;\n"
       << "  and.b32 %w4, %w3, 7; setp.ne.u32 %p0, %w4, 1; @%p0 bra L_have_uop;\n"
       << "  mov.u32 %w5, 8; shl.b64 %t7, %t6, 2; add.u64 %t7, %t4, %t7; bra L_prof_atom;\n"
       << "L_prof_direct:\n"
       << "  mov.u32 %w5, 1; shl.b64 %t7, %t6, 2; add.u64 %t7, %t4, %t7;\n"
       << "  setp.eq.u32 %p0, %w6, 1; @!%p0 bra L_prof_atom;\n"
       << "  ld.global.u32 %w0, [%t7]; add.u32 %w1, %w0, 1; st.global.u32 [%t7], %w1; bra L_prof_chk;\n"
       << "L_prof_atom:\n"
       << "  atom.global.add.u32 %w0, [%t7], %w5; add.u32 %w1, %w0, %w5;\n"
       << "L_prof_chk:\n"
       << "  ld.global.u32 %w7, [%vm + " << offsetof(VmState, jit_hot_thresh) << "];\n"
       << "  setp.lt.u32 %p0, %w0, %w7; setp.ge.and.u32 %p0, %w1, %w7, %p0;\n"
       << "  and.b32 %w4, %w1, 4095; setp.gt.u32 %p1, %w1, %w7; setp.lt.and.u32 %p1, %w4, %w5, %p1;\n"
       << "  or.pred %p0, %p0, %p1; @!%p0 bra L_have_uop;\n"
       << "  ld.global.u64 %t4, [%vm + " << offsetof(VmState, bridge) << "];\n"
       << "  setp.eq.u64 %p0, %t4, 0; @%p0 bra L_have_uop;\n"
       << "  add.u64 %t7, %t4, " << offsetof(HostBridge, hot_queue_tail) << ";\n"
       << "  atom.sys.global.add.u32 %w1, [%t7], 1;\n"
       << "  ld.global.cv.u32 %w2, [%t4 + " << offsetof(HostBridge, hot_queue_head) << "];\n"
       << "  sub.u32 %w3, %w1, %w2; setp.ge.u32 %p0, %w3, " << (HOT_QUEUE_SIZE - 1u) << "; @%p0 bra L_have_uop;\n"
       << "  and.b32 %w1, %w1, " << (HOT_QUEUE_SIZE - 1u) << "; mul.wide.u32 %t7, %w1, 8;\n"
       << "  add.u64 %t7, %t4, %t7; st.global.wt.u64 [%t7 + " << offsetof(HostBridge, hot_queue_pcs) << "], %t5;\n"
       << "  membar.sys;\n"
       << "  bra L_have_uop;\n\n";

    ss << "L_seq_next:\n"
       << "  cvt.u64.u32 %t0, %ilen; add.u64 %pc, %pc, %t0; add.u64 %i_roff, %i_roff, %t0;\n"
       << "  @!%p_pf bra L_branch_target;\n"
       << "  mov.u32 %uw0, %nw0; mov.u32 %uw1, %nw1; mov.u32 %uw2, %nw2; mov.u32 %uw3, %nw3;\n";

    ss << "L_have_uop:\n"
       << "  setp.ne.u32 %p0, %uw0, %exp_tag; @%p0 bra L_uop_miss;\n"
       << "L_have_uop_ok:\n"
       << "  and.b32 %uid,   %uw1, 255;\n"
       << "  bfe.u32 %rd,    %uw1, 8, 5;\n"
       << "  bfe.u32 %rs1,   %uw1, 13, 5;\n"
       << "  bfe.u32 %rs2,   %uw1, 18, 5;\n"
       << "  bfe.u32 %ilen,  %uw1, 23, 4;\n"
       << "  setp.eq.u32 %p0, %uid, 0; @%p0 bra L_mk_special_sys;\n"
       << "  bfe.u32 %w2,    %uw1, 27, 1;\n"
       << "  bfe.u32 %w0,    %uw1, 28, 1;\n"
       << "  bfe.u32 %has1,  %uw1, 29, 1;\n"
       << "  bfe.u32 %has2,  %uw1, 30, 1;\n"
       << "  cvt.u64.u32 %t0, %ilen; add.u64 %n_roff, %i_roff, %t0;\n"
       << "  and.b64 %t1, %n_roff, 4095; setp.eq.u32 %p_pf, %w2, 0; setp.le.and.u64 %p_pf, %t1, 4092, %p_pf;\n"
       << "  and.b64 %t2, %n_roff, 18446744073709547520; setp.eq.and.u64 %p_pf, %t2, %i_rpage, %p_pf;\n"
       << "  shr.u64 %t3, %n_roff, 1; cvt.u32.u64 %w4, %t3; and.b32 %w4, %w4, %uop_mask; or.b32 %w4, %w4, %uop_base;\n"
       << "  mul.wide.u32 %t3, %w4, 16; add.u64 %nuptr, %uops, %t3;\n"
       << "  @%p_pf ld.global.v4.u32 {%nw0, %nw1, %nw2, %nw3}, [%nuptr];\n"
       << "  setp.ne.u32 %p0, %has1, 0; setp.eq.and.u32 %p1, %rs1, %last_rd, %p0; setp.ne.and.u32 %p2, %rs1, %last_rd, %p0;\n"
       << "  mov.u64 %va, 0; @%p1 mov.u64 %va, %last_val;\n"
       << "  shl.b32 %w4, %rs1, 3; add.u32 %w4, %sbase, %w4; @%p2 ld.shared.u64 %va, [%w4];\n"
       << "  setp.ne.u32 %p3, %has2, 0; setp.eq.and.u32 %p4, %rs2, %last_rd, %p3; setp.ne.and.u32 %p5, %rs2, %last_rd, %p3;\n"
       << "  mov.u64 %vb, 0; @%p4 mov.u64 %vb, %last_val;\n"
       << "  shl.b32 %w5, %rs2, 3; add.u32 %w5, %sbase, %w5; @%p5 ld.shared.u64 %vb, [%w5];\n"
       << "  add.u32 %w1, %w0, 1; cvt.u64.u32 %t0, %w1; add.u64 %tot_insns, %tot_insns, %t0; sub.u32 %rem, %rem, %w1;\n"
       << "  setp.eq.u32 %p_prog, 0, 0;\n"
       << "  cvt.s64.s32 %vimm, %uw2;\n"
       << "L_jt: .branchtargets\n"
       << "  L_undo_exit,\n"
       << "  L_ADDI, L_SLTI, L_SLTIU, L_XORI, L_ORI, L_ANDI,\n"
       << "  L_SLLI, L_SRLI, L_SRAI, L_ADDIW, L_SLLIW, L_SRLIW, L_SRAIW,\n"
       << "  L_ADD, L_SLL, L_SLT, L_SLTU, L_XOR, L_SRL, L_OR, L_AND, L_SUB, L_SRA,\n"
       << "  L_ADDW, L_SUBW, L_SLLW, L_SRLW, L_SRAW,\n"
       << "  L_MUL, L_MULH, L_MULHSU, L_MULHU, L_DIV, L_DIVU, L_REM, L_REMU,\n"
       << "  L_MULW, L_DIVW, L_DIVUW, L_REMW, L_REMUW,\n"
       << "  L_LUI, L_AUIPC, L_JAL, L_JALR,\n"
       << "  L_BEQ, L_BNE, L_BLT, L_BGE, L_BLTU, L_BGEU,\n"
       << "  L_LB, L_LH, L_LW, L_LD, L_LBU, L_LHU, L_LWU, L_FLW, L_FLD, L_AMO_LR,\n"
       << "  L_SB, L_SH, L_SW, L_SD, L_FSW, L_FSD, L_AMO_RW,\n"
       << "  L_LI32, L_AUIPC_ADDI, L_SLLI_ADDI, L_SLLI_ADD, L_ANDI_BEQZ, L_ANDI_BNEZ,\n"
       << "  L_ECALL, L_SRET, L_FAST_CSR, L_FENCE, L_FP_OP, L_FP_FMA;\n"
       << "  brx.idx %uid, L_jt;\n\n";

    // ---- Megakernel Inline System Handler for `uid == 0` (`SATP`, `SFENCE.VMA`, `WFI`, `FENCE.I`, `sip`/`scounteren`/`senvcfg`) ----
    ss << "L_mk_special_sys:\n"
       // %uw3 holds canonical 32-bit instruction!
       << "  and.b32 %w0, %uw3, 127;\n"
       // FENCE.I: (insn & 0x707F) == 0x100F (4111) -> O(1) uop_epoch bump without flushing compiled SASS!
       << "  and.b32 %w1, %uw3, 28799; setp.ne.u32 %p0, %w1, 4111; @%p0 bra L_sys_chk73;\n"
       << "  membar.gl; atom.global.add.u32 %w0, [%vm + " << offsetof(VmState, uop_epoch) << "], 1; add.u32 %uep, %w0, 1;\n"
       << "  add.u32 %w0, %jep, %uep; and.b32 %gen_hi, %w0, 1023; shl.b32 %gen_hi, %gen_hi, 21; or.b32 %gen_hi, %gen_hi, 2147483648; mov.u64 %i_vpg, 1;\n"
       << "  add.u64 %tot_insns, %tot_insns, 1; sub.u32 %rem, %rem, 1; setp.eq.u32 %p_prog, 0, 0;\n"
       << "  cvt.u64.u32 %t0, %ilen; add.u64 %pc, %pc, %t0; bra L_branch_target;\n"
       << "L_sys_chk73:\n"
       << "  setp.ne.u32 %p0, %w0, 115; @%p0 bra L_slow_exit;\n"
       << "  bfe.u32 %w1, %uw3, 12, 3;\n" // f3
       << "  setp.ne.u32 %p0, %w1, 0; @%p0 bra L_sys_csr;\n"
       // SFENCE.VMA: (insn & 0xFE007FFF) == 0x12000073 (301989907)
       << "  and.b32 %w2, %uw3, 4261445631; setp.ne.u32 %p0, %w2, 301989907; @%p0 bra L_sys_chk_wfi;\n"
       << "  setp.eq.u32 %p0, %priv, 0; @%p0 bra L_slow_exit;\n"
       << "  and.b64 %t0, %sst, " << (1ULL << 20) << "; setp.eq.u32 %p0, %priv, 1; setp.ne.and.u64 %p0, %t0, 0, %p0; @%p0 bra L_slow_exit;\n"
       << "  add.u64 %tot_insns, %tot_insns, 1; sub.u32 %rem, %rem, 1; setp.eq.u32 %p_prog, 0, 0;\n"
       << "  cvt.u64.u32 %t0, %ilen; add.u64 %pc, %pc, %t0;\n"
       // Full local TLB flush (CpuTlb + SMEM s_tlb + L2 epoch) ensures 2 MiB megapage / 1 GiB gigapage 4 KB sub-entries are 100% invalidated!
       << "  mov.u32 %fl_ret, 3; bra L_do_flush_all_tlbs;\n"
       // WFI: insn == 0x10500073 (273678451)
       << "L_sys_chk_wfi:\n"
       << "  setp.ne.u32 %p0, %uw3, 273678451; @%p0 bra L_slow_exit;\n"
       << "  setp.eq.u32 %p0, %priv, 0; @%p0 bra L_slow_exit;\n"
       << "  add.u64 %tot_insns, %tot_insns, 1; sub.u32 %rem, %rem, 1; setp.eq.u32 %p_prog, 0, 0;\n"
       << "  cvt.u64.u32 %t0, %ilen; add.u64 %pc, %pc, %t0;\n"
       // Check if (mip & sie) != 0 before parking in WFI (Dekker fence matching rv64_exec.cuh!)
       << "  ld.global.u64 %t1, [%cpu + " << offsetof(CpuState, sie) << "];\n"
       << "  ld.global.u32 %w0, [%cpu + " << offsetof(CpuState, pending_sip) << "]; cvt.u64.u32 %t2, %w0;\n"
       << "  ld.global.u64 %t3, [%cpu + " << offsetof(CpuState, stimecmp) << "];\n"
       << "  mov.u64 %t4, %globaltimer; ld.global.u64 %t5, [%vm + " << offsetof(VmState, boot_globaltimer_ns) << "];\n"
       << "  sub.u64 %t4, %t4, %t5; ld.global.u32 %w0, [%vm + " << offsetof(VmState, time_shift) << "]; shr.u64 %t4, %t4, %w0;\n"
       << "  ld.global.u64 %t5, [%vm + " << offsetof(VmState, time_warp_ticks) << "]; add.u64 %t4, %t4, %t5;\n"
       << "  setp.ge.u64 %p0, %t4, %t3; @%p0 or.b64 %t2, %t2, " << IRQ_BIT_STIP << ";\n"
       << "  and.b64 %t2, %t2, %t1; setp.ne.u64 %p0, %t2, 0; @%p0 mov.u32 %bchk, 255; @%p0 bra L_branch_target;\n"
       << "  add.u64 %t0, %cpu, " << offsetof(CpuState, state) << ";\n"
       << "  atom.global.exch.b32 %w0, [%t0], " << HART_WFI << ";\n"
       << "  membar.gl;\n"
       // Dekker re-check after parking in HART_WFI!
       << "  ld.global.u32 %w0, [%cpu + " << offsetof(CpuState, pending_sip) << "]; cvt.u64.u32 %t2, %w0;\n"
       << "  mov.u64 %t4, %globaltimer; ld.global.u64 %t5, [%vm + " << offsetof(VmState, boot_globaltimer_ns) << "];\n"
       << "  sub.u64 %t4, %t4, %t5; ld.global.u32 %w0, [%vm + " << offsetof(VmState, time_shift) << "]; shr.u64 %t4, %t4, %w0;\n"
       << "  ld.global.u64 %t5, [%vm + " << offsetof(VmState, time_warp_ticks) << "]; add.u64 %t4, %t4, %t5;\n"
       << "  setp.ge.u64 %p0, %t4, %t3; @%p0 or.b64 %t2, %t2, " << IRQ_BIT_STIP << ";\n"
       << "  and.b64 %t2, %t2, %t1; setp.eq.u64 %p0, %t2, 0; @%p0 bra L_exit;\n"
       << "  atom.global.exch.b32 %w0, [%t0], " << HART_RUNNING << ";\n"
       << "  mov.u32 %bchk, 255; bra L_branch_target;\n"
       // Extra S-mode CSRs: satp (0x180=384), sip (0x144=324), scounteren (0x106=262), senvcfg (0x10A=266)
       << "L_sys_csr:\n"
       << "  setp.eq.u32 %p0, %w1, 4; setp.eq.or.u32 %p0, %priv, 0, %p0; @%p0 bra L_slow_exit;\n"
       << "  bfe.u32 %w2, %uw3, 20, 12;\n" // csr
       << "  and.b32 %w3, %w1, 3;\n" // sub: 1=RW, 2=RS, 3=RC
       << "  setp.eq.u32 %p6, %w3, 1; setp.ne.or.u32 %p6, %rs1, 0, %p6;\n" // %p6 = do_write
       // Compute write source operand %t2 (zimm if f3>=5 else s_x[rs1])
       << "  mov.u64 %va, 0; setp.ne.u32 %p0, %rs1, 0; setp.lt.and.u32 %p0, %w1, 5, %p0;\n"
       << "  shl.b32 %w4, %rs1, 3; add.u32 %w4, %sbase, %w4; @%p0 ld.shared.u64 %va, [%w4];\n"
       << "  setp.ge.u32 %p1, %w1, 5; cvt.u64.u32 %t2, %rs1; selp.u64 %t2, %t2, %va, %p1;\n"
       << "  setp.eq.u32 %p0, %w2, 384; @%p0 bra L_sys_satp;\n"
       << "  setp.eq.u32 %p0, %w2, 324; @%p0 bra L_sys_sip;\n"
       << "  setp.eq.u32 %p0, %w2, 262; @%p0 bra L_sys_scnt;\n"
       << "  setp.eq.u32 %p0, %w2, 266; @%p0 bra L_sys_senv;\n"
       << "  bra L_slow_exit;\n"
       // SATP (0x180)
       << "L_sys_satp:\n"
       << "  and.b64 %t0, %sst, " << (1ULL << 20) << "; setp.eq.u32 %p0, %priv, 1; setp.ne.and.u64 %p0, %t0, 0, %p0; @%p0 bra L_slow_exit;\n"
       << "  ld.global.u64 %vres, [%cpu + " << offsetof(CpuState, satp) << "];\n"
       << "  add.u64 %tot_insns, %tot_insns, 1; sub.u32 %rem, %rem, 1; setp.eq.u32 %p_prog, 0, 0;\n"
       << "  setp.ne.u32 %p0, %rd, 0; @%p0 mov.u32 %last_rd, %rd; @%p0 mov.u64 %last_val, %vres;\n"
       << "  shl.b32 %w4, %rd, 3; add.u32 %w4, %sbase, %w4; @%p0 st.shared.u64 [%w4], %vres;\n"
       << "  cvt.u64.u32 %t0, %ilen; add.u64 %pc, %pc, %t0;\n"
       << "  @!%p6 bra L_branch_target;\n"
       << "  or.b64 %t3, %vres, %t2; not.b64 %t4, %t2; and.b64 %t4, %vres, %t4;\n"
       << "  setp.eq.u32 %p2, %w3, 1; setp.eq.u32 %p3, %w3, 2;\n"
       << "  selp.u64 %t5, %t3, %t4, %p3; selp.u64 %t5, %t2, %t5, %p2;\n"
       // WARL: accept mode 0, 8, 9 only; ignore unsupported (e.g. Sv57)
       << "  shr.u64 %t6, %t5, 60; cvt.u32.u64 %w4, %t6;\n"
       << "  setp.ne.u32 %p0, %w4, 0; setp.ne.and.u32 %p0, %w4, 8, %p0; setp.ne.and.u32 %p0, %w4, 9, %p0; @%p0 bra L_branch_target;\n"
       << "  setp.eq.u64 %p0, %t5, %vres; @%p0 bra L_branch_target;\n"
       << "  st.global.u64 [%cpu + " << offsetof(CpuState, satp) << "], %t5;\n"
       << "  and.b64 %satp_root, %t5, 17592186044415; shl.b64 %satp_root, %satp_root, 12;\n"
       << "  mov.u32 %w_mode, %w4; setp.eq.u32 %p0, %priv, " << PRIV_M << "; @%p0 mov.u32 %w_mode, 0;\n"
       << "  and.b64 %tlb_hi, %tlb_hi, " << ~((0xFFFFULL << 44) | (1ULL << 60)) << ";\n"
       << "  shr.u64 %t6, %t5, 44; and.b64 %t6, %t6, 65535; shl.b64 %t6, %t6, 44; or.b64 %tlb_hi, %tlb_hi, %t6;\n"
       << "  setp.ne.u32 %p0, %w_mode, 0; selp.u64 %t6, " << (1ULL << 60) << ", 0, %p0; or.b64 %tlb_hi, %tlb_hi, %t6;\n"
       << "  mov.u32 %fl_ret, 2; bra L_do_flush_all_tlbs;\n"
       << "L_satp_after_fl:\n"
       << "  bra L_branch_target;\n"
       // SIP (0x144): only SSIP is writable by S-mode
       << "L_sys_sip:\n"
       << "  ld.global.u32 %w4, [%cpu + " << offsetof(CpuState, pending_sip) << "]; cvt.u64.u32 %vres, %w4;\n"
       << "  ld.global.u64 %t3, [%cpu + " << offsetof(CpuState, stimecmp) << "];\n"
       << "  mov.u64 %t4, %globaltimer; ld.global.u64 %t5, [%vm + " << offsetof(VmState, boot_globaltimer_ns) << "];\n"
       << "  sub.u64 %t4, %t4, %t5; ld.global.u32 %w4, [%vm + " << offsetof(VmState, time_shift) << "]; shr.u64 %t4, %t4, %w4;\n"
       << "  ld.global.u64 %t5, [%vm + " << offsetof(VmState, time_warp_ticks) << "]; add.u64 %t4, %t4, %t5;\n"
       << "  setp.ge.u64 %p0, %t4, %t3; @%p0 or.b64 %vres, %vres, " << IRQ_BIT_STIP << ";\n"
       << "  and.b64 %vres, %vres, " << (IRQ_BIT_SEIP | IRQ_BIT_STIP | IRQ_BIT_SSIP) << ";\n"
       << "  add.u64 %tot_insns, %tot_insns, 1; sub.u32 %rem, %rem, 1; setp.eq.u32 %p_prog, 0, 0;\n"
       << "  setp.ne.u32 %p0, %rd, 0; @%p0 mov.u32 %last_rd, %rd; @%p0 mov.u64 %last_val, %vres;\n"
       << "  shl.b32 %w4, %rd, 3; add.u32 %w4, %sbase, %w4; @%p0 st.shared.u64 [%w4], %vres;\n"
       << "  cvt.u64.u32 %t0, %ilen; add.u64 %pc, %pc, %t0;\n"
       << "  @!%p6 bra L_branch_target;\n"
       << "  or.b64 %t3, %vres, %t2; not.b64 %t4, %t2; and.b64 %t4, %vres, %t4;\n"
       << "  setp.eq.u32 %p2, %w3, 1; setp.eq.u32 %p3, %w3, 2;\n"
       << "  selp.u64 %t5, %t3, %t4, %p3; selp.u64 %t5, %t2, %t5, %p2;\n"
       << "  add.u64 %t6, %cpu, " << offsetof(CpuState, pending_sip) << ";\n"
       << "  and.b64 %t5, %t5, " << IRQ_BIT_SSIP << "; setp.ne.u64 %p0, %t5, 0;\n"
       << "  @%p0  atom.global.or.b32  %w4, [%t6], " << (uint32_t)IRQ_BIT_SSIP << ";\n"
       << "  @!%p0 atom.global.and.b32 %w4, [%t6], " << ~(uint32_t)IRQ_BIT_SSIP << ";\n"
       << "  mov.u32 %bchk, 255; bra L_branch_target;\n"
       // scounteren (0x106) / senvcfg (0x10A)
       << "L_sys_scnt:\n"
       << "  mov.u64 %t0, " << offsetof(CpuState, scounteren) << "; bra L_sys_rw_plain;\n"
       << "L_sys_senv:\n"
       << "  mov.u64 %t0, " << offsetof(CpuState, senvcfg) << ";\n"
       << "L_sys_rw_plain:\n"
       << "  add.u64 %t1, %cpu, %t0; ld.global.u64 %vres, [%t1];\n"
       << "  add.u64 %tot_insns, %tot_insns, 1; sub.u32 %rem, %rem, 1; setp.eq.u32 %p_prog, 0, 0;\n"
       << "  setp.ne.u32 %p0, %rd, 0; @%p0 mov.u32 %last_rd, %rd; @%p0 mov.u64 %last_val, %vres;\n"
       << "  shl.b32 %w4, %rd, 3; add.u32 %w4, %sbase, %w4; @%p0 st.shared.u64 [%w4], %vres;\n"
       << "  cvt.u64.u32 %t0, %ilen; add.u64 %pc, %pc, %t0;\n"
       << "  @!%p6 bra L_branch_target;\n"
       << "  or.b64 %t3, %vres, %t2; not.b64 %t4, %t2; and.b64 %t4, %vres, %t4;\n"
       << "  setp.eq.u32 %p2, %w3, 1; setp.eq.u32 %p3, %w3, 2;\n"
       << "  selp.u64 %t5, %t3, %t4, %p3; selp.u64 %t5, %t2, %t5, %p2;\n"
       << "  st.global.u64 [%t1], %t5; bra L_branch_target;\n\n";

    ss << "L_wb_seq:\n"
       << "  setp.eq.u32 %p0, %rd, 0; @%p0 bra L_seq_next;\n"
       << "  mov.u32 %last_rd, %rd; mov.u64 %last_val, %vres;\n"
       << "  shl.b32 %w4, %rd, 3; add.u32 %w4, %sbase, %w4; st.shared.u64 [%w4], %vres;\n"
       << "  bra L_seq_next;\n\n";

    auto emit_wb_br = [&]() {
        ss << "  setp.ne.u32 %p0, %rd, 0; @%p0 mov.u32 %last_rd, %rd; @%p0 mov.u64 %last_val, %vres;\n"
           << "  shl.b32 %w4, %rd, 3; add.u32 %w4, %sbase, %w4; @%p0 st.shared.u64 [%w4], %vres;\n";
    };

    // ---- Integer ALU, M, Upper, Branches, Jumps ----
    ss << "L_ADDI:  add.u64 %vres, %va, %vimm; bra L_wb_seq;\n"
       << "L_SLTI:  setp.lt.s64 %p0, %va, %vimm; selp.u64 %vres, 1, 0, %p0; bra L_wb_seq;\n"
       << "L_SLTIU: setp.lt.u64 %p0, %va, %vimm; selp.u64 %vres, 1, 0, %p0; bra L_wb_seq;\n"
       << "L_XORI:  xor.b64 %vres, %va, %vimm; bra L_wb_seq;\n"
       << "L_ORI:   or.b64  %vres, %va, %vimm; bra L_wb_seq;\n"
       << "L_ANDI:  and.b64 %vres, %va, %vimm; bra L_wb_seq;\n"
       << "L_SLLI:  shl.b64 %vres, %va, %uw2;  bra L_wb_seq;\n"
       << "L_SRLI:  shr.u64 %vres, %va, %uw2;  bra L_wb_seq;\n"
       << "L_SRAI:  shr.s64 %vres, %va, %uw2;  bra L_wb_seq;\n"
       << "L_ADDIW: cvt.u32.u64 %w0, %va; add.u32 %w0, %w0, %uw2; cvt.s64.s32 %vres, %w0; bra L_wb_seq;\n"
       << "L_SLLIW: cvt.u32.u64 %w0, %va; shl.b32 %w0, %w0, %uw2; cvt.s64.s32 %vres, %w0; bra L_wb_seq;\n"
       << "L_SRLIW: cvt.u32.u64 %w0, %va; shr.u32 %w0, %w0, %uw2; cvt.s64.s32 %vres, %w0; bra L_wb_seq;\n"
       << "L_SRAIW: cvt.u32.u64 %w0, %va; shr.s32 %w0, %w0, %uw2; cvt.s64.s32 %vres, %w0; bra L_wb_seq;\n";

    ss << "L_ADD:  add.u64 %vres, %va, %vb; bra L_wb_seq;\n"
       << "L_SUB:  sub.u64 %vres, %va, %vb; bra L_wb_seq;\n"
       << "L_SLL:  cvt.u32.u64 %w0, %vb; and.b32 %w0, %w0, 63; shl.b64 %vres, %va, %w0; bra L_wb_seq;\n"
       << "L_SLT:  setp.lt.s64 %p0, %va, %vb; selp.u64 %vres, 1, 0, %p0; bra L_wb_seq;\n"
       << "L_SLTU: setp.lt.u64 %p0, %va, %vb; selp.u64 %vres, 1, 0, %p0; bra L_wb_seq;\n"
       << "L_XOR:  xor.b64 %vres, %va, %vb; bra L_wb_seq;\n"
       << "L_SRL:  cvt.u32.u64 %w0, %vb; and.b32 %w0, %w0, 63; shr.u64 %vres, %va, %w0; bra L_wb_seq;\n"
       << "L_SRA:  cvt.u32.u64 %w0, %vb; and.b32 %w0, %w0, 63; shr.s64 %vres, %va, %w0; bra L_wb_seq;\n"
       << "L_OR:   or.b64  %vres, %va, %vb; bra L_wb_seq;\n"
       << "L_AND:  and.b64 %vres, %va, %vb; bra L_wb_seq;\n"
       << "L_ADDW: cvt.u32.u64 %w0, %va; cvt.u32.u64 %w1, %vb; add.u32 %w0, %w0, %w1; cvt.s64.s32 %vres, %w0; bra L_wb_seq;\n"
       << "L_SUBW: cvt.u32.u64 %w0, %va; cvt.u32.u64 %w1, %vb; sub.u32 %w0, %w0, %w1; cvt.s64.s32 %vres, %w0; bra L_wb_seq;\n"
       << "L_SLLW: cvt.u32.u64 %w0, %va; cvt.u32.u64 %w1, %vb; and.b32 %w1, %w1, 31; shl.b32 %w0, %w0, %w1; cvt.s64.s32 %vres, %w0; bra L_wb_seq;\n"
       << "L_SRLW: cvt.u32.u64 %w0, %va; cvt.u32.u64 %w1, %vb; and.b32 %w1, %w1, 31; shr.u32 %w0, %w0, %w1; cvt.s64.s32 %vres, %w0; bra L_wb_seq;\n"
       << "L_SRAW: cvt.u32.u64 %w0, %va; cvt.u32.u64 %w1, %vb; and.b32 %w1, %w1, 31; shr.s32 %w0, %w0, %w1; cvt.s64.s32 %vres, %w0; bra L_wb_seq;\n";

    ss << "L_MUL:    mul.lo.u64 %vres, %va, %vb; bra L_wb_seq;\n"
       << "L_MULH:   mul.hi.s64 %vres, %va, %vb; bra L_wb_seq;\n"
       << "L_MULHSU: mul.hi.u64 %t0, %va, %vb; setp.lt.s64 %p0, %va, 0; sub.u64 %t1, %t0, %vb; selp.u64 %vres, %t1, %t0, %p0; bra L_wb_seq;\n"
       << "L_MULHU:  mul.hi.u64 %vres, %va, %vb; bra L_wb_seq;\n"
       << "L_DIV:    setp.eq.u64 %p0, %vb, 0; setp.eq.u64 %p1, %va, 9223372036854775808; setp.eq.and.u64 %p1, %vb, 18446744073709551615, %p1; or.pred %p2, %p0, %p1; selp.u64 %t1, 1, %vb, %p2; div.s64 %t0, %va, %t1; selp.u64 %t0, 9223372036854775808, %t0, %p1; selp.u64 %vres, 18446744073709551615, %t0, %p0; bra L_wb_seq;\n"
       << "L_DIVU:   setp.eq.u64 %p0, %vb, 0; selp.u64 %t1, 1, %vb, %p0; div.u64 %t0, %va, %t1; selp.u64 %vres, 18446744073709551615, %t0, %p0; bra L_wb_seq;\n"
       << "L_REM:    setp.eq.u64 %p0, %vb, 0; setp.eq.u64 %p1, %va, 9223372036854775808; setp.eq.and.u64 %p1, %vb, 18446744073709551615, %p1; or.pred %p2, %p0, %p1; selp.u64 %t1, 1, %vb, %p2; rem.s64 %t0, %va, %t1; selp.u64 %t0, 0, %t0, %p1; selp.u64 %vres, %va, %t0, %p0; bra L_wb_seq;\n"
       << "L_REMU:   setp.eq.u64 %p0, %vb, 0; selp.u64 %t1, 1, %vb, %p0; rem.u64 %t0, %va, %t1; selp.u64 %vres, %va, %t0, %p0; bra L_wb_seq;\n"
       << "L_MULW:   cvt.u32.u64 %w0, %va; cvt.u32.u64 %w1, %vb; mul.lo.u32 %w0, %w0, %w1; cvt.s64.s32 %vres, %w0; bra L_wb_seq;\n"
       << "L_DIVW:   cvt.u32.u64 %w0, %va; cvt.u32.u64 %w1, %vb; setp.eq.u32 %p0, %w1, 0; setp.eq.u32 %p1, %w0, 2147483648; setp.eq.and.u32 %p1, %w1, 4294967295, %p1; or.pred %p2, %p0, %p1; selp.u32 %w2, 1, %w1, %p2; div.s32 %w0, %w0, %w2; selp.u32 %w0, 2147483648, %w0, %p1; selp.u32 %w0, 4294967295, %w0, %p0; cvt.s64.s32 %vres, %w0; bra L_wb_seq;\n"
       << "L_DIVUW:  cvt.u32.u64 %w0, %va; cvt.u32.u64 %w1, %vb; setp.eq.u32 %p0, %w1, 0; selp.u32 %w2, 1, %w1, %p0; div.u32 %w0, %w0, %w2; selp.u32 %w0, 4294967295, %w0, %p0; cvt.s64.s32 %vres, %w0; bra L_wb_seq;\n"
       << "L_REMW:   cvt.u32.u64 %w0, %va; cvt.u32.u64 %w1, %vb; setp.eq.u32 %p0, %w1, 0; setp.eq.u32 %p1, %w0, 2147483648; setp.eq.and.u32 %p1, %w1, 4294967295, %p1; or.pred %p2, %p0, %p1; selp.u32 %w2, 1, %w1, %p2; rem.s32 %w2, %w0, %w2; selp.u32 %w2, 0, %w2, %p1; selp.u32 %w0, %w0, %w2, %p0; cvt.s64.s32 %vres, %w0; bra L_wb_seq;\n"
       << "L_REMUW:  cvt.u32.u64 %w0, %va; cvt.u32.u64 %w1, %vb; setp.eq.u32 %p0, %w1, 0; selp.u32 %w2, 1, %w1, %p0; rem.u32 %w2, %w0, %w2; selp.u32 %w0, %w0, %w2, %p0; cvt.s64.s32 %vres, %w0; bra L_wb_seq;\n";

    ss << "L_LUI:        mov.u64 %vres, %vimm; bra L_wb_seq;\n"
       << "L_AUIPC:      add.u64 %vres, %pc, %vimm; bra L_wb_seq;\n"
       << "L_LI32:       mov.u64 %vres, %vimm; bra L_wb_seq;\n"
       << "L_AUIPC_ADDI: add.u64 %vres, %pc, %vimm; bra L_wb_seq;\n"
       << "L_SLLI_ADDI:  shl.b64 %t0, %va, %uw3; add.u64 %vres, %t0, %vimm; bra L_wb_seq;\n"
       << "L_SLLI_ADD:   shl.b64 %t0, %va, %uw3; add.u64 %vres, %t0, %vb;   bra L_wb_seq;\n"
       << "L_FENCE:      membar.gl; bra L_seq_next;\n"
       << "L_JAL:  cvt.u64.u32 %t0, %ilen; add.u64 %vres, %pc, %t0; add.u64 %pc, %pc, %vimm;\n";
    emit_wb_br();
    ss << "  bra L_branch_target;\n"
       << "L_JALR: cvt.u64.u32 %t0, %ilen; add.u64 %vres, %pc, %t0; add.u64 %t1, %va, %vimm; and.b64 %pc, %t1, 18446744073709551614;\n";
    emit_wb_br();
    ss << "  bra L_branch_target;\n";

    auto emit_br = [&](const char* nm, const char* cmp) {
        ss << "L_" << nm << ": setp." << cmp << " %p0, %va, %vb; @%p0 add.u64 %pc, %pc, %vimm; @%p0 bra L_branch_target; cvt.u64.u32 %t0, %ilen; add.u64 %pc, %pc, %t0; bra L_branch_target;\n";
    };
    emit_br("BEQ", "eq.u64"); emit_br("BNE", "ne.u64"); emit_br("BLT", "lt.s64");
    emit_br("BGE", "ge.s64"); emit_br("BLTU", "lt.u64"); emit_br("BGEU", "ge.u64");

    ss << "L_ANDI_BEQZ: cvt.s64.s32 %t0, %uw3; and.b64 %vres, %va, %t0;\n";
    emit_wb_br();
    ss << "  setp.eq.u64 %p0, %vres, 0; @%p0 add.u64 %pc, %pc, %vimm; @%p0 bra L_branch_target; cvt.u64.u32 %t0, %ilen; add.u64 %pc, %pc, %t0; bra L_branch_target;\n"
       << "L_ANDI_BNEZ: cvt.s64.s32 %t0, %uw3; and.b64 %vres, %va, %t0;\n";
    emit_wb_br();
    ss << "  setp.ne.u64 %p0, %vres, 0; @%p0 add.u64 %pc, %pc, %vimm; @%p0 bra L_branch_target; cvt.u64.u32 %t0, %ilen; add.u64 %pc, %pc, %t0; bra L_branch_target;\n\n";

    // ---- Inline ECALL (U-mode syscall trap AND S-mode Linux SBI TIME/PUTCHAR/DBCN/RFENCE!) ----
    ss << "L_ECALL:\n"
       << "  ld.global.u32 %w0, [%vm + " << offsetof(VmState, linux_sbi_mode) << "];\n"
       << "  setp.eq.u32 %p0, %priv, 1; setp.ne.and.u32 %p0, %w0, 0, %p0; @%p0 bra L_sbi_ecall;\n"
       << "  setp.ne.u32 %p0, %priv, 0; @%p0 bra L_undo_exit;\n"
       << "  ld.global.u64 %t0, [%cpu + " << offsetof(CpuState, medeleg) << "]; and.b64 %t0, %t0, 256;\n"
       << "  setp.eq.u32 %p0, %w0, 0; setp.eq.and.u64 %p0, %t0, 0, %p0; @%p0 bra L_undo_exit;\n"
       << "  add.u64 %t0, %vm, " << (offsetof(VmState, diag_exc_cnt) + 8u * 4u) << "; atom.global.add.u32 %w1, [%t0], 1;\n"
       << "  ld.global.u64 %t0, [%cpu + " << offsetof(CpuState, traps) << "]; add.u64 %t0, %t0, 1; st.global.u64 [%cpu + " << offsetof(CpuState, traps) << "], %t0;\n"
       << "  st.global.u32 [%cpu + " << offsetof(CpuState, lr_size) << "], 0;\n"
       << "  st.global.u64 [%cpu + " << offsetof(CpuState, sepc) << "], %pc;\n"
       << "  st.global.u64 [%cpu + " << offsetof(CpuState, scause) << "], 8;\n"
       << "  st.global.u64 [%cpu + " << offsetof(CpuState, stval) << "], 0;\n"
       << "  and.b64 %t1, %sst, " << MSTATUS_SIE << "; shl.b64 %t1, %t1, 4;\n"
       << "  and.b64 %sst, %sst, " << ~(MSTATUS_SIE | MSTATUS_SPIE | MSTATUS_SPP) << "; or.b64 %sst, %sst, %t1;\n"
       << "  st.global.u64 [%cpu + " << offsetof(CpuState, sstatus) << "], %sst;\n"
       << "  mov.u32 %priv, 1; st.global.u32 [%cpu + " << offsetof(CpuState, priv) << "], 1;\n"
       << "  and.b64 %tlb_hi, %tlb_hi, " << ~(3ULL << 40) << "; or.b64 %tlb_hi, %tlb_hi, " << (1ULL << 40) << ";\n"
       << "  mov.u64 %i_vpg, 1; mov.u64 %l0_r_vpg, 1; mov.u64 %l0_w_vpg, 1; mov.u32 %ctx_dirty, 1;\n"
       << "  ld.global.u64 %t2, [%cpu + " << offsetof(CpuState, stvec) << "]; and.b64 %pc, %t2, 18446744073709551612;\n"
       << "  bra L_branch_target;\n\n";

    // Inline Linux S-Mode SBI Hypervisor fast-paths!
    ss << "L_sbi_ecall:\n"
       << "  ld.shared.u64 %t0, [%sbase + 136];\n" // a7 = eid
       << "  ld.shared.u64 %t1, [%sbase + 128];\n" // a6 = fid
       << "  ld.shared.u64 %t2, [%sbase + 80];\n"  // a0
       << "  ld.shared.u64 %t3, [%sbase + 88];\n"  // a1
       // 1) SBI_EXT_TIME (0x54494D45, fid == 0)
       << "  setp.eq.u64 %p0, %t0, " << (uint64_t)0x54494D45u << "; setp.eq.and.u64 %p0, %t1, 0, %p0; @%p0 bra L_sbi_time;\n"
       // 2) Legacy SET_TIMER (eid == 0)
       << "  setp.eq.u64 %p0, %t0, 0; @%p0 bra L_sbi_leg_time;\n"
       // 3) Legacy CONSOLE_PUTCHAR (eid == 1)
       << "  setp.eq.u64 %p0, %t0, 1; @%p0 bra L_sbi_leg_putc;\n"
       // 4) SBI_EXT_DBCN (0x4442434E, fid == 0 or 2)
       << "  setp.eq.u64 %p0, %t0, " << (uint64_t)0x4442434Eu << "; @%p0 bra L_sbi_dbcn;\n"
       // 5) SBI_EXT_RFENCE (0x52464E43, fid in 0..2)
       << "  setp.eq.u64 %p0, %t0, " << (uint64_t)0x52464E43u << "; setp.le.and.u64 %p0, %t1, 2, %p0; @%p0 bra L_sbi_rfence;\n"
       // 6) SBI_EXT_IPI (0x735049, fid == 0)
       << "  setp.eq.u64 %p0, %t0, " << (uint64_t)0x735049u << "; setp.eq.and.u64 %p0, %t1, 0, %p0; @%p0 bra L_sbi_ipi;\n"
       // 7) SBI_EXT_HSM (0x48534D = 4739917, fid in 0..2: HART_START / HART_STOP / HART_GET_STATUS)
       << "  setp.eq.u64 %p0, %t0, " << (uint64_t)0x48534Du << "; setp.le.and.u64 %p0, %t1, 2, %p0; @%p0 bra L_sbi_hsm;\n"
       << "  bra L_undo_exit;\n"
       << "L_sbi_time:\n"
       << "  st.global.u64 [%cpu + " << offsetof(CpuState, stimecmp) << "], %t2;\n"
       << "  add.u64 %t4, %cpu, " << offsetof(CpuState, pending_sip) << ";\n"
       << "  atom.global.and.b32 %w0, [%t4], " << ~(uint32_t)IRQ_BIT_STIP << ";\n"
       << "  st.shared.u64 [%sbase + 80], %rz; st.shared.u64 [%sbase + 88], %rz; mov.u32 %last_rd, 0;\n"
       << "  add.u64 %pc, %pc, 4; bra L_branch_target;\n"
       << "L_sbi_leg_time:\n"
       << "  st.global.u64 [%cpu + " << offsetof(CpuState, stimecmp) << "], %t2;\n"
       << "  add.u64 %t4, %cpu, " << offsetof(CpuState, pending_sip) << ";\n"
       << "  atom.global.and.b32 %w0, [%t4], " << ~(uint32_t)IRQ_BIT_STIP << ";\n"
       << "  st.shared.u64 [%sbase + 80], %rz; mov.u32 %last_rd, 0;\n"
       << "  add.u64 %pc, %pc, 4; bra L_branch_target;\n"
       << "L_sbi_leg_putc:\n"
       << "  ld.global.u64 %gptr, [%vm + " << offsetof(VmState, bridge) << "];\n"
       << "  setp.eq.u64 %p0, %gptr, 0; @%p0 bra L_sbi_putc_ret;\n"
       << "  add.u64 %t4, %gptr, " << offsetof(HostBridge, uart_tx_lock) << ";\n"
       << "L_sbi_lk1:\n"
       << "  atom.sys.global.exch.b32 %w0, [%t4], 1; setp.ne.u32 %p0, %w0, 0; @%p0 bra L_sbi_lk1;\n"
       << "  ld.global.cv.u32 %w1, [%gptr + " << offsetof(HostBridge, uart_tx_tail) << "];\n"
       << "  ld.global.cv.u32 %w2, [%gptr + " << offsetof(HostBridge, uart_tx_head) << "];\n"
       << "  sub.u32 %w3, %w1, %w2; setp.ge.u32 %p0, %w3, " << (UART_TX_SIZE - 1u) << "; @%p0 bra L_sbi_ulk1;\n"
       << "  and.b32 %w4, %w1, " << (UART_TX_SIZE - 1u) << "; cvt.u64.u32 %t5, %w4; add.u64 %t5, %gptr, %t5;\n"
       << "  cvt.u32.u64 %w5, %t2; st.global.wt.u8 [%t5 + " << offsetof(HostBridge, uart_tx_buf) << "], %w5;\n"
       << "  membar.sys; add.u32 %w1, %w1, 1; st.global.wt.u32 [%gptr + " << offsetof(HostBridge, uart_tx_tail) << "], %w1; membar.sys;\n"
       << "L_sbi_ulk1:\n"
       << "  st.global.wt.u32 [%t4], 0;\n"
       << "L_sbi_putc_ret:\n"
       << "  st.shared.u64 [%sbase + 80], %rz; mov.u32 %last_rd, 0;\n"
       << "  add.u64 %pc, %pc, 4; bra L_branch_target;\n"
       << "L_sbi_dbcn:\n"
       << "  setp.eq.u64 %p0, %t1, 2; @%p0 bra L_sbi_dbcn_b;\n"
       << "  setp.ne.u64 %p0, %t1, 0; @%p0 bra L_undo_exit;\n"
       // DBCN CONSOLE_WRITE(n=a0(%t2), pa=a1(%t3))
       << "  setp.eq.u64 %p0, %t2, 0; @%p0 bra L_sbi_dbcn_done;\n"
       << "  setp.lt.u64 %p0, %t3, " << PHYS_RAM_BASE << "; @%p0 bra L_undo_exit;\n"
       << "  ld.global.u64 %t7, [%vm + " << offsetof(VmState, ram_size) << "];\n"
       << "  sub.u64 %t5, %t3, " << PHYS_RAM_BASE << "; add.u64 %t6, %t5, %t2; setp.gt.u64 %p0, %t6, %t7; @%p0 bra L_undo_exit;\n"
       << "  ld.global.u64 %gptr, [%vm + " << offsetof(VmState, bridge) << "];\n"
       << "  setp.eq.u64 %p0, %gptr, 0; @%p0 bra L_sbi_dbcn_done;\n"
       << "  add.u64 %t5, %ram, %t5;\n"
       << "  add.u64 %t4, %gptr, " << offsetof(HostBridge, uart_tx_lock) << ";\n"
       << "L_sbi_lk2:\n"
       << "  atom.sys.global.exch.b32 %w0, [%t4], 1; setp.ne.u32 %p0, %w0, 0; @%p0 bra L_sbi_lk2;\n"
       << "  ld.global.cv.u32 %w1, [%gptr + " << offsetof(HostBridge, uart_tx_tail) << "];\n"
       << "  ld.global.cv.u32 %w2, [%gptr + " << offsetof(HostBridge, uart_tx_head) << "];\n"
       << "  mov.u64 %t6, 0;\n"
       << "L_sbi_dbcn_lp:\n"
       << "  setp.ge.u64 %p0, %t6, %t2; @%p0 bra L_sbi_dbcn_end;\n"
       << "  sub.u32 %w3, %w1, %w2; setp.ge.u32 %p0, %w3, " << (UART_TX_SIZE - 1u) << "; @%p0 bra L_sbi_dbcn_end;\n"
       << "  add.u64 %t7, %t5, %t6; ld.global.u8 %w5, [%t7];\n"
       << "  and.b32 %w4, %w1, " << (UART_TX_SIZE - 1u) << "; cvt.u64.u32 %t7, %w4; add.u64 %t7, %gptr, %t7;\n"
       << "  st.global.wt.u8 [%t7 + " << offsetof(HostBridge, uart_tx_buf) << "], %w5;\n"
       << "  add.u32 %w1, %w1, 1; add.u64 %t6, %t6, 1; bra L_sbi_dbcn_lp;\n"
       << "L_sbi_dbcn_end:\n"
       << "  membar.sys; st.global.wt.u32 [%gptr + " << offsetof(HostBridge, uart_tx_tail) << "], %w1; membar.sys;\n"
       << "  st.global.wt.u32 [%t4], 0;\n"
       << "L_sbi_dbcn_done:\n"
       << "  st.shared.u64 [%sbase + 80], %rz; st.shared.u64 [%sbase + 88], %t2; mov.u32 %last_rd, 0;\n"
       << "  add.u64 %pc, %pc, 4; bra L_branch_target;\n"
       << "L_sbi_dbcn_b:\n"
       << "  ld.global.u64 %gptr, [%vm + " << offsetof(VmState, bridge) << "];\n"
       << "  setp.eq.u64 %p0, %gptr, 0; @%p0 bra L_sbi_dbcn_bret;\n"
       << "  add.u64 %t4, %gptr, " << offsetof(HostBridge, uart_tx_lock) << ";\n"
       << "L_sbi_lk3:\n"
       << "  atom.sys.global.exch.b32 %w0, [%t4], 1; setp.ne.u32 %p0, %w0, 0; @%p0 bra L_sbi_lk3;\n"
       << "  ld.global.cv.u32 %w1, [%gptr + " << offsetof(HostBridge, uart_tx_tail) << "];\n"
       << "  ld.global.cv.u32 %w2, [%gptr + " << offsetof(HostBridge, uart_tx_head) << "];\n"
       << "  sub.u32 %w3, %w1, %w2; setp.ge.u32 %p0, %w3, " << (UART_TX_SIZE - 1u) << "; @%p0 bra L_sbi_ulk3;\n"
       << "  and.b32 %w4, %w1, " << (UART_TX_SIZE - 1u) << "; cvt.u64.u32 %t5, %w4; add.u64 %t5, %gptr, %t5;\n"
       << "  cvt.u32.u64 %w5, %t2; st.global.wt.u8 [%t5 + " << offsetof(HostBridge, uart_tx_buf) << "], %w5;\n"
       << "  membar.sys; add.u32 %w1, %w1, 1; st.global.wt.u32 [%gptr + " << offsetof(HostBridge, uart_tx_tail) << "], %w1; membar.sys;\n"
       << "L_sbi_ulk3:\n"
       << "  st.global.wt.u32 [%t4], 0;\n"
       << "L_sbi_dbcn_bret:\n"
       << "  st.shared.u64 [%sbase + 80], %rz; st.shared.u64 [%sbase + 88], %rz; mov.u32 %last_rd, 0;\n"
       << "  add.u64 %pc, %pc, 4; bra L_branch_target;\n"
       << "L_sbi_rfence:\n"
       << "  membar.gl;\n"
       << "  setp.ne.u64 %p0, %t1, 0; @%p0 bra L_sbi_rf_tlb;\n"
       << "  atom.global.add.u32 %w0, [%vm + " << offsetof(VmState, uop_epoch) << "], 1; add.u32 %uep, %w0, 1;\n"
       << "  add.u32 %w0, %jep, %uep; and.b32 %gen_hi, %w0, 1023; shl.b32 %gen_hi, %gen_hi, 21; or.b32 %gen_hi, %gen_hi, 2147483648; mov.u64 %i_vpg, 1;\n"
       << "L_sbi_rf_tlb:\n"
       << "  add.u64 %t4, %vm, " << offsetof(VmState, tlb_epoch) << ";\n"
       << "  atom.global.add.u32 %w0, [%t4], 1; add.u32 %tep, %w0, 1;\n"
       << "  st.global.u32 [%cpu + " << offsetof(CpuState, tlb_gen) << "], %tep;\n"
       << "  st.shared.u64 [%sbase + 80], %rz; st.shared.u64 [%sbase + 88], %rz; mov.u32 %last_rd, 0;\n"
       << "  add.u64 %pc, %pc, 4; mov.u32 %fl_ret, 4; bra L_do_flush_all_tlbs;\n"
       // Synchronous SMP TLB shootdown barrier: on num_cpus > 1, yield all SMP warps via jit_swap_gpu = 1
       // (0 slow_bridge launches!) so no sibling hart continues executing with stale COW/unmapped s_tlb entries!
       << "L_rfence_after_fl:\n"
       << "  ld.global.u32 %w0, [%vm + " << offsetof(VmState, num_cpus) << "];\n"
       << "  setp.le.u32 %p0, %w0, 1; @%p0 bra L_branch_target;\n"
       << "  mov.u32 %ret_act, " << MK_ACTION_EXIT_KERNEL << "; mov.u32 %ret_slot, 0;\n"
       << "  st.global.u32 [%vm + " << offsetof(VmState, jit_swap_gpu) << "], 1;\n"
       << "  membar.gl;\n"
       << "  bra L_exit;\n"
       // Inline SBI_EXT_IPI (fid == 0): a0(%t2)=hart_mask, a1(%t3)=hart_mask_base
       << "L_sbi_ipi:\n"
       << "  ld.global.u64 %gptr, [%vm + " << offsetof(VmState, cpus) << "];\n"
       << "  ld.global.u32 %w5,   [%vm + " << offsetof(VmState, num_cpus) << "];\n"
       << "  mov.u32 %w6, 0;\n" // woke_any_wfi
       << "  setp.eq.u64 %p0, %t3, 18446744073709551615; @%p0 bra L_sbi_ipi_all;\n"
       << "  mov.u32 %ci, 0;\n"
       << "L_sbi_ipi_ml:\n"
       << "  setp.eq.u64 %p0, %t2, 0; @%p0 bra L_sbi_ipi_done;\n"
       << "  and.b64 %t4, %t2, 1; setp.eq.u64 %p0, %t4, 0; @%p0 bra L_sbi_ipi_mn;\n"
       << "  cvt.u64.u32 %t4, %ci; add.u64 %t4, %t3, %t4; cvt.u64.u32 %t5, %w5;\n"
       << "  setp.ge.u64 %p0, %t4, %t5; @%p0 bra L_sbi_ipi_mn;\n"
       << "  mul.lo.u64 %t5, %t4, " << sizeof(CpuState) << "; add.u64 %t5, %gptr, %t5;\n"
       << "  add.u64 %t6, %t5, " << offsetof(CpuState, pending_sip) << ";\n"
       << "  atom.global.or.b32 %w0, [%t6], " << (uint32_t)IRQ_BIT_SSIP << ";\n"
       << "  add.u64 %t6, %t5, " << offsetof(CpuState, state) << ";\n"
       << "  atom.global.cas.b32 %w0, [%t6], " << HART_WFI << ", " << HART_RUNNING << ";\n"
       << "  setp.eq.u32 %p0, %w0, " << HART_WFI << "; @%p0 mov.u32 %w6, 1;\n"
       << "L_sbi_ipi_mn:\n"
       << "  shr.u64 %t2, %t2, 1; add.u32 %ci, %ci, 1; setp.lt.u32 %p0, %ci, 64; @%p0 bra L_sbi_ipi_ml;\n"
       << "  bra L_sbi_ipi_done;\n"
       << "L_sbi_ipi_all:\n"
       << "  add.u32 %w4, %w5, 63; shr.u32 %w4, %w4, 6; mov.u32 %ci, 0;\n"
       << "L_sbi_ipi_aw:\n"
       << "  setp.ge.u32 %p0, %ci, %w4; @%p0 bra L_sbi_ipi_done;\n"
       << "  mul.wide.u32 %t4, %ci, 8; add.u64 %t4, %vm, %t4;\n"
       << "  ld.global.u64 %t2, [%t4 + " << offsetof(VmState, running_mask) << "];\n"
       << "  setp.eq.u64 %p0, %t2, 0; @%p0 bra L_sbi_ipi_awn;\n"
       << "L_sbi_ipi_ab:\n"
       << "  brev.b64 %t4, %t2; clz.b64 %w1, %t4;\n"
       << "  mov.u64 %t4, 1; shl.b64 %t4, %t4, %w1; xor.b64 %t2, %t2, %t4;\n"
       << "  shl.b32 %w2, %ci, 6; or.b32 %w2, %w2, %w1;\n"
       << "  setp.ge.u32 %p0, %w2, %w5; @%p0 bra L_sbi_ipi_done;\n"
       << "  mul.wide.u32 %t5, %w2, " << sizeof(CpuState) << "; add.u64 %t5, %gptr, %t5;\n"
       << "  ld.global.u32 %w0, [%t5 + " << offsetof(CpuState, state) << "];\n"
       << "  setp.eq.u32 %p0, %w0, " << HART_RUNNING << "; setp.eq.or.u32 %p0, %w0, " << HART_WFI << ", %p0;\n"
       << "  @!%p0 bra L_sbi_ipi_abn;\n"
       << "  add.u64 %t6, %t5, " << offsetof(CpuState, pending_sip) << ";\n"
       << "  atom.global.or.b32 %w0, [%t6], " << (uint32_t)IRQ_BIT_SSIP << ";\n"
       << "  add.u64 %t6, %t5, " << offsetof(CpuState, state) << ";\n"
       << "  atom.global.cas.b32 %w0, [%t6], " << HART_WFI << ", " << HART_RUNNING << ";\n"
       << "  setp.eq.u32 %p0, %w0, " << HART_WFI << "; @%p0 mov.u32 %w6, 1;\n"
       << "L_sbi_ipi_abn:\n"
       << "  setp.ne.u64 %p0, %t2, 0; @%p0 bra L_sbi_ipi_ab;\n"
       << "L_sbi_ipi_awn:\n"
       << "  add.u32 %ci, %ci, 1; bra L_sbi_ipi_aw;\n"
       << "L_sbi_ipi_done:\n"
       << "  membar.gl;\n"
       << "  st.shared.u64 [%sbase + 80], %rz; st.shared.u64 [%sbase + 88], %rz; mov.u32 %last_rd, 0;\n"
       << "  add.u64 %pc, %pc, 4;\n"
       // If we woke a sleeping WFI hart whose warp already exited this slice, yield ALL SMP warps cleanly (NO slow_bridge!)
       << "  setp.ne.u32 %p0, %w6, 0; @%p0 st.global.u32 [%vm + " << offsetof(VmState, jit_swap_gpu) << "], 1; @%p0 bra L_exit;\n"
       << "  mov.u32 %bchk, 255; bra L_branch_target;\n"
       // Inline SBI_EXT_HSM (0x48534D): fid=0 HART_START, fid=1 HART_STOP, fid=2 HART_GET_STATUS
       << "L_sbi_hsm:\n"
       << "  ld.global.u64 %gptr, [%vm + " << offsetof(VmState, cpus) << "];\n"
       << "  ld.global.u32 %w5,   [%vm + " << offsetof(VmState, num_cpus) << "];\n"
       << "  setp.eq.u64 %p0, %t1, 1; @%p0 bra L_sbi_hsm_stop;\n"
       << "  setp.eq.u64 %p0, %t1, 2; @%p0 bra L_sbi_hsm_stat;\n"
       // fid == 0: HART_START(hartid=a0(%t2), start_addr=a1(%t3), opaque=a2(%t7))
       << "  cvt.u64.u32 %t5, %w5; setp.ge.u64 %p0, %t2, %t5; @%p0 bra L_sbi_hsm_inv;\n"
       << "  ld.shared.u64 %t7, [%sbase + 96];\n" // a2 = opaque
       << "  mul.lo.u64 %t5, %t2, " << sizeof(CpuState) << "; add.u64 %gptr, %gptr, %t5;\n"
       << "  add.u64 %t4, %gptr, " << offsetof(CpuState, state) << ";\n"
       << "  atom.global.cas.b32 %w0, [%t4], " << HART_STOPPED << ", " << HART_HALTED << ";\n"
       << "  setp.ne.u32 %p0, %w0, " << HART_STOPPED << "; @%p0 bra L_sbi_hsm_avail;\n"
       // Zero target->x[0..31] and target->f[0..31] (512B at offset 0..511)
       << "  mov.u32 %ci, 0;\n"
       << "L_sbi_hsm_zr:\n"
       << "  mul.wide.u32 %t5, %ci, 16; add.u64 %t5, %gptr, %t5;\n"
       << "  st.global.v2.u64 [%t5], {%rz, %rz};\n"
       << "  add.u32 %ci, %ci, 1; setp.lt.u32 %p0, %ci, 32; @%p0 bra L_sbi_hsm_zr;\n"
       << "  st.global.u64 [%gptr + " << (offsetof(CpuState, x) + 80u) << "], %t2;\n"
       << "  st.global.u64 [%gptr + " << (offsetof(CpuState, x) + 88u) << "], %t7;\n"
       << "  st.global.u64 [%gptr + " << offsetof(CpuState, pc) << "], %t3;\n"
       << "  st.global.u32 [%gptr + " << offsetof(CpuState, priv) << "], " << PRIV_S << ";\n"
       << "  mov.u64 %t5, " << (MSTATUS_UXL_64 | (1ULL << MSTATUS_FS_SHIFT)) << ";\n"
       << "  st.global.u64 [%gptr + " << offsetof(CpuState, sstatus) << "], %t5;\n"
       << "  mov.u64 %t5, 9223372036854775808;\n"
       << "  st.global.u64 [%gptr + " << offsetof(CpuState, vtype) << "], %t5;\n"
       << "  st.global.u64 [%gptr + " << offsetof(CpuState, vl) << "], %rz;\n"
       << "  st.global.u64 [%gptr + " << offsetof(CpuState, vstart) << "], %rz;\n"
       << "  st.global.u32 [%gptr + " << offsetof(CpuState, vcsr) << "], 0;\n"
       << "  st.global.u64 [%gptr + " << offsetof(CpuState, sie) << "], %rz;\n"
       << "  st.global.u64 [%gptr + " << offsetof(CpuState, satp) << "], %rz;\n"
       << "  st.global.u64 [%gptr + " << offsetof(CpuState, stvec) << "], %rz;\n"
       << "  mov.u64 %t5, 18446744073709551615;\n"
       << "  st.global.u64 [%gptr + " << offsetof(CpuState, stimecmp) << "], %t5;\n"
       << "  mov.u64 %t5, 7;\n"
       << "  st.global.u64 [%gptr + " << offsetof(CpuState, scounteren) << "], %t5;\n"
       << "  st.global.u32 [%gptr + " << offsetof(CpuState, pending_sip) << "], 0;\n"
       << "  st.global.u32 [%gptr + " << offsetof(CpuState, lr_size) << "], 0;\n"
       << "  ld.global.u32 %w1, [%vm + " << offsetof(VmState, tlb_epoch) << "]; sub.u32 %w1, %w1, 1;\n"
       << "  st.global.u32 [%gptr + " << offsetof(CpuState, tlb_gen) << "], %w1;\n"
       << "  membar.gl;\n"
       << "  shr.u64 %t5, %t2, 6; shl.b64 %t5, %t5, 3; add.u64 %t5, %vm, %t5; add.u64 %t5, %t5, " << offsetof(VmState, running_mask) << ";\n"
       << "  cvt.u32.u64 %w1, %t2; and.b32 %w1, %w1, 63; mov.u64 %t6, 1; shl.b64 %t6, %t6, %w1;\n"
       << "  atom.global.or.b64 %t6, [%t5], %t6;\n"
       << "  atom.global.exch.b32 %w0, [%t4], " << HART_RUNNING << ";\n"
       << "  membar.gl;\n"
       << "  st.shared.u64 [%sbase + 80], %rz; st.shared.u64 [%sbase + 88], %rz; mov.u32 %last_rd, 0;\n"
       << "  add.u64 %pc, %pc, 4;\n"
       // Clamp %rem <= 4096 so sequential cpu_up reaches WFI or exits in <0.1ms (launching the new AP immediately
       // with ZERO slow_bridge!), while HOTPLUG_PARALLEL still kicks dozens of APs per slice!
       << "  min.s32 %rem, %rem, 4096; bra L_branch_target;\n"
       << "L_sbi_hsm_stop:\n"
       << "  ld.global.u32 %w4, [%cpu + " << offsetof(CpuState, hart_id) << "];\n"
       << "  add.u64 %t4, %cpu, " << offsetof(CpuState, state) << ";\n"
       << "  atom.global.exch.b32 %w0, [%t4], " << HART_STOPPED << ";\n"
       << "  shr.u32 %w1, %w4, 6; mul.wide.u32 %t5, %w1, 8; add.u64 %t5, %vm, %t5; add.u64 %t5, %t5, " << offsetof(VmState, running_mask) << ";\n"
       << "  and.b32 %w2, %w4, 63; mov.u64 %t6, 1; shl.b64 %t6, %t6, %w2; not.b64 %t6, %t6;\n"
       << "  atom.global.and.b64 %t6, [%t5], %t6; membar.gl;\n"
       << "  st.shared.u64 [%sbase + 80], %rz; st.shared.u64 [%sbase + 88], %rz; mov.u32 %last_rd, 0;\n"
       << "  add.u64 %pc, %pc, 4; mov.u32 %ret_act, " << MK_ACTION_EXIT_KERNEL << "; mov.u32 %ret_slot, 0; bra L_exit;\n"
       << "L_sbi_hsm_stat:\n"
       << "  cvt.u64.u32 %t5, %w5; setp.ge.u64 %p0, %t2, %t5; @%p0 bra L_sbi_hsm_inv;\n"
       << "  mul.lo.u64 %t5, %t2, " << sizeof(CpuState) << "; add.u64 %t5, %gptr, %t5;\n"
       << "  ld.global.u32 %w0, [%t5 + " << offsetof(CpuState, state) << "];\n"
       << "  setp.eq.u32 %p0, %w0, " << HART_RUNNING << "; setp.eq.or.u32 %p0, %w0, " << HART_WFI << ", %p0;\n"
       << "  selp.u64 %t5, 0, 1, %p0;\n"
       << "  st.shared.u64 [%sbase + 80], %rz; st.shared.u64 [%sbase + 88], %t5; mov.u32 %last_rd, 0;\n"
       << "  add.u64 %pc, %pc, 4; bra L_branch_target;\n"
       << "L_sbi_hsm_inv:\n"
       << "  mov.u64 %t5, 18446744073709551613;\n" // SBI_ERR_INVALID_PARAM (-3)
       << "  st.shared.u64 [%sbase + 80], %t5; st.shared.u64 [%sbase + 88], %rz; mov.u32 %last_rd, 0;\n"
       << "  add.u64 %pc, %pc, 4; bra L_branch_target;\n"
       << "L_sbi_hsm_avail:\n"
       << "  mov.u64 %t5, 18446744073709551610;\n" // SBI_ERR_ALREADY_AVAIL (-6)
       << "  st.shared.u64 [%sbase + 80], %t5; st.shared.u64 [%sbase + 88], %rz; mov.u32 %last_rd, 0;\n"
       << "  add.u64 %pc, %pc, 4; bra L_branch_target;\n\n";

    // ---- Inline SRET ----
    ss << "L_SRET:\n"
       << "  setp.ne.u32 %p0, %priv, 1; @%p0 bra L_undo_exit;\n"
       << "  and.b64 %t1, %sst, " << (1ULL << 22) << "; setp.ne.u64 %p0, %t1, 0; @%p0 bra L_undo_exit;\n"
       << "  shr.u64 %t1, %sst, 8; and.b64 %t1, %t1, 1; cvt.u32.u64 %priv, %t1;\n"
       << "  st.global.u32 [%cpu + " << offsetof(CpuState, priv) << "], %priv;\n"
       << "  st.global.u32 [%cpu + " << offsetof(CpuState, lr_size) << "], 0;\n"
       << "  and.b64 %t2, %sst, " << MSTATUS_SPIE << "; shr.u64 %t2, %t2, 4;\n"
       << "  and.b64 %sst, %sst, " << ~(MSTATUS_SIE | MSTATUS_SPIE | MSTATUS_SPP) << "; or.b64 %sst, %sst, %t2; or.b64 %sst, %sst, " << MSTATUS_SPIE << ";\n"
       << "  st.global.u64 [%cpu + " << offsetof(CpuState, sstatus) << "], %sst;\n"
       << "  shl.b64 %t1, %t1, 40; and.b64 %tlb_hi, %tlb_hi, " << ~(3ULL << 40) << "; or.b64 %tlb_hi, %tlb_hi, %t1;\n"
       << "  mov.u64 %i_vpg, 1; mov.u64 %l0_r_vpg, 1; mov.u64 %l0_w_vpg, 1; mov.u32 %ctx_dirty, 1;\n"
       << "  ld.global.u64 %pc, [%cpu + " << offsetof(CpuState, sepc) << "];\n"
       << "  mov.u32 %bchk, 255;\n"
       << "  bra L_branch_target;\n\n";

    // ---- Fast CSRs (sstatus, sie, stvec, sscratch, sepc, scause, stval, stimecmp, cycle/time/instret) ----
    ss << "L_FAST_CSR:\n"
       << "  and.b32 %w0, %uw3, 7; and.b32 %w1, %w0, 3; bfe.u32 %w2, %uw3, 3, 5;\n"
       << "  setp.eq.u32 %p6, %w1, 1; setp.ne.or.u32 %p6, %w2, 0, %p6;\n"
       << "  setp.ge.u32 %p0, %uw2, 3072; @!%p0 bra L_csr_priv;\n"
       << "  @%p6 bra L_undo_exit;\n"
       << "  setp.ne.u32 %p0, %priv, 0; @%p0 bra L_csr_cnt_ok;\n"
       << "  sub.u32 %w3, %uw2, 3072; mov.u64 %t0, 1; shl.b64 %t0, %t0, %w3;\n"
       << "  ld.global.u64 %t1, [%cpu + " << offsetof(CpuState, scounteren) << "];\n"
       << "  and.b64 %t1, %t1, %t0; setp.eq.u64 %p0, %t1, 0; @%p0 bra L_undo_exit;\n"
       << "L_csr_cnt_ok:\n"
       << "  setp.eq.u32 %p0, %uw2, 3073; @%p0 bra L_csr_time;\n"
       << "  ld.global.u64 %t0, [%cpu + " << offsetof(CpuState, instret) << "];\n"
       << "  add.u64 %t0, %t0, %tot_insns; sub.u64 %vres, %t0, 1; bra L_wb_seq;\n"
       << "L_csr_time:\n"
       << "  mov.u64 %t0, %globaltimer; ld.global.u64 %t1, [%vm + " << offsetof(VmState, boot_globaltimer_ns) << "];\n"
       << "  sub.u64 %t0, %t0, %t1; ld.global.u32 %w3, [%vm + " << offsetof(VmState, time_shift) << "]; shr.u64 %t0, %t0, %w3;\n"
       << "  ld.global.u64 %t1, [%vm + " << offsetof(VmState, time_warp_ticks) << "]; add.u64 %vres, %t0, %t1; bra L_wb_seq;\n"
       << "L_csr_priv:\n"
       << "  setp.eq.u32 %p0, %priv, 0; @%p0 bra L_undo_exit;\n"
       << "  setp.eq.u32 %p0, %uw2, 256; @%p0 bra L_csr_sstatus;\n"
       << "  mov.u64 %t0, " << offsetof(CpuState, stvec) << ";\n"
       << "  setp.eq.u32 %p0, %uw2, 260; @%p0 mov.u64 %t0, " << offsetof(CpuState, sie) << ";\n"
       << "  setp.eq.u32 %p0, %uw2, 320; @%p0 mov.u64 %t0, " << offsetof(CpuState, sscratch) << ";\n"
       << "  setp.eq.u32 %p0, %uw2, 321; @%p0 mov.u64 %t0, " << offsetof(CpuState, sepc) << ";\n"
       << "  setp.eq.u32 %p0, %uw2, 322; @%p0 mov.u64 %t0, " << offsetof(CpuState, scause) << ";\n"
       << "  setp.eq.u32 %p0, %uw2, 323; @%p0 mov.u64 %t0, " << offsetof(CpuState, stval) << ";\n"
       << "  setp.eq.u32 %p0, %uw2, 333; @%p0 mov.u64 %t0, " << offsetof(CpuState, stimecmp) << ";\n"
       << "  add.u64 %t1, %cpu, %t0;\n"
       << "  ld.global.u64 %vres, [%t1];\n"
       << "  setp.eq.u32 %p0, %uw2, 260; @%p0 and.b64 %vres, %vres, " << (IRQ_BIT_SEIP | IRQ_BIT_STIP | IRQ_BIT_SSIP) << ";\n"
       << "  @!%p6 bra L_wb_seq;\n"
       << "  setp.ge.u32 %p1, %w0, 5; cvt.u64.u32 %t2, %w2; selp.u64 %t2, %t2, %va, %p1;\n"
       << "  or.b64 %t3, %vres, %t2; not.b64 %t4, %t2; and.b64 %t4, %vres, %t4;\n"
       << "  setp.eq.u32 %p2, %w1, 1; setp.eq.u32 %p3, %w1, 2;\n"
       << "  selp.u64 %t5, %t3, %t4, %p3; selp.u64 %t5, %t2, %t5, %p2;\n"
       << "  setp.eq.u32 %p4, %uw2, 260; @%p4 and.b64 %t5, %t5, " << (IRQ_BIT_SEIP | IRQ_BIT_STIP | IRQ_BIT_SSIP) << ";\n"
       << "  setp.eq.u32 %p4, %uw2, 321; @%p4 and.b64 %t5, %t5, 18446744073709551614;\n"
       << "  setp.eq.u32 %p4, %uw2, 261; @%p4 and.b64 %t5, %t5, 18446744073709551613;\n"
       << "  st.global.u64 [%t1], %t5;\n"
       << "  setp.eq.u32 %p4, %uw2, 333; @!%p4 bra L_csr_not_stcmp;\n"
       << "  add.u64 %t2, %cpu, " << offsetof(CpuState, pending_sip) << ";\n"
       << "  atom.global.and.b32 %w3, [%t2], " << ~(uint32_t)IRQ_BIT_STIP << ";\n"
       << "L_csr_not_stcmp:\n"
       << "  setp.eq.u32 %p4, %uw2, 260; @%p4 mov.u32 %bchk, 255; @%p4 setp.ne.u32 %p_pf, 0, 0;\n"
       << "  bra L_wb_seq;\n"
       << "L_csr_sstatus:\n"
       << "  and.b64 %vres, %sst, " << (SSTATUS_WRITE_MASK | MSTATUS_UXL_64) << ";\n"
       << "  or.b64 %vres, %vres, " << MSTATUS_UXL_64 << ";\n"
       << "  and.b64 %t0, %vres, " << MSTATUS_FS_MASK << "; setp.eq.u64 %p0, %t0, " << MSTATUS_FS_MASK << ";\n"
       << "  and.b64 %t1, %vres, " << MSTATUS_VS_MASK << "; setp.eq.or.u64 %p0, %t1, " << MSTATUS_VS_MASK << ", %p0;\n"
       << "  or.b64 %t1, %vres, " << MSTATUS_SD << "; selp.u64 %vres, %t1, %vres, %p0;\n"
       << "  @!%p6 bra L_wb_seq;\n"
       << "  setp.ge.u32 %p1, %w0, 5; cvt.u64.u32 %t2, %w2; selp.u64 %t2, %t2, %va, %p1;\n"
       << "  or.b64 %t3, %vres, %t2; not.b64 %t4, %t2; and.b64 %t4, %vres, %t4;\n"
       << "  setp.eq.u32 %p2, %w1, 1; setp.eq.u32 %p3, %w1, 2;\n"
       << "  selp.u64 %t5, %t3, %t4, %p3; selp.u64 %t5, %t2, %t5, %p2;\n"
       << "  and.b64 %t3, %sst, " << ~SSTATUS_WRITE_MASK << "; and.b64 %t5, %t5, " << SSTATUS_WRITE_MASK << ";\n"
       << "  or.b64 %sst, %t3, %t5; or.b64 %sst, %sst, " << MSTATUS_UXL_64 << ";\n"
       << "  and.b64 %t3, %sst, " << MSTATUS_FS_MASK << "; setp.eq.u64 %p0, %t3, " << MSTATUS_FS_MASK << ";\n"
       << "  and.b64 %t4, %sst, " << MSTATUS_VS_MASK << "; setp.eq.or.u64 %p0, %t4, " << MSTATUS_VS_MASK << ", %p0;\n"
       << "  or.b64 %t4, %sst, " << MSTATUS_SD << "; and.b64 %t5, %sst, " << ~MSTATUS_SD << "; selp.u64 %sst, %t4, %t5, %p0;\n"
       << "  st.global.u64 [%cpu + " << offsetof(CpuState, sstatus) << "], %sst;\n"
       << "  and.b64 %tlb_hi, %tlb_hi, " << ~((1ULL << 42) | (1ULL << 43)) << ";\n"
       << "  and.b64 %t3, %sst, " << MSTATUS_SUM << "; setp.ne.u64 %p0, %t3, 0; selp.u64 %t3, " << (1ULL << 42) << ", 0, %p0; or.b64 %tlb_hi, %tlb_hi, %t3;\n"
       << "  and.b64 %t3, %sst, " << MSTATUS_MXR << "; setp.ne.u64 %p0, %t3, 0; selp.u64 %t3, " << (1ULL << 43) << ", 0, %p0; or.b64 %tlb_hi, %tlb_hi, %t3;\n"
       << "  mov.u64 %i_vpg, 1; mov.u64 %l0_r_vpg, 1; mov.u64 %l0_w_vpg, 1; mov.u32 %ctx_dirty, 1; mov.u32 %bchk, 255; setp.ne.u32 %p_pf, 0, 0;\n"
       << "  bra L_wb_seq;\n\n";

    // ---- Loads (LB..LWU with inline same-page unaligned support, FLW, FLD, AMO_LR) ----
    auto emit_ld = [&](const char* nm, uint32_t sz, const char* ldop, int rid, const char* unal_lbl) {
        ss << "L_" << nm << ":\n  add.u64 %addr, %va, %vimm;\n";
        if (sz > 1) {
            ss << "  and.b64 %t1, %addr, 4095; setp.gt.u64 %p0, %t1, " << (4096u - sz) << "; @%p0 bra L_undo_exit;\n";
        }
        ss << "  and.b64 %t0, %addr, 18446744073709547520; setp.ne.u64 %p0, %t0, %l0_r_vpg; @%p0 bra L_rtlb_miss;\n"
           << "L_ld_go_" << rid << ":\n  add.u64 %gptr, %addr, %l0_r_delta;\n";
        if (sz > 1) {
            ss << "  and.b64 %t0, %addr, " << (sz - 1) << "; setp.ne.u64 %p0, %t0, 0; @%p0 bra " << unal_lbl << ";\n";
        }
        ss << "  " << ldop << " %vres, [%gptr]; bra L_wb_seq;\n";
    };
    emit_ld("LB",  1, "ld.global.s8",  0, nullptr);
    emit_ld("LH",  2, "ld.global.s16", 1, "L_uld_2s");
    emit_ld("LW",  4, "ld.global.s32", 2, "L_uld_4s");
    emit_ld("LD",  8, "ld.global.u64", 3, "L_uld_8");
    emit_ld("LBU", 1, "ld.global.u8",  4, nullptr);
    emit_ld("LHU", 2, "ld.global.u16", 5, "L_uld_2u");
    emit_ld("LWU", 4, "ld.global.u32", 6, "L_uld_4u");

    // Shared zero-stack inline same-page unaligned load helper (LH/LHU/LW/LWU/LD)!
    ss << "L_uld_2s: mov.u32 %w0, 2; mov.u32 %w1, 1; bra L_uld_lp_i;\n"
       << "L_uld_2u: mov.u32 %w0, 2; mov.u32 %w1, 0; bra L_uld_lp_i;\n"
       << "L_uld_4s: mov.u32 %w0, 4; mov.u32 %w1, 1; bra L_uld_lp_i;\n"
       << "L_uld_4u: mov.u32 %w0, 4; mov.u32 %w1, 0; bra L_uld_lp_i;\n"
       << "L_uld_8:  mov.u32 %w0, 8; mov.u32 %w1, 0;\n"
       << "L_uld_lp_i:\n"
       << "  mov.u64 %vres, 0; mov.u32 %ci, 0;\n"
       << "L_uld_lp:\n"
       << "  cvt.u64.u32 %t0, %ci; add.u64 %t1, %gptr, %t0;\n"
       << "  ld.global.u8 %w3, [%t1]; cvt.u64.u32 %t2, %w3;\n"
       << "  shl.b32 %w2, %ci, 3; shl.b64 %t2, %t2, %w2; or.b64 %vres, %vres, %t2;\n"
       << "  add.u32 %ci, %ci, 1; setp.lt.u32 %p0, %ci, %w0; @%p0 bra L_uld_lp;\n"
       << "  setp.eq.u32 %p0, %w1, 0; @%p0 bra L_wb_seq;\n"
       << "  setp.eq.u32 %p0, %w0, 2; @%p0 shl.b64 %vres, %vres, 48; @%p0 shr.s64 %vres, %vres, 48;\n"
       << "  setp.eq.u32 %p0, %w0, 4; @%p0 shl.b64 %vres, %vres, 32; @%p0 shr.s64 %vres, %vres, 32;\n"
       << "  bra L_wb_seq;\n\n";

    ss << "L_FLW:\n"
       << "  and.b64 %t0, %sst, " << MSTATUS_FS_MASK << "; setp.eq.u64 %p0, %t0, 0; @%p0 bra L_undo_exit;\n"
       << "  add.u64 %addr, %va, %vimm;\n"
       << "  and.b64 %t0, %addr, 3; setp.ne.u64 %p0, %t0, 0; @%p0 bra L_undo_exit;\n"
       << "  and.b64 %t0, %addr, 18446744073709547520; setp.ne.u64 %p0, %t0, %l0_r_vpg; @%p0 bra L_rtlb_miss;\n"
       << "L_ld_go_7:\n"
       << "  add.u64 %gptr, %addr, %l0_r_delta;\n"
       << "  ld.global.u32 %w0, [%gptr]; cvt.u64.u32 %t0, %w0; or.b64 %t0, %t0, 18446744069414584320;\n"
       << "  bra L_fp_wb;\n"
       << "L_FLD:\n"
       << "  and.b64 %t0, %sst, " << MSTATUS_FS_MASK << "; setp.eq.u64 %p0, %t0, 0; @%p0 bra L_undo_exit;\n"
       << "  add.u64 %addr, %va, %vimm;\n"
       << "  and.b64 %t0, %addr, 7; setp.ne.u64 %p0, %t0, 0; @%p0 bra L_undo_exit;\n"
       << "  and.b64 %t0, %addr, 18446744073709547520; setp.ne.u64 %p0, %t0, %l0_r_vpg; @%p0 bra L_rtlb_miss;\n"
       << "L_ld_go_8:\n"
       << "  add.u64 %gptr, %addr, %l0_r_delta;\n"
       << "  ld.global.u64 %t0, [%gptr];\n"
       << "L_fp_wb:\n"
       << "  mul.wide.u32 %t1, %rd, 8; add.u64 %t1, %cpu, %t1; st.global.u64 [%t1 + 256], %t0;\n"
       << "  and.b64 %t2, %sst, " << MSTATUS_FS_MASK << "; setp.eq.u64 %p0, %t2, " << MSTATUS_FS_MASK << "; @%p0 bra L_seq_next;\n"
       << "  or.b64 %sst, %sst, " << ((3ULL << MSTATUS_FS_SHIFT) | MSTATUS_SD) << ";\n"
       << "  st.global.u64 [%cpu + " << offsetof(CpuState, sstatus) << "], %sst; mov.u32 %ctx_dirty, 1;\n"
       << "  bra L_seq_next;\n\n";

    ss << "L_AMO_LR:\n"
       << "  mov.u64 %addr, %va;\n"
       << "  sub.u32 %w0, %uw2, 1; cvt.u64.u32 %t1, %w0;\n"
       << "  and.b64 %t0, %addr, %t1; setp.ne.u64 %p0, %t0, 0; @%p0 bra L_undo_exit;\n"
       << "  and.b64 %t0, %addr, 18446744073709547520; setp.ne.u64 %p0, %t0, %l0_r_vpg; @%p0 bra L_rtlb_miss;\n"
       << "L_ld_go_9:\n"
       << "  add.u64 %gptr, %addr, %l0_r_delta;\n"
       << "  membar.gl;\n"
       << "  setp.eq.u32 %p0, %uw2, 4; @%p0 bra L_lr_w;\n"
       << "  ld.volatile.global.u64 %t0, [%gptr]; mov.u64 %vres, %t0; bra L_lr_rec;\n"
       << "L_lr_w:\n"
       << "  ld.volatile.global.u32 %w0, [%gptr]; cvt.u64.u32 %t0, %w0; cvt.s64.s32 %vres, %w0;\n"
       << "L_lr_rec:\n"
       << "  sub.u64 %t1, %gptr, %ram; add.u64 %t1, %t1, " << PHYS_RAM_BASE << ";\n"
       << "  st.global.u64 [%cpu + " << offsetof(CpuState, lr_addr) << "], %t1;\n"
       << "  st.global.u64 [%cpu + " << offsetof(CpuState, lr_val)  << "], %t0;\n"
       << "  st.global.u32 [%cpu + " << offsetof(CpuState, lr_size) << "], %uw2;\n"
       << "  bra L_wb_seq;\n\n";

    // ---- Stores (SB..SD with inline same-page unaligned support, FSW, FSD, AMO_RW) ----
    auto emit_st = [&](const char* nm, uint32_t sz, const char* stop, int sid, const char* unal_lbl) {
        ss << "L_" << nm << ":\n  add.u64 %addr, %va, %vimm;\n";
        if (sz > 1) {
            ss << "  and.b64 %t1, %addr, 4095; setp.gt.u64 %p0, %t1, " << (4096u - sz) << "; @%p0 bra L_undo_exit;\n";
        }
        ss << "  and.b64 %t0, %addr, 18446744073709547520; setp.ne.u64 %p0, %t0, %l0_w_vpg; @%p0 bra L_wtlb_miss;\n"
           << "L_st_go_" << sid << ":\n  add.u64 %gptr, %addr, %l0_w_delta;\n";
        if (sz > 1) {
            ss << "  and.b64 %t0, %addr, " << (sz - 1) << "; setp.ne.u64 %p0, %t0, 0; @%p0 bra " << unal_lbl << ";\n";
        }
        ss << "  " << stop << " [%gptr], %vb; bra L_seq_next;\n";
    };
    emit_st("SB", 1, "st.global.u8",  0, nullptr);
    emit_st("SH", 2, "st.global.u16", 1, "L_ust_2");
    emit_st("SW", 4, "st.global.u32", 2, "L_ust_4");
    emit_st("SD", 8, "st.global.u64", 3, "L_ust_8");

    // Shared zero-stack inline same-page unaligned store helper (SH/SW/SD)!
    ss << "L_ust_2: mov.u32 %w0, 2; bra L_ust_lp_i;\n"
       << "L_ust_4: mov.u32 %w0, 4; bra L_ust_lp_i;\n"
       << "L_ust_8: mov.u32 %w0, 8;\n"
       << "L_ust_lp_i:\n"
       << "  mov.u64 %t2, %vb; mov.u32 %ci, 0;\n"
       << "L_ust_lp:\n"
       << "  cvt.u64.u32 %t0, %ci; add.u64 %t1, %gptr, %t0;\n"
       << "  cvt.u32.u64 %w2, %t2; st.global.u8 [%t1], %w2;\n"
       << "  shr.u64 %t2, %t2, 8;\n"
       << "  add.u32 %ci, %ci, 1; setp.lt.u32 %p0, %ci, %w0; @%p0 bra L_ust_lp;\n"
       << "  bra L_seq_next;\n\n";

    ss << "L_FSW:\n"
       << "  and.b64 %t0, %sst, " << MSTATUS_FS_MASK << "; setp.eq.u64 %p0, %t0, 0; @%p0 bra L_undo_exit;\n"
       << "  add.u64 %addr, %va, %vimm;\n"
       << "  and.b64 %t0, %addr, 3; setp.ne.u64 %p0, %t0, 0; @%p0 bra L_undo_exit;\n"
       << "  and.b64 %t0, %addr, 18446744073709547520; setp.ne.u64 %p0, %t0, %l0_w_vpg; @%p0 bra L_wtlb_miss;\n"
       << "L_st_go_4:\n"
       << "  add.u64 %gptr, %addr, %l0_w_delta;\n"
       << "  mul.wide.u32 %t1, %rs2, 8; add.u64 %t1, %cpu, %t1; ld.global.u32 %w0, [%t1 + 256];\n"
       << "  st.global.u32 [%gptr], %w0; bra L_seq_next;\n"
       << "L_FSD:\n"
       << "  and.b64 %t0, %sst, " << MSTATUS_FS_MASK << "; setp.eq.u64 %p0, %t0, 0; @%p0 bra L_undo_exit;\n"
       << "  add.u64 %addr, %va, %vimm;\n"
       << "  and.b64 %t0, %addr, 7; setp.ne.u64 %p0, %t0, 0; @%p0 bra L_undo_exit;\n"
       << "  and.b64 %t0, %addr, 18446744073709547520; setp.ne.u64 %p0, %t0, %l0_w_vpg; @%p0 bra L_wtlb_miss;\n"
       << "L_st_go_5:\n"
       << "  add.u64 %gptr, %addr, %l0_w_delta;\n"
       << "  mul.wide.u32 %t1, %rs2, 8; add.u64 %t1, %cpu, %t1; ld.global.u64 %t0, [%t1 + 256];\n"
       << "  st.global.u64 [%gptr], %t0; bra L_seq_next;\n\n";

    ss << "L_AMO_RW:\n"
       << "  mov.u64 %addr, %va;\n"
       << "  shr.u32 %w0, %uw2, 5; setp.eq.u32 %p0, %w0, 2; selp.u64 %t1, 3, 7, %p0;\n"
       << "  and.b64 %t0, %addr, %t1; setp.ne.u64 %p0, %t0, 0; @%p0 bra L_undo_exit;\n"
       << "  and.b64 %t0, %addr, 18446744073709547520; setp.ne.u64 %p0, %t0, %l0_w_vpg; @%p0 bra L_wtlb_miss;\n"
       << "L_st_go_6:\n"
       << "  add.u64 %gptr, %addr, %l0_w_delta;\n"
       << "  and.b32 %w1, %uw2, 31; shr.u32 %w2, %uw2, 5;\n"
       << "  setp.eq.u32 %p0, %w1, 3; @%p0 bra L_amo_sc;\n"
       << "  membar.gl;\n"
       << "  setp.eq.u32 %p0, %w2, 2; @%p0 bra L_amo32;\n"
       << "  setp.eq.u32 %p0, %w1, 0;  @%p0 atom.global.add.u64  %vres, [%gptr], %vb; @%p0 bra L_amo_done;\n"
       << "  setp.eq.u32 %p0, %w1, 1;  @%p0 atom.global.exch.b64 %vres, [%gptr], %vb; @%p0 bra L_amo_done;\n"
       << "  setp.eq.u32 %p0, %w1, 4;  @%p0 atom.global.xor.b64  %vres, [%gptr], %vb; @%p0 bra L_amo_done;\n"
       << "  setp.eq.u32 %p0, %w1, 8;  @%p0 atom.global.or.b64   %vres, [%gptr], %vb; @%p0 bra L_amo_done;\n"
       << "  setp.eq.u32 %p0, %w1, 12; @%p0 atom.global.and.b64  %vres, [%gptr], %vb; @%p0 bra L_amo_done;\n"
       << "  setp.eq.u32 %p0, %w1, 16; @%p0 atom.global.min.s64  %vres, [%gptr], %vb; @%p0 bra L_amo_done;\n"
       << "  setp.eq.u32 %p0, %w1, 20; @%p0 atom.global.max.s64  %vres, [%gptr], %vb; @%p0 bra L_amo_done;\n"
       << "  setp.eq.u32 %p0, %w1, 24; @%p0 atom.global.min.u64  %vres, [%gptr], %vb; @%p0 bra L_amo_done;\n"
       << "  atom.global.max.u64 %vres, [%gptr], %vb; bra L_amo_done;\n"
       << "L_amo32:\n"
       << "  cvt.u32.u64 %w3, %vb;\n"
       << "  setp.eq.u32 %p0, %w1, 0;  @%p0 atom.global.add.u32  %w4, [%gptr], %w3; @%p0 bra L_amo32_d;\n"
       << "  setp.eq.u32 %p0, %w1, 1;  @%p0 atom.global.exch.b32 %w4, [%gptr], %w3; @%p0 bra L_amo32_d;\n"
       << "  setp.eq.u32 %p0, %w1, 4;  @%p0 atom.global.xor.b32  %w4, [%gptr], %w3; @%p0 bra L_amo32_d;\n"
       << "  setp.eq.u32 %p0, %w1, 8;  @%p0 atom.global.or.b32   %w4, [%gptr], %w3; @%p0 bra L_amo32_d;\n"
       << "  setp.eq.u32 %p0, %w1, 12; @%p0 atom.global.and.b32  %w4, [%gptr], %w3; @%p0 bra L_amo32_d;\n"
       << "  setp.eq.u32 %p0, %w1, 16; @%p0 atom.global.min.s32  %w4, [%gptr], %w3; @%p0 bra L_amo32_d;\n"
       << "  setp.eq.u32 %p0, %w1, 20; @%p0 atom.global.max.s32  %w4, [%gptr], %w3; @%p0 bra L_amo32_d;\n"
       << "  setp.eq.u32 %p0, %w1, 24; @%p0 atom.global.min.u32  %w4, [%gptr], %w3; @%p0 bra L_amo32_d;\n"
       << "  atom.global.max.u32 %w4, [%gptr], %w3;\n"
       << "L_amo32_d:\n"
       << "  cvt.s64.s32 %vres, %w4;\n"
       << "L_amo_done:\n"
       << "  membar.gl; bra L_wb_seq;\n"
       << "L_amo_sc:\n"
       << "  ld.global.u32 %w0, [%cpu + " << offsetof(CpuState, lr_size) << "];\n"
       << "  st.global.u32 [%cpu + " << offsetof(CpuState, lr_size) << "], 0;\n"
       << "  setp.eq.u32 %p1, %w2, 2; selp.u32 %w3, 4, 8, %p1;\n"
       << "  setp.ne.u32 %p0, %w0, %w3; @%p0 mov.u64 %vres, 1; @%p0 bra L_wb_seq;\n"
       << "  sub.u64 %t1, %gptr, %ram; add.u64 %t1, %t1, " << PHYS_RAM_BASE << ";\n"
       << "  ld.global.u64 %t2, [%cpu + " << offsetof(CpuState, lr_addr) << "];\n"
       << "  setp.ne.u64 %p0, %t1, %t2; @%p0 mov.u64 %vres, 1; @%p0 bra L_wb_seq;\n"
       << "  ld.global.u64 %t0, [%cpu + " << offsetof(CpuState, lr_val) << "];\n"
       << "  @%p1 bra L_sc32;\n"
       << "  atom.global.cas.b64 %t1, [%gptr], %t0, %vb; membar.gl;\n"
       << "  setp.eq.u64 %p0, %t1, %t0; selp.u64 %vres, 0, 1, %p0; bra L_wb_seq;\n"
       << "L_sc32:\n"
       << "  cvt.u32.u64 %w4, %t0; cvt.u32.u64 %w5, %vb;\n"
       << "  atom.global.cas.b32 %w6, [%gptr], %w4, %w5; membar.gl;\n"
       << "  setp.eq.u32 %p0, %w6, %w4; selp.u64 %vres, 0, 1, %p0; bra L_wb_seq;\n\n";

    // ---- Inline FP32/FP64 FMA & OP-FP ----
    ss << "L_FP_FMA:\n"
       << "  and.b64 %t0, %sst, " << MSTATUS_FS_MASK << "; setp.eq.u64 %p0, %t0, 0; @%p0 bra L_undo_exit;\n"
       << "  bfe.u32 %w0, %uw3, 12, 3;\n"
       << "  setp.ne.u32 %p0, %w0, 7; @%p0 bra L_fma_rmok;\n"
       << "  ld.global.u32 %w0, [%cpu + " << offsetof(CpuState, fcsr) << "]; bfe.u32 %w0, %w0, 5, 3;\n"
       << "L_fma_rmok:\n"
       << "  setp.ne.u32 %p0, %w0, 0; @%p0 bra L_undo_exit;\n"
       << "  bfe.u32 %w1, %uw3, 25, 2; bfe.u32 %w2, %uw3, 27, 5;\n"
       << "  mul.wide.u32 %t0, %rs1, 8; add.u64 %t0, %cpu, %t0; ld.global.u64 %t3, [%t0 + 256];\n"
       << "  mul.wide.u32 %t0, %rs2, 8; add.u64 %t0, %cpu, %t0; ld.global.u64 %t4, [%t0 + 256];\n"
       << "  mul.wide.u32 %t0, %w2,  8; add.u64 %t0, %cpu, %t0; ld.global.u64 %t5, [%t0 + 256];\n"
       << "  setp.eq.u32 %p0, %w1, 1; @%p0 bra L_fma_d;\n"
       << "  shr.u64 %t1, %t3, 32; cvt.u32.u64 %w3, %t3; setp.ne.u64 %p0, %t1, 4294967295; selp.u32 %w3, 2143289344, %w3, %p0; mov.b32 %fs0, %w3;\n"
       << "  shr.u64 %t1, %t4, 32; cvt.u32.u64 %w3, %t4; setp.ne.u64 %p0, %t1, 4294967295; selp.u32 %w3, 2143289344, %w3, %p0; mov.b32 %fs1, %w3;\n"
       << "  shr.u64 %t1, %t5, 32; cvt.u32.u64 %w3, %t5; setp.ne.u64 %p0, %t1, 4294967295; selp.u32 %w3, 2143289344, %w3, %p0; mov.b32 %fs2, %w3;\n"
       << "  setp.eq.u32 %p0, %uw2, 1; @%p0 neg.f32 %fs2, %fs2;\n"
       << "  setp.eq.u32 %p0, %uw2, 2; @%p0 neg.f32 %fs0, %fs0;\n"
       << "  setp.eq.u32 %p0, %uw2, 3; @%p0 neg.f32 %fs0, %fs0; @%p0 neg.f32 %fs2, %fs2;\n"
       << "  fma.rn.f32 %fs0, %fs0, %fs1, %fs2;\n"
       << "  testp.notanumber.f32 %p0, %fs0; mov.b32 %w0, %fs0; selp.u32 %w0, 2143289344, %w0, %p0;\n"
       << "  cvt.u64.u32 %t0, %w0; or.b64 %t0, %t0, 18446744069414584320; bra L_fp_wb;\n"
       << "L_fma_d:\n"
       << "  mov.b64 %fd0, %t3; mov.b64 %fd1, %t4; mov.b64 %fd2, %t5;\n"
       << "  setp.eq.u32 %p0, %uw2, 1; @%p0 neg.f64 %fd2, %fd2;\n"
       << "  setp.eq.u32 %p0, %uw2, 2; @%p0 neg.f64 %fd0, %fd0;\n"
       << "  setp.eq.u32 %p0, %uw2, 3; @%p0 neg.f64 %fd0, %fd0; @%p0 neg.f64 %fd2, %fd2;\n"
       << "  fma.rn.f64 %fd0, %fd0, %fd1, %fd2;\n"
       << "  testp.notanumber.f64 %p0, %fd0; mov.b64 %t0, %fd0; selp.u64 %t0, 9221120237041090560, %t0, %p0; bra L_fp_wb;\n\n";

    ss << "L_FP_OP:\n"
       << "  and.b64 %t0, %sst, " << MSTATUS_FS_MASK << "; setp.eq.u64 %p0, %t0, 0; @%p0 bra L_undo_exit;\n"
       << "  bfe.u32 %w0, %uw3, 12, 3;\n"
       << "  setp.eq.u32 %p0, %uw2, 120; @%p0 bra L_fp_mvwx;\n"
       << "  setp.eq.u32 %p0, %uw2, 121; @%p0 bra L_fp_mvdx;\n"
       << "  setp.eq.u32 %p0, %uw2, 112; @%p0 bra L_fp_mvxw;\n"
       << "  setp.eq.u32 %p0, %uw2, 113; @%p0 bra L_fp_mvxd;\n"
       << "  mul.wide.u32 %t0, %rs1, 8; add.u64 %t0, %cpu, %t0; ld.global.u64 %t3, [%t0 + 256];\n"
       << "  mul.wide.u32 %t0, %rs2, 8; add.u64 %t0, %cpu, %t0; ld.global.u64 %t4, [%t0 + 256];\n"
       << "  setp.eq.u32 %p0, %uw2, 16; @%p0 bra L_fp_sgnjs;\n"
       << "  setp.eq.u32 %p0, %uw2, 17; @%p0 bra L_fp_sgnjd;\n"
       << "  setp.eq.u32 %p0, %uw2, 80; @%p0 bra L_fp_cmps;\n"
       << "  setp.eq.u32 %p0, %uw2, 81; @%p0 bra L_fp_cmpd;\n"
       << "  setp.eq.u32 %p0, %uw2, 20; @%p0 bra L_fp_mms;\n"
       << "  setp.eq.u32 %p0, %uw2, 21; @%p0 bra L_fp_mmd;\n"
       << "  setp.ne.u32 %p0, %w0, 7; @%p0 bra L_fp_rmok;\n"
       << "  ld.global.u32 %w0, [%cpu + " << offsetof(CpuState, fcsr) << "]; bfe.u32 %w0, %w0, 5, 3;\n"
       << "L_fp_rmok:\n"
       << "  setp.eq.u32 %p0, %uw2, 96; @%p0 bra L_fp_f2is;\n"
       << "  setp.eq.u32 %p0, %uw2, 97; @%p0 bra L_fp_f2id;\n"
       << "  setp.ne.u32 %p0, %w0, 0; @%p0 bra L_undo_exit;\n"
       << "  setp.eq.u32 %p0, %uw2, 104; @%p0 bra L_fp_i2fs;\n"
       << "  setp.eq.u32 %p0, %uw2, 105; @%p0 bra L_fp_i2fd;\n"
       << "  setp.eq.u32 %p0, %uw2, 32;  @%p0 bra L_fp_d2s;\n"
       << "  setp.eq.u32 %p0, %uw2, 33;  @%p0 bra L_fp_s2d;\n"
       << "  and.b32 %w1, %uw2, 1; setp.ne.u32 %p0, %w1, 0; @%p0 bra L_fp_arith_d;\n"
       << "  shr.u64 %t1, %t3, 32; cvt.u32.u64 %w3, %t3; setp.ne.u64 %p0, %t1, 4294967295; selp.u32 %w3, 2143289344, %w3, %p0; mov.b32 %fs0, %w3;\n"
       << "  shr.u64 %t1, %t4, 32; cvt.u32.u64 %w3, %t4; setp.ne.u64 %p0, %t1, 4294967295; selp.u32 %w3, 2143289344, %w3, %p0; mov.b32 %fs1, %w3;\n"
       << "  setp.eq.u32 %p0, %uw2, 0;  @%p0 add.rn.f32  %fs0, %fs0, %fs1; @%p0 bra L_fp_box_s;\n"
       << "  setp.eq.u32 %p0, %uw2, 4;  @%p0 sub.rn.f32  %fs0, %fs0, %fs1; @%p0 bra L_fp_box_s;\n"
       << "  setp.eq.u32 %p0, %uw2, 8;  @%p0 mul.rn.f32  %fs0, %fs0, %fs1; @%p0 bra L_fp_box_s;\n"
       << "  setp.eq.u32 %p0, %uw2, 12; @%p0 div.rn.f32  %fs0, %fs0, %fs1; @%p0 bra L_fp_box_s;\n"
       << "  setp.eq.u32 %p0, %uw2, 44; @%p0 sqrt.rn.f32 %fs0, %fs0;       @%p0 bra L_fp_box_s;\n"
       << "  bra L_undo_exit;\n"
       << "L_fp_box_s:\n"
       << "  testp.notanumber.f32 %p0, %fs0; mov.b32 %w0, %fs0; selp.u32 %w0, 2143289344, %w0, %p0;\n"
       << "  cvt.u64.u32 %t0, %w0; or.b64 %t0, %t0, 18446744069414584320; bra L_fp_wb;\n"
       << "L_fp_arith_d:\n"
       << "  mov.b64 %fd0, %t3; mov.b64 %fd1, %t4;\n"
       << "  setp.eq.u32 %p0, %uw2, 1;  @%p0 add.rn.f64  %fd0, %fd0, %fd1; @%p0 bra L_fp_box_d;\n"
       << "  setp.eq.u32 %p0, %uw2, 5;  @%p0 sub.rn.f64  %fd0, %fd0, %fd1; @%p0 bra L_fp_box_d;\n"
       << "  setp.eq.u32 %p0, %uw2, 9;  @%p0 mul.rn.f64  %fd0, %fd0, %fd1; @%p0 bra L_fp_box_d;\n"
       << "  setp.eq.u32 %p0, %uw2, 13; @%p0 div.rn.f64  %fd0, %fd0, %fd1; @%p0 bra L_fp_box_d;\n"
       << "  setp.eq.u32 %p0, %uw2, 45; @%p0 sqrt.rn.f64 %fd0, %fd0;       @%p0 bra L_fp_box_d;\n"
       << "  bra L_undo_exit;\n"
       << "L_fp_box_d:\n"
       << "  testp.notanumber.f64 %p0, %fd0; mov.b64 %t0, %fd0; selp.u64 %t0, 9221120237041090560, %t0, %p0; bra L_fp_wb;\n"
       << "L_fp_mvwx:\n"
       << "  setp.ne.u32 %p0, %w0, 0; @%p0 bra L_undo_exit;\n"
       << "  cvt.u32.u64 %w1, %va; cvt.u64.u32 %t0, %w1; or.b64 %t0, %t0, 18446744069414584320; bra L_fp_wb;\n"
       << "L_fp_mvdx:\n"
       << "  setp.ne.u32 %p0, %w0, 0; @%p0 bra L_undo_exit;\n"
       << "  mov.u64 %t0, %va; bra L_fp_wb;\n"
       << "L_fp_mvxw:\n"
       << "  setp.ne.u32 %p0, %w0, 0; @%p0 bra L_undo_exit;\n"
       << "  mul.wide.u32 %t0, %rs1, 8; add.u64 %t0, %cpu, %t0; ld.global.s32 %vres, [%t0 + 256]; bra L_wb_seq;\n"
       << "L_fp_mvxd:\n"
       << "  setp.ne.u32 %p0, %w0, 0; @%p0 bra L_undo_exit;\n"
       << "  mul.wide.u32 %t0, %rs1, 8; add.u64 %t0, %cpu, %t0; ld.global.u64 %vres, [%t0 + 256]; bra L_wb_seq;\n"
       << "L_fp_sgnjs:\n"
       << "  setp.gt.u32 %p0, %w0, 2; @%p0 bra L_undo_exit;\n"
       << "  shr.u64 %t1, %t3, 32; cvt.u32.u64 %w2, %t3; setp.ne.u64 %p0, %t1, 4294967295; selp.u32 %w2, 2143289344, %w2, %p0;\n"
       << "  shr.u64 %t1, %t4, 32; cvt.u32.u64 %w3, %t4; setp.ne.u64 %p0, %t1, 4294967295; selp.u32 %w3, 2143289344, %w3, %p0;\n"
       << "  and.b32 %w4, %w2, 2147483647; and.b32 %w5, %w3, 2147483648;\n"
       << "  setp.eq.u32 %p0, %w0, 0; @%p0 or.b32 %w2, %w4, %w5;\n"
       << "  setp.eq.u32 %p0, %w0, 1; @%p0 xor.b32 %w5, %w5, 2147483648; @%p0 or.b32 %w2, %w4, %w5;\n"
       << "  setp.eq.u32 %p0, %w0, 2; @%p0 xor.b32 %w2, %w2, %w5;\n"
       << "  cvt.u64.u32 %t0, %w2; or.b64 %t0, %t0, 18446744069414584320; bra L_fp_wb;\n"
       << "L_fp_sgnjd:\n"
       << "  setp.gt.u32 %p0, %w0, 2; @%p0 bra L_undo_exit;\n"
       << "  and.b64 %t0, %t3, 9223372036854775807; and.b64 %t1, %t4, 9223372036854775808;\n"
       << "  setp.eq.u32 %p0, %w0, 0; @%p0 or.b64 %t0, %t0, %t1;\n"
       << "  setp.eq.u32 %p0, %w0, 1; @%p0 xor.b64 %t1, %t1, 9223372036854775808; @%p0 or.b64 %t0, %t0, %t1;\n"
       << "  setp.eq.u32 %p0, %w0, 2; @%p0 xor.b64 %t0, %t3, %t1;\n"
       << "  bra L_fp_wb;\n"
       << "L_fp_cmps:\n"
       << "  setp.gt.u32 %p0, %w0, 2; @%p0 bra L_undo_exit;\n"
       << "  shr.u64 %t1, %t3, 32; cvt.u32.u64 %w2, %t3; setp.ne.u64 %p0, %t1, 4294967295; selp.u32 %w2, 2143289344, %w2, %p0; mov.b32 %fs0, %w2;\n"
       << "  shr.u64 %t1, %t4, 32; cvt.u32.u64 %w3, %t4; setp.ne.u64 %p0, %t1, 4294967295; selp.u32 %w3, 2143289344, %w3, %p0; mov.b32 %fs1, %w3;\n"
       << "  setp.eq.f32 %p1, %fs0, %fs1; setp.lt.f32 %p2, %fs0, %fs1; setp.le.f32 %p3, %fs0, %fs1;\n"
       << "  setp.eq.u32 %p4, %w0, 2; setp.eq.u32 %p5, %w0, 1;\n"
       << "  selp.u64 %t0, 1, 0, %p1; selp.u64 %t1, 1, 0, %p2; selp.u64 %t2, 1, 0, %p3;\n"
       << "  selp.u64 %vres, %t1, %t2, %p5; selp.u64 %vres, %t0, %vres, %p4; bra L_wb_seq;\n"
       << "L_fp_cmpd:\n"
       << "  setp.gt.u32 %p0, %w0, 2; @%p0 bra L_undo_exit;\n"
       << "  mov.b64 %fd0, %t3; mov.b64 %fd1, %t4;\n"
       << "  setp.eq.f64 %p1, %fd0, %fd1; setp.lt.f64 %p2, %fd0, %fd1; setp.le.f64 %p3, %fd0, %fd1;\n"
       << "  setp.eq.u32 %p4, %w0, 2; setp.eq.u32 %p5, %w0, 1;\n"
       << "  selp.u64 %t0, 1, 0, %p1; selp.u64 %t1, 1, 0, %p2; selp.u64 %t2, 1, 0, %p3;\n"
       << "  selp.u64 %vres, %t1, %t2, %p5; selp.u64 %vres, %t0, %vres, %p4; bra L_wb_seq;\n"
       << "L_fp_mms:\n"
       << "  setp.gt.u32 %p0, %w0, 1; @%p0 bra L_undo_exit;\n"
       << "  shr.u64 %t1, %t3, 32; cvt.u32.u64 %w2, %t3; setp.ne.u64 %p0, %t1, 4294967295; selp.u32 %w2, 2143289344, %w2, %p0; mov.b32 %fs0, %w2;\n"
       << "  shr.u64 %t1, %t4, 32; cvt.u32.u64 %w3, %t4; setp.ne.u64 %p0, %t1, 4294967295; selp.u32 %w3, 2143289344, %w3, %p0; mov.b32 %fs1, %w3;\n"
       << "  setp.eq.u32 %p4, %w0, 0;\n"
       << "  min.NaN.f32 %fs2, %fs0, %fs1; max.NaN.f32 %fs3, %fs0, %fs1; selp.f32 %fs2, %fs2, %fs3, %p4;\n"
       << "  testp.notanumber.f32 %p0, %fs0; testp.notanumber.f32 %p1, %fs1;\n"
       << "  selp.f32 %fs2, %fs1, %fs2, %p0; selp.f32 %fs2, %fs0, %fs2, %p1;\n"
       << "  and.pred %p2, %p0, %p1; mov.b32 %w1, %fs2; selp.u32 %w1, 2143289344, %w1, %p2;\n"
       << "  cvt.u64.u32 %t0, %w1; or.b64 %t0, %t0, 18446744069414584320; bra L_fp_wb;\n"
       << "L_fp_mmd:\n"
       << "  setp.gt.u32 %p0, %w0, 1; @%p0 bra L_undo_exit;\n"
       << "  mov.b64 %fd0, %t3; mov.b64 %fd1, %t4; setp.eq.u32 %p4, %w0, 0;\n"
       << "  min.f64 %fd2, %fd0, %fd1; max.f64 %fd3, %fd0, %fd1; selp.f64 %fd2, %fd2, %fd3, %p4;\n"
       << "  testp.notanumber.f64 %p0, %fd0; testp.notanumber.f64 %p1, %fd1;\n"
       << "  selp.f64 %fd2, %fd1, %fd2, %p0; selp.f64 %fd2, %fd0, %fd2, %p1;\n"
       << "  and.pred %p2, %p0, %p1; mov.b64 %t0, %fd2; selp.u64 %t0, 9221120237041090560, %t0, %p2; bra L_fp_wb;\n"
       << "L_fp_d2s:\n"
       << "  mov.b64 %fd0, %t3; cvt.rn.f32.f64 %fs0, %fd0; bra L_fp_box_s;\n"
       << "L_fp_s2d:\n"
       << "  shr.u64 %t1, %t3, 32; cvt.u32.u64 %w2, %t3; setp.ne.u64 %p0, %t1, 4294967295; selp.u32 %w2, 2143289344, %w2, %p0; mov.b32 %fs0, %w2;\n"
       << "  cvt.f64.f32 %fd0, %fs0; bra L_fp_box_d;\n"
       << "L_fp_i2fs:\n"
       << "  setp.gt.u32 %p0, %rs2, 3; @%p0 bra L_undo_exit;\n"
       << "  cvt.u32.u64 %w2, %va;\n"
       << "  setp.eq.u32 %p0, %rs2, 0; @%p0 cvt.rn.f32.s32 %fs0, %w2; @%p0 bra L_fp_box_s;\n"
       << "  setp.eq.u32 %p0, %rs2, 1; @%p0 cvt.rn.f32.u32 %fs0, %w2; @%p0 bra L_fp_box_s;\n"
       << "  setp.eq.u32 %p0, %rs2, 2; @%p0 cvt.rn.f32.s64 %fs0, %va; @%p0 bra L_fp_box_s;\n"
       << "  cvt.rn.f32.u64 %fs0, %va; bra L_fp_box_s;\n"
       << "L_fp_i2fd:\n"
       << "  setp.gt.u32 %p0, %rs2, 3; @%p0 bra L_undo_exit;\n"
       << "  cvt.u32.u64 %w2, %va;\n"
       << "  setp.eq.u32 %p0, %rs2, 0; @%p0 cvt.rn.f64.s32 %fd0, %w2; @%p0 bra L_fp_box_d;\n"
       << "  setp.eq.u32 %p0, %rs2, 1; @%p0 cvt.rn.f64.u32 %fd0, %w2; @%p0 bra L_fp_box_d;\n"
       << "  setp.eq.u32 %p0, %rs2, 2; @%p0 cvt.rn.f64.s64 %fd0, %va; @%p0 bra L_fp_box_d;\n"
       << "  cvt.rn.f64.u64 %fd0, %va; bra L_fp_box_d;\n"
       << "L_fp_f2is:\n"
       << "  setp.gt.u32 %p0, %w0, 1; setp.gt.or.u32 %p0, %rs2, 3, %p0; @%p0 bra L_undo_exit;\n"
       << "  shr.u64 %t1, %t3, 32; cvt.u32.u64 %w2, %t3; setp.ne.u64 %p0, %t1, 4294967295; selp.u32 %w2, 2143289344, %w2, %p0; mov.b32 %fs0, %w2;\n"
       << "  testp.notanumber.f32 %p1, %fs0; setp.eq.u32 %p2, %w0, 1;\n"
       << "  setp.eq.u32 %p0, %rs2, 0; @!%p0 bra L_f2is_1;\n"
       << "  cvt.rni.s32.f32 %w3, %fs0; cvt.rzi.s32.f32 %w4, %fs0; selp.u32 %w3, %w4, %w3, %p2; selp.u32 %w3, 2147483647, %w3, %p1; cvt.s64.s32 %vres, %w3; bra L_wb_seq;\n"
       << "L_f2is_1:\n"
       << "  setp.eq.u32 %p0, %rs2, 1; @!%p0 bra L_f2is_2;\n"
       << "  cvt.rni.u32.f32 %w3, %fs0; cvt.rzi.u32.f32 %w4, %fs0; selp.u32 %w3, %w4, %w3, %p2; selp.u32 %w3, 4294967295, %w3, %p1; cvt.s64.s32 %vres, %w3; bra L_wb_seq;\n"
       << "L_f2is_2:\n"
       << "  setp.eq.u32 %p0, %rs2, 2; @!%p0 bra L_f2is_3;\n"
       << "  cvt.rni.s64.f32 %t0, %fs0; cvt.rzi.s64.f32 %t1, %fs0; selp.u64 %t0, %t1, %t0, %p2; selp.u64 %vres, 9223372036854775807, %t0, %p1; bra L_wb_seq;\n"
       << "L_f2is_3:\n"
       << "  cvt.rni.u64.f32 %t0, %fs0; cvt.rzi.u64.f32 %t1, %fs0; selp.u64 %t0, %t1, %t0, %p2; selp.u64 %vres, 18446744073709551615, %t0, %p1; bra L_wb_seq;\n"
       << "L_fp_f2id:\n"
       << "  setp.gt.u32 %p0, %w0, 1; setp.gt.or.u32 %p0, %rs2, 3, %p0; @%p0 bra L_undo_exit;\n"
       << "  mov.b64 %fd0, %t3; testp.notanumber.f64 %p1, %fd0; setp.eq.u32 %p2, %w0, 1;\n"
       << "  setp.eq.u32 %p0, %rs2, 0; @!%p0 bra L_f2id_1;\n"
       << "  cvt.rni.s32.f64 %w3, %fd0; cvt.rzi.s32.f64 %w4, %fd0; selp.u32 %w3, %w4, %w3, %p2; selp.u32 %w3, 2147483647, %w3, %p1; cvt.s64.s32 %vres, %w3; bra L_wb_seq;\n"
       << "L_f2id_1:\n"
       << "  setp.eq.u32 %p0, %rs2, 1; @!%p0 bra L_f2id_2;\n"
       << "  cvt.rni.u32.f64 %w3, %fd0; cvt.rzi.u32.f64 %w4, %fd0; selp.u32 %w3, %w4, %w3, %p2; selp.u32 %w3, 4294967295, %w3, %p1; cvt.s64.s32 %vres, %w3; bra L_wb_seq;\n"
       << "L_f2id_2:\n"
       << "  setp.eq.u32 %p0, %rs2, 2; @!%p0 bra L_f2id_3;\n"
       << "  cvt.rni.s64.f64 %t0, %fd0; cvt.rzi.s64.f64 %t1, %fd0; selp.u64 %t0, %t1, %t0, %p2; selp.u64 %vres, 9223372036854775807, %t0, %p1; bra L_wb_seq;\n"
       << "L_f2id_3:\n"
       << "  cvt.rni.u64.f64 %t0, %fd0; cvt.rzi.u64.f64 %t1, %fd0; selp.u64 %t0, %t1, %t0, %p2; selp.u64 %vres, 18446744073709551615, %t0, %p1; bra L_wb_seq;\n\n";

    // ---- L1 Read & Write TLB miss + Direct-VRAM FB + SMC check ----
    ss << "L_rtlb_miss:\n"
       << "  shr.u64 %t1, %addr, 12; and.b64 %t2, %t1, 1099511627775; or.b64 %t2, %t2, %tlb_hi;\n"
       << "  and.b64 %t3, %t1, " << SW_TLB_MASK << "; shl.b64 %t3, %t3, 3; add.u64 %t3, %tlb, %t3;\n"
       << "  ld.global.u64 %t4, [%t3 + " << offsetof(CpuTlb, rtag) << "];\n"
       << "  setp.eq.u64 %p0, %t4, %t2; @%p0 bra L_rtlb_l1hit;\n"
       << "  and.b64 %t5, %tlb_hi, " << (1ULL << 60) << "; setp.ne.u64 %p0, %t5, 0; @%p0 mov.u32 %w_acc, 1; @%p0 bra L_sv39_walk;\n"
       << "  setp.lt.u64 %p0, %addr, " << PHYS_RAM_BASE << "; @%p0 bra L_rtlb_fb;\n"
       << "  ld.global.u64 %t5, [%vm + " << offsetof(VmState, ram_size) << "];\n"
       << "  sub.u64 %t4, %addr, " << PHYS_RAM_BASE << "; setp.ge.u64 %p0, %t4, %t5; @%p0 bra L_undo_exit;\n"
       << "  and.b64 %t4, %t4, 18446744073709547520;\n"
       << "  st.global.u64 [%t3 + " << offsetof(CpuTlb, rtag) << "], %t2;\n"
       << "  st.global.u64 [%t3 + " << offsetof(CpuTlb, rpa)  << "], %t4; bra L_rtlb_set;\n"
       << "L_rtlb_fb:\n"
       << "  setp.lt.u64 %p0, %addr, " << PHYS_FB_BASE << "; @%p0 mov.u64 %t4, %addr; @%p0 bra L_mmio_rd;\n"
       << "  sub.u64 %t5, %addr, " << PHYS_FB_BASE << "; setp.ge.u64 %p0, %t5, " << PHYS_FB_MAX_SIZE << "; @%p0 bra L_undo_exit;\n"
       << "  setp.eq.u32 %p0, %uid, " << (uint32_t)MK_FU_AMO_LR << "; @%p0 bra L_undo_exit;\n"
       << "  ld.global.u64 %t6, [%vm + " << offsetof(VmState, fb) << "];\n"
       << "  setp.eq.u64 %p0, %t6, 0; @%p0 bra L_rtlb_fb0;\n"
       << "  ld.global.u32 %w1, [%vm + " << offsetof(VmState, fb_width) << "];\n"
       << "  ld.global.u32 %w2, [%vm + " << offsetof(VmState, fb_height) << "];\n"
       << "  mul.wide.u32 %t7, %w1, %w2; shl.b64 %t7, %t7, 2;\n"
       << "  and.b64 %t5, %t5, 18446744073709547520; add.u64 %t0, %t5, 4096; setp.gt.u64 %p0, %t0, %t7; @%p0 bra L_undo_exit;\n"
       << "  sub.u64 %t4, %t6, %ram; add.u64 %t4, %t4, %t5;\n"
       << "  st.global.u64 [%t3 + " << offsetof(CpuTlb, rtag) << "], %t2;\n"
       << "  st.global.u64 [%t3 + " << offsetof(CpuTlb, rpa)  << "], %t4; bra L_rtlb_set;\n"
       << "L_rtlb_fb0:\n"
       << "  setp.gt.u32 %p0, %uid, " << (uint32_t)MK_FU_LWU << "; @%p0 bra L_undo_exit;\n"
       << "  mov.u64 %vres, 0; bra L_wb_seq;\n"
       << "L_rtlb_l1hit:\n"
       << "  ld.global.u64 %t4, [%t3 + " << offsetof(CpuTlb, rpa) << "];\n"
       << "L_rtlb_set:\n"
       << "  and.b64 %t0, %addr, 18446744073709547520;\n"
       << "  mov.u64 %l0_r_vpg, %t0; add.u64 %t5, %ram, %t4; sub.u64 %l0_r_delta, %t5, %t0;\n"
       << "  sub.u32 %w0, %uid, " << (uint32_t)MK_FU_LB << ";\n"
       << "L_ld_ret: .branchtargets L_ld_go_0, L_ld_go_1, L_ld_go_2, L_ld_go_3, L_ld_go_4, L_ld_go_5, L_ld_go_6, L_ld_go_7, L_ld_go_8, L_ld_go_9;\n"
       << "  brx.idx %w0, L_ld_ret;\n\n";

    ss << "L_wtlb_miss:\n"
       << "  shr.u64 %t1, %addr, 12; and.b64 %t2, %t1, 1099511627775; or.b64 %t2, %t2, %tlb_hi;\n"
       << "  and.b64 %t3, %t1, " << SW_TLB_MASK << "; shl.b64 %t3, %t3, 3; add.u64 %t3, %tlb, %t3;\n"
       << "  ld.global.u64 %t4, [%t3 + " << offsetof(CpuTlb, wtag) << "];\n"
       << "  setp.eq.u64 %p0, %t4, %t2; @%p0 bra L_wtlb_l1hit;\n"
       << "  and.b64 %t5, %tlb_hi, " << (1ULL << 60) << "; setp.ne.u64 %p0, %t5, 0; @%p0 mov.u32 %w_acc, 2; @%p0 bra L_sv39_walk;\n"
       << "  setp.lt.u64 %p0, %addr, " << PHYS_RAM_BASE << "; @%p0 bra L_wtlb_fb;\n"
       << "  ld.global.u64 %t5, [%vm + " << offsetof(VmState, ram_size) << "];\n"
       << "  sub.u64 %t4, %addr, " << PHYS_RAM_BASE << "; setp.ge.u64 %p0, %t4, %t5; @%p0 bra L_undo_exit;\n"
       << "  and.b64 %t4, %t4, 18446744073709547520; bra L_wtlb_smc;\n"
       << "L_wtlb_fb:\n"
       << "  setp.lt.u64 %p0, %addr, " << PHYS_FB_BASE << "; @%p0 mov.u64 %t4, %addr; @%p0 bra L_mmio_wr;\n"
       << "  sub.u64 %t5, %addr, " << PHYS_FB_BASE << "; setp.ge.u64 %p0, %t5, " << PHYS_FB_MAX_SIZE << "; @%p0 bra L_undo_exit;\n"
       << "  setp.eq.u32 %p0, %uid, " << (uint32_t)MK_FU_AMO_RW << "; @%p0 bra L_undo_exit;\n"
       << "  ld.global.u64 %t6, [%vm + " << offsetof(VmState, fb) << "];\n"
       << "  setp.eq.u64 %p0, %t6, 0; @%p0 bra L_seq_next;\n"
       << "  ld.global.u32 %w1, [%vm + " << offsetof(VmState, fb_width) << "];\n"
       << "  ld.global.u32 %w2, [%vm + " << offsetof(VmState, fb_height) << "];\n"
       << "  mul.wide.u32 %t7, %w1, %w2; shl.b64 %t7, %t7, 2;\n"
       << "  and.b64 %t5, %t5, 18446744073709547520; add.u64 %t0, %t5, 4096; setp.gt.u64 %p0, %t0, %t7; @%p0 bra L_undo_exit;\n"
       << "  sub.u64 %t4, %t6, %ram; add.u64 %t4, %t4, %t5;\n"
       << "  st.global.u32 [%vm + " << offsetof(VmState, fb_dirty_gpu) << "], 1;\n"
       << "  bra L_wtlb_set;\n"
       << "L_wtlb_l1hit:\n"
       << "  ld.global.u64 %t4, [%t3 + " << offsetof(CpuTlb, wpa) << "];\n"
       << "L_wtlb_smc:\n"
       // Framebuffer TLB hits store (fb - ram + fb_off) in wpa, which lies outside [0, ram_size)
       // (and may wrap to ~UINT64_MAX if fb < ram): NEVER index jit_page_bitmap with an FB delta!
       << "  ld.global.u64 %t5, [%vm + " << offsetof(VmState, ram_size) << "];\n"
       << "  setp.ge.u64 %p0, %t4, %t5;\n"
       << "  @%p0 st.global.u32 [%vm + " << offsetof(VmState, fb_dirty_gpu) << "], 1;\n"
       << "  @%p0 bra L_wtlb_set;\n"
       << "  ld.global.u64 %t5, [%vm + " << offsetof(VmState, jit_page_bitmap) << "];\n"
       << "  setp.eq.u64 %p0, %t5, 0; @%p0 bra L_wtlb_set;\n"
       << "  shr.u64 %t6, %t4, 12; shr.u64 %t7, %t6, 5; shl.b64 %t7, %t7, 2; add.u64 %t7, %t5, %t7;\n"
       << "  ld.global.u32 %w1, [%t7]; cvt.u32.u64 %w2, %t6; and.b32 %w2, %w2, 31;\n"
       << "  shr.u32 %w1, %w1, %w2; and.b32 %w1, %w1, 1; setp.ne.u32 %p0, %w1, 0;\n"
       << "  @%p0 st.global.u64 [%t3 + " << offsetof(CpuTlb, wtag) << "], %rz;\n"
       << "  @%p0 bra L_undo_exit;\n"
       << "L_wtlb_set:\n"
       << "  st.global.u64 [%t3 + " << offsetof(CpuTlb, wtag) << "], %t2;\n"
       << "  st.global.u64 [%t3 + " << offsetof(CpuTlb, wpa)  << "], %t4;\n"
       << "  and.b64 %t0, %addr, 18446744073709547520;\n"
       << "  mov.u64 %l0_w_vpg, %t0; add.u64 %t5, %ram, %t4; sub.u64 %l0_w_delta, %t5, %t0;\n"
       << "  sub.u32 %w0, %uid, " << (uint32_t)MK_FU_SB << ";\n"
       << "L_st_ret: .branchtargets L_st_go_0, L_st_go_1, L_st_go_2, L_st_go_3, L_st_go_4, L_st_go_5, L_st_go_6;\n"
       << "  brx.idx %w0, L_st_ret;\n\n";

    // ---- Inline Sv39 / Sv48 Walker with Atomic Hardware A/D Bit Update + Inline S-Mode Page Fault Delivery! ----
    ss << "L_sv39_walk:\n"
       << "  ld.global.u64 %t5, [%vm + " << offsetof(VmState, ram_size) << "];\n"
       << "  mov.u64 %t6, %satp_root;\n"
       << "  setp.eq.u32 %p0, %w_mode, 9; @%p0 bra L_sv48_l3;\n"
       << "  shl.b64 %t0, %addr, 25; shr.s64 %t0, %t0, 25; setp.ne.u64 %p0, %t0, %addr; @%p0 bra L_wk_pf;\n"
       << "  bra L_sv_l2;\n"
       << "L_sv48_l3:\n"
       << "  shl.b64 %t0, %addr, 16; shr.s64 %t0, %t0, 16; setp.ne.u64 %p0, %t0, %addr; @%p0 bra L_wk_pf;\n"
       << "  shr.u64 %t0, %addr, 39; and.b64 %t0, %t0, 511; shl.b64 %t0, %t0, 3;\n"
       << "  add.u64 %t1, %t6, %t0; setp.lt.u64 %p0, %t1, " << PHYS_RAM_BASE << "; @%p0 bra L_wk_fail;\n"
       << "  sub.u64 %t2, %t1, " << PHYS_RAM_BASE << "; setp.ge.u64 %p0, %t2, %t5; @%p0 bra L_wk_fail;\n"
       << "  add.u64 %gptr, %ram, %t2; ld.global.u64 %t7, [%gptr];\n"
       << "  and.b64 %t0, %t7, 1; setp.eq.u64 %p0, %t0, 0; @%p0 bra L_wk_pf;\n"
       << "  and.b64 %t0, %t7, 6; setp.eq.u64 %p0, %t0, 4; @%p0 bra L_wk_pf;\n"
       << "  and.b64 %t0, %t7, 10; setp.ne.u64 %p0, %t0, 0; @%p0 bra L_wk_pf;\n"
       << "  and.b64 %t0, %t7, 208; setp.ne.u64 %p0, %t0, 0; @%p0 bra L_wk_pf;\n"
       << "  shr.u64 %t6, %t7, 10; and.b64 %t6, %t6, 17592186044415; shl.b64 %t6, %t6, 12;\n"
       << "L_sv_l2:\n"
       << "  shr.u64 %t0, %addr, 30; and.b64 %t0, %t0, 511; shl.b64 %t0, %t0, 3;\n"
       << "  add.u64 %t1, %t6, %t0; setp.lt.u64 %p0, %t1, " << PHYS_RAM_BASE << "; @%p0 bra L_wk_fail;\n"
       << "  sub.u64 %t2, %t1, " << PHYS_RAM_BASE << "; setp.ge.u64 %p0, %t2, %t5; @%p0 bra L_wk_fail;\n"
       << "  add.u64 %gptr, %ram, %t2; ld.global.u64 %t7, [%gptr];\n"
       << "  and.b64 %t0, %t7, 1; setp.eq.u64 %p0, %t0, 0; @%p0 bra L_wk_pf;\n"
       << "  and.b64 %t0, %t7, 6; setp.eq.u64 %p0, %t0, 4; @%p0 bra L_wk_pf;\n"
       << "  and.b64 %t0, %t7, 10; setp.ne.u64 %p0, %t0, 0; @%p0 bra L_wk_lf2;\n"
       << "  and.b64 %t0, %t7, 208; setp.ne.u64 %p0, %t0, 0; @%p0 bra L_wk_pf;\n"
       << "  shr.u64 %t6, %t7, 10; and.b64 %t6, %t6, 17592186044415; shl.b64 %t6, %t6, 12;\n"
       << "  shr.u64 %t0, %addr, 21; and.b64 %t0, %t0, 511; shl.b64 %t0, %t0, 3;\n"
       << "  add.u64 %t1, %t6, %t0; setp.lt.u64 %p0, %t1, " << PHYS_RAM_BASE << "; @%p0 bra L_wk_fail;\n"
       << "  sub.u64 %t2, %t1, " << PHYS_RAM_BASE << "; setp.ge.u64 %p0, %t2, %t5; @%p0 bra L_wk_fail;\n"
       << "  add.u64 %gptr, %ram, %t2; ld.global.u64 %t7, [%gptr];\n"
       << "  and.b64 %t0, %t7, 1; setp.eq.u64 %p0, %t0, 0; @%p0 bra L_wk_pf;\n"
       << "  and.b64 %t0, %t7, 6; setp.eq.u64 %p0, %t0, 4; @%p0 bra L_wk_pf;\n"
       << "  and.b64 %t0, %t7, 10; setp.ne.u64 %p0, %t0, 0; @%p0 bra L_wk_lf1;\n"
       << "  and.b64 %t0, %t7, 208; setp.ne.u64 %p0, %t0, 0; @%p0 bra L_wk_pf;\n"
       << "  shr.u64 %t6, %t7, 10; and.b64 %t6, %t6, 17592186044415; shl.b64 %t6, %t6, 12;\n"
       << "  shr.u64 %t0, %addr, 12; and.b64 %t0, %t0, 511; shl.b64 %t0, %t0, 3;\n"
       << "  add.u64 %t1, %t6, %t0; setp.lt.u64 %p0, %t1, " << PHYS_RAM_BASE << "; @%p0 bra L_wk_fail;\n"
       << "  sub.u64 %t2, %t1, " << PHYS_RAM_BASE << "; setp.ge.u64 %p0, %t2, %t5; @%p0 bra L_wk_fail;\n"
       << "  add.u64 %gptr, %ram, %t2; ld.global.u64 %t7, [%gptr];\n"
       << "  and.b64 %t0, %t7, 1; setp.eq.u64 %p0, %t0, 0; @%p0 bra L_wk_pf;\n"
       << "  and.b64 %t0, %t7, 6; setp.eq.u64 %p0, %t0, 4; @%p0 bra L_wk_pf;\n"
       << "  and.b64 %t0, %t7, 10; setp.eq.u64 %p0, %t0, 0; @%p0 bra L_wk_pf;\n"
       << "  shr.u64 %t4, %t7, 10; and.b64 %t4, %t4, 17592186044415; shl.b64 %t4, %t4, 12; bra L_wk_perm;\n"
       << "L_wk_lf2:\n"
       << "  shr.u64 %t1, %t7, 10; and.b64 %t1, %t1, 17592186044415; and.b64 %t2, %t1, 262143; setp.ne.u64 %p0, %t2, 0; @%p0 bra L_wk_pf;\n"
       << "  shl.b64 %t4, %t1, 12; and.b64 %t2, %addr, 1073737728; or.b64 %t4, %t4, %t2; bra L_wk_perm;\n"
       << "L_wk_lf1:\n"
       << "  shr.u64 %t1, %t7, 10; and.b64 %t1, %t1, 17592186044415; and.b64 %t2, %t1, 511; setp.ne.u64 %p0, %t2, 0; @%p0 bra L_wk_pf;\n"
       << "  shl.b64 %t4, %t1, 12; and.b64 %t2, %addr, 2093056; or.b64 %t4, %t4, %t2;\n"
       << "L_wk_perm:\n"
       << "  and.b64 %t0, %t7, 16; setp.eq.u32 %p0, %priv, 0; setp.eq.and.u64 %p0, %t0, 0, %p0; @%p0 bra L_wk_pf;\n"
       << "  setp.eq.u32 %p0, %priv, 1; setp.ne.and.u64 %p0, %t0, 0, %p0; @%p0 bra L_wk_chk_sum;\n"
       << "  bra L_wk_acc;\n"
       << "L_wk_chk_sum:\n"
       << "  setp.eq.u32 %p0, %w_acc, 0; setp.eq.or.u32 %p0, %w_acc, 3, %p0; @%p0 bra L_wk_pf;\n"
       << "  and.b64 %t0, %sst, " << MSTATUS_SUM << "; setp.eq.u64 %p0, %t0, 0; @%p0 bra L_wk_pf;\n"
       << "L_wk_acc:\n"
       << "  setp.eq.u32 %p0, %w_acc, 2; @%p0 bra L_wk_w;\n"
       << "  setp.ne.u32 %p0, %w_acc, 1; @%p0 bra L_wk_x;\n"
       << "  and.b64 %t1, %sst, " << MSTATUS_MXR << "; setp.ne.u64 %p0, %t1, 0; selp.u64 %t1, 10, 2, %p0;\n"
       << "  and.b64 %t0, %t7, %t1; setp.eq.u64 %p0, %t0, 0; @%p0 bra L_wk_pf; bra L_wk_ad;\n"
       << "L_wk_x: and.b64 %t0, %t7, 8; setp.eq.u64 %p0, %t0, 0; @%p0 bra L_wk_pf; bra L_wk_ad;\n"
       << "L_wk_w: and.b64 %t0, %t7, 4; setp.eq.u64 %p0, %t0, 0; @%p0 bra L_wk_pf;\n"
       // Atomic Svadu hardware A/D bit update (matches rv64_mmu.cuh:252!)
       << "L_wk_ad:\n"
       << "  setp.eq.u32 %p0, %w_acc, 2; selp.u64 %t1, 192, 64, %p0;\n" // 64=PTE_A, 192=PTE_A|PTE_D
       << "  and.b64 %t0, %t7, %t1; setp.eq.u64 %p0, %t0, %t1; @%p0 bra L_wk_ram;\n"
       << "  atom.global.or.b64 %t0, [%gptr], %t1;\n"
       << "L_wk_ram:\n"
       << "  setp.lt.u64 %p0, %t4, " << PHYS_RAM_BASE << "; @%p0 bra L_wk_fb;\n"
       << "  sub.u64 %t4, %t4, " << PHYS_RAM_BASE << "; setp.ge.u64 %p0, %t4, %t5; @%p0 bra L_wk_fail;\n"
       << "  shr.u64 %t1, %addr, 12; and.b64 %t2, %t1, 1099511627775; or.b64 %t2, %t2, %tlb_hi;\n"
       << "  and.b64 %t3, %t1, " << SW_TLB_MASK << "; shl.b64 %t3, %t3, 3; add.u64 %t3, %tlb, %t3;\n"
       << "  setp.eq.u32 %p0, %w_acc, 0; @%p0 bra L_wk_sti;\n"
       << "  setp.eq.u32 %p0, %w_acc, 3; @%p0 bra L_wk_stx;\n"
       << "  setp.eq.u32 %p0, %w_acc, 1; @%p0 bra L_wk_str;\n"
       << "  bra L_wtlb_smc;\n"
       << "L_wk_fb:\n"
       << "  setp.eq.u32 %p0, %w_acc, 0; setp.eq.or.u32 %p0, %w_acc, 3, %p0; @%p0 bra L_wk_fail;\n"
       << "  setp.lt.u64 %p0, %t4, " << PHYS_FB_BASE << "; @%p0 bra L_wk_mmio;\n"
       << "  sub.u64 %t6, %t4, " << PHYS_FB_BASE << "; setp.ge.u64 %p0, %t6, " << PHYS_FB_MAX_SIZE << "; @%p0 bra L_wk_fail;\n"
       << "  setp.eq.u32 %p0, %uid, " << (uint32_t)MK_FU_AMO_LR << "; setp.eq.or.u32 %p0, %uid, " << (uint32_t)MK_FU_AMO_RW << ", %p0; @%p0 bra L_wk_fail;\n"
       << "  ld.global.u64 %t7, [%vm + " << offsetof(VmState, fb) << "];\n"
       << "  setp.eq.u64 %p0, %t7, 0; @%p0 bra L_wk_fb0;\n"
       << "  ld.global.u32 %w1, [%vm + " << offsetof(VmState, fb_width) << "];\n"
       << "  ld.global.u32 %w2, [%vm + " << offsetof(VmState, fb_height) << "];\n"
       << "  mul.wide.u32 %t1, %w1, %w2; shl.b64 %t1, %t1, 2;\n"
       << "  add.u64 %t0, %t6, 4096; setp.gt.u64 %p0, %t0, %t1; @%p0 bra L_wk_fail;\n"
       << "  sub.u64 %t4, %t7, %ram; add.u64 %t4, %t4, %t6;\n"
       << "  shr.u64 %t1, %addr, 12; and.b64 %t2, %t1, 1099511627775; or.b64 %t2, %t2, %tlb_hi;\n"
       << "  and.b64 %t3, %t1, " << SW_TLB_MASK << "; shl.b64 %t3, %t3, 3; add.u64 %t3, %tlb, %t3;\n"
       << "  setp.eq.u32 %p0, %w_acc, 1; @%p0 bra L_wk_str;\n"
       << "  st.global.u32 [%vm + " << offsetof(VmState, fb_dirty_gpu) << "], 1;\n"
       << "  bra L_wtlb_set;\n"
       << "L_wk_fb0:\n"
       << "  setp.eq.u32 %p0, %w_acc, 2; @%p0 bra L_seq_next;\n"
       << "  setp.gt.u32 %p0, %uid, " << (uint32_t)MK_FU_LWU << "; @%p0 bra L_wk_fail;\n"
       << "  mov.u64 %vres, 0; bra L_wb_seq;\n"
       << "L_wk_str:\n"
       << "  st.global.u64 [%t3 + " << offsetof(CpuTlb, rtag) << "], %t2; st.global.u64 [%t3 + " << offsetof(CpuTlb, rpa) << "], %t4; bra L_rtlb_set;\n"
       << "L_wk_stx:\n"
       << "  st.global.u64 [%t3 + " << offsetof(CpuTlb, itag) << "], %t2; st.global.u64 [%t3 + " << offsetof(CpuTlb, ipa) << "], %t4; bra L_xpg_got;\n"
       << "L_wk_sti:\n"
       << "  st.global.u64 [%t3 + " << offsetof(CpuTlb, itag) << "], %t2; st.global.u64 [%t3 + " << offsetof(CpuTlb, ipa) << "], %t4;\n"
       << "  and.b64 %i_vpg, %pc, 18446744073709547520; mov.u64 %i_rpage, %t4;\n"
       << "  shr.u64 %t1, %i_rpage, %uop_tsh; cvt.u32.u64 %w0, %t1; and.b32 %w0, %w0, 2097151; or.b32 %exp_tag, %gen_hi, %w0;\n"
       << "  bra L_same_ipg;\n"
       // Inline S-Mode Page Fault Delivery (CAUSE 12=Fetch, 13=Load, 15=Store)!
       << "L_wk_pf:\n"
       << "  mov.u64 %t0, 12;\n"
       << "  setp.eq.u32 %p0, %w_acc, 1; @%p0 mov.u64 %t0, 13;\n"
       << "  setp.eq.u32 %p0, %w_acc, 2; @%p0 mov.u64 %t0, 15;\n"
       // Check delegation to S-mode
       << "  ld.global.u32 %w0, [%vm + " << offsetof(VmState, linux_sbi_mode) << "];\n"
       << "  setp.ne.u32 %p0, %w0, 0; @%p0 bra L_wk_pf_go;\n"
       << "  setp.gt.u32 %p0, %priv, " << PRIV_S << "; @%p0 bra L_wk_fail;\n"
       << "  ld.global.u64 %t1, [%cpu + " << offsetof(CpuState, medeleg) << "];\n"
       << "  cvt.u32.u64 %w1, %t0; shr.u64 %t1, %t1, %w1; and.b64 %t1, %t1, 1;\n"
       << "  setp.eq.u64 %p0, %t1, 0; @%p0 bra L_wk_fail;\n"
       << "L_wk_pf_go:\n"
       // Undo 1 retired insn count for faulting data load/store (w_acc == 1 || w_acc == 2)
       << "  setp.eq.u32 %p0, %w_acc, 1; setp.eq.or.u32 %p0, %w_acc, 2, %p0;\n"
       << "  @%p0 sub.u64 %tot_insns, %tot_insns, 1; @%p0 add.u32 %rem, %rem, 1;\n"
       << "  shl.b64 %t1, %t0, 2; add.u64 %t1, %vm, %t1; add.u64 %t1, %t1, " << offsetof(VmState, diag_exc_cnt) << ";\n"
       << "  atom.global.add.u32 %w0, [%t1], 1;\n"
       << "  st.global.u64 [%vm + " << offsetof(VmState, diag_last_scause) << "], %t0;\n"
       << "  st.global.u64 [%vm + " << offsetof(VmState, diag_last_sepc)   << "], %pc;\n"
       << "  st.global.u64 [%vm + " << offsetof(VmState, diag_last_stval)  << "], %addr;\n"
       << "  ld.global.u64 %t1, [%cpu + " << offsetof(CpuState, traps) << "]; add.u64 %t1, %t1, 1; st.global.u64 [%cpu + " << offsetof(CpuState, traps) << "], %t1;\n"
       << "  st.global.u32 [%cpu + " << offsetof(CpuState, lr_size) << "], 0;\n"
       << "  st.global.u64 [%cpu + " << offsetof(CpuState, sepc) << "], %pc;\n"
       << "  st.global.u64 [%cpu + " << offsetof(CpuState, scause) << "], %t0;\n"
       << "  st.global.u64 [%cpu + " << offsetof(CpuState, stval) << "], %addr;\n"
       << "  and.b64 %t1, %sst, " << MSTATUS_SIE << "; shl.b64 %t1, %t1, 4;\n"
       << "  and.b32 %w0, %priv, 1; cvt.u64.u32 %t2, %w0; shl.b64 %t2, %t2, 8;\n"
       << "  and.b64 %sst, %sst, " << ~(MSTATUS_SIE | MSTATUS_SPIE | MSTATUS_SPP) << "; or.b64 %sst, %sst, %t1; or.b64 %sst, %sst, %t2;\n"
       << "  st.global.u64 [%cpu + " << offsetof(CpuState, sstatus) << "], %sst;\n"
       << "  mov.u32 %priv, 1; st.global.u32 [%cpu + " << offsetof(CpuState, priv) << "], 1;\n"
       << "  and.b64 %tlb_hi, %tlb_hi, " << ~(3ULL << 40) << "; or.b64 %tlb_hi, %tlb_hi, " << (1ULL << 40) << ";\n"
       << "  mov.u64 %i_vpg, 1; mov.u64 %l0_r_vpg, 1; mov.u64 %l0_w_vpg, 1; mov.u32 %ctx_dirty, 1;\n"
       << "  setp.eq.u32 %p_prog, 0, 0; setp.ne.u32 %p_cold, 0, 0;\n"
       << "  ld.global.u64 %t2, [%cpu + " << offsetof(CpuState, stvec) << "]; and.b64 %pc, %t2, 18446744073709551612;\n"
       << "  bra L_branch_target;\n"
       << "L_wk_fail:\n"
       << "  setp.eq.u32 %p0, %w_acc, 0; setp.eq.or.u32 %p0, %w_acc, 3, %p0; @%p0 bra L_slow_exit;\n"
       << "  bra L_undo_exit;\n\n"
       // ---- Inline GPU NS16550A UART (0x1000_0000) & Goldfish RTC (0x0010_1000) MMIO ----
       << "L_wk_mmio:\n"
       << "  and.b64 %t0, %addr, 4095; or.b64 %t4, %t4, %t0;\n"
       << "  setp.eq.u32 %p0, %w_acc, 1; @%p0 bra L_mmio_rd;\n"
       << "  bra L_mmio_wr;\n"
       << "L_mmio_rd:\n"
       << "  setp.gt.u32 %p0, %uid, " << (uint32_t)MK_FU_LWU << "; setp.eq.or.u32 %p0, %uid, " << (uint32_t)MK_FU_LD << ", %p0; @%p0 bra L_undo_exit;\n"
       << "  sub.u64 %t0, %t4, " << PHYS_UART_BASE << "; setp.lt.u64 %p0, %t0, 8; @%p0 bra L_mmio_uart_rd;\n"
       << "  sub.u64 %t0, %t4, " << PHYS_RTC_BASE  << "; setp.lt.u64 %p0, %t0, 8; @%p0 bra L_mmio_rtc_rd;\n"
       << "  bra L_undo_exit;\n"
       << "L_mmio_uart_rd:\n"
       << "  ld.global.u64 %gptr, [%vm + " << offsetof(VmState, bridge) << "]; setp.eq.u64 %p0, %gptr, 0; @%p0 bra L_undo_exit;\n"
       << "  cvt.u32.u64 %w0, %t0;\n"
       // offset 5 (LSR): 0x60 | (rx_head != rx_tail)
       << "  setp.ne.u32 %p0, %w0, 5; @%p0 bra L_ur_chk6;\n"
       << "  ld.global.cv.u32 %w1, [%gptr + " << offsetof(HostBridge, uart_rx_head) << "];\n"
       << "  ld.global.cv.u32 %w2, [%gptr + " << offsetof(HostBridge, uart_rx_tail) << "];\n"
       << "  setp.ne.u32 %p0, %w1, %w2; selp.u32 %w3, 97, 96, %p0; bra L_ur_done;\n"
       << "L_ur_chk6:\n"
       // offset 6 (MSR): 0xB0
       << "  setp.eq.u32 %p0, %w0, 6; @%p0 mov.u32 %w3, 176; @%p0 bra L_ur_done;\n"
       // offset 3 (LCR), 4 (MCR), 7 (SCR)
       << "  setp.eq.u32 %p0, %w0, 3; @%p0 ld.global.cv.u32 %w3, [%gptr + " << offsetof(HostBridge, uart_lcr) << "]; @%p0 bra L_ur_mask;\n"
       << "  setp.eq.u32 %p0, %w0, 4; @%p0 ld.global.cv.u32 %w3, [%gptr + " << offsetof(HostBridge, uart_mcr) << "]; @%p0 bra L_ur_mask;\n"
       << "  setp.eq.u32 %p0, %w0, 7; @%p0 ld.global.cv.u32 %w3, [%gptr + " << offsetof(HostBridge, uart_scr) << "]; @%p0 bra L_ur_mask;\n"
       // offset 1 (IER / DLM)
       << "  setp.ne.u32 %p0, %w0, 1; @%p0 bra L_ur_chk2;\n"
       << "  ld.global.cv.u32 %w1, [%gptr + " << offsetof(HostBridge, uart_lcr) << "]; and.b32 %w1, %w1, 128;\n"
       << "  setp.ne.u32 %p0, %w1, 0;\n"
       << "  @%p0  ld.global.cv.u32 %w3, [%gptr + " << offsetof(HostBridge, uart_dlm) << "];\n"
       << "  @!%p0 ld.global.cv.u32 %w3, [%gptr + " << offsetof(HostBridge, uart_ier) << "];\n"
       << "  bra L_ur_mask;\n"
       << "L_ur_chk2:\n"
       // offset 2 (IIR)
       << "  setp.ne.u32 %p0, %w0, 2; @%p0 bra L_ur_chk0;\n"
       << "  ld.global.cv.u32 %w1, [%gptr + " << offsetof(HostBridge, uart_rx_head) << "];\n"
       << "  ld.global.cv.u32 %w2, [%gptr + " << offsetof(HostBridge, uart_rx_tail) << "];\n"
       << "  ld.global.cv.u32 %w4, [%gptr + " << offsetof(HostBridge, uart_ier) << "];\n"
       << "  and.b32 %w5, %w4, 1; setp.ne.u32 %p0, %w5, 0; setp.ne.and.u32 %p0, %w1, %w2, %p0;\n"
       << "  @%p0 mov.u32 %w3, 196; @%p0 bra L_ur_done;\n"
       << "  and.b32 %w5, %w4, 2; setp.ne.u32 %p0, %w5, 0;\n"
       << "  selp.u32 %w3, 194, 193, %p0; bra L_ur_done;\n"
       << "L_ur_chk0:\n"
       // offset 0: DLL if DLAB=1, else fall back to slow path for RBR pop + PLIC IRQ clear
       << "  setp.ne.u32 %p0, %w0, 0; @%p0 bra L_undo_exit;\n"
       << "  ld.global.cv.u32 %w1, [%gptr + " << offsetof(HostBridge, uart_lcr) << "]; and.b32 %w1, %w1, 128;\n"
       << "  setp.eq.u32 %p0, %w1, 0; @%p0 bra L_undo_exit;\n"
       << "  ld.global.cv.u32 %w3, [%gptr + " << offsetof(HostBridge, uart_dll) << "];\n"
       << "L_ur_mask:\n"
       << "  and.b32 %w3, %w3, 255;\n"
       << "L_ur_done:\n"
       << "  cvt.u64.u32 %vres, %w3;\n"
       << "  setp.eq.u32 %p0, %uid, " << (uint32_t)MK_FU_LB << "; @%p0 shl.b64 %vres, %vres, 56; @%p0 shr.s64 %vres, %vres, 56;\n"
       << "  bra L_wb_seq;\n"
       // Goldfish RTC TIME_LOW (+0) & TIME_HIGH (+4) 32-bit reads
       << "L_mmio_rtc_rd:\n"
       << "  setp.ne.u32 %p0, %uid, " << (uint32_t)MK_FU_LW << "; setp.ne.and.u32 %p0, %uid, " << (uint32_t)MK_FU_LWU << ", %p0; @%p0 bra L_undo_exit;\n"
       << "  ld.global.u64 %gptr, [%vm + " << offsetof(VmState, bridge) << "]; setp.eq.u64 %p0, %gptr, 0; @%p0 bra L_undo_exit;\n"
       << "  cvt.u32.u64 %w0, %t0;\n"
       << "  setp.eq.u32 %p0, %w0, 4; @%p0 ld.global.cv.u32 %w3, [%gptr + " << offsetof(HostBridge, rtc_time_high_latch) << "]; @%p0 bra L_rtc_ret;\n"
       << "  setp.ne.u32 %p0, %w0, 0; @%p0 bra L_undo_exit;\n"
       << "  mov.u64 %t1, %globaltimer; ld.global.u64 %t2, [%vm + " << offsetof(VmState, boot_globaltimer_ns) << "];\n"
       << "  sub.u64 %t1, %t1, %t2; ld.global.u64 %t2, [%gptr + " << offsetof(HostBridge, rtc_boot_unix_ns) << "];\n"
       << "  add.u64 %t1, %t1, %t2;\n"
       << "  shr.u64 %t2, %t1, 32; cvt.u32.u64 %w2, %t2;\n"
       << "  st.global.wt.u32 [%gptr + " << offsetof(HostBridge, rtc_time_high_latch) << "], %w2; membar.sys;\n"
       << "  cvt.u32.u64 %w3, %t1;\n"
       << "L_rtc_ret:\n"
       << "  setp.eq.u32 %p0, %uid, " << (uint32_t)MK_FU_LW << ";\n"
       << "  @%p0  cvt.s64.s32 %vres, %w3;\n"
       << "  @!%p0 cvt.u64.u32 %vres, %w3;\n"
       << "  bra L_wb_seq;\n"
       // NS16550A UART Writes: THR (+0 when DLAB=0 && (IER&2)==0), LCR (+3), MCR (+4), SCR (+7)
       << "L_mmio_wr:\n"
       << "  setp.ne.u32 %p0, %uid, " << (uint32_t)MK_FU_SB << "; setp.ne.and.u32 %p0, %uid, " << (uint32_t)MK_FU_SW << ", %p0; @%p0 bra L_undo_exit;\n"
       << "  sub.u64 %t0, %t4, " << PHYS_UART_BASE << "; setp.ge.u64 %p0, %t0, 8; @%p0 bra L_undo_exit;\n"
       << "  ld.global.u64 %gptr, [%vm + " << offsetof(VmState, bridge) << "]; setp.eq.u64 %p0, %gptr, 0; @%p0 bra L_undo_exit;\n"
       << "  cvt.u32.u64 %w0, %t0;\n"
       << "  setp.ne.u32 %p0, %w0, 0; @%p0 bra L_uw_misc;\n"
       << "  ld.global.cv.u32 %w1, [%gptr + " << offsetof(HostBridge, uart_lcr) << "]; and.b32 %w1, %w1, 128; setp.ne.u32 %p0, %w1, 0; @%p0 bra L_undo_exit;\n"
       << "  ld.global.cv.u32 %w1, [%gptr + " << offsetof(HostBridge, uart_ier) << "]; and.b32 %w1, %w1, 2;   setp.ne.u32 %p0, %w1, 0; @%p0 bra L_undo_exit;\n"
       << "  add.u64 %t4, %gptr, " << offsetof(HostBridge, uart_tx_lock) << ";\n"
       << "L_uw_lk:\n"
       << "  atom.sys.global.exch.b32 %w0, [%t4], 1; setp.ne.u32 %p0, %w0, 0; @%p0 bra L_uw_lk;\n"
       << "  ld.global.cv.u32 %w1, [%gptr + " << offsetof(HostBridge, uart_tx_tail) << "];\n"
       << "  ld.global.cv.u32 %w2, [%gptr + " << offsetof(HostBridge, uart_tx_head) << "];\n"
       << "  sub.u32 %w3, %w1, %w2; setp.ge.u32 %p0, %w3, " << (UART_TX_SIZE - 1u) << "; @%p0 bra L_uw_ulk;\n"
       << "  and.b32 %w4, %w1, " << (UART_TX_SIZE - 1u) << "; cvt.u64.u32 %t5, %w4; add.u64 %t5, %gptr, %t5;\n"
       << "  cvt.u32.u64 %w5, %vb; st.global.wt.u8 [%t5 + " << offsetof(HostBridge, uart_tx_buf) << "], %w5;\n"
       << "  membar.sys; add.u32 %w1, %w1, 1; st.global.wt.u32 [%gptr + " << offsetof(HostBridge, uart_tx_tail) << "], %w1; membar.sys;\n"
       << "L_uw_ulk:\n"
       << "  st.global.wt.u32 [%t4], 0; bra L_seq_next;\n"
       << "L_uw_misc:\n"
       << "  cvt.u32.u64 %w1, %vb; and.b32 %w1, %w1, 255;\n"
       << "  setp.eq.u32 %p0, %w0, 3; @%p0 st.global.wt.u32 [%gptr + " << offsetof(HostBridge, uart_lcr) << "], %w1; @%p0 bra L_uw_done;\n"
       << "  setp.eq.u32 %p0, %w0, 4; @%p0 st.global.wt.u32 [%gptr + " << offsetof(HostBridge, uart_mcr) << "], %w1; @%p0 bra L_uw_done;\n"
       << "  setp.eq.u32 %p0, %w0, 7; @%p0 st.global.wt.u32 [%gptr + " << offsetof(HostBridge, uart_scr) << "], %w1; @%p0 bra L_uw_done;\n"
       << "  bra L_undo_exit;\n"
       << "L_uw_done:\n"
       << "  membar.sys; bra L_seq_next;\n\n";

    // ---- Zero-Stack Inline On-Miss RVC (16-bit) + RV64GC (32-bit) Decoder + Macro-Op Fusion ----
    ss << "L_uop_miss:\n"
       << "  add.u64 %t0, %ram, %i_roff;\n"
       << "  ld.global.u16 %w0, [%t0];\n"
       << "  and.b32 %w1, %w0, 3;\n"
       << "  setp.ne.u32 %p0, %w1, 3; @%p0 bra L_rvc_exp;\n"
       << "  and.b64 %t1, %i_roff, 4095; setp.gt.u64 %p0, %t1, 4092;\n"
       << "  @!%p0 bra L_fetch_hi;\n"
       << "  setp.ne.u32 %p1, %w_mode, 0; @%p1 bra L_xpg_fetch;\n"
       << "  ld.global.u64 %t3, [%vm + " << offsetof(VmState, ram_size) << "];\n"
       << "  add.u64 %t2, %i_roff, 4; setp.gt.u64 %p1, %t2, %t3; @%p1 bra L_slow_exit;\n"
       << "L_fetch_hi:\n"
       << "  ld.global.u16 %w2, [%t0 + 2]; shl.b32 %w2, %w2, 16; or.b32 %w7, %w0, %w2;\n"
       << "  mov.u32 %ilen, 4; bra L_dec32;\n"
       // Inline Sv39/Sv48 cross-page 4-byte instruction fetch (poff == 4094 / 0xFFE): ZERO kernel exits!
       << "L_xpg_fetch:\n"
       << "  mov.u32 %rs2, %w0;\n"
       << "  add.u64 %addr, %pc, 2;\n"
       << "  shr.u64 %t1, %addr, 12; and.b64 %t2, %t1, 1099511627775; or.b64 %t2, %t2, %tlb_hi;\n"
       << "  and.b64 %t3, %t1, " << SW_TLB_MASK << "; shl.b64 %t3, %t3, 3; add.u64 %t3, %tlb, %t3;\n"
       << "  ld.global.u64 %t4, [%t3 + " << offsetof(CpuTlb, itag) << "];\n"
       << "  setp.eq.u64 %p0, %t4, %t2; @%p0 bra L_xpg_hit;\n"
       << "  mov.u32 %w_acc, 3; bra L_sv39_walk;\n"
       << "L_xpg_hit:\n"
       << "  ld.global.u64 %t4, [%t3 + " << offsetof(CpuTlb, ipa) << "];\n"
       << "L_xpg_got:\n"
       << "  add.u64 %t0, %ram, %t4;\n"
       << "  ld.global.u16 %w2, [%t0];\n"
       << "  shl.b32 %w2, %w2, 16; or.b32 %w7, %rs2, %w2;\n"
       << "  mov.u32 %ilen, 4; bra L_dec32;\n"
       << "L_rvc_exp:\n"
       << "  mov.u32 %ilen, 2; mov.u32 %w7, 0;\n"
       << "  bfe.u32 %w2, %w0, 13, 3;\n"
       << "  setp.eq.u32 %p0, %w1, 1; @%p0 bra L_rvc_q1;\n"
       << "  setp.eq.u32 %p0, %w1, 2; @%p0 bra L_rvc_q2;\n"
       // Quadrant 0
       << "  bfe.u32 %w3, %w0, 2, 3; add.u32 %w3, %w3, 8;\n"
       << "  bfe.u32 %w4, %w0, 7, 3; add.u32 %w4, %w4, 8;\n"
       << "  setp.ne.u32 %p0, %w2, 0; @%p0 bra L_q0_n0;\n"
       << "  bfe.u32 %w5, %w0, 6, 1; shl.b32 %w5, %w5, 2;\n"
       << "  bfe.u32 %w6, %w0, 5, 1; shl.b32 %w6, %w6, 3; or.b32 %w5, %w5, %w6;\n"
       << "  bfe.u32 %w6, %w0, 11, 2; shl.b32 %w6, %w6, 4; or.b32 %w5, %w5, %w6;\n"
       << "  bfe.u32 %w6, %w0, 7, 4; shl.b32 %w6, %w6, 6; or.b32 %w5, %w5, %w6;\n"
       << "  setp.eq.u32 %p0, %w5, 0; @%p0 bra L_dec32;\n"
       << "  shl.b32 %w5, %w5, 20; shl.b32 %w3, %w3, 7; or.b32 %w7, %w5, %w3; or.b32 %w7, %w7, 65555; bra L_dec32;\n"
       << "L_q0_n0:\n"
       << "  setp.eq.u32 %p0, %w2, 4; @%p0 bra L_dec32;\n"
       << "  setp.eq.u32 %p0, %w2, 2; setp.eq.or.u32 %p0, %w2, 6, %p0; @%p0 bra L_q0_w;\n"
       << "  bfe.u32 %w5, %w0, 10, 3; shl.b32 %w5, %w5, 3;\n"
       << "  bfe.u32 %w6, %w0, 5, 2; shl.b32 %w6, %w6, 6; or.b32 %w5, %w5, %w6;\n"
       << "  setp.ge.u32 %p0, %w2, 5; @%p0 bra L_q0_st64;\n"
       << "  setp.eq.u32 %p1, %w2, 1; selp.u32 %w6, 7, 3, %p1;\n"
       << "  shl.b32 %w5, %w5, 20; shl.b32 %w4, %w4, 15; shl.b32 %w3, %w3, 7; or.b32 %w7, %w5, %w4; or.b32 %w7, %w7, %w3; or.b32 %w7, %w7, %w6; or.b32 %w7, %w7, 12288; bra L_dec32;\n"
       << "L_q0_st64:\n"
       << "  setp.eq.u32 %p1, %w2, 5; selp.u32 %w6, 39, 35, %p1;\n"
       << "  bfe.u32 %w1, %w5, 5, 7; shl.b32 %w1, %w1, 25; and.b32 %w5, %w5, 31; shl.b32 %w5, %w5, 7;\n"
       << "  shl.b32 %w3, %w3, 20; shl.b32 %w4, %w4, 15; or.b32 %w7, %w1, %w3; or.b32 %w7, %w7, %w4; or.b32 %w7, %w7, %w5; or.b32 %w7, %w7, %w6; or.b32 %w7, %w7, 12288; bra L_dec32;\n"
       << "L_q0_w:\n"
       << "  bfe.u32 %w5, %w0, 6, 1; shl.b32 %w5, %w5, 2;\n"
       << "  bfe.u32 %w6, %w0, 10, 3; shl.b32 %w6, %w6, 3; or.b32 %w5, %w5, %w6;\n"
       << "  bfe.u32 %w6, %w0, 5, 1; shl.b32 %w6, %w6, 6; or.b32 %w5, %w5, %w6;\n"
       << "  setp.eq.u32 %p0, %w2, 6; @%p0 bra L_q0_sw;\n"
       << "  shl.b32 %w5, %w5, 20; shl.b32 %w4, %w4, 15; shl.b32 %w3, %w3, 7; or.b32 %w7, %w5, %w4; or.b32 %w7, %w7, %w3; or.b32 %w7, %w7, 8195; bra L_dec32;\n"
       << "L_q0_sw:\n"
       << "  bfe.u32 %w1, %w5, 5, 7; shl.b32 %w1, %w1, 25; and.b32 %w5, %w5, 31; shl.b32 %w5, %w5, 7;\n"
       << "  shl.b32 %w3, %w3, 20; shl.b32 %w4, %w4, 15; or.b32 %w7, %w1, %w3; or.b32 %w7, %w7, %w4; or.b32 %w7, %w7, %w5; or.b32 %w7, %w7, 8227; bra L_dec32;\n"
       // Quadrant 1
       << "L_rvc_q1:\n"
       << "  bfe.u32 %w3, %w0, 7, 5;\n"
       << "  bfe.u32 %w4, %w0, 12, 1; shl.b32 %w4, %w4, 5; bfe.u32 %w5, %w0, 2, 5; or.b32 %w4, %w4, %w5;\n"
       << "  shl.b32 %w4, %w4, 26; shr.s32 %w4, %w4, 26;\n"
       << "  setp.ne.u32 %p0, %w2, 0; @%p0 bra L_q1_n0;\n"
       << "  and.b32 %w4, %w4, 4095; shl.b32 %w4, %w4, 20; shl.b32 %w5, %w3, 15; shl.b32 %w3, %w3, 7; or.b32 %w7, %w4, %w5; or.b32 %w7, %w7, %w3; or.b32 %w7, %w7, 19; bra L_dec32;\n"
       << "L_q1_n0:\n"
       << "  setp.ne.u32 %p0, %w2, 1; @%p0 bra L_q1_n1;\n"
       << "  setp.eq.u32 %p0, %w3, 0; @%p0 bra L_dec32;\n"
       << "  and.b32 %w4, %w4, 4095; shl.b32 %w4, %w4, 20; shl.b32 %w5, %w3, 15; shl.b32 %w3, %w3, 7; or.b32 %w7, %w4, %w5; or.b32 %w7, %w7, %w3; or.b32 %w7, %w7, 27; bra L_dec32;\n"
       << "L_q1_n1:\n"
       << "  setp.ne.u32 %p0, %w2, 2; @%p0 bra L_q1_n2;\n"
       << "  and.b32 %w4, %w4, 4095; shl.b32 %w4, %w4, 20; shl.b32 %w3, %w3, 7; or.b32 %w7, %w4, %w3; or.b32 %w7, %w7, 19; bra L_dec32;\n"
       << "L_q1_n2:\n"
       << "  setp.ne.u32 %p0, %w2, 3; @%p0 bra L_q1_n3;\n"
       << "  setp.eq.u32 %p0, %w3, 2; @%p0 bra L_q1_sp;\n"
       << "  setp.eq.u32 %p0, %w4, 0; @%p0 bra L_dec32;\n"
       << "  shl.b32 %w4, %w4, 12; shl.b32 %w3, %w3, 7; or.b32 %w7, %w4, %w3; or.b32 %w7, %w7, 55; bra L_dec32;\n"
       << "L_q1_sp:\n"
       << "  bfe.u32 %w5, %w0, 6, 1; shl.b32 %w5, %w5, 4;\n"
       << "  bfe.u32 %w6, %w0, 2, 1; shl.b32 %w6, %w6, 5; or.b32 %w5, %w5, %w6;\n"
       << "  bfe.u32 %w6, %w0, 5, 1; shl.b32 %w6, %w6, 6; or.b32 %w5, %w5, %w6;\n"
       << "  bfe.u32 %w6, %w0, 3, 2; shl.b32 %w6, %w6, 7; or.b32 %w5, %w5, %w6;\n"
       << "  bfe.u32 %w6, %w0, 12, 1; shl.b32 %w6, %w6, 9; or.b32 %w5, %w5, %w6;\n"
       << "  setp.eq.u32 %p0, %w5, 0; @%p0 bra L_dec32;\n"
       << "  shl.b32 %w5, %w5, 22; shr.s32 %w5, %w5, 22; and.b32 %w5, %w5, 4095; shl.b32 %w5, %w5, 20; or.b32 %w7, %w5, 65811; bra L_dec32;\n"
       << "L_q1_n3:\n"
       << "  setp.ne.u32 %p0, %w2, 4; @%p0 bra L_q1_n4;\n"
       << "  bfe.u32 %w5, %w0, 10, 2;\n"
       << "  bfe.u32 %w3, %w0, 7, 3; add.u32 %w3, %w3, 8;\n"
       << "  bfe.u32 %w6, %w0, 2, 3; add.u32 %w6, %w6, 8;\n"
       << "  setp.eq.u32 %p0, %w5, 3; @%p0 bra L_q1_alu;\n"
       << "  setp.eq.u32 %p0, %w5, 2; @%p0 bra L_q1_andi;\n"
       << "  and.b32 %w1, %w4, 63; setp.eq.u32 %p0, %w5, 1; @%p0 or.b32 %w1, %w1, 1024;\n"
       << "  shl.b32 %w1, %w1, 20; shl.b32 %w6, %w3, 15; shl.b32 %w3, %w3, 7; or.b32 %w7, %w1, %w6; or.b32 %w7, %w7, %w3; or.b32 %w7, %w7, 20499; bra L_dec32;\n"
       << "L_q1_andi:\n"
       << "  and.b32 %w4, %w4, 4095; shl.b32 %w4, %w4, 20; shl.b32 %w6, %w3, 15; shl.b32 %w3, %w3, 7; or.b32 %w7, %w4, %w6; or.b32 %w7, %w7, %w3; or.b32 %w7, %w7, 28691; bra L_dec32;\n"
       << "L_q1_alu:\n"
       << "  bfe.u32 %w1, %w0, 12, 1; bfe.u32 %w2, %w0, 5, 2;\n"
       << "  setp.ne.u32 %p0, %w1, 0; @%p0 bra L_q1_aluw;\n"
       << "  mov.u32 %w4, 0; mov.u32 %w5, 0;\n"
       << "  setp.eq.u32 %p0, %w2, 0; @%p0 mov.u32 %w4, 32;\n"
       << "  setp.eq.u32 %p0, %w2, 1; @%p0 mov.u32 %w5, 4;\n"
       << "  setp.eq.u32 %p0, %w2, 2; @%p0 mov.u32 %w5, 6;\n"
       << "  setp.eq.u32 %p0, %w2, 3; @%p0 mov.u32 %w5, 7;\n"
       << "  shl.b32 %w4, %w4, 25; shl.b32 %w6, %w6, 20; shl.b32 %w1, %w3, 15; shl.b32 %w5, %w5, 12; shl.b32 %w3, %w3, 7;\n"
       << "  or.b32 %w7, %w4, %w6; or.b32 %w7, %w7, %w1; or.b32 %w7, %w7, %w5; or.b32 %w7, %w7, %w3; or.b32 %w7, %w7, 51; bra L_dec32;\n"
       << "L_q1_aluw:\n"
       << "  setp.gt.u32 %p0, %w2, 1; @%p0 bra L_dec32;\n"
       << "  setp.eq.u32 %p0, %w2, 0; selp.u32 %w4, 1073741824, 0, %p0;\n"
       << "  shl.b32 %w6, %w6, 20; shl.b32 %w1, %w3, 15; shl.b32 %w3, %w3, 7;\n"
       << "  or.b32 %w7, %w4, %w6; or.b32 %w7, %w7, %w1; or.b32 %w7, %w7, %w3; or.b32 %w7, %w7, 59; bra L_dec32;\n"
       << "L_q1_n4:\n"
       << "  setp.ne.u32 %p0, %w2, 5; @%p0 bra L_q1_br;\n"
       << "  bfe.u32 %w5, %w0, 3, 3; shl.b32 %w5, %w5, 1;\n"
       << "  bfe.u32 %w6, %w0, 11, 1; shl.b32 %w6, %w6, 4; or.b32 %w5, %w5, %w6;\n"
       << "  bfe.u32 %w6, %w0, 2, 1; shl.b32 %w6, %w6, 5; or.b32 %w5, %w5, %w6;\n"
       << "  bfe.u32 %w6, %w0, 7, 1; shl.b32 %w6, %w6, 6; or.b32 %w5, %w5, %w6;\n"
       << "  bfe.u32 %w6, %w0, 6, 1; shl.b32 %w6, %w6, 7; or.b32 %w5, %w5, %w6;\n"
       << "  bfe.u32 %w6, %w0, 9, 2; shl.b32 %w6, %w6, 8; or.b32 %w5, %w5, %w6;\n"
       << "  bfe.u32 %w6, %w0, 8, 1; shl.b32 %w6, %w6, 10; or.b32 %w5, %w5, %w6;\n"
       << "  bfe.u32 %w6, %w0, 12, 1; shl.b32 %w6, %w6, 11; or.b32 %w5, %w5, %w6;\n"
       << "  shl.b32 %w5, %w5, 20; shr.s32 %w5, %w5, 20;\n"
       << "  bfe.u32 %w1, %w5, 20, 1; shl.b32 %w1, %w1, 31;\n"
       << "  bfe.u32 %w2, %w5, 1, 10; shl.b32 %w2, %w2, 21; or.b32 %w1, %w1, %w2;\n"
       << "  bfe.u32 %w2, %w5, 11, 1; shl.b32 %w2, %w2, 20; or.b32 %w1, %w1, %w2;\n"
       << "  bfe.u32 %w2, %w5, 12, 8; shl.b32 %w2, %w2, 12; or.b32 %w1, %w1, %w2;\n"
       << "  or.b32 %w7, %w1, 111; bra L_dec32;\n"
       << "L_q1_br:\n"
       << "  bfe.u32 %w3, %w0, 7, 3; add.u32 %w3, %w3, 8;\n"
       << "  bfe.u32 %w5, %w0, 3, 2; shl.b32 %w5, %w5, 1;\n"
       << "  bfe.u32 %w6, %w0, 10, 2; shl.b32 %w6, %w6, 3; or.b32 %w5, %w5, %w6;\n"
       << "  bfe.u32 %w6, %w0, 2, 1; shl.b32 %w6, %w6, 5; or.b32 %w5, %w5, %w6;\n"
       << "  bfe.u32 %w6, %w0, 5, 2; shl.b32 %w6, %w6, 6; or.b32 %w5, %w5, %w6;\n"
       << "  bfe.u32 %w6, %w0, 12, 1; shl.b32 %w6, %w6, 8; or.b32 %w5, %w5, %w6;\n"
       << "  shl.b32 %w5, %w5, 23; shr.s32 %w5, %w5, 23;\n"
       << "  bfe.u32 %w1, %w5, 12, 1; shl.b32 %w1, %w1, 31;\n"
       << "  bfe.u32 %w4, %w5, 5, 6;  shl.b32 %w4, %w4, 25; or.b32 %w1, %w1, %w4;\n"
       << "  bfe.u32 %w4, %w5, 1, 4;  shl.b32 %w4, %w4, 8;  or.b32 %w1, %w1, %w4;\n"
       << "  bfe.u32 %w4, %w5, 11, 1; shl.b32 %w4, %w4, 7;  or.b32 %w1, %w1, %w4;\n"
       << "  shl.b32 %w3, %w3, 15; or.b32 %w7, %w1, %w3;\n"
       << "  setp.eq.u32 %p0, %w2, 7; @%p0 or.b32 %w7, %w7, 4096;\n"
       << "  or.b32 %w7, %w7, 99; bra L_dec32;\n"
       // Quadrant 2
       << "L_rvc_q2:\n"
       << "  bfe.u32 %w3, %w0, 7, 5; bfe.u32 %w4, %w0, 2, 5;\n"
       << "  setp.ne.u32 %p0, %w2, 0; @%p0 bra L_q2_n0;\n"
       << "  bfe.u32 %w5, %w0, 12, 1; shl.b32 %w5, %w5, 5; or.b32 %w5, %w5, %w4;\n"
       << "  shl.b32 %w5, %w5, 20; shl.b32 %w6, %w3, 15; shl.b32 %w3, %w3, 7; or.b32 %w7, %w5, %w6; or.b32 %w7, %w7, %w3; or.b32 %w7, %w7, 4115; bra L_dec32;\n"
       << "L_q2_n0:\n"
       << "  setp.ge.u32 %p0, %w2, 4; @%p0 bra L_q2_ge4;\n"
       << "  setp.eq.u32 %p0, %w2, 2; @%p0 bra L_q2_lwsp;\n"
       << "  setp.eq.u32 %p0, %w2, 3; setp.eq.and.u32 %p0, %w3, 0, %p0; @%p0 bra L_dec32;\n"
       << "  bfe.u32 %w5, %w0, 5, 2; shl.b32 %w5, %w5, 3;\n"
       << "  bfe.u32 %w6, %w0, 12, 1; shl.b32 %w6, %w6, 5; or.b32 %w5, %w5, %w6;\n"
       << "  bfe.u32 %w6, %w0, 2, 3; shl.b32 %w6, %w6, 6; or.b32 %w5, %w5, %w6;\n"
       << "  setp.eq.u32 %p1, %w2, 1; selp.u32 %w6, 77831, 77827, %p1;\n"
       << "  shl.b32 %w5, %w5, 20; shl.b32 %w3, %w3, 7; or.b32 %w7, %w5, %w3; or.b32 %w7, %w7, %w6; bra L_dec32;\n"
       << "L_q2_lwsp:\n"
       << "  setp.eq.u32 %p0, %w3, 0; @%p0 bra L_dec32;\n"
       << "  bfe.u32 %w5, %w0, 4, 3; shl.b32 %w5, %w5, 2;\n"
       << "  bfe.u32 %w6, %w0, 12, 1; shl.b32 %w6, %w6, 5; or.b32 %w5, %w5, %w6;\n"
       << "  bfe.u32 %w6, %w0, 2, 2; shl.b32 %w6, %w6, 6; or.b32 %w5, %w5, %w6;\n"
       << "  shl.b32 %w5, %w5, 20; shl.b32 %w3, %w3, 7; or.b32 %w7, %w5, %w3; or.b32 %w7, %w7, 73731; bra L_dec32;\n"
       << "L_q2_ge4:\n"
       << "  setp.ne.u32 %p0, %w2, 4; @%p0 bra L_q2_spst;\n"
       << "  bfe.u32 %w5, %w0, 12, 1; setp.ne.u32 %p0, %w5, 0; @%p0 bra L_q2_f4_1;\n"
       << "  setp.ne.u32 %p0, %w4, 0; @%p0 bra L_q2_mv;\n"
       << "  setp.eq.u32 %p0, %w3, 0; @%p0 bra L_dec32;\n"
       << "  shl.b32 %w3, %w3, 15; or.b32 %w7, %w3, 103; bra L_dec32;\n"
       << "L_q2_mv:\n"
       << "  shl.b32 %w4, %w4, 20; shl.b32 %w3, %w3, 7; or.b32 %w7, %w4, %w3; or.b32 %w7, %w7, 51; bra L_dec32;\n"
       << "L_q2_f4_1:\n"
       << "  setp.ne.u32 %p0, %w4, 0; @%p0 bra L_q2_add;\n"
       << "  setp.eq.u32 %p0, %w3, 0; @%p0 mov.u32 %w7, 1048691; @%p0 bra L_dec32;\n"
       << "  shl.b32 %w3, %w3, 15; or.b32 %w7, %w3, 231; bra L_dec32;\n"
       << "L_q2_add:\n"
       << "  shl.b32 %w4, %w4, 20; shl.b32 %w5, %w3, 15; shl.b32 %w3, %w3, 7; or.b32 %w7, %w4, %w5; or.b32 %w7, %w7, %w3; or.b32 %w7, %w7, 51; bra L_dec32;\n"
       << "L_q2_spst:\n"
       << "  setp.eq.u32 %p0, %w2, 6; @%p0 bra L_q2_swsp;\n"
       << "  bfe.u32 %w5, %w0, 10, 3; shl.b32 %w5, %w5, 3; bfe.u32 %w6, %w0, 7, 3; shl.b32 %w6, %w6, 6; or.b32 %w5, %w5, %w6;\n"
       << "  setp.eq.u32 %p1, %w2, 5; selp.u32 %w6, 77863, 77859, %p1;\n"
       << "  bfe.u32 %w1, %w5, 5, 7; shl.b32 %w1, %w1, 25; and.b32 %w5, %w5, 31; shl.b32 %w5, %w5, 7;\n"
       << "  shl.b32 %w4, %w4, 20; or.b32 %w7, %w1, %w4; or.b32 %w7, %w7, %w5; or.b32 %w7, %w7, %w6; bra L_dec32;\n"
       << "L_q2_swsp:\n"
       << "  bfe.u32 %w5, %w0, 9, 4; shl.b32 %w5, %w5, 2; bfe.u32 %w6, %w0, 7, 2; shl.b32 %w6, %w6, 6; or.b32 %w5, %w5, %w6;\n"
       << "  bfe.u32 %w1, %w5, 5, 7; shl.b32 %w1, %w1, 25; and.b32 %w5, %w5, 31; shl.b32 %w5, %w5, 7;\n"
       << "  shl.b32 %w4, %w4, 20; or.b32 %w7, %w1, %w4; or.b32 %w7, %w7, %w5; or.b32 %w7, %w7, 73763;\n"

       // 32-bit RV64GC Decoder
       << "L_dec32:\n"
       << "  mov.u32 %uid, 0; mov.u32 %uw2, 0; mov.u32 %uw3, %w7; mov.u32 %w3, 0; mov.u32 %has1, 0; mov.u32 %has2, 0;\n"
       << "  bfe.u32 %rd,  %w7, 7, 5;\n"
       << "  bfe.u32 %rs1, %w7, 15, 5;\n"
       << "  bfe.u32 %rs2, %w7, 20, 5;\n"
       << "  setp.eq.u32 %p0, %w7, 0; @%p0 bra L_dec_store;\n"
       << "  and.b32 %w0, %w7, 127; bfe.u32 %w1, %w7, 12, 3; bfe.u32 %w2, %w7, 25, 7;\n"
       << "  setp.ne.u32 %p0, %w0, 19; @%p0 bra L_d_n13;\n"
       << "  setp.ne.u32 %p1, %rs1, 0; selp.u32 %has1, 1, 0, %p1;\n"
       << "  shr.s32 %uw2, %w7, 20;\n"
       << "  setp.eq.u32 %p0, %w1, 0; @%p0 mov.u32 %uid, " << (uint32_t)MK_FU_ADDI  << "; @%p0 bra L_dec_store;\n"
       << "  setp.eq.u32 %p0, %w1, 2; @%p0 mov.u32 %uid, " << (uint32_t)MK_FU_SLTI  << "; @%p0 bra L_dec_store;\n"
       << "  setp.eq.u32 %p0, %w1, 3; @%p0 mov.u32 %uid, " << (uint32_t)MK_FU_SLTIU << "; @%p0 bra L_dec_store;\n"
       << "  setp.eq.u32 %p0, %w1, 4; @%p0 mov.u32 %uid, " << (uint32_t)MK_FU_XORI  << "; @%p0 bra L_dec_store;\n"
       << "  setp.eq.u32 %p0, %w1, 6; @%p0 mov.u32 %uid, " << (uint32_t)MK_FU_ORI   << "; @%p0 bra L_dec_store;\n"
       << "  setp.eq.u32 %p0, %w1, 7; @%p0 mov.u32 %uid, " << (uint32_t)MK_FU_ANDI  << "; @%p0 bra L_dec_store;\n"
       << "  shr.u32 %w4, %w7, 26; bfe.u32 %uw2, %w7, 20, 6;\n"
       << "  setp.eq.u32 %p0, %w1, 1; setp.eq.and.u32 %p0, %w4, 0, %p0; @%p0 mov.u32 %uid, " << (uint32_t)MK_FU_SLLI << "; @%p0 bra L_dec_store;\n"
       << "  setp.eq.u32 %p0, %w1, 5; setp.eq.and.u32 %p0, %w4, 0, %p0; @%p0 mov.u32 %uid, " << (uint32_t)MK_FU_SRLI << "; @%p0 bra L_dec_store;\n"
       << "  setp.eq.u32 %p0, %w1, 5; setp.eq.and.u32 %p0, %w4, 16, %p0; @%p0 mov.u32 %uid, " << (uint32_t)MK_FU_SRAI << "; bra L_dec_store;\n"
       << "L_d_n13:\n"
       << "  setp.ne.u32 %p0, %w0, 51; @%p0 bra L_d_n33;\n"
       << "  setp.ne.u32 %p1, %rs1, 0; selp.u32 %has1, 1, 0, %p1;\n"
       << "  setp.ne.u32 %p1, %rs2, 0; selp.u32 %has2, 1, 0, %p1;\n"
       << "  setp.eq.u32 %p0, %w2, 0; @%p0 add.u32 %uid, %w1, " << (uint32_t)MK_FU_ADD << "; @%p0 bra L_dec_store;\n"
       << "  setp.eq.u32 %p0, %w2, 1; @%p0 add.u32 %uid, %w1, " << (uint32_t)MK_FU_MUL << "; @%p0 bra L_dec_store;\n"
       << "  setp.ne.u32 %p0, %w2, 32; @%p0 bra L_dec_store;\n"
       << "  setp.eq.u32 %p0, %w1, 0; @%p0 mov.u32 %uid, " << (uint32_t)MK_FU_SUB << ";\n"
       << "  setp.eq.u32 %p0, %w1, 5; @%p0 mov.u32 %uid, " << (uint32_t)MK_FU_SRA << "; bra L_dec_store;\n"
       << "L_d_n33:\n"
       << "  setp.ne.u32 %p0, %w0, 3; @%p0 bra L_d_n03;\n"
       << "  setp.gt.u32 %p0, %w1, 6; @%p0 bra L_dec_store;\n"
       << "  add.u32 %uid, %w1, " << (uint32_t)MK_FU_LB << "; shr.s32 %uw2, %w7, 20;\n"
       << "  setp.ne.u32 %p1, %rs1, 0; selp.u32 %has1, 1, 0, %p1; bra L_dec_store;\n"
       << "L_d_n03:\n"
       << "  setp.ne.u32 %p0, %w0, 35; @%p0 bra L_d_n23;\n"
       << "  setp.gt.u32 %p0, %w1, 3; @%p0 bra L_dec_store;\n"
       << "  add.u32 %uid, %w1, " << (uint32_t)MK_FU_SB << "; mov.u32 %rd, 0;\n"
       << "  and.b32 %w4, %w7, 4261412864; shr.s32 %w4, %w4, 20; bfe.u32 %w5, %w7, 7, 5; or.b32 %uw2, %w4, %w5;\n"
       << "  setp.ne.u32 %p1, %rs1, 0; selp.u32 %has1, 1, 0, %p1;\n"
       << "  setp.ne.u32 %p1, %rs2, 0; selp.u32 %has2, 1, 0, %p1; bra L_dec_store;\n"
       << "L_d_n23:\n"
       << "  setp.ne.u32 %p0, %w0, 99; @%p0 bra L_d_n63;\n"
       << "  setp.eq.u32 %p0, %w1, 2; setp.eq.or.u32 %p0, %w1, 3, %p0; @%p0 bra L_dec_store;\n"
       << "  setp.eq.u32 %p0, %w1, 0; @%p0 mov.u32 %uid, " << (uint32_t)MK_FU_BEQ << ";\n"
       << "  setp.eq.u32 %p0, %w1, 1; @%p0 mov.u32 %uid, " << (uint32_t)MK_FU_BNE << ";\n"
       << "  setp.eq.u32 %p0, %w1, 4; @%p0 mov.u32 %uid, " << (uint32_t)MK_FU_BLT << ";\n"
       << "  setp.eq.u32 %p0, %w1, 5; @%p0 mov.u32 %uid, " << (uint32_t)MK_FU_BGE << ";\n"
       << "  setp.eq.u32 %p0, %w1, 6; @%p0 mov.u32 %uid, " << (uint32_t)MK_FU_BLTU << ";\n"
       << "  setp.eq.u32 %p0, %w1, 7; @%p0 mov.u32 %uid, " << (uint32_t)MK_FU_BGEU << ";\n"
       << "  bfe.u32 %w4, %w7, 31, 1; shl.b32 %w4, %w4, 12;\n"
       << "  bfe.u32 %w5, %w7, 7, 1;  shl.b32 %w5, %w5, 11; or.b32 %w4, %w4, %w5;\n"
       << "  bfe.u32 %w5, %w7, 25, 6; shl.b32 %w5, %w5, 5;  or.b32 %w4, %w4, %w5;\n"
       << "  bfe.u32 %w5, %w7, 8, 4;  shl.b32 %w5, %w5, 1;  or.b32 %w4, %w4, %w5;\n"
       << "  shl.b32 %w4, %w4, 19; shr.s32 %uw2, %w4, 19; mov.u32 %rd, 0; mov.u32 %w3, 1;\n"
       << "  setp.ne.u32 %p1, %rs1, 0; selp.u32 %has1, 1, 0, %p1;\n"
       << "  setp.ne.u32 %p1, %rs2, 0; selp.u32 %has2, 1, 0, %p1; bra L_dec_store;\n"
       << "L_d_n63:\n"
       << "  setp.ne.u32 %p0, %w0, 27; @%p0 bra L_d_n1b;\n"
       << "  setp.ne.u32 %p1, %rs1, 0; selp.u32 %has1, 1, 0, %p1;\n"
       << "  setp.eq.u32 %p0, %w1, 0; @%p0 mov.u32 %uid, " << (uint32_t)MK_FU_ADDIW << "; @%p0 shr.s32 %uw2, %w7, 20; @%p0 bra L_dec_store;\n"
       << "  mov.u32 %uw2, %rs2;\n"
       << "  setp.eq.u32 %p0, %w1, 1; setp.eq.and.u32 %p0, %w2, 0, %p0; @%p0 mov.u32 %uid, " << (uint32_t)MK_FU_SLLIW << "; @%p0 bra L_dec_store;\n"
       << "  setp.eq.u32 %p0, %w1, 5; setp.eq.and.u32 %p0, %w2, 0, %p0; @%p0 mov.u32 %uid, " << (uint32_t)MK_FU_SRLIW << "; @%p0 bra L_dec_store;\n"
       << "  setp.eq.u32 %p0, %w1, 5; setp.eq.and.u32 %p0, %w2, 32, %p0; @%p0 mov.u32 %uid, " << (uint32_t)MK_FU_SRAIW << "; bra L_dec_store;\n"
       << "L_d_n1b:\n"
       << "  setp.ne.u32 %p0, %w0, 59; @%p0 bra L_d_n3b;\n"
       << "  setp.ne.u32 %p1, %rs1, 0; selp.u32 %has1, 1, 0, %p1;\n"
       << "  setp.ne.u32 %p1, %rs2, 0; selp.u32 %has2, 1, 0, %p1;\n"
       << "  setp.ne.u32 %p0, %w2, 0; @%p0 bra L_d3b_n0;\n"
       << "  setp.eq.u32 %p0, %w1, 0; @%p0 mov.u32 %uid, " << (uint32_t)MK_FU_ADDW << ";\n"
       << "  setp.eq.u32 %p0, %w1, 1; @%p0 mov.u32 %uid, " << (uint32_t)MK_FU_SLLW << ";\n"
       << "  setp.eq.u32 %p0, %w1, 5; @%p0 mov.u32 %uid, " << (uint32_t)MK_FU_SRLW << "; bra L_dec_store;\n"
       << "L_d3b_n0:\n"
       << "  setp.ne.u32 %p0, %w2, 32; @%p0 bra L_d3b_m;\n"
       << "  setp.eq.u32 %p0, %w1, 0; @%p0 mov.u32 %uid, " << (uint32_t)MK_FU_SUBW << ";\n"
       << "  setp.eq.u32 %p0, %w1, 5; @%p0 mov.u32 %uid, " << (uint32_t)MK_FU_SRAW << "; bra L_dec_store;\n"
       << "L_d3b_m:\n"
       << "  setp.ne.u32 %p0, %w2, 1; @%p0 bra L_dec_store;\n"
       << "  setp.eq.u32 %p0, %w1, 0; @%p0 mov.u32 %uid, " << (uint32_t)MK_FU_MULW  << ";\n"
       << "  setp.eq.u32 %p0, %w1, 4; @%p0 mov.u32 %uid, " << (uint32_t)MK_FU_DIVW  << ";\n"
       << "  setp.eq.u32 %p0, %w1, 5; @%p0 mov.u32 %uid, " << (uint32_t)MK_FU_DIVUW << ";\n"
       << "  setp.eq.u32 %p0, %w1, 6; @%p0 mov.u32 %uid, " << (uint32_t)MK_FU_REMW  << ";\n"
       << "  setp.eq.u32 %p0, %w1, 7; @%p0 mov.u32 %uid, " << (uint32_t)MK_FU_REMUW << "; bra L_dec_store;\n"
       << "L_d_n3b:\n"
       << "  setp.eq.u32 %p0, %w0, 55; @%p0 mov.u32 %uid, " << (uint32_t)MK_FU_LUI   << "; @%p0 and.b32 %uw2, %w7, 4294963200; @%p0 bra L_dec_store;\n"
       << "  setp.eq.u32 %p0, %w0, 23; @%p0 mov.u32 %uid, " << (uint32_t)MK_FU_AUIPC << "; @%p0 and.b32 %uw2, %w7, 4294963200; @%p0 bra L_dec_store;\n"
       << "  setp.ne.u32 %p0, %w0, 111; @%p0 bra L_d_n6f;\n"
       << "  mov.u32 %uid, " << (uint32_t)MK_FU_JAL << "; mov.u32 %w3, 1;\n"
       << "  bfe.u32 %w4, %w7, 31, 1; shl.b32 %w4, %w4, 20;\n"
       << "  bfe.u32 %w5, %w7, 12, 8; shl.b32 %w5, %w5, 12; or.b32 %w4, %w4, %w5;\n"
       << "  bfe.u32 %w5, %w7, 20, 1; shl.b32 %w5, %w5, 11; or.b32 %w4, %w4, %w5;\n"
       << "  bfe.u32 %w5, %w7, 21, 10; shl.b32 %w5, %w5, 1; or.b32 %w4, %w4, %w5;\n"
       << "  shl.b32 %w4, %w4, 11; shr.s32 %uw2, %w4, 11; bra L_dec_store;\n"
       << "L_d_n6f:\n"
       << "  setp.ne.u32 %p0, %w0, 103; @%p0 bra L_d_n67;\n"
       << "  setp.ne.u32 %p0, %w1, 0; @%p0 bra L_dec_store;\n"
       << "  mov.u32 %uid, " << (uint32_t)MK_FU_JALR << "; mov.u32 %w3, 1; shr.s32 %uw2, %w7, 20;\n"
       << "  setp.ne.u32 %p1, %rs1, 0; selp.u32 %has1, 1, 0, %p1; bra L_dec_store;\n"
       << "L_d_n67:\n"
       << "  setp.ne.u32 %p0, %w0, 7; @%p0 bra L_d_n07;\n"
       << "  setp.eq.u32 %p0, %w1, 2; @%p0 mov.u32 %uid, " << (uint32_t)MK_FU_FLW << ";\n"
       << "  setp.eq.u32 %p0, %w1, 3; @%p0 mov.u32 %uid, " << (uint32_t)MK_FU_FLD << ";\n"
       << "  shr.s32 %uw2, %w7, 20; setp.ne.u32 %p1, %rs1, 0; selp.u32 %has1, 1, 0, %p1; bra L_dec_store;\n"
       << "L_d_n07:\n"
       << "  setp.ne.u32 %p0, %w0, 39; @%p0 bra L_d_n27;\n"
       << "  setp.eq.u32 %p0, %w1, 2; @%p0 mov.u32 %uid, " << (uint32_t)MK_FU_FSW << ";\n"
       << "  setp.eq.u32 %p0, %w1, 3; @%p0 mov.u32 %uid, " << (uint32_t)MK_FU_FSD << ";\n"
       << "  mov.u32 %rd, 0; and.b32 %w4, %w7, 4261412864; shr.s32 %w4, %w4, 20; bfe.u32 %w5, %w7, 7, 5; or.b32 %uw2, %w4, %w5;\n"
       << "  setp.ne.u32 %p1, %rs1, 0; selp.u32 %has1, 1, 0, %p1; bra L_dec_store;\n"
       << "L_d_n27:\n"
       << "  setp.eq.u32 %p0, %w0, 15; setp.eq.and.u32 %p0, %w1, 0, %p0; @%p0 mov.u32 %uid, " << (uint32_t)MK_FU_FENCE << "; @%p0 mov.u32 %rd, 0; @%p0 bra L_dec_store;\n"
       << "  setp.ne.u32 %p0, %w0, 47; @%p0 bra L_d_n2f;\n"
       << "  setp.ne.u32 %p0, %w1, 2; setp.ne.and.u32 %p0, %w1, 3, %p0; @%p0 bra L_dec_store;\n"
       << "  shr.u32 %w4, %w2, 2;\n"
       << "  setp.ne.u32 %p0, %w4, 2; @%p0 bra L_d_amorw;\n"
       << "  setp.ne.u32 %p0, %rs2, 0; @%p0 bra L_dec_store;\n"
       << "  mov.u32 %uid, " << (uint32_t)MK_FU_AMO_LR << "; setp.eq.u32 %p1, %w1, 2; selp.u32 %uw2, 4, 8, %p1;\n"
       << "  setp.ne.u32 %p1, %rs1, 0; selp.u32 %has1, 1, 0, %p1; bra L_dec_store;\n"
       << "L_d_amorw:\n"
       << "  setp.eq.u32 %p0, %w4, 0; setp.eq.or.u32 %p0, %w4, 1, %p0; setp.eq.or.u32 %p0, %w4, 3, %p0;\n"
       << "  setp.eq.or.u32 %p0, %w4, 4, %p0; setp.eq.or.u32 %p0, %w4, 8, %p0; setp.eq.or.u32 %p0, %w4, 12, %p0;\n"
       << "  setp.eq.or.u32 %p0, %w4, 16, %p0; setp.eq.or.u32 %p0, %w4, 20, %p0; setp.eq.or.u32 %p0, %w4, 24, %p0;\n"
       << "  setp.eq.or.u32 %p0, %w4, 28, %p0; @!%p0 bra L_dec_store;\n"
       << "  mov.u32 %uid, " << (uint32_t)MK_FU_AMO_RW << "; shl.b32 %w5, %w1, 5; or.b32 %uw2, %w4, %w5;\n"
       << "  setp.ne.u32 %p1, %rs1, 0; selp.u32 %has1, 1, 0, %p1;\n"
       << "  setp.ne.u32 %p1, %rs2, 0; selp.u32 %has2, 1, 0, %p1; bra L_dec_store;\n"
       << "L_d_n2f:\n"
       << "  and.b32 %w4, %w0, 115; setp.ne.u32 %p0, %w4, 67; @%p0 bra L_d_n43;\n"
       << "  and.b32 %w5, %w2, 3; setp.gt.u32 %p0, %w5, 1; @%p0 bra L_dec_store;\n"
       << "  mov.u32 %uid, " << (uint32_t)MK_FU_FP_FMA << "; bfe.u32 %uw2, %w0, 2, 2; bra L_dec_store;\n"
       << "L_d_n43:\n"
       << "  setp.ne.u32 %p0, %w0, 83; @%p0 bra L_d_n53;\n"
       << "  mov.u32 %uid, " << (uint32_t)MK_FU_FP_OP << "; mov.u32 %uw2, %w2;\n"
       << "  setp.eq.u32 %p1, %w2, 104; setp.eq.or.u32 %p1, %w2, 105, %p1;\n"
       << "  setp.eq.or.u32 %p1, %w2, 120, %p1; setp.eq.or.u32 %p1, %w2, 121, %p1;\n"
       << "  setp.ne.and.u32 %p1, %rs1, 0, %p1; selp.u32 %has1, 1, 0, %p1; bra L_dec_store;\n"
       << "L_d_n53:\n"
       << "  setp.ne.u32 %p0, %w0, 115; @%p0 bra L_dec_store;\n"
       << "  setp.eq.u32 %p0, %w7, 115;       @%p0 mov.u32 %uid, " << (uint32_t)MK_FU_ECALL << "; @%p0 mov.u32 %rd, 0; @%p0 mov.u32 %w3, 1; @%p0 bra L_dec_store;\n"
       << "  setp.eq.u32 %p0, %w7, 270532723; @%p0 mov.u32 %uid, " << (uint32_t)MK_FU_SRET  << "; @%p0 mov.u32 %rd, 0; @%p0 mov.u32 %w3, 1; @%p0 bra L_dec_store;\n"
       << "  setp.eq.u32 %p0, %w1, 0; setp.eq.or.u32 %p0, %w1, 4, %p0; @%p0 bra L_dec_store;\n"
       << "  bfe.u32 %w4, %w7, 20, 12;\n"
       << "  setp.eq.u32 %p0, %w4, 256;\n"
       << "  setp.eq.or.u32 %p0, %w4, 260, %p0;\n"
       << "  setp.eq.or.u32 %p0, %w4, 261, %p0;\n"
       << "  setp.eq.or.u32 %p0, %w4, 320, %p0;\n"
       << "  setp.eq.or.u32 %p0, %w4, 321, %p0;\n"
       << "  setp.eq.or.u32 %p0, %w4, 322, %p0;\n"
       << "  setp.eq.or.u32 %p0, %w4, 323, %p0;\n"
       << "  setp.eq.or.u32 %p0, %w4, 333, %p0;\n"
       << "  setp.eq.or.u32 %p0, %w4, 3072, %p0;\n"
       << "  setp.eq.or.u32 %p0, %w4, 3073, %p0;\n"
       << "  setp.eq.or.u32 %p0, %w4, 3074, %p0;\n"
       << "  @!%p0 bra L_dec_store;\n"
       << "  mov.u32 %uid, " << (uint32_t)MK_FU_FAST_CSR << "; mov.u32 %uw2, %w4;\n"
       << "  shl.b32 %w5, %rs1, 3; or.b32 %uw3, %w1, %w5;\n"
       << "  setp.lt.u32 %p1, %w1, 5; setp.ne.and.u32 %p1, %rs1, 0, %p1; selp.u32 %has1, 1, 0, %p1;\n"

       // Macro-Op Fusion + Pack & write uop_cache
       << "L_dec_store:\n"
       << "  mov.u32 %w6, 0;\n"
       << "  setp.eq.u32 %p0, %rd, 0; @%p0 bra L_dec_pack;\n"
       << "  and.b64 %t0, %i_roff, 4095; cvt.u64.u32 %t1, %ilen; add.u64 %t0, %t0, %t1;\n"
       << "  setp.gt.u64 %p0, %t0, 4092; @%p0 bra L_dec_pack;\n"
       << "  setp.eq.u32 %p0, %uid, " << (uint32_t)MK_FU_ANDI << "; @%p0 bra L_fuse_andi;\n"
       << "  setp.eq.u32 %p0, %uid, " << (uint32_t)MK_FU_LUI  << "; setp.eq.or.u32 %p0, %uid, " << (uint32_t)MK_FU_AUIPC << ", %p0;\n"
       << "  setp.eq.or.u32 %p0, %uid, " << (uint32_t)MK_FU_SLLI << ", %p0; @!%p0 bra L_dec_pack;\n"
       << "  add.u64 %t2, %ram, %i_roff; add.u64 %t2, %t2, %t1;\n"
       << "  ld.global.u16 %w0, [%t2]; and.b32 %w1, %w0, 3; setp.ne.u32 %p0, %w1, 3; @%p0 bra L_dec_pack;\n"
       << "  ld.global.u16 %w2, [%t2 + 2]; shl.b32 %w2, %w2, 16; or.b32 %w0, %w0, %w2;\n"
       << "  and.b32 %w1, %w0, 127; setp.ne.u32 %p0, %w1, 19; @%p0 bra L_dec_pack;\n"
       << "  bfe.u32 %w1, %w0, 12, 3; setp.ne.u32 %p0, %w1, 0; @%p0 bra L_dec_pack;\n"
       << "  bfe.u32 %w1, %w0, 7, 5; bfe.u32 %w2, %w0, 15, 5;\n"
       << "  setp.ne.u32 %p0, %w1, %rd; setp.ne.or.u32 %p0, %w2, %rd, %p0; @%p0 bra L_dec_pack;\n"
       << "  shr.s32 %w4, %w0, 20;\n"
       << "  setp.ne.u32 %p0, %uid, " << (uint32_t)MK_FU_SLLI << "; @%p0 bra L_fuse_la;\n"
       << "  mov.u32 %uw3, %uw2; mov.u32 %uw2, %w4; mov.u32 %uid, " << (uint32_t)MK_FU_SLLI_ADDI << "; add.u32 %ilen, %ilen, 4; mov.u32 %w6, 1; bra L_dec_pack;\n"
       << "L_fuse_la:\n"
       << "  cvt.s64.s32 %t3, %uw2; cvt.s64.s32 %t4, %w4; add.s64 %t3, %t3, %t4;\n"
       << "  cvt.s64.s32 %t4, %t3; setp.ne.s64 %p0, %t3, %t4; @%p0 bra L_dec_pack;\n"
       << "  cvt.u32.u64 %uw2, %t3; setp.eq.u32 %p1, %uid, " << (uint32_t)MK_FU_LUI << ";\n"
       << "  selp.u32 %uid, " << (uint32_t)MK_FU_LI32 << ", " << (uint32_t)MK_FU_AUIPC_ADDI << ", %p1;\n"
       << "  add.u32 %ilen, %ilen, 4; mov.u32 %w6, 1; bra L_dec_pack;\n"
       << "L_fuse_andi:\n"
       << "  add.u64 %t2, %ram, %i_roff; add.u64 %t2, %t2, %t1;\n"
       << "  ld.global.u16 %w0, [%t2]; and.b32 %w1, %w0, 3; setp.ne.u32 %p0, %w1, 1; @%p0 bra L_dec_pack;\n"
       << "  bfe.u32 %w2, %w0, 13, 3; setp.lt.u32 %p0, %w2, 6; @%p0 bra L_dec_pack;\n"
       << "  bfe.u32 %w1, %w0, 7, 3; add.u32 %w1, %w1, 8; setp.ne.u32 %p0, %w1, %rd; @%p0 bra L_dec_pack;\n"
       << "  bfe.u32 %w5, %w0, 3, 2; shl.b32 %w5, %w5, 1;\n"
       << "  bfe.u32 %w4, %w0, 10, 2; shl.b32 %w4, %w4, 3; or.b32 %w5, %w5, %w4;\n"
       << "  bfe.u32 %w4, %w0, 2, 1; shl.b32 %w4, %w4, 5; or.b32 %w5, %w5, %w4;\n"
       << "  bfe.u32 %w4, %w0, 5, 2; shl.b32 %w4, %w4, 6; or.b32 %w5, %w5, %w4;\n"
       << "  bfe.u32 %w4, %w0, 12, 1; shl.b32 %w4, %w4, 8; or.b32 %w5, %w5, %w4;\n"
       << "  shl.b32 %w5, %w5, 23; shr.s32 %w5, %w5, 23;\n"
       << "  mov.u32 %uw3, %uw2; add.u32 %uw2, %w5, %ilen; add.u32 %ilen, %ilen, 2;\n"
       << "  setp.eq.u32 %p1, %w2, 6; selp.u32 %uid, " << (uint32_t)MK_FU_ANDI_BEQZ << ", " << (uint32_t)MK_FU_ANDI_BNEZ << ", %p1;\n"
       << "  mov.u32 %w3, 1; mov.u32 %w6, 1;\n"
       << "L_dec_pack:\n"
       << "  mov.u32 %uw0, %exp_tag;\n"
       << "  shl.b32 %w4, %rd, 8;    or.b32 %uw1, %uid, %w4;\n"
       << "  shl.b32 %w4, %rs1, 13;  or.b32 %uw1, %uw1, %w4;\n"
       << "  shl.b32 %w4, %rs2, 18;  or.b32 %uw1, %uw1, %w4;\n"
       << "  shl.b32 %w4, %ilen, 23; or.b32 %uw1, %uw1, %w4;\n"
       << "  shl.b32 %w4, %w3, 27;   or.b32 %uw1, %uw1, %w4;\n"
       << "  shl.b32 %w4, %w6, 28;   or.b32 %uw1, %uw1, %w4;\n"
       << "  shl.b32 %w4, %has1, 29; or.b32 %uw1, %uw1, %w4;\n"
       << "  shl.b32 %w4, %has2, 30; or.b32 %uw1, %uw1, %w4;\n"
       << "  and.b64 %t0, %i_roff, 4095; setp.gt.u64 %p0, %t0, 4092; setp.gt.and.u32 %p0, %ilen, 2, %p0; @%p0 bra L_have_uop_ok;\n"
       << "  shr.u64 %t1, %i_roff, 1; cvt.u32.u64 %w4, %t1; and.b32 %w4, %w4, %uop_mask; or.b32 %w4, %w4, %uop_base;\n"
       << "  mul.wide.u32 %t1, %w4, 16; add.u64 %uptr, %uops, %t1;\n"
       << "  st.global.u32 [%uptr], 0; membar.gl;\n"
       << "  st.global.u32 [%uptr + 4], %uw1; st.global.v2.u32 [%uptr + 8], {%uw2, %uw3}; membar.gl;\n"
       << "  st.global.u32 [%uptr], %uw0;\n"
       << "  bra L_have_uop_ok;\n\n";

    // ---- Exits ----
    ss << "L_undo_exit:\n"
       << "  sub.u64 %tot_insns, %tot_insns, 1;\n"
       << "L_slow_exit:\n"
       << "  mov.u32 %ret_act, " << MK_ACTION_EXIT_KERNEL << "; mov.u32 %ret_slot, 0;\n"
       << "  st.global.u32 [%cpu + " << offsetof(CpuState, fb_need_bridge) << "], 1;\n"
       // Signal sibling SMP warps to yield cleanly within <=4096 blocks so spinlocks/stop_machine never stall!
       << "  st.global.u32 [%vm + " << offsetof(VmState, jit_swap_gpu) << "], 1;\n"
       << "  ld.global.u64 %t0, [%vm + " << offsetof(VmState, bridge) << "];\n"
       << "  setp.ne.u64 %p0, %t0, 0; @%p0 st.global.wt.u32 [%t0 + " << offsetof(HostBridge, fb_need_bridge) << "], 1;\n"
       << "L_exit:\n"
       << "  setp.eq.u64 %p0, %tot_insns, 0; @%p0 bra L_mk_pack_ret;\n"
       << "  ld.global.u64 %t0, [%cpu + " << offsetof(CpuState, instret) << "]; add.u64 %t0, %t0, %tot_insns; st.global.u64 [%cpu + " << offsetof(CpuState, instret) << "], %t0;\n"
       << "  ld.global.u64 %t0, [%cpu + " << offsetof(CpuState, cycles)  << "]; add.u64 %t0, %t0, %tot_insns; st.global.u64 [%cpu + " << offsetof(CpuState, cycles)  << "], %t0;\n"
       << "L_mk_pack_ret:\n"
       << "  cvt.u32.u64 %w0, %tot_insns; and.b32 %w0, %w0, 1073741823;\n"
       << "  shl.b32 %w1, %ret_act, 30; or.b32 %w0, %w0, %w1;\n"
       << "  cvt.u64.u32 %t0, %w0; cvt.u64.u32 %t1, %ret_slot; shl.b64 %t1, %t1, 32; or.b64 %t0, %t0, %t1;\n"
       << "  st.shared.u64 [%sbase], %pc;\n"
       << "  st.param.u64 [out_info], %t0;\n"
       << "  ret;\n"
       << "}\n";

    return ss.str();
}

// ============================================================================
// Singleton Precompiled Relocatable Megakernel CUBIN Cache
// ============================================================================
struct MegakernelBlob {
    std::mutex           mtx;
    bool                 attempted    = false;
    bool                 ready        = false;
    bool                 disabled     = false;
    bool                 cache_hit    = false;
    int                  sm_major     = 8;
    int                  sm_minor     = 6;
    int                  regs_used    = 0;
    int                  spill_stores = 0;
    int                  spill_loads  = 0;
    int                  stack_bytes  = 0;
    double               compile_ms   = 0.0;
    std::vector<uint8_t> cubin;
    std::string          err;

    bool ensure_compiled(int maj, int min, bool smp_coherent = false) {
        std::lock_guard<std::mutex> lk(mtx);
        if (attempted && sm_major == maj && sm_minor == min) {
            return ready;
        }
        attempted = true;
        sm_major  = maj;
        sm_minor  = min;
        ready     = false;
        cubin.clear();
        err.clear();

        if (!is_megakernel_enabled()) {
            disabled = true;
            return false;
        }

        auto t0 = std::chrono::steady_clock::now();
        std::string ptx = build_megakernel_fallback_ptx(maj, min);

        apex::cache::CacheMeta cm{};
        if (apex::cache::lookup_cubin(ptx, maj, min, 1, /*compile_only=*/true,
                                      /*disable_opt_const=*/true, cubin, &cm, smp_coherent)) {
            auto t1 = std::chrono::steady_clock::now();
            regs_used    = cm.regs_used;
            spill_stores = cm.spill_stores;
            spill_loads  = cm.spill_loads;
            stack_bytes  = cm.stack_bytes;
            compile_ms   = std::chrono::duration<double, std::milli>(t1 - t0).count();
            cache_hit    = true;
            ready        = !cubin.empty();
            if (std::getenv("GPUVM_JIT_LOG") || std::getenv("GPUVM_MK_LOG")) {
                fprintf(stderr, "[Megakernel] Precompiled __apex_megakernel_fallback [CACHE%s] | %zuB | regs=%d sp=%d/%d stk=%dB | %.2fms\n",
                        smp_coherent ? "+CG" : "", cubin.size(), regs_used, spill_stores, spill_loads, stack_bytes, compile_ms);
            }
            return ready;
        }

        std::string arch_opt = "--gpu-name=sm_" + std::to_string(maj) + std::to_string(min);
        std::vector<const char*> opts = { arch_opt.c_str(), "--opt-level=1", "--compile-only", "--disable-optimizer-constants", "--verbose" };
        if (smp_coherent) {
            opts.push_back("--def-load-cache=cg");
            opts.push_back("--def-store-cache=cg");
        }
        nvPTXCompilerHandle comp = nullptr;
        if (nvPTXCompilerCreate(&comp, ptx.size(), ptx.c_str()) != NVPTXCOMPILE_SUCCESS) {
            err = "nvPTXCompilerCreate failed";
            return false;
        }
        nvPTXCompileResult cr = nvPTXCompilerCompile(comp, (int)opts.size(), opts.data());
        if (cr != NVPTXCOMPILE_SUCCESS) {
            size_t esz = 0; nvPTXCompilerGetErrorLogSize(comp, &esz);
            if (esz > 0) {
                err.resize(esz);
                nvPTXCompilerGetErrorLog(comp, &err[0]);
            }
            fprintf(stderr, "[Megakernel] PTX compile error:\n%s\n", err.c_str());
            nvPTXCompilerDestroy(&comp);
            return false;
        }

        size_t sz = 0; nvPTXCompilerGetCompiledProgramSize(comp, &sz);
        cubin.resize(sz);
        nvPTXCompilerGetCompiledProgram(comp, cubin.data());

        size_t isz = 0; nvPTXCompilerGetInfoLogSize(comp, &isz);
        if (isz > 0) {
            std::string ilog(isz, '\0');
            nvPTXCompilerGetInfoLog(comp, &ilog[0]);
            if (std::getenv("GPUVM_MK_LOG")) {
                fprintf(stderr, "[Megakernel ptxas info]\n%s\n", ilog.c_str());
            }
            if (const char* p = std::strstr(ilog.c_str(), "Used ")) std::sscanf(p, "Used %d registers", &regs_used);
            if (regs_used == 0) {
                if (const char* p = std::strstr(ilog.c_str(), " registers")) {
                    const char* q = p;
                    while (q > ilog.c_str() && *(q - 1) >= '0' && *(q - 1) <= '9') --q;
                    std::sscanf(q, "%d registers", &regs_used);
                }
            }
            if (const char* p = std::strstr(ilog.c_str(), "bytes stack frame")) {
                const char* q = p;
                while (q > ilog.c_str() && *(q - 1) == ' ') --q;
                while (q > ilog.c_str() && *(q - 1) >= '0' && *(q - 1) <= '9') --q;
                std::sscanf(q, "%d bytes stack frame", &stack_bytes);
            }
            if (const char* p = std::strstr(ilog.c_str(), "bytes spill stores")) {
                const char* q = p;
                while (q > ilog.c_str() && *(q - 1) == ' ') --q;
                while (q > ilog.c_str() && *(q - 1) >= '0' && *(q - 1) <= '9') --q;
                std::sscanf(q, "%d bytes spill stores, %d bytes spill loads", &spill_stores, &spill_loads);
            }
        }
        nvPTXCompilerDestroy(&comp);

        auto t1 = std::chrono::steady_clock::now();
        compile_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
        cache_hit  = false;
        ready      = !cubin.empty();

        if (ready) {
            cm.regs_used    = regs_used;
            cm.spill_stores = spill_stores;
            cm.spill_loads  = spill_loads;
            cm.stack_bytes  = stack_bytes;
            apex::cache::store_cubin(ptx, maj, min, 1, /*compile_only=*/true,
                                     /*disable_opt_const=*/true, cubin, cm, smp_coherent);
            if (std::getenv("GPUVM_JIT_LOG") || std::getenv("GPUVM_MK_LOG")) {
                fprintf(stderr, "[Megakernel] Compiled __apex_megakernel_fallback%s | %zuB | regs=%d sp=%d/%d stk=%dB | %.2fms\n",
                        smp_coherent ? " [CG]" : "", cubin.size(), regs_used, spill_stores, spill_loads, stack_bytes, compile_ms);
            }
        }
        return ready;
    }
};

inline MegakernelBlob& global_megakernel_blob(bool smp_coherent = false) {
    static MegakernelBlob s_blobs[2];
    return s_blobs[smp_coherent ? 1 : 0];
}

inline const std::vector<uint8_t>* get_precompiled_cubin(int sm_major, int sm_minor, bool smp_coherent = false) {
    auto& b = global_megakernel_blob(smp_coherent);
    if (!b.ensure_compiled(sm_major, sm_minor, smp_coherent)) return nullptr;
    return &b.cubin;
}

inline void start_precompile_async(int sm_major, int sm_minor, bool smp_coherent = false) {
    if (!is_megakernel_enabled()) return;
    static std::mutex s_start_mtx;
    static bool s_started[2] = {false, false};
    int idx = smp_coherent ? 1 : 0;
    {
        std::lock_guard<std::mutex> lk(s_start_mtx);
        if (s_started[idx]) return;
        s_started[idx] = true;
    }
    // Fast-path: if already cached on disk (<1ms), load immediately so first JIT compile gets Megakernel!
    std::string ptx = build_megakernel_fallback_ptx(sm_major, sm_minor);
    std::vector<uint8_t> tmp;
    apex::cache::CacheMeta cm{};
    if (apex::cache::lookup_cubin(ptx, sm_major, sm_minor, 1, /*compile_only=*/true,
                                  /*disable_opt_const=*/true, tmp, &cm, smp_coherent)) {
        global_megakernel_blob(smp_coherent).ensure_compiled(sm_major, sm_minor, smp_coherent);
        return;
    }
    // Cold cache: compile asynchronously in background thread so first JIT compile is NEVER stalled!
    std::thread([sm_major, sm_minor, smp_coherent]() {
        global_megakernel_blob(smp_coherent).ensure_compiled(sm_major, sm_minor, smp_coherent);
    }).detach();
}

inline const std::vector<uint8_t>* get_precompiled_cubin_if_ready(int sm_major, int sm_minor, bool smp_coherent = false) {
    if (!is_megakernel_enabled()) return nullptr;
    auto& b = global_megakernel_blob(smp_coherent);
    std::unique_lock<std::mutex> lk(b.mtx, std::try_to_lock);
    if (!lk.owns_lock()) return nullptr;
    if (b.ready && b.sm_major == sm_major && b.sm_minor == sm_minor && !b.cubin.empty()) {
        return &b.cubin;
    }
    return nullptr;
}

// Helper: Link a relocatable kernel cubin (Flat / R3-FLAT) with __apex_megakernel_fallback
inline bool link_with_megakernel(
    const std::vector<uint8_t>& kernel_obj,
    int sm_major,
    int sm_minor,
    std::vector<uint8_t>& linked_out,
    std::string& err_out,
    double* out_link_ms = nullptr,
    bool smp_coherent = false)
{
    const auto* mk = get_precompiled_cubin(sm_major, sm_minor, smp_coherent);
    if (!mk || mk->empty()) {
        err_out = "Precompiled megakernel cubin unavailable";
        return false;
    }
    auto t0 = std::chrono::steady_clock::now();
    char link_err[4096] = {};
    CUjit_option lopts[2] = { CU_JIT_ERROR_LOG_BUFFER, CU_JIT_ERROR_LOG_BUFFER_SIZE_BYTES };
    void*        lvals[2] = { link_err, (void*)(size_t)sizeof(link_err) };
    CUlinkState ls = nullptr;
    CUresult lr = cuLinkCreate(2, lopts, lvals, &ls);
    if (lr != CUDA_SUCCESS) {
        err_out = "cuLinkCreate failed";
        return false;
    }
    lr = cuLinkAddData(ls, CU_JIT_INPUT_CUBIN, (void*)kernel_obj.data(), kernel_obj.size(),
                       "kernel_apex_jit", 0, nullptr, nullptr);
    if (lr == CUDA_SUCCESS) {
        lr = cuLinkAddData(ls, CU_JIT_INPUT_CUBIN, (void*)mk->data(), mk->size(),
                           "megakernel_fallback", 0, nullptr, nullptr);
    }
    void* linked = nullptr;
    size_t lsz = 0;
    if (lr == CUDA_SUCCESS) lr = cuLinkComplete(ls, &linked, &lsz);
    bool ok = (lr == CUDA_SUCCESS && linked && lsz > 0);
    if (ok) {
        linked_out.resize(lsz);
        std::memcpy(linked_out.data(), linked, lsz);
    } else {
        err_out = std::string("cuLink(megakernel) failed: ") + link_err;
    }
    cuLinkDestroy(ls);
    if (out_link_ms) {
        *out_link_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    }
    return ok;
}

} // namespace megakernel
} // namespace apex
