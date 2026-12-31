#include "common.cuh"
#include "rv64_exec.cuh"

namespace gpuvm {

// ============================================================================
// Architecture A: SIMT-Naive (1 vCPU per CUDA Thread)
// Baseline GPU virtualization mapping:
//   - Launches 1 CUDA thread per vCPU (32 vCPUs packed into every warp).
//   - Fast when 32 vCPUs run identical lockstep code; suffers severe warp
//     divergence and uncoalesced fetches on heterogeneous OS workloads.
// ============================================================================
__global__ void kernel_arch_a_step(VmState* vm, uint32_t max_steps) {
    uint32_t hart = blockIdx.x * blockDim.x + threadIdx.x;
    if (hart >= vm->num_cpus) return;

    CpuState* cpu = &vm->cpus[hart];
    CpuTlb*   tlb = &vm->tlbs[hart];

    if (cpu->state == HART_STOPPED || cpu->state == HART_HALTED) return;

    // Poll async Host->GPU IRQs on hart 0 at slice entry
    if (hart == 0) vm_poll_host_irqs(vm);

    // Wake from WFI if timer/IPI/IRQ is pending
    if (cpu->state == HART_WFI) {
        if ((cpu_get_mip(vm, cpu) & cpu->sie) != 0) {
            atomicExch(&cpu->state, HART_RUNNING);
        } else {
            return;
        }
    }

    sw_tlb_check_epoch(vm, cpu, tlb);

    for (uint32_t step = 0; step < max_steps; ++step) {
        if ((step & 255u) == 0) {
            if (hart == 0 && (step & 4095u) == 0) vm_poll_host_irqs(vm);
            if (vm->stop_gpu) break;
            sw_tlb_check_epoch(vm, cpu, tlb);
            if (cpu_check_interrupts(vm, cpu)) {
                if (cpu->state != HART_RUNNING) break;
            }
        }

        if (cpu->state != HART_RUNNING) break;

        uint32_t raw = 0, ilen = 4;
        uint64_t phys_pc = 0, cause = 0, tval = 0;
        if (!vm_fetch_insn(vm, cpu, tlb, cpu->pc, raw, ilen, phys_pc, cause, tval)) {
            cpu_take_trap(vm, cpu, cause, tval, false);
            continue;
        }

        uint32_t insn32 = (ilen == 2) ? rv64_expand_rvc((uint16_t)raw) : raw;
        uint32_t fl = rv64_exec_insn32(vm, cpu, tlb, insn32, raw, ilen);
        if (fl & EXEC_WFI) break;
    }
}

void launch_arch_a(VmState* d_vm, uint32_t num_cpus, uint32_t max_steps, cudaStream_t stream) {
    // 1 warp (32 threads) per block spreads vCPUs evenly across all 82 SMs!
    uint32_t threads = 32;
    uint32_t blocks = (num_cpus + threads - 1u) / threads;
    kernel_arch_a_step<<<blocks, threads, 0, stream>>>(d_vm, max_steps);
}

} // namespace gpuvm
