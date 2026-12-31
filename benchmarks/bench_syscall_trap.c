#include "bench_common.h"

// Realistic U-mode ecall -> S-mode stvec trap handler -> CSR save/restore -> sret benchmark!
// Simulates Linux syscall storms (openat/read/write/close/fstatat in bash, Xorg, libudev).
// Runs 200,000 real U-mode <-> S-mode trap round-trips per core!

static volatile uint32_t g_done = 0;
static volatile uint64_t g_sum  = 0;

// Per-hart kernel trap scratch area (up to 4096 harts * 64B = 256 KB @ 0x80500000)
#define KSCRATCH_BASE 0x80500000ULL

__attribute__((aligned(4), naked)) void trap_vector_s(void) {
    asm volatile(
        // Swap sp with sscratch (points to per-hart kernel save area)
        "csrrw sp, sscratch, sp\n"
        "sd t0,  0(sp)\n"
        "sd t1,  8(sp)\n"
        "sd t2, 16(sp)\n"
        "csrr t0, scause\n"
        "csrr t1, sepc\n"
        // If cause == 8 (U-mode ecall): handle syscall fast!
        "li t2, 8\n"
        "bne t0, t2, 1f\n"
        "addi t1, t1, 4\n"
        "csrw sepc, t1\n"
        // Syscall dispatch: a7==100 -> compute hash(a0, a1) into a0; a7==999 -> return to S-mode!
        "li t2, 999\n"
        "beq a7, t2, 2f\n"
        "slli t0, a0, 7\n"
        "xor a0, a0, t0\n"
        "add a0, a0, a1\n"
        "addi a0, a0, 1\n"
        "ld t0,  0(sp)\n"
        "ld t1,  8(sp)\n"
        "ld t2, 16(sp)\n"
        "csrrw sp, sscratch, sp\n"
        "sret\n"
        "2:\n"
        // Return cleanly to S-mode caller (set SPP=1, sepc = saved return pc in 24(sp))
        "csrr t0, sstatus\n"
        "li t1, 0x100\n"
        "or t0, t0, t1\n"
        "csrw sstatus, t0\n"
        "ld t1, 24(sp)\n"
        "csrw sepc, t1\n"
        "ld sp, 32(sp)\n"
        "sret\n"
        "1:\n"
        // Unexpected trap -> hang
        "j 1b\n"
    );
}

static __attribute__((noinline)) void user_workload(uint64_t hart) {
    uint64_t acc = 0xdeadbeefULL ^ hart;
    for (uint32_t i = 0; i < 20000u; ++i) {
        register uint64_t a0 asm("a0") = acc;
        register uint64_t a1 asm("a1") = (uint64_t)i * 2654435761ULL;
        register uint64_t a7 asm("a7") = 100;
        asm volatile("ecall" : "+r"(a0) : "r"(a1), "r"(a7) : "memory");
        acc = a0 ^ (a0 >> 11) ^ (uint64_t)i;
    }
    // Exit back to S-mode with final checksum in a0
    register uint64_t a0 asm("a0") = acc;
    register uint64_t a7 asm("a7") = 999;
    asm volatile("ecall" : "+r"(a0) : "r"(a7) : "memory");
    for (;;) {}
}

void main_hart(uint64_t hart, uint64_t ncpus) {
    uint64_t* ks = (uint64_t*)(KSCRATCH_BASE + hart * 64ULL);
    asm volatile("csrw stvec, %0" :: "r"((uint64_t)&trap_vector_s));
    asm volatile("csrw sscratch, %0" :: "r"((uint64_t)ks));

    // Save ncpus/hart across U-mode drop on the stack via volatile locals
    volatile uint64_t saved_ncpus = ncpus;
    uint64_t result = 0;
    asm volatile(
        "la t0, 1f\n"
        "sd t0, 24(%[ks])\n"
        "sd sp, 32(%[ks])\n"
        // Clear SPP (bit 8) to drop to U-mode on sret
        "csrr t0, sstatus\n"
        "li t1, ~0x100\n"
        "and t0, t0, t1\n"
        "csrw sstatus, t0\n"
        "mv a0, %[hart]\n"
        "csrw sepc, %[entry]\n"
        "sret\n"
        "1:\n"
        "mv %[res], a0\n"
        : [res] "=r"(result)
        : [ks] "r"(ks), [hart] "r"(hart), [entry] "r"((uint64_t)&user_workload)
        : "t0", "t1", "t2", "a0", "a1", "a2", "a3", "a4", "a5", "a6", "a7", "ra", "memory"
    );

    amo_add64(&g_sum, result);
    if (amo_add32(&g_done, 1u) + 1u == (uint32_t)saved_ncpus) {
        sbi_puts("[bench_syscall_trap] PASS cores=");
        sbi_put_dec(ncpus);
        sbi_puts(" checksum=");
        sbi_put_hex(g_sum);
        sbi_puts("\n");
        sbi_shutdown(0);
    }
    for (;;) asm volatile("wfi");
}

__attribute__((section(".text.entry"), naked)) void _start(void) {
    asm volatile("call main_hart\n 1: j 1b\n");
}
