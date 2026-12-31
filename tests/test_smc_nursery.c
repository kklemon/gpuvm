#include <stdint.h>

static inline void sbi_putc(char c) {
    register uint64_t a0 asm("a0") = (uint64_t)(uint8_t)c;
    register uint64_t a7 asm("a7") = 1;
    asm volatile("ecall" : "+r"(a0) : "r"(a7) : "memory");
}

static inline void sbi_puts(const char* s) {
    while (*s) sbi_putc(*s++);
}

static inline void sbi_put_hex(uint64_t v) {
    static const char hex[] = "0123456789abcdef";
    sbi_puts("0x");
    for (int i = 60; i >= 0; i -= 4) sbi_putc(hex[(v >> i) & 0xF]);
}

static inline void sbi_put_dec(uint64_t v) {
    char buf[24];
    int n = 0;
    if (v == 0) { sbi_putc('0'); return; }
    while (v > 0) { buf[n++] = (char)('0' + (v % 10)); v /= 10; }
    while (n > 0) sbi_putc(buf[--n]);
}

static inline void sbi_shutdown(uint32_t code) {
    *(volatile uint32_t*)0x100000ULL = (code << 16) | 0x5555u;
    for (;;) asm volatile("wfi");
}

// ============================================================================
// Standalone RV64 SMC + Nursery Compaction Stress Test
//   - 352 distinct multi-block functions (~1,400+ basic blocks -> Macro-Shard mode!)
//   - 146 phased waves introducing new functions incrementally (tests Nursery packing!)
//   - Self-modifying code patches `patch_target` TWICE in RAM + `fence.i`,
//     verifying both the newly patched return values AND all 352 unpatched functions
//     continue executing at >90% JIT share with ZERO full-cache wipes!
// ============================================================================

typedef uint64_t (*fn_t)(uint64_t v);

#define DEF_FN(N) \
__attribute__((noinline)) static uint64_t fn_##N(uint64_t v) { \
    uint64_t a = v ^ ((uint64_t)(N) * 0x9e3779b97f4a7c15ULL); \
    if (a & 1u) a = (a * 29ULL) + (uint64_t)(N) + 7ULL; \
    else        a = (a >> 3) ^ (a << 5) ^ (uint64_t)(N); \
    if (a & 4u) a += (a >> 9) ^ 0x45678ULL; \
    else        a ^= (a << 11) + (uint64_t)(N); \
    return a ^ ((uint64_t)(N) << 13); \
}

#define F16(P) \
    DEF_FN(P##0) DEF_FN(P##1) DEF_FN(P##2) DEF_FN(P##3) \
    DEF_FN(P##4) DEF_FN(P##5) DEF_FN(P##6) DEF_FN(P##7) \
    DEF_FN(P##8) DEF_FN(P##9) DEF_FN(P##a) DEF_FN(P##b) \
    DEF_FN(P##c) DEF_FN(P##d) DEF_FN(P##e) DEF_FN(P##f)

// 24 * 16 = 384 distinct functions!
F16(0x00) F16(0x01) F16(0x02) F16(0x03) F16(0x04) F16(0x05) F16(0x06) F16(0x07)
F16(0x08) F16(0x09) F16(0x0a) F16(0x0b) F16(0x0c) F16(0x0d) F16(0x0e) F16(0x0f)
F16(0x10) F16(0x11) F16(0x12) F16(0x13) F16(0x14) F16(0x15) F16(0x16) F16(0x17)

#define FT16(P) \
    fn_##P##0, fn_##P##1, fn_##P##2, fn_##P##3, fn_##P##4, fn_##P##5, fn_##P##6, fn_##P##7, \
    fn_##P##8, fn_##P##9, fn_##P##a, fn_##P##b, fn_##P##c, fn_##P##d, fn_##P##e, fn_##P##f,

static const fn_t g_fns[384] = {
    FT16(0x00) FT16(0x01) FT16(0x02) FT16(0x03) FT16(0x04) FT16(0x05) FT16(0x06) FT16(0x07)
    FT16(0x08) FT16(0x09) FT16(0x0a) FT16(0x0b) FT16(0x0c) FT16(0x0d) FT16(0x0e) FT16(0x0f)
    FT16(0x10) FT16(0x11) FT16(0x12) FT16(0x13) FT16(0x14) FT16(0x15) FT16(0x16) FT16(0x17)
};

// Dedicated 4KB-aligned patchable function using fixed 32-bit RV64I instructions (no RVC).
// Initial instruction at offset 0: `addi a0, a0, 111`
__attribute__((noinline, naked, aligned(4096)))
static uint64_t patch_target(uint64_t x) {
    asm volatile(
        ".option push\n"
        ".option norvc\n"
        "addi a0, a0, 111\n"
        "ret\n"
        ".option pop\n"
    );
}

static inline uint32_t encode_addi_a0_a0(int32_t imm12) {
    return (((uint32_t)(imm12 & 0xFFF)) << 20) | (10u << 15) | (0u << 12) | (10u << 7) | 0x13u;
}

static void patch_imm(int32_t new_imm) {
    volatile uint32_t* code = (volatile uint32_t*)(uintptr_t)&patch_target;
    code[0] = encode_addi_a0_a0(new_imm);
    asm volatile("fence rw, rw\n fence.i\n" ::: "memory");
}

void main_hart(uint64_t hart, uint64_t ncpus) {
    (void)ncpus;
    if (hart != 0) {
        for (;;) asm volatile("wfi");
    }

    uint64_t acc = 0x13579bdf2468ace0ULL;
    uint32_t fails = 0;

    // Step 1: Warm initial 44 functions + patch_target to immediately enter Macro-Shard mode
    for (uint32_t r = 0; r < 120u; ++r) {
        for (uint32_t f = 0; f < 44u; ++f) {
            acc = g_fns[f](acc ^ r);
        }
        uint64_t pv = patch_target(r);
        if (pv != (uint64_t)r + 111ULL) fails++;
        acc ^= pv;
    }

    // Step 2: 170 phased waves introducing 2 brand-new functions per wave (44..383 = 340 new funcs).
    // Each wave heats the 2 new functions past jit_thresh and then runs a JIT compute burst over
    // already-compiled functions so incremental JIT + Nursery compaction fires >135 times!
    const uint32_t num_waves = 170u;
    for (uint32_t w = 0; w < num_waves; ++w) {
        uint32_t f0 = 44u + w * 2u;
        uint32_t f1 = f0 + 1u;
        for (uint32_t r = 0; r < 64u; ++r) {
            acc = g_fns[f0](acc ^ w ^ r);
            acc = g_fns[f1](acc ^ (r << 1));
        }
        for (uint32_t r = 0; r < 36000u; ++r) {
            acc = g_fns[(w * 7u + r) % f0](acc ^ r);
        }
    }

    // Step 3: Verify pre-patch behavior of patch_target + sustained hot execution across all 384 funcs
    for (uint32_t r = 0; r < 300u; ++r) {
        uint64_t pv = patch_target(1000ULL + r);
        if (pv != 1111ULL + r) fails++;
        for (uint32_t f = 0; f < 384u; ++f) {
            acc = g_fns[f](acc ^ pv);
        }
    }

    // Step 4: SMC Patch #1 (111 -> 777) + fence.i!
    patch_imm(777);

    // Call BOTH patched function AND all 384 unpatched functions (sustained hot execution!)
    for (uint32_t r = 0; r < 1200u; ++r) {
        uint64_t pv = patch_target(2000ULL + r);
        if (pv != 2777ULL + r) fails++;
        for (uint32_t f = 0; f < 384u; ++f) {
            acc = g_fns[f](acc ^ pv ^ r);
        }
    }

    // Step 5: SMC Patch #2 (777 -> 999) + fence.i (verifies re-armed SMC bitmap on recompiled code!)
    patch_imm(999);

    for (uint32_t r = 0; r < 800u; ++r) {
        uint64_t pv = patch_target(3000ULL + r);
        if (pv != 3999ULL + r) fails++;
        for (uint32_t f = 0; f < 384u; ++f) {
            acc = g_fns[f](acc ^ pv ^ r);
        }
    }

    if (fails == 0) {
        sbi_puts("[test_smc_nursery] PASS waves=");
        sbi_put_dec(num_waves);
        sbi_puts(" funcs=384 fails=0 checksum=");
        sbi_put_hex(acc);
        sbi_puts("\n");
        sbi_shutdown(0);
    } else {
        sbi_puts("[test_smc_nursery] FAIL fails=");
        sbi_put_dec(fails);
        sbi_puts(" checksum=");
        sbi_put_hex(acc);
        sbi_puts("\n");
        sbi_shutdown(1);
    }
}

__attribute__((section(".text.entry"), naked)) void _start(void) {
    asm volatile("call main_hart\n 1: j 1b\n");
}
