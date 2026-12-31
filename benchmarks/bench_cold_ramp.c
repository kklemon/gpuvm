#include "bench_common.h"

// Realistic Cold-to-Warm Code Ramp Benchmark (simulates Xorg / Blender / Python startup!)
// 512 distinct functions (~1,000+ basic blocks across ~12 code pages), each executed 400 times.
// Directly exposes JIT compilation, cuLink, and cuModuleLoadData stall overhead!

typedef uint64_t (*ramp_fn_t)(uint64_t v);

#define DEF_RAMP(N) \
__attribute__((noinline)) static uint64_t r_##N(uint64_t v) { \
    uint64_t a = v ^ ((uint64_t)(N) * 0x517cc1b727220a95ULL); \
    if (a & 1u) a = (a * 31ULL) + (uint64_t)(N) + 3ULL; \
    else        a = (a >> 3) ^ (a << 7) ^ (uint64_t)(N); \
    if (a & 4u) a += (a >> 11) ^ 0x12345ULL; \
    return a ^ ((uint64_t)(N) << 16); \
}

#define R16(P) DEF_RAMP(P##0) DEF_RAMP(P##1) DEF_RAMP(P##2) DEF_RAMP(P##3) \
               DEF_RAMP(P##4) DEF_RAMP(P##5) DEF_RAMP(P##6) DEF_RAMP(P##7) \
               DEF_RAMP(P##8) DEF_RAMP(P##9) DEF_RAMP(P##a) DEF_RAMP(P##b) \
               DEF_RAMP(P##c) DEF_RAMP(P##d) DEF_RAMP(P##e) DEF_RAMP(P##f)

R16(0x00) R16(0x01) R16(0x02) R16(0x03) R16(0x04) R16(0x05) R16(0x06) R16(0x07)
R16(0x08) R16(0x09) R16(0x0a) R16(0x0b) R16(0x0c) R16(0x0d) R16(0x0e) R16(0x0f)
R16(0x10) R16(0x11) R16(0x12) R16(0x13) R16(0x14) R16(0x15) R16(0x16) R16(0x17)
R16(0x18) R16(0x19) R16(0x1a) R16(0x1b) R16(0x1c) R16(0x1d) R16(0x1e) R16(0x1f)

#define RT16(P) r_##P##0, r_##P##1, r_##P##2, r_##P##3, r_##P##4, r_##P##5, r_##P##6, r_##P##7, \
                r_##P##8, r_##P##9, r_##P##a, r_##P##b, r_##P##c, r_##P##d, r_##P##e, r_##P##f,

static const ramp_fn_t g_ramps[512] = {
    RT16(0x00) RT16(0x01) RT16(0x02) RT16(0x03) RT16(0x04) RT16(0x05) RT16(0x06) RT16(0x07)
    RT16(0x08) RT16(0x09) RT16(0x0a) RT16(0x0b) RT16(0x0c) RT16(0x0d) RT16(0x0e) RT16(0x0f)
    RT16(0x10) RT16(0x11) RT16(0x12) RT16(0x13) RT16(0x14) RT16(0x15) RT16(0x16) RT16(0x17)
    RT16(0x18) RT16(0x19) RT16(0x1a) RT16(0x1b) RT16(0x1c) RT16(0x1d) RT16(0x1e) RT16(0x1f)
};

static volatile uint32_t g_done = 0;
static volatile uint64_t g_sum  = 0;

void main_hart(uint64_t hart, uint64_t ncpus) {
    uint64_t acc = 0xabcdef0123456789ULL ^ hart;
    // Touch 512 distinct functions 400 times each (~204,800 calls, ~6M instructions)
    for (uint32_t round = 0; round < 400u; ++round) {
        for (uint32_t f = 0; f < 512u; ++f) {
            acc = g_ramps[f](acc ^ round);
        }
    }
    amo_add64(&g_sum, acc);
    if (amo_add32(&g_done, 1u) + 1u == (uint32_t)ncpus) {
        sbi_puts("[bench_cold_ramp] PASS cores=");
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
