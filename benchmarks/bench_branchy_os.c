#include "bench_common.h"

// Realistic large-code-footprint, indirect-call, stack-frame & branch-heavy benchmark
// Simulates Linux kernel VFS/ext4, glibc ld.so, xkbcomp, and Xorg control flow:
// 256 distinct non-inlined functions (~500+ basic blocks across ~6 code pages)
// invoked through indirect function pointers with data-dependent branches & stack frames.

typedef uint64_t (*fn_t)(uint64_t x, uint64_t y, uint32_t depth);
static const fn_t g_table[256];

#define DEF_FN(N) \
__attribute__((noinline)) static uint64_t fn_##N(uint64_t x, uint64_t y, uint32_t depth) { \
    volatile uint64_t frame[4]; \
    frame[0] = x ^ (uint64_t)(N * 0x9e3779b97f4a7c15ULL); \
    frame[1] = y + (uint64_t)(N * 131u + 7u); \
    uint64_t a = frame[0], b = frame[1]; \
    if ((a & 3u) == 0u)      a = (a << 5) ^ (b >> 3) ^ (uint64_t)N; \
    else if ((a & 3u) == 1u) a = (a * 33ULL) + b + (uint64_t)(N ^ 0x55); \
    else if ((a & 3u) == 2u) a = (a >> 7) + (b * 17ULL) - (uint64_t)N; \
    else                     a = (a ^ b) + ((a & 0xFFu) * (uint64_t)(N | 1u)); \
    frame[2] = a; \
    if (depth > 0u) { \
        uint32_t nxt = (uint32_t)((a ^ (b >> 4) ^ (uint64_t)N) & 255u); \
        a ^= g_table[nxt](a + 1u, b ^ frame[2], depth - 1u); \
    } \
    return a ^ frame[0] ^ (frame[1] >> 1); \
}

#define DEF_16(B) \
    DEF_FN(B##0) DEF_FN(B##1) DEF_FN(B##2) DEF_FN(B##3) \
    DEF_FN(B##4) DEF_FN(B##5) DEF_FN(B##6) DEF_FN(B##7) \
    DEF_FN(B##8) DEF_FN(B##9) DEF_FN(B##A) DEF_FN(B##B) \
    DEF_FN(B##C) DEF_FN(B##D) DEF_FN(B##E) DEF_FN(B##F)

#define fn_00 fn_0x00
#undef DEF_16
// Generate 256 cleanly numbered functions fn_0 .. fn_255
#define REP4(M, P)  M(P+0) M(P+1) M(P+2) M(P+3)
#define REP16(M, P) REP4(M, P+0) REP4(M, P+4) REP4(M, P+8) REP4(M, P+12)
#define REP64(M, P) REP16(M, P+0) REP16(M, P+16) REP16(M, P+32) REP16(M, P+48)
#define REP256(M)   REP64(M, 0) REP64(M, 64) REP64(M, 128) REP64(M, 192)

#define CAT2(a, b) a##b
#define CAT(a, b) CAT2(a, b)
#undef DEF_FN

#define DEF_FN(N) \
__attribute__((noinline)) static uint64_t f_##N(uint64_t x, uint64_t y, uint32_t depth) { \
    uint64_t a = x ^ ((uint64_t)(N) * 0x9e3779b97f4a7c15ULL); \
    uint64_t b = y + ((uint64_t)(N) * 131ULL + 7ULL); \
    if ((a & 3u) == 0u)      a = (a << 5) ^ (b >> 3) ^ (uint64_t)(N); \
    else if ((a & 3u) == 1u) a = (a * 33ULL) + b + (uint64_t)((N) ^ 0x55); \
    else if ((a & 3u) == 2u) a = (a >> 7) + (b * 17ULL) - (uint64_t)(N); \
    else                     a = (a ^ b) + ((a & 0xFFu) * (uint64_t)((N) | 1u)); \
    if (depth > 0u) { \
        uint32_t nxt = (uint32_t)((a ^ (b >> 4) ^ (uint64_t)(N)) & 255u); \
        a ^= g_table[nxt](a + 1u, b ^ a, depth - 1u); \
    } \
    return a ^ (b >> 1); \
}

#define F0(B) DEF_FN(B##0) DEF_FN(B##1) DEF_FN(B##2) DEF_FN(B##3) \
              DEF_FN(B##4) DEF_FN(B##5) DEF_FN(B##6) DEF_FN(B##7) \
              DEF_FN(B##8) DEF_FN(B##9) DEF_FN(B##a) DEF_FN(B##b) \
              DEF_FN(B##c) DEF_FN(B##d) DEF_FN(B##e) DEF_FN(B##f)

F0(0x0) F0(0x1) F0(0x2) F0(0x3) F0(0x4) F0(0x5) F0(0x6) F0(0x7)
F0(0x8) F0(0x9) F0(0xa) F0(0xb) F0(0xc) F0(0xd) F0(0xe) F0(0xf)

#define T0(B) f_##B##0, f_##B##1, f_##B##2, f_##B##3, f_##B##4, f_##B##5, f_##B##6, f_##B##7, \
              f_##B##8, f_##B##9, f_##B##a, f_##B##b, f_##B##c, f_##B##d, f_##B##e, f_##B##f,

static const fn_t g_table[256] = {
    T0(0x0) T0(0x1) T0(0x2) T0(0x3) T0(0x4) T0(0x5) T0(0x6) T0(0x7)
    T0(0x8) T0(0x9) T0(0xa) T0(0xb) T0(0xc) T0(0xd) T0(0xe) T0(0xf)
};

static volatile uint32_t g_done = 0;
static volatile uint64_t g_sum  = 0;

void main_hart(uint64_t hart, uint64_t ncpus) {
    uint64_t acc = 0x123456789abcdef0ULL ^ (hart * 0x9e3779b97f4a7c15ULL);
    uint64_t y   = 0xfedcba9876543210ULL + hart;
    const uint32_t iters = (ncpus == 1) ? 120000u : 4000u;
    for (uint32_t i = 0; i < iters; ++i) {
        uint32_t idx = (uint32_t)((acc ^ i) & 255u);
        acc = g_table[idx](acc, y + i, 3u);
        y = (y * 1664525ULL + 1013904223ULL) ^ (acc >> 13);
    }
    amo_add64(&g_sum, acc);
    if (amo_add32(&g_done, 1u) + 1u == (uint32_t)ncpus) {
        sbi_puts("[bench_branchy_os] PASS cores=");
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
