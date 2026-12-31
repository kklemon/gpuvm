#include <stdint.h>

static volatile uint32_t g_done_cnt = 0;

static inline void sbi_shutdown(uint32_t c) {
    *(volatile uint32_t*)0x100000ULL = (c << 16) | 0x5555u;
    for (;;) asm volatile("wfi");
}

static inline uint32_t amo_add32(volatile uint32_t* p, uint32_t v) {
    uint32_t old;
    asm volatile("amoadd.w.aqrl %0, %2, (%1)" : "=r"(old) : "r"(p), "r"(v) : "memory");
    return old;
}

void main_hart(uint64_t hart, uint64_t ncpus) {
    uint64_t s = hart + 1;
    for (uint64_t i = 0; i < 20000000ULL; ++i) {
        s = (s * 6364136223846793005ULL) + 1442695040888963407ULL;
        s ^= (s >> 17);
    }
    ((volatile uint64_t*)0x80300000ULL)[hart] = s;
    if (amo_add32(&g_done_cnt, 1u) + 1u == (uint32_t)ncpus) {
        sbi_shutdown(0);
    }
    for (;;) asm volatile("wfi");
}

__attribute__((section(".text.entry"), naked)) void _start(void) {
    asm volatile("call main_hart\n 1: j 1b\n");
}
