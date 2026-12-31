#pragma once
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

static inline uint32_t amo_add32(volatile uint32_t* p, uint32_t v) {
    uint32_t old;
    asm volatile("amoadd.w.aqrl %0, %2, (%1)" : "=r"(old) : "r"(p), "r"(v) : "memory");
    return old;
}

static inline uint64_t amo_add64(volatile uint64_t* p, uint64_t v) {
    uint64_t old;
    asm volatile("amoadd.d.aqrl %0, %2, (%1)" : "=r"(old) : "r"(p), "r"(v) : "memory");
    return old;
}
