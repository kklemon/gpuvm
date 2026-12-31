// Comprehensive Bare-Metal RV64IMAFDC + RVC + FP + LR/SC + AMO + 1024-Core SMP Test
#include <stdint.h>
#include <stddef.h>

static inline void sbi_putc(char c) {
    register uint64_t a0 asm("a0") = (uint64_t)(unsigned char)c;
    register uint64_t a7 asm("a7") = 1; // legacy putchar
    asm volatile("ecall" : "+r"(a0) : "r"(a7) : "memory");
}

static inline void sbi_shutdown(uint32_t code) {
    volatile uint32_t* test = (volatile uint32_t*)0x00100000ULL;
    *test = ((uint32_t)code << 16) | 0x5555u;
    for (;;) asm volatile("wfi");
}

static void puts_str(const char* s) {
    while (*s) sbi_putc(*s++);
}

static void put_u64(uint64_t v) {
    char buf[24];
    int n = 0;
    if (v == 0) { sbi_putc('0'); return; }
    while (v) { buf[n++] = (char)('0' + (v % 10)); v /= 10; }
    while (n--) sbi_putc(buf[n]);
}

static volatile uint64_t g_atomic_sum = 0;
static volatile uint64_t g_cas_sum    = 0;
static volatile uint32_t g_done_cnt   = 0;
static volatile uint32_t g_fail_cnt   = 0;

static void check(int cond, const char* name) {
    if (!cond) {
        __atomic_fetch_add(&g_fail_cnt, 1, __ATOMIC_SEQ_CST);
        puts_str("FAIL: ");
        puts_str(name);
        puts_str("\n");
    }
}

static uint64_t test_alu_mul_div(uint64_t seed) {
    volatile int64_t a = -123456789012345LL + (int64_t)seed;
    volatile int64_t b = 987654321LL;
    volatile int64_t q = a / b;
    volatile int64_t r = a % b;
    check(q * b + r == a, "div/rem signed");

    volatile int64_t z = 0;
    volatile int64_t d0 = a / z;
    volatile int64_t r0 = a % z;
    check(d0 == -1 && r0 == a, "div/rem by zero");

    volatile int64_t mn = (int64_t)0x8000000000000000ULL;
    volatile int64_t m1 = -1;
    check(mn / m1 == mn && mn % m1 == 0, "div/rem INT64_MIN/-1");

    // Heavy integer loop to trigger Arch D SASS JIT!
    uint64_t acc = seed ^ 0x123456789ABCDEF0ULL;
    for (int i = 0; i < 4000; ++i) {
        acc = (acc * 6364136223846793005ULL) + 1442695040888963407ULL;
        acc ^= (acc >> 17) ^ (acc << 7);
    }
    return acc;
}

static double test_fp_math(uint64_t hart) {
    volatile float  fa = 3.5f, fb = -2.25f, fc = 1.125f;
    volatile float  fr = fa * fb + fc; // -7.875 + 1.125 = -6.75
    check(fr == -6.75f, "f32 fma");

    volatile double da = 1.0, db = 0.0;
    for (int i = 1; i <= 1000; ++i) {
        double x = (double)i * 0.001 + (double)(hart & 7) * 0.0001;
        da = da + x * 0.5 - x * 0.25;
        db += __builtin_sqrt(x + 1.0);
    }
    check(da > 100.0 && db > 1000.0, "f64 loop + sqrt");

    // FCVT NaN/overflow saturation test
    volatile double big = 1e30;
    volatile int32_t ci = (int32_t)big;
    check(ci == 2147483647, "fcvt i32 sat");
    return da + db;
}

void main_hart(uint64_t hart, uint64_t ncpus) {
    // 1. ALU, RV64M, and JIT hot loop
    uint64_t h = test_alu_mul_div(hart + 1);
    check(h != 0, "alu loop");

    // 2. IEEE-754 RV64F + RV64D
    double fp = test_fp_math(hart);
    check(fp > 0.0, "fp result");

    // 3. Hardware L2-Coherent AMOADD + LR/SC CAS across ALL N cores!
    for (int i = 0; i < 100; ++i) {
        __atomic_fetch_add(&g_atomic_sum, 1, __ATOMIC_RELAXED);
        // Explicit LR/SC CAS loop
        uint64_t expected = __atomic_load_n(&g_cas_sum, __ATOMIC_RELAXED);
        while (!__atomic_compare_exchange_n(&g_cas_sum, &expected, expected + 1,
                                            0, __ATOMIC_ACQ_REL, __ATOMIC_RELAXED)) {}
    }

    __atomic_fetch_add(&g_done_cnt, 1, __ATOMIC_SEQ_CST);

    if (hart == 0) {
        while (__atomic_load_n(&g_done_cnt, __ATOMIC_ACQUIRE) < ncpus) {}
        uint64_t expected_sum = ncpus * 100ULL;
        check(g_atomic_sum == expected_sum, "AMOADD exact across all cores");
        check(g_cas_sum == expected_sum,    "LR/SC CAS exact across all cores");

        puts_str("ISA_SMP_TEST: cores=");
        put_u64(ncpus);
        puts_str(" amo=");
        put_u64(g_atomic_sum);
        puts_str(" lrsc=");
        put_u64(g_cas_sum);
        puts_str(" fails=");
        put_u64(g_fail_cnt);
        puts_str(g_fail_cnt == 0 ? " [PASS]\n" : " [FAIL]\n");
        sbi_shutdown(g_fail_cnt);
    } else {
        for (;;) asm volatile("wfi");
    }
}

__attribute__((section(".text.entry"), naked))
void _start(void) {
    asm volatile("call main_hart\n 1: j 1b\n");
}
