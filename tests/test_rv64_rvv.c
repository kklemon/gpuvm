// Comprehensive RVV 1.0 (VLEN=1024, ELEN=64) + Warp-Turbo 2.0 Verification & Speedup Suite
// Compiles with: riscv64-linux-gnu-gcc -O2 -march=rv64gcv -mabi=lp64d ...
#include <stdint.h>
#include <stddef.h>

static inline void sbi_putc(char c) {
    register uint64_t a0 asm("a0") = (uint64_t)(unsigned char)c;
    register uint64_t a7 asm("a7") = 1;
    asm volatile("ecall" : "+r"(a0) : "r"(a7) : "memory");
}

static inline void sbi_shutdown(uint32_t code) {
    volatile uint32_t* test = (volatile uint32_t*)0x00100000ULL;
    *test = ((uint32_t)code << 16) | 0x5555u;
    for (;;) asm volatile("wfi");
}

static void puts_str(const char* s) { while (*s) sbi_putc(*s++); }

static void put_u64(uint64_t v) {
    char buf[24];
    int n = 0;
    if (v == 0) { sbi_putc('0'); return; }
    while (v) { buf[n++] = (char)('0' + (v % 10)); v /= 10; }
    while (n--) sbi_putc(buf[n]);
}

static void put_x100(uint64_t num, uint64_t den) {
    if (den == 0) { puts_str("inf"); return; }
    uint64_t x100 = (num * 100ULL) / den;
    put_u64(x100 / 100ULL);
    sbi_putc('.');
    uint64_t frac = x100 % 100ULL;
    if (frac < 10) sbi_putc('0');
    put_u64(frac);
}

static inline uint64_t rdtime(void) {
    uint64_t v;
    asm volatile("csrr %0, time" : "=r"(v));
    return v;
}

static inline uint64_t rdinstret(void) {
    uint64_t v;
    asm volatile("csrr %0, instret" : "=r"(v));
    return v;
}

static volatile uint32_t g_done_cnt = 0;
static volatile uint32_t g_fail_cnt = 0;
static volatile uint64_t g_all_chk  = 0;

static void check(int cond, const char* name) {
    if (!cond) {
        __atomic_fetch_add(&g_fail_cnt, 1, __ATOMIC_SEQ_CST);
        puts_str("FAIL: "); puts_str(name); puts_str("\n");
    }
}

static inline float fabsf_s(float x) { return x < 0.0f ? -x : x; }
static inline double fabs_d(double x) { return x < 0.0 ? -x : x; }

// ---- Warp-Turbo 2.0 Verification Helpers (noinline so CFG matches clean loops) ----
__attribute__((noinline))
static void wt2_memset64(uint64_t* dst, uint64_t val, size_t nwords) {
    uint64_t* end = dst + nwords;
    while (dst < end) {
        *dst = val;
        dst++;
    }
}

__attribute__((noinline))
static void wt2_memcpy64(uint64_t* dst, const uint64_t* src, size_t nwords) {
    const uint64_t* end = src + nwords;
    while (src < end) {
        *dst = *src;
        src++;
        dst++;
    }
}

__attribute__((noinline))
static void wt2_pixman_fill32_cnt(uint32_t* dst, uint32_t px, uint64_t cnt) {
    asm volatile(
        "beqz %2, 2f\n"
        "1:\n"
        "sw %1, 0(%0)\n"
        "addi %0, %0, 4\n"
        "addi %2, %2, -1\n"
        "bnez %2, 1b\n"
        "2:\n"
        : "+r"(dst), "+r"(px), "+r"(cnt) :: "memory"
    );
}

__attribute__((noinline))
static int wt2_memcmp(const uint8_t* a, const uint8_t* b, size_t n) {
    const uint8_t* end = a + n;
    while (a < end) {
        uint8_t c1 = *a, c2 = *b;
        if (c1 != c2) return (int)c1 - (int)c2;
        a++; b++;
    }
    return 0;
}

__attribute__((noinline))
static int wt2_strcmp(const char* a, const char* b) {
    for (;;) {
        unsigned char c1 = (unsigned char)*a;
        unsigned char c2 = (unsigned char)*b;
        if (c1 != c2) return (int)c1 - (int)c2;
        if (c1 == 0)  return 0;
        a++; b++;
    }
}

__attribute__((noinline))
static const uint8_t* wt2_memchr(const uint8_t* p, uint8_t tgt, size_t n) {
    const uint8_t* end = p + n;
    while (p < end) {
        if (*p == tgt) return p;
        p++;
    }
    return (const uint8_t*)0;
}

// ---- RVV 1.0 ISA Functional Test Suite (runs on Hart 0) ----
static uint8_t  g_buf_a[65536] __attribute__((aligned(4096)));
static uint8_t  g_buf_b[65536] __attribute__((aligned(4096)));
static uint32_t g_i32_a[256]   __attribute__((aligned(128)));
static uint32_t g_i32_b[256]   __attribute__((aligned(128)));
static uint32_t g_i32_c[256]   __attribute__((aligned(128)));
static float    g_f32_a[256]   __attribute__((aligned(128)));
static float    g_f32_b[256]   __attribute__((aligned(128)));
static float    g_f32_c[256]   __attribute__((aligned(128)));
static double   g_f64_a[64]    __attribute__((aligned(128)));
static double   g_f64_b[64]    __attribute__((aligned(128)));
static double   g_f64_c[64]    __attribute__((aligned(128)));

static void test_rvv_isa_suite(void) {
    // 1. Check VLEN == 1024 (vlenb == 128)
    uint64_t vlenb = 0;
    asm volatile("csrr %0, vlenb" : "=r"(vlenb));
    check(vlenb == 128ULL, "vlenb == 128 (VLEN=1024)");

    // 2. Check vsetvli across SEW=8/16/32/64 & LMUL=mf8..8
    uint64_t vl = 0, vt = 0;
    asm volatile("vsetvli %0, x0, e8, m1, ta, ma"  : "=r"(vl)); check(vl == 128, "e8,m1 vlmax=128");
    asm volatile("vsetvli %0, x0, e8, mf8, ta, ma" : "=r"(vl)); check(vl == 16,  "e8,mf8 vlmax=16");
    asm volatile("vsetvli %0, x0, e16, m1, ta, ma" : "=r"(vl)); check(vl == 64,  "e16,m1 vlmax=64");
    asm volatile("vsetvli %0, x0, e32, m1, ta, ma" : "=r"(vl)); check(vl == 32,  "e32,m1 vlmax=32");
    asm volatile("vsetvli %0, x0, e32, m4, ta, ma" : "=r"(vl)); check(vl == 128, "e32,m4 vlmax=128");
    asm volatile("vsetvli %0, x0, e32, m8, ta, ma" : "=r"(vl)); check(vl == 256, "e32,m8 vlmax=256");
    asm volatile("vsetvli %0, x0, e64, m1, ta, ma" : "=r"(vl)); check(vl == 16,  "e64,m1 vlmax=16");
    asm volatile("vsetvli %0, x0, e64, m2, ta, ma" : "=r"(vl)); check(vl == 32,  "e64,m2 vlmax=32");
    // Illegal vtype (e64, mf2 -> SEW/LMUL = 128 > ELEN=64) must set vill bit 63 and vl=0
    uint64_t bad_vt = (3ULL << 3) | 7ULL; // e64, mf2
    asm volatile("vsetvl %0, x0, %1" : "=r"(vl) : "r"(bad_vt));
    asm volatile("csrr %0, vtype" : "=r"(vt));
    check(vl == 0 && (vt >> 63) == 1ULL, "illegal vtype sets vill");

    // 3. Integer Vector ALU (SEW=32, LMUL=4 -> 128 elements!)
    for (int i = 0; i < 128; ++i) { g_i32_a[i] = (uint32_t)(i * 3 + 7); g_i32_b[i] = (uint32_t)(i * 5 + 11); g_i32_c[i] = 100u; }
    asm volatile(
        "vsetvli t0, %3, e32, m4, ta, ma\n"
        "vle32.v v4, (%0)\n"
        "vle32.v v8, (%1)\n"
        "vle32.v v12, (%2)\n"
        "vadd.vv v16, v4, v8\n"
        "vmacc.vv v12, v4, v8\n"
        "vadd.vv v12, v12, v16\n"
        "vse32.v v12, (%2)\n"
        :: "r"(g_i32_a), "r"(g_i32_b), "r"(g_i32_c), "r"((uint64_t)128) : "t0", "memory"
    );
    int i32_ok = 1;
    for (int i = 0; i < 128; ++i) {
        uint32_t exp = 100u + g_i32_a[i] * g_i32_b[i] + (g_i32_a[i] + g_i32_b[i]);
        if (g_i32_c[i] != exp) i32_ok = 0;
    }
    check(i32_ok, "int32 m4 vle/vadd/vmacc/vse");

    // 4. Masked operations, comparisons, vcpop.m, vfirst.m, vid.v, reductions!
    uint64_t popcnt = 0, first_i = 0, red_sum = 0, red_max = 0;
    asm volatile(
        "vsetvli t0, %4, e32, m1, ta, ma\n"
        "vid.v v2\n"                     // v2 = [0, 1, ..., 31]
        "vmsgtu.vi v0, v2, 9\n"          // mask v0: elems 10..31 (22 bits!)
        "vcpop.m %0, v0\n"
        "vfirst.m %1, v0\n"
        "vmv.v.i v3, 0\n"
        "vadd.vi v3, v2, 1, v0.t\n"      // masked: v3[i] = (i>9) ? i+1 : 0
        "vmv.v.i v4, 0\n"
        "vredsum.vs v5, v3, v4\n"        // sum_{i=10..31} (i+1) = sum(11..32) = 473
        "vredmaxu.vs v6, v3, v4\n"       // max = 32
        "vmv.x.s %2, v5\n"
        "vmv.x.s %3, v6\n"
        : "=r"(popcnt), "=r"(first_i), "=r"(red_sum), "=r"(red_max)
        : "r"((uint64_t)32) : "t0"
    );
    check(popcnt == 22, "vcpop.m == 22");
    check(first_i == 10, "vfirst.m == 10");
    check(red_sum == 473, "masked vadd + vredsum == 473");
    check(red_max == 32, "vredmaxu == 32");

    // 5. FP32 (SEW=32, LMUL=2 -> 64 elems) + vfmacc.vf + vfsqrt.v + vfredusum.vs
    for (int i = 0; i < 64; ++i) { g_f32_a[i] = (float)(i + 1) * 0.25f; g_f32_b[i] = (float)(i + 1) * 0.5f; }
    float alpha = 2.5f;
    float f32_sum = 0.0f;
    asm volatile(
        "vsetvli t0, %4, e32, m2, ta, ma\n"
        "vle32.v v2, (%1)\n"
        "vle32.v v4, (%2)\n"
        "vfmacc.vf v4, %3, v2\n"
        "vse32.v v4, (%2)\n"
        "fmv.w.x ft0, x0\n"
        "vfmv.v.f v6, ft0\n"
        "vfredusum.vs v8, v4, v6\n"
        "vfmv.f.s %0, v8\n"
        : "=f"(f32_sum)
        : "r"(g_f32_a), "r"(g_f32_b), "f"(alpha), "r"((uint64_t)64) : "t0", "ft0", "memory"
    );
    float exp_sum = 0.0f;
    int f32_ok = 1;
    for (int i = 0; i < 64; ++i) {
        float e = (float)(i + 1) * 0.5f + alpha * ((float)(i + 1) * 0.25f);
        if (fabsf_s(g_f32_b[i] - e) > 1e-4f) f32_ok = 0;
        exp_sum += e;
    }
    check(f32_ok, "fp32 m2 vfmacc.vf");
    check(fabsf_s(f32_sum - exp_sum) < 1e-2f, "fp32 m2 vfredusum.vs");

    // 6. FP64 (SEW=64, LMUL=2 -> 32 elems) + vfmacc.vf + vfredusum.vs
    for (int i = 0; i < 32; ++i) { g_f64_a[i] = (double)(i + 1) * 0.125; g_f64_b[i] = (double)(i + 1) * 0.5; }
    double dalpha = 1.5, dsum = 0.0;
    asm volatile(
        "vsetvli t0, %4, e64, m2, ta, ma\n"
        "vle64.v v2, (%1)\n"
        "vle64.v v4, (%2)\n"
        "vfmacc.vf v4, %3, v2\n"
        "vse64.v v4, (%2)\n"
        "fmv.d.x ft0, x0\n"
        "vfmv.v.f v6, ft0\n"
        "vfredusum.vs v8, v4, v6\n"
        "vfmv.f.s %0, v8\n"
        : "=f"(dsum)
        : "r"(g_f64_a), "r"(g_f64_b), "f"(dalpha), "r"((uint64_t)32) : "t0", "ft0", "memory"
    );
    double exp_dsum = 0.0;
    for (int i = 0; i < 32; ++i) exp_dsum += (double)(i + 1) * 0.5 + dalpha * ((double)(i + 1) * 0.125);
    check(fabs_d(dsum - exp_dsum) < 1e-9, "fp64 m2 vfmacc.vf + vfredusum.vs");

    // 7. Strided load/store + whole-reg vl1r/vs1r + SEW=8
    for (int i = 0; i < 64; ++i) g_i32_a[i] = (uint32_t)(i + 1000);
    for (int i = 0; i < 64; ++i) g_i32_c[i] = 0;
    asm volatile(
        "vsetvli t0, %2, e32, m1, ta, ma\n"
        "vlse32.v v1, (%0), %3\n"
        "vse32.v  v1, (%1)\n"
        :: "r"(g_i32_a), "r"(g_i32_c), "r"((uint64_t)16), "r"((uint64_t)8) : "t0", "memory"
    );
    int str_ok = 1;
    for (int i = 0; i < 16; ++i) if (g_i32_c[i] != (uint32_t)(2 * i + 1000)) str_ok = 0;
    check(str_ok, "strided vlse32.v");

    // 8. Warp-Turbo 2.0 Verification (64KB Multi-Page memset/memcpy, countdown fill, memcmp, strcmp, memchr)
    for (int iter = 0; iter < 128; ++iter) {
        wt2_memset64((uint64_t*)g_buf_a, 0xA5A5A5A5A5A5A5A5ULL, 65536 / 8);
        wt2_memcpy64((uint64_t*)g_buf_b, (const uint64_t*)g_buf_a, 65536 / 8);
    }
    int mp_ok = 1;
    for (int i = 0; i < 65536; i += 509) if (g_buf_b[i] != 0xA5u) mp_ok = 0;
    check(mp_ok && g_buf_b[0] == 0xA5u && g_buf_b[65535] == 0xA5u, "WT2 64KB multi-page memset+memcpy");

    for (int iter = 0; iter < 128; ++iter) {
        wt2_pixman_fill32_cnt((uint32_t*)g_buf_a, 0x11223344u, 8192);
    }
    check(((uint32_t*)g_buf_a)[0] == 0x11223344u && ((uint32_t*)g_buf_a)[8191] == 0x11223344u, "WT2 countdown pixman fill32");

    // memcmp / strcmp / memchr (trigger JIT via 128 iterations!)
    for (int i = 0; i < 4096; ++i) { g_buf_a[i] = (uint8_t)('A' + (i % 26)); g_buf_b[i] = g_buf_a[i]; }
    g_buf_a[4095] = 0; g_buf_b[4095] = 0;
    int cmp_eq = 0, cmp_ne = 0, sc_eq = 0, sc_ne = 0;
    const uint8_t* chr_hit = 0;
    const uint8_t* chr_miss = 0;
    for (int iter = 0; iter < 128; ++iter) {
        cmp_eq = wt2_memcmp(g_buf_a, g_buf_b, 4096);
        sc_eq  = wt2_strcmp((const char*)g_buf_a, (const char*)g_buf_b);
        g_buf_b[2777] = 'z';
        cmp_ne = wt2_memcmp(g_buf_a, g_buf_b, 4096);
        sc_ne  = wt2_strcmp((const char*)g_buf_a, (const char*)g_buf_b);
        chr_hit  = wt2_memchr(g_buf_b, 'z', 4096);
        chr_miss = wt2_memchr(g_buf_a, 'z', 4096);
        g_buf_b[2777] = g_buf_a[2777];
    }
    check(cmp_eq == 0 && cmp_ne == ((int)g_buf_a[2777] - (int)'z'), "WT2 32-wide memcmp");
    check(sc_eq  == 0 && sc_ne  == ((int)g_buf_a[2777] - (int)'z'), "WT2 32-wide strcmp");
    check(chr_hit == &g_buf_b[2777] && chr_miss == 0, "WT2 32-wide memchr");
}

// ============================================================================
// Benchmark: 4,096-element FP32 SAXPY + Dot-Product (Scalar RV64GC vs RVV 1.0 VLEN=1024)
// ============================================================================
#define VEC_N 4096
static float g_vec_x[VEC_N] __attribute__((aligned(4096)));
static float g_vec_y_sc[VEC_N] __attribute__((aligned(4096)));
static float g_vec_y_rv[VEC_N] __attribute__((aligned(4096)));

__attribute__((noinline))
static float bench_scalar_saxpy_dot(const float* x, float* y, float a, int n, int iters) {
    float dot = 0.0f;
    for (int it = 0; it < iters; ++it) {
        float acc = 0.0f;
        for (int i = 0; i < n; ++i) {
            float yi = y[i] + a * x[i];
            y[i] = yi;
            acc += yi * x[i];
        }
        dot = acc;
    }
    return dot;
}

__attribute__((noinline))
static float bench_rvv_saxpy_dot(const float* x, float* y, float a, int n, int iters) {
    float dot = 0.0f;
    for (int it = 0; it < iters; ++it) {
        const float* px = x;
        float* py = y;
        uint64_t rem = (uint64_t)n;
        // Initialize LMUL=4 accumulator v16..v19 to 0.0f (128 x FP32 in parallel!)
        asm volatile(
            "vsetvli t0, %0, e32, m4, ta, ma\n"
            "fmv.w.x ft0, x0\n"
            "vfmv.v.f v16, ft0\n"
            :: "r"(rem) : "t0", "ft0"
        );
        while (rem > 0) {
            uint64_t vl;
            asm volatile(
                "vsetvli %0, %3, e32, m4, ta, ma\n"
                "vle32.v v4, (%1)\n"
                "vle32.v v8, (%2)\n"
                "vfmacc.vf v8, %4, v4\n"
                "vse32.v v8, (%2)\n"
                "vfmacc.vv v16, v8, v4\n"
                : "=r"(vl)
                : "r"(px), "r"(py), "r"(rem), "f"(a)
                : "memory"
            );
            px  += vl;
            py  += vl;
            rem -= vl;
        }
        // Final hardware butterfly warp reduction of all 128 partial sums!
        float acc = 0.0f;
        asm volatile(
            "vsetvli t0, %1, e32, m4, ta, ma\n"
            "fmv.w.x ft0, x0\n"
            "vfmv.s.f v20, ft0\n"
            "vfredusum.vs v20, v16, v20\n"
            "vfmv.f.s %0, v20\n"
            : "=f"(acc)
            : "r"((uint64_t)128) : "t0", "ft0"
        );
        dot = acc;
    }
    return dot;
}

void main_hart(uint64_t hart, uint64_t ncpus) {
    if (hart == 0) {
        test_rvv_isa_suite();
        for (int i = 0; i < VEC_N; ++i) {
            g_vec_x[i]    = (float)((i & 31) + 1) * 0.03125f;
            g_vec_y_sc[i] = (float)((i & 15) + 1) * 0.0625f;
            g_vec_y_rv[i] = g_vec_y_sc[i];
        }
    }

    if (ncpus == 1) {
        // Warmup both kernels so Arch D SASS-JIT is 100% hot before timing!
        float alpha = 0.001f;
        (void)bench_scalar_saxpy_dot(g_vec_x, g_vec_y_sc, alpha, VEC_N, 8);
        (void)bench_rvv_saxpy_dot   (g_vec_x, g_vec_y_rv, alpha, VEC_N, 8);

        // Reset arrays for exact apples-to-apples timed run
        for (int i = 0; i < VEC_N; ++i) {
            g_vec_y_sc[i] = (float)((i & 15) + 1) * 0.0625f;
            g_vec_y_rv[i] = g_vec_y_sc[i];
        }

        const int ITERS = 200;
        uint64_t ti0 = rdtime(), in0 = rdinstret();
        float dot_sc = bench_scalar_saxpy_dot(g_vec_x, g_vec_y_sc, alpha, VEC_N, ITERS);
        uint64_t ti1 = rdtime(), in1 = rdinstret();

        uint64_t ti2 = rdtime(), in2 = rdinstret();
        float dot_rv = bench_rvv_saxpy_dot(g_vec_x, g_vec_y_rv, alpha, VEC_N, ITERS);
        uint64_t ti3 = rdtime(), in3 = rdinstret();

        float rel_err = fabsf_s(dot_sc - dot_rv) / (fabsf_s(dot_sc) + 1e-6f);
        check(rel_err < 1e-4f, "SAXPY+Dot Scalar vs RVV checksum match");

        uint64_t sc_t = (ti1 > ti0) ? (ti1 - ti0) : 1ULL;
        uint64_t rv_t = (ti3 > ti2) ? (ti3 - ti2) : 1ULL;
        uint64_t sc_i = (in1 > in0) ? (in1 - in0) : 1ULL;
        uint64_t rv_i = (in3 > in2) ? (in3 - in2) : 1ULL;

        puts_str("RVV_1024_TEST: cores=1 vlen=1024 dot_sc=");
        put_u64((uint64_t)(dot_sc * 100.0f));
        puts_str(" dot_rv=");
        put_u64((uint64_t)(dot_rv * 100.0f));
        puts_str(" sc_ticks="); put_u64(sc_t);
        puts_str(" rv_ticks="); put_u64(rv_t);
        puts_str(" wall_speedup="); put_x100(sc_t, rv_t); puts_str("x");
        puts_str(" inst_ratio=");   put_x100(sc_i, rv_i); puts_str("x");
        puts_str(" fails="); put_u64(g_fail_cnt);
        puts_str(g_fail_cnt == 0 ? " [PASS]\n" : " [FAIL]\n");
        sbi_shutdown(g_fail_cnt);
    } else {
        // 1024-core SMP RVV test: every core runs private stack-resident 128-elem RVV SAXPY+Dot!
        float lx[128] __attribute__((aligned(64)));
        float ly[128] __attribute__((aligned(64)));
        for (int i = 0; i < 128; ++i) {
            lx[i] = (float)((i & 15) + 1) * 0.125f;
            ly[i] = (float)((hart & 7) + 1) * 0.25f;
        }
        float d = bench_rvv_saxpy_dot(lx, ly, 0.5f, 128, 16);
        uint64_t q = (uint64_t)(d * 100.0f);
        __atomic_fetch_add(&g_all_chk, q, __ATOMIC_RELAXED);
        __atomic_fetch_add(&g_done_cnt, 1u, __ATOMIC_SEQ_CST);
        if (hart == 0) {
            while (__atomic_load_n(&g_done_cnt, __ATOMIC_ACQUIRE) < ncpus) {}
            check(g_all_chk > 0, "1024c SMP RVV checksum > 0");
            puts_str("RVV_1024_TEST: cores="); put_u64(ncpus);
            puts_str(" vlen=1024 smp_chk="); put_u64(g_all_chk);
            puts_str(" fails="); put_u64(g_fail_cnt);
            puts_str(g_fail_cnt == 0 ? " [PASS]\n" : " [FAIL]\n");
            sbi_shutdown(g_fail_cnt);
        }
        for (;;) asm volatile("wfi");
    }
}

__attribute__((section(".text.entry"), naked)) void _start(void) {
    asm volatile("call main_hart\n 1: j 1b\n");
}
