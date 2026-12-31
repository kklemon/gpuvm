// Pure-CPU Many-Core RV64GC Raytracer -> Renders directly into VRAM Framebuffer (0x5000_0000)!
// Benchmarks Arch A / B / C / D across 1 to 2,048 virtual GPU-emulated CPU cores!
#include <stdint.h>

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
static inline uint64_t rdtime(void) {
    uint64_t t;
    asm volatile("rdtime %0" : "=r"(t));
    return t;
}
static void puts_str(const char* s) { while (*s) sbi_putc(*s++); }
static void put_u64(uint64_t v) {
    char b[24]; int n = 0;
    if (!v) { sbi_putc('0'); return; }
    while (v) { b[n++] = (char)('0' + (v % 10)); v /= 10; }
    while (n--) sbi_putc(b[n]);
}

typedef struct { float x, y, z; } vec3;
static inline vec3 vadd(vec3 a, vec3 b) { return (vec3){a.x+b.x, a.y+b.y, a.z+b.z}; }
static inline vec3 vsub(vec3 a, vec3 b) { return (vec3){a.x-b.x, a.y-b.y, a.z-b.z}; }
static inline vec3 vmul(vec3 a, float s){ return (vec3){a.x*s, a.y*s, a.z*s}; }
static inline float vdot(vec3 a, vec3 b){ return a.x*b.x + a.y*b.y + a.z*b.z; }
static inline vec3 vnorm(vec3 a) {
    float l = __builtin_sqrtf(vdot(a, a));
    return vmul(a, 1.0f / (l + 1e-6f));
}

typedef struct { vec3 c; float r; vec3 col; float refl; } Sphere;

static const Sphere g_spheres[4] = {
    {{-1.35f, 0.25f, -3.4f}, 0.85f, {0.95f, 0.25f, 0.20f}, 0.45f},
    {{ 0.25f, 0.55f, -4.1f}, 1.15f, {0.15f, 0.78f, 0.95f}, 0.60f},
    {{ 1.75f, 0.15f, -3.2f}, 0.75f, {0.95f, 0.78f, 0.18f}, 0.50f},
    {{ 0.00f, -0.25f, -2.3f}, 0.35f, {0.35f, 0.95f, 0.45f}, 0.35f}
};

static vec3 trace(vec3 ro, vec3 rd, int depth) {
    float tmin = 1e9f;
    int hit = -1;
    // Spheres
    for (int i = 0; i < 4; ++i) {
        vec3 oc = vsub(ro, g_spheres[i].c);
        float b = vdot(oc, rd);
        float c = vdot(oc, oc) - g_spheres[i].r * g_spheres[i].r;
        float disc = b * b - c;
        if (disc > 0.0f) {
            float t = -b - __builtin_sqrtf(disc);
            if (t > 0.001f && t < tmin) { tmin = t; hit = i; }
        }
    }
    // Floor plane y = -0.6
    float tp = (-0.6f - ro.y) / (rd.y + (rd.y == 0.0f ? 1e-6f : 0.0f));
    if (tp > 0.001f && tp < tmin && rd.y < 0.0f) { tmin = tp; hit = 99; }

    if (hit < 0) {
        float k = 0.5f * (rd.y + 1.0f);
        return (vec3){0.08f + 0.12f * k, 0.12f + 0.25f * k, 0.22f + 0.55f * k};
    }

    vec3 p = vadd(ro, vmul(rd, tmin));
    vec3 n, base_col;
    float refl;
    if (hit == 99) {
        n = (vec3){0.0f, 1.0f, 0.0f};
        int cx = (int)(p.x * 1.5f + 100.0f);
        int cz = (int)(p.z * 1.5f + 100.0f);
        float chk = ((cx ^ cz) & 1) ? 0.85f : 0.18f;
        base_col = (vec3){chk, chk * 0.96f, chk * 0.92f};
        refl = 0.25f;
    } else {
        n = vnorm(vsub(p, g_spheres[hit].c));
        base_col = g_spheres[hit].col;
        refl = g_spheres[hit].refl;
    }

    vec3 ldir = vnorm((vec3){0.6f, 0.9f, 0.45f});
    // Shadow ray
    float shadow = 1.0f;
    vec3 sro = vadd(p, vmul(n, 0.002f));
    for (int i = 0; i < 4; ++i) {
        vec3 oc = vsub(sro, g_spheres[i].c);
        float b = vdot(oc, ldir);
        float c = vdot(oc, oc) - g_spheres[i].r * g_spheres[i].r;
        float disc = b * b - c;
        if (disc > 0.0f && (-b - __builtin_sqrtf(disc)) > 0.001f) { shadow = 0.22f; break; }
    }

    float diff = vdot(n, ldir);
    if (diff < 0.0f) diff = 0.0f;
    vec3 h = vnorm(vsub(ldir, rd));
    float spec = vdot(n, h);
    if (spec < 0.0f) spec = 0.0f;
    spec = spec * spec; spec = spec * spec; spec = spec * spec; spec = spec * spec; // ^16

    vec3 col = vmul(base_col, 0.15f + 0.85f * diff * shadow);
    col = vadd(col, vmul((vec3){1.0f, 1.0f, 1.0f}, 0.55f * spec * shadow));

    if (depth > 0 && refl > 0.01f) {
        vec3 rdir = vsub(rd, vmul(n, 2.0f * vdot(rd, n)));
        vec3 rcol = trace(sro, rdir, depth - 1);
        col = vadd(vmul(col, 1.0f - refl), vmul(rcol, refl));
    }
    return col;
}

static volatile uint32_t g_done = 0;
static volatile uint64_t g_checksum = 0;
static volatile uint64_t g_t0 = 0;

void main_hart(uint64_t hart, uint64_t ncpus) {
    const uint32_t W = 640, H = 360;
    volatile uint32_t* fb = (volatile uint32_t*)0x50000000ULL;
    if (hart == 0) g_t0 = rdtime();

    uint64_t local_sum = 0;
    uint32_t total_px = W * H;
    // Dynamic strided pixel work across ALL virtual CPU cores!
    for (uint32_t idx = (uint32_t)hart; idx < total_px; idx += (uint32_t)ncpus) {
        uint32_t x = idx % W;
        uint32_t y = idx / W;
        float u = ((float)x + 0.5f) / (float)W * 2.0f - 1.0f;
        float v = 1.0f - ((float)y + 0.5f) / (float)H * 2.0f;
        u *= (float)W / (float)H;
        vec3 ro = {0.0f, 0.45f, 0.6f};
        vec3 rd = vnorm((vec3){u * 0.65f, v * 0.65f - 0.08f, -1.0f});
        vec3 c = trace(ro, rd, 2);

        int r = (int)(c.x * 255.0f); if (r > 255) r = 255; if (r < 0) r = 0;
        int g = (int)(c.y * 255.0f); if (g > 255) g = 255; if (g < 0) g = 0;
        int b = (int)(c.z * 255.0f); if (b > 255) b = 255; if (b < 0) b = 0;
        uint32_t px = 0xFF000000u | ((uint32_t)r << 16) | ((uint32_t)g << 8) | (uint32_t)b;
        fb[idx] = px;
        local_sum += (uint64_t)(r + g + b);
    }

    __atomic_fetch_add(&g_checksum, local_sum, __ATOMIC_RELAXED);
    __atomic_fetch_add(&g_done, 1u, __ATOMIC_SEQ_CST);

    if (hart == 0) {
        while (__atomic_load_n(&g_done, __ATOMIC_ACQUIRE) < ncpus) {}
        uint64_t dt_us = (rdtime() - g_t0) / 10ULL; // 10 MHz -> us
        puts_str("RAYTRACE_640x360: cores=");
        put_u64(ncpus);
        puts_str(" time_us=");
        put_u64(dt_us);
        puts_str(" checksum=");
        put_u64(g_checksum);
        puts_str(" [OK]\n");
        sbi_shutdown(0);
    } else {
        for (;;) asm volatile("wfi");
    }
}

__attribute__((section(".text.entry"), naked))
void _start(void) {
    asm volatile("call main_hart\n 1: j 1b\n");
}
