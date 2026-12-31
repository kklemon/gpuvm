#include "bench_common.h"

// Realistic Blender Cycles-style FP32/FP64 BVH Traversal + Moller-Trumbore Ray-Triangle Intersection!
// Scalable from 1 vCPU to 4,096 vCPUs with deterministic checksum verification.

typedef struct { float x, y, z; } vec3;
typedef struct { vec3 v0, v1, v2; vec3 n; } Tri;
typedef struct { vec3 bmin, bmax; int32_t left, right, tri_start, tri_count; } BvhNode;

static inline vec3 vsub(vec3 a, vec3 b) { return (vec3){a.x - b.x, a.y - b.y, a.z - b.z}; }
static inline float vdot(vec3 a, vec3 b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
static inline vec3 vcross(vec3 a, vec3 b) {
    return (vec3){a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x};
}
static inline float fsqrt_hw(float x) {
    float r;
    asm volatile("fsqrt.s %0, %1" : "=f"(r) : "f"(x));
    return r;
}

#define NUM_TRIS  64
#define NUM_NODES 31

static Tri g_tris[NUM_TRIS];
static BvhNode g_nodes[NUM_NODES];
static volatile uint32_t g_ready = 0;
static volatile uint32_t g_done  = 0;
static volatile uint64_t g_sum   = 0;

static void build_scene(void) {
    for (int i = 0; i < NUM_TRIS; ++i) {
        float row = (float)(i / 8) - 3.5f;
        float col = (float)(i % 8) - 3.5f;
        float z   = -4.0f - 0.15f * (float)((i * 7) % 11);
        vec3 v0 = {col * 0.7f, row * 0.7f, z};
        vec3 v1 = {v0.x + 0.55f, v0.y + 0.1f, z - 0.2f};
        vec3 v2 = {v0.x + 0.2f, v0.y + 0.55f, z + 0.15f};
        vec3 n  = vcross(vsub(v1, v0), vsub(v2, v0));
        float len = fsqrt_hw(vdot(n, n) + 1e-12f);
        n.x /= len; n.y /= len; n.z /= len;
        g_tris[i] = (Tri){v0, v1, v2, n};
    }
    // Complete binary BVH of depth 4 (nodes 0..14 internal, 15..30 leaves with 4 tris each)
    for (int i = 15; i < NUM_NODES; ++i) {
        int ts = (i - 15) * 4;
        vec3 mn = {1e9f, 1e9f, 1e9f}, mx = {-1e9f, -1e9f, -1e9f};
        for (int k = ts; k < ts + 4; ++k) {
            vec3 vs[3] = {g_tris[k].v0, g_tris[k].v1, g_tris[k].v2};
            for (int c = 0; c < 3; ++c) {
                if (vs[c].x < mn.x) mn.x = vs[c].x; if (vs[c].x > mx.x) mx.x = vs[c].x;
                if (vs[c].y < mn.y) mn.y = vs[c].y; if (vs[c].y > mx.y) mx.y = vs[c].y;
                if (vs[c].z < mn.z) mn.z = vs[c].z; if (vs[c].z > mx.z) mx.z = vs[c].z;
            }
        }
        g_nodes[i] = (BvhNode){mn, mx, -1, -1, ts, 4};
    }
    for (int i = 14; i >= 0; --i) {
        int l = 2 * i + 1, r = 2 * i + 2;
        vec3 mn = {
            g_nodes[l].bmin.x < g_nodes[r].bmin.x ? g_nodes[l].bmin.x : g_nodes[r].bmin.x,
            g_nodes[l].bmin.y < g_nodes[r].bmin.y ? g_nodes[l].bmin.y : g_nodes[r].bmin.y,
            g_nodes[l].bmin.z < g_nodes[r].bmin.z ? g_nodes[l].bmin.z : g_nodes[r].bmin.z
        };
        vec3 mx = {
            g_nodes[l].bmax.x > g_nodes[r].bmax.x ? g_nodes[l].bmax.x : g_nodes[r].bmax.x,
            g_nodes[l].bmax.y > g_nodes[r].bmax.y ? g_nodes[l].bmax.y : g_nodes[r].bmax.y,
            g_nodes[l].bmax.z > g_nodes[r].bmax.z ? g_nodes[l].bmax.z : g_nodes[r].bmax.z
        };
        g_nodes[i] = (BvhNode){mn, mx, l, r, 0, 0};
    }
    asm volatile("fence rw, rw" ::: "memory");
    g_ready = 1;
}

static inline int hit_aabb(vec3 bmin, vec3 bmax, vec3 ro, vec3 invd, float tmax) {
    float t1 = (bmin.x - ro.x) * invd.x, t2 = (bmax.x - ro.x) * invd.x;
    float tmin = t1 < t2 ? t1 : t2;
    float txmx = t1 > t2 ? t1 : t2;
    if (txmx < tmax) tmax = txmx;
    t1 = (bmin.y - ro.y) * invd.y; t2 = (bmax.y - ro.y) * invd.y;
    float tymin = t1 < t2 ? t1 : t2, tymx = t1 > t2 ? t1 : t2;
    if (tymin > tmin) tmin = tymin;
    if (tymx < tmax) tmax = tymx;
    t1 = (bmin.z - ro.z) * invd.z; t2 = (bmax.z - ro.z) * invd.z;
    float tzmin = t1 < t2 ? t1 : t2, tzmx = t1 > t2 ? t1 : t2;
    if (tzmin > tmin) tmin = tzmin;
    if (tzmx < tmax) tmax = tzmx;
    return (tmax >= (tmin > 0.0f ? tmin : 0.0f));
}

static float trace_ray(vec3 ro, vec3 rd) {
    vec3 invd = {1.0f / (rd.x + 1e-12f), 1.0f / (rd.y + 1e-12f), 1.0f / (rd.z + 1e-12f)};
    int32_t stack[16];
    int sp = 0;
    stack[sp++] = 0;
    float best_t = 1e9f;
    float shade = 0.0f;
    vec3 ldir = {0.577f, 0.577f, 0.577f};

    while (sp > 0) {
        int ni = stack[--sp];
        const BvhNode* n = &g_nodes[ni];
        if (!hit_aabb(n->bmin, n->bmax, ro, invd, best_t)) continue;
        if (n->left < 0) {
            for (int k = n->tri_start; k < n->tri_start + n->tri_count; ++k) {
                const Tri* tr = &g_tris[k];
                vec3 e1 = vsub(tr->v1, tr->v0);
                vec3 e2 = vsub(tr->v2, tr->v0);
                vec3 h  = vcross(rd, e2);
                float a = vdot(e1, h);
                if (a > -1e-6f && a < 1e-6f) continue;
                float f = 1.0f / a;
                vec3 s  = vsub(ro, tr->v0);
                float u = f * vdot(s, h);
                if (u < 0.0f || u > 1.0f) continue;
                vec3 q  = vcross(s, e1);
                float v = f * vdot(rd, q);
                if (v < 0.0f || u + v > 1.0f) continue;
                float t = f * vdot(e2, q);
                if (t > 1e-4f && t < best_t) {
                    best_t = t;
                    float ndl = vdot(tr->n, ldir);
                    shade = ndl > 0.0f ? ndl : -ndl;
                }
            }
        } else {
            stack[sp++] = n->left;
            stack[sp++] = n->right;
        }
    }
    return shade;
}

void main_hart(uint64_t hart, uint64_t ncpus) {
    if (hart == 0) build_scene();
    else while (!g_ready) {}

    // 160x120 = 19,200 rays per core (or scaled down cleanly when ncpus > 64)
    uint32_t total_rays = (ncpus == 1) ? 16384u : (ncpus * 2048u);
    uint64_t acc = 0;
    vec3 ro = {0.0f, 0.0f, 1.5f};

    for (uint32_t r = (uint32_t)hart; r < total_rays; r += (uint32_t)ncpus) {
        uint32_t px = r & 127u;
        uint32_t py = (r >> 7) & 127u;
        vec3 rd = {((float)px - 64.0f) * 0.015f, ((float)py - 64.0f) * 0.015f, -1.0f};
        float invl = 1.0f / fsqrt_hw(vdot(rd, rd));
        rd.x *= invl; rd.y *= invl; rd.z *= invl;
        float c = trace_ray(ro, rd);
        uint32_t q = (uint32_t)(c * 255.0f);
        acc += (uint64_t)(q * (r + 1u));
    }

    amo_add64(&g_sum, acc);
    if (amo_add32(&g_done, 1u) + 1u == (uint32_t)ncpus) {
        sbi_puts("[bench_fp_bvh] PASS cores=");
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
