// Bare-Metal RV64GC VirtIO-Blk VRAM Engine + DMA-SMC Invalidation Test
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

static inline uint64_t rdtime(void) {
    uint64_t t;
    asm volatile("rdtime %0" : "=r"(t));
    return t;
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

// VirtIO-MMIO v2 registers for blk0 (0x1000_1000)
#define VIO_BASE 0x10001000ULL
static inline uint32_t vio_r32(uint32_t off) {
    return *(volatile uint32_t*)(VIO_BASE + off);
}
static inline void vio_w32(uint32_t off, uint32_t val) {
    *(volatile uint32_t*)(VIO_BASE + off) = val;
    asm volatile("fence rw, rw" ::: "memory");
}

struct VirtqDesc {
    uint64_t addr;
    uint32_t len;
    uint16_t flags;
    uint16_t next;
} __attribute__((packed));

struct VirtqAvail {
    uint16_t flags;
    uint16_t idx;
    uint16_t ring[64];
} __attribute__((packed));

struct VirtqUsedElem {
    uint32_t id;
    uint32_t len;
} __attribute__((packed));

struct VirtqUsed {
    uint16_t flags;
    uint16_t idx;
    struct VirtqUsedElem ring[64];
} __attribute__((packed));

struct VirtioBlkReqHdr {
    uint32_t type;
    uint32_t reserved;
    uint64_t sector;
} __attribute__((packed));

#define VRING_DESC_F_NEXT  1
#define VRING_DESC_F_WRITE 2
#define VIRTIO_BLK_T_IN     0
#define VIRTIO_BLK_T_OUT    1
#define VIRTIO_BLK_T_FLUSH  4
#define VIRTIO_BLK_T_GET_ID 8

static struct VirtqDesc  g_desc[64]  __attribute__((aligned(4096)));
static struct VirtqAvail g_avail     __attribute__((aligned(4096)));
static struct VirtqUsed  g_used      __attribute__((aligned(4096)));
static struct VirtioBlkReqHdr g_hdr  __attribute__((aligned(64)));
static volatile uint8_t  g_status    __attribute__((aligned(64)));

static uint8_t g_wbuf[4096 + 64]     __attribute__((aligned(4096)));
static uint8_t g_rbuf[4096 + 64]     __attribute__((aligned(4096)));
static uint8_t g_ubuf_w[512 + 64]    __attribute__((aligned(64)));
static uint8_t g_ubuf_r[512 + 64]    __attribute__((aligned(64)));
static uint8_t g_code_buf[512]       __attribute__((aligned(4096)));

// Dedicated 4KB-aligned executable RAM page for DMA-SMC JIT invalidation test!
static uint32_t g_jit_page[1024]     __attribute__((aligned(4096)));

static uint16_t g_last_used = 0;
static uint32_t g_fails = 0;

static void check(int cond, const char* msg) {
    if (!cond) {
        g_fails++;
        puts_str("FAIL: ");
        puts_str(msg);
        puts_str("\n");
    }
}

static void vio_init_blk0(void) {
    // Reset
    vio_w32(0x70, 0);
    g_avail.flags = 0;
    g_avail.idx   = 0;
    g_used.flags  = 0;
    g_used.idx    = 0;
    g_last_used   = 0;

    check(vio_r32(0x00) == 0x74726976u, "magic");
    check(vio_r32(0x04) == 2u, "version 2");
    check(vio_r32(0x08) == 2u, "device_id blk");
    check(vio_r32(0x0C) == 0x554d4551u, "vendor_id");

    // ACKNOWLEDGE | DRIVER
    vio_w32(0x70, 1u);
    vio_w32(0x70, 3u);

    // Features: VIRTIO_F_VERSION_1 (bit 32)
    vio_w32(0x14, 1u);
    uint32_t hf_hi = vio_r32(0x10);
    check((hf_hi & 1u) != 0, "VIRTIO_F_VERSION_1");
    vio_w32(0x24, 0u);
    vio_w32(0x20, 0u);
    vio_w32(0x24, 1u);
    vio_w32(0x20, 1u);

    // FEATURES_OK
    vio_w32(0x70, 3u | 8u);
    check((vio_r32(0x70) & 8u) != 0, "FEATURES_OK");

    // Configure queue 0
    vio_w32(0x30, 0u);
    uint32_t qmax = vio_r32(0x34);
    check(qmax >= 64u, "qmax >= 64");
    vio_w32(0x38, 64u);

    uint64_t da = (uint64_t)(uintptr_t)g_desc;
    uint64_t aa = (uint64_t)(uintptr_t)&g_avail;
    uint64_t ua = (uint64_t)(uintptr_t)&g_used;
    vio_w32(0x80, (uint32_t)da);
    vio_w32(0x84, (uint32_t)(da >> 32));
    vio_w32(0x90, (uint32_t)aa);
    vio_w32(0x94, (uint32_t)(aa >> 32));
    vio_w32(0xA0, (uint32_t)ua);
    vio_w32(0xA4, (uint32_t)(ua >> 32));
    vio_w32(0x44, 1u); // QueueReady
    check(vio_r32(0x44) == 1u, "QueueReady == 1");

    // DRIVER_OK
    vio_w32(0x70, 3u | 8u | 4u);
}

static uint8_t vio_req_1seg(uint32_t type, uint64_t sector, void* buf, uint32_t len, int dev_writes_buf) {
    g_hdr.type = type;
    g_hdr.reserved = 0;
    g_hdr.sector = sector;
    g_status = 0xFF;

    if (len > 0) {
        g_desc[0].addr  = (uint64_t)(uintptr_t)&g_hdr;
        g_desc[0].len   = sizeof(g_hdr);
        g_desc[0].flags = VRING_DESC_F_NEXT;
        g_desc[0].next  = 1;

        g_desc[1].addr  = (uint64_t)(uintptr_t)buf;
        g_desc[1].len   = len;
        g_desc[1].flags = (uint16_t)(VRING_DESC_F_NEXT | (dev_writes_buf ? VRING_DESC_F_WRITE : 0));
        g_desc[1].next  = 2;

        g_desc[2].addr  = (uint64_t)(uintptr_t)&g_status;
        g_desc[2].len   = 1;
        g_desc[2].flags = VRING_DESC_F_WRITE;
        g_desc[2].next  = 0;
    } else {
        g_desc[0].addr  = (uint64_t)(uintptr_t)&g_hdr;
        g_desc[0].len   = sizeof(g_hdr);
        g_desc[0].flags = VRING_DESC_F_NEXT;
        g_desc[0].next  = 1;

        g_desc[1].addr  = (uint64_t)(uintptr_t)&g_status;
        g_desc[1].len   = 1;
        g_desc[1].flags = VRING_DESC_F_WRITE;
        g_desc[1].next  = 0;
    }

    uint16_t slot = g_avail.idx & 63u;
    g_avail.ring[slot] = 0;
    asm volatile("fence rw, rw" ::: "memory");
    g_avail.idx++;
    asm volatile("fence rw, rw" ::: "memory");

    vio_w32(0x50, 0u); // QueueNotify

    uint32_t spins = 0;
    while (*(volatile uint16_t*)&g_used.idx == g_last_used) {
        if (++spins > 50000000u) {
            check(0, "virtio timeout");
            return 0xFE;
        }
    }
    g_last_used++;

    uint32_t ist = vio_r32(0x60);
    if (ist & 1u) vio_w32(0x64, 1u);
    return g_status;
}

static uint8_t vio_req_2seg_read(uint64_t sector, void* b1, uint32_t l1, void* b2, uint32_t l2) {
    g_hdr.type = VIRTIO_BLK_T_IN;
    g_hdr.reserved = 0;
    g_hdr.sector = sector;
    g_status = 0xFF;

    g_desc[0].addr  = (uint64_t)(uintptr_t)&g_hdr;
    g_desc[0].len   = sizeof(g_hdr);
    g_desc[0].flags = VRING_DESC_F_NEXT;
    g_desc[0].next  = 1;

    g_desc[1].addr  = (uint64_t)(uintptr_t)b1;
    g_desc[1].len   = l1;
    g_desc[1].flags = VRING_DESC_F_NEXT | VRING_DESC_F_WRITE;
    g_desc[1].next  = 2;

    g_desc[2].addr  = (uint64_t)(uintptr_t)b2;
    g_desc[2].len   = l2;
    g_desc[2].flags = VRING_DESC_F_NEXT | VRING_DESC_F_WRITE;
    g_desc[2].next  = 3;

    g_desc[3].addr  = (uint64_t)(uintptr_t)&g_status;
    g_desc[3].len   = 1;
    g_desc[3].flags = VRING_DESC_F_WRITE;
    g_desc[3].next  = 0;

    uint16_t slot = g_avail.idx & 63u;
    g_avail.ring[slot] = 0;
    asm volatile("fence rw, rw" ::: "memory");
    g_avail.idx++;
    asm volatile("fence rw, rw" ::: "memory");

    vio_w32(0x50, 0u);
    uint32_t spins = 0;
    while (*(volatile uint16_t*)&g_used.idx == g_last_used) {
        if (++spins > 50000000u) { check(0, "virtio 2seg timeout"); return 0xFE; }
    }
    g_last_used++;
    uint32_t ist = vio_r32(0x60);
    if (ist & 1u) vio_w32(0x64, 1u);
    return g_status;
}

typedef uint64_t (*dyn_fn_t)(uint64_t);

void main_hart(uint64_t hart, uint64_t ncpus) {
    (void)ncpus;
    if (hart != 0) {
        for (;;) asm volatile("wfi");
    }

    vio_init_blk0();

    // 1. Check capacity >= 64 sectors
    uint64_t cap = (uint64_t)vio_r32(0x100) | ((uint64_t)vio_r32(0x104) << 32);
    check(cap >= 64ULL, "capacity >= 64 sectors");

    // 2. Test VIRTIO_BLK_T_GET_ID
    for (int i = 0; i < 32; ++i) g_rbuf[i] = 0;
    uint8_t st = vio_req_1seg(VIRTIO_BLK_T_GET_ID, 0, g_rbuf, 20, 1);
    check(st == 0, "GET_ID status == 0");
    const char* exp_id = "gpuvm-vram-blk0";
    int id_ok = 1;
    for (int i = 0; i < 15; ++i) {
        if (g_rbuf[i] != (uint8_t)exp_id[i]) id_ok = 0;
    }
    check(id_ok, "GET_ID == gpuvm-vram-blk0");
    check(vio_r32(0x60) == 0u, "InterruptStatus cleared after ACK");

    // 3. Test 4KB write + 2-segment scatter-gather read + unaligned read/write!
    for (int i = 0; i < 4096; ++i) {
        g_wbuf[i] = (uint8_t)((i * 37 + 0xA5) ^ (i >> 4));
        g_rbuf[i] = 0;
    }
    st = vio_req_1seg(VIRTIO_BLK_T_OUT, 8, g_wbuf, 4096, 0);
    check(st == 0, "OUT 4KB status == 0");

    st = vio_req_2seg_read(8, g_rbuf, 1536, g_rbuf + 1536, 2560);
    check(st == 0, "IN 2-seg 4KB status == 0");
    int cmp_ok = 1;
    for (int i = 0; i < 4096; ++i) {
        if (g_rbuf[i] != g_wbuf[i]) { cmp_ok = 0; break; }
    }
    check(cmp_ok, "4KB write/2-seg read bit-exact");

    // Unaligned +1B, +4B, +8B buffer test
    for (int off_i = 0; off_i < 3; ++off_i) {
        uint32_t off = (off_i == 0) ? 1u : ((off_i == 1) ? 4u : 8u);
        for (int i = 0; i < 512; ++i) {
            g_ubuf_w[off + i] = (uint8_t)((i * 13 + off * 29) & 0xFF);
            g_ubuf_r[off + i] = 0;
        }
        st = vio_req_1seg(VIRTIO_BLK_T_OUT, 20 + off_i, g_ubuf_w + off, 512, 0);
        check(st == 0, "unaligned OUT status == 0");
        st = vio_req_1seg(VIRTIO_BLK_T_IN, 20 + off_i, g_ubuf_r + off, 512, 1);
        check(st == 0, "unaligned IN status == 0");
        int uok = 1;
        for (int i = 0; i < 512; ++i) {
            if (g_ubuf_r[off + i] != g_ubuf_w[off + i]) { uok = 0; break; }
        }
        check(uok, "unaligned 512B R/W bit-exact");
    }

    // Flush test
    st = vio_req_1seg(VIRTIO_BLK_T_FLUSH, 0, 0, 0, 0);
    check(st == 0, "FLUSH status == 0");

    // 4. DMA-SMC JIT Invalidation Test!
    // Program Version B (+7 per iter) onto disk sector 32 first
    uint32_t* code_b = (uint32_t*)g_code_buf;
    for (int i = 0; i < 128; ++i) code_b[i] = 0x00000013u; // nop
    code_b[0] = 0x00000593u; // addi a1, x0, 0
    code_b[1] = 0x00758593u; // addi a1, a1, 7   (Version B: +7)
    code_b[2] = 0xfff50513u; // addi a0, a0, -1
    code_b[3] = 0xfe051ce3u; // bne  a0, x0, -8
    code_b[4] = 0x00058513u; // addi a0, a1, 0
    code_b[5] = 0x00008067u; // ret
    st = vio_req_1seg(VIRTIO_BLK_T_OUT, 32, g_code_buf, 512, 0);
    check(st == 0, "SMC stage Version B to disk");

    // Put Version A (+3 per iter) into g_jit_page and run it hot so Arch D JIT compiles it!
    for (int i = 0; i < 128; ++i) g_jit_page[i] = 0x00000013u;
    g_jit_page[0] = 0x00000593u; // addi a1, x0, 0
    g_jit_page[1] = 0x00358593u; // addi a1, a1, 3   (Version A: +3)
    g_jit_page[2] = 0xfff50513u; // addi a0, a0, -1
    g_jit_page[3] = 0xfe051ce3u; // bne  a0, x0, -8
    g_jit_page[4] = 0x00058513u; // addi a0, a1, 0
    g_jit_page[5] = 0x00008067u; // ret
    asm volatile("fence.i" ::: "memory");

    dyn_fn_t fn = (dyn_fn_t)(uintptr_t)g_jit_page;
    uint64_t sum_a = 0;
    for (int iter = 0; iter < 5000; ++iter) {
        sum_a += fn(1000);
    }
    check(sum_a == 5000ULL * 3000ULL, "JIT Version A sum == 15000000");

    // DMA-load Version B directly ON TOP of g_jit_page via VirtIO-Blk IN (NO fence.i!)
    st = vio_req_1seg(VIRTIO_BLK_T_IN, 32, g_jit_page, 512, 1);
    check(st == 0, "SMC DMA-load Version B");

    uint64_t first_b = fn(1000);
    check(first_b == 7000ULL, "DMA-SMC first call returns Version B (7000)");
    uint64_t sum_b = first_b;
    for (int iter = 1; iter < 5000; ++iter) {
        sum_b += fn(1000);
    }
    check(sum_b == 5000ULL * 7000ULL, "DMA-SMC all 5000 calls return Version B");

    // 5. Device Reset + Re-init test!
    vio_init_blk0();
    for (int i = 0; i < 4096; ++i) g_rbuf[i] = 0;
    st = vio_req_1seg(VIRTIO_BLK_T_IN, 8, g_rbuf, 4096, 1);
    check(st == 0, "post-reset 4KB IN status == 0");
    int post_ok = 1;
    for (int i = 0; i < 4096; ++i) {
        if (g_rbuf[i] != g_wbuf[i]) { post_ok = 0; break; }
    }
    check(post_ok, "post-reset 4KB data intact");

    // 6. Latency benchmark: 500 x 4KB reads
    uint64_t t0 = rdtime();
    for (int i = 0; i < 500; ++i) {
        st = vio_req_1seg(VIRTIO_BLK_T_IN, 8, g_rbuf, 4096, 1);
        if (st != 0) { check(0, "bench read fail"); break; }
    }
    uint64_t dt_ticks = rdtime() - t0;

    puts_str("VIRTIO_VRAM_TEST: sum_a=");
    put_u64(sum_a);
    puts_str(" sum_b=");
    put_u64(sum_b);
    puts_str(" bench500_ticks=");
    put_u64(dt_ticks);
    puts_str(" fails=");
    put_u64(g_fails);
    puts_str(g_fails == 0 ? " [PASS]\n" : " [FAIL]\n");

    sbi_shutdown(g_fails);
}

__attribute__((section(".text.entry"), naked))
void _start(void) {
    asm volatile("call main_hart\n 1: j 1b\n");
}
