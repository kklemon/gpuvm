#include "bench_common.h"

// Realistic Sv39 3-level virtual memory + 512-page (2 MiB) TLB thrashing & pointer-chase benchmark!
// Maps:
//   - Identity 1 GiB gigapages for 0x0000_0000 (MMIO) and 0x8000_0000 (RAM/code/stack)
//   - 512 non-contiguous 4 KiB pages at VA 0x4000_0000 .. 0x401F_FFFF (2 MiB working set > 128-entry TLB!)
// Chases a pseudo-random linked list spanning all 512 virtual pages + performs R/W updates.

#define NUM_VPAGES 512
#define VA_BASE    0x40000000ULL
#define PA_POOL    0x80800000ULL
#define PT_L2_PA   0x80400000ULL
#define PT_L1_PA   0x80401000ULL
#define PT_L0_PA   0x80402000ULL

#define PTE_V (1ULL << 0)
#define PTE_R (1ULL << 1)
#define PTE_W (1ULL << 2)
#define PTE_X (1ULL << 3)
#define PTE_A (1ULL << 6)
#define PTE_D (1ULL << 7)

static volatile uint32_t g_init_done = 0;
static volatile uint32_t g_done = 0;
static volatile uint64_t g_sum = 0;

static void setup_sv39_tables(void) {
    uint64_t* l2 = (uint64_t*)PT_L2_PA;
    uint64_t* l1 = (uint64_t*)PT_L1_PA;
    uint64_t* l0 = (uint64_t*)PT_L0_PA;
    for (int i = 0; i < 512; ++i) { l2[i] = 0; l1[i] = 0; l0[i] = 0; }

    // Identity 1 GiB gigapage for 0x0000_0000 (MMIO: SiFive test, UART, etc.)
    l2[0] = (0ULL << 10) | PTE_V | PTE_R | PTE_W | PTE_A | PTE_D;
    // VA 0x4000_0000 (VPN2=1) -> L1 -> L0 (512 x 4KB pages)
    l2[1] = ((PT_L1_PA >> 12) << 10) | PTE_V;
    l1[0] = ((PT_L0_PA >> 12) << 10) | PTE_V;
    // Identity 1 GiB gigapage for 0x8000_0000 (RAM + code + stack)
    l2[2] = ((0x80000000ULL >> 12) << 10) | PTE_V | PTE_R | PTE_W | PTE_X | PTE_A | PTE_D;

    // Permute 512 physical pages so every VA page maps to a distinct shuffled PA page!
    for (uint32_t i = 0; i < NUM_VPAGES; ++i) {
        uint32_t phys_idx = (i * 173u + 37u) & (NUM_VPAGES - 1u);
        uint64_t pa = PA_POOL + (uint64_t)phys_idx * 4096ULL;
        l0[i] = ((pa >> 12) << 10) | PTE_V | PTE_R | PTE_W | PTE_A | PTE_D;
    }

    // Build a single cycle of 512*8 = 4096 nodes scattered across all 512 pages
    // Each node at byte offset (node_idx * 512) stores next node offset!
    uint64_t satp = (8ULL << 60) | (PT_L2_PA >> 12);
    asm volatile("csrw satp, %0\n sfence.vma zero, zero\n" :: "r"(satp) : "memory");

    uint64_t* base = (uint64_t*)VA_BASE;
    const uint32_t N = NUM_VPAGES * 8u; // 4096 nodes, stride 512B (64 uint64s)
    for (uint32_t i = 0; i < N; ++i) {
        uint32_t nxt = (i + 791u) & (N - 1u); // gcd(791, 4096) == 1 -> visits ALL 4096 nodes!
        base[i * 64u + 0] = (uint64_t)nxt;
        base[i * 64u + 1] = (uint64_t)i * 0x9e3779b97f4a7c15ULL;
    }
    asm volatile("fence rw, rw" ::: "memory");
    g_init_done = 1;
}

void main_hart(uint64_t hart, uint64_t ncpus) {
    if (hart == 0) {
        setup_sv39_tables();
    } else {
        while (!g_init_done) {}
        uint64_t satp = (8ULL << 60) | (PT_L2_PA >> 12);
        asm volatile("csrw satp, %0\n sfence.vma zero, zero\n" :: "r"(satp) : "memory");
    }

    uint64_t* base = (uint64_t*)VA_BASE;
    uint64_t cur = (hart * 13u) & (NUM_VPAGES * 8u - 1u);
    uint64_t acc = 0x55aa55aaULL ^ hart;

    // 1,500,000 pointer-chasing hops across 512 distinct 4KB Sv39 virtual pages!
    for (uint32_t step = 0; step < 1500000u; ++step) {
        uint64_t nxt = base[cur * 64u + 0];
        uint64_t val = base[cur * 64u + 1];
        acc = (acc * 1315423911ULL) ^ val ^ nxt;
        if ((step & 7u) == 0u) {
            // Periodic store across virtual pages (stresses D-TLB write path too!)
            base[cur * 64u + 2 + (hart & 7u)] = acc;
        }
        cur = nxt;
    }

    amo_add64(&g_sum, acc);
    if (amo_add32(&g_done, 1u) + 1u == (uint32_t)ncpus) {
        sbi_puts("[bench_mmu_sv39] PASS cores=");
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
