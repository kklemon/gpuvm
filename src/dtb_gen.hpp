#pragma once

#include "common.cuh"
#include <vector>
#include <string>
#include <cstring>
#include <cstdint>
#include <cstdio>

namespace gpuvm {

// ============================================================================
// Pure C++ Flattened Device Tree (FDT / DTB) Binary Builder
// Generates a standards-compliant DTB for ANY number of CPUs (1 to 4,096+)
// with zero external dtc dependency at runtime!
// ============================================================================
class FdtBuilder {
public:
    static constexpr uint32_t FDT_MAGIC      = 0xD00DFEEDu;
    static constexpr uint32_t FDT_BEGIN_NODE = 0x00000001u;
    static constexpr uint32_t FDT_END_NODE   = 0x00000002u;
    static constexpr uint32_t FDT_PROP       = 0x00000003u;
    static constexpr uint32_t FDT_END        = 0x00000009u;

    std::vector<uint8_t> struct_buf;
    std::vector<char>    strings_buf;

    void push_be32(std::vector<uint8_t>& b, uint32_t v) {
        b.push_back((v >> 24) & 0xFF);
        b.push_back((v >> 16) & 0xFF);
        b.push_back((v >> 8)  & 0xFF);
        b.push_back(v & 0xFF);
    }
    void push_be64(std::vector<uint8_t>& b, uint64_t v) {
        push_be32(b, (uint32_t)(v >> 32));
        push_be32(b, (uint32_t)(v & 0xFFFFFFFFULL));
    }
    void pad4(std::vector<uint8_t>& b) {
        while (b.size() & 3) b.push_back(0);
    }

    uint32_t add_string(const char* s) {
        size_t len = std::strlen(s) + 1;
        // Deduplicate existing strings
        size_t pos = 0;
        while (pos < strings_buf.size()) {
            const char* cur = strings_buf.data() + pos;
            size_t clen = std::strlen(cur) + 1;
            if (clen == len && std::memcmp(cur, s, len) == 0) return (uint32_t)pos;
            pos += clen;
        }
        uint32_t off = (uint32_t)strings_buf.size();
        strings_buf.insert(strings_buf.end(), s, s + len);
        return off;
    }

    void begin_node(const char* name) {
        push_be32(struct_buf, FDT_BEGIN_NODE);
        size_t len = std::strlen(name) + 1;
        struct_buf.insert(struct_buf.end(), (const uint8_t*)name, (const uint8_t*)name + len);
        pad4(struct_buf);
    }

    void end_node() {
        push_be32(struct_buf, FDT_END_NODE);
    }

    void prop_raw(const char* name, const void* data, uint32_t len) {
        uint32_t nameoff = add_string(name);
        push_be32(struct_buf, FDT_PROP);
        push_be32(struct_buf, len);
        push_be32(struct_buf, nameoff);
        if (len > 0) {
            const uint8_t* p = (const uint8_t*)data;
            struct_buf.insert(struct_buf.end(), p, p + len);
            pad4(struct_buf);
        }
    }

    void prop_empty(const char* name) { prop_raw(name, nullptr, 0); }

    void prop_str(const char* name, const std::string& s) {
        prop_raw(name, s.c_str(), (uint32_t)s.size() + 1);
    }

    void prop_strlist(const char* name, const std::vector<std::string>& list) {
        std::vector<uint8_t> tmp;
        for (const auto& s : list) {
            tmp.insert(tmp.end(), s.begin(), s.end());
            tmp.push_back(0);
        }
        prop_raw(name, tmp.data(), (uint32_t)tmp.size());
    }

    void prop_u32(const char* name, uint32_t v) {
        uint8_t b[4] = {(uint8_t)(v >> 24), (uint8_t)(v >> 16), (uint8_t)(v >> 8), (uint8_t)v};
        prop_raw(name, b, 4);
    }

    void prop_u64(const char* name, uint64_t v) {
        std::vector<uint8_t> b;
        push_be64(b, v);
        prop_raw(name, b.data(), 8);
    }

    void prop_u32_vec(const char* name, const std::vector<uint32_t>& vals) {
        std::vector<uint8_t> b;
        b.reserve(vals.size() * 4);
        for (uint32_t v : vals) push_be32(b, v);
        prop_raw(name, b.data(), (uint32_t)b.size());
    }

    void prop_reg(uint64_t base, uint64_t size) {
        std::vector<uint8_t> b;
        push_be64(b, base);
        push_be64(b, size);
        prop_raw("reg", b.data(), 16);
    }

    std::vector<uint8_t> finish() {
        push_be32(struct_buf, FDT_END);
        // Header (40 bytes) + mem_rsvmap (16 bytes zero terminator)
        uint32_t off_mem_rsvmap = 40;
        uint32_t off_dt_struct  = 56;
        uint32_t size_dt_struct = (uint32_t)struct_buf.size();
        uint32_t off_dt_strings = off_dt_struct + size_dt_struct;
        uint32_t size_dt_strings = (uint32_t)strings_buf.size();
        uint32_t totalsize = (off_dt_strings + size_dt_strings + 7) & ~7u;

        std::vector<uint8_t> out;
        out.reserve(totalsize);
        push_be32(out, FDT_MAGIC);
        push_be32(out, totalsize);
        push_be32(out, off_dt_struct);
        push_be32(out, off_dt_strings);
        push_be32(out, off_mem_rsvmap);
        push_be32(out, 17); // version
        push_be32(out, 16); // last_comp_version
        push_be32(out, 0);  // boot_cpuid_phys
        push_be32(out, size_dt_strings);
        push_be32(out, size_dt_struct);
        // mem_rsvmap terminator (16 zero bytes)
        for (int i = 0; i < 16; ++i) out.push_back(0);
        // struct block
        out.insert(out.end(), struct_buf.begin(), struct_buf.end());
        // strings block
        out.insert(out.end(), strings_buf.begin(), strings_buf.end());
        while (out.size() < totalsize) out.push_back(0);
        return out;
    }
};

struct DtbConfig {
    uint32_t    num_cpus     = 1;
    uint64_t    ram_size     = 2ULL * 1024 * 1024 * 1024;
    std::string bootargs     = "console=ttyS0 earlycon=sbi root=/dev/vda rw";
    uint64_t    initrd_start = 0;
    uint64_t    initrd_end   = 0;
    bool        enable_fb    = true;
    uint32_t    fb_width     = 1280;
    uint32_t    fb_height    = 720;
    bool        enable_rvv   = false;
    bool        virtio_present[NUM_VIRTIO_DEVS] = {false, false, false, false, false};
};

inline std::vector<uint8_t> generate_gpuvm_dtb(const DtbConfig& cfg) {
    FdtBuilder fdt;

    // Phandles:
    //   1 .. num_cpus         : cpu intc phandle for hart i = (i + 1)
    //   num_cpus + 10         : PLIC phandle
    //   num_cpus + 11         : Syscon poweroff/reboot phandle
    const uint32_t ph_plic   = cfg.num_cpus + 10;
    const uint32_t ph_syscon = cfg.num_cpus + 11;

    fdt.begin_node("");
    fdt.prop_u32("#address-cells", 2);
    fdt.prop_u32("#size-cells", 2);
    fdt.prop_str("compatible", "riscv-virtio");
    fdt.prop_str("model", "gpuvm-cuda-manycore-virt");

    // /chosen (includes simple-framebuffer per Linux drivers/of/platform.c:577!)
    fdt.begin_node("chosen");
    fdt.prop_u32("#address-cells", 2);
    fdt.prop_u32("#size-cells", 2);
    fdt.prop_empty("ranges");
    fdt.prop_str("bootargs", cfg.bootargs);
    fdt.prop_str("stdout-path", "/soc/serial@10000000");
    // Provide 64 bytes of hardware entropy seed so Linux CRNG initializes immediately at t=0.0s!
    {
        uint8_t seed[64] = {};
        if (FILE* rf = std::fopen("/dev/urandom", "rb")) {
            size_t nr = std::fread(seed, 1, sizeof(seed), rf);
            std::fclose(rf);
            if (nr == sizeof(seed)) fdt.prop_raw("rng-seed", seed, sizeof(seed));
        }
    }
    if (cfg.initrd_end > cfg.initrd_start) {
        fdt.prop_u64("linux,initrd-start", cfg.initrd_start);
        fdt.prop_u64("linux,initrd-end", cfg.initrd_end);
    }
    if (cfg.enable_fb && cfg.fb_width > 0 && cfg.fb_height > 0) {
        uint64_t fb_size = (uint64_t)cfg.fb_width * cfg.fb_height * 4ULL;
        fdt.begin_node("framebuffer@50000000");
        fdt.prop_str("compatible", "simple-framebuffer");
        fdt.prop_reg(PHYS_FB_BASE, fb_size);
        fdt.prop_u32("width", cfg.fb_width);
        fdt.prop_u32("height", cfg.fb_height);
        fdt.prop_u32("stride", cfg.fb_width * 4);
        fdt.prop_str("format", "x8r8g8b8");
        fdt.end_node();
    }
    fdt.end_node();

    // /memory@80000000
    fdt.begin_node("memory@80000000");
    fdt.prop_str("device_type", "memory");
    fdt.prop_reg(PHYS_RAM_BASE, cfg.ram_size);
    fdt.end_node();

    // /cpus
    fdt.begin_node("cpus");
    fdt.prop_u32("#address-cells", 1);
    fdt.prop_u32("#size-cells", 0);
    fdt.prop_u32("timebase-frequency", (uint32_t)TIMEBASE_HZ);

    for (uint32_t i = 0; i < cfg.num_cpus; ++i) {
        char name[32];
        std::snprintf(name, sizeof(name), "cpu@%u", i);
        fdt.begin_node(name);
        fdt.prop_u32("reg", i);
        fdt.prop_str("device_type", "cpu");
        fdt.prop_str("compatible", "riscv");
        fdt.prop_str("status", "okay");
        if (cfg.enable_rvv) {
            fdt.prop_str("riscv,isa", "rv64imafdcv_zicsr_zifencei_sstc");
            fdt.prop_strlist("riscv,isa-extensions",
                {"i", "m", "a", "f", "d", "c", "v", "zicsr", "zifencei", "sstc"});
        } else {
            fdt.prop_str("riscv,isa", "rv64imafdc_zicsr_zifencei_sstc");
            fdt.prop_strlist("riscv,isa-extensions",
                {"i", "m", "a", "f", "d", "c", "zicsr", "zifencei", "sstc"});
        }
        fdt.prop_str("mmu-type", "riscv,sv48");

        fdt.begin_node("interrupt-controller");
        fdt.prop_u32("#interrupt-cells", 1);
        fdt.prop_empty("interrupt-controller");
        fdt.prop_str("compatible", "riscv,cpu-intc");
        fdt.prop_u32("phandle", i + 1);
        fdt.end_node();

        fdt.end_node();
    }
    fdt.end_node(); // /cpus

    // /soc
    fdt.begin_node("soc");
    fdt.prop_u32("#address-cells", 2);
    fdt.prop_u32("#size-cells", 2);
    fdt.prop_str("compatible", "simple-bus");
    fdt.prop_empty("ranges");

    // SiFive Test finisher (poweroff / reboot)
    fdt.begin_node("test@100000");
    fdt.prop_u32("phandle", ph_syscon);
    fdt.prop_reg(PHYS_TEST_BASE, 0x1000);
    fdt.prop_strlist("compatible", {"sifive,test1", "sifive,test0", "syscon"});
    fdt.end_node();

    fdt.begin_node("poweroff");
    fdt.prop_str("compatible", "syscon-poweroff");
    fdt.prop_u32("regmap", ph_syscon);
    fdt.prop_u32("offset", 0);
    fdt.prop_u32("value", 0x5555);
    fdt.end_node();

    fdt.begin_node("reboot");
    fdt.prop_str("compatible", "syscon-reboot");
    fdt.prop_u32("regmap", ph_syscon);
    fdt.prop_u32("offset", 0);
    fdt.prop_u32("value", 0x7777);
    fdt.end_node();

    // Goldfish RTC
    fdt.begin_node("rtc@101000");
    fdt.prop_str("compatible", "google,goldfish-rtc");
    fdt.prop_reg(PHYS_RTC_BASE, 0x1000);
    fdt.prop_u32("interrupt-parent", ph_plic);
    fdt.prop_u32("interrupts", 11);
    fdt.end_node();

    // PLIC (context i -> hart i S-mode external IRQ 9)
    // Note: Keep PLIC contexts capped at min(num_cpus, 64) for ultra-fast boot DTB parsing
    // while still routing all external device IRQs cleanly across CPUs 0..min(N,64)-1!
    // (All 1..4096 CPUs still receive Sstc timers, SBI IPIs, and SBI RFENCE natively!)
    uint32_t plic_harts = cfg.num_cpus < 64 ? cfg.num_cpus : 64;
    fdt.begin_node("plic@c000000");
    fdt.prop_u32("phandle", ph_plic);
    fdt.prop_u32("#interrupt-cells", 1);
    fdt.prop_empty("interrupt-controller");
    fdt.prop_strlist("compatible", {"sifive,plic-1.0.0", "riscv,plic0"});
    fdt.prop_reg(PHYS_PLIC_BASE, PHYS_PLIC_SIZE);
    fdt.prop_u32("riscv,ndev", PLIC_NUM_IRQS - 1);
    std::vector<uint32_t> irq_ext;
    irq_ext.reserve(plic_harts * 2);
    for (uint32_t i = 0; i < plic_harts; ++i) {
        irq_ext.push_back(i + 1); // cpu intc phandle
        irq_ext.push_back(9);     // S-mode external interrupt (SEIP)
    }
    fdt.prop_u32_vec("interrupts-extended", irq_ext);
    fdt.end_node();

    // NS16550A UART
    fdt.begin_node("serial@10000000");
    fdt.prop_str("compatible", "ns16550a");
    fdt.prop_reg(PHYS_UART_BASE, 0x1000);
    fdt.prop_u32("clock-frequency", 3686400);
    fdt.prop_u32("interrupt-parent", ph_plic);
    fdt.prop_u32("interrupts", IRQ_UART);
    fdt.end_node();

    // VirtIO-MMIO devices
    static const uint32_t vio_irqs[NUM_VIRTIO_DEVS] = {
        IRQ_VIRTIO_BLK0, IRQ_VIRTIO_BLK1, IRQ_VIRTIO_KBD, IRQ_VIRTIO_TABLET, IRQ_VIRTIO_NET
    };
    for (uint32_t i = 0; i < NUM_VIRTIO_DEVS; ++i) {
        if (!cfg.virtio_present[i]) continue;
        uint64_t addr = PHYS_VIRTIO_BASE + i * PHYS_VIRTIO_STRIDE;
        char name[48];
        std::snprintf(name, sizeof(name), "virtio_mmio@%llx", (unsigned long long)addr);
        fdt.begin_node(name);
        fdt.prop_str("compatible", "virtio,mmio");
        fdt.prop_reg(addr, PHYS_VIRTIO_STRIDE);
        fdt.prop_u32("interrupt-parent", ph_plic);
        fdt.prop_u32("interrupts", vio_irqs[i]);
        fdt.end_node();
    }

    fdt.end_node(); // /soc
    fdt.end_node(); // /

    return fdt.finish();
}

} // namespace gpuvm
