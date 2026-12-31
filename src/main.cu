#include "common.cuh"
#include "dtb_gen.hpp"
#include "jit_rv64_ptx.hpp"
#include "apex_elastic_boost.hpp"
#include "virtio_host.hpp"
#include "display_server.hpp"

#include <cuda.h>
#include <cuda_runtime.h>
#include <elf.h>

#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <cstring>
#include <string>
#include <vector>
#include <thread>
#include <atomic>
#include <chrono>
#include <fstream>
#include <csignal>
#include <fcntl.h>
#include <unistd.h>
#include <poll.h>
#include <termios.h>

namespace gpuvm {

// Execution engine launchers (defined in engine_arch_{a,b,c,d}.cu)
void launch_arch_a(VmState* d_vm, uint32_t num_cpus, uint32_t max_steps, cudaStream_t stream);
void launch_arch_b(VmState* d_vm, uint32_t num_cpus, uint32_t max_steps, cudaStream_t stream);
void launch_arch_c(VmState* d_vm, uint32_t num_cpus, uint32_t max_steps, cudaStream_t stream);
void init_arch_d_fallback_async();
bool is_arch_d_v2_ready();
void launch_arch_d_compact(VmState* d_vm, cudaStream_t stream);
void launch_arch_d_slow_bridge(VmState* d_vm, uint32_t num_cpus, cudaStream_t stream);
void launch_arch_d_fallback(VmState* d_vm, uint32_t num_cpus, uint32_t max_steps,
                            bool simt_mode, cudaStream_t stream, bool run_inline_bridge = true);

__global__ void kernel_init_timer_and_state(VmState* vm) {
    if (threadIdx.x == 0 && blockIdx.x == 0) {
        vm->boot_globaltimer_ns = gpu_globaltimer_ns();
    }
}

__global__ void kernel_read_guest_time(VmState* vm, uint64_t* out_ticks) {
    if (threadIdx.x == 0 && blockIdx.x == 0) {
        *out_ticks = vm_get_time(vm);
    }
}

struct VmSnapshotHeader {
    uint64_t magic;
    uint32_t num_cpus;
    uint32_t linux_sbi_mode;
    uint64_t ram_size;
    uint32_t fb_width;
    uint32_t fb_height;
    uint32_t tlb_epoch;
    uint32_t jit_epoch;
    uint32_t time_shift;
    uint32_t _pad0;
    uint64_t saved_time_ticks;
    uint32_t plic_priority[PLIC_NUM_IRQS];
    uint32_t plic_pending[2];
    uint32_t plic_claimed[2];
    uint32_t plic_enable[MAX_CPUS][2];
    uint32_t plic_threshold[MAX_CPUS];
    uint32_t clint_msip[MAX_CPUS];
    uint64_t clint_mtimecmp[MAX_CPUS];
    uint64_t running_mask[MAX_CPUS / 64];
    VirtioMmioDev virtio_regs[NUM_VIRTIO_DEVS];
    uint16_t virtio_last_avail[NUM_VIRTIO_DEVS][VIRTIO_MAX_QUEUES];
    uint32_t uart_ier, uart_lcr, uart_mcr, uart_scr;
};
static constexpr uint64_t VM_SNAPSHOT_MAGIC = 0x50414E5355504756ULL;

__global__ void kernel_wfi_time_warp(VmState* vm) {
    __shared__ uint64_t s_min[256];
    uint64_t local_min = UINT64_MAX;
    uint32_t ncpu = vm->num_cpus;
    for (uint32_t i = threadIdx.x; i < ncpu; i += blockDim.x) {
        if (vm->cpus[i].state == HART_WFI) {
            uint64_t cmp = vm->cpus[i].stimecmp;
            if (cmp < local_min) local_min = cmp;
        }
    }
    s_min[threadIdx.x] = local_min;
    __syncthreads();
    for (uint32_t s = blockDim.x >> 1; s > 0; s >>= 1) {
        if (threadIdx.x < s && s_min[threadIdx.x + s] < s_min[threadIdx.x]) {
            s_min[threadIdx.x] = s_min[threadIdx.x + s];
        }
        __syncthreads();
    }
    if (threadIdx.x == 0) {
        uint64_t now = vm_get_time(vm);
        uint64_t min_cmp = s_min[0];
        if (min_cmp != UINT64_MAX && min_cmp > now) {
            // Fast-forward virtual clock cleanly to earliest pending WFI timer (cap 50M ticks = 5s)
            uint64_t jump = min_cmp - now;
            if (jump > 50000000ULL) jump = 50000000ULL;
            vm->time_warp_ticks += jump;
        }
    }
}

__global__ void kernel_count_running(VmState* vm) {
    __shared__ uint32_t s_run, s_wfi;
    if (threadIdx.x == 0) { s_run = 0; s_wfi = 0; }
    __syncthreads();
    for (uint32_t i = threadIdx.x; i < vm->num_cpus; i += blockDim.x) {
        uint32_t st = vm->cpus[i].state;
        if (st == HART_RUNNING) atomicAdd(&s_run, 1u);
        else if (st == HART_WFI) atomicAdd(&s_wfi, 1u);
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        vm->jit_swap_gpu = 0u;
        vm->last_active_harts = s_run ? s_run : 1u;
        if (vm->bridge) {
            sys_store32((volatile uint32_t*)&vm->bridge->active_harts, s_run);
            sys_store32((volatile uint32_t*)&vm->bridge->wfi_harts, s_wfi);
            sys_store32((volatile uint32_t*)&vm->bridge->gpu_jit_epoch, vm->jit_epoch);
            __threadfence_system();
        }
    }
}

// Monotonic continuous time_shift scaling (zero backward/forward tick jump!)
// Prevents HZ=100 timer storms when 128..4096 vCPUs come online while preserving
// fast time_shift=11 during single-core early kernel boot!
__global__ void kernel_update_time_shift(VmState* vm, uint32_t new_shift) {
    if (threadIdx.x != 0 || blockIdx.x != 0) return;
    uint64_t now_ns = 0;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(now_ns));
    uint64_t elapsed = (now_ns > vm->boot_globaltimer_ns) ? (now_ns - vm->boot_globaltimer_ns) : 0ULL;
    uint64_t cur_ticks = (elapsed >> vm->time_shift) + vm->time_warp_ticks;
    vm->boot_globaltimer_ns = now_ns;
    vm->time_warp_ticks     = cur_ticks;
    vm->time_shift          = new_shift;
    __threadfence_system();
}

} // namespace gpuvm

using namespace gpuvm;

static std::atomic<bool> g_sigint{false};
static void sigint_handler(int) { g_sigint.store(true); }

static uint64_t parse_size_bytes(const std::string& s) {
    if (s.empty()) return 0;
    char unit = s.back();
    uint64_t mult = 1;
    std::string num = s;
    if (unit == 'G' || unit == 'g') { mult = 1024ULL * 1024 * 1024; num.pop_back(); }
    else if (unit == 'M' || unit == 'm') { mult = 1024ULL * 1024; num.pop_back(); }
    else if (unit == 'K' || unit == 'k') { mult = 1024ULL; num.pop_back(); }
    return std::stoull(num) * mult;
}

static bool load_file_bytes(const std::string& path, std::vector<uint8_t>& out) {
    std::ifstream f(path, std::ios::binary | std::ios::ate);
    if (!f) return false;
    std::streamsize sz = f.tellg();
    if (sz < 0) return false;
    out.resize((size_t)sz);
    f.seekg(0, std::ios::beg);
    return (bool)f.read((char*)out.data(), sz);
}

struct CliOptions {
    char        arch         = 'D';    // A, B, C, or D
    uint32_t    num_cpus     = 64;
    uint64_t    ram_size     = 2ULL * 1024 * 1024 * 1024; // 2 GiB default
    std::string kernel_path;
    std::string elf_path;              // Bare-metal RV64 ELF64 mode
    std::string initrd_path;
    std::string disk0_path;
    std::string disk1_path;
    std::string cmdline      = "console=ttyS0 earlycon=sbi root=/dev/vda rw loglevel=7";
    std::string console_log;
    std::string screenshot_path;
    std::string save_snapshot_path;
    std::string snap_trigger;
    std::string load_snapshot_path;
    std::string send_cmd;              // Optional command string injected after delay
    double      send_cmd_delay = 5.0;
    double      timeout_sec  = 0.0;    // 0 = unlimited
    uint32_t    slice_steps         = 50000;
    uint32_t    jit_thresh          = 128;
    bool        jit_thresh_explicit = false;
    bool        ephemeral_disk      = false; // Open disk O_RDONLY, preload into writable VRAM, skip host writeback
    uint32_t    time_shift          = 11; // /2048 virtual timebase dilation (monotonically adapts at >64 online vCPUs!)
    bool        time_shift_explicit = false;
    uint32_t    fb_width     = 1280;
    uint32_t    fb_height    = 720;
    int         http_port    = 0;
    std::string http_bind    = "127.0.0.1";
    std::string http_token;
    uint32_t    stream_fps   = 30;
    uint32_t    stream_kbps  = 4000;
    int         vnc_port     = 0;
    bool        enable_fb    = true;
    bool        enable_net   = true;
    bool        enable_input = true;
    bool        smp_bare     = false;  // In --elf mode, start all N cores at e_entry
    bool        enable_rvv   = false;  // Advertise RVV 1.0 ('v') in Linux DTB (--rvv)
    bool        interactive  = false;  // Forward stdin to UART RX
    bool        quiet        = false;
    bool        stats_live   = false;
};

static void print_usage(const char* prog) {
    fprintf(stderr,
        "gpuvm — Many-Core RV64GC/RVV Virtual Machine on NVIDIA GPUs (1 to %u vCPUs)\n\n"
        "Usage: %s [options]\n"
        "  --arch A|B|C|D       Execution engine (default: D)\n"
        "                         A: SIMT-Naive (1 vCPU/thread)\n"
        "                         B: MIMD-WarpCore (1 vCPU/warp, 32-lane CAM TLB + Warp L0 I-Cache)\n"
        "                         C: Warp-Hive (PC-Sort SIMT Compaction + Pre-Decoded Uop Cache)\n"
        "                         D: Apex-PTX Native SASS JIT + Persistent GPU Megakernel\n"
        "  --cpus N             Number of virtual CPU cores (1..%u, default: 64)\n"
        "  --mem SIZE           Guest RAM in VRAM (e.g. 256M, 2G, 4G, 8G; default: 2G)\n"
        "  --kernel PATH        RISC-V Linux kernel Image (boots in S-mode via GPU SBI v2.0)\n"
        "  --initrd PATH        Optional initramfs cpio image\n"
        "  --disk PATH          VirtIO-Blk0 root disk image (/dev/vda, preloaded to GDDR6X VRAM)\n"
        "  --disk2 PATH         VirtIO-Blk1 secondary disk image (/dev/vdb)\n"
        "  --ephemeral-disk     Open disk read-only, run writable in VRAM, skip host writeback\n"
        "  --cmdline STR        Kernel bootargs\n"
        "  --rvv                Advertise RVV 1.0 ('v', VLEN=1024) in generated Linux DTB\n"
        "  --elf PATH           Bare-metal RV64GC/V ELF64 binary\n"
        "  --smp-bare           Start all N cores simultaneously at ELF entry\n"
        "  --fb WxH             SimpleDRM VRAM framebuffer size (default: 1280x720, 0 to disable)\n"
        "  --http PORT          Start built-in H.264 WebSocket remote desktop server\n"
        "  --http-bind ADDR     Bind address for --http/--vnc (default: 127.0.0.1)\n"
        "  --http-token SECRET  Require ?token=SECRET on HTTP & WebSocket endpoints\n"
        "  --stream-fps N       H.264 stream target framerate (5..60, default: 30)\n"
        "  --stream-bitrate K   H.264 stream target bitrate in kbps (default: 4000)\n"
        "  --vnc PORT           Start built-in RFB/VNC server + VirtIO keyboard/mouse\n"
        "  --screenshot PATH    Save VRAM framebuffer PNG to PATH\n"
        "  --save-snapshot PATH Save full VM VRAM/CPU/device snapshot to PATH\n"
        "  --snap-trigger STR   Trigger --save-snapshot when UART output matches STR\n"
        "  --load-snapshot PATH Restore VM state from snapshot PATH\n"
        "  --console-log PATH   Mirror guest serial console output to PATH\n"
        "  --send-cmd STR       Inject command into UART RX after --send-delay seconds\n"
        "  --send-delay SEC     Delay before injecting --send-cmd (default: 5.0)\n"
        "  --timeout SEC        Stop VM after SEC seconds (0 = unlimited)\n"
        "  --slice-steps N      Fallback instructions per GPU slice (default: 50000)\n"
        "  --jit-thresh N       Arch D hot-block threshold (default: 128 ELF, 256/48 Linux)\n"
        "  --time-shift N       Virtual timer shift (default: 11; auto-scales at >64 vCPUs)\n"
        "  --interactive        Forward host stdin directly to guest UART\n"
        "  --stats              Print periodic MIPS/GIPS & trap telemetry\n"
        "  --quiet              Suppress startup & summary banners\n",
        MAX_CPUS, prog, MAX_CPUS);
}

#define CUDA_CHECK(call) do { \
    cudaError_t _e = (call); \
    if (_e != cudaSuccess) { \
        fprintf(stderr, "CUDA error %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(_e)); \
        return 1; \
    } \
} while(0)

int main(int argc, char** argv) {
    CliOptions opt;
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto next = [&]() -> std::string {
            if (i + 1 >= argc) { fprintf(stderr, "Missing value for %s\n", a.c_str()); std::exit(1); }
            return argv[++i];
        };
        if (a == "--help" || a == "-h") { print_usage(argv[0]); return 0; }
        else if (a == "--arch") { opt.arch = (char)std::toupper(next()[0]); }
        else if (a.rfind("--arch=", 0) == 0) { opt.arch = (char)std::toupper(a[7]); }
        else if (a == "--cpus") { opt.num_cpus = (uint32_t)std::stoul(next()); }
        else if (a == "--mem") { opt.ram_size = parse_size_bytes(next()); }
        else if (a == "--kernel") { opt.kernel_path = next(); }
        else if (a == "--elf") { opt.elf_path = next(); }
        else if (a == "--initrd") { opt.initrd_path = next(); }
        else if (a == "--disk") { opt.disk0_path = next(); }
        else if (a == "--disk2") { opt.disk1_path = next(); }
        else if (a == "--ephemeral-disk") { opt.ephemeral_disk = true; }
        else if (a == "--cmdline") { opt.cmdline = next(); }
        else if (a == "--console-log") { opt.console_log = next(); }
        else if (a == "--screenshot") { opt.screenshot_path = next(); }
        else if (a == "--save-snapshot") { opt.save_snapshot_path = next(); }
        else if (a == "--snap-trigger") { opt.snap_trigger = next(); }
        else if (a == "--load-snapshot") { opt.load_snapshot_path = next(); }
        else if (a == "--send-cmd") { opt.send_cmd = next(); }
        else if (a == "--send-delay") { opt.send_cmd_delay = std::stod(next()); }
        else if (a == "--timeout") { opt.timeout_sec = std::stod(next()); }
        else if (a == "--slice-steps") { opt.slice_steps = (uint32_t)std::stoul(next()); }
        else if (a == "--jit-thresh") { opt.jit_thresh = (uint32_t)std::stoul(next()); opt.jit_thresh_explicit = true; }
        else if (a == "--time-shift") { opt.time_shift = (uint32_t)std::stoul(next()); opt.time_shift_explicit = true; }
        else if (a == "--http") { opt.http_port = std::stoi(next()); }
        else if (a == "--http-bind") { opt.http_bind = next(); }
        else if (a == "--http-token") { opt.http_token = next(); }
        else if (a == "--stream-fps") { opt.stream_fps = (uint32_t)std::stoul(next()); }
        else if (a == "--stream-bitrate") { opt.stream_kbps = (uint32_t)std::stoul(next()); }
        else if (a == "--vnc") { opt.vnc_port = std::stoi(next()); }
        else if (a == "--fb") {
            std::string v = next();
            if (v == "0" || v == "off") { opt.enable_fb = false; }
            else {
                auto x = v.find('x');
                if (x != std::string::npos) {
                    opt.fb_width  = (uint32_t)std::stoul(v.substr(0, x));
                    opt.fb_height = (uint32_t)std::stoul(v.substr(x + 1));
                }
            }
        }
        else if (a == "--no-fb") { opt.enable_fb = false; }
        else if (a == "--no-net") { opt.enable_net = false; }
        else if (a == "--no-input") { opt.enable_input = false; }
        else if (a == "--smp-bare") { opt.smp_bare = true; }
        else if (a == "--rvv") { opt.enable_rvv = true; }
        else if (a == "--interactive") { opt.interactive = true; }
        else if (a == "--quiet") { opt.quiet = true; }
        else if (a == "--stats") { opt.stats_live = true; }
        else { fprintf(stderr, "Unknown option: %s\n", a.c_str()); return 1; }
    }

    if (opt.kernel_path.empty() && opt.elf_path.empty() && opt.load_snapshot_path.empty()) {
        print_usage(argv[0]);
        return 1;
    }
    if (!opt.jit_thresh_explicit && !opt.kernel_path.empty()) {
        // On many-core SMP (>=64 CPUs), compile per-CPU bringup paths by CPU #48 instead of CPU #256!
        opt.jit_thresh = (opt.num_cpus >= 64u) ? 48u : 256u;
    }

    // If restoring from a VM snapshot, load header first to auto-configure CPUs/RAM/FB!
    bool loading_snapshot = !opt.load_snapshot_path.empty();
    VmSnapshotHeader snap_hdr{};
    FILE* snap_fp = nullptr;
    if (loading_snapshot) {
        snap_fp = std::fopen(opt.load_snapshot_path.c_str(), "rb");
        if (!snap_fp || std::fread(&snap_hdr, sizeof(snap_hdr), 1, snap_fp) != 1 ||
            snap_hdr.magic != VM_SNAPSHOT_MAGIC) {
            fprintf(stderr, "Failed to read valid snapshot header from %s\n", opt.load_snapshot_path.c_str());
            if (snap_fp) std::fclose(snap_fp);
            return 1;
        }
        opt.num_cpus  = snap_hdr.num_cpus;
        opt.ram_size  = snap_hdr.ram_size;
        opt.enable_fb = (snap_hdr.fb_width > 0 && snap_hdr.fb_height > 0);
        opt.fb_width  = snap_hdr.fb_width;
        opt.fb_height = snap_hdr.fb_height;
    }
    if (opt.num_cpus < 1 || opt.num_cpus > MAX_CPUS) {
        fprintf(stderr, "Error: --cpus must be in 1..%u\n", MAX_CPUS);
        return 1;
    }

    std::signal(SIGINT, sigint_handler);
    std::signal(SIGTERM, sigint_handler);

    // Kick off V2 Zero-Stack PTX->SASS compile BEFORE cuInit/cudaMalloc so it overlaps 100% with CUDA init!
    if (opt.arch == 'D') init_arch_d_fallback_async();

    // Initialize CUDA device & driver API
    cuInit(0);
    cudaDeviceProp prop{};
    CUDA_CHECK(cudaSetDevice(0));
    CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));

    size_t vram_free = 0, vram_total = 0;
    CUDA_CHECK(cudaMemGetInfo(&vram_free, &vram_total));

    if (!opt.quiet) {
        const char* arch_name =
            (opt.arch == 'A') ? "Arch A (SIMT-Naive: 1 vCPU/thread)" :
            (opt.arch == 'B') ? "Arch B (MIMD-WarpCore: 32-lane CAM TLB + Warp L0 I-Cache)" :
            (opt.arch == 'C') ? "Arch C (Warp-Hive: PC-Sort SIMT Compaction + Tier-1 Uop Cache)" :
                                "Arch D (SASS-JIT: RV64GC->PTX->Native SASS + MIMD/SIMT Hive)";
        fprintf(stderr,
            "========================================================================\n"
            "  gpuvm — CUDA Many-Core RV64GC Virtual Machine\n"
            "  GPU    : %s (SM %d.%d, %d SMs, %.1f / %.1f GiB VRAM free)\n"
            "  Config : %u virtual RV64GC cores | %.0f MiB VRAM guest RAM\n"
            "  Engine : %s\n"
            "========================================================================\n",
            prop.name, prop.major, prop.minor, prop.multiProcessorCount,
            vram_free / (1024.0 * 1024 * 1024), vram_total / (1024.0 * 1024 * 1024),
            opt.num_cpus, opt.ram_size / (1024.0 * 1024), arch_name);
    }

    int host_native_atomics = 0;
    cudaDeviceGetAttribute(&host_native_atomics, cudaDevAttrHostNativeAtomicSupported, 0);
    if (!opt.quiet) {
        fprintf(stderr, "  PCIe   : HostNativeAtomics=%d\n", host_native_atomics);
    }
    uint8_t*   d_ram  = nullptr;
    uint32_t*  d_fb   = nullptr;
    CpuState*  d_cpus = nullptr;
    CpuTlb*    d_tlbs = nullptr;
    VmState*   d_vm   = nullptr;
    HostBridge* h_bridge = nullptr;
    HostBridge* d_bridge = nullptr;

    CUDA_CHECK(cudaMalloc(&d_ram, opt.ram_size));
    CUDA_CHECK(cudaMemset(d_ram, 0, opt.ram_size));

    uint64_t fb_bytes = opt.enable_fb ? ((uint64_t)opt.fb_width * opt.fb_height * 4ULL) : 0ULL;
    if (fb_bytes > PHYS_FB_MAX_SIZE) fb_bytes = PHYS_FB_MAX_SIZE;
    if (fb_bytes > 0) {
        CUDA_CHECK(cudaMalloc(&d_fb, fb_bytes));
        CUDA_CHECK(cudaMemset(d_fb, 0, fb_bytes));
    }

    CUDA_CHECK(cudaMalloc(&d_cpus, sizeof(CpuState) * opt.num_cpus));
    CUDA_CHECK(cudaMemset(d_cpus, 0, sizeof(CpuState) * opt.num_cpus));

    CUDA_CHECK(cudaMalloc(&d_tlbs, sizeof(CpuTlb) * opt.num_cpus));
    CUDA_CHECK(cudaMemset(d_tlbs, 0, sizeof(CpuTlb) * opt.num_cpus));

    CUDA_CHECK(cudaHostAlloc(&h_bridge, sizeof(HostBridge), cudaHostAllocMapped));
    std::memset(h_bridge, 0, sizeof(HostBridge));
    CUDA_CHECK(cudaHostGetDevicePointer(&d_bridge, h_bridge, 0));

    // Set wall-clock base for Goldfish RTC
    auto now_sys = std::chrono::system_clock::now();
    h_bridge->rtc_boot_unix_ns = (uint64_t)std::chrono::duration_cast<std::chrono::nanoseconds>(
        now_sys.time_since_epoch()).count();
    h_bridge->fb_width  = opt.fb_width;
    h_bridge->fb_height = opt.fb_height;

    // Arch C / Arch D accelerator buffers
    PredecUop* d_uop_cache = nullptr;
    uint32_t*  d_hive_order = nullptr;
    uint32_t*  d_jit_bmap = nullptr;
    JitSlot*   d_jit_table = nullptr;
    uint32_t*  d_prof_counts = nullptr;

    size_t uop_entries = UOP_CACHE_SIZE;
    if (opt.arch == 'C' || opt.arch == 'D') {
        if (opt.num_cpus > 32u) {
            uint32_t np2 = 64u;
            while (np2 < opt.num_cpus && np2 < MAX_CPUS) np2 <<= 1;
            size_t need = (size_t)np2 * 4096ULL;
            if (need > uop_entries) uop_entries = need;
        }
        CUDA_CHECK(cudaMalloc(&d_uop_cache, sizeof(PredecUop) * uop_entries));
        CUDA_CHECK(cudaMemset(d_uop_cache, 0, sizeof(PredecUop) * uop_entries));
    }
    if (opt.arch == 'C' || opt.arch == 'D') {
        CUDA_CHECK(cudaMalloc(&d_hive_order, sizeof(uint32_t) * MAX_CPUS));
    }
    if (opt.arch == 'D') {
        size_t num_pages = (size_t)(opt.ram_size >> 12);
        size_t bmap_words = (num_pages + 31) / 32;
        CUDA_CHECK(cudaMalloc(&d_jit_bmap, bmap_words * sizeof(uint32_t)));
        CUDA_CHECK(cudaMemset(d_jit_bmap, 0, bmap_words * sizeof(uint32_t)));
        CUDA_CHECK(cudaMalloc(&d_jit_table, sizeof(JitSlot) * JIT_HASH_SIZE));
        CUDA_CHECK(cudaMemset(d_jit_table, 0, sizeof(JitSlot) * JIT_HASH_SIZE));
        CUDA_CHECK(cudaMalloc(&d_prof_counts, sizeof(uint32_t) * JIT_HASH_SIZE));
        CUDA_CHECK(cudaMemset(d_prof_counts, 0, sizeof(uint32_t) * JIT_HASH_SIZE));
    }

    // Initialize VirtIO host devices
    VirtioHostEngine virtio;
    virtio.init(h_bridge, d_ram, opt.ram_size);
    bool vio_present[NUM_VIRTIO_DEVS] = {};
    if (!opt.disk0_path.empty()) {
        if (!virtio.attach_block(0, opt.disk0_path, false, opt.ephemeral_disk)) return 1;
        vio_present[0] = true;
    }
    if (!opt.disk1_path.empty()) {
        if (!virtio.attach_block(1, opt.disk1_path, false, opt.ephemeral_disk)) return 1;
        vio_present[1] = true;
    }
    if (opt.enable_input && (!opt.kernel_path.empty() || loading_snapshot)) {
        virtio.enable_input_devices();
        vio_present[2] = true;
        vio_present[3] = true;
    }
    if (opt.enable_net && (!opt.kernel_path.empty() || loading_snapshot)) {
        virtio.enable_net_device();
        vio_present[4] = true;
    }

    // Thread-safe UART RX injector (shared by --send-cmd, --interactive, and Web Console)
    std::mutex uart_rx_mtx;
    auto push_uart_rx = [&](const uint8_t* bytes, size_t n) {
        if (n == 0) return;
        std::lock_guard<std::mutex> lk(uart_rx_mtx);
        uint32_t rx_tail = h_bridge->uart_rx_tail;
        uint32_t rx_head = __atomic_load_n(&h_bridge->uart_rx_head, __ATOMIC_ACQUIRE);
        size_t pushed = 0;
        for (size_t i = 0; i < n; ++i) {
            if ((rx_tail - rx_head) >= UART_RX_SIZE - 1) break;
            h_bridge->uart_rx_buf[rx_tail & (UART_RX_SIZE - 1)] = bytes[i];
            rx_tail++;
            pushed++;
        }
        if (pushed > 0) {
            __atomic_store_n(&h_bridge->uart_rx_tail, rx_tail, __ATOMIC_RELEASE);
            virtio.raise_host_irq(IRQ_UART);
        }
    };

    // Initialize Display Server (Zero-Copy NVENC Web Desktop + PNG + VNC)
    DisplayServer display;
    if (opt.enable_fb && d_fb) {
        display.init(h_bridge, &virtio, d_fb, opt.fb_width, opt.fb_height, opt.stream_fps, opt.stream_kbps);
        display.set_uart_rx_callback(push_uart_rx);
        if (opt.http_port > 0) display.start_http(opt.http_port, opt.http_bind, opt.http_token);
        if (opt.vnc_port  > 0) display.start_vnc(opt.vnc_port, opt.http_bind);
    }

    if (std::getenv("GPUVM_ENABLE_LINUX_RVV")) opt.enable_rvv = true;

    // Load guest binary (either Linux Image + auto-DTB, or Bare-Metal ELF64)
    std::vector<CpuState> h_cpus(opt.num_cpus);
    std::memset(h_cpus.data(), 0, sizeof(CpuState) * opt.num_cpus);
    const bool bare_elf_mode = (!loading_snapshot && opt.kernel_path.empty());
    const bool misa_has_v    = bare_elf_mode || opt.enable_rvv;
    for (uint32_t i = 0; i < opt.num_cpus; ++i) {
        h_cpus[i].hart_id    = i;
        h_cpus[i].stimecmp   = UINT64_MAX;
        h_cpus[i].misa       = (2ULL << 62) | (1ULL << 0) | (1ULL << 2) | (1ULL << 3)
                             | (1ULL << 5) | (1ULL << 8) | (1ULL << 12) | (1ULL << 18) | (1ULL << 20)
                             | (misa_has_v ? (1ULL << 21) : 0ULL);
        h_cpus[i].scounteren = 0x7ULL;
        h_cpus[i].mcounteren = 0x7ULL;
        uint64_t vs_init     = bare_elf_mode ? (1ULL << MSTATUS_VS_SHIFT) : 0ULL;
        h_cpus[i].sstatus    = MSTATUS_UXL_64 | (1ULL << MSTATUS_FS_SHIFT) | vs_init;
        h_cpus[i].mstatus    = MSTATUS_UXL_64 | MSTATUS_SXL_64 | (1ULL << MSTATUS_FS_SHIFT) | vs_init;
        h_cpus[i].vtype      = (1ULL << 63); // vill=1 on reset
        h_cpus[i].vl         = 0;
        h_cpus[i].vstart     = 0;
        h_cpus[i].vcsr       = 0;
        h_cpus[i].state      = HART_STOPPED;
    }

    bool linux_sbi_mode = false;
    if (loading_snapshot) {
        auto ts0 = std::chrono::steady_clock::now();
        linux_sbi_mode = (snap_hdr.linux_sbi_mode != 0);
        if (std::fread(h_cpus.data(), sizeof(CpuState), opt.num_cpus, snap_fp) != opt.num_cpus) {
            fprintf(stderr, "Truncated snapshot CPU state\n"); return 1;
        }
        for (uint32_t i = 0; i < opt.num_cpus; ++i) h_cpus[i].tlb_gen = 0;
        // Stream RAM directly into VRAM in 32 MiB chunks
        std::vector<uint8_t> chunk(32ULL * 1024 * 1024);
        uint64_t rem = opt.ram_size, off = 0;
        while (rem > 0) {
            size_t n = (size_t)std::min<uint64_t>(rem, chunk.size());
            if (std::fread(chunk.data(), 1, n, snap_fp) != n) {
                fprintf(stderr, "Truncated snapshot RAM\n"); return 1;
            }
            CUDA_CHECK(cudaMemcpy(d_ram + off, chunk.data(), n, cudaMemcpyHostToDevice));
            off += n; rem -= n;
        }
        if (fb_bytes > 0 && d_fb) {
            std::vector<uint8_t> fbbuf(fb_bytes);
            if (std::fread(fbbuf.data(), 1, fb_bytes, snap_fp) == fb_bytes) {
                CUDA_CHECK(cudaMemcpy(d_fb, fbbuf.data(), fb_bytes, cudaMemcpyHostToDevice));
            }
        }
        std::fclose(snap_fp); snap_fp = nullptr;
        // Restore VirtIO & UART state
        std::memcpy((void*)h_bridge->virtio, snap_hdr.virtio_regs, sizeof(snap_hdr.virtio_regs));
        for (uint32_t i = 0; i < NUM_VIRTIO_DEVS; ++i) {
            h_bridge->virtio_irq_raise_seq[i] = (snap_hdr.virtio_regs[i].interrupt_status != 0) ? 1u : 0u;
            h_bridge->virtio_irq_ack_seq[i] = 0u;
        }
        std::memcpy(virtio.last_avail, snap_hdr.virtio_last_avail, sizeof(snap_hdr.virtio_last_avail));
        h_bridge->uart_ier = snap_hdr.uart_ier;
        h_bridge->uart_lcr = snap_hdr.uart_lcr;
        h_bridge->uart_mcr = snap_hdr.uart_mcr;
        h_bridge->uart_scr = snap_hdr.uart_scr;
        double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - ts0).count();
        if (!opt.quiet) {
            fprintf(stderr, "[Snapshot] Restored %s (%u CPUs, %.0f MiB VRAM) in %.1f ms!\n",
                    opt.load_snapshot_path.c_str(), opt.num_cpus, opt.ram_size / (1024.0 * 1024.0), ms);
        }
    } else if (!opt.kernel_path.empty()) {
        linux_sbi_mode = true;
        std::vector<uint8_t> kimg;
        if (!load_file_bytes(opt.kernel_path, kimg)) {
            fprintf(stderr, "Failed to load kernel: %s\n", opt.kernel_path.c_str());
            return 1;
        }
        uint64_t kern_off = 0x00200000ULL; // 0x8020_0000 (standard RISC-V S-mode entry!)
        if (kern_off + kimg.size() > opt.ram_size) {
            fprintf(stderr, "Kernel too large for guest RAM\n");
            return 1;
        }
        CUDA_CHECK(cudaMemcpy(d_ram + kern_off, kimg.data(), kimg.size(), cudaMemcpyHostToDevice));

        // Optional initrd near top of RAM
        uint64_t initrd_start = 0, initrd_end = 0;
        if (!opt.initrd_path.empty()) {
            std::vector<uint8_t> ird;
            if (!load_file_bytes(opt.initrd_path, ird)) {
                fprintf(stderr, "Failed to load initrd: %s\n", opt.initrd_path.c_str());
                return 1;
            }
            uint64_t ird_off = (opt.ram_size - 16ULL * 1024 * 1024 - ird.size()) & ~0xFFFULL;
            CUDA_CHECK(cudaMemcpy(d_ram + ird_off, ird.data(), ird.size(), cudaMemcpyHostToDevice));
            initrd_start = PHYS_RAM_BASE + ird_off;
            initrd_end   = initrd_start + ird.size();
            if (!opt.quiet) {
                fprintf(stderr, "[Loader] Initrd: %.2f MiB @ 0x%llx\n",
                        ird.size() / (1024.0 * 1024.0), (unsigned long long)initrd_start);
            }
        }

        // Generate Dynamic FDT/DTB for opt.num_cpus CPUs!
        DtbConfig dcfg;
        dcfg.num_cpus     = opt.num_cpus;
        dcfg.ram_size     = opt.ram_size;
        dcfg.bootargs     = opt.cmdline;
        dcfg.initrd_start = initrd_start;
        dcfg.initrd_end   = initrd_end;
        dcfg.enable_fb    = opt.enable_fb;
        dcfg.fb_width     = opt.fb_width;
        dcfg.fb_height    = opt.fb_height;
        dcfg.enable_rvv   = opt.enable_rvv;
        for (uint32_t i = 0; i < NUM_VIRTIO_DEVS; ++i) dcfg.virtio_present[i] = vio_present[i];

        std::vector<uint8_t> dtb = generate_gpuvm_dtb(dcfg);
        uint64_t dtb_off = (opt.ram_size - 4ULL * 1024 * 1024) & ~0xFFFULL;
        if (dtb.size() > 4ULL * 1024 * 1024) {
            fprintf(stderr, "DTB exceeded 4 MiB\n"); return 1;
        }
        CUDA_CHECK(cudaMemcpy(d_ram + dtb_off, dtb.data(), dtb.size(), cudaMemcpyHostToDevice));
        uint64_t dtb_pa = PHYS_RAM_BASE + dtb_off;

        if (!opt.quiet) {
            fprintf(stderr, "[Loader] Kernel: %.2f MiB @ 0x%llx | Auto-DTB (%u CPUs): %.1f KiB @ 0x%llx\n",
                    kimg.size() / (1024.0 * 1024.0), (unsigned long long)(PHYS_RAM_BASE + kern_off),
                    opt.num_cpus, dtb.size() / 1024.0, (unsigned long long)dtb_pa);
        }

        // Boot Hart 0 in S-mode (per RISC-V Linux boot protocol: a0=hartid, a1=dtb_pa)
        h_cpus[0].pc    = PHYS_RAM_BASE + kern_off;
        h_cpus[0].priv  = PRIV_S;
        h_cpus[0].state = HART_RUNNING;
        h_cpus[0].x[10] = 0;
        h_cpus[0].x[11] = dtb_pa;
    } else {
        // Bare-metal RV64GC ELF64 loader (with CUDA SBI console + multi-core bare support)
        linux_sbi_mode = true; // Allows S-mode SBI ecall console & HSM hart_start from bare tests!
        std::vector<uint8_t> elf;
        if (!load_file_bytes(opt.elf_path, elf) || elf.size() < sizeof(Elf64_Ehdr)) {
            fprintf(stderr, "Failed to load ELF: %s\n", opt.elf_path.c_str());
            return 1;
        }
        const Elf64_Ehdr* eh = (const Elf64_Ehdr*)elf.data();
        if (std::memcmp(eh->e_ident, ELFMAG, SELFMAG) != 0 || eh->e_machine != EM_RISCV) {
            fprintf(stderr, "Not a valid RISC-V ELF64 binary: %s\n", opt.elf_path.c_str());
            return 1;
        }
        for (uint16_t i = 0; i < eh->e_phnum; ++i) {
            const Elf64_Phdr* ph = (const Elf64_Phdr*)(elf.data() + eh->e_phoff + i * eh->e_phentsize);
            if (ph->p_type != PT_LOAD) continue;
            uint64_t pa = ph->p_paddr ? ph->p_paddr : ph->p_vaddr;
            if (pa < PHYS_RAM_BASE || pa + ph->p_memsz > PHYS_RAM_BASE + opt.ram_size) {
                fprintf(stderr, "ELF segment 0x%llx outside guest RAM\n", (unsigned long long)pa);
                return 1;
            }
            if (ph->p_filesz > 0) {
                CUDA_CHECK(cudaMemcpy(d_ram + (pa - PHYS_RAM_BASE), elf.data() + ph->p_offset,
                                      ph->p_filesz, cudaMemcpyHostToDevice));
            }
        }
        uint32_t boot_cnt = opt.smp_bare ? opt.num_cpus : 1u;
        for (uint32_t h = 0; h < boot_cnt; ++h) {
            h_cpus[h].pc    = eh->e_entry;
            h_cpus[h].priv  = PRIV_S;
            h_cpus[h].state = HART_RUNNING;
            h_cpus[h].x[2]  = PHYS_RAM_BASE + opt.ram_size - 65536ULL * (h + 1); // 64KB stack/core
            h_cpus[h].x[10] = h;            // a0 = hart_id
            h_cpus[h].x[11] = opt.num_cpus; // a1 = num_cpus
        }
        if (!opt.quiet) {
            fprintf(stderr, "[Loader] ELF64 %s @ 0x%llx (%u harts active)\n",
                    opt.elf_path.c_str(), (unsigned long long)eh->e_entry, boot_cnt);
        }
    }

    CUDA_CHECK(cudaMemcpy(d_cpus, h_cpus.data(), sizeof(CpuState) * opt.num_cpus, cudaMemcpyHostToDevice));

    // Setup VmState in VRAM
    VmState h_vm{};
    h_vm.ram            = d_ram;
    h_vm.ram_size       = opt.ram_size;
    h_vm.fb             = d_fb;
    h_vm.fb_width       = opt.enable_fb ? opt.fb_width : 0;
    h_vm.fb_height      = opt.enable_fb ? opt.fb_height : 0;
    h_vm.cpus           = d_cpus;
    h_vm.tlbs           = d_tlbs;
    h_vm.bridge         = d_bridge;
    h_vm.num_cpus       = opt.num_cpus;
    h_vm.linux_sbi_mode = linux_sbi_mode ? 1u : 0u;
    h_vm.tlb_epoch      = 1u;
    h_vm.jit_epoch      = 1u;
    h_vm.uop_epoch      = 1u;
    h_vm.last_active_harts = opt.smp_bare ? opt.num_cpus : 1u;
    h_vm.uop_cache      = d_uop_cache;
    h_vm.hive_order     = d_hive_order;
    compute_uop_partition(opt.num_cpus, (uint32_t)uop_entries,
                          h_vm.uop_cache_mask, h_vm.uop_part_mask,
                          h_vm.uop_part_shift, h_vm.uop_tag_shift);
    h_vm.jit_page_bitmap = d_jit_bmap;
    h_vm.jit_table      = d_jit_table;
    h_vm.prof_counts    = d_prof_counts;
    h_vm.jit_hash_mask  = JIT_HASH_MASK;
    h_vm.jit_enabled    = (opt.arch == 'D') ? 1u : 0u;
    h_vm.jit_hot_thresh = opt.jit_thresh;
    h_vm.time_shift     = opt.time_shift;
    h_vm.time_warp_ticks = loading_snapshot ? snap_hdr.saved_time_ticks : 0;
    for (uint32_t i = 0; i < MAX_CPUS; ++i) h_vm.clint_mtimecmp[i] = UINT64_MAX;
    h_vm.running_mask[0] = 1ULL;

    // Wire GPU-resident GDDR6X VRAM VirtIO-Blk state into VmState
    for (int slot = 0; slot < 2; ++slot) {
        h_vm.blk_vram_ptr[slot]      = virtio.d_blk_vram[slot];
        h_vm.blk_vram_size[slot]     = virtio.d_blk_vram[slot] ? virtio.blk_size[slot] : 0ULL;
        h_vm.blk_readonly_gpu[slot]  = virtio.blk_readonly[slot] ? 1u : 0u;
        h_vm.blk_gpu_lock[slot]      = 0u;
        h_vm.blk_qsel[slot]          = h_bridge->virtio[slot].queue_sel;
        h_vm.blk_irq_num[slot]       = (slot == 0) ? IRQ_VIRTIO_BLK0 : IRQ_VIRTIO_BLK1;
        h_vm.blk_q0[slot]            = h_bridge->virtio[slot].q[0];
        h_vm.blk_dirty_gen[slot]     = virtio.d_blk_dirty_gen[slot];
        h_vm.blk_dirty_chunks[slot]  = virtio.blk_dirty_chunks[slot];
        h_vm.blk_last_avail[slot]    = loading_snapshot ? snap_hdr.virtio_last_avail[slot][0] : 0u;
        h_vm.blk_irq_raise_seq[slot] = loading_snapshot ? ((snap_hdr.virtio_regs[slot].interrupt_status != 0) ? 1u : 0u) : 0u;
        h_vm.blk_irq_ack_seq[slot]   = 0u;
    }

    if (loading_snapshot) {
        h_vm.tlb_epoch = snap_hdr.tlb_epoch + 1u;
        h_vm.jit_epoch = 1u;
        std::memcpy(h_vm.plic_priority,  snap_hdr.plic_priority,  sizeof(h_vm.plic_priority));
        std::memcpy(h_vm.plic_pending,   snap_hdr.plic_pending,   sizeof(h_vm.plic_pending));
        std::memcpy(h_vm.plic_claimed,   snap_hdr.plic_claimed,   sizeof(h_vm.plic_claimed));
        std::memcpy(h_vm.plic_enable,    snap_hdr.plic_enable,    sizeof(h_vm.plic_enable));
        std::memcpy(h_vm.plic_threshold, snap_hdr.plic_threshold, sizeof(h_vm.plic_threshold));
        std::memcpy(h_vm.clint_msip,     snap_hdr.clint_msip,     sizeof(h_vm.clint_msip));
        std::memcpy(h_vm.clint_mtimecmp, snap_hdr.clint_mtimecmp, sizeof(h_vm.clint_mtimecmp));
        std::memcpy(h_vm.running_mask,   snap_hdr.running_mask,   sizeof(h_vm.running_mask));
    }

    CUDA_CHECK(cudaMalloc(&d_vm, sizeof(VmState)));
    CUDA_CHECK(cudaMemcpy(d_vm, &h_vm, sizeof(VmState), cudaMemcpyHostToDevice));

    // Snapshot GPU hardware %globaltimer as guest time=0!
    kernel_init_timer_and_state<<<1, 1>>>(d_vm);
    CUDA_CHECK(cudaDeviceSynchronize());

    // Initialize pinned HostBridge control mirrors (zero-sync host reads!)
    uint32_t init_run = 0, init_wfi = 0;
    for (uint32_t i = 0; i < opt.num_cpus; ++i) {
        if (h_cpus[i].state == HART_RUNNING) init_run++;
        else if (h_cpus[i].state == HART_WFI) init_wfi++;
    }
    h_bridge->active_harts   = init_run;
    h_bridge->wfi_harts      = init_wfi;
    h_bridge->gpu_jit_epoch  = h_vm.jit_epoch;
    h_bridge->fb_need_bridge = 0u;
    h_bridge->jit_swap_ready = 0u;

    // Start Arch D Async RV64->PTX->SASS JIT Compiler if Arch D selected
    std::vector<uint32_t> h_jit_bmap;
    std::atomic<uint32_t> dma_smc_flag{0};
    Rv64PtxJit jit;
    if (opt.arch == 'D') {
        size_t bmap_words = ((opt.ram_size >> 12) + 31) / 32;
        h_jit_bmap.assign(bmap_words, 0u);
        virtio.attach_jit_smc(d_jit_bmap, h_jit_bmap.data(), &dma_smc_flag);
        jit.init(d_vm, d_ram, opt.ram_size, d_jit_table, d_jit_bmap, h_jit_bmap.data(), prop.major, prop.minor, opt.num_cpus, h_bridge);
    }

    // Console log file
    FILE* clog = nullptr;
    if (!opt.console_log.empty()) {
        clog = std::fopen(opt.console_log.c_str(), "wb");
    }

    // Optional raw terminal mode for --interactive
    termios orig_term{};
    bool term_raw = false;
    if (opt.interactive && isatty(STDIN_FILENO)) {
        tcgetattr(STDIN_FILENO, &orig_term);
        termios raw = orig_term;
        raw.c_lflag &= ~(ICANON | ECHO);
        tcsetattr(STDIN_FILENO, TCSANOW, &raw);
        term_raw = true;
    }

    // Dedicated non-blocking CUDA compute stream + Elastic SM-Cluster Core Boost controller
    // (Initialized before t_start so stream/event/pinned setup has zero guest wall-time impact!)
    cudaStream_t exec_stream = nullptr;
    CUDA_CHECK(cudaStreamCreateWithFlags(&exec_stream, cudaStreamNonBlocking));
    elastic_boost::ElasticBoostController eb_ctrl;
    if (opt.arch == 'D' && opt.num_cpus <= 48u) {
        eb_ctrl.init();
    }

    // Concurrent Host I/O Thread (UART TX/RX + VirtIO DMA + Hot-PC Queue + Display Sync!)
    std::atomic<bool> io_stop{false};
    std::atomic<bool> snap_triggered{false};
    std::string snap_tail;
    auto t_start = std::chrono::steady_clock::now();
    bool cmd_sent = opt.send_cmd.empty();
    auto last_fb_sync = t_start;
    auto last_shot    = t_start;

    std::thread io_thread([&]() {
        std::vector<uint64_t> hot_batch;
        hot_batch.reserve(256);

        while (!io_stop.load()) {
            bool did_work = false;

            // 1. Drain UART TX (GPU -> Host stdout + optional log)
            uint32_t tx_head = h_bridge->uart_tx_head;
            uint32_t tx_tail = __atomic_load_n(&h_bridge->uart_tx_tail, __ATOMIC_ACQUIRE);
            if (tx_head != tx_tail) {
                did_work = true;
                char tmp[1024];
                while (tx_head != tx_tail) {
                    size_t n = 0;
                    while (tx_head != tx_tail && n < sizeof(tmp)) {
                        tmp[n++] = (char)h_bridge->uart_tx_buf[tx_head & (UART_TX_SIZE - 1)];
                        tx_head++;
                    }
                    std::fwrite(tmp, 1, n, stdout);
                    if (clog) { std::fwrite(tmp, 1, n, clog); std::fflush(clog); }
                    if (opt.http_port > 0) display.on_uart_tx(tmp, n);
                    if (!opt.save_snapshot_path.empty() && !opt.snap_trigger.empty() && !snap_triggered.load()) {
                        snap_tail.append(tmp, n);
                        if (snap_tail.size() > 4096) snap_tail.erase(0, snap_tail.size() - 2048);
                        if (snap_tail.find(opt.snap_trigger) != std::string::npos) {
                            snap_triggered.store(true, std::memory_order_release);
                        }
                    }
                }
                std::fflush(stdout);
                __atomic_store_n(&h_bridge->uart_tx_head, tx_head, __ATOMIC_RELEASE);
            }

            // 2. Feed UART RX (from --send-cmd or interactive stdin)

            if (!cmd_sent) {
                double elapsed = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_start).count();
                if (elapsed >= opt.send_cmd_delay) {
                    std::string s = opt.send_cmd + "\n";
                    push_uart_rx((const uint8_t*)s.data(), s.size());
                    cmd_sent = true;
                }
            }

            if (opt.interactive) {
                pollfd pfd{STDIN_FILENO, POLLIN, 0};
                if (::poll(&pfd, 1, 0) > 0 && (pfd.revents & POLLIN)) {
                    uint8_t buf[64];
                    ssize_t r = ::read(STDIN_FILENO, buf, sizeof(buf));
                    if (r > 0) { push_uart_rx(buf, (size_t)r); did_work = true; }
                }
            }

            // 3. Poll VirtIO-Blk / Input / Net DMA over Stream 1
            virtio.poll();

            // 4. Drain Arch D Hot-Block PC Queue -> Async PTX Compiler (100% lossless over PCIe!)
            if (opt.arch == 'D') {
                uint32_t hq_head = h_bridge->hot_queue_head;
                uint32_t hq_tail = __atomic_load_n(&h_bridge->hot_queue_tail, __ATOMIC_ACQUIRE);
                if (hq_head != hq_tail) {
                    hot_batch.clear();
                    while (hq_head != hq_tail && hot_batch.size() < 256) {
                        uint64_t ppc = __atomic_load_n(&h_bridge->hot_queue_pcs[hq_head & (HOT_QUEUE_SIZE - 1)], __ATOMIC_ACQUIRE);
                        if (ppc == 0) break; // Wait for GPU PCIe store to land instead of dropping seed!
                        __atomic_store_n(&h_bridge->hot_queue_pcs[hq_head & (HOT_QUEUE_SIZE - 1)], 0ULL, __ATOMIC_RELEASE);
                        hot_batch.push_back(ppc);
                        hq_head++;
                    }
                    if (!hot_batch.empty()) {
                        __atomic_store_n(&h_bridge->hot_queue_head, hq_head, __ATOMIC_RELEASE);
                        jit.enqueue_hot_pcs(hot_batch.data(), hot_batch.size());
                        did_work = true;
                    }
                }
            }

            // 5. Sync VRAM framebuffer periodically for VNC/HTTP/Screenshot
            // (Force periodic sync every 0.5s since Direct-VRAM TLB writes bypass mmio_write!)
            auto now = std::chrono::steady_clock::now();
            if (opt.enable_fb && d_fb &&
                std::chrono::duration<double>(now - last_fb_sync).count() >= 0.5) {
                last_fb_sync = now;
                bool updated = display.sync_from_vram(true);
                if (updated && !opt.screenshot_path.empty() &&
                    std::chrono::duration<double>(now - last_shot).count() >= 2.0) {
                    last_shot = now;
                    display.save_png(opt.screenshot_path);
                }
            }

            if (!did_work) std::this_thread::sleep_for(std::chrono::microseconds(100));
        }
    });

    // ========================================================================
    // Main GPU Virtual Machine Execution Loop (Zero Unpinned cudaMemcpy!)
    // ========================================================================
    uint64_t slice_idx = 0;
    uint64_t cuda_launches = 0;
    uint64_t slow_bridge_launches = 0;
    bool     prev_counted_harts = false;
    uint32_t last_active_run = init_run ? init_run : 1u;
    uint32_t cur_time_shift  = opt.time_shift;
    uint32_t cnt_threads = (opt.num_cpus <= 32u) ? 32u : 256u;
    auto last_stats_t = t_start;
    uint64_t last_total_insts = 0;
    uint32_t prev_exc[16] = {};
    uint32_t prev_irq[16] = {};
    uint32_t prev_sys[512] = {};

    while (!g_sigint.load()) {
        if (__atomic_load_n(&h_bridge->shutdown_flag, __ATOMIC_ACQUIRE) != 0) break;
        if (snap_triggered.load(std::memory_order_acquire)) {
            __atomic_store_n(&h_bridge->force_exit, 1u, __ATOMIC_RELEASE);
            break;
        }

        double elapsed = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_start).count();
        if (opt.timeout_sec > 0.0 && elapsed >= opt.timeout_sec) {
            __atomic_store_n(&h_bridge->force_exit, 1u, __ATOMIC_RELEASE);
            break;
        }

        // O(1) Pinned Read of active/WFI harts (updated at end of previous slice — ZERO cudaMemcpy!)
        if (slice_idx > 0 && (prev_counted_harts || (slice_idx & 7u) == 0 || last_active_run == 0)) {
            uint32_t rcnt = __atomic_load_n(&h_bridge->active_harts, __ATOMIC_ACQUIRE);
            uint32_t wcnt = __atomic_load_n(&h_bridge->wfi_harts, __ATOMIC_ACQUIRE);
            last_active_run = rcnt;

            // Monotonic adaptive time_shift for high-core-count SMP (>64 CPUs) to prevent HZ=100 timer livelock
            if (linux_sbi_mode && opt.num_cpus > 64u && !opt.time_shift_explicit) {
                uint32_t online_harts = rcnt + wcnt;
                uint32_t want_shift   = opt.time_shift;
                if (online_harts > 1024u)      want_shift = std::max(want_shift, 15u);
                else if (online_harts > 384u)  want_shift = std::max(want_shift, 14u);
                else if (online_harts > 128u)  want_shift = std::max(want_shift, 13u);
                else if (online_harts > 32u)   want_shift = std::max(want_shift, 12u);
                if (want_shift > cur_time_shift) {
                    eb_ctrl.pause(d_vm, exec_stream);
                    kernel_update_time_shift<<<1, 1, 0, exec_stream>>>(d_vm, want_shift);
                    cuda_launches++;
                    cur_time_shift = want_shift;
                }
            }

            // If ALL cores are asleep in WFI, fast-forward virtual time to earliest timer
            // (after a tiny 500us breath so async host VirtIO/UART IRQs can also arrive!)
            if (rcnt == 0 && wcnt > 0) {
                eb_ctrl.pause(d_vm, exec_stream);
                std::this_thread::sleep_for(std::chrono::microseconds(500));
                kernel_wfi_time_warp<<<1, 256, 0, exec_stream>>>(d_vm);
                cuda_launches++;
            } else if (rcnt == 0 && wcnt == 0) {
                // All harts stopped/halted!
                break;
            }
        }

        bool ran_megakernel = false;
        if (opt.arch == 'A') {
            launch_arch_a(d_vm, opt.num_cpus, opt.slice_steps, exec_stream);
            cuda_launches++;
        } else if (opt.arch == 'B') {
            launch_arch_b(d_vm, opt.num_cpus, opt.slice_steps, exec_stream);
            cuda_launches++;
        } else if (opt.arch == 'C') {
            launch_arch_c(d_vm, opt.num_cpus, opt.slice_steps, exec_stream);
            cuda_launches++;
        } else {
            // Arch D: Adaptive MIMD <-> SIMT Hive-Mind Native Ampere SASS JIT!
            // Only run slow_bridge when explicitly requested by GPU (fb_need_bridge != 0)!
            if (__atomic_exchange_n(&h_bridge->fb_need_bridge, 0u, __ATOMIC_ACQ_REL) != 0) {
                launch_arch_d_slow_bridge(d_vm, opt.num_cpus, exec_stream);
                cuda_launches++;
                slow_bridge_launches++;
                CUDA_CHECK(cudaStreamSynchronize(exec_stream));
                if (__atomic_load_n(&h_bridge->shutdown_flag, __ATOMIC_ACQUIRE) != 0) break;
            }

            // O(1) Pinned Read of gpu_jit_epoch (ZERO unpinned cudaMemcpy!)
            uint32_t cur_jep = __atomic_load_n(&h_bridge->gpu_jit_epoch, __ATOMIC_ACQUIRE);
            if (dma_smc_flag.exchange(0u, std::memory_order_acq_rel) != 0) {
                cur_jep++;
                __atomic_store_n(&h_bridge->gpu_jit_epoch, cur_jep, __ATOMIC_RELEASE);
                CUDA_CHECK(cudaMemcpyAsync(&d_vm->jit_epoch, (const void*)&h_bridge->gpu_jit_epoch, 4, cudaMemcpyHostToDevice, exec_stream));
            }
            jit.poll_swap(cur_jep, exec_stream);

            // MIMD-1 (1 vCPU/warp across 82 SMs) beats packed SIMT-32
            // by 4.5x-25x on branchy/divergent workloads (BVH, branchy OS, Linux SMP)!
            // Only engage SIMT-32 when >2048 vCPUs are simultaneously active.
            bool use_simt = (last_active_run > 2048);
            bool eb_uop_coh = (jit.active_blocks > 0) || is_arch_d_v2_ready();
            eb_ctrl.ensure_running(d_vm, opt.num_cpus, use_simt, eb_uop_coh, exec_stream);
            if (jit.active_blocks > 0) {
                if (use_simt) {
                    launch_arch_d_compact(d_vm, exec_stream);
                    cuda_launches++;
                    uint32_t fb_steps  = 4096u;
                    uint32_t jit_steps = (last_active_run <= 1) ? 5000000u
                                       : (linux_sbi_mode ? 100000u : 2000000u);
                    for (int w = 0; w < 2; ++w) {
                        jit.launch(opt.num_cpus, jit_steps, true, exec_stream);
                        launch_arch_d_fallback(d_vm, opt.num_cpus, fb_steps, true, exec_stream, true);
                        cuda_launches += 3;
                    }
                } else if (jit.is_megakernel_active()) {
                    // Persistent Full-System GPU Megakernel: ONE launch per slice!
                    uint32_t mega_steps = (last_active_run <= 1 && !linux_sbi_mode) ? 20000000u
                                        : (linux_sbi_mode ? 2000000u : 5000000u);
                    jit.launch(opt.num_cpus, mega_steps, false, exec_stream);
                    cuda_launches++;
                    ran_megakernel = true;
                } else {
                    // Opt-out (GPUVM_NO_MEGAKERNEL=1): Legacy separate-kernel path
                    uint32_t fb_steps  = 4096u;
                    uint32_t jit_steps = (last_active_run <= 1) ? 5000000u
                                       : (linux_sbi_mode ? 100000u : 2000000u);
                    for (int w = 0; w < 4; ++w) {
                        jit.launch(opt.num_cpus, jit_steps, false, exec_stream);
                        launch_arch_d_fallback(d_vm, opt.num_cpus, fb_steps, false, exec_stream, true);
                        cuda_launches += 3;
                        slow_bridge_launches++;
                    }
                }
            } else {
                // Fast 4,096-step initial warmup, then full slice_steps with <0.5ms jit_swap_ready exit!
                if (use_simt) {
                    launch_arch_d_compact(d_vm, exec_stream);
                    cuda_launches++;
                }
                uint32_t warm_steps = (slice_idx < 4) ? std::min<uint32_t>(opt.slice_steps, 4096u)
                                                      : std::min<uint32_t>(opt.slice_steps, 50000u);
                launch_arch_d_fallback(d_vm, opt.num_cpus, warm_steps, use_simt, exec_stream, false);
                cuda_launches++;
            }
        }

        // Piggyback kernel_count_running before the single end-of-slice sync!
        prev_counted_harts = (((slice_idx + 1u) & 7u) == 0 || last_active_run == 0 || ran_megakernel);
        if (prev_counted_harts) {
            kernel_count_running<<<1, cnt_threads, 0, exec_stream>>>(d_vm);
            cuda_launches++;
        }

        CUDA_CHECK(cudaStreamSynchronize(exec_stream));
        slice_idx++;

        if (opt.stats_live) {
            auto now = std::chrono::steady_clock::now();
            double dt = std::chrono::duration<double>(now - last_stats_t).count();
            if (dt >= 2.0) {
                CUDA_CHECK(cudaMemcpy(h_cpus.data(), d_cpus, sizeof(CpuState) * opt.num_cpus, cudaMemcpyDeviceToHost));
                uint64_t tot = 0, jit_i = 0, traps_tot = 0;
                uint32_t run_c = 0, wfi_c = 0;
                uint64_t act_pc = h_cpus[0].pc;
                uint32_t act_priv = h_cpus[0].priv;
                bool found_act = false;
                for (uint32_t i = 0; i < opt.num_cpus; ++i) {
                    tot += h_cpus[i].instret;
                    jit_i += h_cpus[i].jit_insts;
                    traps_tot += h_cpus[i].traps;
                    if (h_cpus[i].state == HART_RUNNING) {
                        run_c++;
                        if (!found_act) { act_pc = h_cpus[i].pc; act_priv = h_cpus[i].priv; found_act = true; }
                    } else if (h_cpus[i].state == HART_WFI) wfi_c++;
                }
                uint32_t jep_dbg = 0;
                cudaMemcpy(&jep_dbg, &d_vm->jit_epoch, 4, cudaMemcpyDeviceToHost);
                uint32_t cur_exc[16] = {}, cur_irq[16] = {}, cur_sys[512] = {};
                uint64_t d_scause = 0, d_sepc = 0, d_stval = 0;
                char d_path[96] = {};
                cudaMemcpy(cur_exc, d_vm->diag_exc_cnt, sizeof(cur_exc), cudaMemcpyDeviceToHost);
                cudaMemcpy(cur_irq, d_vm->diag_irq_cnt, sizeof(cur_irq), cudaMemcpyDeviceToHost);
                cudaMemcpy(cur_sys, d_vm->diag_sys_cnt, sizeof(cur_sys), cudaMemcpyDeviceToHost);
                cudaMemcpy(&d_scause, &d_vm->diag_last_scause, 8, cudaMemcpyDeviceToHost);
                cudaMemcpy(&d_sepc,   &d_vm->diag_last_sepc,   8, cudaMemcpyDeviceToHost);
                cudaMemcpy(&d_stval,  &d_vm->diag_last_stval,  8, cudaMemcpyDeviceToHost);
                cudaMemcpy(d_path,    d_vm->diag_last_path,    sizeof(d_path), cudaMemcpyDeviceToHost);
                d_path[95] = '\0';
                // Find top 2 syscalls in this 2s window
                uint32_t top_nr[2] = {0, 0}, top_v[2] = {0, 0};
                for (uint32_t s = 0; s < 512; ++s) {
                    uint32_t dv = cur_sys[s] - prev_sys[s];
                    prev_sys[s] = cur_sys[s];
                    if (dv > top_v[0]) { top_v[1] = top_v[0]; top_nr[1] = top_nr[0]; top_v[0] = dv; top_nr[0] = s; }
                    else if (dv > top_v[1]) { top_v[1] = dv; top_nr[1] = s; }
                }
                uint32_t d_ecall = cur_exc[8]  - prev_exc[8];
                uint32_t d_pgfi  = cur_exc[12] - prev_exc[12];
                uint32_t d_pgfl  = cur_exc[13] - prev_exc[13];
                uint32_t d_pgfs  = cur_exc[15] - prev_exc[15];
                uint32_t d_ill   = cur_exc[2]  - prev_exc[2];
                uint32_t d_stip  = cur_irq[5]  - prev_irq[5];
                uint32_t d_seip  = cur_irq[9]  - prev_irq[9];
                uint32_t d_ssip  = cur_irq[1]  - prev_irq[1];
                std::memcpy(prev_exc, cur_exc, sizeof(cur_exc));
                std::memcpy(prev_irq, cur_irq, sizeof(cur_irq));
                uint32_t plic_p0 = 0, plic_c0 = 0;
                cudaMemcpy(&plic_p0, &d_vm->plic_pending[0], 4, cudaMemcpyDeviceToHost);
                cudaMemcpy(&plic_c0, &d_vm->plic_claimed[0], 4, cudaMemcpyDeviceToHost);
                uint64_t gpu_rd0 = 0;
                uint32_t vio0_ist = (uint32_t)(h_bridge->virtio_irq_raise_seq[0] != h_bridge->virtio_irq_ack_seq[0]);
                if (virtio.d_blk_vram[0]) {
                    uint32_t rseq0 = 0, aseq0 = 0;
                    cudaMemcpy(&gpu_rd0, &d_vm->blk_gpu_reads[0], 8, cudaMemcpyDeviceToHost);
                    cudaMemcpy(&rseq0, &d_vm->blk_irq_raise_seq[0], 4, cudaMemcpyDeviceToHost);
                    cudaMemcpy(&aseq0, &d_vm->blk_irq_ack_seq[0], 4, cudaMemcpyDeviceToHost);
                    vio0_ist = (rseq0 != aseq0) ? 1u : 0u;
                }
                double mips = (tot - last_total_insts) / (dt * 1e6);
                fprintf(stderr, "\n[Stats t=%.1fs] Arch=%c | Active=%u WFI=%u/%u | Speed=%.1f MIPS (%.2f GIPS) | Total=%.2fM | JIT=%.1f%% (%u blks, traps=%llu, pc=0x%llx p%u)\n"
                        "  [TrapDiag] ecall=%u pgf(I=%u,L=%u,S=%u) ill=%u | irq(T=%u,E=%u,I=%u) | top_sys=#%u(%u),#%u(%u) | vio0(rd=%llu,ist=%u) plic(p=0x%x,c=0x%x) | last(c=%llu,epc=0x%llx,tval=0x%llx) path='%s'\n",
                        std::chrono::duration<double>(now - t_start).count(),
                        opt.arch, run_c, wfi_c, opt.num_cpus, mips, mips / 1000.0,
                        tot / 1e6, tot ? (100.0 * jit_i / tot) : 0.0, jit.active_blocks,
                        (unsigned long long)traps_tot, (unsigned long long)act_pc, act_priv,
                        d_ecall, d_pgfi, d_pgfl, d_pgfs, d_ill, d_stip, d_seip, d_ssip,
                        top_nr[0], top_v[0], top_nr[1], top_v[1],
                        (unsigned long long)(virtio.blk_reads + gpu_rd0),
                        vio0_ist,
                        plic_p0, plic_c0,
                        (unsigned long long)d_scause, (unsigned long long)d_sepc, (unsigned long long)d_stval, d_path);
                last_stats_t = now;
                last_total_insts = tot;
            }
        }
    }

    auto t_end = std::chrono::steady_clock::now();
    double wall_s = std::chrono::duration<double>(t_end - t_start).count();

    // Final framebuffer capture if requested
    if (!opt.screenshot_path.empty() && opt.enable_fb && d_fb) {
        display.save_png(opt.screenshot_path);
    }

    // Drain final UART output & shut down background threads cleanly
    std::this_thread::sleep_for(std::chrono::milliseconds(50));
    io_stop.store(true);
    if (io_thread.joinable()) io_thread.join();

    // Drain Elastic SM-Cluster Boost stream cleanly before snapshot / telemetry / cleanup!
    uint64_t eb_launches = eb_ctrl.launches;
    eb_ctrl.shutdown(d_vm, exec_stream);

    // Save instant-restore VM snapshot if requested!
    if (!opt.save_snapshot_path.empty() &&
        (snap_triggered.load() || opt.snap_trigger.empty())) {
        auto ts0 = std::chrono::steady_clock::now();
        uint64_t* d_gt = nullptr;
        uint64_t h_gt = 0;
        CUDA_CHECK(cudaMalloc(&d_gt, 8));
        kernel_read_guest_time<<<1, 1>>>(d_vm, d_gt);
        CUDA_CHECK(cudaDeviceSynchronize());
        CUDA_CHECK(cudaMemcpy(&h_gt, d_gt, 8, cudaMemcpyDeviceToHost));
        cudaFree(d_gt);

        VmState vm_now{};
        CUDA_CHECK(cudaMemcpy(&vm_now, d_vm, sizeof(VmState), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(h_cpus.data(), d_cpus, sizeof(CpuState) * opt.num_cpus, cudaMemcpyDeviceToHost));

        VmSnapshotHeader hdr{};
        hdr.magic            = VM_SNAPSHOT_MAGIC;
        hdr.num_cpus         = opt.num_cpus;
        hdr.linux_sbi_mode   = linux_sbi_mode ? 1u : 0u;
        hdr.ram_size         = opt.ram_size;
        hdr.fb_width         = opt.enable_fb ? opt.fb_width : 0u;
        hdr.fb_height        = opt.enable_fb ? opt.fb_height : 0u;
        hdr.tlb_epoch        = vm_now.tlb_epoch;
        hdr.jit_epoch        = vm_now.jit_epoch;
        hdr.time_shift       = vm_now.time_shift;
        hdr.saved_time_ticks = h_gt;
        std::memcpy(hdr.plic_priority,  vm_now.plic_priority,  sizeof(hdr.plic_priority));
        std::memcpy(hdr.plic_pending,   vm_now.plic_pending,   sizeof(hdr.plic_pending));
        std::memcpy(hdr.plic_claimed,   vm_now.plic_claimed,   sizeof(hdr.plic_claimed));
        std::memcpy(hdr.plic_enable,    vm_now.plic_enable,    sizeof(hdr.plic_enable));
        std::memcpy(hdr.plic_threshold, vm_now.plic_threshold, sizeof(hdr.plic_threshold));
        std::memcpy(hdr.clint_msip,     vm_now.clint_msip,     sizeof(hdr.clint_msip));
        std::memcpy(hdr.clint_mtimecmp, vm_now.clint_mtimecmp, sizeof(hdr.clint_mtimecmp));
        std::memcpy(hdr.running_mask,   vm_now.running_mask,   sizeof(hdr.running_mask));
        std::memcpy(hdr.virtio_regs,    (const void*)h_bridge->virtio, sizeof(hdr.virtio_regs));
        for (uint32_t i = 0; i < NUM_VIRTIO_DEVS; ++i) {
            hdr.virtio_regs[i].interrupt_status =
                (h_bridge->virtio_irq_raise_seq[i] != h_bridge->virtio_irq_ack_seq[i]) ? 1u : 0u;
        }
        std::memcpy(hdr.virtio_last_avail, virtio.last_avail, sizeof(hdr.virtio_last_avail));
        for (int s = 0; s < 2; ++s) {
            if (virtio.d_blk_vram[s]) {
                if (!virtio.blk_readonly[s]) virtio.flush_vram_dirty(s, true);
                hdr.virtio_regs[s].q[0] = vm_now.blk_q0[s];
                hdr.virtio_regs[s].interrupt_status =
                    (vm_now.blk_irq_raise_seq[s] != vm_now.blk_irq_ack_seq[s]) ? 1u : 0u;
                hdr.virtio_last_avail[s][0] = (uint16_t)(vm_now.blk_last_avail[s] & 0xFFFFu);
            }
        }
        hdr.uart_ier = h_bridge->uart_ier;
        hdr.uart_lcr = h_bridge->uart_lcr;
        hdr.uart_mcr = h_bridge->uart_mcr;
        hdr.uart_scr = h_bridge->uart_scr;

        FILE* fp = std::fopen(opt.save_snapshot_path.c_str(), "wb");
        if (fp) {
            std::fwrite(&hdr, sizeof(hdr), 1, fp);
            std::fwrite(h_cpus.data(), sizeof(CpuState), opt.num_cpus, fp);
            std::vector<uint8_t> chunk(32ULL * 1024 * 1024);
            uint64_t rem = opt.ram_size, off = 0;
            while (rem > 0) {
                size_t n = (size_t)std::min<uint64_t>(rem, chunk.size());
                CUDA_CHECK(cudaMemcpy(chunk.data(), d_ram + off, n, cudaMemcpyDeviceToHost));
                std::fwrite(chunk.data(), 1, n, fp);
                off += n; rem -= n;
            }
            if (fb_bytes > 0 && d_fb) {
                std::vector<uint8_t> fbbuf(fb_bytes);
                CUDA_CHECK(cudaMemcpy(fbbuf.data(), d_fb, fb_bytes, cudaMemcpyDeviceToHost));
                std::fwrite(fbbuf.data(), 1, fb_bytes, fp);
            }
            std::fclose(fp);
            double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - ts0).count();
            fprintf(stderr, "[Snapshot] Saved %s (%.0f MiB) in %.1f ms!\n",
                    opt.save_snapshot_path.c_str(), opt.ram_size / (1024.0 * 1024.0), ms);
        } else {
            fprintf(stderr, "[Snapshot] Failed to write %s\n", opt.save_snapshot_path.c_str());
        }
    }

    // Print final summary telemetry
    CUDA_CHECK(cudaMemcpy(h_cpus.data(), d_cpus, sizeof(CpuState) * opt.num_cpus, cudaMemcpyDeviceToHost));
    uint64_t total_insts = 0, total_jit = 0, total_traps = 0, total_thit = 0, total_tmiss = 0;
    uint32_t ever_started = 0;
    for (uint32_t i = 0; i < opt.num_cpus; ++i) {
        total_insts += h_cpus[i].instret;
        total_jit   += h_cpus[i].jit_insts;
        total_traps += h_cpus[i].traps;
        total_thit  += h_cpus[i].tlb_hits;
        total_tmiss += h_cpus[i].tlb_misses;
        if (h_cpus[i].instret > 0) ever_started++;
    }

    if (!opt.quiet) {
        uint64_t gpu_blk_reads[2] = {}, gpu_blk_writes[2] = {}, gpu_blk_bytes[2] = {};
        cudaMemcpy(gpu_blk_reads,  d_vm->blk_gpu_reads,    sizeof(gpu_blk_reads),  cudaMemcpyDeviceToHost);
        cudaMemcpy(gpu_blk_writes, d_vm->blk_gpu_writes,   sizeof(gpu_blk_writes), cudaMemcpyDeviceToHost);
        cudaMemcpy(gpu_blk_bytes,  d_vm->blk_gpu_bytes_io, sizeof(gpu_blk_bytes),  cudaMemcpyDeviceToHost);
        uint64_t tot_blk_reads  = virtio.blk_reads    + gpu_blk_reads[0]  + gpu_blk_reads[1];
        uint64_t tot_blk_writes = virtio.blk_writes   + gpu_blk_writes[0] + gpu_blk_writes[1];
        uint64_t tot_blk_bytes  = virtio.blk_bytes_io + gpu_blk_bytes[0]  + gpu_blk_bytes[1];
        bool any_vram_blk = (virtio.d_blk_vram[0] != nullptr || virtio.d_blk_vram[1] != nullptr);
        double mips = wall_s > 0 ? (total_insts / (wall_s * 1e6)) : 0.0;
        double tlb_rate = (total_thit + total_tmiss) ? (100.0 * total_thit / (total_thit + total_tmiss)) : 100.0;
        uint64_t eb_uops = 0, eb_ptes = 0, eb_l2 = 0;
        if (eb_launches > 0) {
            cudaMemcpy(&eb_uops, &d_vm->boost_uops_filled,   8, cudaMemcpyDeviceToHost);
            cudaMemcpy(&eb_ptes, &d_vm->boost_ptes_warmed,   8, cudaMemcpyDeviceToHost);
            cudaMemcpy(&eb_l2,   &d_vm->boost_l2_prefetches, 8, cudaMemcpyDeviceToHost);
        }
        fprintf(stderr,
            "\n==================== gpuvm Summary (Arch %c) ====================\n"
            "  Wall time       : %.3f s (shutdown=%u, code=%u)\n"
            "  Cores active    : %u / %u started\n"
            "  Instructions    : %llu (%.2f M) -> %.2f MIPS (%.3f GIPS)\n"
            "  Native SASS JIT : %llu insts (%.1f%%) | %u blocks | %llu compiles (%.1f ms)\n"
            "  TLB hit rate    : %.2f%% (%llu hits / %llu misses) | Traps: %llu\n"
            "  CUDA launches   : %llu total (%llu slow_bridge, %llu slices)%s\n"
            "  VirtIO-Blk I/O  : %llu reads, %llu writes (%.2f MiB)%s\n",
            opt.arch, wall_s, h_bridge->shutdown_flag, h_bridge->shutdown_code,
            ever_started, opt.num_cpus,
            (unsigned long long)total_insts, total_insts / 1e6, mips, mips / 1000.0,
            (unsigned long long)total_jit, total_insts ? (100.0 * total_jit / total_insts) : 0.0,
            jit.active_blocks, (unsigned long long)jit.total_compiles.load(), jit.total_compile_ms.load(),
            tlb_rate, (unsigned long long)total_thit, (unsigned long long)total_tmiss,
            (unsigned long long)total_traps,
            (unsigned long long)cuda_launches, (unsigned long long)slow_bridge_launches,
            (unsigned long long)slice_idx, jit.is_megakernel_active() ? " [MEGAKERNEL]" : "",
            (unsigned long long)tot_blk_reads, (unsigned long long)tot_blk_writes,
            tot_blk_bytes / (1024.0 * 1024.0),
            any_vram_blk ? " [GDDR6X VRAM]" : " [Host PCIe]");
        if (eb_launches > 0) {
            fprintf(stderr,
                "  Elastic Boost   : %llu bursts | %llu uops pre-decoded | %llu PTEs walked | %llu L2 prefetches\n",
                (unsigned long long)eb_launches, (unsigned long long)eb_uops,
                (unsigned long long)eb_ptes, (unsigned long long)eb_l2);
        }
        fprintf(stderr, "================================================================\n");
    }

    if (term_raw) tcsetattr(STDIN_FILENO, TCSANOW, &orig_term);
    if (clog) std::fclose(clog);
    if (opt.arch == 'D') jit.shutdown();
    display.shutdown();
    virtio.shutdown();
    cudaStreamDestroy(exec_stream);
    cudaFree(d_vm);
    cudaFree(d_cpus);
    cudaFree(d_tlbs);
    if (d_uop_cache) cudaFree(d_uop_cache);
    if (d_hive_order) cudaFree(d_hive_order);
    if (d_jit_bmap) cudaFree(d_jit_bmap);
    if (d_jit_table) cudaFree(d_jit_table);
    if (d_prof_counts) cudaFree(d_prof_counts);
    if (d_fb) cudaFree(d_fb);
    cudaFree(d_ram);
    int exit_code = (int)h_bridge->shutdown_code;
    cudaFreeHost(h_bridge);
    return exit_code;
}
