#include "common.cuh"
#include "cow_block.hpp"
#include "dtb_gen.hpp"
#include "jit_rv64_ptx.hpp"
#include "apex_elastic_boost.hpp"
#include "virtio_host.hpp"
#include "display_server.hpp"
#include "web_ui.hpp"

#include <cuda.h>
#include <cuda_runtime.h>
#include <elf.h>

#include <algorithm>
#include <atomic>
#include <cctype>
#include <cerrno>
#include <chrono>
#include <condition_variable>
#include <csignal>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <fstream>
#include <memory>
#include <mutex>
#include <shared_mutex>
#include <sstream>
#include <string>
#include <thread>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include <arpa/inet.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <poll.h>
#include <sys/resource.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <unistd.h>

namespace gpuvm {

// Execution engine launchers (defined in engine_arch_d.cu)
void init_arch_d_fallback_async();
bool is_arch_d_v2_ready();
void launch_arch_d_compact(VmState* d_vm, cudaStream_t stream);
void launch_arch_d_slow_bridge(VmState* d_vm, uint32_t num_cpus, cudaStream_t stream);
void launch_arch_d_fallback(VmState* d_vm, uint32_t num_cpus, uint32_t max_steps,
                            bool simt_mode, cudaStream_t stream, bool run_inline_bridge = true);

namespace daemon {

// ============================================================================
// GPU Helper Kernels (Identical semantics & snapshot layout to main.cu)
// ============================================================================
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

// Binary-compatible with main.cu VmSnapshotHeader!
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

// ============================================================================
// Lightweight Zero-Dependency JSON Parser & Helpers
// ============================================================================
static std::string json_esc(const std::string& s) {
    return ws_crypto::json_escape(s.data(), s.size());
}

struct JsonObj {
    std::unordered_map<std::string, std::string> strings;
    std::unordered_map<std::string, int64_t>     ints;
    std::unordered_map<std::string, double>      nums;
    std::unordered_map<std::string, bool>        bools;

    bool has_str(const std::string& k) const  { return strings.count(k) != 0; }
    bool has_int(const std::string& k) const  { return ints.count(k) != 0; }
    bool has_bool(const std::string& k) const { return bools.count(k) != 0; }

    std::string get_str(const std::string& k, const std::string& def = "") const {
        auto it = strings.find(k);
        return (it != strings.end()) ? it->second : def;
    }
    int64_t get_int(const std::string& k, int64_t def = 0) const {
        auto it = ints.find(k);
        return (it != ints.end()) ? it->second : def;
    }
    uint64_t get_u64(const std::string& k, uint64_t def = 0) const {
        auto it = ints.find(k);
        return (it != ints.end() && it->second >= 0) ? (uint64_t)it->second : def;
    }
    double get_num(const std::string& k, double def = 0.0) const {
        auto it = nums.find(k);
        return (it != nums.end()) ? it->second : def;
    }
};

static bool parse_json_object(const std::string& s, JsonObj& out) {
    size_t i = 0, n = s.size();
    auto skip_ws = [&]() {
        while (i < n && (s[i] == ' ' || s[i] == '\t' || s[i] == '\r' || s[i] == '\n')) ++i;
    };
    auto parse_str = [&](std::string& dst) -> bool {
        if (i >= n || s[i] != '"') return false;
        ++i;
        dst.clear();
        while (i < n) {
            char c = s[i++];
            if (c == '"') return true;
            if (c == '\\' && i < n) {
                char e = s[i++];
                if (e == '"') dst.push_back('"');
                else if (e == '\\') dst.push_back('\\');
                else if (e == '/') dst.push_back('/');
                else if (e == 'b') dst.push_back('\b');
                else if (e == 'f') dst.push_back('\f');
                else if (e == 'n') dst.push_back('\n');
                else if (e == 'r') dst.push_back('\r');
                else if (e == 't') dst.push_back('\t');
                else if (e == 'u' && i + 4 <= n) {
                    unsigned val = 0;
                    std::sscanf(s.c_str() + i, "%4x", &val);
                    dst.push_back((char)(val & 0xFFu));
                    i += 4;
                } else {
                    dst.push_back(e);
                }
            } else {
                dst.push_back(c);
            }
        }
        return false;
    };

    skip_ws();
    if (i >= n || s[i] != '{') return false;
    ++i;
    skip_ws();
    if (i < n && s[i] == '}') return true;

    while (i < n) {
        skip_ws();
        std::string key;
        if (!parse_str(key)) return false;
        skip_ws();
        if (i >= n || s[i] != ':') return false;
        ++i;
        skip_ws();
        if (i >= n) return false;

        if (s[i] == '"') {
            std::string val;
            if (!parse_str(val)) return false;
            out.strings[key] = std::move(val);
        } else if (s.compare(i, 4, "true") == 0) {
            out.bools[key] = true;
            i += 4;
        } else if (s.compare(i, 5, "false") == 0) {
            out.bools[key] = false;
            i += 5;
        } else if (s.compare(i, 4, "null") == 0) {
            i += 4;
        } else if (s[i] == '-' || std::isdigit((unsigned char)s[i])) {
            size_t start = i;
            if (s[i] == '-') ++i;
            bool is_float = false;
            while (i < n && (std::isdigit((unsigned char)s[i]) || s[i] == '.' || s[i] == 'e' || s[i] == 'E' || s[i] == '+' || s[i] == '-')) {
                if (s[i] == '.' || s[i] == 'e' || s[i] == 'E') is_float = true;
                ++i;
            }
            std::string num_s = s.substr(start, i - start);
            double dv = std::strtod(num_s.c_str(), nullptr);
            out.nums[key] = dv;
            out.ints[key] = is_float ? (int64_t)dv : std::strtoll(num_s.c_str(), nullptr, 10);
        } else if (s[i] == '{' || s[i] == '[') {
            // Skip nested object/array cleanly
            char open = s[i], close = (open == '{') ? '}' : ']';
            int depth = 1; ++i;
            bool in_s = false;
            while (i < n && depth > 0) {
                if (s[i] == '"' && (i == 0 || s[i - 1] != '\\')) in_s = !in_s;
                else if (!in_s) {
                    if (s[i] == open) depth++;
                    else if (s[i] == close) depth--;
                }
                ++i;
            }
        } else {
            return false;
        }
        skip_ws();
        if (i < n && s[i] == ',') { ++i; continue; }
        if (i < n && s[i] == '}') { ++i; return true; }
        return false;
    }
    return false;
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

static std::string query_param(const std::string& query, const std::string& key) {
    size_t pos = 0;
    while (pos < query.size()) {
        size_t amp = query.find('&', pos);
        if (amp == std::string::npos) amp = query.size();
        size_t eq = query.find('=', pos);
        if (eq != std::string::npos && eq < amp) {
            if (query.substr(pos, eq - pos) == key) {
                return query.substr(eq + 1, amp - eq - 1);
            }
        }
        pos = amp + 1;
    }
    return "";
}

// ============================================================================
// Process-Wide Daemon Globals & Concurrency Primitives
// ============================================================================
class CountingSemaphore {
    std::mutex              mtx_;
    std::condition_variable cv_;
    int                     count_;
public:
    explicit CountingSemaphore(int initial) : count_(initial) {}
    void acquire() {
        std::unique_lock<std::mutex> lk(mtx_);
        cv_.wait(lk, [this]() { return count_ > 0; });
        --count_;
    }
    void release() {
        {
            std::lock_guard<std::mutex> lk(mtx_);
            ++count_;
        }
        cv_.notify_one();
    }
};

struct DmaPermit {
    CountingSemaphore& sem;
    bool               held = false;
    explicit DmaPermit(CountingSemaphore& s) : sem(s) {
        sem.acquire();
        held = true;
    }
    void release() {
        if (held) {
            held = false;
            sem.release();
        }
    }
    ~DmaPermit() { release(); }
    DmaPermit(const DmaPermit&) = delete;
    DmaPermit& operator=(const DmaPermit&) = delete;
};

struct FdGuard {
    int fd = -1;
    explicit FdGuard(int f = -1) : fd(f) {}
    void reset(int f = -1) {
        if (fd >= 0) ::close(fd);
        fd = f;
    }
    ~FdGuard() { reset(-1); }
    FdGuard(const FdGuard&) = delete;
    FdGuard& operator=(const FdGuard&) = delete;
};

static constexpr int kMaxConcurrentDma = 4;
static CountingSemaphore      g_dma_sem(kMaxConcurrentDma);
static std::atomic<uint64_t>  g_snap_tmp_seq{0};
static std::atomic<bool>      g_daemon_stop{false};
static std::atomic<uint32_t>  g_active_vms{0};
static NvencSessionPool       g_nvenc_pool;

// ============================================================================
// VM Create Config & Live Multi-Tenant VmInstance
// ============================================================================
struct VmCreateSpec {
    std::string vm_id;
    std::string mode            = "server"; // "server" | "desktop"
    uint32_t    cpus            = 16;
    uint64_t    ram_mib         = 1024;
    std::string golden_image_id;
    std::string cow_path;
    uint64_t    logical_disk_gib = 0;       // 0 -> match snapshot or golden size
    uint32_t    cow_vram_mib    = 128;
    std::string snapshot_path;
    std::string kernel_path;
    std::string cmdline         = "console=ttyS0 earlycon=sbi root=/dev/vda rw loglevel=7";
    uint32_t    fb_width        = 1280;
    uint32_t    fb_height       = 720;
    std::string stream_token;
};

struct VmInstance {
    VmCreateSpec spec;
    int          sm_major = 8;
    int          sm_minor = 6;
    uint64_t     ram_size = 0;
    uint64_t     fb_bytes = 0;
    bool         enable_fb = false;
    bool         linux_sbi_mode = true;
    uint32_t     uop_entries = 131072;
    uint32_t     jit_entries = 131072;
    uint32_t     time_shift  = 11;
    double       boot_ms     = 0.0;
    std::chrono::steady_clock::time_point created_at;

    // GPU / Pinned allocations (100% owned by this VM and freed in cleanup())
    uint8_t*    d_ram         = nullptr;
    uint32_t*   d_fb          = nullptr;
    CpuState*   d_cpus        = nullptr;
    CpuTlb*     d_tlbs        = nullptr;
    VmState*    d_vm          = nullptr;
    HostBridge* h_bridge      = nullptr;
    HostBridge* d_bridge      = nullptr;
    PredecUop*  d_uop_cache   = nullptr;
    uint32_t*   d_hive_order  = nullptr;
    uint32_t*   d_jit_bmap    = nullptr;
    JitSlot*    d_jit_table   = nullptr;
    uint32_t*   d_prof_counts = nullptr;
    cudaStream_t exec_stream  = nullptr;

    std::vector<uint32_t> h_jit_bmap;
    std::atomic<uint32_t> dma_smc_flag{0};

    CowBlockDevice   cow_blk;
    bool             has_cow_blk = false;
    VirtioHostEngine virtio;
    Rv64PtxJit       jit;
    DisplayServer    display;
    elastic_boost::ElasticBoostController eb_ctrl;

    // Thread-safe UART RX & Console Ring (32 KiB)
    std::mutex  uart_rx_mtx;
    std::mutex  console_mtx;
    std::string console_ring;

    // Live execution, per-VM lifecycle serialization & pause coordination (for clean snapshots & DELETE races!)
    std::atomic<bool>         stopping{false};
    std::atomic<bool>         stop_requested{false};
    std::atomic<bool>         io_stop{false};
    std::atomic<bool>         cleaned_up{false};
    std::atomic<int>          active_ws_handlers{0};
    mutable std::shared_mutex lifecycle_mtx;
    std::mutex                snap_mtx;
    std::mutex                state_mtx;
    std::string               vm_state = "starting";

    std::mutex              pause_mtx;
    std::condition_variable pause_cv;
    bool                    pause_req = false;
    bool                    is_paused = false;

    std::thread io_thread;
    std::thread exec_thread;

    // Telemetry cache for /v1/vms/{id}
    std::mutex  metrics_mtx;
    uint64_t    last_instret = 0;
    uint64_t    last_jit_insts = 0;
    double      last_mips = 0.0;
    std::chrono::steady_clock::time_point last_metrics_t;

    void push_uart_rx(const uint8_t* bytes, size_t n) {
        if (n == 0 || !h_bridge) return;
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
    }

    std::string get_console() {
        std::lock_guard<std::mutex> lk(console_mtx);
        return console_ring;
    }

    void choose_metadata_sizes() {
        uint32_t c = spec.cpus;
        uint64_t m = spec.ram_mib;
        if (c <= 16u && m <= 1024ULL) {
            uop_entries = 131072u; // 128K (2 MiB)
            jit_entries = 131072u; // 128K (2.5 MiB)
        } else if (c <= 64u && m <= 2048ULL) {
            uop_entries = 262144u; // 256K (4 MiB)
            jit_entries = 262144u; // 256K (5 MiB)
        } else {
            uop_entries = 524288u; // 512K (8 MiB)
            jit_entries = 524288u; // 512K (10 MiB)
        }
        // Guarantee at least 512 uop slots per hart for very high core counts
        uint32_t np2 = 1u;
        while (np2 < c && np2 < MAX_CPUS) np2 <<= 1;
        uint32_t min_uops = np2 * 512u;
        while (uop_entries < min_uops) uop_entries <<= 1;
    }

    // Double-buffered pinned streaming H2D copy for <200 ms snapshot restore!
    bool stream_file_to_vram(int fd, uint64_t file_off, uint8_t* dst_dev, uint64_t total_bytes,
                             std::string* err_out = nullptr) {
        static constexpr size_t CHUNK = 16ULL * 1024 * 1024;
        uint8_t* pinned = nullptr;
        cudaError_t pin_err = cudaHostAlloc(&pinned, CHUNK * 2u, cudaHostAllocWriteCombined);
        bool is_pinned = (pin_err == cudaSuccess);
        std::vector<uint8_t> fallback;
        if (!is_pinned) {
            cudaGetLastError(); // clear non-fatal pinned alloc failure before falling back
            fallback.resize(CHUNK * 2u);
            pinned = fallback.data();
        }
        cudaEvent_t ev[2] = {nullptr, nullptr};
        bool ev_pend[2] = {false, false};
        cudaError_t ev_err0 = cudaEventCreateWithFlags(&ev[0], cudaEventDisableTiming);
        cudaError_t ev_err1 = cudaEventCreateWithFlags(&ev[1], cudaEventDisableTiming);
        if (ev_err0 != cudaSuccess || ev_err1 != cudaSuccess) {
            if (err_out) *err_out = std::string("cudaEventCreateWithFlags failed: ") +
                cudaGetErrorString(ev_err0 != cudaSuccess ? ev_err0 : ev_err1);
            if (ev[0]) cudaEventDestroy(ev[0]);
            if (ev[1]) cudaEventDestroy(ev[1]);
            if (is_pinned) cudaFreeHost(pinned);
            return false;
        }

        uint64_t off = 0;
        int b = 0;
        bool ok = true;
        while (off < total_bytes) {
            if (ev_pend[b]) {
                cudaError_t ce = cudaEventSynchronize(ev[b]);
                if (ce != cudaSuccess) {
                    if (err_out) *err_out = std::string("cudaEventSynchronize failed: ") + cudaGetErrorString(ce);
                    ok = false; break;
                }
                ev_pend[b] = false;
            }
            size_t n = (size_t)std::min<uint64_t>(total_bytes - off, CHUNK);
            uint8_t* buf = pinned + (size_t)b * CHUNK;
            if (!cow_pread_all(fd, buf, n, file_off + off)) {
                if (err_out) *err_out = "cow_pread_all failed (errno=" + std::to_string(errno) + ")";
                ok = false; break;
            }
            cudaError_t ce = cudaMemcpyAsync(dst_dev + off, buf, n, cudaMemcpyHostToDevice, exec_stream);
            if (ce != cudaSuccess) {
                if (err_out) *err_out = std::string("cudaMemcpyAsync failed: ") + cudaGetErrorString(ce);
                ok = false; break;
            }
            cudaEventRecord(ev[b], exec_stream);
            ev_pend[b] = true;
            off += n;
            b ^= 1;
        }
        cudaError_t se = cudaStreamSynchronize(exec_stream);
        if (ok && se != cudaSuccess) {
            if (err_out) *err_out = std::string("cudaStreamSynchronize failed: ") + cudaGetErrorString(se);
            ok = false;
        }
        if (ev[0]) cudaEventDestroy(ev[0]);
        if (ev[1]) cudaEventDestroy(ev[1]);
        if (is_pinned) cudaFreeHost(pinned);
        return ok;
    }

    bool start(std::shared_ptr<const GoldenImage> golden_img, std::string& err_out) {
        cudaSetDevice(0);
        auto t0 = std::chrono::steady_clock::now();
        created_at     = t0;
        last_metrics_t = t0;

        bool loading_snapshot = !spec.snapshot_path.empty();
        VmSnapshotHeader snap_hdr{};
        FdGuard snap_fd_guard(-1);
        uint64_t snap_off = 0;

        if (loading_snapshot) {
            snap_fd_guard.reset(::open(spec.snapshot_path.c_str(), O_RDONLY));
            if (snap_fd_guard.fd < 0 ||
                !cow_pread_all(snap_fd_guard.fd, &snap_hdr, sizeof(snap_hdr), 0) ||
                snap_hdr.magic != VM_SNAPSHOT_MAGIC) {
                err_out = "Failed to read valid snapshot header: " + spec.snapshot_path;
                return false;
            }
            snap_off = sizeof(snap_hdr);
            spec.cpus    = snap_hdr.num_cpus;
            ram_size     = snap_hdr.ram_size;
            spec.ram_mib = ram_size / (1024ULL * 1024ULL);
            enable_fb    = (snap_hdr.fb_width > 0 && snap_hdr.fb_height > 0);
            if (enable_fb) {
                spec.fb_width  = snap_hdr.fb_width;
                spec.fb_height = snap_hdr.fb_height;
                spec.mode      = "desktop";
            } else {
                spec.fb_width  = 0;
                spec.fb_height = 0;
                spec.mode      = "server";
            }
        } else {
            if (spec.kernel_path.empty()) {
                err_out = "Either snapshot_path or kernel_path is required";
                return false;
            }
            ram_size  = spec.ram_mib * 1024ULL * 1024ULL;
            enable_fb = (spec.mode == "desktop");
            if (!enable_fb) {
                spec.fb_width  = 0;
                spec.fb_height = 0;
            }
        }

        if (spec.cpus < 1 || spec.cpus > MAX_CPUS || ram_size < 64ULL * 1024 * 1024) {
            err_out = "Invalid cpus or ram_mib";
            return false;
        }

        choose_metadata_sizes();

        // Pipeline heavy CUDA allocations + snapshot/kernel PCIe DMA through bounded semaphore (max 4 concurrent)
        DmaPermit dma_permit(g_dma_sem);

        cudaError_t st_err = cudaStreamCreateWithFlags(&exec_stream, cudaStreamNonBlocking);
        if (st_err != cudaSuccess) {
            err_out = std::string("cudaStreamCreateWithFlags failed: ") + cudaGetErrorString(st_err);
            return false;
        }

        // Allocate guest RAM (skip redundant cudaMemset when restoring snapshot!)
        if (cudaMalloc(&d_ram, ram_size) != cudaSuccess) {
            err_out = "cudaMalloc(d_ram) failed (insufficient VRAM)";
            cleanup(false);
            return false;
        }
        if (!loading_snapshot) {
            cudaMemsetAsync(d_ram, 0, ram_size, exec_stream);
        }

        fb_bytes = enable_fb ? ((uint64_t)spec.fb_width * spec.fb_height * 4ULL) : 0ULL;
        if (fb_bytes > PHYS_FB_MAX_SIZE) fb_bytes = PHYS_FB_MAX_SIZE;
        if (fb_bytes > 0) {
            if (cudaMalloc(&d_fb, fb_bytes) != cudaSuccess) {
                err_out = "cudaMalloc(d_fb) failed";
                cleanup(false);
                return false;
            }
            if (!loading_snapshot) cudaMemsetAsync(d_fb, 0, fb_bytes, exec_stream);
        }

        size_t num_pages  = (size_t)(ram_size >> 12);
        size_t bmap_words = (num_pages + 31) / 32;

        if (cudaMalloc(&d_cpus, sizeof(CpuState) * spec.cpus) != cudaSuccess ||
            cudaMalloc(&d_tlbs, sizeof(CpuTlb) * spec.cpus) != cudaSuccess ||
            cudaMalloc(&d_uop_cache, sizeof(PredecUop) * uop_entries) != cudaSuccess ||
            cudaMalloc(&d_hive_order, sizeof(uint32_t) * MAX_CPUS) != cudaSuccess ||
            cudaMalloc(&d_jit_bmap, bmap_words * sizeof(uint32_t)) != cudaSuccess ||
            cudaMalloc(&d_jit_table, sizeof(JitSlot) * jit_entries) != cudaSuccess ||
            cudaMalloc(&d_prof_counts, sizeof(uint32_t) * jit_entries) != cudaSuccess ||
            cudaMalloc(&d_vm, sizeof(VmState)) != cudaSuccess ||
            cudaHostAlloc(&h_bridge, sizeof(HostBridge), cudaHostAllocMapped) != cudaSuccess ||
            cudaHostGetDevicePointer(&d_bridge, h_bridge, 0) != cudaSuccess) {
            err_out = "Failed to allocate VM CUDA metadata buffers";
            cleanup(false);
            return false;
        }

        cudaMemsetAsync(d_tlbs, 0, sizeof(CpuTlb) * spec.cpus, exec_stream);
        cudaMemsetAsync(d_uop_cache, 0, sizeof(PredecUop) * uop_entries, exec_stream);
        cudaMemsetAsync(d_jit_bmap, 0, bmap_words * sizeof(uint32_t), exec_stream);
        cudaMemsetAsync(d_jit_table, 0, sizeof(JitSlot) * jit_entries, exec_stream);
        cudaMemsetAsync(d_prof_counts, 0, sizeof(uint32_t) * jit_entries, exec_stream);

        std::memset(h_bridge, 0, sizeof(HostBridge));
        auto now_sys = std::chrono::system_clock::now();
        h_bridge->rtc_boot_unix_ns = (uint64_t)std::chrono::duration_cast<std::chrono::nanoseconds>(
            now_sys.time_since_epoch()).count();
        h_bridge->fb_width  = spec.fb_width;
        h_bridge->fb_height = spec.fb_height;

        // Initialize VirtIO + CoW Block Device
        virtio.init(h_bridge, d_ram, ram_size);
        bool vio_present[NUM_VIRTIO_DEVS] = {};

        if (golden_img) {
            uint64_t req_log_sz = spec.logical_disk_gib * 1024ULL * 1024ULL * 1024ULL;
            if (req_log_sz == 0 && loading_snapshot && snap_hdr.virtio_regs[0].present) {
                uint64_t snap_sectors = 0;
                std::memcpy(&snap_sectors, snap_hdr.virtio_regs[0].config + 0, 8);
                if (snap_sectors > 0) req_log_sz = snap_sectors * 512ULL;
            }
            if (!cow_blk.open_or_create(golden_img, spec.cow_path, req_log_sz, spec.cow_vram_mib, &err_out, exec_stream)) {
                cleanup(false);
                return false;
            }
            has_cow_blk = true;
            spec.logical_disk_gib = cow_blk.logical_size() / (1024ULL * 1024ULL * 1024ULL);
            virtio.attach_cow_block(0, &cow_blk, false);
            vio_present[0] = true;
        }
        virtio.enable_input_devices();
        vio_present[2] = true;
        vio_present[3] = true;
        virtio.enable_net_device();
        vio_present[4] = true;

        // Initialize DisplayServer (works identically in headless server & desktop modes!)
        display.init(h_bridge, &virtio, d_fb, spec.fb_width, spec.fb_height, 30, 4000);
        display.set_uart_rx_callback([this](const uint8_t* bytes, size_t n) {
            this->push_uart_rx(bytes, n);
        });
        display.start_stream_worker_only(&g_nvenc_pool, /*lazy=*/true);

        // Prepare CpuState array
        std::vector<CpuState> h_cpus(spec.cpus);
        std::memset(h_cpus.data(), 0, sizeof(CpuState) * spec.cpus);
        for (uint32_t i = 0; i < spec.cpus; ++i) {
            h_cpus[i].hart_id    = i;
            h_cpus[i].stimecmp   = UINT64_MAX;
            h_cpus[i].misa       = (2ULL << 62) | (1ULL << 0) | (1ULL << 2) | (1ULL << 3)
                                 | (1ULL << 5) | (1ULL << 8) | (1ULL << 12) | (1ULL << 18) | (1ULL << 20);
            h_cpus[i].scounteren = 0x7ULL;
            h_cpus[i].mcounteren = 0x7ULL;
            h_cpus[i].sstatus    = MSTATUS_UXL_64 | (1ULL << MSTATUS_FS_SHIFT);
            h_cpus[i].mstatus    = MSTATUS_UXL_64 | MSTATUS_SXL_64 | (1ULL << MSTATUS_FS_SHIFT);
            h_cpus[i].vtype      = (1ULL << 63);
            h_cpus[i].state      = HART_STOPPED;
        }

        if (loading_snapshot) {
            linux_sbi_mode = (snap_hdr.linux_sbi_mode != 0);
            size_t cpu_bytes = sizeof(CpuState) * spec.cpus;
            if (!cow_pread_all(snap_fd_guard.fd, h_cpus.data(), cpu_bytes, snap_off)) {
                err_out = "Truncated snapshot CPU state";
                cleanup(false);
                return false;
            }
            snap_off += cpu_bytes;
            for (uint32_t i = 0; i < spec.cpus; ++i) h_cpus[i].tlb_gen = 0;

            std::string dma_err;
            if (!stream_file_to_vram(snap_fd_guard.fd, snap_off, d_ram, ram_size, &dma_err)) {
                err_out = "Failed streaming snapshot RAM into VRAM" + (dma_err.empty() ? "" : (": " + dma_err));
                cleanup(false);
                return false;
            }
            snap_off += ram_size;

            if (fb_bytes > 0 && d_fb) {
                stream_file_to_vram(snap_fd_guard.fd, snap_off, (uint8_t*)d_fb, fb_bytes);
            }
            snap_fd_guard.reset(-1);

            // Restore VirtIO & UART state
            std::memcpy((void*)h_bridge->virtio, snap_hdr.virtio_regs, sizeof(snap_hdr.virtio_regs));
            if (has_cow_blk) {
                uint64_t sectors = cow_blk.logical_size() / 512ULL;
                std::memcpy(h_bridge->virtio[0].config + 0, &sectors, 8);
            }
            for (uint32_t i = 0; i < NUM_VIRTIO_DEVS; ++i) {
                h_bridge->virtio_irq_raise_seq[i] = (snap_hdr.virtio_regs[i].interrupt_status != 0) ? 1u : 0u;
                h_bridge->virtio_irq_ack_seq[i]   = 0u;
            }
            std::memcpy(virtio.last_avail, snap_hdr.virtio_last_avail, sizeof(snap_hdr.virtio_last_avail));
            h_bridge->uart_ier = snap_hdr.uart_ier;
            h_bridge->uart_lcr = snap_hdr.uart_lcr;
            h_bridge->uart_mcr = snap_hdr.uart_mcr;
            h_bridge->uart_scr = snap_hdr.uart_scr;
        } else {
            linux_sbi_mode = true;
            std::vector<uint8_t> kimg;
            if (!load_file_bytes(spec.kernel_path, kimg)) {
                err_out = "Failed to load kernel: " + spec.kernel_path;
                cleanup(false);
                return false;
            }
            uint64_t kern_off = 0x00200000ULL;
            if (kern_off + kimg.size() > ram_size) {
                err_out = "Kernel too large for guest RAM";
                cleanup(false);
                return false;
            }
            cudaMemcpyAsync(d_ram + kern_off, kimg.data(), kimg.size(), cudaMemcpyHostToDevice, exec_stream);

            DtbConfig dcfg;
            dcfg.num_cpus  = spec.cpus;
            dcfg.ram_size  = ram_size;
            dcfg.bootargs  = spec.cmdline;
            dcfg.enable_fb = enable_fb;
            dcfg.fb_width  = spec.fb_width;
            dcfg.fb_height = spec.fb_height;
            for (uint32_t i = 0; i < NUM_VIRTIO_DEVS; ++i) dcfg.virtio_present[i] = vio_present[i];

            std::vector<uint8_t> dtb = generate_gpuvm_dtb(dcfg);
            uint64_t dtb_off = (ram_size - 4ULL * 1024 * 1024) & ~0xFFFULL;
            cudaMemcpyAsync(d_ram + dtb_off, dtb.data(), dtb.size(), cudaMemcpyHostToDevice, exec_stream);
            uint64_t dtb_pa = PHYS_RAM_BASE + dtb_off;

            h_cpus[0].pc    = PHYS_RAM_BASE + kern_off;
            h_cpus[0].priv  = PRIV_S;
            h_cpus[0].state = HART_RUNNING;
            h_cpus[0].x[10] = 0;
            h_cpus[0].x[11] = dtb_pa;
        }

        cudaMemcpyAsync(d_cpus, h_cpus.data(), sizeof(CpuState) * spec.cpus, cudaMemcpyHostToDevice, exec_stream);

        // Populate VmState
        VmState h_vm{};
        h_vm.ram            = d_ram;
        h_vm.ram_size       = ram_size;
        h_vm.fb             = d_fb;
        h_vm.fb_width       = spec.fb_width;
        h_vm.fb_height      = spec.fb_height;
        h_vm.cpus           = d_cpus;
        h_vm.tlbs           = d_tlbs;
        h_vm.bridge         = d_bridge;
        h_vm.num_cpus       = spec.cpus;
        h_vm.linux_sbi_mode = linux_sbi_mode ? 1u : 0u;
        h_vm.tlb_epoch      = 1u;
        h_vm.jit_epoch      = 1u;
        h_vm.uop_epoch      = 1u;
        h_vm.last_active_harts = 1u;
        h_vm.uop_cache      = d_uop_cache;
        h_vm.hive_order     = d_hive_order;
        compute_uop_partition(spec.cpus, uop_entries,
                              h_vm.uop_cache_mask, h_vm.uop_part_mask,
                              h_vm.uop_part_shift, h_vm.uop_tag_shift);
        h_vm.jit_page_bitmap = d_jit_bmap;
        h_vm.jit_table      = d_jit_table;
        h_vm.prof_counts    = d_prof_counts;
        h_vm.jit_hash_mask  = jit_entries - 1u;
        h_vm.jit_enabled    = 1u;
        h_vm.jit_hot_thresh = (spec.cpus >= 64u || loading_snapshot) ? 48u : 256u;
        h_vm.time_shift     = loading_snapshot ? snap_hdr.time_shift : time_shift;
        time_shift          = h_vm.time_shift;
        h_vm.time_warp_ticks = loading_snapshot ? snap_hdr.saved_time_ticks : 0ULL;
        for (uint32_t i = 0; i < MAX_CPUS; ++i) h_vm.clint_mtimecmp[i] = UINT64_MAX;
        h_vm.running_mask[0] = 1ULL;

        // Wire CoW Block Device into VmState slot 0
        if (has_cow_blk) {
            h_vm.blk_vram_ptr[0]           = nullptr;
            h_vm.blk_vram_size[0]          = cow_blk.logical_size();
            h_vm.blk_readonly_gpu[0]       = 0u;
            h_vm.blk_gpu_lock[0]           = 0u;
            h_vm.blk_qsel[0]               = h_bridge->virtio[0].queue_sel;
            h_vm.blk_irq_num[0]            = IRQ_VIRTIO_BLK0;
            h_vm.blk_q0[0]                 = h_bridge->virtio[0].q[0];
            h_vm.blk_last_avail[0]         = loading_snapshot ? snap_hdr.virtio_last_avail[0][0] : 0u;
            h_vm.blk_irq_raise_seq[0]      = loading_snapshot ? ((snap_hdr.virtio_regs[0].interrupt_status != 0) ? 1u : 0u) : 0u;
            h_vm.blk_irq_ack_seq[0]        = 0u;
            h_vm.blk_cow_enabled[0]        = 1u;
            h_vm.blk_golden_ptr[0]         = cow_blk.golden->d_vram;
            h_vm.blk_golden_size[0]        = cow_blk.golden->size;
            h_vm.blk_cow_pool[0]           = cow_blk.d_cow_pool;
            h_vm.blk_cow_map[0]            = cow_blk.d_cow_map;
            h_vm.blk_cow_slot_chunk[0]     = cow_blk.d_cow_slot_chunk;
            h_vm.blk_cow_slot_dirty_gen[0] = cow_blk.d_cow_slot_dirty_gen;
            h_vm.blk_cow_num_chunks[0]     = cow_blk.num_chunks();
            h_vm.blk_cow_max_slots[0]      = cow_blk.cow_max_slots;
            h_vm.blk_cow_alloc_cnt[0]      = cow_blk.initial_alloc_cnt;
            h_vm.blk_cow_overflow[0]       = cow_blk.initial_overflow ? 1u : 0u;
            h_vm.blk_cow_host_busy[0]      = 0u;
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

        cudaMemcpyAsync(d_vm, &h_vm, sizeof(VmState), cudaMemcpyHostToDevice, exec_stream);
        kernel_init_timer_and_state<<<1, 1, 0, exec_stream>>>(d_vm);
        cudaStreamSynchronize(exec_stream);

        virtio.attach_vm_state(d_vm);

        uint32_t init_run = 0, init_wfi = 0;
        for (uint32_t i = 0; i < spec.cpus; ++i) {
            if (h_cpus[i].state == HART_RUNNING) init_run++;
            else if (h_cpus[i].state == HART_WFI) init_wfi++;
        }
        h_bridge->active_harts   = init_run;
        h_bridge->wfi_harts      = init_wfi;
        h_bridge->gpu_jit_epoch  = h_vm.jit_epoch;
        h_bridge->fb_need_bridge = 0u;
        h_bridge->jit_swap_ready = 0u;

        // Start Arch D Async PTX->SASS JIT with per-VM jit_entries!
        h_jit_bmap.assign(bmap_words, 0u);
        virtio.attach_jit_smc(d_jit_bmap, h_jit_bmap.data(), &dma_smc_flag);
        if (!jit.init(d_vm, d_ram, ram_size, d_jit_table, d_jit_bmap, h_jit_bmap.data(),
                      sm_major, sm_minor, spec.cpus, h_bridge, jit_entries)) {
            err_out = "Failed to initialize JIT (insufficient VRAM)";
            cleanup(false);
            return false;
        }

        if (spec.cpus <= 48u) {
            eb_ctrl.init();
        }

        dma_permit.release();

        g_active_vms.fetch_add(1u, std::memory_order_acq_rel);
        {
            std::lock_guard<std::mutex> lk(state_mtx);
            vm_state = "running";
        }

        boot_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();

        // Spawn I/O thread + Exec thread
        io_thread   = std::thread([this]() { run_io_loop(); });
        exec_thread = std::thread([this, init_run]() { run_exec_loop(init_run); });

        fprintf(stderr, "[gpuvmd] Started VM '%s' (%s, %uc, %llu MiB RAM, %llu GiB CoW, uop=%uK, jit=%uK%s) in %.1f ms\n",
                spec.vm_id.c_str(), spec.mode.c_str(), spec.cpus,
                (unsigned long long)spec.ram_mib, (unsigned long long)spec.logical_disk_gib,
                uop_entries / 1024u, jit_entries / 1024u,
                loading_snapshot ? ", snapshot" : ", cold-boot", boot_ms);
        return true;
    }

    void run_io_loop() {
        cudaSetDevice(0);
        std::vector<uint64_t> hot_batch;
        hot_batch.reserve(256);

        while (!io_stop.load(std::memory_order_acquire)) {
            bool did_work = false;

            // 1. Drain UART TX -> 32 KiB ring buffer + WebSocket broadcast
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
                    {
                        std::lock_guard<std::mutex> lk(console_mtx);
                        console_ring.append(tmp, n);
                        if (console_ring.size() > 32768) {
                            console_ring.erase(0, console_ring.size() - 24576);
                        }
                    }
                    display.on_uart_tx(tmp, n);
                }
                __atomic_store_n(&h_bridge->uart_tx_head, tx_head, __ATOMIC_RELEASE);
            }

            // 2. Poll VirtIO-Input, VirtIO-Net, CoW bounce & 2s CoW auto-flush
            virtio.poll();

            // 3. Drain Arch D Hot-Block PC Queue -> Async PTX Compiler
            uint32_t hq_head = h_bridge->hot_queue_head;
            uint32_t hq_tail = __atomic_load_n(&h_bridge->hot_queue_tail, __ATOMIC_ACQUIRE);
            if (hq_head != hq_tail) {
                hot_batch.clear();
                while (hq_head != hq_tail && hot_batch.size() < 256) {
                    uint64_t ppc = __atomic_load_n(&h_bridge->hot_queue_pcs[hq_head & (HOT_QUEUE_SIZE - 1)], __ATOMIC_ACQUIRE);
                    if (ppc == 0) break;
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

            if (!did_work) std::this_thread::sleep_for(std::chrono::microseconds(200));
        }
    }

    void run_exec_loop(uint32_t init_run) {
        cudaSetDevice(0);
        uint64_t slice_idx = 0;
        bool     prev_counted_harts = false;
        uint32_t last_active_run = init_run ? init_run : 1u;
        uint32_t cur_time_shift  = time_shift;
        uint32_t cnt_threads     = (spec.cpus <= 32u) ? 32u : 256u;

        while (!stop_requested.load(std::memory_order_acquire)) {
            // Check clean between-slice pause request (used by live snapshot)
            {
                std::unique_lock<std::mutex> lk(pause_mtx);
                if (pause_req) {
                    eb_ctrl.pause(d_vm, exec_stream);
                    cudaStreamSynchronize(exec_stream);
                    is_paused = true;
                    pause_cv.notify_all();
                    pause_cv.wait(lk, [&]() {
                        return !pause_req || stop_requested.load(std::memory_order_acquire);
                    });
                    is_paused = false;
                    if (stop_requested.load(std::memory_order_acquire)) break;
                }
            }

            if (__atomic_load_n(&h_bridge->shutdown_flag, __ATOMIC_ACQUIRE) != 0) {
                std::lock_guard<std::mutex> lk(state_mtx);
                vm_state = "stopped";
                break;
            }

            uint32_t n_active_vms = g_active_vms.load(std::memory_order_relaxed);
            bool multi_vm = (n_active_vms > 1u);
            // Keep vpcta=1 for <=64c VMs (avoids mid-run vpcta=1->4 switch with megakernel on sm_89!)
            bool pack_vpcta = false;

            if (slice_idx > 0 && (prev_counted_harts || (slice_idx & 7u) == 0 || last_active_run == 0)) {
                uint32_t rcnt = __atomic_load_n(&h_bridge->active_harts, __ATOMIC_ACQUIRE);
                uint32_t wcnt = __atomic_load_n(&h_bridge->wfi_harts, __ATOMIC_ACQUIRE);
                last_active_run = rcnt;

                if (linux_sbi_mode && spec.cpus > 64u) {
                    uint32_t online_harts = rcnt + wcnt;
                    uint32_t want_shift   = time_shift;
                    if (online_harts > 1024u)      want_shift = std::max(want_shift, 15u);
                    else if (online_harts > 384u)  want_shift = std::max(want_shift, 14u);
                    else if (online_harts > 128u)  want_shift = std::max(want_shift, 13u);
                    else if (online_harts > 32u)   want_shift = std::max(want_shift, 12u);
                    if (want_shift > cur_time_shift) {
                        eb_ctrl.pause(d_vm, exec_stream);
                        kernel_update_time_shift<<<1, 1, 0, exec_stream>>>(d_vm, want_shift);
                        cur_time_shift = want_shift;
                    }
                }

                if (rcnt == 0 && wcnt > 0) {
                    eb_ctrl.pause(d_vm, exec_stream);
                    std::this_thread::sleep_for(std::chrono::microseconds(500));
                    kernel_wfi_time_warp<<<1, 256, 0, exec_stream>>>(d_vm);
                } else if (rcnt == 0 && wcnt == 0) {
                    std::lock_guard<std::mutex> lk(state_mtx);
                    vm_state = "halted";
                    break;
                }
            }

            if (__atomic_exchange_n(&h_bridge->fb_need_bridge, 0u, __ATOMIC_ACQ_REL) != 0) {
                launch_arch_d_slow_bridge(d_vm, spec.cpus, exec_stream);
                cudaStreamSynchronize(exec_stream);
                if (__atomic_load_n(&h_bridge->shutdown_flag, __ATOMIC_ACQUIRE) != 0) break;
            }

            uint32_t cur_jep = __atomic_load_n(&h_bridge->gpu_jit_epoch, __ATOMIC_ACQUIRE);
            if (dma_smc_flag.exchange(0u, std::memory_order_acq_rel) != 0) {
                cur_jep++;
                __atomic_store_n(&h_bridge->gpu_jit_epoch, cur_jep, __ATOMIC_RELEASE);
                cudaMemcpyAsync(&d_vm->jit_epoch, (const void*)&h_bridge->gpu_jit_epoch, 4,
                                cudaMemcpyHostToDevice, exec_stream);
            }
            jit.poll_swap(cur_jep, exec_stream);

            bool use_simt = (last_active_run > 2048);
            bool eb_uop_coh = (jit.active_blocks > 0) || is_arch_d_v2_ready();
            // Disable ElasticBoostController when multiple VMs share the GPU!
            if (multi_vm) {
                eb_ctrl.pause(d_vm, exec_stream);
            } else if (spec.cpus <= 48u) {
                eb_ctrl.ensure_running(d_vm, spec.cpus, use_simt, eb_uop_coh, exec_stream);
            }

            bool ran_megakernel = false;
            if (jit.active_blocks > 0) {
                if (use_simt) {
                    launch_arch_d_compact(d_vm, exec_stream);
                    uint32_t jit_steps = multi_vm ? 50000u : 100000u;
                    for (int w = 0; w < 2; ++w) {
                        jit.launch(spec.cpus, jit_steps, true, exec_stream);
                        launch_arch_d_fallback(d_vm, spec.cpus, 4096u, true, exec_stream, true);
                    }
                } else if (jit.is_megakernel_active()) {
                    uint32_t mega_steps = multi_vm ? 200000u : 2000000u;
                    jit.launch(spec.cpus, mega_steps, false, exec_stream, pack_vpcta);
                    ran_megakernel = true;
                } else {
                    uint32_t jit_steps = multi_vm ? 100000u : 100000u;
                    for (int w = 0; w < 2; ++w) {
                        jit.launch(spec.cpus, jit_steps, false, exec_stream, pack_vpcta);
                        launch_arch_d_fallback(d_vm, spec.cpus, 4096u, false, exec_stream, true);
                    }
                }
            } else {
                if (use_simt) launch_arch_d_compact(d_vm, exec_stream);
                uint32_t warm_steps = (slice_idx < 4) ? 4096u : (multi_vm ? 16384u : 50000u);
                launch_arch_d_fallback(d_vm, spec.cpus, warm_steps, use_simt, exec_stream, false);
            }

            prev_counted_harts = (((slice_idx + 1u) & 7u) == 0 || last_active_run == 0 || ran_megakernel);
            if (prev_counted_harts) {
                kernel_count_running<<<1, cnt_threads, 0, exec_stream>>>(d_vm);
            }
            cudaError_t sync_err = cudaStreamSynchronize(exec_stream);
            if (sync_err != cudaSuccess) {
                fprintf(stderr, "[gpuvmd] FATAL CUDA error on VM '%s' (cpus=%u, slice=%llu, jit_blks=%u, mega=%d): %s (%d)\n",
                        spec.vm_id.c_str(), spec.cpus, (unsigned long long)slice_idx,
                        jit.active_blocks, (int)ran_megakernel, cudaGetErrorString(sync_err), (int)sync_err);
                std::lock_guard<std::mutex> lk(state_mtx);
                vm_state = "error";
                break;
            }
            slice_idx++;
        }

        // Notify any waiting pause caller if loop exited
        {
            std::lock_guard<std::mutex> lk(pause_mtx);
            is_paused = true;
            pause_cv.notify_all();
        }
    }

    // Pause VM cleanly between slices, flush CoW, write snapshot, resume!
    bool save_snapshot(const std::string& snap_path, uint64_t& out_sync_gen, double& out_elapsed_ms, std::string& err_out) {
        cudaSetDevice(0);
        auto ts0 = std::chrono::steady_clock::now();

        // Lock hierarchy: g_dma_sem -> lifecycle_mtx(shared) -> snap_mtx -> pause_mtx
        DmaPermit dma_permit(g_dma_sem);
        std::shared_lock<std::shared_mutex> lclk(lifecycle_mtx);
        if (stopping.load(std::memory_order_acquire) || cleaned_up.load(std::memory_order_acquire)) {
            err_out = "VM is stopping";
            return false;
        }
        std::lock_guard<std::mutex> slk(snap_mtx);
        if (stopping.load(std::memory_order_acquire) || cleaned_up.load(std::memory_order_acquire)) {
            err_out = "VM is stopping";
            return false;
        }

        // 1. Pause exec_thread cleanly between slices
        {
            std::unique_lock<std::mutex> lk(pause_mtx);
            pause_req = true;
            __atomic_store_n(&h_bridge->force_exit, 1u, __ATOMIC_RELEASE);
            pause_cv.wait(lk, [&]() {
                return is_paused || stop_requested.load(std::memory_order_acquire);
            });
            if (stopping.load(std::memory_order_acquire) || stop_requested.load(std::memory_order_acquire)) {
                pause_req = false;
                pause_cv.notify_all();
                err_out = "VM is stopping";
                return false;
            }
        }

        auto resume_vm = [&]() {
            __atomic_store_n(&h_bridge->force_exit, 0u, __ATOMIC_RELEASE);
            uint32_t zero_u32 = 0u;
            cudaMemcpyAsync(&d_vm->stop_gpu, &zero_u32, 4, cudaMemcpyHostToDevice, exec_stream);
            cudaStreamSynchronize(exec_stream);
            std::lock_guard<std::mutex> lk(pause_mtx);
            pause_req = false;
            pause_cv.notify_all();
        };

        // 2. Flush CoW with fsync
        out_sync_gen = 0;
        if (has_cow_blk) {
            cow_blk.flush_cow(true, exec_stream, nullptr, &out_sync_gen, nullptr);
        }

        // 3. Read guest time, VmState, CpuState
        uint64_t* d_gt = nullptr;
        uint64_t  h_gt = 0;
        if (cudaMalloc(&d_gt, 8) != cudaSuccess) {
            cudaGetLastError();
            resume_vm();
            err_out = "cudaMalloc(d_gt) failed";
            return false;
        }
        kernel_read_guest_time<<<1, 1, 0, exec_stream>>>(d_vm, d_gt);
        cudaMemcpyAsync(&h_gt, d_gt, 8, cudaMemcpyDeviceToHost, exec_stream);
        VmState vm_now{};
        cudaMemcpyAsync(&vm_now, d_vm, sizeof(VmState), cudaMemcpyDeviceToHost, exec_stream);
        std::vector<CpuState> h_cpus(spec.cpus);
        cudaMemcpyAsync(h_cpus.data(), d_cpus, sizeof(CpuState) * spec.cpus, cudaMemcpyDeviceToHost, exec_stream);
        cudaStreamSynchronize(exec_stream);
        cudaFree(d_gt);

        VmSnapshotHeader hdr{};
        hdr.magic            = VM_SNAPSHOT_MAGIC;
        hdr.num_cpus         = spec.cpus;
        hdr.linux_sbi_mode   = linux_sbi_mode ? 1u : 0u;
        hdr.ram_size         = ram_size;
        hdr.fb_width         = enable_fb ? spec.fb_width : 0u;
        hdr.fb_height        = enable_fb ? spec.fb_height : 0u;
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
        if (has_cow_blk) {
            hdr.virtio_regs[0].q[0] = vm_now.blk_q0[0];
            if (virtio.cow_host_owned[0]) {
                hdr.virtio_regs[0].interrupt_status =
                    (h_bridge->virtio_irq_raise_seq[0] != h_bridge->virtio_irq_ack_seq[0]) ? 1u : 0u;
                hdr.virtio_last_avail[0][0] = virtio.last_avail[0][0];
            } else {
                hdr.virtio_regs[0].interrupt_status =
                    (vm_now.blk_irq_raise_seq[0] != vm_now.blk_irq_ack_seq[0]) ? 1u : 0u;
                hdr.virtio_last_avail[0][0] = (uint16_t)(vm_now.blk_last_avail[0] & 0xFFFFu);
            }
        }
        hdr.uart_ier = h_bridge->uart_ier;
        hdr.uart_lcr = h_bridge->uart_lcr;
        hdr.uart_mcr = h_bridge->uart_mcr;
        hdr.uart_scr = h_bridge->uart_scr;

        // 4. Write snapshot atomically via unique .tmp -> rename
        cow_ensure_parent_dirs(snap_path);
        uint64_t tmp_seq = g_snap_tmp_seq.fetch_add(1u, std::memory_order_relaxed);
        std::string tmp_path = snap_path + ".tmp." + std::to_string(::getpid()) + "." + std::to_string(tmp_seq);
        int fd = ::open(tmp_path.c_str(), O_RDWR | O_CREAT | O_TRUNC, 0644);
        if (fd < 0) {
            resume_vm();
            err_out = "Failed to create snapshot file: " + snap_path;
            return false;
        }

        bool ok = true;
        uint64_t woff = 0;
        if (!cow_pwrite_all(fd, &hdr, sizeof(hdr), woff)) ok = false;
        woff += sizeof(hdr);
        if (ok && !cow_pwrite_all(fd, h_cpus.data(), sizeof(CpuState) * spec.cpus, woff)) ok = false;
        woff += sizeof(CpuState) * spec.cpus;

        if (ok) {
            std::vector<uint8_t> chunk(32ULL * 1024 * 1024);
            uint64_t rem = ram_size, off = 0;
            while (rem > 0 && ok) {
                size_t n = (size_t)std::min<uint64_t>(rem, chunk.size());
                cudaMemcpyAsync(chunk.data(), d_ram + off, n, cudaMemcpyDeviceToHost, exec_stream);
                cudaStreamSynchronize(exec_stream);
                if (!cow_pwrite_all(fd, chunk.data(), n, woff)) { ok = false; break; }
                off += n; rem -= n; woff += n;
            }
        }
        if (ok && fb_bytes > 0 && d_fb) {
            std::vector<uint8_t> fbbuf(fb_bytes);
            cudaMemcpyAsync(fbbuf.data(), d_fb, fb_bytes, cudaMemcpyDeviceToHost, exec_stream);
            cudaStreamSynchronize(exec_stream);
            if (!cow_pwrite_all(fd, fbbuf.data(), fb_bytes, woff)) ok = false;
        }
        if (ok) ::fsync(fd);
        ::close(fd);

        if (ok) {
            if (::rename(tmp_path.c_str(), snap_path.c_str()) != 0) {
                ::unlink(tmp_path.c_str());
                ok = false;
                err_out = "Failed to rename snapshot file";
            }
        } else {
            ::unlink(tmp_path.c_str());
            err_out = "Failed writing snapshot data";
        }

        // 5. Resume VM loop!
        resume_vm();
        out_elapsed_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - ts0).count();
        return ok;
    }

    std::string metrics_json(bool include_ok = true) {
        cudaSetDevice(0);
        uint32_t act_h = h_bridge ? __atomic_load_n(&h_bridge->active_harts, __ATOMIC_ACQUIRE) : 0u;
        uint32_t wfi_h = h_bridge ? __atomic_load_n(&h_bridge->wfi_harts, __ATOMIC_ACQUIRE) : 0u;

        // Read CpuState telemetry asynchronously over io_stream
        uint64_t tot_insts = 0, tot_jit = 0;
        double mips = 0.0;
        {
            std::lock_guard<std::mutex> lk(metrics_mtx);
            if (d_cpus && virtio.io_stream && !cleaned_up.load()) {
                std::vector<CpuState> h_cpus(spec.cpus);
                if (cudaMemcpyAsync(h_cpus.data(), d_cpus, sizeof(CpuState) * spec.cpus,
                                    cudaMemcpyDeviceToHost, virtio.io_stream) == cudaSuccess) {
                    cudaStreamSynchronize(virtio.io_stream);
                    for (uint32_t i = 0; i < spec.cpus; ++i) {
                        tot_insts += h_cpus[i].instret;
                        tot_jit   += h_cpus[i].jit_insts;
                    }
                    auto now = std::chrono::steady_clock::now();
                    double dt = std::chrono::duration<double>(now - last_metrics_t).count();
                    if (dt >= 0.05 && tot_insts >= last_instret) {
                        last_mips = (tot_insts - last_instret) / (dt * 1e6);
                        last_instret = tot_insts;
                        last_jit_insts = tot_jit;
                        last_metrics_t = now;
                    }
                }
            } else {
                tot_insts = last_instret;
                tot_jit   = last_jit_insts;
            }
            mips = last_mips;
        }

        double jit_pct = tot_insts ? (100.0 * (double)tot_jit / (double)tot_insts) : 0.0;
        uint32_t jit_blks = jit.active_blocks_atomic.load(std::memory_order_acquire);
        uint32_t cow_alloc = has_cow_blk ? cow_blk.allocated_chunks() : 0u;
        uint64_t cow_gen   = has_cow_blk ? cow_blk.sync_gen() : 0ULL;
        bool     nvenc_on  = display.is_nvenc_active();
        size_t   ws_cli    = display.client_count();
        double   uptime    = std::chrono::duration<double>(std::chrono::steady_clock::now() - created_at).count();
        std::string st;
        { std::lock_guard<std::mutex> lk(state_mtx); st = vm_state; }

        char buf[1024];
        std::snprintf(buf, sizeof(buf),
            "{%s\"vm_id\":\"%s\",\"mode\":\"%s\",\"state\":\"%s\",\"cpus\":%u,\"ram_mib\":%llu,"
            "\"logical_disk_gib\":%llu,\"active_harts\":%u,\"wfi_harts\":%u,"
            "\"instret\":%llu,\"mips\":%.2f,\"jit_pct\":%.2f,\"jit_blocks\":%u,"
            "\"cow_allocated_chunks\":%u,\"cow_sync_gen\":%llu,"
            "\"nvenc_active\":%s,\"ws_clients\":%zu,\"boot_ms\":%.1f,\"uptime_sec\":%.2f}",
            include_ok ? "\"ok\":true," : "",
            json_esc(spec.vm_id).c_str(), json_esc(spec.mode).c_str(), json_esc(st).c_str(),
            spec.cpus, (unsigned long long)spec.ram_mib, (unsigned long long)spec.logical_disk_gib,
            act_h, wfi_h, (unsigned long long)tot_insts, mips, jit_pct, jit_blks,
            cow_alloc, (unsigned long long)cow_gen,
            nvenc_on ? "true" : "false", ws_cli, boot_ms, uptime);
        return std::string(buf);
    }

    void cleanup(bool flush_cow_on_stop) {
        if (cleaned_up.exchange(true, std::memory_order_acq_rel)) return;
        cudaSetDevice(0);

        // Phase 1: signal stop so any in-flight save_snapshot / exec_thread wakes up immediately
        stopping.store(true, std::memory_order_release);
        stop_requested.store(true, std::memory_order_release);
        if (h_bridge) __atomic_store_n(&h_bridge->force_exit, 1u, __ATOMIC_RELEASE);
        {
            std::lock_guard<std::mutex> lk(pause_mtx);
            pause_req = false;
            pause_cv.notify_all();
        }

        // Phase 2: drain ALL in-flight per-VM HTTP ops (snapshot, flush-cow, frame.png, uart, metrics)
        // and prevent any new HTTP op or WS handler from entering!
        std::unique_lock<std::shared_mutex> lclk(lifecycle_mtx);

        bool was_running = exec_thread.joinable();
        if (exec_thread.joinable()) exec_thread.join();

        io_stop.store(true, std::memory_order_release);
        if (io_thread.joinable()) io_thread.join();

        if (was_running) {
            g_active_vms.fetch_sub(1u, std::memory_order_acq_rel);
        }

        if (d_vm && exec_stream) {
            eb_ctrl.shutdown(d_vm, exec_stream);
        }
        jit.shutdown();
        display.shutdown();

        // Wait until every active WS handler exits (display.shutdown() already shut down all WS sockets)
        while (active_ws_handlers.load(std::memory_order_acquire) > 0) {
            std::this_thread::sleep_for(std::chrono::milliseconds(2));
        }

        if (has_cow_blk && flush_cow_on_stop && virtio.io_stream) {
            cow_blk.flush_cow(true, virtio.io_stream);
        }
        virtio.shutdown();
        if (has_cow_blk) {
            cow_blk.shutdown();
            has_cow_blk = false;
        }

        if (exec_stream)   { cudaStreamDestroy(exec_stream); exec_stream = nullptr; }
        if (d_vm)          { cudaFree(d_vm);          d_vm          = nullptr; }
        if (d_cpus)        { cudaFree(d_cpus);        d_cpus        = nullptr; }
        if (d_tlbs)        { cudaFree(d_tlbs);        d_tlbs        = nullptr; }
        if (d_uop_cache)   { cudaFree(d_uop_cache);   d_uop_cache   = nullptr; }
        if (d_hive_order)  { cudaFree(d_hive_order);  d_hive_order  = nullptr; }
        if (d_jit_bmap)    { cudaFree(d_jit_bmap);    d_jit_bmap    = nullptr; }
        if (d_jit_table)   { cudaFree(d_jit_table);   d_jit_table   = nullptr; }
        if (d_prof_counts) { cudaFree(d_prof_counts); d_prof_counts = nullptr; }
        if (d_fb)          { cudaFree(d_fb);          d_fb          = nullptr; }
        if (d_ram)         { cudaFree(d_ram);         d_ram         = nullptr; }
        if (h_bridge)      { cudaFreeHost(h_bridge);  h_bridge      = nullptr; d_bridge = nullptr; }
        cudaGetLastError();
    }

    ~VmInstance() { cleanup(false); }
};

// ============================================================================
// gpuvmd Multi-VM Hypervisor Server
// ============================================================================
class GpuVmDaemon {
public:
    std::string listen_host = "127.0.0.1";
    int         listen_port = 9091;
    std::string data_dir    = "/var/lib/gpuvmd";
    int         max_nvenc   = 24;

    cudaDeviceProp gpu_prop{};
    std::string    sm_arch;
    std::chrono::steady_clock::time_point start_time;

    std::mutex golden_mtx;
    std::unordered_map<std::string, std::shared_ptr<GoldenImage>> golden_images;

    std::mutex vms_mtx;
    std::unordered_map<std::string, std::shared_ptr<VmInstance>> vms;
    std::unordered_set<std::string> starting_vms;
    std::unordered_set<std::string> stopping_vms;

    int listen_fd = -1;

    static bool send_all(int fd, const void* buf, size_t len) {
        const uint8_t* p = (const uint8_t*)buf;
        while (len > 0) {
            ssize_t n = ::send(fd, p, len, MSG_NOSIGNAL);
            if (n < 0) {
                if (errno == EINTR) continue;
                return false;
            }
            if (n == 0) return false;
            p += n; len -= (size_t)n;
        }
        return true;
    }

    static void send_response(int fd, int code, const char* status, const char* ctype,
                              const void* body, size_t body_len) {
        char hdr[512];
        int hlen = std::snprintf(hdr, sizeof(hdr),
            "HTTP/1.1 %d %s\r\n"
            "Content-Type: %s\r\n"
            "Cache-Control: no-store\r\n"
            "Access-Control-Allow-Origin: *\r\n"
            "Connection: close\r\n"
            "Content-Length: %zu\r\n\r\n",
            code, status, ctype, body_len);
        send_all(fd, hdr, (size_t)hlen);
        if (body_len > 0) send_all(fd, body, body_len);
    }

    static void send_json(int fd, int code, const char* status, const std::string& json) {
        send_response(fd, code, status, "application/json", json.data(), json.size());
    }

    static void send_error(int fd, int code, const char* status, const std::string& msg) {
        std::string body = "{\"ok\":false,\"error\":\"" + json_esc(msg) + "\"}";
        send_json(fd, code, status, body);
    }

    static std::string extract_header(const std::string& req, const std::string& key_lower) {
        size_t pos = 0;
        while (pos < req.size()) {
            size_t eol = req.find("\r\n", pos);
            if (eol == std::string::npos) eol = req.size();
            std::string line = req.substr(pos, eol - pos);
            size_t col = line.find(':');
            if (col != std::string::npos) {
                std::string k = line.substr(0, col);
                for (char& ch : k) ch = (char)std::tolower((unsigned char)ch);
                if (k == key_lower) {
                    size_t vs = col + 1;
                    while (vs < line.size() && (line[vs] == ' ' || line[vs] == '\t')) vs++;
                    size_t ve = line.size();
                    while (ve > vs && (line[ve - 1] == ' ' || line[ve - 1] == '\r')) ve--;
                    return line.substr(vs, ve - vs);
                }
            }
            if (eol >= req.size()) break;
            pos = eol + 2;
        }
        return "";
    }

    bool init() {
        // Raise soft FD limit up to 65536 for high-density multi-VM + WebSocket + CoW scaling
        struct rlimit rl{};
        if (::getrlimit(RLIMIT_NOFILE, &rl) == 0) {
            rlim_t target = (rl.rlim_max == RLIM_INFINITY)
                            ? (rlim_t)65536
                            : std::min<rlim_t>(rl.rlim_max, (rlim_t)65536);
            if (rl.rlim_cur < target) {
                rl.rlim_cur = target;
                ::setrlimit(RLIMIT_NOFILE, &rl);
            }
        }

        cuInit(0);
        if (cudaSetDevice(0) != cudaSuccess || cudaGetDeviceProperties(&gpu_prop, 0) != cudaSuccess) {
            fprintf(stderr, "[gpuvmd] ERROR: Failed to initialize CUDA device 0\n");
            return false;
        }
        sm_arch    = "sm_" + std::to_string(gpu_prop.major) + std::to_string(gpu_prop.minor);
        start_time = std::chrono::steady_clock::now();
        g_nvenc_pool.max_sessions.store(max_nvenc, std::memory_order_release);

        // Precompile V2 Fallback & SMP Megakernel asynchronously at daemon startup!
        init_arch_d_fallback_async();
        apex::megakernel::start_precompile_async(gpu_prop.major, gpu_prop.minor, true);
        apex::megakernel::start_precompile_async(gpu_prop.major, gpu_prop.minor, false);

        ::mkdir(data_dir.c_str(), 0755);

        listen_fd = ::socket(AF_INET, SOCK_STREAM, 0);
        if (listen_fd < 0) return false;
        int opt = 1;
        ::setsockopt(listen_fd, SOL_SOCKET, SO_REUSEADDR, &opt, sizeof(opt));
        sockaddr_in addr{};
        addr.sin_family = AF_INET;
        addr.sin_port   = htons((uint16_t)listen_port);
        if (listen_host.empty() || listen_host == "0.0.0.0" || listen_host == "*") {
            addr.sin_addr.s_addr = INADDR_ANY;
        } else if (::inet_pton(AF_INET, listen_host.c_str(), &addr.sin_addr) != 1) {
            addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
        }
        if (::bind(listen_fd, (sockaddr*)&addr, sizeof(addr)) < 0 || ::listen(listen_fd, 512) < 0) {
            fprintf(stderr, "[gpuvmd] ERROR: Failed to bind %s:%d\n", listen_host.c_str(), listen_port);
            ::close(listen_fd);
            listen_fd = -1;
            return false;
        }

        size_t vfree = 0, vtot = 0;
        cudaMemGetInfo(&vfree, &vtot);
        fprintf(stderr,
            "========================================================================\n"
            "  gpuvmd — Multi-Tenant GPU RV64GC Hypervisor Daemon\n"
            "  GPU    : %s (%s, %d SMs, %.2f / %.2f GiB VRAM free)\n"
            "  Listen : http://%s:%d  |  DataDir: %s  |  MaxNVENC: %d\n"
            "========================================================================\n",
            gpu_prop.name, sm_arch.c_str(), gpu_prop.multiProcessorCount,
            vfree / (1024.0 * 1024 * 1024), vtot / (1024.0 * 1024 * 1024),
            listen_host.c_str(), listen_port, data_dir.c_str(), max_nvenc);
        return true;
    }

    void run() {
        while (!g_daemon_stop.load(std::memory_order_acquire)) {
            struct pollfd pfd{};
            pfd.fd     = listen_fd;
            pfd.events = POLLIN;
            int r = ::poll(&pfd, 1, 200);
            if (r <= 0 || !(pfd.revents & POLLIN)) continue;
            int cfd = ::accept(listen_fd, nullptr, nullptr);
            if (cfd < 0) continue;
            int one = 1;
            ::setsockopt(cfd, IPPROTO_TCP, TCP_NODELAY, &one, sizeof(one));
            timeval stv{5, 0};
            ::setsockopt(cfd, SOL_SOCKET, SO_SNDTIMEO, &stv, sizeof(stv));
            std::thread([this, cfd]() { handle_client(cfd); }).detach();
        }
    }

    void shutdown_all() {
        if (listen_fd >= 0) { ::shutdown(listen_fd, SHUT_RDWR); ::close(listen_fd); listen_fd = -1; }
        std::vector<std::shared_ptr<VmInstance>> to_stop;
        {
            std::lock_guard<std::mutex> lk(vms_mtx);
            for (auto& kv : vms) to_stop.push_back(kv.second);
            vms.clear();
        }
        std::vector<std::thread> stoppers;
        stoppers.reserve(to_stop.size());
        for (auto& vm : to_stop) {
            stoppers.emplace_back([vm]() { vm->cleanup(true); });
        }
        for (auto& th : stoppers) th.join();
        {
            std::lock_guard<std::mutex> lk(golden_mtx);
            golden_images.clear();
        }
    }

    std::shared_ptr<VmInstance> find_vm(const std::string& id) {
        std::lock_guard<std::mutex> lk(vms_mtx);
        auto it = vms.find(id);
        return (it != vms.end()) ? it->second : nullptr;
    }

    void handle_client(int cfd) {
        FdGuard cfd_guard(cfd);
        cudaSetDevice(0);
        // Read HTTP headers + full Content-Length body
        std::string raw;
        raw.reserve(4096);
        char buf[4096];
        timeval tv{10, 0};
        ::setsockopt(cfd, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));

        size_t hdr_end = std::string::npos;
        while ((hdr_end = raw.find("\r\n\r\n")) == std::string::npos && raw.size() < 65536) {
            ssize_t n = ::recv(cfd, buf, sizeof(buf), 0);
            if (n < 0 && errno == EINTR) continue;
            if (n <= 0) return;
            raw.append(buf, (size_t)n);
        }
        if (hdr_end == std::string::npos) return;

        std::string hdrs = raw.substr(0, hdr_end + 2);
        std::string body = raw.substr(hdr_end + 4);
        std::string cl_str = extract_header(hdrs, "content-length");
        size_t content_len = cl_str.empty() ? 0u : (size_t)std::strtoull(cl_str.c_str(), nullptr, 10);
        if (content_len > 16u * 1024u * 1024u) {
            send_error(cfd, 413, "Payload Too Large", "Body too large");
            return;
        }
        while (body.size() < content_len) {
            ssize_t n = ::recv(cfd, buf, sizeof(buf), 0);
            if (n < 0 && errno == EINTR) continue;
            if (n <= 0) return;
            body.append(buf, (size_t)n);
        }
        if (body.size() > content_len) body.resize(content_len);

        // Clear receive timeout (especially important before WS upgrade!)
        timeval tv0{0, 0};
        ::setsockopt(cfd, SOL_SOCKET, SO_RCVTIMEO, &tv0, sizeof(tv0));

        // Parse request line
        size_t sp1 = hdrs.find(' ');
        size_t sp2 = (sp1 != std::string::npos) ? hdrs.find(' ', sp1 + 1) : std::string::npos;
        if (sp1 == std::string::npos || sp2 == std::string::npos) return;
        std::string method = hdrs.substr(0, sp1);
        std::string target = hdrs.substr(sp1 + 1, sp2 - sp1 - 1);

        std::string path = target, query;
        size_t qpos = target.find('?');
        if (qpos != std::string::npos) {
            path  = target.substr(0, qpos);
            query = target.substr(qpos + 1);
        }
        // Strip trailing slash except for "/"
        while (path.size() > 1 && path.back() == '/') path.pop_back();

        if (method == "OPTIONS") {
            const char* cors =
                "HTTP/1.1 204 No Content\r\n"
                "Access-Control-Allow-Origin: *\r\n"
                "Access-Control-Allow-Methods: GET, POST, DELETE, OPTIONS\r\n"
                "Access-Control-Allow-Headers: Content-Type, Authorization\r\n"
                "Connection: close\r\n\r\n";
            send_all(cfd, cors, std::strlen(cors));
            return;
        }

        // ---- GET /health ----
        if (method == "GET" && path == "/health") {
            size_t vfree = 0, vtot = 0;
            cudaMemGetInfo(&vfree, &vtot);
            double uptime = std::chrono::duration<double>(std::chrono::steady_clock::now() - start_time).count();
            std::ostringstream ss;
            ss << "{\"ok\":true"
               << ",\"gpu_name\":\"" << json_esc(gpu_prop.name) << "\""
               << ",\"sm_arch\":\"" << sm_arch << "\""
               << ",\"sm_count\":" << gpu_prop.multiProcessorCount
               << ",\"vram_total_bytes\":" << vtot
               << ",\"vram_free_bytes\":" << vfree
               << ",\"active_vms\":" << g_active_vms.load(std::memory_order_acquire)
               << ",\"nvenc_active_sessions\":" << g_nvenc_pool.active.load(std::memory_order_acquire)
               << ",\"nvenc_max_sessions\":" << g_nvenc_pool.max_sessions.load(std::memory_order_acquire)
               << ",\"golden_images\":[";
            {
                std::lock_guard<std::mutex> lk(golden_mtx);
                bool first = true;
                for (const auto& kv : golden_images) {
                    if (!first) ss << ",";
                    first = false;
                    ss << "{\"image_id\":\"" << json_esc(kv.second->image_id)
                       << "\",\"path\":\"" << json_esc(kv.second->path)
                       << "\",\"size_bytes\":" << kv.second->size << "}";
                }
            }
            ss << "],\"uptime_sec\":" << uptime << "}";
            send_json(cfd, 200, "OK", ss.str());
            return;
        }

        // ---- GET /v1/golden-images ----
        if (method == "GET" && path == "/v1/golden-images") {
            std::ostringstream ss;
            ss << "{\"ok\":true,\"golden_images\":[";
            {
                std::lock_guard<std::mutex> lk(golden_mtx);
                bool first = true;
                for (const auto& kv : golden_images) {
                    if (!first) ss << ",";
                    first = false;
                    ss << "{\"image_id\":\"" << json_esc(kv.second->image_id)
                       << "\",\"path\":\"" << json_esc(kv.second->path)
                       << "\",\"size_bytes\":" << kv.second->size
                       << ",\"load_ms\":" << kv.second->load_ms << "}";
                }
            }
            ss << "]}";
            send_json(cfd, 200, "OK", ss.str());
            return;
        }

        // ---- POST /v1/golden-images ----
        if (method == "POST" && path == "/v1/golden-images") {
            JsonObj j;
            if (!parse_json_object(body, j)) {
                send_error(cfd, 400, "Bad Request", "Invalid JSON");
                return;
            }
            std::string img_id = j.get_str("image_id");
            std::string img_path = j.get_str("path");
            if (img_id.empty() || img_path.empty()) {
                send_error(cfd, 400, "Bad Request", "image_id and path are required");
                return;
            }
            {
                std::lock_guard<std::mutex> lk(golden_mtx);
                auto it = golden_images.find(img_id);
                if (it != golden_images.end()) {
                    std::ostringstream ss;
                    ss << "{\"ok\":true,\"image_id\":\"" << json_esc(it->second->image_id)
                       << "\",\"path\":\"" << json_esc(it->second->path)
                       << "\",\"size_bytes\":" << it->second->size
                       << ",\"load_ms\":" << it->second->load_ms
                       << ",\"already_loaded\":true}";
                    send_json(cfd, 200, "OK", ss.str());
                    return;
                }
            }
            auto gi = std::make_shared<GoldenImage>();
            std::string err;
            if (!gi->load(img_id, img_path, &err)) {
                send_error(cfd, 500, "Internal Server Error", err);
                return;
            }
            {
                std::lock_guard<std::mutex> lk(golden_mtx);
                auto it = golden_images.find(img_id);
                if (it == golden_images.end()) {
                    golden_images[img_id] = gi;
                } else {
                    gi = it->second;
                }
            }
            std::ostringstream ss;
            ss << "{\"ok\":true,\"image_id\":\"" << json_esc(gi->image_id)
               << "\",\"path\":\"" << json_esc(gi->path)
               << "\",\"size_bytes\":" << gi->size
               << ",\"load_ms\":" << gi->load_ms
               << ",\"already_loaded\":false}";
            send_json(cfd, 200, "OK", ss.str());
            return;
        }

        // ---- GET /v1/vms ----
        if (method == "GET" && path == "/v1/vms") {
            std::vector<std::shared_ptr<VmInstance>> list;
            {
                std::lock_guard<std::mutex> lk(vms_mtx);
                for (auto& kv : vms) list.push_back(kv.second);
            }
            std::ostringstream ss;
            ss << "{\"ok\":true,\"vms\":[";
            bool first = true;
            for (size_t i = 0; i < list.size(); ++i) {
                std::shared_lock<std::shared_mutex> lclk(list[i]->lifecycle_mtx);
                if (list[i]->stopping.load(std::memory_order_acquire)) continue;
                if (!first) ss << ",";
                first = false;
                ss << list[i]->metrics_json(false);
            }
            ss << "]}";
            send_json(cfd, 200, "OK", ss.str());
            return;
        }

        // ---- POST /v1/vms ----
        if (method == "POST" && path == "/v1/vms") {
            JsonObj j;
            if (!parse_json_object(body, j)) {
                send_error(cfd, 400, "Bad Request", "Invalid JSON");
                return;
            }
            VmCreateSpec sp;
            sp.vm_id            = j.get_str("vm_id");
            sp.mode             = j.get_str("mode", "server");
            sp.cpus             = (uint32_t)j.get_u64("cpus", 16);
            sp.ram_mib          = j.get_u64("ram_mib", 1024);
            sp.golden_image_id  = j.get_str("golden_image_id", j.get_str("image_id"));
            sp.cow_path         = j.get_str("cow_path", j.get_str("overlay_path"));
            sp.logical_disk_gib = j.get_u64("logical_disk_gib", 0);
            sp.cow_vram_mib     = (uint32_t)j.get_u64("cow_vram_mib", 128);
            sp.snapshot_path    = j.get_str("snapshot_path");
            sp.kernel_path      = j.get_str("kernel_path");
            sp.cmdline          = j.get_str("cmdline", sp.cmdline);
            sp.fb_width         = (uint32_t)j.get_u64("fb_width", 1280);
            sp.fb_height        = (uint32_t)j.get_u64("fb_height", 720);
            sp.stream_token     = j.get_str("stream_token");

            if (sp.vm_id.empty()) {
                send_error(cfd, 400, "Bad Request", "vm_id is required");
                return;
            }
            if (sp.cow_path.empty() && !sp.golden_image_id.empty()) {
                sp.cow_path = data_dir + "/" + sp.vm_id + ".cow";
            }

            // Atomically reserve vm_id in starting_vms to prevent duplicate-vm_id & DELETE/POST races!
            {
                std::lock_guard<std::mutex> lk(vms_mtx);
                if (vms.count(sp.vm_id) || starting_vms.count(sp.vm_id) || stopping_vms.count(sp.vm_id)) {
                    send_error(cfd, 409, "Conflict", "VM already exists or is transitioning: " + sp.vm_id);
                    return;
                }
                starting_vms.insert(sp.vm_id);
            }
            struct StartGuard {
                std::mutex&                      mtx;
                std::unordered_set<std::string>& set;
                std::string                      id;
                bool                             active = true;
                ~StartGuard() {
                    if (active) {
                        std::lock_guard<std::mutex> lk(mtx);
                        set.erase(id);
                    }
                }
            } start_guard{vms_mtx, starting_vms, sp.vm_id, true};

            std::shared_ptr<const GoldenImage> gi;
            if (!sp.golden_image_id.empty()) {
                std::lock_guard<std::mutex> lk(golden_mtx);
                auto it = golden_images.find(sp.golden_image_id);
                if (it == golden_images.end()) {
                    send_error(cfd, 404, "Not Found", "Golden image not loaded: " + sp.golden_image_id);
                    return;
                }
                gi = it->second;
            }

            auto vm = std::make_shared<VmInstance>();
            vm->spec     = sp;
            vm->sm_major = gpu_prop.major;
            vm->sm_minor = gpu_prop.minor;

            std::string err;
            if (!vm->start(gi, err)) {
                send_error(cfd, 500, "Internal Server Error", err);
                return;
            }

            {
                std::lock_guard<std::mutex> lk(vms_mtx);
                vms[sp.vm_id] = vm;
                starting_vms.erase(sp.vm_id);
                start_guard.active = false;
            }
            std::string resp_json;
            {
                std::shared_lock<std::shared_mutex> lclk(vm->lifecycle_mtx);
                resp_json = vm->metrics_json(true);
            }
            send_json(cfd, 201, "Created", resp_json);
            return;
        }

        // ---- /v1/vms/{vm_id}[/<subpath>] ----
        static const std::string kPrefix = "/v1/vms/";
        if (path.rfind(kPrefix, 0) == 0) {
            std::string rest = path.substr(kPrefix.size());
            size_t sl = rest.find('/');
            std::string vm_id = (sl == std::string::npos) ? rest : rest.substr(0, sl);
            std::string sub   = (sl == std::string::npos) ? ""   : rest.substr(sl + 1);

            // DELETE /v1/vms/{vm_id}[?flush=0|1] — atomically claim & mark stopping_vms
            if (method == "DELETE" && sub.empty()) {
                bool do_flush = (query_param(query, "flush") != "0");
                std::shared_ptr<VmInstance> vm;
                {
                    std::lock_guard<std::mutex> lk(vms_mtx);
                    auto it = vms.find(vm_id);
                    if (it == vms.end()) {
                        send_error(cfd, 404, "Not Found", "VM not found: " + vm_id);
                        return;
                    }
                    vm = it->second;
                    vms.erase(it);
                    stopping_vms.insert(vm_id);
                }
                struct StopGuard {
                    std::mutex&                      mtx;
                    std::unordered_set<std::string>& set;
                    std::string                      id;
                    ~StopGuard() {
                        std::lock_guard<std::mutex> lk(mtx);
                        set.erase(id);
                    }
                } stop_guard{vms_mtx, stopping_vms, vm_id};

                vm->cleanup(do_flush);
                std::ostringstream ss;
                ss << "{\"ok\":true,\"vm_id\":\"" << json_esc(vm_id)
                   << "\",\"flushed\":" << (do_flush ? "true" : "false") << "}";
                send_json(cfd, 200, "OK", ss.str());
                return;
            }

            auto vm = find_vm(vm_id);
            if (!vm) {
                send_error(cfd, 404, "Not Found", "VM not found: " + vm_id);
                return;
            }

            // GET /v1/vms/{vm_id}
            if (method == "GET" && sub.empty()) {
                std::string mjson;
                {
                    std::shared_lock<std::shared_mutex> lclk(vm->lifecycle_mtx);
                    if (vm->stopping.load(std::memory_order_acquire)) {
                        send_error(cfd, 404, "Not Found", "VM is stopping: " + vm_id);
                        return;
                    }
                    mjson = vm->metrics_json(true);
                }
                send_json(cfd, 200, "OK", mjson);
                return;
            }

            // POST /v1/vms/{vm_id}/flush-cow
            if (method == "POST" && sub == "flush-cow") {
                uint32_t flushed = 0, alloc_c = 0;
                uint64_t sgen = 0;
                {
                    std::shared_lock<std::shared_mutex> lclk(vm->lifecycle_mtx);
                    if (vm->stopping.load(std::memory_order_acquire)) {
                        send_error(cfd, 404, "Not Found", "VM is stopping: " + vm_id);
                        return;
                    }
                    std::lock_guard<std::mutex> slk(vm->snap_mtx);
                    if (vm->has_cow_blk) {
                        vm->virtio.flush_cow(0, true, &flushed, &sgen, &alloc_c);
                    }
                }
                std::ostringstream ss;
                ss << "{\"ok\":true,\"vm_id\":\"" << json_esc(vm_id)
                   << "\",\"sync_gen\":" << sgen
                   << ",\"flushed_chunks\":" << flushed
                   << ",\"allocated_chunks\":" << alloc_c << "}";
                send_json(cfd, 200, "OK", ss.str());
                return;
            }

            // POST /v1/vms/{vm_id}/snapshot
            if (method == "POST" && sub == "snapshot") {
                JsonObj j;
                if (!parse_json_object(body, j)) {
                    send_error(cfd, 400, "Bad Request", "Invalid JSON");
                    return;
                }
                std::string spath = j.get_str("snapshot_path", j.get_str("path"));
                if (spath.empty()) {
                    send_error(cfd, 400, "Bad Request", "snapshot_path is required");
                    return;
                }
                uint64_t sgen = 0;
                double ms = 0.0;
                std::string err;
                if (!vm->save_snapshot(spath, sgen, ms, err)) {
                    if (vm->stopping.load(std::memory_order_acquire)) {
                        send_error(cfd, 404, "Not Found", err);
                    } else {
                        send_error(cfd, 500, "Internal Server Error", err);
                    }
                    return;
                }
                std::ostringstream ss;
                ss << "{\"ok\":true,\"vm_id\":\"" << json_esc(vm_id)
                   << "\",\"snapshot_path\":\"" << json_esc(spath)
                   << "\",\"cow_sync_gen\":" << sgen
                   << ",\"elapsed_ms\":" << ms << "}";
                send_json(cfd, 200, "OK", ss.str());
                return;
            }

            // POST /v1/vms/{vm_id}/uart
            if (method == "POST" && sub == "uart") {
                JsonObj j;
                if (!parse_json_object(body, j)) {
                    send_error(cfd, 400, "Bad Request", "Invalid JSON");
                    return;
                }
                std::string inp = j.get_str("input");
                {
                    std::shared_lock<std::shared_mutex> lclk(vm->lifecycle_mtx);
                    if (vm->stopping.load(std::memory_order_acquire)) {
                        send_error(cfd, 404, "Not Found", "VM is stopping: " + vm_id);
                        return;
                    }
                    vm->push_uart_rx(reinterpret_cast<const uint8_t*>(inp.data()), inp.size());
                }
                std::ostringstream ss;
                ss << "{\"ok\":true,\"vm_id\":\"" << json_esc(vm_id)
                   << "\",\"bytes\":" << inp.size() << "}";
                send_json(cfd, 200, "OK", ss.str());
                return;
            }

            // GET /v1/vms/{vm_id}/uart
            if (method == "GET" && sub == "uart") {
                std::string con;
                {
                    std::shared_lock<std::shared_mutex> lclk(vm->lifecycle_mtx);
                    if (vm->stopping.load(std::memory_order_acquire)) {
                        send_error(cfd, 404, "Not Found", "VM is stopping: " + vm_id);
                        return;
                    }
                    con = vm->get_console();
                }
                std::ostringstream ss;
                ss << "{\"ok\":true,\"vm_id\":\"" << json_esc(vm_id)
                   << "\",\"console\":\"" << json_esc(con) << "\"}";
                send_json(cfd, 200, "OK", ss.str());
                return;
            }

            // Stream endpoints enforce ?token=<stream_token> when stream_token is non-empty!
            auto check_stream_token = [&]() -> bool {
                if (vm->spec.stream_token.empty()) return true;
                return query_param(query, "token") == vm->spec.stream_token;
            };

            // GET /v1/vms/{vm_id}/terminal
            if (method == "GET" && sub == "terminal") {
                if (!check_stream_token()) {
                    send_error(cfd, 401, "Unauthorized", "Invalid or missing ?token=");
                    return;
                }
                send_response(cfd, 200, "OK", "text/html; charset=utf-8",
                              kWebTerminalHtml, std::strlen(kWebTerminalHtml));
                return;
            }

            // GET /v1/vms/{vm_id}/desktop
            if (method == "GET" && sub == "desktop") {
                if (!check_stream_token()) {
                    send_error(cfd, 401, "Unauthorized", "Invalid or missing ?token=");
                    return;
                }
                send_response(cfd, 200, "OK", "text/html; charset=utf-8",
                              kWebDesktopHtml, std::strlen(kWebDesktopHtml));
                return;
            }

            // GET /v1/vms/{vm_id}/frame.png
            if (method == "GET" && sub == "frame.png") {
                if (!check_stream_token()) {
                    send_error(cfd, 401, "Unauthorized", "Invalid or missing ?token=");
                    return;
                }
                std::vector<uint8_t> png;
                {
                    std::shared_lock<std::shared_mutex> lclk(vm->lifecycle_mtx);
                    if (vm->stopping.load(std::memory_order_acquire)) {
                        send_error(cfd, 404, "Not Found", "VM is stopping: " + vm_id);
                        return;
                    }
                    if (!vm->enable_fb || !vm->d_fb) {
                        send_error(cfd, 400, "Bad Request", "VM has no framebuffer (server mode)");
                        return;
                    }
                    vm->display.sync_from_vram(true);
                    png = vm->display.encode_png_mem();
                }
                send_response(cfd, 200, "OK", "image/png", png.data(), png.size());
                return;
            }

            // WebSocket GET /v1/vms/{vm_id}/ws
            if (method == "GET" && sub == "ws") {
                if (!check_stream_token()) {
                    send_error(cfd, 401, "Unauthorized", "Invalid or missing ?token=");
                    return;
                }
                std::string upgrade = extract_header(hdrs, "upgrade");
                for (char& ch : upgrade) ch = (char)std::tolower((unsigned char)ch);
                std::string ws_key = extract_header(hdrs, "sec-websocket-key");
                if (upgrade != "websocket" || ws_key.empty()) {
                    send_error(cfd, 400, "Bad Request", "Expected WebSocket upgrade");
                    return;
                }
                {
                    std::shared_lock<std::shared_mutex> lclk(vm->lifecycle_mtx);
                    if (vm->stopping.load(std::memory_order_acquire)) {
                        send_error(cfd, 404, "Not Found", "VM is stopping: " + vm_id);
                        return;
                    }
                    vm->active_ws_handlers.fetch_add(1, std::memory_order_acq_rel);
                }
                vm->display.handle_external_ws(cfd, ws_key);
                vm->active_ws_handlers.fetch_sub(1, std::memory_order_acq_rel);
                return;
            }
        }

        send_error(cfd, 404, "Not Found", "Unknown endpoint: " + path);
    }
};

} // namespace daemon
} // namespace gpuvm

using namespace gpuvm::daemon;

static void daemon_sig_handler(int) {
    g_daemon_stop.store(true, std::memory_order_release);
}

int main(int argc, char** argv) {
    // Allow up to 16 independent CUDA hardware work queues for high-density multi-VM concurrency
    ::setenv("CUDA_DEVICE_MAX_CONNECTIONS", "16", 0);
    GpuVmDaemon daemon;
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto next = [&]() -> std::string {
            if (i + 1 >= argc) { fprintf(stderr, "Missing value for %s\n", a.c_str()); std::exit(1); }
            return argv[++i];
        };
        if (a == "--help" || a == "-h") {
            fprintf(stderr, "Usage: %s [--listen 127.0.0.1:9091] [--data-dir /var/lib/gpuvmd] [--max-nvenc 24]\n", argv[0]);
            return 0;
        } else if (a == "--listen") {
            std::string hp = next();
            size_t col = hp.rfind(':');
            if (col != std::string::npos) {
                daemon.listen_host = hp.substr(0, col);
                daemon.listen_port = std::stoi(hp.substr(col + 1));
            } else {
                daemon.listen_port = std::stoi(hp);
            }
        } else if (a == "--bind") {
            daemon.listen_host = next();
        } else if (a == "--port") {
            daemon.listen_port = std::stoi(next());
        } else if (a == "--data-dir") {
            daemon.data_dir = next();
        } else if (a == "--max-nvenc") {
            daemon.max_nvenc = std::stoi(next());
        } else {
            fprintf(stderr, "Unknown option: %s\n", a.c_str());
            return 1;
        }
    }

    std::signal(SIGPIPE, SIG_IGN);
    std::signal(SIGINT,  daemon_sig_handler);
    std::signal(SIGTERM, daemon_sig_handler);

    if (!daemon.init()) return 1;
    daemon.run();
    fprintf(stderr, "[gpuvmd] Shutting down all VMs cleanly...\n");
    daemon.shutdown_all();
    return 0;
}
