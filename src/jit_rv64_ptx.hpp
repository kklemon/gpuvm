#pragma once

#include "common.cuh"
#include "rv64_decode.cuh"
#include "apex_cfg.hpp"
#include "apex_jit_cache.hpp"
#include "apex_ptx_emitter.hpp"
#include "apex_r3_opt.hpp"
#include "apex_macro_shard.hpp"

#include <cuda.h>
#include <nvPTXCompiler.h>
#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <cstring>
#include <mutex>
#include <string>
#include <thread>
#include <tuple>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace gpuvm {

// ============================================================================
// Architecture D v4 — Apex-PTX Unified Ground-Up JIT Engine
//
// Features:
//   1. Strictly Non-Overlapping CFG Discovery + Zero-Duplication Linear-Chain Merge
//   2. Zero-Debounce CV Wakeup + Smart Adaptive Quiescence (<2ms initial trigger!)
//   3. Two-Tier Native SASS Promotion:
//        - Tier-2 Immediate `-O1` (parallel FP32-native sharded bootstrap or R3-FLAT -O1)
//        - Tier-3 Async Background `-O3` hot-swap on stable hot regions (zero pause!)
//   4. Relocatable `.visible .const c_ptbl[8192]` + Deterministic Structural PTX:
//        - Zero-`ptxas` `<0.4ms` in-place `cuModuleGetGlobal` + `cuMemcpyHtoD`
//          fast re-binding when new functions join existing outlined templates!
//   5. Content-Addressed Persistent SHA-256 CUBIN Cache (`/dev/shm/gpuvm_cubin_cache`)
//   6. Parallel Macro-256 Shards (>200 blocks, up to 32,256 blocks across 126 shards):
//        - 128-bit live `valid_shard_mask` for ZERO-WIPE fine-grained per-shard SMC eviction
//        - 256-block Nursery Tail-Shard Compaction + 12-Shard FIFO Window Recycling
//   7. Persistent VRAM L2 `host_delta` TLB + XOR-Folded Private SMEM L1 TLB
//   8. 256B Subpage Fine SMC + Async GPU VirtIO-Blk DMA-SMC Epoch Coherence
// ============================================================================

inline std::mutex& global_cu_module_mutex() {
    static std::mutex mtx;
    return mtx;
}

class Rv64PtxJit {
public:
    static constexpr uint32_t FLAT_BLOCK_LIMIT   = 384;
    static constexpr uint32_t MACRO_SHARD_BLOCKS = 128;
    static constexpr uint32_t MAX_INCR_BATCH     = 768;
    static constexpr uint32_t MAX_TOTAL_SHARDS   = apex::MAX_MACRO_SHARDS; // 508
    static constexpr uint32_t VALID_MASK_WORDS   = apex::MACRO_VALID_MASK_WORDS; // 8

    struct ActiveShardMeta {
        uint32_t shard_id   = 0;
        uint32_t num_blocks = 0;
        uint64_t seq_id     = 0;
        bool     valid      = false;
        std::vector<std::pair<uint64_t, uint32_t>> slots;
        std::vector<uint64_t> pages;
        std::vector<uint64_t> subpages256;
    };

    CUcontext   cu_ctx          = nullptr;
    int         sm_major        = 8;
    int         sm_minor        = 6;
    VmState*    d_vm            = nullptr;
    uint8_t*    d_ram           = nullptr;
    uint64_t    ram_size        = 0;
    uint32_t    num_cpus        = 1;
    JitSlot*    d_jit_table     = nullptr;
    uint32_t*   d_jit_bmap      = nullptr; // 4KB page bitmap (shared with fallback & VirtIO DMA-SMC)
    uint32_t*   h_jit_bmap      = nullptr;
    uint32_t*   d_prof_counts   = nullptr; // Device profiler counters (reset on SMC/FIFO eviction)
    uint64_t*   d_smem_ht       = nullptr; // 16 KB VRAM image of compact SMEM PC->slot hash table
    uint32_t*   d_sub_bmap      = nullptr; // 256B subpage bitmap (16 bits per 4KB page)
    size_t      sub_bmap_words  = 0;
    uint64_t*   d_jit_tlb       = nullptr; // Persistent VRAM L2 host_delta TLB
    uint64_t*   d_jit_tlb_epoch = nullptr; // Per-hart 128-bit {satp, ep_mask} validity stamps
    uint32_t    jit_tlb_entries = 0;
    uint32_t    jit_hash_size   = JIT_HASH_SIZE;
    uint32_t    jit_hash_mask   = JIT_HASH_MASK;
    HostBridge* h_bridge        = nullptr;

    // Active loaded module (owned by main execution thread)
    CUmodule    active_mod           = nullptr;
    CUfunction  active_fn            = nullptr;
    uint32_t    active_blocks        = 0;
    bool        active_is_macro      = false;
    bool        active_has_megakernel = false;
    uint32_t    active_max_vpcta     = 4;
    uint32_t    last_pub_epoch       = 0;
    uint64_t    active_valid_mask[VALID_MASK_WORDS] = {0ULL, 0ULL, 0ULL, 0ULL, 0ULL, 0ULL, 0ULL, 0ULL};
    std::vector<ActiveShardMeta> active_shard_meta;
    std::vector<std::pair<uint64_t, uint32_t>> published_slots;
    std::vector<uint64_t> active_smem_ht;
    std::vector<uint64_t> active_pages;
    std::vector<uint64_t> active_subpages;

    // Pending compiled module (or fast c_ptbl rebind) + fine-grained SMC eviction log (protected by swap_mtx)
    std::mutex  swap_mtx;
    CUmodule    pending_mod           = nullptr;
    CUfunction  pending_fn            = nullptr;
    std::vector<uint8_t> pending_cubin;        // Deferred cuModuleLoadData on idle GPU!
    std::vector<apex::DeferredLinkPart> pending_link_parts; // Deferred cuLink on idle GPU!
    bool        pending_link_add_mk   = false;
    std::vector<std::pair<uint64_t, uint64_t>> pending_subpage_hashes; // (256B subpage, fnv1a64)
    uint32_t    pending_blocks        = 0;
    bool        pending_is_macro      = false;
    bool        pending_has_megakernel = false;
    uint32_t    pending_max_vpcta     = 4;
    bool        pending_fast_rebind   = false;
    bool        pending_has_ptbl      = false;
    std::vector<uint64_t> pending_ptbl;
    uint64_t    pending_valid_mask[VALID_MASK_WORDS] = {0ULL, 0ULL, 0ULL, 0ULL, 0ULL, 0ULL, 0ULL, 0ULL};
    std::vector<ActiveShardMeta> pending_shard_meta;
    std::vector<std::pair<uint64_t, uint32_t>> pending_slots;
    std::vector<uint64_t> pending_smem_ht;
    std::vector<uint64_t> pending_pages;
    std::vector<uint64_t> pending_subpages;
    uint64_t    pending_smc_gen       = 0;
    bool        pending_reset_prof    = false;
    bool        has_pending           = false;

    uint64_t    smc_gen               = 0;
    std::vector<std::pair<uint64_t, uint64_t>> smc_evicted_log; // (smc_gen, 4KB pfn)

    // Seed / compiled PC / Incremental Macro-Shard catalog (owned by compiler thread)
    std::vector<uint64_t>               seed_fifo;
    std::unordered_set<uint64_t>        all_seeds;
    std::unordered_set<uint64_t>        compiled_pcs;
    std::unordered_set<uint64_t>        bad_seeds;
    std::vector<apex::CachedMacroShard> cached_shards;
    std::unordered_map<uint64_t, uint32_t> cached_pc_to_slot;
    uint64_t                            worker_smc_gen = 0;
    uint64_t                            next_shard_seq = 0;

    // Structural PTX identity of currently loaded R3-FLAT or T2-PAR module (owned by compiler thread)
    bool                    has_loaded_r3_hash  = false;
    std::array<uint8_t, 32> loaded_r3_ptx_hash{};
    int                     loaded_r3_opt_level = 1;
    bool                    has_loaded_t2_hash  = false;
    std::array<uint8_t, 32> loaded_t2_ptx_hash{};

    // Pending asynchronous Tier-3 (Monolithic R3-FLAT -O1/-O3) promotion state (owned by compiler thread)
    struct PendingTier3 {
        bool                    valid = false;
        std::string             ptx;
        apex::ApexEmitConfig    cfg;
        int                     target_opt = 3;
        uint32_t                total_blks = 0;
        uint32_t                max_vpcta  = 4;
        bool                    has_ptbl   = false;
        std::vector<uint64_t>   param_table;
        std::vector<std::pair<uint64_t, uint32_t>> slots;
        std::vector<uint64_t>   ht_img;
        std::vector<uint64_t>   pages;
        std::vector<uint64_t>   subpages;
        std::vector<std::pair<uint64_t, uint64_t>> subpage_hashes;
        std::array<uint8_t, 32> ptx_hash{};
        uint64_t                comp_smc_gen = 0;
        std::chrono::steady_clock::time_point ready_at;
    };
    PendingTier3 pending_t3;

    // Async compiler thread & telemetry
    std::mutex              req_mtx;
    std::condition_variable req_cv;
    std::vector<uint64_t>   req_pcs;
    std::atomic<uint64_t>   worker_smc_gen_acked{0};
    std::atomic<bool>       smc_notify_flag{false};
    std::atomic<bool>       flat_recompile_req{false};
    std::atomic<bool>       stop_flag{false};
    std::atomic<uint64_t>   total_compiles{0};
    std::atomic<double>     total_compile_ms{0.0};
    std::atomic<uint32_t>   active_blocks_atomic{0};
    std::atomic<bool>       active_is_macro_atomic{false};
    std::atomic<uint64_t>   total_smc_shard_evictions{0};
    std::atomic<uint64_t>   total_full_cache_resets{0};
    std::atomic<uint64_t>   total_nursery_compactions{0};
    std::atomic<uint64_t>   total_fifo_shard_evictions{0};
    std::thread             worker;
    cudaStream_t            copy_stream = nullptr;
    std::vector<CUmodule>   retired_mods;

    static inline uint64_t fnv1a_256b(const uint8_t* p) {
        uint64_t h = 0xcbf29ce484222325ULL;
        for (uint32_t i = 0; i < 32u; ++i) {
            uint64_t w = 0;
            std::memcpy(&w, p + i * 8u, 8u);
            h ^= w;
            h *= 0x100000001b3ULL;
        }
        return h;
    }

    static bool upload_const_ptbl(CUmodule mod, const std::vector<uint64_t>& ptbl, cudaStream_t stream = nullptr) {
        if (!mod || ptbl.empty()) return true;
        CUdeviceptr d_ptbl = 0;
        size_t ptbl_bytes = 0;
        if (cuModuleGetGlobal(&d_ptbl, &ptbl_bytes, mod, "c_ptbl") != CUDA_SUCCESS || !d_ptbl) {
            return false;
        }
        size_t copy_bytes = ptbl.size() * sizeof(uint64_t);
        if (copy_bytes > ptbl_bytes) return false;
        if (stream) {
            if (cuMemcpyHtoDAsync(d_ptbl, ptbl.data(), copy_bytes, (CUstream)stream) != CUDA_SUCCESS) {
                return false;
            }
            return (cudaStreamSynchronize(stream) == cudaSuccess);
        }
        return (cuMemcpyHtoD(d_ptbl, ptbl.data(), copy_bytes) == CUDA_SUCCESS);
    }

    bool init(VmState* vm_dev, uint8_t* ram_dev, uint64_t rsz,
              JitSlot* jit_tbl, uint32_t* jit_bmap, uint32_t* host_bmap,
              int maj, int min, uint32_t ncpus = 1, HostBridge* bridge_host = nullptr,
              uint32_t jit_hash_entries = JIT_HASH_SIZE) {
        d_vm        = vm_dev;
        d_ram       = ram_dev;
        ram_size    = rsz;
        num_cpus    = ncpus;
        d_jit_table = jit_tbl;
        d_jit_bmap  = jit_bmap;
        h_jit_bmap  = host_bmap;
        sm_major    = maj;
        sm_minor    = min;
        h_bridge    = bridge_host;
        jit_hash_size = (jit_hash_entries >= 4096u) ? jit_hash_entries : JIT_HASH_SIZE;
        jit_hash_mask = jit_hash_size - 1u;

        if (cuCtxGetCurrent(&cu_ctx) != CUDA_SUCCESS || !cu_ctx) {
            fprintf(stderr, "[ApexJIT] Warning: no current CUDA driver context\n");
            return false;
        }
        if (cudaStreamCreateWithFlags(&copy_stream, cudaStreamNonBlocking) != cudaSuccess) {
            copy_stream = nullptr;
            cudaGetLastError();
            return false;
        }
        cudaMemcpyAsync(&d_prof_counts, &d_vm->prof_counts, sizeof(uint32_t*), cudaMemcpyDeviceToHost, copy_stream);

        if (cudaMalloc(&d_smem_ht, apex::SMEM_HT_SIZE * sizeof(uint64_t)) != cudaSuccess) {
            d_smem_ht = nullptr;
            cudaStreamDestroy(copy_stream); copy_stream = nullptr;
            cudaGetLastError();
            return false;
        }
        cudaMemsetAsync(d_smem_ht, 0, apex::SMEM_HT_SIZE * sizeof(uint64_t), copy_stream);

        size_t num_pages = (size_t)(ram_size >> 12);
        sub_bmap_words = (num_pages + 1) / 2;
        if (cudaMalloc(&d_sub_bmap, sub_bmap_words * sizeof(uint32_t)) != cudaSuccess) {
            d_sub_bmap = nullptr;
            cudaFree(d_smem_ht);
            d_smem_ht = nullptr;
            cudaStreamDestroy(copy_stream); copy_stream = nullptr;
            cudaGetLastError();
            return false;
        }
        cudaMemsetAsync(d_sub_bmap, 0, sub_bmap_words * sizeof(uint32_t), copy_stream);
        cudaMemcpyAsync(&d_vm->jit_sub_bitmap, &d_sub_bmap, sizeof(uint32_t*), cudaMemcpyHostToDevice, copy_stream);

        // Allocate Persistent VRAM L2 host_delta TLB (2048 entries/vCPU for <=64c, 512 for >64c)
        jit_tlb_entries = (num_cpus <= 64u) ? 2048u : 512u;
        size_t tlb_bytes = (size_t)num_cpus * (size_t)jit_tlb_entries * 16ULL;
        size_t ep_bytes  = (size_t)num_cpus * 16ULL;
        if (cudaMalloc(&d_jit_tlb, tlb_bytes) == cudaSuccess &&
            cudaMalloc(&d_jit_tlb_epoch, ep_bytes) == cudaSuccess) {
            cudaMemsetAsync(d_jit_tlb_epoch, 0, ep_bytes, copy_stream);
            cudaMemcpyAsync(&d_vm->jit_tlb, &d_jit_tlb, sizeof(uint64_t*), cudaMemcpyHostToDevice, copy_stream);
            cudaMemcpyAsync(&d_vm->jit_tlb_epoch, &d_jit_tlb_epoch, sizeof(uint64_t*), cudaMemcpyHostToDevice, copy_stream);
            cudaMemcpyAsync(&d_vm->jit_tlb_entries, &jit_tlb_entries, sizeof(uint32_t), cudaMemcpyHostToDevice, copy_stream);
        } else {
            if (d_jit_tlb) { cudaFree(d_jit_tlb); d_jit_tlb = nullptr; }
            if (d_jit_tlb_epoch) { cudaFree(d_jit_tlb_epoch); d_jit_tlb_epoch = nullptr; }
            jit_tlb_entries = 0;
            cudaGetLastError();
        }
        cudaStreamSynchronize(copy_stream);
        // Precompile (or warm-cache load in <0.5ms) relocatable megakernel asynchronously!
        apex::megakernel::start_precompile_async(sm_major, sm_minor, num_cpus > 1u);
        stop_flag.store(false);
        active_blocks_atomic.store(0);
        active_is_macro_atomic.store(false);
        worker = std::thread([this]() { compiler_loop(); });
        return true;
    }

    void shutdown() {
        stop_flag.store(true, std::memory_order_release);
        req_cv.notify_all();
        if (worker.joinable()) worker.join();
        if (std::getenv("GPUVM_JIT_LOG")) {
            fprintf(stderr,
                    "[ApexJIT] Stats: compiles=%llu smc_shard_evictions=%llu nursery_compactions=%llu fifo_shard_evictions=%llu full_cache_resets=%llu\n",
                    (unsigned long long)total_compiles.load(),
                    (unsigned long long)total_smc_shard_evictions.load(),
                    (unsigned long long)total_nursery_compactions.load(),
                    (unsigned long long)total_fifo_shard_evictions.load(),
                    (unsigned long long)total_full_cache_resets.load());
        }
        if (copy_stream)     { cudaStreamDestroy(copy_stream); copy_stream = nullptr; }
        {
            std::lock_guard<std::mutex> mlk(global_cu_module_mutex());
            if (active_mod)      { cuModuleUnload(active_mod); active_mod = nullptr; }
            if (pending_mod)     { cuModuleUnload(pending_mod); pending_mod = nullptr; }
            for (auto m : retired_mods) cuModuleUnload(m);
            retired_mods.clear();
        }
        if (d_smem_ht)       { cudaFree(d_smem_ht);       d_smem_ht       = nullptr; }
        if (d_sub_bmap)      { cudaFree(d_sub_bmap);      d_sub_bmap      = nullptr; }
        if (d_jit_tlb)       { cudaFree(d_jit_tlb);       d_jit_tlb       = nullptr; }
        if (d_jit_tlb_epoch) { cudaFree(d_jit_tlb_epoch); d_jit_tlb_epoch = nullptr; }
    }

    void enqueue_hot_pcs(const uint64_t* pcs, size_t n) {
        if (n == 0) return;
        {
            std::lock_guard<std::mutex> lk(req_mtx);
            for (size_t i = 0; i < n; ++i) {
                if (req_pcs.size() < 16384) req_pcs.push_back(pcs[i]);
            }
        }
        req_cv.notify_one();
    }

    bool is_megakernel_active() const {
        return active_blocks > 0 && active_has_megakernel;
    }

    bool poll_swap(uint32_t cur_jit_epoch, cudaStream_t exec_stream) {
        bool swapped = false;
        size_t bmap_words = ((ram_size >> 12) + 31) / 32;

        // 1) Detect & handle SMC epoch invalidation FIRST (before considering pending_mod!)
        if (active_blocks > 0 && cur_jit_epoch != last_pub_epoch) {
            std::vector<uint32_t> cur_bmap(bmap_words, 0u);
            cudaMemcpyAsync(cur_bmap.data(), d_jit_bmap, bmap_words * sizeof(uint32_t),
                            cudaMemcpyDeviceToHost, exec_stream);
            cudaStreamSynchronize(exec_stream);

            std::unordered_set<uint64_t> evicted_pfns;
            for (uint64_t pfn : active_pages) {
                bool dev_bit = ((pfn >> 5) < bmap_words) &&
                               ((cur_bmap[pfn >> 5] & (1u << (pfn & 31))) != 0);
                bool host_bit = (!h_jit_bmap) || (((pfn >> 5) < bmap_words) &&
                                ((__atomic_load_n(&h_jit_bmap[pfn >> 5], __ATOMIC_ACQUIRE) & (1u << (pfn & 31))) != 0));
                if (!dev_bit || !host_bit) {
                    evicted_pfns.insert(pfn);
                }
            }

            if (!evicted_pfns.empty()) {
                uint64_t new_gen = 0;
                {
                    std::lock_guard<std::mutex> lk(swap_mtx);
                    new_gen = ++smc_gen;
                    for (uint64_t pfn : evicted_pfns) {
                        smc_evicted_log.emplace_back(new_gen, pfn);
                    }
                }
                smc_notify_flag.store(true, std::memory_order_release);

                if (active_is_macro && !active_shard_meta.empty()) {
                    // Fine-Grained Per-Shard SMC Eviction:
                    // Evict ONLY the specific shard(s) whose pages were written; keep active_mod
                    // and ALL unaffected shards 100% LIVE with ZERO full-cache wipe!
                    uint32_t evicted_cnt = 0;
                    for (auto& m : active_shard_meta) {
                        if (!m.valid) continue;
                        bool hit = false;
                        for (uint64_t pfn : m.pages) {
                            if (evicted_pfns.count(pfn)) { hit = true; break; }
                        }
                        if (hit) {
                            m.valid = false;
                            clear_mask_bit(active_valid_mask, m.shard_id);
                            evicted_cnt++;
                        }
                    }

                    std::unordered_set<uint64_t> old_pages(active_pages.begin(), active_pages.end());
                    uint32_t rem_blocks = 0;
                    std::vector<std::pair<uint64_t, uint32_t>> new_slots;
                    std::vector<uint64_t> new_ht, new_pages, new_subpages;
                    uint64_t new_mask[VALID_MASK_WORDS] = {0ULL, 0ULL, 0ULL, 0ULL, 0ULL, 0ULL, 0ULL, 0ULL};
                    rebuild_macro_tables_from_meta(
                        active_shard_meta, rem_blocks, new_slots, new_ht, new_pages, new_subpages, new_mask);

                    total_smc_shard_evictions.fetch_add(evicted_cnt, std::memory_order_relaxed);

                    if (rem_blocks == 0) {
                        cudaStreamSynchronize(exec_stream);
                        retire_active_mod();
                        active_blocks        = 0;
                        active_has_megakernel = false;
                        active_blocks_atomic.store(0, std::memory_order_release);
                        active_is_macro_atomic.store(false, std::memory_order_release);
                        for (uint32_t k = 0; k < VALID_MASK_WORDS; ++k) active_valid_mask[k] = 0ULL;
                        active_shard_meta.clear();
                        published_slots.clear();
                        active_smem_ht.clear();
                        active_pages.clear();
                        active_subpages.clear();
                        cudaMemsetAsync(d_jit_table, 0, sizeof(JitSlot) * jit_hash_size, exec_stream);
                        cudaMemsetAsync(d_smem_ht, 0, apex::SMEM_HT_SIZE * sizeof(uint64_t), exec_stream);
                        cudaMemsetAsync(d_sub_bmap, 0, sub_bmap_words * sizeof(uint32_t), exec_stream);
                        if (h_jit_bmap) std::memset(h_jit_bmap, 0, bmap_words * sizeof(uint32_t));
                        cudaMemsetAsync(d_jit_bmap, 0, bmap_words * sizeof(uint32_t), exec_stream);
                        if (d_prof_counts) cudaMemsetAsync(d_prof_counts, 0, sizeof(uint32_t) * jit_hash_size, exec_stream);
                        if (d_jit_tlb_epoch) cudaMemsetAsync(d_jit_tlb_epoch, 0, (size_t)num_cpus * 16ULL, exec_stream);
                        uint32_t zero_u32 = 0u;
                        cudaMemcpyAsync(&d_vm->jit_active_blocks, &zero_u32, 4, cudaMemcpyHostToDevice, exec_stream);
                        cudaMemcpyAsync(&d_vm->jit_pub_epoch, &zero_u32, 4, cudaMemcpyHostToDevice, exec_stream);
                        cudaStreamSynchronize(exec_stream);
                    } else {
                        // Keep active_mod & active_fn 100% LIVE!
                        active_blocks        = rem_blocks;
                        active_blocks_atomic.store(active_blocks, std::memory_order_release);
                        for (uint32_t k = 0; k < VALID_MASK_WORDS; ++k) active_valid_mask[k] = new_mask[k];
                        published_slots      = std::move(new_slots);
                        active_smem_ht       = std::move(new_ht);
                        active_pages         = std::move(new_pages);
                        active_subpages      = std::move(new_subpages);

                        publish_jit_table(published_slots, cur_jit_epoch, exec_stream);
                        cudaMemcpyAsync(d_smem_ht, active_smem_ht.data(),
                                        apex::SMEM_HT_SIZE * sizeof(uint64_t), cudaMemcpyHostToDevice, exec_stream);
                        publish_sub_bmap(active_subpages, exec_stream);

                        // Clear ONLY dropped pages from h_jit_bmap & d_jit_bmap (preserve concurrent DMA clears)
                        std::unordered_set<uint64_t> keep_pages(active_pages.begin(), active_pages.end());
                        for (uint64_t pfn : old_pages) {
                            if (!keep_pages.count(pfn) && (pfn >> 5) < bmap_words) {
                                cur_bmap[pfn >> 5] &= ~(1u << (pfn & 31));
                                if (h_jit_bmap) {
                                    __atomic_and_fetch(&h_jit_bmap[pfn >> 5], ~(1u << (pfn & 31)), __ATOMIC_SEQ_CST);
                                }
                            }
                        }
                        cudaMemcpyAsync(d_jit_bmap, cur_bmap.data(), bmap_words * sizeof(uint32_t),
                                        cudaMemcpyHostToDevice, exec_stream);
                        // Reset prof_counts so evicted shard's patched functions immediately re-profile at jit_hot_thresh!
                        if (d_prof_counts) cudaMemsetAsync(d_prof_counts, 0, sizeof(uint32_t) * jit_hash_size, exec_stream);
                        if (d_jit_tlb_epoch) cudaMemsetAsync(d_jit_tlb_epoch, 0, (size_t)num_cpus * 16ULL, exec_stream);
                        cudaMemcpyAsync(&d_vm->jit_active_blocks, &active_blocks, 4, cudaMemcpyHostToDevice, exec_stream);
                        cudaMemcpyAsync(&d_vm->jit_pub_epoch, &cur_jit_epoch, 4, cudaMemcpyHostToDevice, exec_stream);
                        cudaStreamSynchronize(exec_stream);
                    }
                    req_cv.notify_all();
                    if (std::getenv("GPUVM_JIT_LOG")) {
                        fprintf(stderr, "[ApexJIT] Fine SMC evicted %u shard(s) (%zu page(s)); kept %u live blks (epoch=%u)\n",
                                evicted_cnt, evicted_pfns.size(), active_blocks, cur_jit_epoch);
                    }
                } else {
                    // Flat / R3-Flat / transient T2-PAR bootstrap: unload active_mod, retain unaffected seeds
                    // and immediately recompile them in background!
                    cudaStreamSynchronize(exec_stream);
                    retire_active_mod();
                    active_blocks        = 0;
                    active_blocks_atomic.store(0, std::memory_order_release);
                    active_is_macro_atomic.store(false, std::memory_order_release);
                    for (uint32_t k = 0; k < VALID_MASK_WORDS; ++k) active_valid_mask[k] = 0ULL;
                    active_shard_meta.clear();
                    published_slots.clear();
                    active_smem_ht.clear();
                    active_pages.clear();
                    active_subpages.clear();
                    cudaMemsetAsync(d_jit_table, 0, sizeof(JitSlot) * jit_hash_size, exec_stream);
                    cudaMemsetAsync(d_smem_ht, 0, apex::SMEM_HT_SIZE * sizeof(uint64_t), exec_stream);
                    cudaMemsetAsync(d_sub_bmap, 0, sub_bmap_words * sizeof(uint32_t), exec_stream);
                    if (h_jit_bmap) std::memset(h_jit_bmap, 0, bmap_words * sizeof(uint32_t));
                    cudaMemsetAsync(d_jit_bmap, 0, bmap_words * sizeof(uint32_t), exec_stream);
                    if (d_prof_counts) cudaMemsetAsync(d_prof_counts, 0, sizeof(uint32_t) * jit_hash_size, exec_stream);
                    if (d_jit_tlb_epoch) cudaMemsetAsync(d_jit_tlb_epoch, 0, (size_t)num_cpus * 16ULL, exec_stream);
                    uint32_t zero_u32 = 0u;
                    cudaMemcpyAsync(&d_vm->jit_active_blocks, &zero_u32, 4, cudaMemcpyHostToDevice, exec_stream);
                    cudaMemcpyAsync(&d_vm->jit_pub_epoch, &zero_u32, 4, cudaMemcpyHostToDevice, exec_stream);
                    cudaStreamSynchronize(exec_stream);
                    flat_recompile_req.store(true, std::memory_order_release);
                    req_cv.notify_all();
                    if (std::getenv("GPUVM_JIT_LOG")) {
                        fprintf(stderr, "[ApexJIT] Flat SMC evicted %zu page(s), retaining unaffected seeds (epoch=%u)\n",
                                evicted_pfns.size(), cur_jit_epoch);
                    }
                }
            } else {
                // Epoch changed without clearing any active JIT page -> refresh slot epochs in-place
                publish_jit_table(published_slots, cur_jit_epoch, exec_stream);
                cudaMemcpyAsync(&d_vm->jit_pub_epoch, &cur_jit_epoch, 4, cudaMemcpyHostToDevice, exec_stream);
                cudaStreamSynchronize(exec_stream);
            }
            last_pub_epoch = cur_jit_epoch;
        }

        // 2) Swap in or fast-rebind any freshly compiled pending module (filtering shards evicted while compiling!)
        {
            std::lock_guard<std::mutex> lk(swap_mtx);
            if (has_pending) {
                cudaStreamSynchronize(exec_stream);
                bool valid_to_swap = true;
                bool had_in_flight_smc = false;
                if (pending_fast_rebind && (!active_mod || !active_fn || active_is_macro)) {
                    valid_to_swap = false;
                }

                // Linearizable in-flight SMC / VRAM-DMA check: verify newly compiled 256B subpages
                // did not change in live VRAM while nvPTXCompiler was compiling in background!
                std::unordered_set<uint64_t> ev_since;
                if (pending_smc_gen < smc_gen) {
                    for (const auto& kv : smc_evicted_log) {
                        if (kv.first > pending_smc_gen) ev_since.insert(kv.second);
                    }
                }
                if (valid_to_swap && !pending_subpage_hashes.empty()) {
                    std::unordered_map<uint64_t, std::array<uint8_t, 4096>> verify_pgs;
                    verify_pgs.reserve(pending_pages.size() + 4);
                    // Queue all unique page readbacks asynchronously on exec_stream, then ONE sync!
                    for (const auto& sh_kv : pending_subpage_hashes) {
                        uint64_t pfn = sh_kv.first >> 4;
                        if (ev_since.count(pfn) || verify_pgs.count(pfn)) continue;
                        auto& buf = verify_pgs[pfn];
                        buf.fill(0);
                        uint64_t pg_off = pfn << 12;
                        if (pg_off < ram_size) {
                            size_t n = (size_t)std::min<uint64_t>(4096ULL, ram_size - pg_off);
                            cudaMemcpyAsync(buf.data(), d_ram + pg_off, n, cudaMemcpyDeviceToHost, exec_stream);
                        }
                    }
                    cudaStreamSynchronize(exec_stream);
                    for (const auto& sh_kv : pending_subpage_hashes) {
                        uint64_t sp = sh_kv.first;
                        uint64_t pfn = sp >> 4;
                        if (ev_since.count(pfn)) continue;
                        auto pit = verify_pgs.find(pfn);
                        if (pit == verify_pgs.end()) continue;
                        uint32_t sub_off = (uint32_t)((sp & 15ULL) << 8);
                        if (fnv1a_256b(pit->second.data() + sub_off) != sh_kv.second) {
                            ev_since.insert(pfn);
                            had_in_flight_smc = true;
                        }
                    }
                    if (had_in_flight_smc) {
                        uint64_t new_gen = ++smc_gen;
                        for (uint64_t pfn : ev_since) {
                            smc_evicted_log.emplace_back(new_gen, pfn);
                        }
                        smc_notify_flag.store(true, std::memory_order_release);
                        req_cv.notify_all();
                    }
                }

                if (valid_to_swap && !ev_since.empty()) {
                    if (!pending_is_macro || pending_shard_meta.empty()) {
                        for (uint64_t pfn : pending_pages) {
                            if (ev_since.count(pfn)) { valid_to_swap = false; break; }
                        }
                    } else {
                        bool any_filtered = false;
                        for (auto& m : pending_shard_meta) {
                            if (!m.valid) continue;
                            for (uint64_t pfn : m.pages) {
                                if (ev_since.count(pfn)) {
                                    m.valid = false;
                                    clear_mask_bit(pending_valid_mask, m.shard_id);
                                    any_filtered = true;
                                    break;
                                }
                            }
                        }
                        if (any_filtered) {
                            uint32_t rem_blocks = 0;
                            std::vector<std::pair<uint64_t, uint32_t>> new_slots;
                            std::vector<uint64_t> new_ht, new_pages, new_subpages;
                            uint64_t new_mask[VALID_MASK_WORDS] = {0ULL, 0ULL, 0ULL, 0ULL, 0ULL, 0ULL, 0ULL, 0ULL};
                            rebuild_macro_tables_from_meta(
                                pending_shard_meta, rem_blocks, new_slots, new_ht, new_pages, new_subpages, new_mask);
                            if (rem_blocks == 0) {
                                valid_to_swap = false;
                            } else {
                                pending_blocks = rem_blocks;
                                for (uint32_t k = 0; k < VALID_MASK_WORDS; ++k) pending_valid_mask[k] = new_mask[k];
                                pending_slots         = std::move(new_slots);
                                pending_smem_ht       = std::move(new_ht);
                                pending_pages         = std::move(new_pages);
                                pending_subpages      = std::move(new_subpages);
                            }
                        }
                    }
                }

                if (!valid_to_swap) {
                    bool was_flat = !pending_is_macro;
                    if (pending_mod) {
                        std::lock_guard<std::mutex> mlk(global_cu_module_mutex());
                        cuModuleUnload(pending_mod);
                    }
                    pending_mod         = nullptr;
                    pending_fn          = nullptr;
                    pending_cubin.clear();
                    pending_link_parts.clear();
                    pending_link_add_mk = false;
                    pending_subpage_hashes.clear();
                    pending_fast_rebind = false;
                    pending_has_ptbl    = false;
                    pending_ptbl.clear();
                    pending_reset_prof  = false;
                    has_pending         = false;
                    if (had_in_flight_smc && d_prof_counts) {
                        cudaMemsetAsync(d_prof_counts, 0, sizeof(uint32_t) * jit_hash_size, exec_stream);
                    }
                    if (h_bridge) {
                        __atomic_store_n(&h_bridge->jit_swap_ready, 0u, __ATOMIC_RELEASE);
                    }
                    {
                        uint32_t z0 = 0u;
                        cudaMemcpyAsync(&d_vm->jit_swap_gpu, &z0, 4, cudaMemcpyHostToDevice, exec_stream);
                    }
                    cudaStreamSynchronize(exec_stream);
                    if (active_blocks == 0 || (was_flat && had_in_flight_smc)) {
                        flat_recompile_req.store(true, std::memory_order_release);
                        req_cv.notify_all();
                    }
                } else {
                    bool apply_ok = true;
                    if (pending_fast_rebind) {
                        if (pending_has_ptbl && !pending_ptbl.empty()) {
                            std::lock_guard<std::mutex> mlk(global_cu_module_mutex());
                            if (!upload_const_ptbl(active_mod, pending_ptbl, exec_stream)) {
                                apply_ok = false;
                            }
                        }
                    } else {
                        // Link & load pending_cubin serialized across VMs to prevent CUDA 13.x driver loader races
                        {
                            std::lock_guard<std::mutex> mlk(global_cu_module_mutex());
                            if (pending_cubin.empty() && !pending_link_parts.empty()) {
                                std::string lerr;
                                if (!apex::link_deferred_cubin_parts(
                                        pending_link_parts, pending_link_add_mk, (num_cpus > 1u), sm_major, sm_minor, pending_cubin, lerr)) {
                                    fprintf(stderr, "[ApexJIT] Deferred cuLink error: %s\n", lerr.c_str());
                                    apply_ok = false;
                                } else if (const char* dump_path = std::getenv("GPUVM_DUMP_CUBIN")) {
                                    if (pending_is_macro && dump_path[0]) {
                                        if (FILE* df = std::fopen(dump_path, "wb")) {
                                            std::fwrite(pending_cubin.data(), 1, pending_cubin.size(), df);
                                            std::fclose(df);
                                        }
                                    }
                                }
                            }
                            pending_link_parts.clear();
                            pending_link_add_mk = false;
                            CUmodule new_mod = pending_mod;
                            CUfunction new_fn = pending_fn;
                            pending_mod = nullptr;
                            pending_fn  = nullptr;
                            if (!new_mod && !pending_cubin.empty()) {
                                auto t_ld0 = std::chrono::steady_clock::now();
                                if (cuModuleLoadData(&new_mod, pending_cubin.data()) != CUDA_SUCCESS || !new_mod) {
                                    new_mod = nullptr;
                                    apply_ok = false;
                                } else if (cuModuleGetFunction(&new_fn, new_mod, "kernel_apex_jit") != CUDA_SUCCESS || !new_fn) {
                                    cuModuleUnload(new_mod);
                                    new_mod = nullptr; new_fn = nullptr;
                                    apply_ok = false;
                                } else {
                                    cuFuncSetAttribute(new_fn, CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES, 65536);
                                    if (pending_has_ptbl && !pending_ptbl.empty()) {
                                        if (!upload_const_ptbl(new_mod, pending_ptbl, exec_stream)) {
                                            cuModuleUnload(new_mod);
                                            new_mod = nullptr; new_fn = nullptr;
                                            apply_ok = false;
                                        }
                                    }
                                    if (apply_ok && std::getenv("GPUVM_JIT_LOG")) {
                                        double ld_ms = std::chrono::duration<double, std::milli>(
                                            std::chrono::steady_clock::now() - t_ld0).count();
                                        if (ld_ms >= 5.0) {
                                            fprintf(stderr, "[ApexJIT] Swap cuModuleLoadData(%.2f MiB, %u blks): %.1fms\n",
                                                    pending_cubin.size() / (1024.0 * 1024.0), pending_blocks, ld_ms);
                                        }
                                    }
                                }
                            }
                            pending_cubin.clear();
                            if (apply_ok && new_mod && new_fn) {
                                retire_active_mod_locked();
                                active_mod            = new_mod;
                                active_fn             = new_fn;
                                active_is_macro       = pending_is_macro;
                                active_has_megakernel = pending_has_megakernel;
                                active_max_vpcta      = pending_max_vpcta;
                            } else {
                                apply_ok = false;
                            }
                        }
                    }

                    if (apply_ok) {
                        active_blocks        = pending_blocks;
                        active_blocks_atomic.store(active_blocks, std::memory_order_release);
                        active_is_macro_atomic.store(active_is_macro, std::memory_order_release);
                        for (uint32_t k = 0; k < VALID_MASK_WORDS; ++k) active_valid_mask[k] = pending_valid_mask[k];
                        active_shard_meta    = std::move(pending_shard_meta);
                        published_slots      = std::move(pending_slots);
                        active_smem_ht       = std::move(pending_smem_ht);
                        active_pages         = std::move(pending_pages);
                        active_subpages      = std::move(pending_subpages);
                        bool do_reset_prof   = pending_reset_prof;

                        publish_jit_table(published_slots, cur_jit_epoch, exec_stream);
                        cudaMemcpyAsync(d_smem_ht, active_smem_ht.data(),
                                        apex::SMEM_HT_SIZE * sizeof(uint64_t), cudaMemcpyHostToDevice, exec_stream);
                        publish_sub_bmap(active_subpages, exec_stream);

                        if (h_jit_bmap) std::memset(h_jit_bmap, 0, bmap_words * sizeof(uint32_t));
                        for (uint64_t pfn : active_pages) {
                            if (h_jit_bmap && (pfn >> 5) < bmap_words) {
                                __atomic_or_fetch(&h_jit_bmap[pfn >> 5], (1u << (pfn & 31)), __ATOMIC_SEQ_CST);
                            }
                        }
                        if (h_jit_bmap) {
                            cudaMemcpyAsync(d_jit_bmap, h_jit_bmap, bmap_words * sizeof(uint32_t),
                                            cudaMemcpyHostToDevice, exec_stream);
                        }
                        if (do_reset_prof && d_prof_counts) {
                            cudaMemsetAsync(d_prof_counts, 0, sizeof(uint32_t) * jit_hash_size, exec_stream);
                        }
                        // Invalidate persistent L2 TLB epoch stamps & bump tlb_epoch so newly-added JIT code pages get fresh SMC write checks!
                        if (d_jit_tlb_epoch) {
                            cudaMemsetAsync(d_jit_tlb_epoch, 0, (size_t)num_cpus * 16ULL, exec_stream);
                        }
                        uint32_t cur_tep = 0;
                        cudaMemcpyAsync(&cur_tep, &d_vm->tlb_epoch, 4, cudaMemcpyDeviceToHost, exec_stream);
                        cudaStreamSynchronize(exec_stream);
                        cur_tep++;
                        cudaMemcpyAsync(&d_vm->tlb_epoch, &cur_tep, 4, cudaMemcpyHostToDevice, exec_stream);
                        last_pub_epoch = cur_jit_epoch;
                        cudaMemcpyAsync(&d_vm->jit_pub_epoch, &last_pub_epoch, 4, cudaMemcpyHostToDevice, exec_stream);
                        cudaMemcpyAsync(&d_vm->jit_active_blocks, &active_blocks, sizeof(uint32_t), cudaMemcpyHostToDevice, exec_stream);
                        swapped = true;
                    }
                    pending_pages.clear();
                    pending_subpage_hashes.clear();
                    pending_link_parts.clear();
                    pending_link_add_mk = false;
                    pending_ptbl.clear();
                    pending_fast_rebind = false;
                    pending_has_ptbl    = false;
                    pending_reset_prof  = false;
                    has_pending         = false;
                    if (h_bridge) {
                        __atomic_store_n(&h_bridge->jit_swap_ready, 0u, __ATOMIC_RELEASE);
                    }
                    {
                        uint32_t z0 = 0u;
                        cudaMemcpyAsync(&d_vm->jit_swap_gpu, &z0, 4, cudaMemcpyHostToDevice, exec_stream);
                    }
                    cudaStreamSynchronize(exec_stream);
                }
            }
            if (!has_pending && worker_smc_gen_acked.load(std::memory_order_acquire) == smc_gen &&
                !smc_evicted_log.empty()) {
                smc_evicted_log.clear();
            }
        }

        return swapped;
    }

    bool launch(uint32_t ncpus, uint32_t max_steps, bool simt_mode, cudaStream_t stream, bool pack_vpcta = false) {
        if (!active_fn || active_blocks == 0) return false;
        uint32_t simt_u32 = simt_mode ? 1u : 0u;
        uint32_t vpcta    = simt_mode ? 32u
                          : ((ncpus <= 64u && !pack_vpcta) ? 1u : std::min<uint32_t>(4u, active_max_vpcta));
        if (vpcta == 0u) vpcta = 1u;
        uint32_t use_hlp  = simt_mode ? 0u : 1u;
        uint32_t threads  = simt_mode ? 32u : ((vpcta + use_hlp) * 32u);
        uint32_t blocks   = (ncpus + vpcta - 1u) / vpcta;

        uint32_t smem_bytes = 32768u + apex::SMEM_HT_SIZE * 8u + 64u;
        if (active_is_macro) {
            smem_bytes += active_max_vpcta * apex::MACRO_SREGS_STRIDE;
        } else {
            smem_bytes += 8u * apex::WT_MAILBOX_BYTES;
            if (active_has_megakernel) smem_bytes += 4u * 256u; // 256B/warp SMEM regfile
        }

        CUresult r = CUDA_ERROR_UNKNOWN;
        if (active_is_macro) {
            void* params[15] = {
                (void*)&d_vm,
                (void*)&d_smem_ht,
                (void*)&d_sub_bmap,
                (void*)&max_steps,
                (void*)&simt_u32,
                (void*)&vpcta,
                (void*)&use_hlp,
                (void*)&active_valid_mask[0],
                (void*)&active_valid_mask[1],
                (void*)&active_valid_mask[2],
                (void*)&active_valid_mask[3],
                (void*)&active_valid_mask[4],
                (void*)&active_valid_mask[5],
                (void*)&active_valid_mask[6],
                (void*)&active_valid_mask[7]
            };
            r = cuLaunchKernel(
                active_fn,
                blocks, 1, 1,
                threads, 1, 1,
                smem_bytes,
                (CUstream)stream,
                params,
                nullptr);
        } else {
            void* params[7] = {
                (void*)&d_vm,
                (void*)&d_smem_ht,
                (void*)&d_sub_bmap,
                (void*)&max_steps,
                (void*)&simt_u32,
                (void*)&vpcta,
                (void*)&use_hlp
            };
            r = cuLaunchKernel(
                active_fn,
                blocks, 1, 1,
                threads, 1, 1,
                smem_bytes,
                (CUstream)stream,
                params,
                nullptr);
        }
        return (r == CUDA_SUCCESS);
    }

private:
    static inline void clear_mask_bit(uint64_t mask[VALID_MASK_WORDS], uint32_t sid) {
        if (sid < 512u) mask[sid >> 6] &= ~(1ULL << (sid & 63u));
    }

    static inline void set_mask_bit(uint64_t mask[VALID_MASK_WORDS], uint32_t sid) {
        if (sid < 512u) mask[sid >> 6] |= (1ULL << (sid & 63u));
    }

    void retire_active_mod_locked() {
        if (active_mod) {
            retired_mods.push_back(active_mod);
            if (retired_mods.size() > 4) {
                cuModuleUnload(retired_mods.front());
                retired_mods.erase(retired_mods.begin());
            }
            active_mod = nullptr;
            active_fn  = nullptr;
        }
    }

    void retire_active_mod() {
        std::lock_guard<std::mutex> mlk(global_cu_module_mutex());
        retire_active_mod_locked();
    }

    void publish_jit_table(const std::vector<std::pair<uint64_t, uint32_t>>& slots, uint32_t cur_jit_epoch,
                           cudaStream_t stream = nullptr) {
        std::vector<JitSlot> h_tbl(jit_hash_size);
        std::memset(h_tbl.data(), 0, sizeof(JitSlot) * jit_hash_size);
        // Slots are ordered descending by seq_id (newest phase first) -> first writer wins!
        for (const auto& kv : slots) {
            uint32_t hidx = (uint32_t)((kv.first >> 1) & jit_hash_mask);
            if (h_tbl[hidx].block_id == 0u) {
                h_tbl[hidx] = JitSlot{kv.first, kv.second, cur_jit_epoch};
            }
        }
        cudaMemcpyAsync(d_jit_table, h_tbl.data(), sizeof(JitSlot) * jit_hash_size, cudaMemcpyHostToDevice, stream);
        cudaStreamSynchronize(stream);
    }

    void publish_sub_bmap(const std::vector<uint64_t>& subpages, cudaStream_t stream = nullptr) {
        std::vector<uint32_t> h_sub(sub_bmap_words, 0u);
        for (uint64_t sp : subpages) {
            uint64_t pfn = sp >> 4;
            uint32_t sub = (uint32_t)(sp & 15u);
            uint64_t widx = pfn >> 1;
            uint32_t shift = (uint32_t)((pfn & 1u) * 16u + sub);
            if (widx < sub_bmap_words) h_sub[widx] |= (1u << shift);
        }
        cudaMemcpyAsync(d_sub_bmap, h_sub.data(), sub_bmap_words * sizeof(uint32_t), cudaMemcpyHostToDevice, stream);
        cudaStreamSynchronize(stream);
    }

    static void rebuild_macro_tables_from_meta(
        const std::vector<ActiveShardMeta>& metas,
        uint32_t& out_blocks,
        std::vector<std::pair<uint64_t, uint32_t>>& out_slots,
        std::vector<uint64_t>& out_ht,
        std::vector<uint64_t>& out_pages,
        std::vector<uint64_t>& out_subpages,
        uint64_t out_mask[VALID_MASK_WORDS])
    {
        out_blocks  = 0;
        for (uint32_t k = 0; k < VALID_MASK_WORDS; ++k) out_mask[k] = 0ULL;
        out_slots.clear();
        out_ht.assign(apex::SMEM_HT_SIZE, 0ULL);

        std::vector<size_t> order;
        order.reserve(metas.size());
        for (size_t i = 0; i < metas.size(); ++i) {
            if (metas[i].valid) order.push_back(i);
        }
        std::sort(order.begin(), order.end(), [&](size_t a, size_t b) {
            return metas[a].seq_id > metas[b].seq_id;
        });

        std::unordered_set<uint64_t> pg_set, spg_set;
        for (size_t idx : order) {
            const auto& m = metas[idx];
            out_blocks += m.num_blocks;
            set_mask_bit(out_mask, m.shard_id);
            for (uint64_t p : m.pages) pg_set.insert(p);
            for (uint64_t sp : m.subpages256) spg_set.insert(sp);
            for (const auto& kv : m.slots) {
                out_slots.push_back(kv);
                uint64_t off = kv.first - PHYS_RAM_BASE;
                uint32_t h = (uint32_t)(((off >> 1) ^ (off >> 12)) & apex::SMEM_HT_MASK);
                if (out_ht[h] == 0ULL) {
                    out_ht[h] = (off << 16) | (uint64_t)kv.second;
                } else if (out_ht[(h + 1u) & apex::SMEM_HT_MASK] == 0ULL) {
                    out_ht[(h + 1u) & apex::SMEM_HT_MASK] = (off << 16) | (uint64_t)kv.second;
                }
            }
        }
        out_pages.assign(pg_set.begin(), pg_set.end());
        out_subpages.assign(spg_set.begin(), spg_set.end());
    }

    bool has_any_occupied_shard() const {
        for (const auto& cm : cached_shards) {
            if (cm.occupied) return true;
        }
        return false;
    }

    int32_t find_open_nursery_shard() const {
        int32_t best = -1;
        uint64_t best_seq = 0;
        for (uint32_t s = 0; s < (uint32_t)cached_shards.size(); ++s) {
            const auto& cm = cached_shards[s];
            if (!cm.occupied || cm.is_sealed) continue;
            if (cm.num_blocks < apex::NURSERY_SEAL_BLOCKS && cm.slots.size() < apex::NURSERY_SEAL_SLOTS) {
                if (best < 0 || cm.seq_id > best_seq) {
                    best = (int32_t)s;
                    best_seq = cm.seq_id;
                }
            }
        }
        return best;
    }

    void erase_shard_catalog_entries(const apex::CachedMacroShard& cm) {
        for (uint64_t pc : cm.all_insn_pcs) {
            compiled_pcs.erase(pc);
            all_seeds.erase(pc);
        }
        for (uint64_t pc : cm.all_block_pcs) {
            compiled_pcs.erase(pc);
            all_seeds.erase(pc);
        }
        for (const auto& kv : cm.slots) {
            cached_pc_to_slot.erase(kv.first);
            all_seeds.erase(kv.first);
        }
    }

    void prune_seed_fifo() {
        if (seed_fifo.empty()) return;
        std::vector<uint64_t> kept;
        kept.reserve(seed_fifo.size());
        for (uint64_t s : seed_fifo) {
            if (all_seeds.count(s)) kept.push_back(s);
        }
        seed_fifo.swap(kept);
    }

    bool drain_smc_evictions() {
        smc_notify_flag.store(false, std::memory_order_release);
        std::unordered_set<uint64_t> evicted_pfns;
        uint64_t latest_gen = worker_smc_gen;
        {
            std::lock_guard<std::mutex> lk(swap_mtx);
            if (smc_gen == worker_smc_gen) return false;
            latest_gen = smc_gen;
            for (const auto& kv : smc_evicted_log) {
                if (kv.first > worker_smc_gen) evicted_pfns.insert(kv.second);
            }
        }
        worker_smc_gen = latest_gen;
        worker_smc_gen_acked.store(latest_gen, std::memory_order_release);

        if (evicted_pfns.empty()) return false;

        pending_t3.valid = false;
        if (!has_any_occupied_shard()) {
            has_loaded_r3_hash = false;
            has_loaded_t2_hash = false;
        }

        auto is_evicted_pc = [&](uint64_t pc) -> bool {
            return (pc >= PHYS_RAM_BASE) && (evicted_pfns.count((pc - PHYS_RAM_BASE) >> 12) > 0);
        };

        // Always allow previously-bad PCs on patched pages to be retried
        for (auto it = bad_seeds.begin(); it != bad_seeds.end(); ) {
            if (is_evicted_pc(*it)) it = bad_seeds.erase(it);
            else ++it;
        }

        if (has_any_occupied_shard()) {
            // Macro-Shard mode: evict ONLY the specific cached shard(s) touching evicted_pfns!
            for (uint32_t s = 0; s < (uint32_t)cached_shards.size(); ++s) {
                auto& cm = cached_shards[s];
                if (!cm.occupied) continue;
                bool hit = false;
                for (uint64_t pfn : cm.pages) {
                    if (evicted_pfns.count(pfn)) { hit = true; break; }
                }
                if (hit) {
                    erase_shard_catalog_entries(cm);
                    cm.clear_slot(s);
                }
            }
            while (!cached_shards.empty() && !cached_shards.back().occupied) {
                cached_shards.pop_back();
            }
        }

        // Remove any remaining PCs on evicted_pfns from compiled_pcs / all_seeds / seed_fifo
        for (auto it = compiled_pcs.begin(); it != compiled_pcs.end(); ) {
            if (is_evicted_pc(*it)) it = compiled_pcs.erase(it);
            else ++it;
        }
        for (auto it = all_seeds.begin(); it != all_seeds.end(); ) {
            if (is_evicted_pc(*it)) it = all_seeds.erase(it);
            else ++it;
        }
        prune_seed_fifo();
        return true;
    }

    // Background asynchronous Tier-3 (Monolithic R3-FLAT -O1/-O3) promotion when region is quiescent!
    void run_pending_tier3() {
        if (!pending_t3.valid || stop_flag.load(std::memory_order_acquire)) return;
        PendingTier3 job = std::move(pending_t3);
        pending_t3.valid = false;

        job.cfg.ptx_opt_level     = job.target_opt;
        job.cfg.disable_opt_const = true;

        auto t0 = std::chrono::steady_clock::now();
        std::vector<uint8_t> cubin;
        std::vector<apex::DeferredLinkPart> link_parts;
        apex::ApexCompileStats st;
        std::string err;
        bool ok = apex::compile_apex_ptx(job.ptx, job.cfg, false, cubin, st, err,
                                         job.cfg.use_megakernel ? &link_parts : nullptr);
        if (!ok || (cubin.empty() && link_parts.empty())) return;

        // Zero-pause background nvlink on compiler thread before touching swap_mtx!
        bool link_add_mk = job.cfg.use_megakernel && !link_parts.empty();
        double nvlink_ms = 0.0;
        bool used_nvlink = false;
        if (cubin.empty() && !link_parts.empty()) {
            std::string nvl_err;
            if (apex::nvlink_cubin_parts(link_parts, link_add_mk, (num_cpus > 1u), sm_major, sm_minor,
                                         cubin, nvl_err, &nvlink_ms)) {
                link_parts.clear();
                link_add_mk = false;
                used_nvlink = true;
            } else if (apex::is_nvlink_enabled() && std::getenv("GPUVM_JIT_LOG")) {
                fprintf(stderr, "[ApexJIT] T3 nvlink fallback to cuLink: %s\n", nvl_err.c_str());
            }
        }

        // Abort hot-swap if VM is stopping, SMC occurred, or new seeds arrived during Tier-3 compile
        if (stop_flag.load(std::memory_order_acquire) ||
            smc_notify_flag.load(std::memory_order_acquire) ||
            flat_recompile_req.load(std::memory_order_acquire) ||
            job.comp_smc_gen != worker_smc_gen) {
            return;
        }
        {
            std::lock_guard<std::mutex> lk(swap_mtx);
            if (job.comp_smc_gen != smc_gen) return;
        }
        {
            std::lock_guard<std::mutex> lk(req_mtx);
            bool has_new_seed = false;
            for (uint64_t ppc : req_pcs) {
                if (ppc >= PHYS_RAM_BASE && (ppc - PHYS_RAM_BASE) + 2 <= ram_size && !(ppc & 1ULL) &&
                    !compiled_pcs.count(ppc) && !bad_seeds.count(ppc)) {
                    has_new_seed = true;
                    break;
                }
            }
            if (has_new_seed) return;
        }

        auto t1 = std::chrono::steady_clock::now();
        double comp_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
        total_compiles.fetch_add(1);
        total_compile_ms.store(total_compile_ms.load() + comp_ms);

        has_loaded_r3_hash  = true;
        loaded_r3_ptx_hash  = job.ptx_hash;
        loaded_r3_opt_level = job.target_opt;
        has_loaded_t2_hash  = false;

        if (std::getenv("GPUVM_JIT_LOG")) {
            fprintf(stderr, "[ApexJIT] #%llu T3-R3FLAT-O%d total=%u%s | ptx=%.1fms%s\n",
                    (unsigned long long)total_compiles.load(), job.target_opt, job.total_blks,
                    st.cache_hit ? " [CACHE]" : "", comp_ms,
                    used_nvlink ? " [BG-NVLINK]" : " (deferred cuLink)");
        }

        {
            std::lock_guard<std::mutex> lk(swap_mtx);
            if (pending_mod) cuModuleUnload(pending_mod);
            pending_mod            = nullptr;
            pending_fn             = nullptr;
            pending_cubin          = std::move(cubin);
            pending_link_parts     = std::move(link_parts);
            pending_link_add_mk    = link_add_mk;
            pending_subpage_hashes = std::move(job.subpage_hashes);
            pending_blocks         = job.total_blks;
            pending_is_macro       = false;
            pending_has_megakernel = job.cfg.use_megakernel;
            pending_max_vpcta      = job.max_vpcta;
            pending_fast_rebind    = false;
            pending_has_ptbl       = job.has_ptbl;
            pending_ptbl           = std::move(job.param_table);
            for (uint32_t k = 0; k < VALID_MASK_WORDS; ++k) pending_valid_mask[k] = 0ULL;
            pending_shard_meta.clear();
            pending_slots         = std::move(job.slots);
            pending_smem_ht       = std::move(job.ht_img);
            pending_pages         = std::move(job.pages);
            pending_subpages      = std::move(job.subpages);
            pending_smc_gen       = job.comp_smc_gen;
            pending_reset_prof    = false;
            has_pending           = true;
            if (h_bridge) {
                __atomic_store_n(&h_bridge->jit_swap_ready, 1u, __ATOMIC_RELEASE);
            }
        }
    }

    void compiler_loop() {
        if (cu_ctx) cuCtxSetCurrent(cu_ctx);
        auto last_big_macro_t = std::chrono::steady_clock::now() - std::chrono::seconds(10);

        while (!stop_flag.load(std::memory_order_acquire)) {
            drain_smc_evictions();

            std::vector<uint64_t> batch;
            {
                std::unique_lock<std::mutex> lk(req_mtx);
                if (req_pcs.empty() &&
                    !flat_recompile_req.load(std::memory_order_acquire) &&
                    !smc_notify_flag.load(std::memory_order_acquire)) {
                    if (pending_t3.valid) {
                        req_cv.wait_until(lk, pending_t3.ready_at, [&]() {
                            return !req_pcs.empty() ||
                                   stop_flag.load(std::memory_order_acquire) ||
                                   flat_recompile_req.load(std::memory_order_acquire) ||
                                   smc_notify_flag.load(std::memory_order_acquire);
                        });
                    } else {
                        req_cv.wait_for(lk, std::chrono::milliseconds(5), [&]() {
                            return !req_pcs.empty() ||
                                   stop_flag.load(std::memory_order_acquire) ||
                                   flat_recompile_req.load(std::memory_order_acquire) ||
                                   smc_notify_flag.load(std::memory_order_acquire);
                        });
                    }
                }
                if (!req_pcs.empty()) batch.swap(req_pcs);
            }

            if (stop_flag.load(std::memory_order_acquire)) break;
            drain_smc_evictions();
            bool do_flat_recomp = flat_recompile_req.exchange(false, std::memory_order_acq_rel);

            if (batch.empty() && !do_flat_recomp) {
                if (pending_t3.valid && std::chrono::steady_clock::now() >= pending_t3.ready_at) {
                    run_pending_tier3();
                }
                continue;
            }

            // Filter genuinely new uncompiled seeds
            std::vector<uint64_t> fresh;
            for (uint64_t ppc : batch) {
                if (ppc < PHYS_RAM_BASE || (ppc - PHYS_RAM_BASE) + 2 > ram_size || (ppc & 1ULL)) continue;
                if (compiled_pcs.count(ppc) || bad_seeds.count(ppc)) continue;
                if (all_seeds.insert(ppc).second) { seed_fifo.push_back(ppc); fresh.push_back(ppc); }
            }
            if (fresh.empty() && (!do_flat_recomp || seed_fifo.empty() || has_any_occupied_shard())) {
                if (pending_t3.valid && std::chrono::steady_clock::now() >= pending_t3.ready_at) {
                    run_pending_tier3();
                }
                continue;
            }

            // Defer clearing pending_t3 until we confirm new seeds actually change the compiled CFG/hash
            const bool prev_t3_valid = pending_t3.valid;
            pending_t3.valid = false;

            // Zero-Debounce First-Compile & Active-Burst Adaptive Quiescence (skip on immediate Flat post-SMC recompile!)
            // Once macro catalog exceeds 2,048 blocks (full Linux + Xorg userspace, above all microbenchmarks),
            // batch wider parallel bursts with scaled cooldown so new code compiles in ~15-22 zero-pause nvlink swaps
            // instead of 60+ tiny swaps that trigger repeated large cuModuleLoadData pauses!
            if (!fresh.empty()) {
                uint32_t cur_blks = active_blocks_atomic.load(std::memory_order_acquire);
                bool macro_active = has_any_occupied_shard();
                bool big_macro    = (macro_active && cur_blks >= 2048u);
                int cooldown_rem_us = 0;
                if (big_macro) {
                    const int target_cd_us = (cur_blks >= 24000u) ? 4500000
                                           : (cur_blks >= 8000u)  ? 3000000
                                           : 1800000;
                    auto since_us = std::chrono::duration_cast<std::chrono::microseconds>(
                        std::chrono::steady_clock::now() - last_big_macro_t).count();
                    if (since_us < target_cd_us) cooldown_rem_us = (int)(target_cd_us - since_us);
                }
                const int step_us = (cur_blks == 0) ? 500 : (big_macro ? 25000 : 4000);
                const int extra_wait_us = (big_macro && cur_blks >= 8000u) ? 1500000 : 500000;
                const int cap_us  = (cur_blks == 0) ? 2000
                                  : (!macro_active ? 100000
                                  : (big_macro ? (cooldown_rem_us + extra_wait_us)
                                               : ((cur_blks >= 500u) ? 280000 : 120000)));
                int waited_us   = 0;
                int quiet_polls = 0;
                while (waited_us < cap_us && !stop_flag.load(std::memory_order_acquire)) {
                    std::this_thread::sleep_for(std::chrono::microseconds(step_us));
                    waited_us += step_us;
                    size_t got = 0;
                    {
                        std::lock_guard<std::mutex> lk(req_mtx);
                        if (!req_pcs.empty()) {
                            for (uint64_t ppc : req_pcs) {
                                if (ppc < PHYS_RAM_BASE || (ppc - PHYS_RAM_BASE) + 2 > ram_size || (ppc & 1ULL)) continue;
                                if (compiled_pcs.count(ppc) || bad_seeds.count(ppc)) continue;
                                if (all_seeds.insert(ppc).second) { seed_fifo.push_back(ppc); fresh.push_back(ppc); got++; }
                            }
                            req_pcs.clear();
                        }
                    }
                    if (got == 0) {
                        quiet_polls++;
                        if (big_macro) {
                            size_t min_burst = (cur_blks >= 24000u) ? 96u : (cur_blks >= 8000u ? 64u : 32u);
                            if (waited_us >= cooldown_rem_us && (fresh.size() >= 256u || (fresh.size() >= min_burst && quiet_polls >= 4))) break;
                        } else {
                            int need_q = (cur_blks == 0) ? 2
                                       : ((macro_active && cur_blks >= 500 && fresh.size() < 32) ? 16 : 5);
                            if (quiet_polls >= need_q) break;
                        }
                    } else {
                        quiet_polls = 0;
                        if (big_macro && waited_us >= cooldown_rem_us && fresh.size() >= 384u) break;
                    }
                }
                // Avoid paying a full 350..508-shard nvlink + cuModuleLoadData swap for a tiny 1..15 seed trickle!
                if (big_macro && cur_blks >= 32000u && fresh.size() < 16u && !stop_flag.load(std::memory_order_acquire)) {
                    std::lock_guard<std::mutex> lk(req_mtx);
                    for (uint64_t s : fresh) {
                        all_seeds.erase(s);
                        if (req_pcs.size() < 16384) req_pcs.push_back(s);
                    }
                    prune_seed_fifo();
                    continue;
                }
            }
            if (stop_flag.load(std::memory_order_acquire)) break;

            // Catch any SMC that fired during the quiescence window BEFORE reading guest RAM!
            if (drain_smc_evictions()) {
                std::vector<uint64_t> refiltered;
                refiltered.reserve(fresh.size());
                for (uint64_t ppc : fresh) {
                    if (!compiled_pcs.count(ppc) && !bad_seeds.count(ppc)) {
                        if (all_seeds.insert(ppc).second) seed_fifo.push_back(ppc);
                        refiltered.push_back(ppc);
                    }
                }
                fresh.swap(refiltered);
                if (fresh.empty() && (!do_flat_recomp || seed_fifo.empty() || has_any_occupied_shard())) continue;
            }
            const uint64_t comp_smc_gen = worker_smc_gen;

            // Snapshot jit_epoch BEFORE reading guest RAM bytes so concurrent DMA-SMC during discovery is caught!
            uint32_t snap_epoch = 0;
            cudaMemcpyAsync(&snap_epoch, &d_vm->jit_epoch, 4, cudaMemcpyDeviceToHost, copy_stream);
            cudaStreamSynchronize(copy_stream);

            // Build cached 4KB VRAM reader for fast CFG discovery (< 1 ms!)
            std::unordered_map<uint64_t, std::array<uint8_t, 4096>> page_cache;
            auto read_u16 = [&](uint64_t phys_pc, uint16_t& out) -> bool {
                if (phys_pc < PHYS_RAM_BASE) return false;
                uint64_t off = phys_pc - PHYS_RAM_BASE;
                if (off + 2 > ram_size) return false;
                uint64_t pfn = off >> 12;
                auto it = page_cache.find(pfn);
                if (it == page_cache.end()) {
                    std::array<uint8_t, 4096> buf{};
                    uint64_t pg_off = pfn << 12;
                    size_t n = (size_t)std::min<uint64_t>(4096ULL, ram_size - pg_off);
                    if (cudaMemcpyAsync(buf.data(), d_ram + pg_off, n, cudaMemcpyDeviceToHost, copy_stream) != cudaSuccess)
                        return false;
                    cudaStreamSynchronize(copy_stream);
                    it = page_cache.emplace(pfn, buf).first;
                }
                uint32_t po = (uint32_t)(off & 0xFFFu);
                out = (uint16_t)it->second[po] | ((uint16_t)it->second[po + 1] << 8);
                return true;
            };

            auto t_comp0 = std::chrono::steady_clock::now();
            bool do_merge = !std::getenv("GPUVM_NO_MERGE");

            apex::RegionInfo reg;
            bool is_incr_append = has_any_occupied_shard();
            int32_t nursery_sid = -1;
            std::vector<uint64_t> saved_nursery_insns;
            std::vector<std::pair<uint64_t, uint32_t>> saved_nursery_slots;

            uint32_t cur_blks_now = active_blocks_atomic.load(std::memory_order_acquire);
            uint32_t eff_incr_batch = (cur_blks_now >= 2048u) ? 3072u : MAX_INCR_BATCH;
            uint32_t max_disc_budget = 4096u;
            // Above 4,096 blocks (large OS/userspace working sets), restrict incremental CFG closure
            // to intra-procedural + tail-call blocks (call_depth=0) so cold error-handling callees
            // never bloat the 508-shard cache or linked CUBIN; truly hot callees get seeded directly!
            const uint32_t incr_call_depth = (cur_blks_now >= 4096u)
                ? ((num_cpus >= 64u && cur_blks_now < 30000u) ? 1u : 0u)
                : UINT32_MAX;

            if (is_incr_append) {
                nursery_sid = find_open_nursery_shard();
                if (nursery_sid >= 0) {
                    // Nursery Tail-Shard Compaction:
                    // Merge open nursery shard's seeds with `fresh` and recompile ONLY that tail shard in-place!
                    const auto& nsh = cached_shards[(size_t)nursery_sid];
                    saved_nursery_insns = nsh.all_insn_pcs;
                    saved_nursery_slots = nsh.slots;
                    for (uint64_t pc : saved_nursery_insns) compiled_pcs.erase(pc);

                    std::vector<uint64_t> comb_seeds;
                    comb_seeds.reserve(nsh.seed_pcs.size() + fresh.size());
                    std::unordered_set<uint64_t> seen;
                    for (uint64_t pc : nsh.seed_pcs) {
                        if (seen.insert(pc).second) comb_seeds.push_back(pc);
                    }
                    for (uint64_t pc : fresh) {
                        if (seen.insert(pc).second) comb_seeds.push_back(pc);
                    }
                    max_disc_budget = nsh.num_blocks + eff_incr_batch;
                    apex::discover_non_overlapping_cfg(comb_seeds, ram_size, max_disc_budget, do_merge, read_u16, reg, &compiled_pcs, incr_call_depth);

                    // Verify at least one genuinely new `fresh` PC was discovered (avoid useless nursery recompiles!)
                    bool any_fresh_ok = false;
                    for (uint64_t s : fresh) {
                        if (reg.pc_to_bid.count(s)) { any_fresh_ok = true; break; }
                    }
                    if (!any_fresh_ok) {
                        for (uint64_t pc : saved_nursery_insns) compiled_pcs.insert(pc);
                        for (uint64_t s : fresh) bad_seeds.insert(s);
                        continue;
                    }
                } else {
                    // All existing shards are sealed -> discover ONLY brand-new blocks!
                    max_disc_budget = eff_incr_batch;
                    apex::discover_non_overlapping_cfg(fresh, ram_size, max_disc_budget, do_merge, read_u16, reg, &compiled_pcs, incr_call_depth);
                }
            } else {
                // Flat / initial promotion phase: discover full connected CFG from all_seeds!
                // Sort seeds ascending & allow 8192 raw pre-compaction leaders so mid-block
                // profiling seeds never prematurely truncate CFG discovery before compact_cfg_fallthroughs!
                std::vector<uint64_t> seed_vec(seed_fifo.begin(), seed_fifo.end());
                std::sort(seed_vec.begin(), seed_vec.end());
                max_disc_budget = 8192u;
                apex::discover_non_overlapping_cfg(seed_vec, ram_size, max_disc_budget, do_merge, read_u16, reg, nullptr);
            }

            // Verify jit_epoch did not change while guest RAM pages were being read into page_cache!
            uint32_t post_disc_epoch = snap_epoch;
            cudaMemcpyAsync(&post_disc_epoch, &d_vm->jit_epoch, 4, cudaMemcpyDeviceToHost, copy_stream);
            cudaStreamSynchronize(copy_stream);
            if (post_disc_epoch != snap_epoch) {
                if (nursery_sid >= 0) {
                    for (uint64_t pc : saved_nursery_insns) compiled_pcs.insert(pc);
                }
                // Re-queue fresh seeds so next iteration re-reads consistent guest RAM after SMC settles!
                {
                    std::lock_guard<std::mutex> lk(req_mtx);
                    for (uint64_t s : fresh) {
                        all_seeds.erase(s);
                        if (req_pcs.size() < 16384) req_pcs.push_back(s);
                    }
                }
                prune_seed_fifo();
                if (do_flat_recomp) flat_recompile_req.store(true, std::memory_order_release);
                continue;
            }

            if (reg.blocks.empty()) {
                if (nursery_sid >= 0) {
                    for (uint64_t pc : saved_nursery_insns) compiled_pcs.insert(pc);
                }
                for (uint64_t s : fresh) bad_seeds.insert(s);
                continue;
            }
            // IMPORTANT: Do NOT blacklist deferred seeds into `bad_seeds` if `discover_non_overlapping_cfg`
            // stopped due to `max_disc_budget` (note: linear-chain merging reduces post-merge reg.blocks.size(),
            // so budget exhaustion can occur whenever reg.blocks.size() >= max_disc_budget / 4)!
            const bool budget_possibly_hit = (reg.blocks.size() * 4u >= max_disc_budget);
            std::vector<uint64_t> deferred_seeds;
            for (uint64_t s : fresh) {
                if (!reg.pc_to_bid.count(s) && !compiled_pcs.count(s)) {
                    if (is_incr_append && budget_possibly_hit) {
                        deferred_seeds.push_back(s);
                    } else {
                        bad_seeds.insert(s);
                    }
                }
            }
            if (!deferred_seeds.empty()) {
                std::lock_guard<std::mutex> lk(req_mtx);
                for (uint64_t s : deferred_seeds) {
                    all_seeds.erase(s);
                    if (req_pcs.size() < 16384) req_pcs.push_back(s);
                }
                prune_seed_fifo();
            }

            apex::ApexEmitConfig cfg;
            cfg.sm_major          = sm_major;
            cfg.sm_minor          = sm_minor;
            cfg.ptx_opt_level     = 1;     // Tier-2 Fast -O1 first!
            if (const char* t2o = std::getenv("GPUVM_T2_OPT")) {
                cfg.ptx_opt_level = std::atoi(t2o);
            }
            cfg.disable_opt_const = true;
            cfg.use_ras           = !std::getenv("GPUVM_NO_RAS");
            cfg.use_smem_ht       = !std::getenv("GPUVM_NO_SMEM_HT");
            cfg.use_stlf          = !std::getenv("GPUVM_NO_STLF");
            cfg.use_coalesce      = !std::getenv("GPUVM_NO_COALESCE");
            cfg.use_warp_turbo    = !std::getenv("GPUVM_NO_WT");
            cfg.use_warp_turbo2   = cfg.use_warp_turbo && !std::getenv("GPUVM_NO_WT2");
            cfg.use_rvv_jit       = !std::getenv("GPUVM_NO_RVV");
            cfg.use_helper_warp   = true;
            cfg.smp_coherent      = (num_cpus > 1u);
            cfg.use_megakernel    = (apex::megakernel::get_precompiled_cubin_if_ready(sm_major, sm_minor, cfg.smp_coherent) != nullptr);
            cfg.smem_tlb_bytes    = 32768;
            cfg.auto_brx_thresh   = 32;
            if (std::getenv("GPUVM_FORCE_ZERO_BACKEDGE")) cfg.tlb_miss_mode = apex::TlbMissMode::ZERO_BACKEDGE;

            apex::r3::R3OptConfig r3_cfg;
            r3_cfg.flat_block_limit = FLAT_BLOCK_LIMIT;
            apex::r3::OutlinePlan oplan;
            const bool allow_r3 = !std::getenv("GPUVM_NO_R3_OPT");
            if (!is_incr_append && allow_r3) {
                apex::r3::compact_cfg_fallthroughs(reg);
            }
            bool use_r3_flat = !is_incr_append && allow_r3 &&
                               apex::r3::can_use_r3_flat(reg, r3_cfg, &oplan) &&
                               (oplan.has_outlining || reg.blocks.size() <= 200 || (reg.has_rvv_warp && reg.blocks.size() <= 400));
            bool use_macro = !use_r3_flat && (is_incr_append || (reg.blocks.size() > 200));
            uint32_t max_vpcta = (num_cpus > 2048u) ? 32u : 4u;

            int t3_opt = (use_r3_flat && reg.has_fp && reg.blocks.size() <= 160) ? 3 : 1;
            bool allow_t2_par = !std::getenv("GPUVM_NO_T2_PAR");
            // Launch instant T2-PAR parallel Macro-Shards on cold cache miss BOTH for FP regions
            // (37..160 blks) AND large outlined regions (>200 blks, e.g. 2,850-blk branchy OS!), while
            // R3-FLAT compiles asynchronously in the Tier-3 background thread with ZERO GPU stall!
            bool want_t2_par_bootstrap = use_r3_flat && allow_t2_par && !reg.has_rvv_warp &&
                ((reg.has_fp && reg.blocks.size() > 36 && reg.blocks.size() <= 160 && !oplan.has_outlining) ||
                 (reg.blocks.size() > 200));
            bool want_tier3 = want_t2_par_bootstrap || (use_r3_flat && reg.has_fp && reg.blocks.size() <= 160);

            auto t_disc = std::chrono::steady_clock::now();
            std::vector<std::pair<uint64_t, uint64_t>> new_subpage_hashes;
            new_subpage_hashes.reserve(reg.subpages256.size());
            for (uint64_t sp : reg.subpages256) {
                auto pit = page_cache.find(sp >> 4);
                if (pit != page_cache.end()) {
                    uint32_t sub_off = (uint32_t)((sp & 15ULL) << 8);
                    new_subpage_hashes.emplace_back(sp, fnv1a_256b(pit->second.data() + sub_off));
                }
            }
            std::vector<uint8_t> cubin;
            std::vector<apex::DeferredLinkPart> link_parts;
            bool link_add_mk = false;
            std::vector<uint64_t> ht_img;
            std::vector<std::pair<uint64_t, uint32_t>> slots;
            std::vector<uint64_t> pages, subpages;
            std::vector<uint64_t> param_table;
            std::vector<ActiveShardMeta> shard_metas;
            uint64_t valid_mask[VALID_MASK_WORDS] = {0ULL, 0ULL, 0ULL, 0ULL, 0ULL, 0ULL, 0ULL, 0ULL};
            bool has_ptbl = false;
            bool fast_rebind = false;
            bool was_cache_hit = false;
            bool used_t2_par = false;
            bool final_is_macro = use_macro;
            uint32_t total_blks = 0;
            bool ok = false;
            bool reset_prof = false;
            uint32_t dbg_mg = 0, dbg_sh = 1;
            int dbg_max_regs = 0, dbg_max_spills = 0, dbg_disp_regs = 0, dbg_disp_stack = 0;
            apex::r3::R3OptStats r3_st;
            std::string r3_ptx_for_t3;
            apex::r3::R3DispatchArtifacts t3_r3_art;
            std::array<uint8_t, 32> r3_ptx_hash{};
            bool loaded_tier3_directly = false;
            std::vector<apex::CachedMacroShard> fifo_evicted;

            if (!use_macro) {
                apex::ApexCompileStats st;
                std::string err;
                if (use_r3_flat) {
                    apex::r3::R3DispatchArtifacts r3_art;
                    std::string ptx = apex::r3::emit_apex_r3_flat_ptx(reg, cfg, r3_cfg, r3_st, r3_art, &oplan);
                    r3_ptx_hash = apex::cache::sha256_bytes(ptx.data(), ptx.size());

                    // 1a. Skip redundant Tier-2 parallel recompile when new seed yielded identical CFG!
                    if (has_loaded_t2_hash &&
                        r3_ptx_hash == loaded_t2_ptx_hash &&
                        active_blocks_atomic.load(std::memory_order_acquire) > 0 &&
                        active_is_macro_atomic.load(std::memory_order_acquire)) {
                        for (const auto& bb : reg.blocks) {
                            compiled_pcs.insert(bb.start_pc);
                            for (const auto& ins : bb.insns) compiled_pcs.insert(ins.phys_pc);
                        }
                        if (prev_t3_valid) {
                            pending_t3.valid = true;
                            if (std::chrono::steady_clock::now() >= pending_t3.ready_at) {
                                run_pending_tier3();
                            }
                        }
                        continue;
                    }

                    // 1b. Fast Zero-ptxas Re-Binding Check:
                    //     If structural PTX is byte-for-byte identical to currently active R3-FLAT module,
                    //     just patch relocatable `.visible .const c_ptbl[8192]` + dispatch tables in <0.4ms!
                    if (has_loaded_r3_hash &&
                        r3_ptx_hash == loaded_r3_ptx_hash &&
                        active_blocks_atomic.load(std::memory_order_acquire) > 0 &&
                        !active_is_macro_atomic.load(std::memory_order_acquire)) {
                        fast_rebind = true;
                        ok          = true;
                        ht_img      = std::move(r3_art.smem_ht_image);
                        slots       = std::move(r3_art.slots);
                        param_table = std::move(r3_art.param_table);
                        has_ptbl    = r3_art.has_ptbl;
                        total_blks  = (uint32_t)reg.blocks.size();
                        pages.assign(reg.pages.begin(), reg.pages.end());
                        subpages.assign(reg.subpages256.begin(), reg.subpages256.end());
                    } else {
                        // 2. Warm persistent cache check: if final Tier-3 R3-FLAT CUBIN is already cached,
                        //    load it directly in <3ms and skip Tier-2!
                        if (apex::cache::is_cache_enabled()) {
                            apex::cache::CacheMeta cm{};
                            std::vector<uint8_t> t3_obj;
                            const bool t3_co = cfg.use_megakernel;
                            if (apex::cache::lookup_cubin(ptx, cfg.sm_major, cfg.sm_minor, t3_opt,
                                                          t3_co, cfg.disable_opt_const,
                                                          t3_co ? t3_obj : cubin, &cm, cfg.smp_coherent)) {
                                bool link_ok = true;
                                if (t3_co) {
                                    if (apex::megakernel::get_precompiled_cubin_if_ready(cfg.sm_major, cfg.sm_minor, cfg.smp_coherent) != nullptr) {
                                        st.cubin_bytes = t3_obj.size();
                                        link_parts.clear();
                                        link_parts.push_back(apex::DeferredLinkPart{"apex_r3_flat_jit", std::move(t3_obj)});
                                        link_add_mk = true;
                                    } else {
                                        link_ok = false;
                                    }
                                } else {
                                    st.cubin_bytes = cubin.size();
                                }
                                if (link_ok) {
                                    cfg.ptx_opt_level     = t3_opt;
                                    st.cache_hit          = true;
                                    st.regs_used          = cm.regs_used;
                                    dbg_max_regs          = cm.regs_used;
                                    ok                    = true;
                                    loaded_tier3_directly = true;
                                }
                            }
                        }

                        if (ok) {
                            was_cache_hit = st.cache_hit;
                            ht_img      = std::move(r3_art.smem_ht_image);
                            slots       = std::move(r3_art.slots);
                            param_table = std::move(r3_art.param_table);
                            has_ptbl    = r3_art.has_ptbl;
                            total_blks  = (uint32_t)reg.blocks.size();
                            pages.assign(reg.pages.begin(), reg.pages.end());
                            subpages.assign(reg.subpages256.begin(), reg.subpages256.end());
                        } else if (want_t2_par_bootstrap) {
                            // If T2-PAR (>=256 blks) OR R3-FLAT (>=512 blks) is already active and a tiny
                            // seed trickle arrives (< max(32, cur_blks/16) new blocks), do NOT recompile all T2-PAR
                            // shards or downgrade an active R3-FLAT back to T2-PAR!
                            // Refresh pending_t3 with the latest R3-FLAT PTX so Tier-3 promotes cleanly in background.
                            uint32_t cur_active_blks = active_blocks_atomic.load(std::memory_order_acquire);
                            bool cur_is_macro        = active_is_macro_atomic.load(std::memory_order_acquire);
                            uint32_t trickle_thresh  = std::max<uint32_t>(32u, cur_active_blks / 16u);
                            bool skip_t2_recomp =
                                ((has_loaded_t2_hash && cur_is_macro && cur_active_blks >= 256u) ||
                                 (has_loaded_r3_hash && !cur_is_macro && cur_active_blks >= 512u)) &&
                                reg.blocks.size() < (size_t)cur_active_blks + trickle_thresh;
                            if (skip_t2_recomp) {
                                if (cur_is_macro) loaded_t2_ptx_hash = r3_ptx_hash;
                                for (const auto& bb : reg.blocks) {
                                    compiled_pcs.insert(bb.start_pc);
                                    for (const auto& ins : bb.insns) compiled_pcs.insert(ins.phys_pc);
                                }
                                pending_t3.valid        = true;
                                pending_t3.ptx          = std::move(ptx);
                                pending_t3.cfg          = cfg;
                                pending_t3.target_opt   = t3_opt;
                                pending_t3.total_blks   = (uint32_t)reg.blocks.size();
                                pending_t3.max_vpcta    = max_vpcta;
                                pending_t3.comp_smc_gen = comp_smc_gen;
                                pending_t3.has_ptbl     = r3_art.has_ptbl;
                                pending_t3.param_table  = std::move(r3_art.param_table);
                                pending_t3.slots        = std::move(r3_art.slots);
                                pending_t3.ht_img       = std::move(r3_art.smem_ht_image);
                                pending_t3.pages.assign(reg.pages.begin(), reg.pages.end());
                                pending_t3.subpages.assign(reg.subpages256.begin(), reg.subpages256.end());
                                pending_t3.subpage_hashes = new_subpage_hashes;
                                pending_t3.ptx_hash     = r3_ptx_hash;
                                pending_t3.ready_at     = std::chrono::steady_clock::now() +
                                    std::chrono::milliseconds(cur_is_macro ? 25 : 60);
                                continue;
                            }

                            // 3. Cold-Cache Instant Tier-2 Parallel Multi-Threaded Sharded Bootstrap!
                            // Balance shard count (~30 shards on 2,850 blks) for fast parallel ptxas + fast cuLink!
                            uint32_t t2_blks  = (reg.blocks.size() > 200) ? 96u : 24u;
                            uint32_t t2_insns = (reg.blocks.size() > 200) ? 650u : 180u;
                            bool fp32_ok = !reg.has_fp64_arith;
                            auto mr = apex::compile_apex_macro_sharded(reg, cfg, t2_blks, max_vpcta, fp32_ok, t2_insns, /*defer_link=*/true, &stop_flag);
                            if (mr.ok) {
                                ok             = true;
                                used_t2_par    = true;
                                final_is_macro = true;
                                dbg_sh         = mr.num_shards;
                                dbg_max_regs   = mr.max_regs;
                                dbg_max_spills = mr.max_spills;
                                dbg_disp_regs  = mr.disp_regs;
                                dbg_disp_stack = mr.disp_stack;
                                for (uint32_t k = 0; k < VALID_MASK_WORDS; ++k) valid_mask[k] = mr.valid_mask[k];
                                cubin          = std::move(mr.linked_cubin);
                                link_parts     = std::move(mr.deferred_parts);
                                link_add_mk    = mr.deferred_add_mk;
                                ht_img         = std::move(mr.smem_ht_image);
                                slots.reserve(mr.jit_table_entries.size());
                                for (const auto& t : mr.jit_table_entries) {
                                    slots.emplace_back(std::get<0>(t), std::get<1>(t));
                                }
                                total_blks = (uint32_t)reg.blocks.size();
                                pages.assign(reg.pages.begin(), reg.pages.end());
                                subpages.assign(reg.subpages256.begin(), reg.subpages256.end());
                                r3_ptx_for_t3 = std::move(ptx);
                                t3_r3_art     = std::move(r3_art);
                            } else {
                                ok = apex::compile_apex_ptx(ptx, cfg, false, cubin, st, err,
                                                            cfg.use_megakernel ? &link_parts : nullptr);
                                link_add_mk   = cfg.use_megakernel && !link_parts.empty();
                                was_cache_hit = st.cache_hit;
                                dbg_max_regs  = st.regs_used;
                                if (ok) {
                                    ht_img      = std::move(r3_art.smem_ht_image);
                                    slots       = std::move(r3_art.slots);
                                    param_table = std::move(r3_art.param_table);
                                    has_ptbl    = r3_art.has_ptbl;
                                    total_blks  = (uint32_t)reg.blocks.size();
                                    pages.assign(reg.pages.begin(), reg.pages.end());
                                    subpages.assign(reg.subpages256.begin(), reg.subpages256.end());
                                    if (t3_opt > cfg.ptx_opt_level) r3_ptx_for_t3 = std::move(ptx);
                                }
                            }
                        } else {
                            // Direct fast R3-FLAT -O1 (preserves Outlining c_ptbl & Pass 2 Trap Fusion!)
                            ok = apex::compile_apex_ptx(ptx, cfg, false, cubin, st, err,
                                                        cfg.use_megakernel ? &link_parts : nullptr);
                            link_add_mk   = cfg.use_megakernel && !link_parts.empty();
                            was_cache_hit = st.cache_hit;
                            dbg_max_regs  = st.regs_used;
                            if (ok) {
                                ht_img      = std::move(r3_art.smem_ht_image);
                                slots       = std::move(r3_art.slots);
                                param_table = std::move(r3_art.param_table);
                                has_ptbl    = r3_art.has_ptbl;
                                total_blks  = (uint32_t)reg.blocks.size();
                                pages.assign(reg.pages.begin(), reg.pages.end());
                                subpages.assign(reg.subpages256.begin(), reg.subpages256.end());
                                if (t3_opt > cfg.ptx_opt_level) {
                                    r3_ptx_for_t3 = std::move(ptx);
                                }
                            } else {
                                fprintf(stderr, "[ApexJIT] R3 Flat compile error (%zu blks): %s\n",
                                        reg.blocks.size(), err.c_str());
                            }
                        }
                    }
                } else {
                    std::string ptx = apex::emit_apex_flat_ptx(reg, cfg, &dbg_mg);
                    ok = apex::compile_apex_ptx(ptx, cfg, false, cubin, st, err,
                                                cfg.use_megakernel ? &link_parts : nullptr);
                    link_add_mk   = cfg.use_megakernel && !link_parts.empty();
                    was_cache_hit = st.cache_hit;
                    dbg_max_regs  = st.regs_used;
                    if (ok) {
                        ht_img = apex::build_smem_ht_image(reg);
                        slots.reserve(reg.jt_blocks.size());
                        for (const auto& bb : reg.blocks) {
                            if (bb.jt_idx >= 0) slots.emplace_back(bb.start_pc, (uint32_t)bb.jt_idx + 1u);
                        }
                        total_blks = (uint32_t)reg.blocks.size();
                        pages.assign(reg.pages.begin(), reg.pages.end());
                        subpages.assign(reg.subpages256.begin(), reg.subpages256.end());
                    } else {
                        fprintf(stderr, "[ApexJIT] Flat compile error (%zu blks): %s\n",
                                reg.blocks.size(), err.c_str());
                    }
                }
            } else {
                auto mr = apex::compile_append_macro_shards(
                    reg, cached_shards, next_shard_seq, cfg, MACRO_SHARD_BLOCKS, max_vpcta, nursery_sid, &fifo_evicted, /*defer_link=*/true, &stop_flag);
                ok             = mr.ok;
                dbg_sh         = mr.num_shards;
                dbg_max_regs   = mr.max_regs;
                dbg_max_spills = mr.max_spills;
                dbg_disp_regs  = mr.disp_regs;
                dbg_disp_stack = mr.disp_stack;
                if (ok) {
                    if (nursery_sid >= 0) {
                        for (const auto& kv : saved_nursery_slots) cached_pc_to_slot.erase(kv.first);
                        total_nursery_compactions.fetch_add(1, std::memory_order_relaxed);
                    }
                    if (!fifo_evicted.empty()) {
                        for (const auto& ev : fifo_evicted) erase_shard_catalog_entries(ev);
                        prune_seed_fifo();
                        total_fifo_shard_evictions.fetch_add(fifo_evicted.size(), std::memory_order_relaxed);
                        reset_prof = true;
                    }
                    cubin         = std::move(mr.linked_cubin);
                    link_parts    = std::move(mr.deferred_parts);
                    link_add_mk   = mr.deferred_add_mk;
                    ht_img        = std::move(mr.smem_ht_image);
                    for (uint32_t k = 0; k < VALID_MASK_WORDS; ++k) valid_mask[k] = mr.valid_mask[k];
                    slots.reserve(mr.jit_table_entries.size());
                    for (const auto& t : mr.jit_table_entries) {
                        slots.emplace_back(std::get<0>(t), std::get<1>(t));
                        cached_pc_to_slot[std::get<0>(t)] = std::get<1>(t);
                    }
                    std::unordered_set<uint64_t> pg_set, spg_set;
                    shard_metas.reserve(cached_shards.size());
                    for (const auto& cs : cached_shards) {
                        if (!cs.occupied) continue;
                        total_blks += cs.num_blocks;
                        for (uint64_t p : cs.pages) pg_set.insert(p);
                        for (uint64_t sp : cs.subpages256) spg_set.insert(sp);
                        ActiveShardMeta am;
                        am.shard_id    = cs.shard_id;
                        am.num_blocks  = cs.num_blocks;
                        am.seq_id      = cs.seq_id;
                        am.valid       = true;
                        am.slots       = cs.slots;
                        am.pages       = cs.pages;
                        am.subpages256 = cs.subpages256;
                        shard_metas.push_back(std::move(am));
                    }
                    pages.assign(pg_set.begin(), pg_set.end());
                    subpages.assign(spg_set.begin(), spg_set.end());
                } else {
                    if (nursery_sid >= 0) {
                        for (uint64_t pc : saved_nursery_insns) compiled_pcs.insert(pc);
                    }
                    fprintf(stderr, "[ApexJIT] Macro append error (%zu new blks, %u total shards): %s\n",
                            reg.blocks.size(), mr.num_shards, mr.err.c_str());
                }
            }

            if (!ok) continue;
            if (!fast_rebind && cubin.empty() && link_parts.empty()) continue;

            // Zero-Pause Background `nvlink`: link relocatable parts on the compiler thread
            // with ZERO CUDA Driver calls so `poll_swap()` only runs `<1.5ms` cuModuleLoadData!
            double nvlink_ms = 0.0;
            bool used_nvlink = false;
            if (!fast_rebind && cubin.empty() && !link_parts.empty()) {
                std::string nvl_err;
                if (apex::nvlink_cubin_parts(link_parts, link_add_mk, (num_cpus > 1u), sm_major, sm_minor,
                                             cubin, nvl_err, &nvlink_ms)) {
                    link_parts.clear();
                    link_add_mk = false;
                    used_nvlink = true;
                } else if (apex::is_nvlink_enabled() && std::getenv("GPUVM_JIT_LOG")) {
                    fprintf(stderr, "[ApexJIT] nvlink fallback to deferred cuLink: %s\n", nvl_err.c_str());
                }
            }

            if (!fast_rebind && !cubin.empty()) {
                if (const char* dump_path = std::getenv("GPUVM_DUMP_CUBIN")) {
                    if (final_is_macro && dump_path[0]) {
                        if (FILE* df = std::fopen(dump_path, "wb")) {
                            std::fwrite(cubin.data(), 1, cubin.size(), df);
                            std::fclose(df);
                        }
                    }
                }
            }

            auto t_ptx = std::chrono::steady_clock::now();
            auto t_comp1 = t_ptx;
            double comp_ms = std::chrono::duration<double, std::milli>(t_comp1 - t_comp0).count();
            total_compiles.fetch_add(1);
            double prev = total_compile_ms.load();
            total_compile_ms.store(prev + comp_ms);

            if (std::getenv("GPUVM_JIT_LOG")) {
                double d_ms = std::chrono::duration<double, std::milli>(t_disc - t_comp0).count();
                double p_ms = std::chrono::duration<double, std::milli>(t_ptx  - t_disc).count();
                const char* tag = fast_rebind ? "FAST-REBIND"
                                : used_t2_par ? "T2-PAR-O1"
                                : use_macro   ? (nursery_sid >= 0 ? "NURSERY" : (is_incr_append ? "INCR" : "MACRO"))
                                : use_r3_flat ? (cfg.ptx_opt_level == 3 ? "R3-FLAT-O3" : "R3-FLAT-O1")
                                : "FLAT";
                fprintf(stderr,
                        "[ApexJIT] #%llu %s%s%s total=%u (+%zu) eff=%u out=%u rows=%u sh=%u seeds=%zu | regs=%d/%d sp=%d stk=%d | disc=%.1fms ptx+lnk=%.1fms (nvlnk=%.1fms)\n",
                        (unsigned long long)total_compiles.load(),
                        tag, was_cache_hit ? " [CACHE]" : "",
                        used_nvlink ? " [BG-NVLINK]" : "",
                        total_blks, reg.blocks.size(), r3_st.effective_blocks,
                        r3_st.outlined_funcs, r3_st.param_rows, dbg_sh, all_seeds.size(),
                        dbg_max_regs, dbg_disp_regs, dbg_max_spills, dbg_disp_stack,
                        d_ms, p_ms, nvlink_ms);
            }

            if (!use_macro) {
                compiled_pcs.clear();
                for (const auto& bb : reg.blocks) {
                    compiled_pcs.insert(bb.start_pc);
                    for (const auto& ins : bb.insns) compiled_pcs.insert(ins.phys_pc);
                }
                if (use_r3_flat && !used_t2_par) {
                    has_loaded_r3_hash = true;
                    loaded_r3_ptx_hash = r3_ptx_hash;
                    if (!fast_rebind) loaded_r3_opt_level = cfg.ptx_opt_level;
                    has_loaded_t2_hash = false;
                } else if (used_t2_par) {
                    has_loaded_r3_hash = false;
                    has_loaded_t2_hash = true;
                    loaded_t2_ptx_hash = r3_ptx_hash;
                } else {
                    has_loaded_r3_hash = false;
                    has_loaded_t2_hash = false;
                }
            } else {
                has_loaded_r3_hash = false;
                has_loaded_t2_hash = false;
                for (const auto& bb : reg.blocks) {
                    compiled_pcs.insert(bb.start_pc);
                    for (const auto& ins : bb.insns) compiled_pcs.insert(ins.phys_pc);
                }
                if (total_blks >= 2048u) {
                    last_big_macro_t = std::chrono::steady_clock::now();
                }
            }

            // Arm asynchronous Tier-3 (Monolithic R3-FLAT -O1/-O3) background promotion!
            if (want_tier3 && !fast_rebind && !loaded_tier3_directly && !r3_ptx_for_t3.empty()) {
                pending_t3.valid        = true;
                pending_t3.ptx          = std::move(r3_ptx_for_t3);
                pending_t3.cfg          = cfg;
                pending_t3.target_opt   = t3_opt;
                pending_t3.total_blks   = total_blks;
                pending_t3.max_vpcta    = max_vpcta;
                pending_t3.comp_smc_gen = comp_smc_gen;
                if (used_t2_par) {
                    pending_t3.has_ptbl    = t3_r3_art.has_ptbl;
                    pending_t3.param_table = std::move(t3_r3_art.param_table);
                    pending_t3.slots       = std::move(t3_r3_art.slots);
                    pending_t3.ht_img      = std::move(t3_r3_art.smem_ht_image);
                } else {
                    pending_t3.has_ptbl    = has_ptbl;
                    pending_t3.param_table = param_table;
                    pending_t3.slots       = slots;
                    pending_t3.ht_img      = ht_img;
                }
                pending_t3.pages          = pages;
                pending_t3.subpages       = subpages;
                pending_t3.subpage_hashes = new_subpage_hashes;
                pending_t3.ptx_hash       = r3_ptx_hash;
                int delay_ms = (oplan.has_outlining || apex::cache::is_cache_enabled()) ? 40 : 120;
                pending_t3.ready_at = std::chrono::steady_clock::now() + std::chrono::milliseconds(delay_ms);
            }

            {
                std::lock_guard<std::mutex> lk(swap_mtx);
                if (!fast_rebind) {
                    if (pending_mod) cuModuleUnload(pending_mod);
                    pending_mod            = nullptr;
                    pending_fn             = nullptr;
                    pending_cubin          = std::move(cubin);
                    pending_link_parts     = std::move(link_parts);
                    pending_link_add_mk    = link_add_mk;
                    pending_subpage_hashes = std::move(new_subpage_hashes);
                    pending_fast_rebind    = false;
                    pending_has_ptbl    = has_ptbl;
                    pending_ptbl        = std::move(param_table);
                } else {
                    if (has_pending && !pending_fast_rebind && (!pending_cubin.empty() || !pending_link_parts.empty() || pending_mod)) {
                        pending_has_ptbl       = has_ptbl;
                        pending_ptbl           = std::move(param_table);
                        pending_subpage_hashes = std::move(new_subpage_hashes);
                        if (pending_mod && pending_has_ptbl && !pending_ptbl.empty()) {
                            upload_const_ptbl(pending_mod, pending_ptbl);
                        }
                    } else {
                        pending_fast_rebind    = true;
                        pending_has_ptbl       = has_ptbl;
                        pending_ptbl           = std::move(param_table);
                        pending_subpage_hashes = std::move(new_subpage_hashes);
                    }
                }
                pending_blocks         = total_blks;
                pending_is_macro       = final_is_macro;
                pending_has_megakernel = cfg.use_megakernel;
                pending_max_vpcta      = max_vpcta;
                for (uint32_t k = 0; k < VALID_MASK_WORDS; ++k) pending_valid_mask[k] = valid_mask[k];
                pending_shard_meta    = std::move(shard_metas);
                pending_slots         = std::move(slots);
                pending_smem_ht       = std::move(ht_img);
                pending_pages         = std::move(pages);
                pending_subpages      = std::move(subpages);
                pending_smc_gen       = comp_smc_gen;
                pending_reset_prof    = reset_prof;
                has_pending           = true;
                if (h_bridge) {
                    __atomic_store_n(&h_bridge->jit_swap_ready, 1u, __ATOMIC_RELEASE);
                }
            }
        }
    }
};

} // namespace gpuvm
