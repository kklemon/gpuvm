#pragma once

#include <cuda_runtime.h>
#include <algorithm>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fcntl.h>
#include <memory>
#include <mutex>
#include <string>
#include <sys/stat.h>
#include <thread>
#include <unistd.h>
#include <vector>

#ifndef SEEK_DATA
#define SEEK_DATA 3
#endif
#ifndef SEEK_HOLE
#define SEEK_HOLE 4
#endif

namespace gpuvm {

static constexpr uint32_t COW_CHUNK_SIZE  = 65536u;
static constexpr uint32_t COW_CHUNK_SHIFT = 16u;
static constexpr uint32_t COW_UNMAPPED    = 0xFFFFFFFFu;
static constexpr uint32_t COW_HOST_ONLY   = 0xFFFFFFFEu;
static constexpr uint32_t COW_VERSION     = 1u;

// Exact 64-byte little-endian binary header for GPUVMCOW overlay files
struct CowFileHeader {
    char     magic[8];        // {'G','P','U','V','M','C','O','W'}
    uint32_t version;         // 1
    uint32_t chunk_size;      // 65536
    uint64_t logical_size;    // bytes, multiple of 65536
    uint64_t base_size;       // golden image bytes
    uint32_t num_chunks;      // logical_size / 65536
    uint32_t allocated_slots; // 0 .. num_chunks
    uint64_t sync_gen;        // increments by 1 on each flush_cow() with >=1 dirty chunks
    uint64_t data_offset;     // 64KiB-aligned offset after header + slot_map + chunk_gen
    uint64_t reserved;        // 0
};
static_assert(sizeof(CowFileHeader) == 64, "CowFileHeader must be 64 bytes");

inline bool cow_pread_all(int fd, void* dst, size_t len, uint64_t off) {
    uint8_t* p = static_cast<uint8_t*>(dst);
    size_t got = 0;
    while (got < len) {
        ssize_t r = ::pread(fd, p + got, len - got, (off_t)(off + got));
        if (r < 0) {
            if (errno == EINTR) continue;
            return false;
        }
        if (r == 0) {
            std::memset(p + got, 0, len - got);
            return true;
        }
        got += (size_t)r;
    }
    return true;
}

inline bool cow_pwrite_all(int fd, const void* src, size_t len, uint64_t off) {
    const uint8_t* p = static_cast<const uint8_t*>(src);
    size_t put = 0;
    while (put < len) {
        ssize_t w = ::pwrite(fd, p + put, len - put, (off_t)(off + put));
        if (w < 0) {
            if (errno == EINTR) continue;
            return false;
        }
        if (w == 0) return false;
        put += (size_t)w;
    }
    return true;
}

inline void cow_ensure_parent_dirs(const std::string& path) {
    size_t pos = 0;
    while ((pos = path.find('/', pos + 1)) != std::string::npos) {
        std::string dir = path.substr(0, pos);
        if (!dir.empty()) ::mkdir(dir.c_str(), 0755);
    }
}

// ============================================================================
// Shared Read-Only VRAM Golden Image (Loaded ONCE, shared across all tenant VMs)
// ============================================================================
struct GoldenImage {
    std::string image_id;
    std::string path;
    uint8_t*    d_vram  = nullptr;
    uint64_t    size    = 0;
    int         fd      = -1;
    double      load_ms = 0.0;

    GoldenImage() = default;
    ~GoldenImage() { unload(); }

    GoldenImage(const GoldenImage&) = delete;
    GoldenImage& operator=(const GoldenImage&) = delete;

    void unload() {
        if (d_vram) { cudaFree(d_vram); d_vram = nullptr; }
        if (fd >= 0) { ::close(fd); fd = -1; }
        size = 0;
    }

    bool load(const std::string& id, const std::string& file_path, std::string* err_out = nullptr) {
        unload();
        image_id = id;
        path     = file_path;

        int f = ::open(file_path.c_str(), O_RDONLY);
        if (f < 0) {
            if (err_out) *err_out = "Failed to open golden image: " + file_path;
            return false;
        }
        struct stat st{};
        if (::fstat(f, &st) != 0 || st.st_size <= 0) {
            ::close(f);
            if (err_out) *err_out = "Failed to stat golden image: " + file_path;
            return false;
        }
        uint64_t fsz = (uint64_t)st.st_size;

        auto t0 = std::chrono::steady_clock::now();
        uint8_t* dev_ptr = nullptr;
        cudaError_t ce = cudaMalloc(&dev_ptr, fsz);
        if (ce != cudaSuccess || !dev_ptr) {
            ::close(f);
            if (err_out) *err_out = std::string("cudaMalloc failed for golden image: ") + cudaGetErrorString(ce);
            return false;
        }

        // Scan sparse SEEK_DATA / SEEK_HOLE extents
        struct ExtRange { uint64_t off; uint64_t len; };
        std::vector<ExtRange> hole_extents;
        std::vector<ExtRange> data_chunks;
        uint64_t off = 0, copied_bytes = 0, hole_bytes = 0;
        bool seek_data_ok = true;
        static constexpr uint64_t PAR_CHUNK_SZ = 2ULL * 1024 * 1024;

        while (off < fsz) {
            uint64_t data_start = off;
            uint64_t data_end   = fsz;
            if (seek_data_ok) {
                off_t d_off = ::lseek(f, (off_t)off, SEEK_DATA);
                if (d_off == (off_t)-1) {
                    if (errno == ENXIO) {
                        uint64_t hlen = fsz - off;
                        hole_extents.push_back({off, hlen});
                        hole_bytes += hlen;
                        break;
                    } else {
                        seek_data_ok = false;
                    }
                } else {
                    data_start = std::min<uint64_t>((uint64_t)d_off, fsz);
                    if (data_start > off) {
                        uint64_t hlen = data_start - off;
                        hole_extents.push_back({off, hlen});
                        hole_bytes += hlen;
                    }
                    if (data_start >= fsz) break;
                    off_t h_off = ::lseek(f, (off_t)data_start, SEEK_HOLE);
                    if (h_off != (off_t)-1 && (uint64_t)h_off <= fsz) {
                        data_end = (uint64_t)h_off;
                    }
                }
            }
            for (uint64_t cur = data_start; cur < data_end; cur += PAR_CHUNK_SZ) {
                uint64_t clen = std::min<uint64_t>(PAR_CHUNK_SZ, data_end - cur);
                data_chunks.push_back({cur, clen});
                copied_bytes += clen;
            }
            off = data_end;
        }

        std::atomic<bool> ok{true};
        cudaStream_t hole_stream = nullptr;
        cudaStreamCreateWithFlags(&hole_stream, cudaStreamNonBlocking);
        for (const auto& h : hole_extents) {
            if (cudaMemsetAsync(dev_ptr + h.off, 0, (size_t)h.len, hole_stream) != cudaSuccess) {
                ok.store(false, std::memory_order_relaxed);
                break;
            }
        }

        size_t n_threads = std::min<size_t>(8u, data_chunks.size());
        if (n_threads > 0 && ok.load(std::memory_order_relaxed)) {
            const size_t pool_bytes = n_threads * 2u * (size_t)PAR_CHUNK_SZ;
            uint8_t* pinned_pool = nullptr;
            bool pool_pinned = (cudaHostAlloc(&pinned_pool, pool_bytes, cudaHostAllocWriteCombined) == cudaSuccess);
            std::vector<uint8_t> fallback_pool;
            if (!pool_pinned) {
                fallback_pool.resize(pool_bytes);
                pinned_pool = fallback_pool.data();
            }

            std::vector<cudaStream_t> streams(n_threads, nullptr);
            for (size_t t = 0; t < n_threads; ++t) {
                if (cudaStreamCreateWithFlags(&streams[t], cudaStreamNonBlocking) != cudaSuccess) {
                    ok.store(false, std::memory_order_relaxed);
                }
            }

            std::atomic<size_t> next_idx{0};
            std::vector<std::thread> workers;
            workers.reserve(n_threads);
            for (size_t t = 0; t < n_threads; ++t) {
                workers.emplace_back([&, t]() {
                    cudaSetDevice(0);
                    cudaStream_t st_copy = streams[t];
                    if (!st_copy) return;
                    uint8_t* pbuf[2] = {
                        pinned_pool + (t * 2u + 0u) * (size_t)PAR_CHUNK_SZ,
                        pinned_pool + (t * 2u + 1u) * (size_t)PAR_CHUNK_SZ
                    };
                    cudaEvent_t ev[2] = {nullptr, nullptr};
                    bool ev_pending[2] = {false, false};
                    cudaEventCreateWithFlags(&ev[0], cudaEventDisableTiming);
                    cudaEventCreateWithFlags(&ev[1], cudaEventDisableTiming);

                    int b = 0;
                    while (ok.load(std::memory_order_relaxed)) {
                        size_t idx = next_idx.fetch_add(1, std::memory_order_relaxed);
                        if (idx >= data_chunks.size()) break;
                        const ExtRange& ch = data_chunks[idx];
                        if (ev_pending[b]) {
                            if (cudaEventSynchronize(ev[b]) != cudaSuccess) {
                                ok.store(false, std::memory_order_relaxed);
                                break;
                            }
                            ev_pending[b] = false;
                        }
                        if (!cow_pread_all(f, pbuf[b], (size_t)ch.len, ch.off)) {
                            ok.store(false, std::memory_order_relaxed);
                            break;
                        }
                        if (cudaMemcpyAsync(dev_ptr + ch.off, pbuf[b], (size_t)ch.len,
                                            cudaMemcpyHostToDevice, st_copy) != cudaSuccess) {
                            ok.store(false, std::memory_order_relaxed);
                            break;
                        }
                        cudaEventRecord(ev[b], st_copy);
                        ev_pending[b] = true;
                        b ^= 1;
                    }
                    cudaStreamSynchronize(st_copy);
                    if (ev[0]) cudaEventDestroy(ev[0]);
                    if (ev[1]) cudaEventDestroy(ev[1]);
                });
            }
            for (auto& w : workers) w.join();
            for (size_t t = 0; t < n_threads; ++t) {
                if (streams[t]) cudaStreamDestroy(streams[t]);
            }
            if (pool_pinned) cudaFreeHost(pinned_pool);
        }

        if (hole_stream) {
            if (cudaStreamSynchronize(hole_stream) != cudaSuccess) {
                ok.store(false, std::memory_order_relaxed);
            }
            cudaStreamDestroy(hole_stream);
        }

        if (!ok.load(std::memory_order_relaxed)) {
            cudaFree(dev_ptr);
            ::close(f);
            if (err_out) *err_out = "Failed during parallel VRAM upload of golden image";
            return false;
        }

        d_vram  = dev_ptr;
        size    = fsz;
        fd      = f;
        load_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();

        fprintf(stderr, "[GoldenImage] Loaded '%s' (%s): %.1f MiB (%.1f MiB data, %.1f MiB holes) into shared RO VRAM in %.1f ms\n",
                id.c_str(), file_path.c_str(), fsz / (1024.0 * 1024.0),
                copied_bytes / (1024.0 * 1024.0), hole_bytes / (1024.0 * 1024.0), load_ms);
        return true;
    }
};

// ============================================================================
// Per-VM 64 KiB Copy-on-Write Block Device (Shared Golden VRAM + Private CoW)
// ============================================================================
class CowBlockDevice {
public:
    std::shared_ptr<const GoldenImage> golden;
    std::string cow_path;

    // GPU VRAM buffers (owned by this VM)
    uint8_t*  d_cow_pool           = nullptr; // cow_max_slots * 65536
    uint32_t* d_cow_map            = nullptr; // num_chunks entries
    uint32_t* d_cow_slot_chunk     = nullptr; // cow_max_slots entries
    uint32_t* d_cow_slot_dirty_gen = nullptr; // cow_max_slots entries

    uint32_t  cow_max_slots        = 0;
    uint32_t  initial_alloc_cnt    = 0;
    bool      initial_overflow     = false;

    mutable std::mutex mtx;
    int                cow_fd = -1;
    CowFileHeader      hdr{};
    std::vector<uint32_t> slot_map;            // chunk_idx -> file_slot_idx (or COW_UNMAPPED)
    std::vector<uint64_t> chunk_gen;           // chunk_idx -> sync_gen

    // Host mirrors for VRAM->NVMe flush & host overflow coherence
    std::vector<uint32_t> h_flushed_slot_gen;  // pool_slot -> last flushed dirty_gen
    std::vector<uint32_t> h_cur_slot_gen;      // scratch for flush
    std::vector<uint32_t> h_slot_chunk;        // scratch for flush
    std::vector<uint32_t> h_chunk_to_vram_slot;// chunk_idx -> pool_slot (or COW_UNMAPPED)
    std::vector<uint8_t>  h_chunk_buf;         // 64 KiB scratch buffer
    bool                  host_meta_dirty = false; // Pending host_write metadata flush

    CowBlockDevice() = default;
    ~CowBlockDevice() { shutdown(); }

    CowBlockDevice(const CowBlockDevice&) = delete;
    CowBlockDevice& operator=(const CowBlockDevice&) = delete;

    uint64_t logical_size() const { return hdr.logical_size; }
    uint32_t num_chunks() const   { return hdr.num_chunks; }

    uint32_t allocated_chunks() const {
        std::lock_guard<std::mutex> lk(mtx);
        return hdr.allocated_slots;
    }

    uint64_t sync_gen() const {
        std::lock_guard<std::mutex> lk(mtx);
        return hdr.sync_gen;
    }

    static uint64_t compute_data_offset(uint32_t num_chunks) {
        return ((64ULL + (uint64_t)num_chunks * 12ULL + 65535ULL) / 65536ULL) * 65536ULL;
    }

    bool open_or_create(std::shared_ptr<const GoldenImage> base_img,
                        const std::string& path,
                        uint64_t req_logical_size,
                        uint32_t cow_vram_mib,
                        std::string* err_out = nullptr,
                        cudaStream_t stream = nullptr) {
        shutdown();
        if (!base_img || !base_img->d_vram || base_img->size == 0) {
            if (err_out) *err_out = "Invalid shared golden image";
            return false;
        }
        golden   = std::move(base_img);
        cow_path = path;

        uint32_t max_slots = (cow_vram_mib > 0 ? cow_vram_mib : 128u) * 16u; // 16 x 64 KiB per MiB
        if (max_slots < 16u) max_slots = 16u;
        cow_max_slots = max_slots;

        struct stat st{};
        bool exists = (::stat(cow_path.c_str(), &st) == 0 && st.st_size >= (off_t)sizeof(CowFileHeader));

        if (exists) {
            cow_fd = ::open(cow_path.c_str(), O_RDWR);
            if (cow_fd < 0) {
                if (err_out) *err_out = "Failed to open existing CoW file: " + cow_path;
                return false;
            }
            if (!cow_pread_all(cow_fd, &hdr, sizeof(hdr), 0) ||
                std::memcmp(hdr.magic, "GPUVMCOW", 8) != 0 ||
                hdr.version != COW_VERSION ||
                hdr.chunk_size != COW_CHUNK_SIZE ||
                hdr.num_chunks == 0 ||
                hdr.logical_size != (uint64_t)hdr.num_chunks * COW_CHUNK_SIZE ||
                hdr.data_offset != compute_data_offset(hdr.num_chunks)) {
                ::close(cow_fd); cow_fd = -1;
                if (err_out) *err_out = "Invalid GPUVMCOW header in: " + cow_path;
                return false;
            }
            if (req_logical_size > 0) {
                uint64_t aligned_req = ((req_logical_size + 65535ULL) / 65536ULL) * 65536ULL;
                if (aligned_req < golden->size) {
                    aligned_req = ((golden->size + 65535ULL) / 65536ULL) * 65536ULL;
                }
                if (aligned_req != hdr.logical_size) {
                    ::close(cow_fd); cow_fd = -1;
                    if (err_out) *err_out = "Existing CoW logical_size mismatch";
                    return false;
                }
            }
            slot_map.resize(hdr.num_chunks);
            chunk_gen.resize(hdr.num_chunks);
            if (!cow_pread_all(cow_fd, slot_map.data(), (size_t)hdr.num_chunks * 4u, 64ULL) ||
                !cow_pread_all(cow_fd, chunk_gen.data(), (size_t)hdr.num_chunks * 8u, 64ULL + (uint64_t)hdr.num_chunks * 4ULL)) {
                ::close(cow_fd); cow_fd = -1;
                if (err_out) *err_out = "Failed to read CoW tables from: " + cow_path;
                return false;
            }
        } else {
            cow_ensure_parent_dirs(cow_path);
            uint64_t log_sz = req_logical_size;
            if (log_sz < golden->size) log_sz = golden->size;
            log_sz = ((log_sz + 65535ULL) / 65536ULL) * 65536ULL;
            uint32_t nchunks = (uint32_t)(log_sz / COW_CHUNK_SIZE);

            std::memset(&hdr, 0, sizeof(hdr));
            std::memcpy(hdr.magic, "GPUVMCOW", 8);
            hdr.version         = COW_VERSION;
            hdr.chunk_size      = COW_CHUNK_SIZE;
            hdr.logical_size    = log_sz;
            hdr.base_size       = golden->size;
            hdr.num_chunks      = nchunks;
            hdr.allocated_slots = 0u;
            hdr.sync_gen        = 0ULL;
            hdr.data_offset     = compute_data_offset(nchunks);
            hdr.reserved        = 0ULL;

            slot_map.assign(nchunks, COW_UNMAPPED);
            chunk_gen.assign(nchunks, 0ULL);

            cow_fd = ::open(cow_path.c_str(), O_RDWR | O_CREAT | O_TRUNC, 0644);
            if (cow_fd < 0) {
                if (err_out) *err_out = "Failed to create CoW file: " + cow_path;
                return false;
            }
            if (!cow_pwrite_all(cow_fd, &hdr, sizeof(hdr), 0) ||
                !cow_pwrite_all(cow_fd, slot_map.data(), (size_t)nchunks * 4u, 64ULL) ||
                !cow_pwrite_all(cow_fd, chunk_gen.data(), (size_t)nchunks * 8u, 64ULL + (uint64_t)nchunks * 4ULL) ||
                ::ftruncate(cow_fd, (off_t)hdr.data_offset) != 0) {
                ::close(cow_fd); cow_fd = -1;
                if (err_out) *err_out = "Failed to initialize CoW file: " + cow_path;
                return false;
            }
            ::fsync(cow_fd);
        }

        // Allocate per-VM GPU VRAM CoW buffers
        size_t pool_bytes = (size_t)cow_max_slots * COW_CHUNK_SIZE;
        if (cudaMalloc(&d_cow_pool, pool_bytes) != cudaSuccess ||
            cudaMalloc(&d_cow_map, (size_t)hdr.num_chunks * sizeof(uint32_t)) != cudaSuccess ||
            cudaMalloc(&d_cow_slot_chunk, (size_t)cow_max_slots * sizeof(uint32_t)) != cudaSuccess ||
            cudaMalloc(&d_cow_slot_dirty_gen, (size_t)cow_max_slots * sizeof(uint32_t)) != cudaSuccess) {
            shutdown();
            if (err_out) *err_out = "cudaMalloc failed for CoW VRAM pool";
            return false;
        }

        h_flushed_slot_gen.assign(cow_max_slots, 0u);
        h_cur_slot_gen.assign(cow_max_slots, 0u);
        h_slot_chunk.assign(cow_max_slots, COW_UNMAPPED);
        h_chunk_to_vram_slot.assign(hdr.num_chunks, COW_UNMAPPED);
        h_chunk_buf.resize(COW_CHUNK_SIZE);

        cudaMemsetAsync(d_cow_slot_dirty_gen, 0, (size_t)cow_max_slots * sizeof(uint32_t), stream);
        initial_alloc_cnt = 0u;
        initial_overflow  = false;

        if (exists && hdr.allocated_slots > 0) {
            std::vector<uint32_t> h_cow_map(hdr.num_chunks, COW_UNMAPPED);
            uint32_t preload_cap = std::min<uint32_t>(hdr.allocated_slots, cow_max_slots);
            std::vector<uint8_t> preload_buf;
            preload_buf.reserve((size_t)preload_cap * COW_CHUNK_SIZE);
            for (uint32_t c = 0; c < hdr.num_chunks; ++c) {
                uint32_t fslot = slot_map[c];
                if (fslot == COW_UNMAPPED) continue;
                if (initial_alloc_cnt < cow_max_slots) {
                    uint32_t ps = initial_alloc_cnt++;
                    uint64_t foff = hdr.data_offset + (uint64_t)fslot * COW_CHUNK_SIZE;
                    if (!cow_pread_all(cow_fd, h_chunk_buf.data(), COW_CHUNK_SIZE, foff)) {
                        shutdown();
                        if (err_out) *err_out = "Failed to preload CoW chunk from file";
                        return false;
                    }
                    preload_buf.insert(preload_buf.end(), h_chunk_buf.begin(), h_chunk_buf.end());
                    h_cow_map[c]            = ps;
                    h_slot_chunk[ps]        = c;
                    h_chunk_to_vram_slot[c] = ps;
                } else {
                    h_cow_map[c]     = COW_HOST_ONLY;
                    initial_overflow = true;
                }
            }
            if (!preload_buf.empty()) {
                cudaMemcpyAsync(d_cow_pool, preload_buf.data(), preload_buf.size(),
                                cudaMemcpyHostToDevice, stream);
            }
            cudaMemcpyAsync(d_cow_map, h_cow_map.data(),
                            (size_t)hdr.num_chunks * sizeof(uint32_t), cudaMemcpyHostToDevice, stream);
            cudaMemcpyAsync(d_cow_slot_chunk, h_slot_chunk.data(),
                            (size_t)cow_max_slots * sizeof(uint32_t), cudaMemcpyHostToDevice, stream);
            cudaStreamSynchronize(stream);
        } else {
            cudaMemsetAsync(d_cow_map, 0xFF, (size_t)hdr.num_chunks * sizeof(uint32_t), stream);
            cudaMemsetAsync(d_cow_slot_chunk, 0xFF, (size_t)cow_max_slots * sizeof(uint32_t), stream);
            cudaStreamSynchronize(stream);
        }

        return true;
    }

    // Flush any dirtied VRAM CoW slots to overlay.cow (increments sync_gen if >=1 chunks flushed)
    bool flush_cow(bool do_fsync, cudaStream_t stream,
                   uint32_t* out_flushed_chunks = nullptr,
                   uint64_t* out_sync_gen = nullptr,
                   uint32_t* out_allocated_chunks = nullptr) {
        std::lock_guard<std::mutex> lk(mtx);
        if (cow_fd < 0 || !d_cow_pool || !d_cow_slot_dirty_gen || !d_cow_slot_chunk) {
            if (out_flushed_chunks)   *out_flushed_chunks   = 0;
            if (out_sync_gen)         *out_sync_gen         = hdr.sync_gen;
            if (out_allocated_chunks) *out_allocated_chunks = hdr.allocated_slots;
            return false;
        }

        // Read dirty_gen first, then slot_chunk (GPU writes chunk + data + fence BEFORE atomicAdd dirty_gen)
        cudaMemcpyAsync(h_cur_slot_gen.data(), d_cow_slot_dirty_gen,
                        (size_t)cow_max_slots * sizeof(uint32_t), cudaMemcpyDeviceToHost, stream);
        cudaMemcpyAsync(h_slot_chunk.data(), d_cow_slot_chunk,
                        (size_t)cow_max_slots * sizeof(uint32_t), cudaMemcpyDeviceToHost, stream);
        cudaStreamSynchronize(stream);

        std::vector<uint32_t> dirty_slots;
        for (uint32_t s = 0; s < cow_max_slots; ++s) {
            if (h_cur_slot_gen[s] != h_flushed_slot_gen[s] && h_slot_chunk[s] < hdr.num_chunks) {
                dirty_slots.push_back(s);
            }
        }

        uint32_t flushed = 0u;
        bool wrote_meta = false;
        if (!dirty_slots.empty()) {
            uint64_t next_gen = hdr.sync_gen + 1ULL;
            for (uint32_t s : dirty_slots) {
                uint32_t cidx = h_slot_chunk[s];
                cudaMemcpyAsync(h_chunk_buf.data(), d_cow_pool + (size_t)s * COW_CHUNK_SIZE,
                                COW_CHUNK_SIZE, cudaMemcpyDeviceToHost, stream);
                cudaStreamSynchronize(stream);

                uint32_t fslot = slot_map[cidx];
                if (fslot == COW_UNMAPPED) {
                    fslot = hdr.allocated_slots++;
                    slot_map[cidx] = fslot;
                }
                uint64_t foff = hdr.data_offset + (uint64_t)fslot * COW_CHUNK_SIZE;
                if (!cow_pwrite_all(cow_fd, h_chunk_buf.data(), COW_CHUNK_SIZE, foff)) {
                    return false;
                }
                chunk_gen[cidx]            = next_gen;
                h_flushed_slot_gen[s]      = h_cur_slot_gen[s];
                h_chunk_to_vram_slot[cidx] = s;
                flushed++;
            }
            hdr.sync_gen = next_gen;
            wrote_meta = true;
            host_meta_dirty = false;
        } else if (host_meta_dirty) {
            hdr.sync_gen += 1ULL;
            wrote_meta = true;
            host_meta_dirty = false;
        }

        if (wrote_meta) {
            // Crash-safe ordering: chunk data -> slot_map -> chunk_gen -> header
            if (!cow_pwrite_all(cow_fd, slot_map.data(), (size_t)hdr.num_chunks * 4u, 64ULL) ||
                !cow_pwrite_all(cow_fd, chunk_gen.data(), (size_t)hdr.num_chunks * 8u,
                                64ULL + (uint64_t)hdr.num_chunks * 4ULL) ||
                !cow_pwrite_all(cow_fd, &hdr, sizeof(hdr), 0)) {
                return false;
            }
        }

        if (do_fsync) ::fsync(cow_fd);
        if (out_flushed_chunks)   *out_flushed_chunks   = flushed;
        if (out_sync_gen)         *out_sync_gen         = hdr.sync_gen;
        if (out_allocated_chunks) *out_allocated_chunks = hdr.allocated_slots;
        return true;
    }

    // Flush batched host-overflow metadata (slot_map + chunk_gen + header) once per bounce batch
    bool flush_host_meta(bool do_fsync) {
        std::lock_guard<std::mutex> lk(mtx);
        if (cow_fd < 0) return false;
        if (host_meta_dirty) {
            hdr.sync_gen += 1ULL;
            if (!cow_pwrite_all(cow_fd, slot_map.data(), (size_t)hdr.num_chunks * 4u, 64ULL) ||
                !cow_pwrite_all(cow_fd, chunk_gen.data(), (size_t)hdr.num_chunks * 8u,
                                64ULL + (uint64_t)hdr.num_chunks * 4ULL) ||
                !cow_pwrite_all(cow_fd, &hdr, sizeof(hdr), 0)) {
                return false;
            }
            host_meta_dirty = false;
        }
        if (do_fsync) ::fsync(cow_fd);
        return true;
    }

    // Host-side read (used ONLY when VRAM CoW pool overflows and GPU bounces request to host)
    bool host_read(uint64_t disk_off, uint8_t* dst, uint32_t len) {
        std::lock_guard<std::mutex> lk(mtx);
        if (cow_fd < 0 || !golden) return false;
        uint32_t done = 0;
        while (done < len) {
            uint64_t off = disk_off + done;
            if (off >= hdr.logical_size) {
                std::memset(dst + done, 0, len - done);
                break;
            }
            uint32_t cidx = (uint32_t)(off >> COW_CHUNK_SHIFT);
            uint32_t coff = (uint32_t)(off & (COW_CHUNK_SIZE - 1u));
            uint32_t step = std::min<uint32_t>(len - done, COW_CHUNK_SIZE - coff);
            uint32_t fslot = (cidx < hdr.num_chunks) ? slot_map[cidx] : COW_UNMAPPED;
            if (fslot != COW_UNMAPPED) {
                uint64_t foff = hdr.data_offset + (uint64_t)fslot * COW_CHUNK_SIZE + coff;
                if (!cow_pread_all(cow_fd, dst + done, step, foff)) return false;
            } else if (off < golden->size) {
                uint32_t avail = (uint32_t)std::min<uint64_t>(step, golden->size - off);
                if (!cow_pread_all(golden->fd, dst + done, avail, off)) return false;
                if (avail < step) std::memset(dst + done + avail, 0, step - avail);
            } else {
                std::memset(dst + done, 0, step);
            }
            done += step;
        }
        return true;
    }

    // Host-side write (used ONLY when VRAM CoW pool overflows and GPU bounces request to host)
    bool host_write(uint64_t disk_off, const uint8_t* src, uint32_t len, cudaStream_t stream) {
        std::lock_guard<std::mutex> lk(mtx);
        if (cow_fd < 0 || !golden) return false;
        if (disk_off >= hdr.logical_size || (uint64_t)len > hdr.logical_size - disk_off) return false;

        uint64_t next_gen = hdr.sync_gen + 1ULL;
        uint32_t done = 0;
        bool dirty_meta = false;

        while (done < len) {
            uint64_t off  = disk_off + done;
            uint32_t cidx = (uint32_t)(off >> COW_CHUNK_SHIFT);
            uint32_t coff = (uint32_t)(off & (COW_CHUNK_SIZE - 1u));
            uint32_t step = std::min<uint32_t>(len - done, COW_CHUNK_SIZE - coff);

            uint32_t fslot = slot_map[cidx];
            if (fslot == COW_UNMAPPED) {
                // Initialize full 64 KiB chunk from golden image (or zero beyond golden->size)
                uint64_t base_off = (uint64_t)cidx * COW_CHUNK_SIZE;
                if (base_off < golden->size) {
                    uint32_t avail = (uint32_t)std::min<uint64_t>(COW_CHUNK_SIZE, golden->size - base_off);
                    if (!cow_pread_all(golden->fd, h_chunk_buf.data(), avail, base_off)) return false;
                    if (avail < COW_CHUNK_SIZE) std::memset(h_chunk_buf.data() + avail, 0, COW_CHUNK_SIZE - avail);
                } else {
                    std::memset(h_chunk_buf.data(), 0, COW_CHUNK_SIZE);
                }
                std::memcpy(h_chunk_buf.data() + coff, src + done, step);
                fslot = hdr.allocated_slots++;
                slot_map[cidx] = fslot;
                uint64_t foff = hdr.data_offset + (uint64_t)fslot * COW_CHUNK_SIZE;
                if (!cow_pwrite_all(cow_fd, h_chunk_buf.data(), COW_CHUNK_SIZE, foff)) return false;
            } else {
                uint64_t foff = hdr.data_offset + (uint64_t)fslot * COW_CHUNK_SIZE + coff;
                if (!cow_pwrite_all(cow_fd, src + done, step, foff)) return false;
            }
            chunk_gen[cidx] = next_gen;
            dirty_meta = true;

            // Keep GPU CoW pool / map coherent with host overflow write!
            uint32_t ps = h_chunk_to_vram_slot[cidx];
            if (ps != COW_UNMAPPED && d_cow_pool) {
                cudaMemcpyAsync(d_cow_pool + (size_t)ps * COW_CHUNK_SIZE + coff,
                                src + done, step, cudaMemcpyHostToDevice, stream);
            } else if (d_cow_map) {
                static constexpr uint32_t kHostOnly = COW_HOST_ONLY;
                cudaMemcpyAsync(d_cow_map + cidx, &kHostOnly, sizeof(uint32_t),
                                cudaMemcpyHostToDevice, stream);
            }
            done += step;
        }
        cudaStreamSynchronize(stream);

        if (dirty_meta) {
            host_meta_dirty = true;
        }
        return true;
    }

    void shutdown() {
        std::lock_guard<std::mutex> lk(mtx);
        host_meta_dirty = false;
        if (d_cow_pool)           { cudaFree(d_cow_pool);           d_cow_pool           = nullptr; }
        if (d_cow_map)            { cudaFree(d_cow_map);            d_cow_map            = nullptr; }
        if (d_cow_slot_chunk)     { cudaFree(d_cow_slot_chunk);     d_cow_slot_chunk     = nullptr; }
        if (d_cow_slot_dirty_gen) { cudaFree(d_cow_slot_dirty_gen); d_cow_slot_dirty_gen = nullptr; }
        if (cow_fd >= 0)          { ::close(cow_fd);                cow_fd               = -1; }
        slot_map.clear();
        chunk_gen.clear();
        h_flushed_slot_gen.clear();
        h_cur_slot_gen.clear();
        h_slot_chunk.clear();
        h_chunk_to_vram_slot.clear();
        golden.reset();
    }
};

} // namespace gpuvm
