#pragma once

#include "common.cuh"
#include "cow_block.hpp"
#include <cuda_runtime.h>
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cerrno>
#include <cstdlib>
#include <vector>
#include <deque>
#include <mutex>
#include <thread>
#include <string>
#include <cstring>
#include <cstdio>
#include <cstdint>
#include <fcntl.h>
#include <unistd.h>
#include <sys/stat.h>

#ifndef SEEK_DATA
#define SEEK_DATA 3
#endif
#ifndef SEEK_HOLE
#define SEEK_HOLE 4
#endif

namespace gpuvm {

// ============================================================================
// Host VirtIO-MMIO v2 I/O Engine (VirtIO-Blk, VirtIO-Input, VirtIO-Net)
// Communicates directly with Guest VRAM over Stream 1 (`cudaMemcpyAsync`)
// with zero stalls on the GPU compute stream!
// VirtIO-Blk preloads disk images directly into GDDR6X VRAM so
// QueueNotify/InterruptStatus/InterruptACK run 100% on GPU with zero PCIe
// round-trips, while the host asynchronously flushes dirty 64 KiB chunks.
// ============================================================================

class VirtioHostEngine {
public:
    HostBridge*  bridge      = nullptr;
    uint8_t*     d_ram       = nullptr;
    uint64_t     ram_size    = 0;
    cudaStream_t io_stream   = nullptr;

    // Track last seen avail_idx per device & queue
    uint16_t last_avail[NUM_VIRTIO_DEVS][VIRTIO_MAX_QUEUES] = {};
    uint32_t last_doorbell_seq[NUM_VIRTIO_DEVS] = {};
    uint32_t last_reset_seq[NUM_VIRTIO_DEVS] = {};

    // Block device file descriptors (dev 0 and dev 1)
    int      blk_fd[2]        = {-1, -1};
    uint64_t blk_size[2]      = {0, 0};
    bool     blk_readonly[2]  = {false, false};
    bool     blk_ephemeral[2] = {false, false};
    uint64_t blk_reads        = 0;
    uint64_t blk_writes      = 0;
    uint64_t blk_bytes_io    = 0;

    // GPU GDDR6X VRAM-Resident VirtIO-Blk Cache & Async Writeback
    uint8_t*              d_blk_vram[2]          = {nullptr, nullptr};
    uint32_t*             d_blk_dirty_gen[2]     = {nullptr, nullptr};
    uint32_t              blk_dirty_chunks[2]    = {0, 0};
    std::vector<uint32_t> h_blk_dirty_cur[2];
    std::vector<uint32_t> h_blk_dirty_flushed[2];
    uint32_t              last_dirty_seq[2]      = {0, 0};
    uint32_t              last_flush_seq[2]      = {0, 0};
    uint64_t              blk_vram_wb_chunks     = 0;

    // Optional CoW Block Devices (Shared Golden VRAM + Per-VM 64 KiB CoW Overlay)
    CowBlockDevice*       cow_blk[2]             = {nullptr, nullptr};
    VmState*              d_vm_ref               = nullptr;
    uint32_t              last_cow_bounce_seq[2] = {0, 0};
    bool                  cow_host_owned[2]      = {false, false};
    std::chrono::steady_clock::time_point last_cow_auto_flush[2];

    // Input event queues (dev 2 = keyboard, dev 3 = tablet)
    std::mutex input_mtx;
    std::deque<VirtioInputEvent> kbd_events;
    std::deque<VirtioInputEvent> tablet_events;

    // Net RX packet queue (dev 4)
    std::mutex net_mtx;
    std::deque<std::vector<uint8_t>> net_rx_pkts;
    uint64_t net_tx_pkts = 0;
    uint64_t net_rx_cnt  = 0;

    // Reusable DMA bounce buffer
    std::vector<uint8_t> bounce;

    // Optional Arch D DMA-SMC coherence hooks
    uint32_t*              d_jit_bmap  = nullptr;
    uint32_t*              h_jit_bmap  = nullptr;
    std::atomic<uint32_t>* dma_smc_hit = nullptr;

    void attach_jit_smc(uint32_t* d_bmap, uint32_t* h_bmap, std::atomic<uint32_t>* flag) {
        d_jit_bmap  = d_bmap;
        h_jit_bmap  = h_bmap;
        dma_smc_hit = flag;
    }

    void init(HostBridge* b, uint8_t* ram_dev, uint64_t rsz) {
        bridge   = b;
        d_ram    = ram_dev;
        ram_size = rsz;
        cudaStreamCreateWithFlags(&io_stream, cudaStreamNonBlocking);
        bounce.resize(4 * 1024 * 1024);
        auto now = std::chrono::steady_clock::now();
        last_cow_auto_flush[0] = now;
        last_cow_auto_flush[1] = now;
    }

    void attach_vm_state(VmState* d_vm_ptr) {
        d_vm_ref = d_vm_ptr;
    }

    bool attach_cow_block(int slot, CowBlockDevice* cow, bool readonly = false) {
        if (slot < 0 || slot > 1 || !cow || !cow->golden) return false;
        cow_blk[slot]        = cow;
        cow_host_owned[slot] = false;
        blk_size[slot]      = cow->logical_size();
        blk_readonly[slot]  = readonly;
        blk_ephemeral[slot] = false;

        VirtioMmioDev& d = bridge->virtio[slot];
        std::memset(&d, 0, sizeof(d));
        d.present       = 1;
        d.device_id     = 2; // VIRTIO_ID_BLOCK
        d.vendor_id     = 0x554d4551u;
        d.irq_num       = (slot == 0) ? IRQ_VIRTIO_BLK0 : IRQ_VIRTIO_BLK1;
        d.host_features = (1ULL << 32) /* VIRTIO_F_VERSION_1 */
                        | (1ULL << 6)  /* VIRTIO_BLK_F_BLK_SIZE */
                        | (1ULL << 9)  /* VIRTIO_BLK_F_FLUSH */
                        | (readonly ? (1ULL << 5) : 0ULL);
        d.num_queues    = 1;
        d.q[0].num_max  = 256;

        uint64_t sectors = blk_size[slot] / 512ULL;
        std::memcpy(d.config + 0, &sectors, 8);
        uint32_t bsz = 512;
        std::memcpy(d.config + 20, &bsz, 4);
        last_cow_auto_flush[slot] = std::chrono::steady_clock::now();
        return true;
    }

    bool flush_cow(int slot, bool do_fsync,
                   uint32_t* out_flushed_chunks = nullptr,
                   uint64_t* out_sync_gen = nullptr,
                   uint32_t* out_allocated_chunks = nullptr) {
        if (slot < 0 || slot > 1 || !cow_blk[slot]) return false;
        return cow_blk[slot]->flush_cow(do_fsync, io_stream, out_flushed_chunks, out_sync_gen, out_allocated_chunks);
    }

    void flush_vram_dirty(int slot, bool do_fsync) {
        if (slot < 0 || slot > 1) return;
        if (!d_blk_vram[slot] || blk_readonly[slot] || blk_ephemeral[slot] || blk_fd[slot] < 0) return;
        uint32_t nchunks = blk_dirty_chunks[slot];
        if (!d_blk_dirty_gen[slot] || nchunks == 0) return;

        cudaMemcpyAsync(h_blk_dirty_cur[slot].data(), d_blk_dirty_gen[slot],
                        (size_t)nchunks * sizeof(uint32_t), cudaMemcpyDeviceToHost, io_stream);
        cudaStreamSynchronize(io_stream);

        const uint32_t* cur = h_blk_dirty_cur[slot].data();
        uint32_t* flushed   = h_blk_dirty_flushed[slot].data();
        uint32_t c = 0;
        while (c < nchunks) {
            if (cur[c] == flushed[c]) { c++; continue; }
            uint32_t c_start = c;
            uint32_t max_run = (uint32_t)(bounce.size() >> 16);
            if (max_run == 0) max_run = 1;
            while (c < nchunks && (c - c_start) < max_run && cur[c] != flushed[c]) c++;
            uint32_t c_end = c;

            uint64_t off = (uint64_t)c_start << 16;
            uint64_t len = (uint64_t)(c_end - c_start) << 16;
            if (off >= blk_size[slot]) break;
            if (len > blk_size[slot] - off) len = blk_size[slot] - off;

            cudaMemcpyAsync(bounce.data(), d_blk_vram[slot] + off, (size_t)len,
                            cudaMemcpyDeviceToHost, io_stream);
            cudaStreamSynchronize(io_stream);

            size_t written = 0;
            while (written < (size_t)len) {
                ssize_t w = pwrite(blk_fd[slot], bounce.data() + written,
                                   (size_t)len - written, (off_t)(off + written));
                if (w < 0) {
                    if (errno == EINTR) continue;
                    break;
                }
                if (w == 0) break;
                written += (size_t)w;
            }
            for (uint32_t k = c_start; k < c_end; ++k) flushed[k] = cur[k];
            blk_vram_wb_chunks += (uint64_t)(c_end - c_start);
        }
        if (do_fsync) fsync(blk_fd[slot]);
    }

    void shutdown() {
        for (int i = 0; i < 2; ++i) {
            if (d_blk_vram[i]) {
                if (!blk_readonly[i] && !blk_ephemeral[i]) flush_vram_dirty(i, true);
                cudaFree(d_blk_vram[i]);
                d_blk_vram[i] = nullptr;
            }
            if (d_blk_dirty_gen[i]) {
                cudaFree(d_blk_dirty_gen[i]);
                d_blk_dirty_gen[i] = nullptr;
            }
            blk_dirty_chunks[i] = 0;
            if (blk_fd[i] >= 0) { close(blk_fd[i]); blk_fd[i] = -1; }
        }
        if (io_stream) { cudaStreamDestroy(io_stream); io_stream = nullptr; }
    }

    bool attach_block(int slot, const std::string& path, bool readonly = false, bool ephemeral = false) {
        if (slot < 0 || slot > 1) return false;
        int fd = open(path.c_str(), (readonly || ephemeral) ? O_RDONLY : O_RDWR);
        if (fd < 0) {
            fprintf(stderr, "[VirtIO-Blk%d] Failed to open %s\n", slot, path.c_str());
            return false;
        }
        struct stat st{};
        if (fstat(fd, &st) != 0) { close(fd); return false; }
        blk_fd[slot]        = fd;
        blk_size[slot]      = (uint64_t)st.st_size;
        blk_readonly[slot]  = readonly;
        blk_ephemeral[slot] = ephemeral;

        VirtioMmioDev& d = bridge->virtio[slot];
        std::memset(&d, 0, sizeof(d));
        d.present       = 1;
        d.device_id     = 2; // VIRTIO_ID_BLOCK
        d.vendor_id     = 0x554d4551u;
        d.irq_num       = (slot == 0) ? IRQ_VIRTIO_BLK0 : IRQ_VIRTIO_BLK1;
        d.host_features = (1ULL << 32) /* VIRTIO_F_VERSION_1 */
                        | (1ULL << 6)  /* VIRTIO_BLK_F_BLK_SIZE */
                        | (1ULL << 9)  /* VIRTIO_BLK_F_FLUSH */
                        | (readonly ? (1ULL << 5) : 0ULL);
        d.num_queues    = 1;
        d.q[0].num_max  = 256;

        // Config space: capacity in 512-byte sectors at offset 0, blk_size=512 at offset 20
        uint64_t sectors = blk_size[slot] / 512ULL;
        std::memcpy(d.config + 0, &sectors, 8);
        uint32_t bsz = 512;
        std::memcpy(d.config + 20, &bsz, 4);

        fprintf(stderr, "[VirtIO-Blk%d] Attached %s (%.1f MiB, %llu sectors%s%s)\n",
                slot, path.c_str(), blk_size[slot] / (1024.0 * 1024.0),
                (unsigned long long)sectors,
                readonly ? ", RO" : "",
                ephemeral ? ", EPHEMERAL-VRAM" : "");

        // Parallel Multi-Threaded Preload directly into GPU GDDR6X VRAM (unless GPUVM_NO_VRAM_BLK=1)
        const char* no_vram_env = std::getenv("GPUVM_NO_VRAM_BLK");
        bool allow_vram = ephemeral || !(no_vram_env && no_vram_env[0] == '1');
        size_t free_vram = 0, total_vram = 0;
        if (allow_vram && blk_size[slot] > 0 && blk_size[slot] <= (8ULL << 30) &&
            cudaMemGetInfo(&free_vram, &total_vram) == cudaSuccess &&
            free_vram > (2ULL << 30) && blk_size[slot] <= free_vram - (2ULL << 30)) {
            auto t0 = std::chrono::steady_clock::now();
            uint8_t* dev_ptr = nullptr;
            if (cudaMalloc(&dev_ptr, blk_size[slot]) == cudaSuccess && dev_ptr != nullptr) {
                // 1) Scan sparse SEEK_DATA / SEEK_HOLE extents once
                struct ExtRange { uint64_t off; uint64_t len; };
                std::vector<ExtRange> hole_extents;
                std::vector<ExtRange> data_chunks;
                uint64_t off = 0;
                uint64_t copied_bytes = 0;
                uint64_t hole_bytes = 0;
                bool seek_data_supported = true;
                static constexpr uint64_t PAR_CHUNK_SZ = 2ULL * 1024 * 1024;

                while (off < blk_size[slot]) {
                    uint64_t data_start = off;
                    uint64_t data_end   = blk_size[slot];

                    if (seek_data_supported) {
                        off_t d_off = lseek(fd, (off_t)off, SEEK_DATA);
                        if (d_off == (off_t)-1) {
                            if (errno == ENXIO) {
                                uint64_t hlen = blk_size[slot] - off;
                                hole_extents.push_back({off, hlen});
                                hole_bytes += hlen;
                                break;
                            } else {
                                seek_data_supported = false;
                            }
                        } else {
                            data_start = (uint64_t)d_off;
                            if (data_start > blk_size[slot]) data_start = blk_size[slot];
                            if (data_start > off) {
                                uint64_t hlen = data_start - off;
                                hole_extents.push_back({off, hlen});
                                hole_bytes += hlen;
                            }
                            if (data_start >= blk_size[slot]) break;
                            off_t h_off = lseek(fd, (off_t)data_start, SEEK_HOLE);
                            if (h_off != (off_t)-1 && (uint64_t)h_off <= blk_size[slot]) {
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

                // 2) Zero sparse holes asynchronously on dedicated CUDA stream
                std::atomic<bool> preload_ok{true};
                cudaStream_t hole_stream = nullptr;
                cudaStreamCreateWithFlags(&hole_stream, cudaStreamNonBlocking);
                for (const auto& h : hole_extents) {
                    if (cudaMemsetAsync(dev_ptr + h.off, 0, (size_t)h.len, hole_stream) != cudaSuccess) {
                        preload_ok.store(false, std::memory_order_relaxed);
                        break;
                    }
                }

                // 3) Parallel multi-threaded double-buffered pread + async H2D DMA across CUDA streams!
                //    Single upfront Write-Combined pinned pool (8T x 2 x 2MiB = 32MiB) avoids driver lock contention!
                size_t n_threads = std::min<size_t>(8u, data_chunks.size());
                if (n_threads > 0 && preload_ok.load(std::memory_order_relaxed)) {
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
                            preload_ok.store(false, std::memory_order_relaxed);
                        }
                    }

                    std::atomic<size_t> next_idx{0};
                    std::vector<std::thread> workers;
                    workers.reserve(n_threads);
                    for (size_t t = 0; t < n_threads; ++t) {
                        workers.emplace_back([&, t]() {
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
                            while (preload_ok.load(std::memory_order_relaxed)) {
                                size_t idx = next_idx.fetch_add(1, std::memory_order_relaxed);
                                if (idx >= data_chunks.size()) break;
                                const ExtRange& ch = data_chunks[idx];
                                if (ev_pending[b]) {
                                    if (cudaEventSynchronize(ev[b]) != cudaSuccess) {
                                        preload_ok.store(false, std::memory_order_relaxed);
                                        break;
                                    }
                                    ev_pending[b] = false;
                                }
                                size_t got = 0;
                                while (got < (size_t)ch.len) {
                                    ssize_t r = pread(fd, pbuf[b] + got, (size_t)ch.len - got, (off_t)(ch.off + got));
                                    if (r < 0) {
                                        if (errno == EINTR) continue;
                                        preload_ok.store(false, std::memory_order_relaxed);
                                        break;
                                    }
                                    if (r == 0) {
                                        std::memset(pbuf[b] + got, 0, (size_t)ch.len - got);
                                        got = (size_t)ch.len;
                                        break;
                                    }
                                    got += (size_t)r;
                                }
                                if (!preload_ok.load(std::memory_order_relaxed)) break;
                                if (cudaMemcpyAsync(dev_ptr + ch.off, pbuf[b], (size_t)ch.len,
                                                    cudaMemcpyHostToDevice, st_copy) != cudaSuccess) {
                                    preload_ok.store(false, std::memory_order_relaxed);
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
                        preload_ok.store(false, std::memory_order_relaxed);
                    }
                    cudaStreamDestroy(hole_stream);
                }

                bool ok_final = preload_ok.load(std::memory_order_relaxed);
                if (ok_final) {
                    d_blk_vram[slot] = dev_ptr;
                    if (!readonly && !ephemeral) {
                        uint32_t nchunks = (uint32_t)((blk_size[slot] + 65535ULL) >> 16);
                        if (nchunks == 0) nchunks = 1;
                        if (cudaMalloc(&d_blk_dirty_gen[slot], (size_t)nchunks * sizeof(uint32_t)) == cudaSuccess) {
                            cudaMemset(d_blk_dirty_gen[slot], 0, (size_t)nchunks * sizeof(uint32_t));
                            blk_dirty_chunks[slot] = nchunks;
                            h_blk_dirty_cur[slot].assign(nchunks, 0u);
                            h_blk_dirty_flushed[slot].assign(nchunks, 0u);
                        } else {
                            cudaFree(d_blk_vram[slot]);
                            d_blk_vram[slot] = nullptr;
                            ok_final = false;
                        }
                    }
                } else {
                    cudaFree(dev_ptr);
                }

                if (ok_final) {
                    double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
                    fprintf(stderr,
                            "[VirtIO-Blk%d] Preloaded into GDDR6X VRAM: %.1f MiB (%.1f MiB data, %.1f MiB holes skipped) in %.1f ms [%zuT%s, Zero-PCIe GPU Queue]\n",
                            slot, blk_size[slot] / (1024.0 * 1024.0),
                            copied_bytes / (1024.0 * 1024.0), hole_bytes / (1024.0 * 1024.0), ms,
                            n_threads, ephemeral ? ", Ephemeral" : "");
                }
            }
        }
        if (ephemeral && !d_blk_vram[slot]) {
            fprintf(stderr, "[VirtIO-Blk%d] ERROR: --ephemeral-disk requires GDDR6X VRAM preload (insufficient VRAM)\n", slot);
            close(fd);
            blk_fd[slot] = -1;
            return false;
        }
        return true;
    }

    void enable_input_devices() {
        // Dev 2: Keyboard
        VirtioMmioDev& kbd = bridge->virtio[2];
        std::memset(&kbd, 0, sizeof(kbd));
        kbd.present       = 1;
        kbd.device_id     = 18; // VIRTIO_ID_INPUT
        kbd.vendor_id     = 0x554d4551u;
        kbd.irq_num       = IRQ_VIRTIO_KBD;
        kbd.host_features = (1ULL << 32);
        kbd.num_queues    = 2;
        kbd.input_kind    = 1;
        kbd.q[0].num_max  = 64;
        kbd.q[1].num_max  = 64;

        // Dev 3: Absolute Tablet / Mouse
        VirtioMmioDev& tab = bridge->virtio[3];
        std::memset(&tab, 0, sizeof(tab));
        tab.present       = 1;
        tab.device_id     = 18;
        tab.vendor_id     = 0x554d4551u;
        tab.irq_num       = IRQ_VIRTIO_TABLET;
        tab.host_features = (1ULL << 32);
        tab.num_queues    = 2;
        tab.input_kind    = 2;
        tab.q[0].num_max  = 64;
        tab.q[1].num_max  = 64;
    }

    void enable_net_device() {
        VirtioMmioDev& net = bridge->virtio[4];
        std::memset(&net, 0, sizeof(net));
        net.present       = 1;
        net.device_id     = 1; // VIRTIO_ID_NET
        net.vendor_id     = 0x554d4551u;
        net.irq_num       = IRQ_VIRTIO_NET;
        net.host_features = (1ULL << 32) | (1ULL << 5) /* MAC */ | (1ULL << 16) /* STATUS */;
        net.num_queues    = 2; // q0=RX, q1=TX
        net.q[0].num_max  = 128;
        net.q[1].num_max  = 128;
        // MAC 52:54:00:12:34:56 + link UP (status=1 at offset 6)
        uint8_t mac[6] = {0x52, 0x54, 0x00, 0x12, 0x34, 0x56};
        std::memcpy(net.config, mac, 6);
        uint16_t status = 1;
        std::memcpy(net.config + 6, &status, 2);
    }

    void push_key_event(uint16_t linux_keycode, uint32_t pressed) {
        std::lock_guard<std::mutex> lk(input_mtx);
        kbd_events.push_back({1 /* EV_KEY */, linux_keycode, pressed});
        kbd_events.push_back({0 /* EV_SYN */, 0, 0});
    }

    void push_mouse_event(uint32_t abs_x, uint32_t abs_y, uint32_t btn_mask, uint32_t prev_mask) {
        std::lock_guard<std::mutex> lk(input_mtx);
        if (abs_x > 32767u) abs_x = 32767u;
        if (abs_y > 32767u) abs_y = 32767u;
        tablet_events.push_back({3 /* EV_ABS */, 0 /* ABS_X */, abs_x});
        tablet_events.push_back({3 /* EV_ABS */, 1 /* ABS_Y */, abs_y});
        static const uint16_t btns[3] = {0x110 /* LEFT */, 0x112 /* MIDDLE */, 0x111 /* RIGHT */};
        for (int b = 0; b < 3; ++b) {
            uint32_t cur = (btn_mask >> b) & 1u;
            uint32_t prv = (prev_mask >> b) & 1u;
            if (cur != prv) tablet_events.push_back({1 /* EV_KEY */, btns[b], cur});
        }
        tablet_events.push_back({0 /* EV_SYN */, 0, 0});
    }

    void push_wheel_event(int32_t dy, int32_t dx = 0) {
        if (dy == 0 && dx == 0) return;
        std::lock_guard<std::mutex> lk(input_mtx);
        if (dy != 0) tablet_events.push_back({2 /* EV_REL */, 8 /* REL_WHEEL */, (uint32_t)dy});
        if (dx != 0) tablet_events.push_back({2 /* EV_REL */, 6 /* REL_HWHEEL */, (uint32_t)dx});
        tablet_events.push_back({0 /* EV_SYN */, 0, 0});
    }

    void raise_host_irq(uint32_t irq) {
        if (irq == 0 || irq >= PLIC_NUM_IRQS) return;
        __atomic_add_fetch(&bridge->host_irq_seq[irq], 1u, __ATOMIC_SEQ_CST);
    }

    // Poll resets, doorbells, and pending input/net RX events (100% single-writer lock-free!)
    void poll() {
        // 1. Handle device resets
        for (uint32_t i = 0; i < NUM_VIRTIO_DEVS; ++i) {
            uint32_t rseq = __atomic_load_n(&bridge->virtio_reset_seq[i], __ATOMIC_ACQUIRE);
            if (rseq != last_reset_seq[i]) {
                last_reset_seq[i] = rseq;
                for (uint32_t q = 0; q < VIRTIO_MAX_QUEUES; ++q) last_avail[i][q] = 0;
                if (i < 2u) cow_host_owned[i] = false;
            }
        }

        // 2. Handle GPU doorbells (monotonic single-writer counter: zero races without PCIe atomics!)
        // CRITICAL: Never consume vring on Host when d_blk_vram[slot] or cow_blk[slot] is GPU-owned!
        for (uint32_t i = 0; i < NUM_VIRTIO_DEVS; ++i) {
            uint32_t dseq = __atomic_load_n(&bridge->virtio_doorbell_seq[i], __ATOMIC_ACQUIRE);
            if (dseq != last_doorbell_seq[i]) {
                last_doorbell_seq[i] = dseq;
                if (i == 0 && !d_blk_vram[0] && !cow_blk[0]) process_blk(0);
                else if (i == 1 && !d_blk_vram[1] && !cow_blk[1]) process_blk(1);
                else if (i == 4) process_net_tx();
            }
        }

        // 2b. Async writeback of dirty 64 KiB VRAM-Blk chunks to host disk file
        for (int slot = 0; slot < 2; ++slot) {
            if (!d_blk_vram[slot] || blk_readonly[slot] || blk_ephemeral[slot] || !d_blk_dirty_gen[slot]) continue;
            uint32_t dseq = __atomic_load_n(&bridge->blk_dirty_seq[slot], __ATOMIC_ACQUIRE);
            uint32_t fseq = __atomic_load_n(&bridge->blk_flush_seq[slot], __ATOMIC_ACQUIRE);
            bool need_flush = (fseq != last_flush_seq[slot]);
            if (dseq != last_dirty_seq[slot] || need_flush) {
                last_dirty_seq[slot] = dseq;
                last_flush_seq[slot] = fseq;
                flush_vram_dirty(slot, need_flush);
            }
        }

        // 2c. CoW Block Layer: periodic ~2s flush, guest VIRTIO_BLK_T_FLUSH, and overflow host bounce!
        auto now_cow = std::chrono::steady_clock::now();
        for (int slot = 0; slot < 2; ++slot) {
            if (!cow_blk[slot]) continue;
            uint32_t bseq = __atomic_load_n(&bridge->blk_cow_bounce_seq[slot], __ATOMIC_ACQUIRE);
            if (bseq != last_cow_bounce_seq[slot]) {
                last_cow_bounce_seq[slot] = bseq;
                process_cow_bounce(slot);
            }
            if (!cow_host_owned[slot]) {
                uint32_t fseq = __atomic_load_n(&bridge->blk_flush_seq[slot], __ATOMIC_ACQUIRE);
                bool guest_flush = (fseq != last_flush_seq[slot]);
                double since_auto = std::chrono::duration<double>(now_cow - last_cow_auto_flush[slot]).count();
                if (guest_flush || since_auto >= 2.0) {
                    last_flush_seq[slot] = fseq;
                    last_cow_auto_flush[slot] = now_cow;
                    uint32_t dseq = __atomic_load_n(&bridge->blk_dirty_seq[slot], __ATOMIC_ACQUIRE);
                    if (guest_flush || dseq != last_dirty_seq[slot]) {
                        last_dirty_seq[slot] = dseq;
                        cow_blk[slot]->flush_cow(guest_flush, io_stream);
                    }
                }
            } else {
                double since_auto = std::chrono::duration<double>(now_cow - last_cow_auto_flush[slot]).count();
                if (since_auto >= 2.0) {
                    last_cow_auto_flush[slot] = now_cow;
                    cow_blk[slot]->flush_host_meta(false);
                }
            }
        }

        // 3. Deliver pending keyboard / mouse / net RX events if guest posted buffers
        process_input(2, kbd_events);
        process_input(3, tablet_events);
        process_net_rx();
    }

private:
    bool read_guest(uint64_t pa, void* dst, size_t len) {
        if (pa < PHYS_RAM_BASE || pa + len > PHYS_RAM_BASE + ram_size) return false;
        cudaMemcpyAsync(dst, d_ram + (pa - PHYS_RAM_BASE), len, cudaMemcpyDeviceToHost, io_stream);
        cudaStreamSynchronize(io_stream);
        return true;
    }

    bool write_guest(uint64_t pa, const void* src, size_t len) {
        if (pa < PHYS_RAM_BASE || pa + len > PHYS_RAM_BASE + ram_size) return false;
        uint64_t ram_off = pa - PHYS_RAM_BASE;
        cudaMemcpyAsync(d_ram + ram_off, src, len, cudaMemcpyHostToDevice, io_stream);
        // DMA-SMC coherence: if VirtIO DMA overwrites a page that held JIT code, clear its bitmap bit!
        if (h_jit_bmap && d_jit_bmap && len > 0) {
            uint64_t pfn0 = ram_off >> 12;
            uint64_t pfn1 = (ram_off + len - 1) >> 12;
            bool hit = false;
            for (uint64_t p = pfn0; p <= pfn1; ++p) {
                uint32_t word = __atomic_load_n(&h_jit_bmap[p >> 5], __ATOMIC_RELAXED);
                if (word & (1u << (p & 31))) {
                    uint32_t nw = __atomic_and_fetch(&h_jit_bmap[p >> 5], ~(1u << (p & 31)), __ATOMIC_SEQ_CST);
                    cudaMemcpyAsync(d_jit_bmap + (p >> 5), &nw, 4, cudaMemcpyHostToDevice, io_stream);
                    hit = true;
                }
            }
            if (hit && dma_smc_hit) dma_smc_hit->store(1u, std::memory_order_release);
        }
        cudaStreamSynchronize(io_stream);
        return true;
    }

    bool pop_avail(uint32_t dev_idx, uint32_t qidx, uint16_t& out_head) {
        VirtioMmioDev& d = bridge->virtio[dev_idx];
        VirtioQueueRegs& q = d.q[qidx];
        if (!q.ready || q.num == 0) return false;

        uint16_t avail_idx = 0;
        if (!read_guest(q.avail_addr + 2, &avail_idx, 2)) return false;
        if (avail_idx == last_avail[dev_idx][qidx]) return false;

        uint16_t ring_slot = last_avail[dev_idx][qidx] % q.num;
        if (!read_guest(q.avail_addr + 4 + ring_slot * 2, &out_head, 2)) return false;
        last_avail[dev_idx][qidx]++;
        return true;
    }

    void push_used(uint32_t dev_idx, uint32_t qidx, uint16_t head, uint32_t written_len) {
        VirtioMmioDev& d = bridge->virtio[dev_idx];
        VirtioQueueRegs& q = d.q[qidx];
        uint16_t used_idx = 0;
        if (!read_guest(q.used_addr + 2, &used_idx, 2)) return;

        uint16_t slot = used_idx % q.num;
        VirtqUsedElem elem{(uint32_t)head, written_len};
        write_guest(q.used_addr + 4 + slot * sizeof(VirtqUsedElem), &elem, sizeof(elem));
        used_idx++;
        write_guest(q.used_addr + 2, &used_idx, 2);

        __atomic_add_fetch(&bridge->virtio_irq_raise_seq[dev_idx], 1u, __ATOMIC_SEQ_CST);
        raise_host_irq(d.irq_num);
    }

    void process_cow_bounce(int slot) {
        CowBlockDevice* cow = cow_blk[slot];
        if (!cow) return;

        VirtioMmioDev& d = bridge->virtio[slot];
        VirtioQueueRegs& q = d.q[0];
        if (!q.ready || q.num == 0) return;

        // ONE-WAY PERMANENT HANDOFF: Once the VRAM CoW pool overflows, the GPU sets
        // blk_cow_host_busy=1, latches blk_cow_bounce_avail ONCE, and never touches the
        // vring or d_cow_pool again (until device reset). Host flushes all GPU CoW slots
        // once (quiescent!) and becomes the sole, lock-free owner of this vring!
        if (!cow_host_owned[slot]) {
            cow->flush_cow(false, io_stream);
            uint16_t cur_av = (uint16_t)(__atomic_load_n(&bridge->blk_cow_bounce_avail[slot], __ATOMIC_ACQUIRE) & 0xFFFFu);
            last_avail[slot][0] = cur_av;
            cow_host_owned[slot] = true;
        }

        uint16_t head = 0;
        while (pop_avail(slot, 0, head)) {
            std::vector<VirtqDesc> chain;
            uint16_t cur = head;
            for (int guard = 0; guard < 256; ++guard) {
                VirtqDesc desc{};
                if (!read_guest(q.desc_addr + cur * sizeof(VirtqDesc), &desc, sizeof(desc))) break;
                chain.push_back(desc);
                if (!(desc.flags & VRING_DESC_F_NEXT)) break;
                cur = desc.next;
            }
            if (chain.size() < 2) { push_used(slot, 0, head, 0); continue; }

            VirtioBlkReqHdr hdr{};
            read_guest(chain[0].addr, &hdr, sizeof(hdr));

            uint8_t status_byte = 0;
            uint32_t total_written = 0;
            uint64_t disk_off = hdr.sector * 512ULL;

            if (hdr.type == VIRTIO_BLK_T_IN) {
                blk_reads++;
                for (size_t i = 1; i + 1 < chain.size(); ++i) {
                    uint32_t len = chain[i].len;
                    if (bounce.size() < len) bounce.resize(len);
                    if (!cow->host_read(disk_off, bounce.data(), len)) status_byte = 1;
                    write_guest(chain[i].addr, bounce.data(), len);
                    disk_off += len;
                    total_written += len;
                    blk_bytes_io += len;
                }
            } else if (hdr.type == VIRTIO_BLK_T_OUT) {
                if (blk_readonly[slot]) {
                    status_byte = 1;
                } else {
                    blk_writes++;
                    for (size_t i = 1; i + 1 < chain.size(); ++i) {
                        uint32_t len = chain[i].len;
                        if (bounce.size() < len) bounce.resize(len);
                        read_guest(chain[i].addr, bounce.data(), len);
                        if (!cow->host_write(disk_off, bounce.data(), len, io_stream)) status_byte = 1;
                        disk_off += len;
                        blk_bytes_io += len;
                    }
                }
            } else if (hdr.type == VIRTIO_BLK_T_FLUSH) {
                cow->flush_host_meta(true);
            } else if (hdr.type == VIRTIO_BLK_T_GET_ID) {
                char id[20] = "gpuvm-vram-blk0";
                uint32_t len = chain[1].len < 20 ? chain[1].len : 20;
                write_guest(chain[1].addr, id, len);
                total_written += len;
            } else {
                status_byte = 2;
            }

            write_guest(chain.back().addr, &status_byte, 1);
            push_used(slot, 0, head, total_written + 1);
        }
    }

    void process_blk(int slot) {
        if (blk_fd[slot] < 0) return;
        VirtioMmioDev& d = bridge->virtio[slot];
        VirtioQueueRegs& q = d.q[0];
        if (!q.ready || q.num == 0) return;

        uint16_t head = 0;
        while (pop_avail(slot, 0, head)) {
            // Walk descriptor chain
            std::vector<VirtqDesc> chain;
            uint16_t cur = head;
            for (int guard = 0; guard < 256; ++guard) {
                VirtqDesc desc{};
                if (!read_guest(q.desc_addr + cur * sizeof(VirtqDesc), &desc, sizeof(desc))) break;
                chain.push_back(desc);
                if (!(desc.flags & VRING_DESC_F_NEXT)) break;
                cur = desc.next;
            }
            if (chain.size() < 2) { push_used(slot, 0, head, 0); continue; }

            VirtioBlkReqHdr hdr{};
            read_guest(chain[0].addr, &hdr, sizeof(hdr));

            uint8_t status_byte = 0; // VIRTIO_BLK_S_OK
            uint32_t total_written = 0;
            uint64_t disk_off = hdr.sector * 512ULL;

            if (hdr.type == VIRTIO_BLK_T_IN) {
                blk_reads++;
                for (size_t i = 1; i + 1 < chain.size(); ++i) {
                    uint32_t len = chain[i].len;
                    if (bounce.size() < len) bounce.resize(len);
                    ssize_t r = pread(blk_fd[slot], bounce.data(), len, (off_t)disk_off);
                    if (r < (ssize_t)len) {
                        if (r < 0) r = 0;
                        std::memset(bounce.data() + r, 0, len - r);
                    }
                    write_guest(chain[i].addr, bounce.data(), len);
                    disk_off += len;
                    total_written += len;
                    blk_bytes_io += len;
                }
            } else if (hdr.type == VIRTIO_BLK_T_OUT) {
                if (blk_readonly[slot]) {
                    status_byte = 1; // IOERR
                } else {
                    blk_writes++;
                    for (size_t i = 1; i + 1 < chain.size(); ++i) {
                        uint32_t len = chain[i].len;
                        if (bounce.size() < len) bounce.resize(len);
                        read_guest(chain[i].addr, bounce.data(), len);
                        ssize_t w = pwrite(blk_fd[slot], bounce.data(), len, (off_t)disk_off);
                        if (w < 0) status_byte = 1;
                        disk_off += len;
                        blk_bytes_io += len;
                    }
                }
            } else if (hdr.type == VIRTIO_BLK_T_FLUSH) {
                fsync(blk_fd[slot]);
            } else if (hdr.type == VIRTIO_BLK_T_GET_ID) {
                char id[20] = "gpuvm-vram-blk0";
                uint32_t len = chain[1].len < 20 ? chain[1].len : 20;
                write_guest(chain[1].addr, id, len);
                total_written += len;
            } else {
                status_byte = 2; // UNSUPP
            }

            // Write final status byte to last descriptor
            write_guest(chain.back().addr, &status_byte, 1);
            push_used(slot, 0, head, total_written + 1);
        }
    }

    void process_input(uint32_t dev_idx, std::deque<VirtioInputEvent>& evq) {
        std::lock_guard<std::mutex> lk(input_mtx);
        if (evq.empty()) return;
        VirtioMmioDev& d = bridge->virtio[dev_idx];
        VirtioQueueRegs& q = d.q[0];
        if (!d.present || !q.ready || q.num == 0) return;

        while (!evq.empty()) {
            uint16_t head = 0;
            if (!pop_avail(dev_idx, 0, head)) break;
            VirtqDesc desc{};
            if (!read_guest(q.desc_addr + head * sizeof(VirtqDesc), &desc, sizeof(desc))) break;
            VirtioInputEvent ev = evq.front();
            evq.pop_front();
            write_guest(desc.addr, &ev, sizeof(ev));
            push_used(dev_idx, 0, head, sizeof(ev));
        }
    }

    // Minimal built-in ARP & ICMP echo responder so `eth0` works without root TAP!
    void handle_guest_eth_frame(const std::vector<uint8_t>& pkt) {
        if (pkt.size() < 14 + 28) return;
        uint16_t etype = ((uint16_t)pkt[12] << 8) | pkt[13];
        // ARP request -> reply with virtual gateway 10.0.2.2 MAC 52:54:00:12:34:02
        if (etype == 0x0806 && pkt.size() >= 42 && pkt[20] == 0 && pkt[21] == 1) {
            std::vector<uint8_t> rep(42, 0);
            std::memcpy(&rep[0], &pkt[6], 6); // dst = guest MAC
            uint8_t gw_mac[6] = {0x52, 0x54, 0x00, 0x12, 0x34, 0x02};
            std::memcpy(&rep[6], gw_mac, 6);
            rep[12] = 0x08; rep[13] = 0x06;
            rep[14] = 0; rep[15] = 1; rep[16] = 8; rep[17] = 0; rep[18] = 6; rep[19] = 4;
            rep[20] = 0; rep[21] = 2; // ARP reply
            std::memcpy(&rep[22], gw_mac, 6);
            std::memcpy(&rep[28], &pkt[38], 4); // target IP becomes sender IP
            std::memcpy(&rep[32], &pkt[22], 6);
            std::memcpy(&rep[38], &pkt[28], 4);
            std::lock_guard<std::mutex> lk(net_mtx);
            net_rx_pkts.push_back(std::move(rep));
        }
        // IPv4 ICMP Echo Request -> Echo Reply
        if (etype == 0x0800 && pkt.size() >= 42 && pkt[23] == 1 && pkt[34] == 8) {
            std::vector<uint8_t> rep = pkt;
            std::memcpy(&rep[0], &pkt[6], 6);
            uint8_t gw_mac[6] = {0x52, 0x54, 0x00, 0x12, 0x34, 0x02};
            std::memcpy(&rep[6], gw_mac, 6);
            std::memcpy(&rep[26], &pkt[30], 4);
            std::memcpy(&rep[30], &pkt[26], 4);
            rep[34] = 0; // ICMP Echo Reply
            rep[36] = 0; rep[37] = 0;
            uint32_t sum = 0;
            for (size_t i = 34; i + 1 < rep.size(); i += 2) sum += ((uint32_t)rep[i] << 8) | rep[i + 1];
            if (rep.size() & 1) sum += ((uint32_t)rep.back() << 8);
            while (sum >> 16) sum = (sum & 0xFFFF) + (sum >> 16);
            uint16_t csum = (uint16_t)(~sum);
            rep[36] = csum >> 8; rep[37] = csum & 0xFF;
            std::lock_guard<std::mutex> lk(net_mtx);
            net_rx_pkts.push_back(std::move(rep));
        }
    }

    void process_net_tx() {
        VirtioMmioDev& d = bridge->virtio[4];
        if (!d.present || !d.q[1].ready) return;
        uint16_t head = 0;
        while (pop_avail(4, 1, head)) {
            std::vector<uint8_t> raw;
            uint16_t cur = head;
            for (int guard = 0; guard < 32; ++guard) {
                VirtqDesc desc{};
                if (!read_guest(d.q[1].desc_addr + cur * sizeof(VirtqDesc), &desc, sizeof(desc))) break;
                size_t old_sz = raw.size();
                raw.resize(old_sz + desc.len);
                read_guest(desc.addr, raw.data() + old_sz, desc.len);
                if (!(desc.flags & VRING_DESC_F_NEXT)) break;
                cur = desc.next;
            }
            if (raw.size() > 12) {
                std::vector<uint8_t> frame(raw.begin() + 12, raw.end()); // strip 12B virtio_net_hdr_v1
                net_tx_pkts++;
                handle_guest_eth_frame(frame);
            }
            push_used(4, 1, head, 0);
        }
    }

    void process_net_rx() {
        std::lock_guard<std::mutex> lk(net_mtx);
        if (net_rx_pkts.empty()) return;
        VirtioMmioDev& d = bridge->virtio[4];
        if (!d.present || !d.q[0].ready) return;
        while (!net_rx_pkts.empty()) {
            uint16_t head = 0;
            if (!pop_avail(4, 0, head)) break;
            VirtqDesc desc{};
            if (!read_guest(d.q[0].desc_addr + head * sizeof(VirtqDesc), &desc, sizeof(desc))) break;
            const auto& frame = net_rx_pkts.front();
            std::vector<uint8_t> buf(12 + frame.size(), 0);
            std::memcpy(buf.data() + 12, frame.data(), frame.size());
            uint32_t wlen = (uint32_t)(buf.size() < desc.len ? buf.size() : desc.len);
            write_guest(desc.addr, buf.data(), wlen);
            net_rx_pkts.pop_front();
            net_rx_cnt++;
            push_used(4, 0, head, wlen);
        }
    }
};

} // namespace gpuvm
