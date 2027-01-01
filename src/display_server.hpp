#pragma once

#include "common.cuh"
#include "virtio_host.hpp"
#include "nvenc_streamer.hpp"
#include "web_ui.hpp"

#include <cuda_runtime.h>
#include <png.h>
#include <vector>
#include <string>
#include <thread>
#include <mutex>
#include <atomic>
#include <memory>
#include <functional>
#include <unordered_set>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <cctype>
#include <algorithm>
#include <cerrno>
#include <sys/socket.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <arpa/inet.h>
#include <unistd.h>
#include <fcntl.h>

namespace gpuvm {

// ============================================================================
// Self-Contained RFC 3174 SHA-1 + Base64 for RFC 6455 WebSocket Handshake
// ============================================================================
namespace ws_crypto {

inline void sha1(const uint8_t* data, size_t len, uint8_t out[20]) {
    uint32_t h0 = 0x67452301u, h1 = 0xEFCDAB89u, h2 = 0x98BADCFEu,
             h3 = 0x10325476u, h4 = 0xC3D2E1F0u;
    uint64_t bit_len = (uint64_t)len * 8ULL;

    std::vector<uint8_t> msg(data, data + len);
    msg.push_back(0x80);
    while ((msg.size() % 64) != 56) msg.push_back(0x00);
    for (int i = 7; i >= 0; --i) msg.push_back((uint8_t)((bit_len >> (i * 8)) & 0xFF));

    auto rol = [](uint32_t v, int s) { return (v << s) | (v >> (32 - s)); };

    for (size_t off = 0; off < msg.size(); off += 64) {
        uint32_t w[80];
        for (int i = 0; i < 16; ++i) {
            w[i] = ((uint32_t)msg[off + i*4 + 0] << 24) |
                   ((uint32_t)msg[off + i*4 + 1] << 16) |
                   ((uint32_t)msg[off + i*4 + 2] <<  8) |
                   ((uint32_t)msg[off + i*4 + 3]);
        }
        for (int i = 16; i < 80; ++i) w[i] = rol(w[i-3] ^ w[i-8] ^ w[i-14] ^ w[i-16], 1);

        uint32_t a = h0, b = h1, c = h2, d = h3, e = h4;
        for (int i = 0; i < 80; ++i) {
            uint32_t f, k;
            if (i < 20)      { f = (b & c) | ((~b) & d);           k = 0x5A827999u; }
            else if (i < 40) { f = b ^ c ^ d;                      k = 0x6ED9EBA1u; }
            else if (i < 60) { f = (b & c) | (b & d) | (c & d);    k = 0x8F1BBCDCu; }
            else             { f = b ^ c ^ d;                      k = 0xCA62C1D6u; }
            uint32_t t = rol(a, 5) + f + e + k + w[i];
            e = d; d = c; c = rol(b, 30); b = a; a = t;
        }
        h0 += a; h1 += b; h2 += c; h3 += d; h4 += e;
    }
    uint32_t hs[5] = {h0, h1, h2, h3, h4};
    for (int i = 0; i < 5; ++i) {
        out[i*4 + 0] = (uint8_t)(hs[i] >> 24);
        out[i*4 + 1] = (uint8_t)(hs[i] >> 16);
        out[i*4 + 2] = (uint8_t)(hs[i] >>  8);
        out[i*4 + 3] = (uint8_t)(hs[i] & 0xFF);
    }
}

inline std::string base64_encode(const uint8_t* data, size_t len) {
    static const char* tbl = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    std::string out;
    out.reserve(((len + 2) / 3) * 4);
    for (size_t i = 0; i < len; i += 3) {
        uint32_t v = ((uint32_t)data[i] << 16) |
                     ((i + 1 < len ? (uint32_t)data[i + 1] : 0u) << 8) |
                     (i + 2 < len ? (uint32_t)data[i + 2] : 0u);
        out.push_back(tbl[(v >> 18) & 0x3F]);
        out.push_back(tbl[(v >> 12) & 0x3F]);
        out.push_back(i + 1 < len ? tbl[(v >> 6) & 0x3F] : '=');
        out.push_back(i + 2 < len ? tbl[v & 0x3F] : '=');
    }
    return out;
}

inline std::string ws_accept_key(const std::string& client_key) {
    std::string s = client_key + "258EAFA5-E914-47DA-95CA-C5AB0DC85B11";
    uint8_t digest[20];
    sha1(reinterpret_cast<const uint8_t*>(s.data()), s.size(), digest);
    return base64_encode(digest, 20);
}

inline std::string json_escape(const char* data, size_t len) {
    std::string out;
    out.reserve(len + 16);
    for (size_t i = 0; i < len; ++i) {
        unsigned char c = (unsigned char)data[i];
        if (c == '\"') out += "\\\"";
        else if (c == '\\') out += "\\\\";
        else if (c == '\n') out += "\\n";
        else if (c == '\r') out += "\\r";
        else if (c == '\t') out += "\\t";
        else if (c < 0x20 || c >= 0x7F) {
            char buf[8];
            std::snprintf(buf, sizeof(buf), "\\u%04x", (unsigned)c);
            out += buf;
        } else {
            out.push_back((char)c);
        }
    }
    return out;
}

} // namespace ws_crypto

// ============================================================================
// Direct-VRAM Display & Interactive NVENC Web Desktop Server:
//   - Zero-copy RTX NVENC H.264 streaming straight from VRAM (0x5000_0000)
//   - Multi-client HTTP + RFC 6455 WebSocket Server (--http PORT)
//     * WebCodecs AVCC (Safari 16.4+ & Chrome, ~15ms latency)
//     * MSE fMP4 (<video>, works on plain remote HTTP)
//     * Lossless PNG Fallback + /frame.png + /health
//     * Full VirtIO Keyboard, Absolute Mouse, Wheel, and Serial UART Console
//   - Built-in RFB 3.8 VNC Server (--vnc PORT)
// ============================================================================
// Process-wide NVENC Hardware Session Pool (prevents exhausting GPU NVENC slots across multi-VM tenants)
struct NvencSessionPool {
    std::atomic<int> active{0};
    std::atomic<int> max_sessions{24};

    bool try_acquire() {
        int cur = active.load(std::memory_order_relaxed);
        int lim = max_sessions.load(std::memory_order_relaxed);
        while (cur < lim) {
            if (active.compare_exchange_weak(cur, cur + 1, std::memory_order_acq_rel)) return true;
        }
        return false;
    }

    void release() {
        int prev = active.fetch_sub(1, std::memory_order_acq_rel);
        if (prev <= 0) active.store(0, std::memory_order_release);
    }

    bool has_capacity() const {
        return active.load(std::memory_order_relaxed) < max_sessions.load(std::memory_order_relaxed);
    }
};

class DisplayServer {
public:
    enum class StreamMode { WEBCODECS, MSE, PNG, TERMINAL };

    struct WsClient {
        std::atomic<int>         fd{-1};
        std::mutex               send_mtx;
        std::atomic<bool>        alive{true};
        std::atomic<int>         mode{(int)StreamMode::WEBCODECS};
        std::atomic<bool>        sent_config{false};
        std::atomic<bool>        need_keyframe{true};
        uint32_t                 prev_btn = 0;
        std::mutex               keys_mtx;
        std::unordered_set<uint16_t> held_keys;
    };

    HostBridge*       bridge    = nullptr;
    VirtioHostEngine* virtio    = nullptr;
    uint32_t*         d_fb      = nullptr;
    uint32_t          width     = 1280;
    uint32_t          height    = 720;
    uint32_t          stream_fps = 30;
    uint32_t          stream_kbps = 4000;
    cudaStream_t      fb_stream = nullptr;

    std::mutex            fb_mtx;
    std::vector<uint32_t> host_fb;      // x8r8g8b8 pixels (for PNG & VNC)
    uint64_t              frame_seq = 0;

    // Zero-copy NVENC streamer (owned & driven exclusively by nvenc_thread)
    NvencStreamer         nvenc;
    NvencSessionPool*     nvenc_pool = nullptr;
    bool                  lazy_nvenc = false;
    bool                  pool_slot_held = false;
    double                nvenc_idle_sec = 10.0;
    std::atomic<bool>     nvenc_active{false};
    std::atomic<bool>     force_idr_req{false};
    std::atomic<uint64_t> nvenc_frames_encoded{0};
    std::string           nvenc_codec_str = "avc1.42e01f";
    std::string           nvenc_encoder_name = "none";
    std::mutex            meta_mtx;

    // UART Console Bridge (bidirectional web serial drawer)
    std::function<void(const uint8_t*, size_t)> uart_rx_cb;
    std::mutex            uart_mtx;
    std::string           uart_history;

    // Active WebSocket clients
    std::mutex                               clients_mtx;
    std::vector<std::shared_ptr<WsClient>>   clients;
    std::string                              auth_token;

    std::atomic<bool> stop_flag{false};
    std::thread       http_thread;
    std::thread       nvenc_thread;
    std::thread       vnc_thread;
    int               http_fd = -1;
    int               vnc_fd  = -1;

    void init(HostBridge* b, VirtioHostEngine* v, uint32_t* fb_dev, uint32_t w, uint32_t h,
              uint32_t fps = 30, uint32_t bitrate_kbps = 4000) {
        bridge      = b;
        virtio      = v;
        d_fb        = fb_dev;
        width       = fb_dev ? w : 0u;
        height      = fb_dev ? h : 0u;
        stream_fps  = fps;
        stream_kbps = bitrate_kbps;
        if (d_fb && width > 0 && height > 0) {
            host_fb.assign((size_t)width * height, 0xFF101418u);
            cudaStreamCreateWithFlags(&fb_stream, cudaStreamNonBlocking);
        } else {
            host_fb.clear();
            fb_stream = nullptr;
        }
        if (const char* env_idle = std::getenv("GPUVMD_NVENC_IDLE_SEC")) {
            double v_idle = std::atof(env_idle);
            if (v_idle >= 0.5 && v_idle <= 600.0) nvenc_idle_sec = v_idle;
        }
    }

    // Headless / multi-VM mode: start ONLY the lazy NVENC stream worker (if d_fb != nullptr), no listening socket!
    void start_stream_worker_only(NvencSessionPool* pool, bool lazy = true) {
        nvenc_pool = pool;
        lazy_nvenc = lazy;
        if (d_fb && width > 0 && height > 0 && !nvenc_thread.joinable()) {
            nvenc_thread = std::thread([this]() { nvenc_stream_loop(); });
        }
    }

    // Handle an already-accepted WebSocket upgrade from an external HTTP router (e.g. gpuvmd)
    void handle_external_ws(int fd, const std::string& ws_key) {
        handle_ws_client(fd, ws_key);
    }

    size_t client_count() {
        std::lock_guard<std::mutex> lk(clients_mtx);
        return clients.size();
    }

    bool is_nvenc_active() const {
        return nvenc_active.load(std::memory_order_acquire);
    }

    std::string get_uart_history() {
        std::lock_guard<std::mutex> lk(uart_mtx);
        return uart_history;
    }

    void set_uart_rx_callback(std::function<void(const uint8_t*, size_t)> cb) {
        std::lock_guard<std::mutex> lk(uart_mtx);
        uart_rx_cb = std::move(cb);
    }

    void on_uart_tx(const char* data, size_t len) {
        if (!data || len == 0) return;
        {
            std::lock_guard<std::mutex> lk(uart_mtx);
            uart_history.append(data, len);
            if (uart_history.size() > 32768) {
                uart_history.erase(0, uart_history.size() - 24576);
            }
        }
        // Broadcast live UART chunk to connected WebSocket clients
        std::vector<std::shared_ptr<WsClient>> snap;
        {
            std::lock_guard<std::mutex> lk(clients_mtx);
            if (clients.empty()) return;
            snap = clients;
        }
        std::string msg = "{\"type\":\"uart\",\"data\":\"" + ws_crypto::json_escape(data, len) + "\"}";
        for (auto& c : snap) {
            if (c->alive.load()) ws_send_frame(c, 0x01, msg.data(), msg.size());
        }
    }

    void start_http(int port, const std::string& bind_addr = "127.0.0.1", const std::string& token = "") {
        if (port <= 0) return;
        auth_token = token;
        http_fd = create_listen_socket(port, bind_addr);
        if (http_fd < 0) {
            fprintf(stderr, "[Display] ERROR: Failed to bind HTTP/WebSocket server on %s:%d\n",
                    bind_addr.c_str(), port);
            return;
        }
        fprintf(stderr, "[Display] NVENC Web Desktop listening on http://%s:%d/\n",
                bind_addr.c_str(), port);
        if (bind_addr == "127.0.0.1") {
            fprintf(stderr, "[Display] From your MacBook: ssh -N -L %d:127.0.0.1:%d <user>@<cloud-gpu>  ->  open http://localhost:%d/\n",
                    port, port, port);
        }
        nvenc_thread = std::thread([this]() { nvenc_stream_loop(); });
        http_thread  = std::thread([this]() { http_accept_loop(); });
    }

    void start_vnc(int port, const std::string& bind_addr = "127.0.0.1") {
        if (port <= 0) return;
        vnc_fd = create_listen_socket(port, bind_addr);
        if (vnc_fd < 0) {
            fprintf(stderr, "[Display] ERROR: Failed to bind VNC server on %s:%d\n",
                    bind_addr.c_str(), port);
            return;
        }
        fprintf(stderr, "[Display] RFB/VNC server listening on %s:%d\n", bind_addr.c_str(), port);
        vnc_thread = std::thread([this]() { vnc_loop(); });
    }

    void shutdown() {
        stop_flag.store(true, std::memory_order_release);
        if (http_fd >= 0) { ::shutdown(http_fd, SHUT_RDWR); ::close(http_fd); http_fd = -1; }
        if (vnc_fd  >= 0) { ::shutdown(vnc_fd,  SHUT_RDWR); ::close(vnc_fd);  vnc_fd  = -1; }
        {
            std::lock_guard<std::mutex> lk(clients_mtx);
            for (auto& c : clients) {
                c->alive.store(false, std::memory_order_release);
                int cfd = c->fd.load(std::memory_order_acquire);
                if (cfd >= 0) ::shutdown(cfd, SHUT_RDWR);
            }
        }
        if (http_thread.joinable())  http_thread.join();
        if (nvenc_thread.joinable()) nvenc_thread.join();
        if (vnc_thread.joinable())   vnc_thread.join();
        if (fb_stream) { cudaStreamDestroy(fb_stream); fb_stream = nullptr; }
    }

    // Pull latest VRAM framebuffer to host RAM (for PNG snapshots / VNC / PNG fallback)
    bool sync_from_vram(bool force = false) {
        if (!d_fb || !bridge || !fb_stream || stop_flag.load(std::memory_order_acquire)) return false;
        uint32_t dirty = __atomic_exchange_n((uint32_t*)&bridge->fb_dirty, 0u, __ATOMIC_SEQ_CST);
        if (!dirty && !force) return false;
        std::lock_guard<std::mutex> lk(fb_mtx);
        if (!fb_stream || stop_flag.load(std::memory_order_acquire)) return false;
        cudaMemcpyAsync(host_fb.data(), d_fb, (size_t)width * height * 4,
                        cudaMemcpyDeviceToHost, fb_stream);
        cudaStreamSynchronize(fb_stream);
        frame_seq++;
        return true;
    }

    // Encode current host_fb as RGB PNG into memory
    std::vector<uint8_t> encode_png_mem() {
        std::lock_guard<std::mutex> lk(fb_mtx);
        std::vector<uint8_t> out;
        if (!d_fb || width == 0 || height == 0 || host_fb.size() < (size_t)width * height) return out;
        png_structp png = png_create_write_struct(PNG_LIBPNG_VER_STRING, nullptr, nullptr, nullptr);
        if (!png) return out;
        png_infop info = png_create_info_struct(png);
        if (!info) { png_destroy_write_struct(&png, nullptr); return out; }
        if (setjmp(png_jmpbuf(png))) { png_destroy_write_struct(&png, &info); return out; }

        auto write_cb = [](png_structp p, png_bytep data, png_size_t len) {
            auto* vec = (std::vector<uint8_t>*)png_get_io_ptr(p);
            vec->insert(vec->end(), data, data + len);
        };
        png_set_write_fn(png, &out, write_cb, nullptr);
        png_set_compression_level(png, 1);
        png_set_IHDR(png, info, width, height, 8, PNG_COLOR_TYPE_RGB,
                     PNG_INTERLACE_NONE, PNG_COMPRESSION_TYPE_DEFAULT, PNG_FILTER_TYPE_DEFAULT);
        png_write_info(png, info);

        std::vector<uint8_t> row(width * 3);
        for (uint32_t y = 0; y < height; ++y) {
            const uint32_t* src = &host_fb[(size_t)y * width];
            for (uint32_t x = 0; x < width; ++x) {
                uint32_t px = src[x];
                row[x * 3 + 0] = (uint8_t)((px >> 16) & 0xFF);
                row[x * 3 + 1] = (uint8_t)((px >> 8)  & 0xFF);
                row[x * 3 + 2] = (uint8_t)(px & 0xFF);
            }
            png_write_row(png, row.data());
        }
        png_write_end(png, nullptr);
        png_destroy_write_struct(&png, &info);
        return out;
    }

    bool save_png(const std::string& path) {
        sync_from_vram(true);
        auto data = encode_png_mem();
        if (data.empty()) return false;
        FILE* f = std::fopen(path.c_str(), "wb");
        if (!f) return false;
        std::fwrite(data.data(), 1, data.size(), f);
        std::fclose(f);
        return true;
    }

private:
    static int create_listen_socket(int port, const std::string& bind_addr) {
        int fd = ::socket(AF_INET, SOCK_STREAM, 0);
        if (fd < 0) return -1;
        int opt = 1;
        ::setsockopt(fd, SOL_SOCKET, SO_REUSEADDR, &opt, sizeof(opt));
        sockaddr_in addr{};
        addr.sin_family = AF_INET;
        addr.sin_port   = htons((uint16_t)port);
        if (bind_addr.empty() || bind_addr == "0.0.0.0" || bind_addr == "*") {
            addr.sin_addr.s_addr = INADDR_ANY;
        } else {
            if (::inet_pton(AF_INET, bind_addr.c_str(), &addr.sin_addr) != 1) {
                addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
            }
        }
        if (::bind(fd, (sockaddr*)&addr, sizeof(addr)) < 0 || ::listen(fd, 128) < 0) {
            ::close(fd);
            return -1;
        }
        return fd;
    }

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

    static bool recv_all(int fd, void* buf, size_t len) {
        uint8_t* p = (uint8_t*)buf;
        while (len > 0) {
            ssize_t n = ::recv(fd, p, len, 0);
            if (n < 0) {
                if (errno == EINTR) continue;
                return false;
            }
            if (n == 0) return false;
            p += n; len -= (size_t)n;
        }
        return true;
    }

    // Send a single RFC 6455 WebSocket frame (opcode 0x01=text, 0x02=binary, 0x0A=pong)
    static bool ws_send_frame(const std::shared_ptr<WsClient>& c, uint8_t opcode,
                              const void* payload, size_t len) {
        if (!c || !c->alive.load(std::memory_order_acquire)) return false;
        uint8_t hdr[10];
        size_t hlen = 0;
        hdr[0] = (uint8_t)(0x80u | (opcode & 0x0Fu));
        if (len <= 125) {
            hdr[1] = (uint8_t)len;
            hlen = 2;
        } else if (len <= 65535) {
            hdr[1] = 126;
            hdr[2] = (uint8_t)((len >> 8) & 0xFF);
            hdr[3] = (uint8_t)(len & 0xFF);
            hlen = 4;
        } else {
            hdr[1] = 127;
            uint64_t l64 = (uint64_t)len;
            for (int i = 0; i < 8; ++i) hdr[2 + i] = (uint8_t)((l64 >> ((7 - i) * 8)) & 0xFF);
            hlen = 10;
        }
        std::lock_guard<std::mutex> lk(c->send_mtx);
        int cfd = c->fd.load(std::memory_order_acquire);
        if (!c->alive.load(std::memory_order_acquire) || cfd < 0) return false;
        if (!send_all(cfd, hdr, hlen) || (len > 0 && !send_all(cfd, payload, len))) {
            c->alive.store(false, std::memory_order_release);
            return false;
        }
        return true;
    }

    // Zero-Copy RTX NVENC Hardware Encoding & Broadcast Loop (supports eager & lazy pooled modes!)
    void nvenc_stream_loop() {
        // Bind primary CUDA device context on this thread before NVENC init!
        cudaSetDevice(0);

        auto start_nvenc_session = [&]() -> bool {
            if (nvenc_active.load(std::memory_order_acquire)) return true;
            if (!d_fb || width == 0 || height == 0) return false;
            if (nvenc_pool) {
                if (!nvenc_pool->try_acquire()) {
                    return false;
                }
                pool_slot_held = true;
            }
            if (nvenc.init(d_fb, width, height, stream_fps, stream_kbps)) {
                nvenc_active.store(true, std::memory_order_release);
                {
                    std::lock_guard<std::mutex> lk(meta_mtx);
                    nvenc_encoder_name = nvenc.encoder_name();
                }
                EncodedFrame warm;
                if (nvenc.capture_and_encode(true, true, warm) && !warm.codec_string.empty()) {
                    std::lock_guard<std::mutex> lk(meta_mtx);
                    nvenc_codec_str = warm.codec_string;
                }
                return true;
            }
            if (pool_slot_held && nvenc_pool) {
                nvenc_pool->release();
                pool_slot_held = false;
            }
            return false;
        };

        auto stop_nvenc_session = [&]() {
            if (nvenc_active.load(std::memory_order_acquire)) {
                nvenc.shutdown();
                nvenc_active.store(false, std::memory_order_release);
                {
                    std::lock_guard<std::mutex> lk(meta_mtx);
                    nvenc_encoder_name = "none";
                }
            }
            if (pool_slot_held && nvenc_pool) {
                nvenc_pool->release();
                pool_slot_held = false;
            }
        };

        if (!lazy_nvenc) {
            if (!start_nvenc_session()) {
                fprintf(stderr, "[Display] H.264 encoder unavailable; falling back to PNG WebSocket streaming\n");
            }
        }

        const auto frame_period = std::chrono::microseconds(1000000 / std::max<uint32_t>(5u, stream_fps));
        auto last_heartbeat     = std::chrono::steady_clock::now();
        auto last_png_sent      = std::chrono::steady_clock::now() - std::chrono::seconds(1);
        auto last_h264_viewer   = std::chrono::steady_clock::now();
        auto last_nvenc_retry   = std::chrono::steady_clock::now() - std::chrono::seconds(5);

        while (!stop_flag.load()) {
            auto loop_t0 = std::chrono::steady_clock::now();

            std::vector<std::shared_ptr<WsClient>> snap;
            bool need_h264 = false, need_png = false, any_need_idr = false;
            {
                std::lock_guard<std::mutex> lk(clients_mtx);
                clients.erase(std::remove_if(clients.begin(), clients.end(),
                    [](const std::shared_ptr<WsClient>& c) { return !c->alive.load(); }), clients.end());
                snap = clients;
            }
            for (auto& c : snap) {
                auto m = (StreamMode)c->mode.load();
                if (m == StreamMode::TERMINAL) continue;
                if (m == StreamMode::PNG) need_png = true;
                else need_h264 = true;
                if (c->need_keyframe.load() || !c->sent_config.load()) any_need_idr = true;
            }

            if (need_h264) {
                last_h264_viewer = loop_t0;
                if (lazy_nvenc && !nvenc_active.load(std::memory_order_acquire)) {
                    if (std::chrono::duration<double>(loop_t0 - last_nvenc_retry).count() >= 1.0) {
                        last_nvenc_retry = loop_t0;
                        if (start_nvenc_session()) {
                            any_need_idr = true;
                        }
                    }
                }
            } else if (lazy_nvenc && nvenc_active.load(std::memory_order_acquire)) {
                if (std::chrono::duration<double>(loop_t0 - last_h264_viewer).count() >= nvenc_idle_sec) {
                    stop_nvenc_session();
                }
            }

            if (!need_h264 && !need_png) {
                std::this_thread::sleep_for(std::chrono::milliseconds(40));
                continue;
            }

            if (force_idr_req.exchange(false)) any_need_idr = true;

            // 1. Zero-Copy NVENC H.264 encode + broadcast (WebCodecs AVCC & MSE fMP4)
            bool h264_fallback_png = false;
            if (need_h264 && nvenc_active.load(std::memory_order_acquire)) {
                bool heartbeat = (std::chrono::duration<double>(loop_t0 - last_heartbeat).count() >= 1.0);
                EncodedFrame ef;
                if (nvenc.capture_and_encode(heartbeat, any_need_idr, ef)) {
                    nvenc_frames_encoded.fetch_add(1);
                    if (heartbeat) last_heartbeat = loop_t0;
                    {
                        std::lock_guard<std::mutex> lk(meta_mtx);
                        if (!ef.codec_string.empty()) nvenc_codec_str = ef.codec_string;
                    }

                    // Build WebCodecs Config packet (0x01) if needed
                    std::vector<uint8_t> wc_cfg;
                    if (!ef.avcc_config.empty()) {
                        uint8_t clen = (uint8_t)std::min<size_t>(255, ef.codec_string.size());
                        wc_cfg.reserve(6 + clen + ef.avcc_config.size());
                        wc_cfg.push_back(0x01);
                        wc_cfg.push_back((uint8_t)((ef.width  >> 8) & 0xFF));
                        wc_cfg.push_back((uint8_t)( ef.width        & 0xFF));
                        wc_cfg.push_back((uint8_t)((ef.height >> 8) & 0xFF));
                        wc_cfg.push_back((uint8_t)( ef.height       & 0xFF));
                        wc_cfg.push_back(clen);
                        wc_cfg.insert(wc_cfg.end(), ef.codec_string.begin(), ef.codec_string.begin() + clen);
                        wc_cfg.insert(wc_cfg.end(), ef.avcc_config.begin(), ef.avcc_config.end());
                    }

                    // Build WebCodecs AVCC AU packet (0x02)
                    std::vector<uint8_t> wc_au;
                    if (!ef.avcc_data.empty()) {
                        wc_au.reserve(10 + ef.avcc_data.size());
                        wc_au.push_back(0x02);
                        wc_au.push_back(ef.is_keyframe ? 1u : 0u);
                        for (int i = 7; i >= 0; --i) wc_au.push_back((uint8_t)((ef.pts_us >> (i * 8)) & 0xFF));
                        wc_au.insert(wc_au.end(), ef.avcc_data.begin(), ef.avcc_data.end());
                    }

                    // Build MSE fMP4 Init (0x03) & Segment (0x04)
                    std::vector<uint8_t> mse_init;
                    if (!ef.fmp4_init.empty()) {
                        uint8_t clen = (uint8_t)std::min<size_t>(255, ef.codec_string.size());
                        mse_init.reserve(2 + clen + ef.fmp4_init.size());
                        mse_init.push_back(0x03);
                        mse_init.push_back(clen);
                        mse_init.insert(mse_init.end(), ef.codec_string.begin(), ef.codec_string.begin() + clen);
                        mse_init.insert(mse_init.end(), ef.fmp4_init.begin(), ef.fmp4_init.end());
                    }
                    std::vector<uint8_t> mse_seg;
                    if (!ef.fmp4_segment.empty()) {
                        mse_seg.reserve(2 + ef.fmp4_segment.size());
                        mse_seg.push_back(0x04);
                        mse_seg.push_back(ef.is_keyframe ? 1u : 0u);
                        mse_seg.insert(mse_seg.end(), ef.fmp4_segment.begin(), ef.fmp4_segment.end());
                    }

                    for (auto& c : snap) {
                        if (!c->alive.load()) continue;
                        auto m = (StreamMode)c->mode.load();
                        if (m == StreamMode::WEBCODECS) {
                            if (!c->sent_config.load() && !wc_cfg.empty()) {
                                if (ws_send_frame(c, 0x02, wc_cfg.data(), wc_cfg.size())) {
                                    c->sent_config.store(true);
                                }
                            }
                            if (c->sent_config.load() && !wc_au.empty()) {
                                if (c->need_keyframe.load() && !ef.is_keyframe) continue;
                                if (ws_send_frame(c, 0x02, wc_au.data(), wc_au.size())) {
                                    if (ef.is_keyframe) c->need_keyframe.store(false);
                                }
                            }
                        } else if (m == StreamMode::MSE) {
                            if (!c->sent_config.load() && !mse_init.empty()) {
                                if (ws_send_frame(c, 0x02, mse_init.data(), mse_init.size())) {
                                    c->sent_config.store(true);
                                }
                            }
                            if (c->sent_config.load() && !mse_seg.empty()) {
                                if (c->need_keyframe.load() && !ef.is_keyframe) continue;
                                if (ws_send_frame(c, 0x02, mse_seg.data(), mse_seg.size())) {
                                    if (ef.is_keyframe) c->need_keyframe.store(false);
                                }
                            }
                        }
                    }
                }
            } else if (need_h264) {
                // NVENC pool saturated or unavailable -> fall back gracefully to PNG frames!
                h264_fallback_png = true;
            }

            // 2. PNG Fallback broadcast (~5 FPS max)
            if ((need_png || h264_fallback_png) && std::chrono::duration<double>(loop_t0 - last_png_sent).count() >= 0.2) {
                last_png_sent = loop_t0;
                sync_from_vram(true);
                auto png = encode_png_mem();
                if (!png.empty()) {
                    std::vector<uint8_t> pkt;
                    pkt.reserve(1 + png.size());
                    pkt.push_back(0x05);
                    pkt.insert(pkt.end(), png.begin(), png.end());
                    for (auto& c : snap) {
                        if (!c->alive.load()) continue;
                        auto m = (StreamMode)c->mode.load();
                        if (m == StreamMode::PNG || (h264_fallback_png && (m == StreamMode::WEBCODECS || m == StreamMode::MSE))) {
                            ws_send_frame(c, 0x02, pkt.data(), pkt.size());
                        }
                    }
                }
            }

            auto elapsed = std::chrono::steady_clock::now() - loop_t0;
            if (elapsed < frame_period) {
                std::this_thread::sleep_for(frame_period - elapsed);
            }
        }
        stop_nvenc_session();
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

    bool check_token(const std::string& target) const {
        if (auth_token.empty()) return true;
        std::string needle = "token=" + auth_token;
        return target.find(needle) != std::string::npos;
    }

    void http_accept_loop() {
        while (!stop_flag.load()) {
            int cfd = ::accept(http_fd, nullptr, nullptr);
            if (cfd < 0) continue;
            int one = 1;
            ::setsockopt(cfd, IPPROTO_TCP, TCP_NODELAY, &one, sizeof(one));
            std::thread([this, cfd]() { handle_http_connection(cfd); }).detach();
        }
    }

    void handle_http_connection(int cfd) {
        // Read full HTTP request headers (up to 8 KiB)
        std::string req;
        req.reserve(2048);
        char buf[2048];
        timeval tv{5, 0};
        ::setsockopt(cfd, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));
        while (req.find("\r\n\r\n") == std::string::npos && req.size() < 8192) {
            ssize_t n = ::recv(cfd, buf, sizeof(buf), 0);
            if (n <= 0) { ::close(cfd); return; }
            req.append(buf, (size_t)n);
        }
        // Clear receive timeout for WebSocket longevity
        timeval tv0{0, 0};
        ::setsockopt(cfd, SOL_SOCKET, SO_RCVTIMEO, &tv0, sizeof(tv0));

        // Parse request line: METHOD TARGET HTTP/1.1
        size_t sp1 = req.find(' ');
        size_t sp2 = (sp1 != std::string::npos) ? req.find(' ', sp1 + 1) : std::string::npos;
        if (sp1 == std::string::npos || sp2 == std::string::npos) { ::close(cfd); return; }
        std::string target = req.substr(sp1 + 1, sp2 - sp1 - 1);

        if (!check_token(target) && target.rfind("/health", 0) != 0) {
            const char* unauth = "HTTP/1.1 401 Unauthorized\r\nContent-Type: text/plain\r\nConnection: close\r\n\r\nInvalid or missing ?token=\n";
            send_all(cfd, unauth, std::strlen(unauth));
            ::close(cfd);
            return;
        }

        std::string upgrade = extract_header(req, "upgrade");
        for (char& ch : upgrade) ch = (char)std::tolower((unsigned char)ch);
        if (target.rfind("/ws", 0) == 0 && upgrade == "websocket") {
            std::string ws_key = extract_header(req, "sec-websocket-key");
            if (ws_key.empty()) { ::close(cfd); return; }
            handle_ws_client(cfd, ws_key);
            ::close(cfd);
            return;
        }

        if (target.rfind("/frame.png", 0) == 0) {
            sync_from_vram(true);
            auto png = encode_png_mem();
            char hdr[256];
            int hlen = std::snprintf(hdr, sizeof(hdr),
                "HTTP/1.1 200 OK\r\nContent-Type: image/png\r\nCache-Control: no-store\r\nConnection: close\r\nContent-Length: %zu\r\n\r\n",
                png.size());
            send_all(cfd, hdr, hlen);
            send_all(cfd, png.data(), png.size());
        } else if (target.rfind("/health", 0) == 0) {
            size_t ncli = 0;
            { std::lock_guard<std::mutex> lk(clients_mtx); ncli = clients.size(); }
            std::string codec, enc;
            { std::lock_guard<std::mutex> lk(meta_mtx); codec = nvenc_codec_str; enc = nvenc_encoder_name; }
            char body[640];
            int blen = std::snprintf(body, sizeof(body),
                "{\"ok\":true,\"width\":%u,\"height\":%u,\"nvenc\":%s,\"hw_nvenc\":%s,\"encoder\":\"%s\",\"codec\":\"%s\","
                "\"fps\":%u,\"bitrate_kbps\":%u,\"frames_encoded\":%llu,\"clients\":%zu}\n",
                width, height, nvenc_active.load() ? "true" : "false", nvenc.is_hw_nvenc() ? "true" : "false",
                enc.c_str(), codec.c_str(),
                stream_fps, stream_kbps, (unsigned long long)nvenc_frames_encoded.load(), ncli);
            char hdr[256];
            int hlen = std::snprintf(hdr, sizeof(hdr),
                "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nCache-Control: no-store\r\nConnection: close\r\nContent-Length: %d\r\n\r\n",
                blen);
            send_all(cfd, hdr, hlen);
            send_all(cfd, body, blen);
        } else {
            size_t html_len = std::strlen(kWebDesktopHtml);
            char hdr[256];
            int hlen = std::snprintf(hdr, sizeof(hdr),
                "HTTP/1.1 200 OK\r\nContent-Type: text/html; charset=utf-8\r\nCache-Control: no-store\r\nConnection: close\r\nContent-Length: %zu\r\n\r\n",
                html_len);
            send_all(cfd, hdr, hlen);
            send_all(cfd, kWebDesktopHtml, html_len);
        }
        ::close(cfd);
    }

    void handle_ws_client(int fd, const std::string& ws_key) {
        if (stop_flag.load(std::memory_order_acquire)) return;
        std::string accept = ws_crypto::ws_accept_key(ws_key);
        std::string resp =
            "HTTP/1.1 101 Switching Protocols\r\n"
            "Upgrade: websocket\r\n"
            "Connection: Upgrade\r\n"
            "Sec-WebSocket-Accept: " + accept + "\r\n\r\n";
        if (!send_all(fd, resp.data(), resp.size())) return;

        auto cli = std::make_shared<WsClient>();
        cli->fd.store(fd, std::memory_order_release);
        // Default to TERMINAL mode when headless or in lazy NVENC mode until client selects video mode
        if (!d_fb || lazy_nvenc) {
            cli->mode.store((int)StreamMode::TERMINAL);
        }
        {
            std::lock_guard<std::mutex> lk(clients_mtx);
            if (stop_flag.load(std::memory_order_acquire)) return;
            clients.push_back(cli);
        }

        // Send initial hello metadata + recent UART console backlog
        std::string codec, enc;
        { std::lock_guard<std::mutex> lk(meta_mtx); codec = nvenc_codec_str; enc = nvenc_encoder_name; }
        bool nvenc_avail = nvenc_active.load(std::memory_order_acquire) ||
                           (lazy_nvenc && d_fb != nullptr && (!nvenc_pool || nvenc_pool->has_capacity()));
        bool hw_avail    = nvenc.is_hw_nvenc() || (lazy_nvenc && d_fb != nullptr);
        char hello[384];
        int hlen = std::snprintf(hello, sizeof(hello),
            "{\"type\":\"hello\",\"w\":%u,\"h\":%u,\"nvenc\":%s,\"hw_nvenc\":%s,\"encoder\":\"%s\",\"codec\":\"%s\",\"fps\":%u,\"bitrate\":%u}",
            width, height, nvenc_avail ? "true" : "false", hw_avail ? "true" : "false",
            enc.c_str(), codec.c_str(), stream_fps, stream_kbps);
        ws_send_frame(cli, 0x01, hello, (size_t)hlen);
        {
            std::string hist;
            { std::lock_guard<std::mutex> lk(uart_mtx); hist = uart_history; }
            if (!hist.empty()) {
                std::string umsg = "{\"type\":\"uart\",\"data\":\"" + ws_crypto::json_escape(hist.data(), hist.size()) + "\"}";
                ws_send_frame(cli, 0x01, umsg.data(), umsg.size());
            }
        }
        force_idr_req.store(true);

        // RFC 6455 Receive Loop
        while (!stop_flag.load() && cli->alive.load()) {
            uint8_t h2[2];
            if (!recv_all(fd, h2, 2)) break;
            uint8_t opcode = h2[0] & 0x0Fu;
            bool masked = (h2[1] & 0x80u) != 0;
            uint64_t plen = h2[1] & 0x7Fu;
            if (plen == 126) {
                uint8_t ext[2];
                if (!recv_all(fd, ext, 2)) break;
                plen = ((uint64_t)ext[0] << 8) | ext[1];
            } else if (plen == 127) {
                uint8_t ext[8];
                if (!recv_all(fd, ext, 8)) break;
                plen = 0;
                for (int i = 0; i < 8; ++i) plen = (plen << 8) | ext[i];
            }
            if (plen > 2 * 1024 * 1024) break; // safety cap

            uint8_t mask[4] = {};
            if (masked && !recv_all(fd, mask, 4)) break;
            std::vector<uint8_t> payload((size_t)plen);
            if (plen > 0 && !recv_all(fd, payload.data(), (size_t)plen)) break;
            if (masked) {
                for (size_t i = 0; i < payload.size(); ++i) payload[i] ^= mask[i & 3];
            }

            if (opcode == 0x08) { // Close
                ws_send_frame(cli, 0x08, nullptr, 0);
                break;
            } else if (opcode == 0x09) { // Ping -> Pong
                ws_send_frame(cli, 0x0A, payload.data(), payload.size());
            } else if (opcode == 0x02) { // Binary Input Event
                handle_ws_binary_input(cli, payload);
            } else if (opcode == 0x01) { // Text JSON Control / UART
                std::string txt(payload.begin(), payload.end());
                handle_ws_text_ctrl(cli, txt);
            }
        }

        // Cleanup: detach fd under send_mtx BEFORE returning (so ws_send_frame never writes to a closed/reused fd!)
        {
            std::lock_guard<std::mutex> lk(cli->send_mtx);
            cli->alive.store(false, std::memory_order_release);
            cli->fd.store(-1, std::memory_order_release);
        }
        // Release any held keyboard keys so nothing ever gets stuck!
        {
            std::lock_guard<std::mutex> lk(cli->keys_mtx);
            if (virtio) {
                for (uint16_t kc : cli->held_keys) virtio->push_key_event(kc, 0);
            }
            cli->held_keys.clear();
        }
        {
            std::lock_guard<std::mutex> lk(clients_mtx);
            clients.erase(std::remove(clients.begin(), clients.end(), cli), clients.end());
        }
    }

    void handle_ws_binary_input(const std::shared_ptr<WsClient>& cli, const std::vector<uint8_t>& p) {
        if (p.empty() || !virtio) return;
        uint8_t tag = p[0];
        if (tag == 0x10 && p.size() >= 6) { // Mouse move / buttons
            uint32_t btn = p[1];
            uint32_t ax  = ((uint32_t)p[2] << 8) | p[3];
            uint32_t ay  = ((uint32_t)p[4] << 8) | p[5];
            virtio->push_mouse_event(ax, ay, btn, cli->prev_btn);
            cli->prev_btn = btn;
        } else if (tag == 0x11 && p.size() >= 3) { // Wheel scroll
            int32_t dy = (int8_t)p[1];
            int32_t dx = (int8_t)p[2];
            virtio->push_wheel_event(dy, dx);
        } else if (tag == 0x12 && p.size() >= 4) { // Keyboard evdev scancode
            uint32_t down = p[1] ? 1u : 0u;
            uint16_t kc   = (uint16_t)(((uint16_t)p[2] << 8) | p[3]);
            if (kc > 0 && kc < 256) {
                {
                    std::lock_guard<std::mutex> lk(cli->keys_mtx);
                    if (down) cli->held_keys.insert(kc);
                    else cli->held_keys.erase(kc);
                }
                virtio->push_key_event(kc, down);
            }
        }
    }

    static std::string json_get_string(const std::string& s, const std::string& key) {
        std::string pat = "\"" + key + "\"";
        size_t p = s.find(pat);
        if (p == std::string::npos) return "";
        p = s.find(':', p + pat.size());
        if (p == std::string::npos) return "";
        p = s.find('"', p + 1);
        if (p == std::string::npos) return "";
        std::string out;
        for (size_t i = p + 1; i < s.size(); ++i) {
            char c = s[i];
            if (c == '\\' && i + 1 < s.size()) {
                char n = s[++i];
                if (n == 'n') out.push_back('\n');
                else if (n == 'r') out.push_back('\r');
                else if (n == 't') out.push_back('\t');
                else if (n == 'u' && i + 4 < s.size()) {
                    unsigned val = 0;
                    std::sscanf(s.c_str() + i + 1, "%4x", &val);
                    out.push_back((char)(val & 0xFF));
                    i += 4;
                } else {
                    out.push_back(n);
                }
            } else if (c == '"') {
                break;
            } else {
                out.push_back(c);
            }
        }
        return out;
    }

    void handle_ws_text_ctrl(const std::shared_ptr<WsClient>& cli, const std::string& txt) {
        std::string type = json_get_string(txt, "type");
        if (type == "mode") {
            std::string m = json_get_string(txt, "mode");
            if (m == "terminal" || !d_fb) cli->mode.store((int)StreamMode::TERMINAL);
            else if (m == "webcodecs")    cli->mode.store((int)StreamMode::WEBCODECS);
            else if (m == "mse")          cli->mode.store((int)StreamMode::MSE);
            else                          cli->mode.store((int)StreamMode::PNG);
            cli->sent_config.store(false);
            cli->need_keyframe.store(true);
            if (d_fb && m != "terminal") force_idr_req.store(true);
        } else if (type == "keyframe") {
            cli->need_keyframe.store(true);
            force_idr_req.store(true);
        } else if (type == "ping") {
            size_t tp = txt.find("\"t\"");
            std::string tval = "0";
            if (tp != std::string::npos) {
                size_t col = txt.find(':', tp);
                if (col != std::string::npos) {
                    size_t end = txt.find_first_of(",}", col + 1);
                    tval = txt.substr(col + 1, end - col - 1);
                }
            }
            std::string pong = "{\"type\":\"pong\",\"t\":" + tval + "}";
            ws_send_frame(cli, 0x01, pong.data(), pong.size());
        } else if (type == "cad" && virtio) {
            // Ctrl + Alt + Delete
            virtio->push_key_event(29, 1); virtio->push_key_event(56, 1); virtio->push_key_event(111, 1);
            virtio->push_key_event(111, 0); virtio->push_key_event(56, 0); virtio->push_key_event(29, 0);
        } else if (type == "uart_in") {
            std::string data = json_get_string(txt, "data");
            std::function<void(const uint8_t*, size_t)> cb;
            { std::lock_guard<std::mutex> lk(uart_mtx); cb = uart_rx_cb; }
            if (cb && !data.empty()) cb(reinterpret_cast<const uint8_t*>(data.data()), data.size());
        }
    }

    // Minimal RFB 3.8 VNC Server (Raw 32bpp BGRA + Pointer/Key -> VirtIO-Input)
    void vnc_loop() {
        while (!stop_flag.load()) {
            int cfd = ::accept(vnc_fd, nullptr, nullptr);
            if (cfd < 0) continue;
            handle_vnc_client(cfd);
            ::close(cfd);
        }
    }

    void handle_vnc_client(int fd) {
        const char* ver = "RFB 003.008\n";
        if (!send_all(fd, ver, 12)) return;
        char cver[12];
        if (!recv_all(fd, cver, 12)) return;

        uint8_t sec[2] = {1, 1};
        if (!send_all(fd, sec, 2)) return;
        uint8_t csec = 0;
        if (!recv_all(fd, &csec, 1)) return;
        uint32_t ok = 0;
        if (!send_all(fd, &ok, 4)) return;

        uint8_t shared = 0;
        if (!recv_all(fd, &shared, 1)) return;

        uint8_t init[24 + 5] = {};
        init[0] = width >> 8;  init[1] = width & 0xFF;
        init[2] = height >> 8; init[3] = height & 0xFF;
        init[4] = 32; init[5] = 24; init[6] = 0; init[7] = 1;
        init[8] = 0; init[9] = 255; init[10] = 0; init[11] = 255; init[12] = 0; init[13] = 255;
        init[14] = 16; init[15] = 8; init[16] = 0;
        init[23] = 5;
        std::memcpy(init + 24, "gpuvm", 5);
        if (!send_all(fd, init, sizeof(init))) return;

        uint32_t prev_btn = 0;
        while (!stop_flag.load()) {
            uint8_t msg = 0;
            if (!recv_all(fd, &msg, 1)) break;
            if (msg == 0) {
                uint8_t skip[19]; if (!recv_all(fd, skip, 19)) break;
            } else if (msg == 2) {
                uint8_t hdr[3]; if (!recv_all(fd, hdr, 3)) break;
                uint16_t cnt = ((uint16_t)hdr[1] << 8) | hdr[2];
                std::vector<uint8_t> skip(cnt * 4);
                if (cnt && !recv_all(fd, skip.data(), skip.size())) break;
            } else if (msg == 3) {
                uint8_t r[9]; if (!recv_all(fd, r, 9)) break;
                sync_from_vram(true);
                uint8_t hdr[16] = {};
                hdr[0] = 0; hdr[3] = 1;
                hdr[8] = width >> 8; hdr[9] = width & 0xFF;
                hdr[10] = height >> 8; hdr[11] = height & 0xFF;
                std::lock_guard<std::mutex> lk(fb_mtx);
                if (!send_all(fd, hdr, 16)) break;
                if (!send_all(fd, host_fb.data(), (size_t)width * height * 4)) break;
            } else if (msg == 4) {
                uint8_t k[7]; if (!recv_all(fd, k, 7)) break;
                uint32_t down = k[0];
                uint32_t keysym = ((uint32_t)k[3] << 24) | ((uint32_t)k[4] << 16) | ((uint32_t)k[5] << 8) | k[6];
                uint16_t kc = keysym_to_linux(keysym);
                if (kc && virtio) virtio->push_key_event(kc, down);
            } else if (msg == 5) {
                uint8_t p[5]; if (!recv_all(fd, p, 5)) break;
                uint32_t btn = p[0];
                uint32_t px = ((uint32_t)p[1] << 8) | p[2];
                uint32_t py = ((uint32_t)p[3] << 8) | p[4];
                uint32_t ax = (width > 1)  ? (px * 32767u / (width - 1))  : 0;
                uint32_t ay = (height > 1) ? (py * 32767u / (height - 1)) : 0;
                if (virtio) {
                    virtio->push_mouse_event(ax, ay, btn & 0x07u, prev_btn & 0x07u);
                    if (btn & 0x08u) virtio->push_wheel_event(+1, 0);
                    if (btn & 0x10u) virtio->push_wheel_event(-1, 0);
                }
                prev_btn = btn;
            } else if (msg == 6) {
                uint8_t h[7]; if (!recv_all(fd, h, 7)) break;
                uint32_t len = ((uint32_t)h[3] << 24) | ((uint32_t)h[4] << 16) | ((uint32_t)h[5] << 8) | h[6];
                std::vector<uint8_t> skip(len);
                if (len && !recv_all(fd, skip.data(), len)) break;
            } else {
                break;
            }
        }
    }

    static uint16_t keysym_to_linux(uint32_t ks) {
        if (ks >= 'a' && ks <= 'z') {
            static const uint16_t m[26] = {30,48,46,32,18,33,34,35,23,36,37,38,50,49,24,25,16,19,31,20,22,47,17,45,21,44};
            return m[ks - 'a'];
        }
        if (ks >= 'A' && ks <= 'Z') return keysym_to_linux(ks - 'A' + 'a');
        if (ks >= '1' && ks <= '9') return (uint16_t)(2 + (ks - '1'));
        if (ks == '0') return 11;
        switch (ks) {
            case 0xFF0D: return 28;  // Enter
            case 0xFF08: return 14;  // Backspace
            case 0xFF09: return 15;  // Tab
            case 0xFF1B: return 1;   // Escape
            case ' ':    return 57;
            case '-': case '_': return 12;
            case '=': case '+': return 13;
            case '[': case '{': return 26;
            case ']': case '}': return 27;
            case '\\': case '|': return 43;
            case ';': case ':': return 39;
            case '\'': case '"': return 40;
            case '`': case '~': return 41;
            case ',': case '<': return 51;
            case '.': case '>': return 52;
            case '/': case '?': return 53;
            case '!': return 2;  case '@': return 3;  case '#': return 4;  case '$': return 5;
            case '%': return 6;  case '^': return 7;  case '&': return 8;  case '*': return 9;
            case '(': return 10; case ')': return 11;
            case 0xFFE1: return 42;  case 0xFFE2: return 54;  // Shift L/R
            case 0xFFE3: return 29;  case 0xFFE4: return 97;  // Ctrl L/R
            case 0xFFE9: return 56;  case 0xFFEA: return 100; // Alt L/R
            case 0xFFEB: return 125; case 0xFFEC: return 126; // Super L/R
            case 0xFF50: return 102; // Home
            case 0xFF51: return 105; // Left
            case 0xFF52: return 103; // Up
            case 0xFF53: return 106; // Right
            case 0xFF54: return 108; // Down
            case 0xFF55: return 104; // PageUp
            case 0xFF56: return 109; // PageDown
            case 0xFF57: return 107; // End
            case 0xFF63: return 110; // Insert
            case 0xFFFF: return 111; // Delete
            case 0xFFBE: return 59;  case 0xFFBF: return 60;  case 0xFFC0: return 61;  case 0xFFC1: return 62;
            case 0xFFC2: return 63;  case 0xFFC3: return 64;  case 0xFFC4: return 65;  case 0xFFC5: return 66;
            case 0xFFC6: return 67;  case 0xFFC7: return 68;  case 0xFFC8: return 87;  case 0xFFC9: return 88;
            default: return 0;
        }
    }
};

} // namespace gpuvm
