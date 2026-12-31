#pragma once

// ============================================================================
// Apex-PTX Content-Addressed Persistent CUBIN Cache
//
// Stores compiled Flat kernels, Macro-Shards, and Dispatchers in
// `/dev/shm/gpuvm_cubin_cache` (overridable via `GPUVM_CUBIN_CACHE_DIR`,
// disabled completely when `GPUVM_NO_CUBIN_CACHE=1`).
//
// Key: 256-bit SHA-256 of:
//   (cache_format_version, sm_major, sm_minor, ptx_opt_level,
//    compile_only, disable_opt_const, ptx_length, ptx_bytes)
//
// Concurrency safety:
//   Writes to `<dir>/.tmp.<hex>.<pid>.<seq>` then atomic `rename()` so
//   parallel Macro-Shard threads and concurrent `gpuvm` runs never observe
//   partial or torn files.
// ============================================================================

#include <array>
#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dirent.h>
#include <errno.h>
#include <string>
#include <sys/stat.h>
#include <unistd.h>
#include <vector>

namespace apex {
namespace cache {

// ============================================================================
// Self-contained FIPS 180-4 SHA-256 (zero external library dependencies)
// ============================================================================
struct Sha256 {
    uint32_t state[8];
    uint64_t bitlen;
    uint8_t  buf[64];
    size_t   buflen;

    static constexpr uint32_t K[64] = {
        0x428a2f98u, 0x71374491u, 0xb5c0fbcfu, 0xe9b5dba5u,
        0x3956c25bu, 0x59f111f1u, 0x923f82a4u, 0xab1c5ed5u,
        0xd807aa98u, 0x12835b01u, 0x243185beu, 0x550c7dc3u,
        0x72be5d74u, 0x80deb1feu, 0x9bdc06a7u, 0xc19bf174u,
        0xe49b69c1u, 0xefbe4786u, 0x0fc19dc6u, 0x240ca1ccu,
        0x2de92c6fu, 0x4a7484aau, 0x5cb0a9dcu, 0x76f988dau,
        0x983e5152u, 0xa831c66du, 0xb00327c8u, 0xbf597fc7u,
        0xc6e00bf3u, 0xd5a79147u, 0x06ca6351u, 0x14292967u,
        0x27b70a85u, 0x2e1b2138u, 0x4d2c6dfcu, 0x53380d13u,
        0x650a7354u, 0x766a0abbu, 0x81c2c92eu, 0x92722c85u,
        0xa2bfe8a1u, 0xa81a664bu, 0xc24b8b70u, 0xc76c51a3u,
        0xd192e819u, 0xd6990624u, 0xf40e3585u, 0x106aa070u,
        0x19a4c116u, 0x1e376c08u, 0x2748774cu, 0x34b0bcb5u,
        0x391c0cb3u, 0x4ed8aa4au, 0x5b9cca4fu, 0x682e6ff3u,
        0x748f82eeu, 0x78a5636fu, 0x84c87814u, 0x8cc70208u,
        0x90befffau, 0xa4506cebu, 0xbef9a3f7u, 0xc67178f2u
    };

    static inline uint32_t rotr(uint32_t x, uint32_t n) { return (x >> n) | (x << (32u - n)); }

    void init() {
        state[0] = 0x6a09e667u; state[1] = 0xbb67ae85u;
        state[2] = 0x3c6ef372u; state[3] = 0xa54ff53au;
        state[4] = 0x510e527fu; state[5] = 0x9b05688cu;
        state[6] = 0x1f83d9abu; state[7] = 0x5be0cd19u;
        bitlen = 0;
        buflen = 0;
    }

    void transform(const uint8_t block[64]) {
        uint32_t w[64];
        for (int i = 0; i < 16; ++i) {
            w[i] = ((uint32_t)block[i * 4] << 24) |
                   ((uint32_t)block[i * 4 + 1] << 16) |
                   ((uint32_t)block[i * 4 + 2] << 8) |
                   ((uint32_t)block[i * 4 + 3]);
        }
        for (int i = 16; i < 64; ++i) {
            uint32_t s0 = rotr(w[i - 15], 7) ^ rotr(w[i - 15], 18) ^ (w[i - 15] >> 3);
            uint32_t s1 = rotr(w[i - 2], 17) ^ rotr(w[i - 2], 19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16] + s0 + w[i - 7] + s1;
        }
        uint32_t a = state[0], b = state[1], c = state[2], d = state[3];
        uint32_t e = state[4], f = state[5], g = state[6], h = state[7];
        for (int i = 0; i < 64; ++i) {
            uint32_t S1 = rotr(e, 6) ^ rotr(e, 11) ^ rotr(e, 25);
            uint32_t ch = (e & f) ^ ((~e) & g);
            uint32_t t1 = h + S1 + ch + K[i] + w[i];
            uint32_t S0 = rotr(a, 2) ^ rotr(a, 13) ^ rotr(a, 22);
            uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
            uint32_t t2 = S0 + maj;
            h = g; g = f; f = e; e = d + t1;
            d = c; c = b; b = a; a = t1 + t2;
        }
        state[0] += a; state[1] += b; state[2] += c; state[3] += d;
        state[4] += e; state[5] += f; state[6] += g; state[7] += h;
    }

    void update(const void* data, size_t len) {
        const uint8_t* p = static_cast<const uint8_t*>(data);
        bitlen += (uint64_t)len * 8ULL;
        if (buflen > 0) {
            size_t take = (len < (64u - buflen)) ? len : (64u - buflen);
            std::memcpy(buf + buflen, p, take);
            buflen += take; p += take; len -= take;
            if (buflen == 64u) { transform(buf); buflen = 0; }
        }
        while (len >= 64u) {
            transform(p);
            p += 64u; len -= 64u;
        }
        if (len > 0) {
            std::memcpy(buf, p, len);
            buflen = len;
        }
    }

    void update_u32(uint32_t v) {
        uint8_t b[4] = { (uint8_t)(v & 0xFFu), (uint8_t)((v >> 8) & 0xFFu),
                         (uint8_t)((v >> 16) & 0xFFu), (uint8_t)((v >> 24) & 0xFFu) };
        update(b, 4);
    }

    void update_u64(uint64_t v) {
        update_u32((uint32_t)(v & 0xFFFFFFFFULL));
        update_u32((uint32_t)(v >> 32));
    }

    std::array<uint8_t, 32> final() {
        buf[buflen++] = 0x80u;
        if (buflen > 56u) {
            while (buflen < 64u) buf[buflen++] = 0;
            transform(buf);
            buflen = 0;
        }
        while (buflen < 56u) buf[buflen++] = 0;
        for (int i = 0; i < 8; ++i) {
            buf[56 + i] = (uint8_t)((bitlen >> (56 - i * 8)) & 0xFFULL);
        }
        transform(buf);
        std::array<uint8_t, 32> out{};
        for (int i = 0; i < 8; ++i) {
            out[i * 4 + 0] = (uint8_t)((state[i] >> 24) & 0xFFu);
            out[i * 4 + 1] = (uint8_t)((state[i] >> 16) & 0xFFu);
            out[i * 4 + 2] = (uint8_t)((state[i] >> 8) & 0xFFu);
            out[i * 4 + 3] = (uint8_t)(state[i] & 0xFFu);
        }
        return out;
    }
};

constexpr uint32_t Sha256::K[64];

inline std::array<uint8_t, 32> sha256_bytes(const void* data, size_t len) {
    Sha256 ctx;
    ctx.init();
    ctx.update(data, len);
    return ctx.final();
}

inline std::string to_hex(const std::array<uint8_t, 32>& h) {
    static const char* kHex = "0123456789abcdef";
    std::string s(64, '0');
    for (size_t i = 0; i < 32; ++i) {
        s[i * 2]     = kHex[(h[i] >> 4) & 0xFu];
        s[i * 2 + 1] = kHex[h[i] & 0xFu];
    }
    return s;
}

// ============================================================================
// Persistent Cache Entry Format + Configuration
// ============================================================================
struct CacheMeta {
    int32_t regs_used    = 0;
    int32_t spill_stores = 0;
    int32_t spill_loads  = 0;
    int32_t smem_bytes   = 0;
    int32_t stack_bytes  = 0;
};

struct CacheFileHeader {
    uint32_t magic;       // 'A','C','U','B' = 0x42554341u
    uint32_t version;     // 1u
    uint64_t cubin_size;
    int32_t  regs_used;
    int32_t  spill_stores;
    int32_t  spill_loads;
    int32_t  smem_bytes;
    int32_t  stack_bytes;
    uint32_t reserved;
};
static_assert(sizeof(CacheFileHeader) == 40, "CacheFileHeader must be 40 bytes");

static constexpr uint32_t CACHE_MAGIC       = 0x42554341u;
static constexpr uint32_t CACHE_VERSION     = 1u;
static constexpr size_t   CACHE_MAX_ENTRIES = 8192u;

inline bool is_cache_enabled() {
    const char* no = std::getenv("GPUVM_NO_CUBIN_CACHE");
    if (no && no[0] != '\0' && std::strcmp(no, "0") != 0 && std::strcmp(no, "false") != 0) {
        return false;
    }
    return true;
}

inline bool is_cold_cache() {
    const char* c = std::getenv("GPUVM_COLD_CACHE");
    if (c && c[0] != '\0' && std::strcmp(c, "0") != 0 && std::strcmp(c, "false") != 0) {
        return true;
    }
    return false;
}

inline std::string get_cache_dir() {
    const char* d = std::getenv("GPUVM_CUBIN_CACHE_DIR");
    if (d && d[0] != '\0') return std::string(d);
    return "/dev/shm/gpuvm_cubin_cache";
}

// Persistent L2 disk cache (survives /dev/shm clears). Disabled when
// GPUVM_CUBIN_CACHE_DIR is explicitly overridden or GPUVM_COLD_CACHE=1 is set.
inline std::string get_l2_cache_dir() {
    const char* d = std::getenv("GPUVM_CUBIN_CACHE_DIR");
    if (d && d[0] != '\0') return std::string();
    if (is_cold_cache()) return std::string();
    return "/var/tmp/gpuvm_cubin_cache";
}

inline bool ensure_dir_exists(const std::string& path) {
    struct stat st{};
    if (::stat(path.c_str(), &st) == 0 && S_ISDIR(st.st_mode)) return true;
    // Recursively create parent directories if needed
    for (size_t pos = 1; pos < path.size(); ++pos) {
        if (path[pos] == '/') {
            std::string sub = path.substr(0, pos);
            ::mkdir(sub.c_str(), 0755);
        }
    }
    if (::mkdir(path.c_str(), 0755) == 0) return true;
    return (errno == EEXIST);
}

inline std::array<uint8_t, 32> make_cubin_key(
    const std::string& ptx,
    int sm_major,
    int sm_minor,
    int ptx_opt_level,
    bool compile_only,
    bool disable_opt_const,
    bool smp_coherent = false)
{
    Sha256 ctx;
    ctx.init();
    static const char kDomain[] = "GPUVM_APEX_CUBIN_CACHE_V2";
    ctx.update(kDomain, sizeof(kDomain) - 1);
    ctx.update_u32((uint32_t)sm_major);
    ctx.update_u32((uint32_t)sm_minor);
    ctx.update_u32((uint32_t)ptx_opt_level);
    ctx.update_u32(compile_only ? 1u : 0u);
    ctx.update_u32(disable_opt_const ? 1u : 0u);
    ctx.update_u32(smp_coherent ? 1u : 0u);
    ctx.update_u64((uint64_t)ptx.size());
    ctx.update(ptx.data(), ptx.size());
    return ctx.final();
}

inline std::string key_to_path(const std::string& dir, const std::array<uint8_t, 32>& key) {
    std::string hex = to_hex(key);
    return dir + "/" + hex + ".cubin";
}

inline bool read_cubin_file(
    const std::string& path,
    std::vector<uint8_t>& cubin_out,
    CacheMeta* meta_out = nullptr)
{
    FILE* fp = std::fopen(path.c_str(), "rb");
    if (!fp) return false;

    CacheFileHeader hdr{};
    bool ok = false;
    if (std::fread(&hdr, 1, sizeof(hdr), fp) == sizeof(hdr) &&
        hdr.magic == CACHE_MAGIC &&
        hdr.version == CACHE_VERSION &&
        hdr.cubin_size > 0 &&
        hdr.cubin_size <= (64ULL * 1024ULL * 1024ULL)) {
        struct stat st{};
        if (::fstat(fileno(fp), &st) == 0 &&
            (uint64_t)st.st_size == sizeof(hdr) + hdr.cubin_size) {
            cubin_out.resize((size_t)hdr.cubin_size);
            if (std::fread(cubin_out.data(), 1, (size_t)hdr.cubin_size, fp) == (size_t)hdr.cubin_size) {
                if (meta_out) {
                    meta_out->regs_used    = hdr.regs_used;
                    meta_out->spill_stores = hdr.spill_stores;
                    meta_out->spill_loads  = hdr.spill_loads;
                    meta_out->smem_bytes   = hdr.smem_bytes;
                    meta_out->stack_bytes  = hdr.stack_bytes;
                }
                ok = true;
            }
        }
    }
    std::fclose(fp);
    if (!ok) cubin_out.clear();
    return ok;
}

inline void write_cubin_file(
    const std::string& dir,
    const std::string& hex,
    const std::vector<uint8_t>& cubin,
    const CacheMeta& meta)
{
    if (dir.empty() || cubin.empty()) return;
    if (!ensure_dir_exists(dir)) return;

    // Periodic lightweight entry-count cap check so cache never bloats /dev/shm or /var/tmp
    static std::atomic<uint64_t> s_writes{0};
    uint64_t wn = s_writes.fetch_add(1, std::memory_order_relaxed);
    if ((wn & 63u) == 0u) {
        DIR* d = ::opendir(dir.c_str());
        if (d) {
            size_t cnt = 0;
            while (::readdir(d) != nullptr) {
                if (++cnt > CACHE_MAX_ENTRIES) break;
            }
            ::closedir(d);
            if (cnt > CACHE_MAX_ENTRIES) return;
        }
    }

    std::string final_path = dir + "/" + hex + ".cubin";

    // Fast path: already cached by another thread/process
    struct stat st{};
    if (::stat(final_path.c_str(), &st) == 0 && (size_t)st.st_size == sizeof(CacheFileHeader) + cubin.size()) {
        return;
    }

    static std::atomic<uint64_t> s_tmp_seq{0};
    uint64_t seq = s_tmp_seq.fetch_add(1, std::memory_order_relaxed);
    std::string tmp_path = dir + "/.tmp." + hex + "." +
                           std::to_string((long long)::getpid()) + "." +
                           std::to_string((unsigned long long)seq);

    FILE* fp = std::fopen(tmp_path.c_str(), "wb");
    if (!fp) return;

    CacheFileHeader hdr{};
    hdr.magic        = CACHE_MAGIC;
    hdr.version      = CACHE_VERSION;
    hdr.cubin_size   = (uint64_t)cubin.size();
    hdr.regs_used    = meta.regs_used;
    hdr.spill_stores = meta.spill_stores;
    hdr.spill_loads  = meta.spill_loads;
    hdr.smem_bytes   = meta.smem_bytes;
    hdr.stack_bytes  = meta.stack_bytes;
    hdr.reserved     = 0u;

    bool ok = (std::fwrite(&hdr, 1, sizeof(hdr), fp) == sizeof(hdr)) &&
              (std::fwrite(cubin.data(), 1, cubin.size(), fp) == cubin.size()) &&
              (std::fflush(fp) == 0);
    if (std::fclose(fp) != 0) ok = false;

    if (ok) {
        if (::rename(tmp_path.c_str(), final_path.c_str()) != 0) {
            ::unlink(tmp_path.c_str());
        }
    } else {
        ::unlink(tmp_path.c_str());
    }
}

// Look up a compiled CUBIN in two-tier persistent cache (L1 /dev/shm -> L2 /var/tmp).
// Promotes L2 hits to L1 automatically. Returns true on verified hit.
inline bool lookup_cubin(
    const std::string& ptx,
    int sm_major,
    int sm_minor,
    int ptx_opt_level,
    bool compile_only,
    bool disable_opt_const,
    std::vector<uint8_t>& cubin_out,
    CacheMeta* meta_out = nullptr,
    bool smp_coherent = false)
{
    if (!is_cache_enabled()) return false;
    auto key = make_cubin_key(ptx, sm_major, sm_minor, ptx_opt_level, compile_only, disable_opt_const, smp_coherent);
    std::string hex = to_hex(key);

    // 1. L1 RAM cache (/dev/shm/gpuvm_cubin_cache or GPUVM_CUBIN_CACHE_DIR)
    std::string l1_dir = get_cache_dir();
    if (read_cubin_file(l1_dir + "/" + hex + ".cubin", cubin_out, meta_out)) {
        return true;
    }

    // 2. L2 persistent disk cache (/var/tmp/gpuvm_cubin_cache) unless overridden or GPUVM_COLD_CACHE=1
    std::string l2_dir = get_l2_cache_dir();
    if (!l2_dir.empty()) {
        CacheMeta tmp_meta{};
        if (read_cubin_file(l2_dir + "/" + hex + ".cubin", cubin_out, &tmp_meta)) {
            if (meta_out) *meta_out = tmp_meta;
            write_cubin_file(l1_dir, hex, cubin_out, tmp_meta); // promote to L1
            return true;
        }
    }
    return false;
}

// Atomically store a compiled CUBIN into L1 (and L2 when enabled) persistent cache.
inline void store_cubin(
    const std::string& ptx,
    int sm_major,
    int sm_minor,
    int ptx_opt_level,
    bool compile_only,
    bool disable_opt_const,
    const std::vector<uint8_t>& cubin,
    const CacheMeta& meta = CacheMeta{},
    bool smp_coherent = false)
{
    if (!is_cache_enabled() || cubin.empty()) return;
    auto key = make_cubin_key(ptx, sm_major, sm_minor, ptx_opt_level, compile_only, disable_opt_const, smp_coherent);
    std::string hex = to_hex(key);

    write_cubin_file(get_cache_dir(), hex, cubin, meta);
    std::string l2_dir = get_l2_cache_dir();
    if (!l2_dir.empty()) {
        write_cubin_file(l2_dir, hex, cubin, meta);
    }
}

} // namespace cache
} // namespace apex
