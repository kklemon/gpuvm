#include "nvenc_streamer.hpp"

#include <cuda.h>
#include <cuda_runtime.h>

extern "C" {
#include <libavcodec/avcodec.h>
#include <libavformat/avformat.h>
#include <libavutil/opt.h>
#include <libavutil/imgutils.h>
#include <libavutil/hwcontext.h>
#include <libavutil/hwcontext_cuda.h>
}

#include <cstdio>
#include <cstring>
#include <chrono>
#include <algorithm>

namespace gpuvm {

// ============================================================================
// Zero-Copy GPU Kernel #1: X8R8G8B8 (VRAM SimpleDRM) -> BT.709 NV12 + Diff Check
// Used by Tier-1 Zero-Copy Hardware h264_nvenc (zero PCIe raw pixel transfer!)
// ============================================================================
__global__ void kernel_xrgb_to_nv12_diff(
    const uint32_t* __restrict__ src_fb,
    uint32_t*       __restrict__ prev_fb,
    uint8_t*        __restrict__ dst_y,
    uint8_t*        __restrict__ dst_uv,
    uint32_t*       __restrict__ d_changed,
    uint32_t src_w, uint32_t src_h,
    uint32_t enc_w, uint32_t enc_h,
    uint32_t y_stride, uint32_t uv_stride)
{
    uint32_t bx = blockIdx.x * blockDim.x + threadIdx.x;
    uint32_t by = blockIdx.y * blockDim.y + threadIdx.y;
    uint32_t x = bx * 2u;
    uint32_t y = by * 2u;
    if (x + 1u >= enc_w || y + 1u >= enc_h) return;

    auto load_px = [&](uint32_t px, uint32_t py, bool& diff) -> uint32_t {
        if (px >= src_w || py >= src_h) return 0u;
        uint32_t idx = py * src_w + px;
        uint32_t v = src_fb[idx];
        if (prev_fb[idx] != v) {
            prev_fb[idx] = v;
            diff = true;
        }
        return v;
    };

    bool local_diff = false;
    uint32_t p00 = load_px(x,      y,      local_diff);
    uint32_t p10 = load_px(x + 1u, y,      local_diff);
    uint32_t p01 = load_px(x,      y + 1u, local_diff);
    uint32_t p11 = load_px(x + 1u, y + 1u, local_diff);
    if (local_diff) *d_changed = 1u;

    auto rgb_to_y = [](uint32_t p) -> uint8_t {
        int r = (int)((p >> 16) & 0xFFu);
        int g = (int)((p >>  8) & 0xFFu);
        int b = (int)( p        & 0xFFu);
        int yy = ((47 * r + 157 * g + 16 * b + 128) >> 8) + 16;
        return (uint8_t)(yy < 16 ? 16 : (yy > 235 ? 235 : yy));
    };

    dst_y[y * y_stride + x]            = rgb_to_y(p00);
    dst_y[y * y_stride + x + 1u]       = rgb_to_y(p10);
    dst_y[(y + 1u) * y_stride + x]     = rgb_to_y(p01);
    dst_y[(y + 1u) * y_stride + x + 1u] = rgb_to_y(p11);

    int r_avg = (((int)((p00 >> 16) & 0xFFu)) + ((int)((p10 >> 16) & 0xFFu)) +
                 ((int)((p01 >> 16) & 0xFFu)) + ((int)((p11 >> 16) & 0xFFu)) + 2) >> 2;
    int g_avg = (((int)((p00 >>  8) & 0xFFu)) + ((int)((p10 >>  8) & 0xFFu)) +
                 ((int)((p01 >>  8) & 0xFFu)) + ((int)((p11 >>  8) & 0xFFu)) + 2) >> 2;
    int b_avg = (((int)( p00        & 0xFFu)) + ((int)( p10        & 0xFFu)) +
                 ((int)( p01        & 0xFFu)) + ((int)( p11        & 0xFFu)) + 2) >> 2;

    int u = ((-26 * r_avg - 87 * g_avg + 112 * b_avg + 128) >> 8) + 128;
    int v = ((112 * r_avg - 102 * g_avg - 10 * b_avg + 128) >> 8) + 128;
    u = u < 16 ? 16 : (u > 240 ? 240 : u);
    v = v < 16 ? 16 : (v > 240 ? 240 : v);

    uint32_t uv_off = by * uv_stride + bx * 2u;
    dst_uv[uv_off + 0u] = (uint8_t)u;
    dst_uv[uv_off + 1u] = (uint8_t)v;
}

// ============================================================================
// GPU Kernel #2: X8R8G8B8 -> Contiguous BT.709 YUV420P + Diff Check
// Used by Tier-2 Host libx264 fallback (e.g., containers without video cap):
//   - Still skips unchanged frames 100% inside VRAM (0 PCIe bytes when idle)
//   - Halves PCIe traffic (1.5 B/px YUV420P vs 4 B/px XRGB) + offloads CSC to GPU
// ============================================================================
__global__ void kernel_xrgb_to_yuv420p_diff(
    const uint32_t* __restrict__ src_fb,
    uint32_t*       __restrict__ prev_fb,
    uint8_t*        __restrict__ dst_y,
    uint8_t*        __restrict__ dst_u,
    uint8_t*        __restrict__ dst_v,
    uint32_t*       __restrict__ d_changed,
    uint32_t src_w, uint32_t src_h,
    uint32_t enc_w, uint32_t enc_h)
{
    uint32_t bx = blockIdx.x * blockDim.x + threadIdx.x;
    uint32_t by = blockIdx.y * blockDim.y + threadIdx.y;
    uint32_t x = bx * 2u;
    uint32_t y = by * 2u;
    if (x + 1u >= enc_w || y + 1u >= enc_h) return;

    auto load_px = [&](uint32_t px, uint32_t py, bool& diff) -> uint32_t {
        if (px >= src_w || py >= src_h) return 0u;
        uint32_t idx = py * src_w + px;
        uint32_t v = src_fb[idx];
        if (prev_fb[idx] != v) {
            prev_fb[idx] = v;
            diff = true;
        }
        return v;
    };

    bool local_diff = false;
    uint32_t p00 = load_px(x,      y,      local_diff);
    uint32_t p10 = load_px(x + 1u, y,      local_diff);
    uint32_t p01 = load_px(x,      y + 1u, local_diff);
    uint32_t p11 = load_px(x + 1u, y + 1u, local_diff);
    if (local_diff) *d_changed = 1u;

    auto rgb_to_y = [](uint32_t p) -> uint8_t {
        int r = (int)((p >> 16) & 0xFFu);
        int g = (int)((p >>  8) & 0xFFu);
        int b = (int)( p        & 0xFFu);
        int yy = ((47 * r + 157 * g + 16 * b + 128) >> 8) + 16;
        return (uint8_t)(yy < 16 ? 16 : (yy > 235 ? 235 : yy));
    };

    dst_y[y * enc_w + x]             = rgb_to_y(p00);
    dst_y[y * enc_w + x + 1u]        = rgb_to_y(p10);
    dst_y[(y + 1u) * enc_w + x]      = rgb_to_y(p01);
    dst_y[(y + 1u) * enc_w + x + 1u] = rgb_to_y(p11);

    int r_avg = (((int)((p00 >> 16) & 0xFFu)) + ((int)((p10 >> 16) & 0xFFu)) +
                 ((int)((p01 >> 16) & 0xFFu)) + ((int)((p11 >> 16) & 0xFFu)) + 2) >> 2;
    int g_avg = (((int)((p00 >>  8) & 0xFFu)) + ((int)((p10 >>  8) & 0xFFu)) +
                 ((int)((p01 >>  8) & 0xFFu)) + ((int)((p11 >>  8) & 0xFFu)) + 2) >> 2;
    int b_avg = (((int)( p00        & 0xFFu)) + ((int)( p10        & 0xFFu)) +
                 ((int)( p01        & 0xFFu)) + ((int)( p11        & 0xFFu)) + 2) >> 2;

    int u = ((-26 * r_avg - 87 * g_avg + 112 * b_avg + 128) >> 8) + 128;
    int v = ((112 * r_avg - 102 * g_avg - 10 * b_avg + 128) >> 8) + 128;
    u = u < 16 ? 16 : (u > 240 ? 240 : u);
    v = v < 16 ? 16 : (v > 240 ? 240 : v);

    uint32_t c_idx = by * (enc_w >> 1) + bx;
    dst_u[c_idx] = (uint8_t)u;
    dst_v[c_idx] = (uint8_t)v;
}

// ============================================================================
// H.264 Annex-B -> AVCC & avcC Box Builder (Required for Safari WebCodecs!)
// ============================================================================
struct NalUnit {
    const uint8_t* data;
    size_t         size;
    uint8_t        type;
};

static std::vector<NalUnit> parse_annexb_nals(const uint8_t* buf, size_t len) {
    std::vector<NalUnit> nals;
    auto find_start = [&](size_t pos, size_t& sc_len) -> size_t {
        while (pos + 3 <= len) {
            if (buf[pos] == 0 && buf[pos + 1] == 0) {
                if (buf[pos + 2] == 1) { sc_len = 3; return pos; }
                if (pos + 4 <= len && buf[pos + 2] == 0 && buf[pos + 3] == 1) { sc_len = 4; return pos; }
            }
            pos++;
        }
        sc_len = 0;
        return len;
    };

    size_t sc_len = 0;
    size_t i = find_start(0, sc_len);
    while (i < len) {
        size_t nal_start = i + sc_len;
        size_t next_sc_len = 0;
        size_t next = find_start(nal_start, next_sc_len);
        size_t nal_end = next;
        while (nal_end > nal_start && buf[nal_end - 1] == 0) nal_end--;
        if (nal_end > nal_start) {
            nals.push_back({buf + nal_start, nal_end - nal_start, (uint8_t)(buf[nal_start] & 0x1Fu)});
        }
        i = next;
        sc_len = next_sc_len;
    }
    return nals;
}

static bool build_avcc_box(const std::vector<uint8_t>& sps,
                           const std::vector<uint8_t>& pps,
                           std::vector<uint8_t>& out_avcc,
                           std::string& out_codec_str) {
    if (sps.size() < 4 || pps.empty()) return false;
    out_avcc.clear();
    out_avcc.reserve(11 + sps.size() + pps.size());
    out_avcc.push_back(0x01);
    out_avcc.push_back(sps[1]);
    out_avcc.push_back(sps[2]);
    out_avcc.push_back(sps[3]);
    out_avcc.push_back(0xFF);
    out_avcc.push_back(0xE1);
    out_avcc.push_back((uint8_t)((sps.size() >> 8) & 0xFF));
    out_avcc.push_back((uint8_t)(sps.size() & 0xFF));
    out_avcc.insert(out_avcc.end(), sps.begin(), sps.end());
    out_avcc.push_back(0x01);
    out_avcc.push_back((uint8_t)((pps.size() >> 8) & 0xFF));
    out_avcc.push_back((uint8_t)(pps.size() & 0xFF));
    out_avcc.insert(out_avcc.end(), pps.begin(), pps.end());

    char cbuf[32];
    std::snprintf(cbuf, sizeof(cbuf), "avc1.%02x%02x%02x", sps[1], sps[2], sps[3]);
    out_codec_str = cbuf;
    return true;
}

// ============================================================================
// NvencStreamer Implementation (Tier-1 Zero-Copy NVENC + Tier-2 CUDA-CSC libx264)
// ============================================================================
struct NvencStreamer::Impl {
    uint32_t*    d_fb      = nullptr;
    uint32_t*    d_prev_fb = nullptr;
    uint32_t*    d_changed = nullptr;
    uint32_t*    h_changed = nullptr;
    // Tier-2 CUDA YUV420P staging (device + pinned host, allocated only if hw_nvenc unavailable)
    uint8_t*     d_yuv420  = nullptr;
    uint8_t*     h_yuv420  = nullptr;
    size_t       yuv_bytes = 0;

    cudaStream_t stream    = nullptr;

    uint32_t    src_w   = 0, src_h = 0;
    uint32_t    enc_w   = 0, enc_h = 0;
    uint32_t    fps     = 30;
    uint32_t    kbps    = 4000;
    bool        ready   = false;
    bool        hw_mode = false;
    std::string enc_name;

    AVBufferRef*    hw_device_ctx = nullptr;
    AVBufferRef*    hw_frames_ctx = nullptr;
    AVCodecContext* codec_ctx     = nullptr;
    AVFrame*        frame         = nullptr;
    AVPacket*       pkt           = nullptr;

    std::vector<uint8_t> sps_nal;
    std::vector<uint8_t> pps_nal;
    std::vector<uint8_t> avcc_config;
    std::string          codec_string = "avc1.42e01f";

    // Live fMP4 (MSE) in-memory muxer
    AVFormatContext*     fmp4_ctx   = nullptr;
    AVStream*            fmp4_st    = nullptr;
    AVIOContext*         fmp4_avio  = nullptr;
    std::vector<uint8_t> fmp4_accum;
    std::vector<uint8_t> fmp4_init_seg;
    bool                 fmp4_inited = false;

    uint64_t frame_seq = 0;
    int64_t  next_pts  = 0;
    std::chrono::steady_clock::time_point t0;

    static int fmp4_write_cb(void* opaque, uint8_t* buf, int buf_size) {
        auto* self = static_cast<Impl*>(opaque);
        if (buf_size > 0) self->fmp4_accum.insert(self->fmp4_accum.end(), buf, buf + buf_size);
        return buf_size;
    }

    bool init_fmp4_muxer() {
        if (fmp4_inited) return true;
        if (avcc_config.empty()) return false;

        if (avformat_alloc_output_context2(&fmp4_ctx, nullptr, "mp4", nullptr) < 0 || !fmp4_ctx) {
            return false;
        }
        uint8_t* iobuf = (uint8_t*)av_malloc(65536);
        fmp4_avio = avio_alloc_context(iobuf, 65536, 1, this, nullptr, fmp4_write_cb, nullptr);
        if (!fmp4_avio) { av_free(iobuf); return false; }
        fmp4_ctx->pb = fmp4_avio;
        fmp4_ctx->flags |= AVFMT_FLAG_CUSTOM_IO | AVFMT_FLAG_FLUSH_PACKETS;

        fmp4_st = avformat_new_stream(fmp4_ctx, nullptr);
        if (!fmp4_st) return false;
        fmp4_st->id = 0;
        fmp4_st->time_base = AVRational{1, 90000};
        fmp4_st->codecpar->codec_type = AVMEDIA_TYPE_VIDEO;
        fmp4_st->codecpar->codec_id   = AV_CODEC_ID_H264;
        fmp4_st->codecpar->width      = (int)enc_w;
        fmp4_st->codecpar->height     = (int)enc_h;
        fmp4_st->codecpar->format     = AV_PIX_FMT_YUV420P;
        fmp4_st->codecpar->extradata  = (uint8_t*)av_mallocz(avcc_config.size() + AV_INPUT_BUFFER_PADDING_SIZE);
        fmp4_st->codecpar->extradata_size = (int)avcc_config.size();
        std::memcpy(fmp4_st->codecpar->extradata, avcc_config.data(), avcc_config.size());

        AVDictionary* opts = nullptr;
        av_dict_set(&opts, "movflags", "frag_every_frame+empty_moov+default_base_moof+omit_tfhd_offset", 0);
        fmp4_accum.clear();
        int ret = avformat_write_header(fmp4_ctx, &opts);
        av_dict_free(&opts);
        if (ret < 0) return false;
        avio_flush(fmp4_avio);
        fmp4_init_seg = fmp4_accum;
        fmp4_accum.clear();
        fmp4_inited = true;
        return true;
    }

    void mux_fmp4_packet(const std::vector<uint8_t>& avcc_au, bool is_key,
                         int64_t pts_90k, int64_t dur_90k, std::vector<uint8_t>& out_seg) {
        out_seg.clear();
        if (!fmp4_inited && !init_fmp4_muxer()) return;
        if (avcc_au.empty()) return;

        AVPacket* mp = av_packet_alloc();
        if (!mp) return;
        mp->data         = const_cast<uint8_t*>(avcc_au.data());
        mp->size         = (int)avcc_au.size();
        mp->stream_index = fmp4_st->index;
        mp->pts          = pts_90k;
        mp->dts          = pts_90k;
        mp->duration     = dur_90k;
        mp->flags        = is_key ? AV_PKT_FLAG_KEY : 0;

        fmp4_accum.clear();
        int ret = av_write_frame(fmp4_ctx, mp);
        if (ret >= 0) {
            av_write_frame(fmp4_ctx, nullptr);
            avio_flush(fmp4_avio);
            out_seg = std::move(fmp4_accum);
            fmp4_accum.clear();
        }
        mp->data = nullptr;
        mp->size = 0;
        av_packet_free(&mp);
    }

    bool try_init_hw_nvenc() {
        const AVCodec* codec = avcodec_find_encoder_by_name("h264_nvenc");
        if (!codec) return false;

        CUcontext cur_cu_ctx = nullptr;
        int ret = -1;
        if (cuCtxGetCurrent(&cur_cu_ctx) == CUDA_SUCCESS && cur_cu_ctx != nullptr) {
            hw_device_ctx = av_hwdevice_ctx_alloc(AV_HWDEVICE_TYPE_CUDA);
            if (hw_device_ctx) {
                auto* dev_ctx = reinterpret_cast<AVHWDeviceContext*>(hw_device_ctx->data);
                auto* cuda_hw = reinterpret_cast<AVCUDADeviceContext*>(dev_ctx->hwctx);
                cuda_hw->cuda_ctx = cur_cu_ctx;
                cuda_hw->stream   = stream;
                ret = av_hwdevice_ctx_init(hw_device_ctx);
                if (ret < 0) av_buffer_unref(&hw_device_ctx);
            }
        }
        if (ret < 0) {
            ret = av_hwdevice_ctx_create(&hw_device_ctx, AV_HWDEVICE_TYPE_CUDA, "0", nullptr, 0);
        }
        if (ret < 0) return false;

        hw_frames_ctx = av_hwframe_ctx_alloc(hw_device_ctx);
        if (!hw_frames_ctx) { av_buffer_unref(&hw_device_ctx); return false; }
        auto* frames = reinterpret_cast<AVHWFramesContext*>(hw_frames_ctx->data);
        frames->format            = AV_PIX_FMT_CUDA;
        frames->sw_format         = AV_PIX_FMT_NV12;
        frames->width             = (int)enc_w;
        frames->height            = (int)enc_h;
        frames->initial_pool_size = 4;
        if (av_hwframe_ctx_init(hw_frames_ctx) < 0) {
            av_buffer_unref(&hw_frames_ctx);
            av_buffer_unref(&hw_device_ctx);
            return false;
        }

        codec_ctx = avcodec_alloc_context3(codec);
        if (!codec_ctx) {
            av_buffer_unref(&hw_frames_ctx);
            av_buffer_unref(&hw_device_ctx);
            return false;
        }
        AVCodecContext* c = codec_ctx;
        c->width           = (int)enc_w;
        c->height          = (int)enc_h;
        c->time_base       = AVRational{1, (int)fps};
        c->framerate       = AVRational{(int)fps, 1};
        c->gop_size        = (int)(fps * 2);
        c->max_b_frames    = 0;
        c->pix_fmt         = AV_PIX_FMT_CUDA;
        c->hw_frames_ctx   = av_buffer_ref(hw_frames_ctx);
        c->bit_rate        = (int64_t)kbps * 1000LL;
        c->rc_max_rate     = (int64_t)kbps * 1500LL;
        c->rc_buffer_size  = (int64_t)kbps * 500LL;
        c->color_primaries = AVCOL_PRI_BT709;
        c->color_trc       = AVCOL_TRC_BT709;
        c->colorspace      = AVCOL_SPC_BT709;
        c->color_range     = AVCOL_RANGE_MPEG;

        AVDictionary* opts = nullptr;
        av_dict_set(&opts, "preset",       "p2",       0);
        av_dict_set(&opts, "tune",         "ull",      0);
        av_dict_set(&opts, "zerolatency",  "1",        0);
        av_dict_set(&opts, "delay",        "0",        0);
        av_dict_set(&opts, "profile",      "baseline", 0);
        av_dict_set(&opts, "rc",           "vbr",      0);
        av_dict_set(&opts, "forced-idr",   "1",        0);
        av_dict_set(&opts, "rc-lookahead", "0",        0);

        ret = avcodec_open2(c, codec, &opts);
        av_dict_free(&opts);
        if (ret < 0) {
            avcodec_free_context(&codec_ctx);
            av_buffer_unref(&hw_frames_ctx);
            av_buffer_unref(&hw_device_ctx);
            return false;
        }

        frame = av_frame_alloc();
        frame->format = AV_PIX_FMT_CUDA;
        frame->width  = (int)enc_w;
        frame->height = (int)enc_h;
        if (av_hwframe_get_buffer(hw_frames_ctx, frame, 0) < 0) {
            av_frame_free(&frame);
            avcodec_free_context(&codec_ctx);
            av_buffer_unref(&hw_frames_ctx);
            av_buffer_unref(&hw_device_ctx);
            return false;
        }

        hw_mode  = true;
        enc_name = "h264_nvenc (Zero-Copy VRAM)";
        return true;
    }

    bool try_init_cuda_csc_x264() {
        const AVCodec* codec = avcodec_find_encoder_by_name("libx264");
        if (!codec) codec = avcodec_find_encoder(AV_CODEC_ID_H264);
        if (!codec) return false;

        yuv_bytes = (size_t)enc_w * enc_h * 3u / 2u;
        if (cudaMalloc(&d_yuv420, yuv_bytes) != cudaSuccess ||
            cudaHostAlloc(&h_yuv420, yuv_bytes, cudaHostAllocDefault) != cudaSuccess) {
            return false;
        }

        codec_ctx = avcodec_alloc_context3(codec);
        if (!codec_ctx) return false;
        AVCodecContext* c = codec_ctx;
        c->width           = (int)enc_w;
        c->height          = (int)enc_h;
        c->time_base       = AVRational{1, (int)fps};
        c->framerate       = AVRational{(int)fps, 1};
        c->gop_size        = (int)(fps * 2);
        c->max_b_frames    = 0;
        c->pix_fmt         = AV_PIX_FMT_YUV420P;
        c->thread_count    = 4;
        c->bit_rate        = (int64_t)kbps * 1000LL;
        c->rc_max_rate     = (int64_t)kbps * 1500LL;
        c->rc_buffer_size  = (int64_t)kbps * 500LL;
        c->color_primaries = AVCOL_PRI_BT709;
        c->color_trc       = AVCOL_TRC_BT709;
        c->colorspace      = AVCOL_SPC_BT709;
        c->color_range     = AVCOL_RANGE_MPEG;

        AVDictionary* opts = nullptr;
        av_dict_set(&opts, "preset",        "ultrafast", 0);
        av_dict_set(&opts, "tune",          "zerolatency", 0);
        av_dict_set(&opts, "profile",       "baseline", 0);
        av_dict_set(&opts, "x264-params",   "repeat-headers=1:annexb=1:sliced-threads=1:scenecut=0", 0);

        int ret = avcodec_open2(c, codec, &opts);
        av_dict_free(&opts);
        if (ret < 0) {
            avcodec_free_context(&codec_ctx);
            return false;
        }

        frame = av_frame_alloc();
        frame->format      = AV_PIX_FMT_YUV420P;
        frame->width       = (int)enc_w;
        frame->height      = (int)enc_h;
        size_t y_sz        = (size_t)enc_w * enc_h;
        size_t c_sz        = y_sz / 4u;
        frame->data[0]     = h_yuv420;
        frame->data[1]     = h_yuv420 + y_sz;
        frame->data[2]     = h_yuv420 + y_sz + c_sz;
        frame->linesize[0] = (int)enc_w;
        frame->linesize[1] = (int)(enc_w >> 1);
        frame->linesize[2] = (int)(enc_w >> 1);

        hw_mode  = false;
        enc_name = "libx264 (CUDA-CSC Host Bridge)";
        return true;
    }

    void cleanup() {
        ready = false;
        if (fmp4_ctx) {
            if (fmp4_avio) {
                av_freep(&fmp4_avio->buffer);
                avio_context_free(&fmp4_avio);
            }
            avformat_free_context(fmp4_ctx);
            fmp4_ctx = nullptr;
            fmp4_st  = nullptr;
        }
        fmp4_inited = false;
        if (pkt)           { av_packet_free(&pkt); }
        if (frame)         { av_frame_free(&frame); }
        if (codec_ctx)     { avcodec_free_context(&codec_ctx); }
        if (hw_frames_ctx) { av_buffer_unref(&hw_frames_ctx); }
        if (hw_device_ctx) { av_buffer_unref(&hw_device_ctx); }
        if (d_yuv420)      { cudaFree(d_yuv420); d_yuv420 = nullptr; }
        if (h_yuv420)      { cudaFreeHost(h_yuv420); h_yuv420 = nullptr; }
        if (d_prev_fb)     { cudaFree(d_prev_fb); d_prev_fb = nullptr; }
        if (d_changed)     { cudaFree(d_changed); d_changed = nullptr; }
        if (h_changed)     { cudaFreeHost(h_changed); h_changed = nullptr; }
        if (stream)        { cudaStreamDestroy(stream); stream = nullptr; }
    }
};

NvencStreamer::NvencStreamer() : impl_(std::make_unique<Impl>()) {}
NvencStreamer::~NvencStreamer() { shutdown(); }

bool NvencStreamer::init(uint32_t* d_fb, uint32_t width, uint32_t height,
                         uint32_t fps, uint32_t bitrate_kbps) {
    shutdown();
    if (!d_fb || width < 16 || height < 16) return false;

    cudaSetDevice(0);
    cudaFree(0);

    impl_->d_fb  = d_fb;
    impl_->src_w = width;
    impl_->src_h = height;
    impl_->enc_w = width  & ~1u;
    impl_->enc_h = height & ~1u;
    impl_->fps   = std::max<uint32_t>(5u, std::min<uint32_t>(60u, fps));
    impl_->kbps  = std::max<uint32_t>(500u, std::min<uint32_t>(25000u, bitrate_kbps));
    impl_->t0    = std::chrono::steady_clock::now();

    if (cudaStreamCreateWithFlags(&impl_->stream, cudaStreamNonBlocking) != cudaSuccess) {
        return false;
    }

    size_t fb_bytes = (size_t)width * height * 4u;
    if (cudaMalloc(&impl_->d_prev_fb, fb_bytes) != cudaSuccess ||
        cudaMalloc(&impl_->d_changed, 4) != cudaSuccess ||
        cudaHostAlloc(&impl_->h_changed, 4, cudaHostAllocDefault) != cudaSuccess) {
        impl_->cleanup();
        return false;
    }
    cudaMemsetAsync(impl_->d_prev_fb, 0xAA, fb_bytes, impl_->stream);
    cudaStreamSynchronize(impl_->stream);

    // Silence noisy FFmpeg probe logs during Tier-1 NVENC auto-detection
    int old_log = av_log_get_level();
    av_log_set_level(AV_LOG_ERROR);
    bool ok = impl_->try_init_hw_nvenc();
    if (!ok) {
        fprintf(stderr, "[Video] Hardware NVENC unavailable in this container (check NVIDIA_DRIVER_CAPABILITIES=all); engaging Tier-2 CUDA-CSC + host libx264 zerolatency bridge\n");
        ok = impl_->try_init_cuda_csc_x264();
    }
    av_log_set_level(old_log);

    if (!ok) {
        impl_->cleanup();
        return false;
    }

    impl_->pkt = av_packet_alloc();
    if (!impl_->pkt) {
        impl_->cleanup();
        return false;
    }

    impl_->ready = true;
    fprintf(stderr, "[Video] H.264 stream active: %s (%ux%u @ %u fps, %u kbps, profile=baseline, zerolatency)\n",
            impl_->enc_name.c_str(), impl_->enc_w, impl_->enc_h, impl_->fps, impl_->kbps);
    return true;
}

void NvencStreamer::shutdown() {
    if (impl_) impl_->cleanup();
}

bool NvencStreamer::is_ready() const { return impl_ && impl_->ready; }
bool NvencStreamer::is_hw_nvenc() const { return impl_ && impl_->hw_mode; }
std::string NvencStreamer::encoder_name() const { return impl_ ? impl_->enc_name : ""; }
uint32_t NvencStreamer::encoded_width() const { return impl_ ? impl_->enc_w : 0; }
uint32_t NvencStreamer::encoded_height() const { return impl_ ? impl_->enc_h : 0; }
uint32_t NvencStreamer::target_fps() const { return impl_ ? impl_->fps : 30; }
uint32_t NvencStreamer::bitrate_kbps() const { return impl_ ? impl_->kbps : 4000; }

bool NvencStreamer::capture_and_encode(bool force_encode, bool force_idr, EncodedFrame& out) {
    if (!impl_ || !impl_->ready) return false;

    cudaMemsetAsync(impl_->d_changed, 0, 4, impl_->stream);
    dim3 block(16, 16);
    dim3 grid(((impl_->enc_w / 2u) + block.x - 1u) / block.x,
              ((impl_->enc_h / 2u) + block.y - 1u) / block.y);

    if (impl_->hw_mode) {
        // Tier 1: Zero-copy VRAM XRGB8888 -> NV12 + GPU diff (zero PCIe pixel copies!)
        kernel_xrgb_to_nv12_diff<<<grid, block, 0, impl_->stream>>>(
            impl_->d_fb, impl_->d_prev_fb,
            impl_->frame->data[0], impl_->frame->data[1],
            impl_->d_changed,
            impl_->src_w, impl_->src_h,
            impl_->enc_w, impl_->enc_h,
            (uint32_t)impl_->frame->linesize[0],
            (uint32_t)impl_->frame->linesize[1]);
        cudaMemcpyAsync(impl_->h_changed, impl_->d_changed, 4, cudaMemcpyDeviceToHost, impl_->stream);
        cudaStreamSynchronize(impl_->stream);
        if (*impl_->h_changed == 0u && !force_encode && !force_idr && impl_->frame_seq > 0) {
            return false;
        }
    } else {
        // Tier 2: GPU CUDA XRGB8888 -> YUV420P + GPU diff -> transfer ONLY if dirty or forced!
        size_t y_sz = (size_t)impl_->enc_w * impl_->enc_h;
        size_t c_sz = y_sz / 4u;
        kernel_xrgb_to_yuv420p_diff<<<grid, block, 0, impl_->stream>>>(
            impl_->d_fb, impl_->d_prev_fb,
            impl_->d_yuv420,
            impl_->d_yuv420 + y_sz,
            impl_->d_yuv420 + y_sz + c_sz,
            impl_->d_changed,
            impl_->src_w, impl_->src_h,
            impl_->enc_w, impl_->enc_h);
        cudaMemcpyAsync(impl_->h_changed, impl_->d_changed, 4, cudaMemcpyDeviceToHost, impl_->stream);
        cudaStreamSynchronize(impl_->stream);
        if (*impl_->h_changed == 0u && !force_encode && !force_idr && impl_->frame_seq > 0) {
            return false;
        }
        cudaMemcpyAsync(impl_->h_yuv420, impl_->d_yuv420, impl_->yuv_bytes,
                        cudaMemcpyDeviceToHost, impl_->stream);
        cudaStreamSynchronize(impl_->stream);
    }

    // Submit frame to H.264 encoder (NVENC hardware or host libx264)
    bool want_idr = force_idr || (impl_->frame_seq == 0);
    impl_->frame->pts       = impl_->next_pts++;
    impl_->frame->pict_type = want_idr ? AV_PICTURE_TYPE_I : AV_PICTURE_TYPE_NONE;

    int ret = avcodec_send_frame(impl_->codec_ctx, impl_->frame);
    if (ret < 0) return false;
    ret = avcodec_receive_packet(impl_->codec_ctx, impl_->pkt);
    if (ret < 0) return false;

    const uint8_t* pdata  = impl_->pkt->data;
    size_t         plen   = (size_t)impl_->pkt->size;
    bool           is_key = (impl_->pkt->flags & AV_PKT_FLAG_KEY) != 0;

    auto nals = parse_annexb_nals(pdata, plen);
    bool param_updated = false;
    std::vector<uint8_t> avcc_au;
    avcc_au.reserve(plen + 32);

    for (const auto& n : nals) {
        if (n.type == 7) { impl_->sps_nal.assign(n.data, n.data + n.size); param_updated = true; continue; }
        if (n.type == 8) { impl_->pps_nal.assign(n.data, n.data + n.size); param_updated = true; continue; }
        if (n.type == 9) continue;
        if (n.type == 5) is_key = true;
        uint32_t sz = (uint32_t)n.size;
        avcc_au.push_back((uint8_t)((sz >> 24) & 0xFF));
        avcc_au.push_back((uint8_t)((sz >> 16) & 0xFF));
        avcc_au.push_back((uint8_t)((sz >>  8) & 0xFF));
        avcc_au.push_back((uint8_t)( sz        & 0xFF));
        avcc_au.insert(avcc_au.end(), n.data, n.data + n.size);
    }

    if (param_updated || impl_->avcc_config.empty()) {
        build_avcc_box(impl_->sps_nal, impl_->pps_nal, impl_->avcc_config, impl_->codec_string);
    }

    auto now = std::chrono::steady_clock::now();
    uint64_t pts_us  = (uint64_t)std::chrono::duration_cast<std::chrono::microseconds>(now - impl_->t0).count();
    int64_t  dur_90k = 90000 / (int64_t)impl_->fps;
    int64_t  pts_90k = (int64_t)(impl_->frame_seq) * dur_90k;

    std::vector<uint8_t> fmp4_seg;
    impl_->mux_fmp4_packet(avcc_au, is_key, pts_90k, dur_90k, fmp4_seg);

    out.seq          = ++impl_->frame_seq;
    out.pts_us       = pts_us;
    out.width        = impl_->enc_w;
    out.height       = impl_->enc_h;
    out.is_keyframe  = is_key;
    out.codec_string = impl_->codec_string;
    out.avcc_config  = impl_->avcc_config;
    out.avcc_data    = std::move(avcc_au);
    out.annexb_data.assign(pdata, pdata + plen);
    out.fmp4_init    = impl_->fmp4_init_seg;
    out.fmp4_segment = std::move(fmp4_seg);

    av_packet_unref(impl_->pkt);
    return true;
}

} // namespace gpuvm
