#pragma once

#include <cstdint>
#include <vector>
#include <string>
#include <memory>

namespace gpuvm {

// Output of a single zero-copy NVENC H.264 encode cycle
struct EncodedFrame {
    uint64_t seq         = 0;
    uint64_t pts_us      = 0;
    uint32_t width       = 0;
    uint32_t height      = 0;
    bool     is_keyframe = false;

    // Codec string extracted from SPS, e.g. "avc1.42e01f"
    std::string          codec_string;
    // ISO 14496-15 avcC configuration box (for WebCodecs VideoDecoder on Safari & Chrome)
    std::vector<uint8_t> avcc_config;
    // 4-byte length-prefixed AVCC H.264 access unit (VCL + SEI NALUs)
    std::vector<uint8_t> avcc_data;
    // Raw Annex-B H.264 access unit (with inline SPS/PPS on keyframes)
    std::vector<uint8_t> annexb_data;
    // Fragmented MP4 (fMP4) init segment (ftyp+moov) & media segment (moof+mdat) for MSE <video>
    std::vector<uint8_t> fmp4_init;
    std::vector<uint8_t> fmp4_segment;
};

// ============================================================================
// Zero-Copy RTX 3090 VRAM -> NVENC Hardware H.264 Streamer
//   - Keeps 100% of raw pixels inside GPU VRAM (zero PCIe framebuffer copies!)
//   - Runs a tiny CUDA XRGB8888 -> BT.709 NV12 + GPU diff kernel on fb_stream
//   - Feeds the NV12 GPU surface directly to NVIDIA NVENC (AV_HWDEVICE_TYPE_CUDA)
//   - Produces BOTH WebCodecs AVCC (Safari + Chrome) AND fMP4 MSE segments
// ============================================================================
class NvencStreamer {
public:
    NvencStreamer();
    ~NvencStreamer();

    NvencStreamer(const NvencStreamer&) = delete;
    NvencStreamer& operator=(const NvencStreamer&) = delete;

    // Initialize zero-copy NVENC attached to the current primary CUDA context.
    // d_fb is the SimpleDRM X8R8G8B8 framebuffer pointer in GPU VRAM.
    bool init(uint32_t* d_fb, uint32_t width, uint32_t height,
              uint32_t fps = 30, uint32_t bitrate_kbps = 4000);

    void shutdown();

    bool is_ready() const;
    bool is_hw_nvenc() const;
    std::string encoder_name() const;
    uint32_t encoded_width() const;
    uint32_t encoded_height() const;
    uint32_t target_fps() const;
    uint32_t bitrate_kbps() const;

    // GPU-side zero-copy check + encode:
    //   - If force_encode == false, skips NVENC if VRAM framebuffer is unchanged.
    //   - If force_idr == true, forces an immediate IDR keyframe with inline SPS/PPS.
    //   - Returns true if a new encoded H.264 frame was written into `out`.
    bool capture_and_encode(bool force_encode, bool force_idr, EncodedFrame& out);

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace gpuvm
