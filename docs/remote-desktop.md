# Remote Desktop, Snapshots & CLI Reference

`gpuvm` includes an embedded **H.264 WebSocket web desktop**, an **RFB/VNC server**, and **VRAM VM snapshots** with zero guest agent or guest CPU overhead.

---

## 1. Browser Remote Desktop (`--http`)

Start the Ubuntu desktop on a GPU host:

```bash
# Listens on 127.0.0.1:8080 by default (auto-selects 4G RAM when GPUVM_CPUS > 128)
GPUVM_CPUS=4 GPUVM_PORT=8080 ./scripts/start_remote_desktop.sh
```

Forward the port from your laptop and open `http://localhost:8080/` in Chrome, Safari, or Firefox:

```bash
ssh -N -L 8080:127.0.0.1:8080 <user>@<gpu-host>
```

### Streaming & Input Pipeline
- **Encoder**: Encodes the guest `SimpleDRM` VRAM framebuffer (`0x5000_0000`) directly via **NVIDIA NVENC (`h264_nvenc`)** when video driver capabilities are exposed, or falls back automatically to **GPU CUDA color-space conversion + host `libx264` (`zerolatency`)**. Zero bytes are streamed when the framebuffer is idle.
- **Browser Transport**: Serves low-latency **WebCodecs AVCC** (`<canvas>` on `localhost`/HTTPS), **MSE fragmented MP4** (`<video>` fallback), or lossless **PNG** frames over a single RFC 6455 WebSocket (`/ws`).
- **Input & Serial Console**: Maps browser `KeyboardEvent.code` scancodes, absolute pointer coordinates, and scroll wheel events directly to Linux `VirtIO-Input` (`evdev`), alongside a collapsible `/dev/ttyS0` UART console drawer.
- **Authentication**: When binding to non-loopback interfaces (`--http-bind 0.0.0.0`), pass `--http-token <secret>` (or `GPUVM_TOKEN=<secret>`) to require `?token=<secret>` on HTTP and WebSocket endpoints.

To run the automated HTTP + WebCodecs + MSE + input verification suite against a running instance:
```bash
python3 scripts/test_web_nvenc.py 127.0.0.1 8080
```

### RFB / VNC Server (`--vnc`)
Any standard VNC client (macOS Screen Sharing, TigerVNC, Remmina) can also connect directly when `--vnc 5900` is passed.

---

## 2. Instant VRAM Snapshots

Full VM state (guest RAM, all vCPU CSRs/GPRs/FPRs/V-regs, PLIC/CLINT timers, and VirtIO queue state) can be saved to disk and restored in under a second:

```bash
# Boot once and automatically snapshot when the desktop or init banner appears
./build/gpuvm --arch D --cpus 4 --mem 2G \
  --kernel images/Image --disk images/ubuntu-riscv64.img \
  --fb 1024x600 \
  --cmdline "console=ttyS0 earlycon=sbi root=/dev/vda rw rcupdate.rcu_expedited=1 init=/sbin/gpuvm-init gpuvm_autorun=/root/gpuvm-demos/start_desktop.sh" \
  --save-snapshot results/desktop.snap --snap-trigger "GPUVM_REMOTE_DESKTOP_LIVE"

# Restore straight into the live graphical desktop in ~0.55 s
./build/gpuvm --arch D --load-snapshot results/desktop.snap \
  --disk images/ubuntu-riscv64.img --ephemeral-disk --http 8080 --interactive
```

---

## 3. CLI Options

| Flag | Description |
|---|---|
| `--arch A\|B\|C\|D` | Select GPU execution engine (default: `D`) |
| `--cpus N` | Virtual RV64GCV core count (`1..4096`, default: `64`) |
| `--mem SIZE` | Guest RAM size in VRAM (`256M`, `2G`, `4G`, `8G`; default: `2G`) |
| `--kernel PATH` | Boot a RISC-V Linux `Image` in S-mode with GPU SBI v2.0 |
| `--initrd PATH` | Optional `cpio` initramfs |
| `--disk PATH` / `--disk2 PATH` | Attach VirtIO-Blk disk image (`/dev/vda`, `/dev/vdb`), preloaded into GDDR6X VRAM |
| `--ephemeral-disk` | Open disk image read-only; keep writes in VRAM without modifying the host file |
| `--cmdline STR` | Linux kernel command line |
| `--rvv` | Advertise `RVV 1.0` (`v`, `VLEN=1024`) in the generated Linux FDT |
| `--elf PATH` / `--smp-bare` | Run a freestanding RV64GCV ELF64 binary (`--smp-bare` starts all `N` harts at entry) |
| `--fb WxH` | SimpleDRM VRAM framebuffer dimensions (default: `1280x720`; `0` disables) |
| `--http PORT` | Enable H.264 WebSocket remote desktop server on `PORT` |
| `--http-bind ADDR` | Bind address for `--http` and `--vnc` (default: `127.0.0.1`) |
| `--http-token SECRET` | Require `?token=SECRET` on HTTP and WebSocket connections |
| `--stream-fps N` / `--stream-bitrate K` | Target H.264 framerate (`5..60`, default `30`) and bitrate in kbps (default `4000`) |
| `--vnc PORT` | Enable built-in RFB/VNC server on `PORT` |
| `--screenshot PATH` | Save VRAM framebuffer PNG to `PATH` |
| `--save-snapshot PATH` / `--snap-trigger STR` | Save VM snapshot on exit or when UART output matches `STR` |
| `--load-snapshot PATH` | Restore VM state from `PATH` |
| `--console-log PATH` | Tee guest UART output to `PATH` |
| `--send-cmd STR` / `--send-delay SEC` | Inject `STR` into guest UART RX after `SEC` seconds |
| `--jit-thresh N` | Override hot-block profiling threshold |
| `--time-shift N` | Override virtual `10 MHz` timer shift (auto-scales monotonically above 64 online vCPUs) |
| `--timeout SEC` | Exit cleanly after `SEC` seconds (`0` = unlimited) |
| `--interactive` / `--stats` / `--quiet` | Forward stdin to UART / print live MIPS & trap stats / suppress banners |

---

## 4. Environment Variables

| Variable | Effect |
|---|---|
| `GPUVM_CUBIN_CACHE_DIR=<dir>` | Override L1 persistent CUBIN cache directory (default: `/dev/shm/gpuvm_cubin_cache`) |
| `GPUVM_COLD_CACHE=1` | Bypass and disable persistent L1/L2 CUBIN caching (for true cold-boot benchmarks) |
| `GPUVM_NO_NVLINK=1` | Use in-process `cuLink` instead of background `nvlink` |
| `GPUVM_NO_MEGAKERNEL=1` | Disable relocatable `__apex_megakernel_fallback` linking |
| `GPUVM_NO_ELASTIC_BOOST=1` | Disable idle-SM ahead-of-time uop/page-table pre-warming |
| `GPUVM_NO_VRAM_BLK=1` | Service VirtIO-Blk over host PCIe instead of preloading into GDDR6X VRAM |
| `GPUVM_NO_WT=1` / `GPUVM_NO_RVV=1` | Disable 32-lane Warp-Turbo memops or Warp-JIT RVV acceleration |
| `GPUVM_JIT_LOG=1` | Print per-compilation Apex-PTX shard, register, spill, and link timings |
