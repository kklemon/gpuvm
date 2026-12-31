NVCC     := nvcc
RISCV_CC := riscv64-linux-gnu-gcc
GPU_ARCH ?= $(shell nvidia-smi --query-gpu=compute_cap --format=csv,noheader 2>/dev/null | head -n1 | tr -d '.' | sed 's/^/sm_/' | grep -E '^sm_[0-9]+$$' || echo sm_86)

NVCC_FLAGS := -O3 -std=c++17 -arch=$(GPU_ARCH) -Xcompiler -O3,-pthread --ptxas-options=-O3,-dlcm=cg,-dscm=cg
LDFLAGS    := -lcuda -lnvptxcompiler_static -lavformat -lavcodec -lavutil -lpng -lz -lpthread

HEADERS := src/common.cuh src/cow_block.hpp src/rv64_decode.cuh src/rv64_fp.cuh src/rv64_mmu.cuh \
           src/rv64_csr_sbi.cuh src/rv64_exec.cuh src/dtb_gen.hpp \
           src/apex_cfg.hpp src/apex_rvv.hpp src/apex_warp_turbo.hpp src/apex_warp_dtlb.hpp \
           src/apex_subwarp_spec.hpp src/apex_elastic_boost.hpp src/apex_jit_cache.hpp \
           src/apex_loop_opt.hpp src/apex_narrow_ssa.hpp src/apex_megakernel.hpp \
           src/apex_ptx_emitter.hpp src/apex_r3_opt.hpp src/apex_macro_shard.hpp src/jit_rv64_ptx.hpp \
           src/virtio_host.hpp src/nvenc_streamer.hpp src/web_ui.hpp src/display_server.hpp

OBJS := build/engine_arch_a.o build/engine_arch_b.o build/engine_arch_c.o \
        build/engine_arch_d.o build/nvenc_streamer.o build/main.o

DAEMON_OBJS := build/engine_arch_c.o build/engine_arch_d.o build/nvenc_streamer.o build/gpuvmd.o

TEST_ELFS := build/test_rv64_isa.elf build/test_raytrace_1024.elf build/test_compute_loop.elf \
             build/test_virtio_vram.elf build/test_smc_nursery.elf build/test_rv64_rvv.elf

all: build/gpuvm build/gpuvmd

build:
	mkdir -p build

build/engine_arch_a.o: src/engine_arch_a.cu $(HEADERS) | build
	$(NVCC) $(NVCC_FLAGS) -c $< -o $@

build/engine_arch_b.o: src/engine_arch_b.cu $(HEADERS) | build
	$(NVCC) $(NVCC_FLAGS) -c $< -o $@

build/engine_arch_c.o: src/engine_arch_c.cu $(HEADERS) | build
	$(NVCC) $(NVCC_FLAGS) -c $< -o $@

build/engine_arch_d.o: src/engine_arch_d.cu $(HEADERS) | build
	$(NVCC) $(NVCC_FLAGS) -c $< -o $@

build/nvenc_streamer.o: src/nvenc_streamer.cu src/nvenc_streamer.hpp | build
	$(NVCC) $(NVCC_FLAGS) -c $< -o $@

build/main.o: src/main.cu $(HEADERS) | build
	$(NVCC) $(NVCC_FLAGS) -c $< -o $@

build/gpuvmd.o: src/gpuvmd.cu $(HEADERS) | build
	$(NVCC) $(NVCC_FLAGS) -c $< -o $@

build/gpuvm: $(OBJS)
	$(NVCC) $(NVCC_FLAGS) $(OBJS) -o $@ $(LDFLAGS)

build/gpuvmd: $(DAEMON_OBJS)
	$(NVCC) $(NVCC_FLAGS) $(DAEMON_OBJS) -o $@ $(LDFLAGS)

BARE_LDFLAGS    := -static -fno-pie -no-pie -ffreestanding -nostdlib -nostartfiles -fno-math-errno -mcmodel=medany -Wl,--no-warn-rwx-segments -T tests/bare.ld
TEST_CFLAGS     := -O2 -march=rv64gc -mabi=lp64d $(BARE_LDFLAGS)
RVV_TEST_CFLAGS := -O2 -march=rv64gcv -mabi=lp64d $(BARE_LDFLAGS)

tests: $(TEST_ELFS)

build/test_rv64_rvv.elf: tests/test_rv64_rvv.c tests/bare.ld | build
	$(RISCV_CC) $(RVV_TEST_CFLAGS) $< -o $@

build/test_smc_nursery.elf: tests/test_smc_nursery.c tests/bare.ld | build
	$(RISCV_CC) $(TEST_CFLAGS) $< -o $@

build/test_virtio_vram.elf: tests/test_virtio_vram.c tests/bare.ld | build
	$(RISCV_CC) $(TEST_CFLAGS) $< -o $@

build/test_rv64_isa.elf: tests/test_rv64_isa.c tests/bare.ld | build
	$(RISCV_CC) $(TEST_CFLAGS) $< -o $@

build/test_raytrace_1024.elf: tests/test_raytrace_1024.c tests/bare.ld | build
	$(RISCV_CC) $(TEST_CFLAGS) $< -o $@

build/test_compute_loop.elf: tests/test_compute_loop.c tests/bare.ld | build
	$(RISCV_CC) $(TEST_CFLAGS) $< -o $@

test: all tests
	@echo "==> Running RV64GC ISA & 1,024-core SMP atomics suite..."
	./build/gpuvm --quiet --arch D --cpus 1 --elf build/test_rv64_isa.elf
	./build/gpuvm --quiet --arch D --cpus 1024 --smp-bare --mem 256M --elf build/test_rv64_isa.elf
	@echo "==> Running 1,024-core 3D FP raytracer..."
	./build/gpuvm --quiet --arch D --cpus 1024 --smp-bare --mem 256M --fb 640x360 --elf build/test_raytrace_1024.elf
	@echo "==> Running RVV 1.0 vector suite..."
	./build/gpuvm --quiet --arch D --cpus 1 --elf build/test_rv64_rvv.elf
	@echo "==> Running 256B subpage self-modifying code suite..."
	./build/gpuvm --quiet --arch D --cpus 1 --elf build/test_smc_nursery.elf
	@echo "==> Running GDDR6X VRAM VirtIO-Blk suite..."
	@dd if=/dev/zero of=build/tmp_vram_test.img bs=1M count=8 status=none
	./build/gpuvm --quiet --arch D --cpus 1 --disk build/tmp_vram_test.img --ephemeral-disk --elf build/test_virtio_vram.elf
	@rm -f build/tmp_vram_test.img
	@echo "==> All test suites passed!"

clean:
	rm -rf build benchmarks/build

.PHONY: all tests test clean
