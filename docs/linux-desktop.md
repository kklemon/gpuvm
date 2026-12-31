# Booting Linux 6.12.6 & Ubuntu 24.04.3 LTS Desktop

`gpuvm` boots a 64-bit RISC-V Linux 6.12.6 SMP kernel (`NR_CPUS=4096`) into an Ubuntu 24.04.3 LTS (`noble`) `riscv64` graphical X11 desktop across **1 to 2,048+ virtual CPU cores** on a single GPU.

<p align="center">
  <img src="../assets/ubuntu-desktop-4c.png" alt="4-core Ubuntu 24.04.3 desktop on gpuvm" width="49%">
  <img src="../assets/ubuntu-desktop-2048c.png" alt="2,048-core Ubuntu 24.04.3 desktop with live core heatmap on gpuvm" width="49%">
</p>

---

## 1. Building the Kernel & Ubuntu Rootfs

Both builder scripts run in userspace without `CAP_SYS_ADMIN`, loop mounts, or host `binfmt_misc` registration.

**Additional host packages** (Ubuntu/Debian):
```bash
sudo apt-get install -y gcc-riscv64-linux-gnu bc bison flex libssl-dev libelf-dev \
  qemu-user-static e2fsprogs curl xz-utils
```

### Build Linux 6.12.6 (`images/Image`)
```bash
# Downloads Linux 6.12.6 from cdn.kernel.org (or uses $LINUX_SRC), applies many-core
# patches & lean config (NR_CPUS=4096), and writes images/Image
bash scripts/build_kernel.sh 4096
```

### Build Ubuntu 24.04.3 LTS Rootfs (`images/ubuntu-riscv64.img`)
```bash
# Fetches official Ubuntu Base 24.04.3 riscv64 + Ubuntu Ports .debs (Xorg, Openbox,
# xterm, htop, x11-apps, Python 3, Blender), precompiles XKB keymaps, builds the
# native C guest tools in tools/, and packs an ext4 image via mkfs.ext4 -d
bash scripts/build_ubuntu.sh
```

To re-apply the compiled `tools/*.c` helpers and X11/init optimizations to an existing `ubuntu-riscv64.img` in `< 5 s` (via `e2fsck` + `debugfs -w`):
```bash
bash scripts/optimize_ubuntu_img.sh images/ubuntu-riscv64.img
```

---

## 2. Many-Core Kernel & Distro Optimizations

Booting 1,024 or 2,048 virtual cores on an 82-SM GPU exposes quadratic/cubic bottlenecks in both upstream Linux and standard desktop userspace that are negligible at 4–16 cores:

### Linux 6.12.6 Kernel (`scripts/build_kernel.sh`)
- **Lean Non-Debug Config (`616` `=y` symbols, `4.19 MiB` `.text`)**: Disables `DEBUG_KERNEL` (`DEBUG_VM_PGTABLE`, `DEBUG_PAGEALLOC`, `SLUB_DEBUG`), `SWIOTLB` (VirtIO-MMIO uses direct 64-bit DMA, saving a 256–512 MiB boot zero-fill), `FRAMEBUFFER_CONSOLE`, `RISCV_PROBE_UNALIGNED_ACCESS`, LSMs, and stack auto-zeroing.
- **WFI-Parked `CONFIG_HOTPLUG_PARALLEL` on RISC-V**: Secondary harts boot `secondary_start_sbi -> smp_callin` in parallel across GPU warps, park in `WFI` (`arch_cpuhp_ap_sync_relax`), and wake via targeted `SBI_IPI` while `bringup_nonboot_cpus()` holds `rcu_sync_enter(&cpu_hotplug_lock.rss)` to avoid $O(N^2)$ expedited RCU IPI storms.
- **$O(1)$ / $O(N)$ Topology & FDT Scaling**:
  - Lazy $O(1)$ `of_cpu_node_cache[NR_CPUS]` in `drivers/of/cpu.c` and homogeneous `"riscv,isa-extensions"` `memcmp` fast-pathing in `arch/riscv/kernel/cpufeature.c` eliminate $O(N^2)$ FDT scans.
  - $O(N)$ leaf `sched_group` ring construction in `kernel/sched/topology.c` and `WQ_AFFN_NUMA` / `wq_topo_initialized` guards in `kernel/workqueue.c` cut post-SMP topology setup at 1,024 CPUs from `>150 s` to `6.4 s`.
  - Moving `clocksource_done_booting` to `early_initcall` activates `NO_HZ_IDLE` *before* `smp_init()`, preventing idle secondary CPUs from taking 100 Hz periodic timer traps during boot.
  - Allows SiFive PLIC (`drivers/irqchip/irq-sifive-plic.c`) to route external VirtIO/UART interrupts across contexts `0..63` when `num_cpus > 64`.

### Ubuntu 24.04.3 Userspace (`tools/` & `scripts/optimize_ubuntu_img.sh`)
- **Zero-Fork Native C PID-1 Init (`tools/gpuvm_init.c`)**: Mounts virtual filesystems, configures `lo`/`eth0` via `ioctl`, writes an adaptive tmpfs `htoprc` (`hide_kernel_threads=1`, compact aggregate CPU meter above 32 cores), and launches `gpuvm_autorun=` without shell fork storms.
- **Precompiled XKB Accelerator (`tools/xkbcomp_fast.c`)**: Serves precompiled `xfree86` and `evdev` `.xkm` keymaps in `< 0.1 ms` (falling back transparently to `/usr/bin/xkbcomp.real` for custom layouts).
- **$O(1)$ `Xorg -seat gpuvm` & Lightweight `modesetting`/`fbdev`**: Passing `-seat gpuvm` bypasses `libudev`'s 83,500-syscall `/sys/bus` + `/sys/class/cpu` enumeration in 1 syscall regardless of vCPU count, while disabling `glx`/`glamoregl` avoids loading `172 MiB` of software `libLLVM`/`libgallium` (`Xorg` RSS: `9.1 MiB`).
- **4,096-Core Desktop UI (`tools/gpuvm_panel.c`, `tools/gpuvm_sysmon.c`)**: Lightweight Xlib top launcher bar and system monitor that automatically switches from per-core utilization bars (`<= 16` cores) to a batched `XFillRectangles` many-core activity heatmap (`17..4,096` cores) and skips `PF_KTHREAD` blocks when scanning `/proc`.

---

## 3. Running Headless Console or Automated Desktop Verification

```bash
# Interactive 64-core serial console boot (Ctrl-C to exit; add --ephemeral-disk to skip disk writeback)
./build/gpuvm --arch D --cpus 64 --mem 2G \
  --kernel images/Image \
  --disk images/ubuntu-riscv64.img --ephemeral-disk \
  --fb 0 \
  --cmdline "console=ttyS0 earlycon=sbi root=/dev/vda rw rcupdate.rcu_expedited=1 init=/sbin/gpuvm-init" \
  --interactive --stats

# Automated graphical desktop boot + PNG screenshot capture (4, 1024, or 2048 vCPUs)
python3 scripts/test_desktop_screenshot.py --cpus 4 --screenshot results/desktop_4c.png
python3 scripts/test_desktop_screenshot.py --cpus 1024 --timeout-sec 450 --screenshot results/desktop_1024c.png
python3 scripts/test_desktop_screenshot.py --cpus 2048 --timeout-sec 900 --screenshot results/desktop_2048c.png
```
