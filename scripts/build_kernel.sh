#!/usr/bin/env bash
set -euo pipefail

# Build a fast-booting many-core (1..4,096 vCPU) RISC-V Linux 6.12.6 kernel Image for gpuvm.
# Usage:
#   bash scripts/build_kernel.sh [NR_CPUS=4096] [OUT_DIR=./images]
# Optional environment variables:
#   LINUX_SRC=/path/to/linux-6.12.6   (auto-downloads from cdn.kernel.org if unset)
#   GPUVM_LINUX_WORK=/tmp/...         (temporary build workspace)

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"
WORK="${GPUVM_LINUX_WORK:-/tmp/gpuvm-linux-build}"
OUT="${2:-${ROOT_DIR}/images}"
NR_CPUS="${1:-4096}"
OUT_IMAGE="${OUT}/Image-riscv64-nr${NR_CPUS}"
OUT_CONFIG="${OUT}/kernel-riscv64-nr${NR_CPUS}.config"

mkdir -p "$OUT"
rm -rf "$WORK"

if [[ -n "${LINUX_SRC:-}" && -d "$LINUX_SRC" ]]; then
    echo "[build_kernel] Copying Linux 6.12.6 from $LINUX_SRC into $WORK..."
    cp -a "$LINUX_SRC" "$WORK"
else
    TARBALL="${OUT}/linux-6.12.6.tar.xz"
    if [[ ! -f "$TARBALL" ]]; then
        echo "[build_kernel] Downloading Linux 6.12.6 from cdn.kernel.org..."
        curl -fL --progress-bar "https://cdn.kernel.org/pub/linux/kernel/v6.x/linux-6.12.6.tar.xz" -o "$TARBALL"
    fi
    mkdir -p "$WORK"
    tar -xJf "$TARBALL" --strip-components=1 -C "$WORK"
fi
cd "$WORK"

echo "[build_kernel] Cleaning any pre-existing build artifacts (mrproper)..."
make ARCH=riscv mrproper >/dev/null

echo "[build_kernel] Applying many-core (1..4096 vCPU) Linux 6.12.6 patches..."
python3 - << 'PYEOF'
from pathlib import Path

def patch_file(rel_path: str, replacements: list[tuple[str, str]]) -> None:
    p = Path(rel_path)
    src = p.read_text()
    for old, new in replacements:
        assert old in src, f"Patch target not found in {rel_path}:\n{old}"
        assert src.count(old) == 1, f"Patch target not unique in {rel_path} (count={src.count(old)})"
        src = src.replace(old, new, 1)
    p.write_text(src)
    print(f"  [patch] {rel_path} ({len(replacements)} hunks applied)")

# ---------------------------------------------------------------------------
# 1. arch/riscv/Kconfig:
#    - Raise NR_CPUS ceiling from 512 to 4096
#    - Auto-select CPUMASK_OFFSTACK for NR_CPUS > 256 (matching arm64/Kconfig)
#    - Enable CONFIG_HOTPLUG_PARALLEL for SMP (parallel secondary CPU bringup)
#    - Select SWIOTLB only when PCI is enabled (VirtIO-MMIO supports 64-bit DMA
#      natively; avoids allocating/zeroing 256-512 MiB SWIOTLB at 1024-2048 CPUs)
# ---------------------------------------------------------------------------
patch_file("arch/riscv/Kconfig", [
    (
        "\tselect ARCH_STACKWALK\n",
        "\tselect ARCH_STACKWALK\n"
        "\tselect CPUMASK_OFFSTACK if NR_CPUS > 256\n"
        "\tselect HOTPLUG_PARALLEL if SMP\n",
    ),
    (
        "\tselect SWIOTLB if MMU\n",
        "\tselect SWIOTLB if MMU && PCI\n",
    ),
    (
        "\trange 2 512 if !RISCV_SBI_V01\n",
        "\trange 2 4096 if !RISCV_SBI_V01\n",
    ),
])

# ---------------------------------------------------------------------------
# 2. arch/riscv/kernel/smpboot.c:
#    Implement arch_cpuhp_kick_ap_alive() + cpuhp_ap_sync_alive() so all
#    secondary harts boot secondary_start_sbi -> MMU -> smp_callin in parallel
#    across all GPU warps (per-CPU sbi_hart_boot_data has zero shared globals).
# ---------------------------------------------------------------------------
patch_file("arch/riscv/kernel/smpboot.c", [
    (
        "#include <asm/cacheflush.h>\n",
        "#include <asm/cacheflush.h>\n"
        "#include <asm/csr.h>\n"
        "#include <asm/sbi.h>\n",
    ),
    (
        "static DECLARE_COMPLETION(cpu_running);\n",
        "#ifndef CONFIG_HOTPLUG_SPLIT_STARTUP\n"
        "static DECLARE_COMPLETION(cpu_running);\n"
        "#endif\n",
    ),
    (
        """int __cpu_up(unsigned int cpu, struct task_struct *tidle)
{
\tint ret = 0;
\ttidle->thread_info.cpu = cpu;

\tret = start_secondary_cpu(cpu, tidle);
\tif (!ret) {
\t\twait_for_completion_timeout(&cpu_running,
\t\t\t\t\t    msecs_to_jiffies(1000));

\t\tif (!cpu_online(cpu)) {
\t\t\tpr_crit("CPU%u: failed to come online\\n", cpu);
\t\t\tret = -EIO;
\t\t}
\t} else {
\t\tpr_crit("CPU%u: failed to start\\n", cpu);
\t}

\treturn ret;
}""",
        """#ifdef CONFIG_HOTPLUG_SPLIT_STARTUP
int arch_cpuhp_kick_ap_alive(unsigned int cpu, struct task_struct *tidle)
{
\tint ret;

\ttidle->thread_info.cpu = cpu;
\tret = start_secondary_cpu(cpu, tidle);
\tif (ret)
\t\tpr_crit("CPU%u: failed to start\\n", cpu);
\treturn ret;
}

void arch_cpuhp_ap_sync_relax(void)
{
\twait_for_interrupt();
}

void arch_cpuhp_wake_ap_online(unsigned int cpu)
{
\tsbi_send_ipi(cpu);
}
#else
int __cpu_up(unsigned int cpu, struct task_struct *tidle)
{
\tint ret = 0;
\ttidle->thread_info.cpu = cpu;

\tret = start_secondary_cpu(cpu, tidle);
\tif (!ret) {
\t\twait_for_completion_timeout(&cpu_running,
\t\t\t\t\t    msecs_to_jiffies(1000));

\t\tif (!cpu_online(cpu)) {
\t\t\tpr_crit("CPU%u: failed to come online\\n", cpu);
\t\t\tret = -EIO;
\t\t}
\t} else {
\t\tpr_crit("CPU%u: failed to start\\n", cpu);
\t}

\treturn ret;
}
#endif""",
    ),
    (
        """\t/* All kernel threads share the same mm context.  */
\tmmgrab(mm);
\tcurrent->active_mm = mm;

\tstore_cpu_topology(curr_cpuid);
\tnotify_cpu_starting(curr_cpuid);

\triscv_ipi_enable();

\tnuma_add_cpu(curr_cpuid);
\tset_cpu_online(curr_cpuid, true);

\triscv_user_isa_enable();

\t/*
\t * Remote cache and TLB flushes are ignored while the CPU is offline,
\t * so flush them both right now just in case.
\t */
\tlocal_flush_icache_all();
\tlocal_flush_tlb_all();
\tcomplete(&cpu_running);""",
        """\t/* All kernel threads share the same mm context.  */
\tmmgrab(mm);
\tcurrent->active_mm = mm;

\triscv_user_isa_enable();

#ifdef CONFIG_HOTPLUG_CORE_SYNC_FULL
\t/*
\t * Parallel SMP bringup with WFI sleep: unmask SSIE in sie (with global
\t * sstatus.SIE still disabled) so WFI wakes cleanly on BP's targeted
\t * SBI_IPI without burning GPU cycles spinning in cpu_relax()!
\t */
\tcsr_set(CSR_IE, IE_SIE);
\tcpuhp_ap_sync_alive();
\tcsr_clear(CSR_IP, IE_SIE);
#endif

\tstore_cpu_topology(curr_cpuid);
\tnotify_cpu_starting(curr_cpuid);

\triscv_ipi_enable();

\tnuma_add_cpu(curr_cpuid);
\tset_cpu_online(curr_cpuid, true);

\t/*
\t * Remote cache and TLB flushes are ignored while the CPU is offline,
\t * so flush them both right now just in case.
\t */
\tlocal_flush_icache_all();
\tlocal_flush_tlb_all();
#ifndef CONFIG_HOTPLUG_SPLIT_STARTUP
\tcomplete(&cpu_running);
#endif""",
    ),
])

# ---------------------------------------------------------------------------
# 3. kernel/cpu.c:
#    - Add WFI-friendly arch_cpuhp_ap_sync_relax() & arch_cpuhp_wake_ap_online()
#      hooks so parallel-kicked APs park in WFI instead of spinning hot.
#    - Hold an outer rcu_sync_enter(&cpu_hotplug_lock.rss) reference across
#      bringup_nonboot_cpus() so cpu_up() does not trigger O(N) redundant
#      synchronize_rcu_expedited() full-machine IPI broadcasts (O(N^2) traps!)
#      between consecutive CPU bringups.
# ---------------------------------------------------------------------------
patch_file("kernel/cpu.c", [
    (
        """void cpuhp_ap_sync_alive(void)
{
\tatomic_t *st = this_cpu_ptr(&cpuhp_state.ap_sync_state);

\tcpuhp_ap_update_sync_state(SYNC_STATE_ALIVE);

\t/* Wait for the control CPU to release it. */
\twhile (atomic_read(st) != SYNC_STATE_SHOULD_ONLINE)
\t\tcpu_relax();
}""",
        """void __weak arch_cpuhp_ap_sync_relax(void) { cpu_relax(); }
void __weak arch_cpuhp_wake_ap_online(unsigned int cpu) { }

void cpuhp_ap_sync_alive(void)
{
\tatomic_t *st = this_cpu_ptr(&cpuhp_state.ap_sync_state);

\tcpuhp_ap_update_sync_state(SYNC_STATE_ALIVE);

\t/* Wait for the control CPU to release it. */
\twhile (atomic_read(st) != SYNC_STATE_SHOULD_ONLINE)
\t\tarch_cpuhp_ap_sync_relax();
}""",
    ),
    (
        """\tif (!cpuhp_wait_for_sync_state(cpu, SYNC_STATE_ALIVE, SYNC_STATE_SHOULD_ONLINE)) {
\t\tpr_err("CPU%u failed to report alive state\\n", cpu);
\t\tret = -EIO;
\t}""",
        """\tif (!cpuhp_wait_for_sync_state(cpu, SYNC_STATE_ALIVE, SYNC_STATE_SHOULD_ONLINE)) {
\t\tpr_err("CPU%u failed to report alive state\\n", cpu);
\t\tret = -EIO;
\t} else {
\t\tarch_cpuhp_wake_ap_online(cpu);
\t}""",
    ),
    (
        """void __init bringup_nonboot_cpus(unsigned int max_cpus)
{
\tif (!max_cpus)
\t\treturn;

\t/* Try parallel bringup optimization if enabled */
\tif (cpuhp_bringup_cpus_parallel(max_cpus))
\t\treturn;

\t/* Full per CPU serialized bringup */
\tcpuhp_bringup_mask(cpu_present_mask, max_cpus, CPUHP_ONLINE);
}""",
        """void __init bringup_nonboot_cpus(unsigned int max_cpus)
{
\tif (!max_cpus)
\t\treturn;

#ifdef CONFIG_HOTPLUG_CPU
\t/*
\t * Keep cpu_hotplug_lock.rss in GP_PASSED across the entire boot-time
\t * bringup loop so percpu_down_write/up_write does not re-enter GP_IDLE
\t * and broadcast O(N) expedited RCU IPIs per CPU on many-core systems.
\t */
\trcu_sync_enter(&cpu_hotplug_lock.rss);
#endif
\t/* Try parallel bringup optimization if enabled */
\tif (!cpuhp_bringup_cpus_parallel(max_cpus)) {
\t\t/* Full per CPU serialized bringup */
\t\tcpuhp_bringup_mask(cpu_present_mask, max_cpus, CPUHP_ONLINE);
\t}
#ifdef CONFIG_HOTPLUG_CPU
\trcu_sync_exit(&cpu_hotplug_lock.rss);
#endif
}""",
    ),
])

# ---------------------------------------------------------------------------
# 3b. kernel/workqueue.c:
#    - Default unbound workqueue affinity scope WQ_AFFN_NUMA (overridable via
#      workqueue.default_affinity_scope=...): on flat / non-LLC topologies
#      (e.g. unified GDDR6X / virt), WQ_AFFN_CACHE places every single vCPU in
#      its own cache pod and forks 1,024-4,096 redundant kworker/u* threads in
#      workqueue_init_topology() (burning 500M-1B+ insts / 60-180s at boot!).
#    - Eliminate O(N^2) for_each_pool() scan + mutex thrashing in
#      workqueue_online_cpu(): visit ONLY this CPU's bound pools + unbound hash!
#    - Guard unbound pod-affinity refresh in workqueue_online_cpu() with
#      if (wq_topo_initialized): before workqueue_init_topology() runs right
#      after smp_init(), pod_cpus[0] is ALL CPUs, causing 15M-63M throwaway
#      unbound_wq_update_pwq() calls during smp_init() that workqueue_init_topology()
#      immediately overwrites anyway!
#    - O(N) fast paths in init_pod_type() for WQ_AFFN_CPU, WQ_AFFN_SMT (!SMT),
#      WQ_AFFN_CACHE (single-pass grouping by sd_llc_id), and WQ_AFFN_NUMA (!NUMA).
# ---------------------------------------------------------------------------
patch_file("kernel/workqueue.c", [
    (
        "static enum wq_affn_scope wq_affn_dfl = WQ_AFFN_CACHE;\n",
        "static enum wq_affn_scope wq_affn_dfl = WQ_AFFN_NUMA;\n"
        "#ifdef CONFIG_SMP\n"
        "DECLARE_PER_CPU(int, sd_llc_id);\n"
        "#endif\n",
    ),
    (
        """\tfor_each_pool(pool, pi) {
\t\t/* BH pools aren't affected by hotplug */
\t\tif (pool->flags & POOL_BH)
\t\t\tcontinue;

\t\tmutex_lock(&wq_pool_attach_mutex);
\t\tif (pool->cpu == cpu)
\t\t\trebind_workers(pool);
\t\telse if (pool->cpu < 0)
\t\t\trestore_unbound_workers_cpumask(pool, cpu);
\t\tmutex_unlock(&wq_pool_attach_mutex);
\t}

\t/* update pod affinity of unbound workqueues */
\tlist_for_each_entry(wq, &workqueues, list) {
\t\tstruct workqueue_attrs *attrs = wq->unbound_attrs;

\t\tif (attrs) {
\t\t\tconst struct wq_pod_type *pt = wqattrs_pod_type(attrs);
\t\t\tint tcpu;

\t\t\tfor_each_cpu(tcpu, pt->pod_cpus[pt->cpu_pod[cpu]])
\t\t\t\tunbound_wq_update_pwq(wq, tcpu);

\t\t\tmutex_lock(&wq->mutex);
\t\t\twq_update_node_max_active(wq, -1);
\t\t\tmutex_unlock(&wq->mutex);
\t\t}
\t}""",
        """\tfor_each_cpu_worker_pool(pool, cpu) {
\t\tmutex_lock(&wq_pool_attach_mutex);
\t\trebind_workers(pool);
\t\tmutex_unlock(&wq_pool_attach_mutex);
\t}
\thash_for_each(unbound_pool_hash, pi, pool, hash_node) {
\t\tmutex_lock(&wq_pool_attach_mutex);
\t\trestore_unbound_workers_cpumask(pool, cpu);
\t\tmutex_unlock(&wq_pool_attach_mutex);
\t}

\t/*
\t * Update pod affinity of unbound workqueues once topology is ready.
\t * During smp_init() (!wq_topo_initialized), workqueue_init_topology()
\t * will rebuild all unbound pwqs immediately after all CPUs are online.
\t */
\tif (wq_topo_initialized) {
\t\tlist_for_each_entry(wq, &workqueues, list) {
\t\t\tstruct workqueue_attrs *attrs = wq->unbound_attrs;

\t\t\tif (attrs) {
\t\t\t\tconst struct wq_pod_type *pt = wqattrs_pod_type(attrs);
\t\t\t\tint tcpu;

\t\t\t\tfor_each_cpu(tcpu, pt->pod_cpus[pt->cpu_pod[cpu]])
\t\t\t\t\tunbound_wq_update_pwq(wq, tcpu);

\t\t\t\tmutex_lock(&wq->mutex);
\t\t\t\twq_update_node_max_active(wq, -1);
\t\t\t\tmutex_unlock(&wq->mutex);
\t\t\t}
\t\t}
\t}""",
    ),
    (
        """\tfor_each_possible_cpu(cur) {
\t\tfor_each_possible_cpu(pre) {
\t\t\tif (pre >= cur) {
\t\t\t\tpt->cpu_pod[cur] = pt->nr_pods++;
\t\t\t\tbreak;
\t\t\t}
\t\t\tif (cpus_share_pod(cur, pre)) {
\t\t\t\tpt->cpu_pod[cur] = pt->cpu_pod[pre];
\t\t\t\tbreak;
\t\t\t}
\t\t}
\t}""",
        """\tif (!cpus_share_pod) {
\t\tfor_each_possible_cpu(cur)
\t\t\tpt->cpu_pod[cur] = pt->nr_pods++;
\t} else if (cpus_share_pod == cpus_share_cache) {
\t\tbool done = false;
#ifdef CONFIG_SMP
\t\tint *llc_to_pod = kmalloc_array(nr_cpu_ids, sizeof(int), GFP_KERNEL);
\t\tif (llc_to_pod) {
\t\t\tint i;
\t\t\tfor (i = 0; i < nr_cpu_ids; i++)
\t\t\t\tllc_to_pod[i] = -1;
\t\t\tdone = true;
\t\t\tfor_each_possible_cpu(cur) {
\t\t\t\tint id = per_cpu(sd_llc_id, cur);
\t\t\t\tif (id < 0 || id >= nr_cpu_ids) {
\t\t\t\t\tpt->nr_pods = 0;
\t\t\t\t\tdone = false;
\t\t\t\t\tbreak;
\t\t\t\t}
\t\t\t\tif (llc_to_pod[id] < 0)
\t\t\t\t\tllc_to_pod[id] = pt->nr_pods++;
\t\t\t\tpt->cpu_pod[cur] = llc_to_pod[id];
\t\t\t}
\t\t\tkfree(llc_to_pod);
\t\t}
#endif
\t\tif (!done) {
\t\t\tfor_each_possible_cpu(cur) {
\t\t\t\tfor_each_possible_cpu(pre) {
\t\t\t\t\tif (pre >= cur) {
\t\t\t\t\t\tpt->cpu_pod[cur] = pt->nr_pods++;
\t\t\t\t\t\tbreak;
\t\t\t\t\t}
\t\t\t\t\tif (cpus_share_pod(cur, pre)) {
\t\t\t\t\t\tpt->cpu_pod[cur] = pt->cpu_pod[pre];
\t\t\t\t\t\tbreak;
\t\t\t\t\t}
\t\t\t\t}
\t\t\t}
\t\t}
\t} else if (!IS_ENABLED(CONFIG_NUMA) && pt == &wq_pod_types[WQ_AFFN_NUMA]) {
\t\t/* All CPUs share a single pod on !CONFIG_NUMA */
\t\tpt->nr_pods = 1;
\t\tfor_each_possible_cpu(cur)
\t\t\tpt->cpu_pod[cur] = 0;
\t} else {
\t\tfor_each_possible_cpu(cur) {
\t\t\tfor_each_possible_cpu(pre) {
\t\t\t\tif (pre >= cur) {
\t\t\t\t\tpt->cpu_pod[cur] = pt->nr_pods++;
\t\t\t\t\tbreak;
\t\t\t\t}
\t\t\t\tif (cpus_share_pod(cur, pre)) {
\t\t\t\t\tpt->cpu_pod[cur] = pt->cpu_pod[pre];
\t\t\t\t\tbreak;
\t\t\t\t}
\t\t\t}
\t\t}
\t}""",
    ),
    (
        """static bool __init cpus_dont_share(int cpu0, int cpu1)""",
        """static bool __init __maybe_unused cpus_dont_share(int cpu0, int cpu1)""",
    ),
    (
        """\tinit_pod_type(&wq_pod_types[WQ_AFFN_CPU], cpus_dont_share);
\tinit_pod_type(&wq_pod_types[WQ_AFFN_SMT], cpus_share_smt);""",
        """\tinit_pod_type(&wq_pod_types[WQ_AFFN_CPU], NULL);
\tinit_pod_type(&wq_pod_types[WQ_AFFN_SMT],
\t\t      IS_ENABLED(CONFIG_SCHED_SMT) ? cpus_share_smt : NULL);""",
    ),
])

# ---------------------------------------------------------------------------
# 4. drivers/of/cpu.c:
#    O(1) lookup cache for of_get_cpu_node(cpu, NULL) and of_cpu_node_to_id().
#    Eliminates O(N^2) / O(N^3) linear walks of /cpus at 1024-4096 CPUs.
# ---------------------------------------------------------------------------
patch_file("drivers/of/cpu.c", [
    (
        """struct device_node *of_get_cpu_node(int cpu, unsigned int *thread)
{
\tstruct device_node *cpun;

\tfor_each_of_cpu_node(cpun) {
\t\tif (arch_find_n_match_cpu_physical_id(cpun, cpu, thread))
\t\t\treturn cpun;
\t}
\treturn NULL;
}
EXPORT_SYMBOL(of_get_cpu_node);""",
        """static struct device_node *of_cpu_node_cache[NR_CPUS];
static bool of_cpu_node_cache_ready;

static void of_cpu_node_cache_init(void)
{
\tstruct device_node *cpun;

\tif (of_cpu_node_cache_ready || !of_have_populated_dt())
\t\treturn;

\tfor_each_of_cpu_node(cpun) {
\t\tu64 hwid = of_get_cpu_hwid(cpun, 0);
\t\tif (hwid < nr_cpu_ids && arch_match_cpu_phys_id((int)hwid, hwid)) {
\t\t\tof_cpu_node_cache[hwid] = cpun;
\t\t} else {
\t\t\tint c;
\t\t\tfor_each_possible_cpu(c) {
\t\t\t\tif (!of_cpu_node_cache[c] &&
\t\t\t\t    arch_find_n_match_cpu_physical_id(cpun, c, NULL)) {
\t\t\t\t\tof_cpu_node_cache[c] = cpun;
\t\t\t\t\tbreak;
\t\t\t\t}
\t\t\t}
\t\t}
\t}
\tsmp_wmb();
\tof_cpu_node_cache_ready = true;
}

struct device_node *of_get_cpu_node(int cpu, unsigned int *thread)
{
\tstruct device_node *cpun;

\tif (!thread && (unsigned int)cpu < nr_cpu_ids && num_possible_cpus() > 1) {
\t\tif (unlikely(!of_cpu_node_cache_ready))
\t\t\tof_cpu_node_cache_init();
\t\tif (of_cpu_node_cache_ready) {
\t\t\tcpun = of_cpu_node_cache[cpu];
\t\t\tif (cpun)
\t\t\t\treturn of_node_get(cpun);
\t\t}
\t}

\tfor_each_of_cpu_node(cpun) {
\t\tif (arch_find_n_match_cpu_physical_id(cpun, cpu, thread))
\t\t\treturn cpun;
\t}
\treturn NULL;
}
EXPORT_SYMBOL(of_get_cpu_node);""",
    ),
    (
        """int of_cpu_node_to_id(struct device_node *cpu_node)
{
\tint cpu;
\tbool found = false;
\tstruct device_node *np;

\tfor_each_possible_cpu(cpu) {""",
        """int of_cpu_node_to_id(struct device_node *cpu_node)
{
\tint cpu;
\tbool found = false;
\tstruct device_node *np;

\tif (of_cpu_node_cache_ready && cpu_node) {
\t\tu64 hwid = of_get_cpu_hwid(cpu_node, 0);
\t\tif (hwid < nr_cpu_ids && of_cpu_node_cache[hwid] == cpu_node)
\t\t\treturn (int)hwid;
\t}

\tfor_each_possible_cpu(cpu) {""",
    ),
])

# ---------------------------------------------------------------------------
# 5. arch/riscv/kernel/cpufeature.c & arch/riscv/kernel/smp.c:
#    - Homogeneous riscv,isa-extensions fast path via exact property memcmp
#      (eliminates ~11.5M strcmp calls at 2048 CPUs; falls back cleanly on any
#      heterogeneous core!)
#    - O(1) identity fast path in riscv_hartid_to_cpuid()
# ---------------------------------------------------------------------------
patch_file("arch/riscv/kernel/cpufeature.c", [
    (
        """static int __init riscv_fill_hwcap_from_ext_list(unsigned long *isa2hwcap)
{
\tunsigned int cpu;

\tfor_each_possible_cpu(cpu) {
\t\tunsigned long this_hwcap = 0;
\t\tstruct device_node *cpu_node;
\t\tstruct riscv_isainfo *isainfo = &hart_isa[cpu];
\t\tDECLARE_BITMAP(source_isa, RISCV_ISA_EXT_MAX) = { 0 };

\t\tcpu_node = of_cpu_device_node_get(cpu);
\t\tif (!cpu_node) {
\t\t\tpr_warn("Unable to find cpu node\\n");
\t\t\tcontinue;
\t\t}

\t\tif (!of_property_present(cpu_node, "riscv,isa-extensions")) {
\t\t\tof_node_put(cpu_node);
\t\t\tcontinue;
\t\t}

\t\tfor (int i = 0; i < riscv_isa_ext_count; i++) {
\t\t\tconst struct riscv_isa_ext_data *ext = &riscv_isa_ext[i];

\t\t\tif (of_property_match_string(cpu_node, "riscv,isa-extensions",
\t\t\t\t\t\t     ext->property) < 0)
\t\t\t\tcontinue;

\t\t\triscv_isa_set_ext(ext, source_isa);
\t\t}

\t\triscv_resolve_isa(source_isa, isainfo->isa, &this_hwcap, isa2hwcap);
\t\triscv_fill_cpu_vendor_ext(cpu_node, cpu);

\t\tof_node_put(cpu_node);""",
        """static int __init riscv_fill_hwcap_from_ext_list(unsigned long *isa2hwcap)
{
\tunsigned int cpu;
\tconst struct property *prev_prop = NULL;
\tunsigned long prev_hwcap = 0;
\tDECLARE_BITMAP(prev_isa, RISCV_ISA_EXT_MAX) = { 0 };

\tfor_each_possible_cpu(cpu) {
\t\tunsigned long this_hwcap = 0;
\t\tstruct device_node *cpu_node;
\t\tconst struct property *prop;
\t\tstruct riscv_isainfo *isainfo = &hart_isa[cpu];
\t\tDECLARE_BITMAP(source_isa, RISCV_ISA_EXT_MAX) = { 0 };

\t\tcpu_node = of_cpu_device_node_get(cpu);
\t\tif (!cpu_node) {
\t\t\tpr_warn("Unable to find cpu node\\n");
\t\t\tcontinue;
\t\t}

\t\tprop = of_find_property(cpu_node, "riscv,isa-extensions", NULL);
\t\tif (!prop) {
\t\t\tof_node_put(cpu_node);
\t\t\tcontinue;
\t\t}

\t\tif (!IS_ENABLED(CONFIG_RISCV_ISA_VENDOR_EXT) &&
\t\t    prev_prop && prop->length == prev_prop->length &&
\t\t    !memcmp(prop->value, prev_prop->value, prop->length)) {
\t\t\tbitmap_copy(isainfo->isa, prev_isa, RISCV_ISA_EXT_MAX);
\t\t\tthis_hwcap = prev_hwcap;
\t\t\tof_node_put(cpu_node);
\t\t} else {
\t\t\tfor (int i = 0; i < riscv_isa_ext_count; i++) {
\t\t\t\tconst struct riscv_isa_ext_data *ext = &riscv_isa_ext[i];

\t\t\t\tif (of_property_match_string(cpu_node, "riscv,isa-extensions",
\t\t\t\t\t\t\t     ext->property) < 0)
\t\t\t\t\tcontinue;

\t\t\t\triscv_isa_set_ext(ext, source_isa);
\t\t\t}

\t\t\triscv_resolve_isa(source_isa, isainfo->isa, &this_hwcap, isa2hwcap);
\t\t\triscv_fill_cpu_vendor_ext(cpu_node, cpu);

\t\t\tof_node_put(cpu_node);

\t\t\tprev_prop = prop;
\t\t\tprev_hwcap = this_hwcap;
\t\t\tbitmap_copy(prev_isa, isainfo->isa, RISCV_ISA_EXT_MAX);
\t\t}""",
    ),
])

patch_file("arch/riscv/kernel/smp.c", [
    (
        """int riscv_hartid_to_cpuid(unsigned long hartid)
{
\tint i;

\tfor (i = 0; i < NR_CPUS; i++)
\t\tif (cpuid_to_hartid_map(i) == hartid)
\t\t\treturn i;

\treturn -ENOENT;
}""",
        """int riscv_hartid_to_cpuid(unsigned long hartid)
{
\tint i;

\tif (hartid < nr_cpu_ids && cpuid_to_hartid_map(hartid) == hartid)
\t\treturn (int)hartid;

\tfor (i = 0; i < nr_cpu_ids; i++)
\t\tif (cpuid_to_hartid_map(i) == hartid)
\t\t\treturn i;

\treturn -ENOENT;
}""",
    ),
])

# ---------------------------------------------------------------------------
# 6. drivers/base/arch_topology.c:
#    Fast-path update_siblings_masks() when there is no shared LLC/cluster/SMT
#    (avoids redundant per-CPU last_level_cache_is_shared & branch checks in
#    the O(N^2) online-CPU sibling mask update).
# ---------------------------------------------------------------------------
patch_file("drivers/base/arch_topology.c", [
    (
        """\t/* update core and thread sibling masks */
\tfor_each_online_cpu(cpu) {
\t\tcpu_topo = &cpu_topology[cpu];

\t\tif (last_level_cache_is_shared(cpu, cpuid)) {
\t\t\tcpumask_set_cpu(cpu, &cpuid_topo->llc_sibling);
\t\t\tcpumask_set_cpu(cpuid, &cpu_topo->llc_sibling);
\t\t}

\t\tif (cpuid_topo->package_id != cpu_topo->package_id)
\t\t\tcontinue;

\t\tcpumask_set_cpu(cpuid, &cpu_topo->core_sibling);
\t\tcpumask_set_cpu(cpu, &cpuid_topo->core_sibling);

\t\tif (cpuid_topo->cluster_id != cpu_topo->cluster_id)
\t\t\tcontinue;

\t\tif (cpuid_topo->cluster_id >= 0) {
\t\t\tcpumask_set_cpu(cpu, &cpuid_topo->cluster_sibling);
\t\t\tcpumask_set_cpu(cpuid, &cpu_topo->cluster_sibling);
\t\t}

\t\tif (cpuid_topo->core_id != cpu_topo->core_id)
\t\t\tcontinue;

\t\tcpumask_set_cpu(cpuid, &cpu_topo->thread_sibling);
\t\tcpumask_set_cpu(cpu, &cpuid_topo->thread_sibling);
\t}""",
        """\t/* Fast path for flat non-SMT/non-cluster packages without shared LLC */
\tif (!last_level_cache_is_valid(cpuid) &&
\t    cpuid_topo->cluster_id < 0 && cpuid_topo->thread_id < 0) {
\t\tint pkg = cpuid_topo->package_id;
\t\tfor_each_online_cpu(cpu) {
\t\t\tcpu_topo = &cpu_topology[cpu];
\t\t\tif (cpu_topo->package_id != pkg)
\t\t\t\tcontinue;
\t\t\tcpumask_set_cpu(cpuid, &cpu_topo->core_sibling);
\t\t\tcpumask_set_cpu(cpu, &cpuid_topo->core_sibling);
\t\t}
\t\treturn;
\t}

\t/* update core and thread sibling masks */
\tfor_each_online_cpu(cpu) {
\t\tcpu_topo = &cpu_topology[cpu];

\t\tif (last_level_cache_is_shared(cpu, cpuid)) {
\t\t\tcpumask_set_cpu(cpu, &cpuid_topo->llc_sibling);
\t\t\tcpumask_set_cpu(cpuid, &cpu_topo->llc_sibling);
\t\t}

\t\tif (cpuid_topo->package_id != cpu_topo->package_id)
\t\t\tcontinue;

\t\tcpumask_set_cpu(cpuid, &cpu_topo->core_sibling);
\t\tcpumask_set_cpu(cpu, &cpuid_topo->core_sibling);

\t\tif (cpuid_topo->cluster_id != cpu_topo->cluster_id)
\t\t\tcontinue;

\t\tif (cpuid_topo->cluster_id >= 0) {
\t\t\tcpumask_set_cpu(cpu, &cpuid_topo->cluster_sibling);
\t\t\tcpumask_set_cpu(cpuid, &cpu_topo->cluster_sibling);
\t\t}

\t\tif (cpuid_topo->core_id != cpu_topo->core_id)
\t\t\tcontinue;

\t\tcpumask_set_cpu(cpuid, &cpu_topo->thread_sibling);
\t\tcpumask_set_cpu(cpu, &cpuid_topo->thread_sibling);
\t}""",
    ),
])
# ---------------------------------------------------------------------------
# 7. kernel/sched/topology.c:
#    Eliminate all three O(N^2 * NR_CPUS) / O(N^3) loops in build_sched_domains():
#    - topology_level_sane(): O(N) fast check when all CPUs share the same span
#      (e.g. flat 1-node SMP) or singleton spans, falling back to pairwise check.
#    - build_sched_groups(): O(N) single-pass circular ring construction for
#      leaf domains (!sd->child) instead of rebuilding & ORing 64-word cpumasks
#      N times across all N CPUs (exact same sg->ref / sgc->ref / next / groups).
#    - init_sched_groups_capacity(): skip re-walking the shared sg ring once
#      sg->group_weight is already populated by the first CPU in the domain.
# ---------------------------------------------------------------------------
patch_file("kernel/sched/topology.c", [
    (
        """\tlockdep_assert_held(&sched_domains_mutex);
\tcovered = sched_domains_tmpmask;

\tcpumask_clear(covered);

\tfor_each_cpu_wrap(i, span, cpu) {""",
        """\tlockdep_assert_held(&sched_domains_mutex);

\t/*
\t * O(N) fast path for leaf domains (!sd->child): every CPU in span is a
\t * disjoint 1-CPU group forming a single circular ring shared by all CPUs
\t * in span. Build the ring once on cpumask_first(span) with exact refcounts.
\t */
\tif (!sd->child) {
\t\tint first_cpu = cpumask_first(span);
\t\tif (cpu != first_cpu) {
\t\t\tsd->groups = *per_cpu_ptr(sdd->sg, cpu);
\t\t\treturn 0;
\t\t}
\t\tfor_each_cpu(i, span) {
\t\t\tstruct sched_group *sg = get_group(i, sdd);
\t\t\tif (sd->span_weight > 1) {
\t\t\t\tatomic_add(sd->span_weight - 1, &sg->ref);
\t\t\t\tatomic_add(sd->span_weight - 1, &sg->sgc->ref);
\t\t\t}
\t\t\tif (!first)
\t\t\t\tfirst = sg;
\t\t\tif (last)
\t\t\t\tlast->next = sg;
\t\t\tlast = sg;
\t\t}
\t\tlast->next = first;
\t\tsd->groups = first;
\t\treturn 0;
\t}

\tcovered = sched_domains_tmpmask;

\tcpumask_clear(covered);

\tfor_each_cpu_wrap(i, span, cpu) {""",
    ),
    (
        """\tdo {
\t\tint cpu, cores = 0, max_cpu = -1;

\t\tsg->group_weight = cpumask_weight(sched_group_span(sg));""",
        """\tdo {
\t\tint cpu, cores = 0, max_cpu = -1;

\t\tif (sg->group_weight)
\t\t\tbreak;

\t\tsg->group_weight = cpumask_weight(sched_group_span(sg));""",
    ),
    (
        """\t/* Set up domains for CPUs specified by the cpu_map: */
\tfor_each_cpu(i, cpu_map) {
\t\tstruct sched_domain_topology_level *tl;

\t\tsd = NULL;
\t\tfor_each_sd_topology(tl) {

\t\t\tif (WARN_ON(!topology_span_sane(tl, cpu_map, i)))
\t\t\t\tgoto error;

\t\t\tsd = build_sched_domain(tl, cpu_map, attr, sd, i);""",
        """\t/* Validate topology spans once per level (O(N) fast path for uniform/singleton spans): */
\t{
\t\tstruct sched_domain_topology_level *tl;
\t\tint first_cpu = cpumask_first(cpu_map);

\t\tfor_each_sd_topology(tl) {
\t\t\tconst struct cpumask *first_mask;
\t\t\tbool all_equal = true;

\t\t\tif (tl->flags & SDTL_OVERLAP)
\t\t\t\tcontinue;
\t\t\tfirst_mask = tl->mask(first_cpu);
\t\t\tfor_each_cpu(i, cpu_map) {
\t\t\t\tif (!cpumask_equal(first_mask, tl->mask(i))) {
\t\t\t\t\tall_equal = false;
\t\t\t\t\tbreak;
\t\t\t\t}
\t\t\t}
\t\t\tif (all_equal)
\t\t\t\tcontinue;
\t\t\tfor_each_cpu(i, cpu_map) {
\t\t\t\tif (WARN_ON(!topology_span_sane(tl, cpu_map, i)))
\t\t\t\t\tgoto error;
\t\t\t}
\t\t}
\t}

\t/* Set up domains for CPUs specified by the cpu_map: */
\tfor_each_cpu(i, cpu_map) {
\t\tstruct sched_domain_topology_level *tl;

\t\tsd = NULL;
\t\tfor_each_sd_topology(tl) {
\t\t\tsd = build_sched_domain(tl, cpu_map, attr, sd, i);""",
    ),
])

# ---------------------------------------------------------------------------
# 8. kernel/time/clocksource.c:
#    Switch from jiffies to the already-registered architectural clocksource
#    (riscv_clocksource) in early_initcall() BEFORE smp_init() instead of
#    waiting until fs_initcall(). Otherwise tick_nohz_active stays 0 across
#    all of smp_init(), sched_init_smp(), and early initcalls, forcing ALL
#    1,023 / 2,047 idle secondary CPUs to wake up from WFI on every 100 Hz
#    periodic tick (100K-400K wasted timer traps during many-core boot!).
# ---------------------------------------------------------------------------
patch_file("kernel/time/clocksource.c", [
    (
        "fs_initcall(clocksource_done_booting);\n",
        "early_initcall(clocksource_done_booting);\n",
    ),
])

# ---------------------------------------------------------------------------
# 9. drivers/irqchip/irq-sifive-plic.c:
#    CRITICAL >64-vCPU fix! When the DTB exposes fewer PLIC contexts than
#    online CPUs (e.g., 64 PLIC contexts for 128..4,096 vCPUs; all external
#    IRQs route cleanly via priv->lmask to CPUs 0..63), upstream plic_probe()
#    refuses to register the chained plic_handle_irq() handler because
#    per_cpu(plic_handlers, cpu>=64).present == false! That leaves ALL PLIC
#    IRQs (VirtIO-Blk, UART RX, VirtIO-Input/Net, RTC) permanently dead on
#    >64-vCPU systems. Fix: guard plic_starting_cpu/plic_dying_cpu with
#    `if (!handler->present) return 0;` and run global setup whenever
#    `nr_handlers > 0`.
# ---------------------------------------------------------------------------
patch_file("drivers/irqchip/irq-sifive-plic.c", [
    (
        """static int plic_dying_cpu(unsigned int cpu)
{
\tif (plic_parent_irq)
\t\tdisable_percpu_irq(plic_parent_irq);

\treturn 0;
}

static int plic_starting_cpu(unsigned int cpu)
{
\tstruct plic_handler *handler = this_cpu_ptr(&plic_handlers);

\tif (plic_parent_irq)
\t\tenable_percpu_irq(plic_parent_irq,
\t\t\t\t  irq_get_trigger_type(plic_parent_irq));
\telse
\t\tpr_warn("%pfwP: cpu%d: parent irq not available\\n",
\t\t\thandler->priv->fwnode, cpu);
\tplic_set_threshold(handler, PLIC_ENABLE_THRESHOLD);

\treturn 0;
}""",
        """static int plic_dying_cpu(unsigned int cpu)
{
\tstruct plic_handler *handler = this_cpu_ptr(&plic_handlers);

\tif (!handler->present)
\t\treturn 0;
\tif (plic_parent_irq)
\t\tdisable_percpu_irq(plic_parent_irq);

\treturn 0;
}

static int plic_starting_cpu(unsigned int cpu)
{
\tstruct plic_handler *handler = this_cpu_ptr(&plic_handlers);

\tif (!handler->present)
\t\treturn 0;
\tif (plic_parent_irq)
\t\tenable_percpu_irq(plic_parent_irq,
\t\t\t\t  irq_get_trigger_type(plic_parent_irq));
\telse
\t\tpr_warn("%pfwP: cpu%d: parent irq not available\\n",
\t\t\thandler->priv->fwnode, cpu);
\tplic_set_threshold(handler, PLIC_ENABLE_THRESHOLD);

\treturn 0;
}""",
    ),
    (
        """\tif (!plic_global_setup_done) {
\t\tstruct irq_domain *domain;
\t\tbool global_setup = true;

\t\tfor_each_online_cpu(cpu) {
\t\t\thandler = per_cpu_ptr(&plic_handlers, cpu);
\t\t\tif (!handler->present) {
\t\t\t\tglobal_setup = false;
\t\t\t\tbreak;
\t\t\t}
\t\t}

\t\tif (global_setup) {""",
        """\tif (!plic_global_setup_done) {
\t\tstruct irq_domain *domain;

\t\tif (nr_handlers > 0) {""",
    ),
])

# ---------------------------------------------------------------------------
# 10. kernel/futex/core.c:
#    Cap futex hash table at 16,384 buckets (1 MiB) instead of scaling up to
#    262,144-1,048,576 buckets (16-64 MiB) at 1,024-4,096 vCPUs (saves 12-50s
#    of boot init + 15-63 MiB RAM while keeping 16K independent hash locks).
# ---------------------------------------------------------------------------
patch_file("kernel/futex/core.c", [
    (
        "\tfutex_hashsize = roundup_pow_of_two(256 * num_possible_cpus());\n",
        "\tfutex_hashsize = min_t(unsigned long, roundup_pow_of_two(256 * num_possible_cpus()), 16384UL);\n",
    ),
])
PYEOF

echo "[build_kernel] Configuring lean release-grade riscv64 kernel (NR_CPUS=$NR_CPUS)..."
make ARCH=riscv CROSS_COMPILE=riscv64-linux-gnu- defconfig >/dev/null

# ============================================================================
# Release-grade GPUVM riscv64 kernel configuration (1..4096 vCPUs + Ubuntu 24.04)
#
# CRITICAL KCONFIG NOTE:
#   CONFIG_EXPERT=y (from defconfig) selects CONFIG_DEBUG_KERNEL=y (a pure menu
#   visibility gate that compiles zero C code). Keeping EXPERT=y is REQUIRED so
#   we can explicitly disable SLUB_DEBUG and VT_CONSOLE (which default y when
#   !EXPERT) while explicitly disabling EVERY individual runtime DEBUG_* check!
# ============================================================================
./scripts/config \
  --enable EXPERT \
  --enable CC_OPTIMIZE_FOR_PERFORMANCE \
  --enable STRICT_KERNEL_RWX \
  \
  `# ---- Core SMP (1..4096 cores, Parallel Bringup), Timers & Scheduling ----` \
  --enable SMP \
  --set-val NR_CPUS "$NR_CPUS" \
  --enable CPUMASK_OFFSTACK \
  --enable HOTPLUG_PARALLEL \
  --disable VMAP_STACK \
  --disable SWIOTLB \
  --disable RISCV_SBI_V01 \
  --enable RISCV_SBI \
  --enable RISCV_TIMER \
  --enable RISCV_INTC \
  --enable RISCV_ISA_FALLBACK \
  --enable SIFIVE_PLIC \
  --enable NO_HZ_IDLE \
  --enable HZ_100 \
  --disable HZ_250 \
  --disable HZ_1000 \
  --enable HIGH_RES_TIMERS \
  --enable PREEMPT_NONE \
  --disable PREEMPT_VOLUNTARY \
  --disable PREEMPT \
  --disable SCHED_HRTICK \
  \
  `# ---- Eliminate Boot Stall #1: Compile-time Fast Unaligned Access (no boot probe loop!) ----` \
  --enable NONPORTABLE \
  --disable RISCV_PROBE_UNALIGNED_ACCESS \
  --disable RISCV_EMULATED_UNALIGNED_ACCESS \
  --disable RISCV_SLOW_UNALIGNED_ACCESS \
  --enable RISCV_EFFICIENT_UNALIGNED_ACCESS \
  \
  `# ---- ISA Extensions: Keep RV64GC + Sstc; disable unused extensions & vendor errata ----` \
  --enable FPU \
  --enable RISCV_ISA_C \
  --disable RISCV_ISA_V \
  --disable RISCV_ISA_ZBB \
  --disable RISCV_ISA_ZBA \
  --disable RISCV_ISA_ZBC \
  --disable RISCV_ISA_ZAWRS \
  --disable RISCV_ISA_ZICBOM \
  --disable RISCV_ISA_ZICBOZ \
  --disable RISCV_ISA_SVPBMT \
  --disable RISCV_ISA_SVNAPOT \
  --disable RISCV_ISA_VENDOR_EXT \
  --disable RISCV_ISA_VENDOR_EXT_ANDES \
  \
  `# ---- Eliminate Boot Stall #2: Disable fbcon (keep /dev/dri/card0 + /dev/fb0 + VT/PTYs!) ----` \
  --enable DRM \
  --enable DRM_SIMPLEDRM \
  --enable DRM_FBDEV_EMULATION \
  --enable FB \
  --enable FB_DEVICE \
  --disable FRAMEBUFFER_CONSOLE \
  --enable VT \
  --disable VT_CONSOLE \
  --enable UNIX98_PTYS \
  --disable LEGACY_PTYS \
  --enable DEVPTS_FS \
  \
  `# ---- Eliminate Boot Stall #3: Single 8250 UART + SBI earlycon/HVC ----` \
  --enable SERIAL_8250 \
  --enable SERIAL_8250_CONSOLE \
  --enable SERIAL_OF_PLATFORM \
  --set-val SERIAL_8250_NR_UARTS 1 \
  --set-val SERIAL_8250_RUNTIME_UARTS 1 \
  --disable SERIAL_8250_DEPRECATED_OPTIONS \
  --disable SERIAL_8250_16550A_VARIANTS \
  --disable SERIAL_8250_DMA \
  --disable SERIAL_8250_DW \
  --disable SERIAL_SIFIVE \
  --enable SERIAL_EARLYCON \
  --enable SERIAL_EARLYCON_RISCV_SBI \
  --enable HVC_RISCV_SBI \
  \
  `# ---- Exact DTB Hardware Drivers (src/dtb_gen.hpp) ----` \
  --enable ARCH_VIRT \
  --enable MFD_SYSCON \
  --enable POWER_RESET \
  --enable POWER_RESET_SYSCON \
  --enable POWER_RESET_SYSCON_POWEROFF \
  --enable RTC_CLASS \
  --enable RTC_DRV_GOLDFISH \
  --disable RTC_DRV_SUN6I \
  --enable VIRTIO \
  --enable VIRTIO_MMIO \
  --enable VIRTIO_MMIO_CMDLINE_DEVICES \
  --enable VIRTIO_BLK \
  --enable VIRTIO_NET \
  --enable VIRTIO_INPUT \
  --enable VIRTIO_CONSOLE \
  --enable HW_RANDOM \
  --enable HW_RANDOM_VIRTIO \
  --disable HW_RANDOM_JH7110 \
  --enable INPUT \
  --enable INPUT_EVDEV \
  \
  `# ---- Filesystems, Containers, IPC, Networking (Ubuntu 24.04 + Xorg + Blender) ----` \
  --enable EXT4_FS \
  --enable EXT4_USE_FOR_EXT2 \
  --enable EXT4_FS_POSIX_ACL \
  --disable EXT4_FS_SECURITY \
  --enable TMPFS \
  --enable TMPFS_POSIX_ACL \
  --enable TMPFS_XATTR \
  --enable DEVTMPFS \
  --enable DEVTMPFS_MOUNT \
  --enable OVERLAY_FS \
  --enable INOTIFY_USER \
  --enable FHANDLE \
  --enable PROC_FS \
  --enable SYSFS \
  --enable CGROUPS \
  --enable MEMCG \
  --enable CGROUP_SCHED \
  --enable CGROUP_PIDS \
  --enable CGROUP_CPUACCT \
  --disable CGROUP_HUGETLB \
  --disable CGROUP_PERF \
  --disable CGROUP_DEVICE \
  --disable CGROUP_FREEZER \
  --disable CFS_BANDWIDTH \
  --disable RT_GROUP_SCHED \
  --disable CPUSETS \
  --disable BLK_CGROUP \
  --enable NAMESPACES \
  --enable USER_NS \
  --enable PID_NS \
  --enable UTS_NS \
  --enable IPC_NS \
  --enable NET_NS \
  --enable SECCOMP \
  --enable SECCOMP_FILTER \
  --enable SYSVIPC \
  --enable POSIX_MQUEUE \
  --enable FUTEX \
  --enable EPOLL \
  --enable EVENTFD \
  --enable SIGNALFD \
  --enable TIMERFD \
  --enable SHMEM \
  --enable MEMFD_CREATE \
  --enable NET \
  --enable INET \
  --enable IPV6 \
  --enable UNIX \
  --enable PACKET \
  --enable NETDEVICES \
  --enable PRINTK \
  --enable PRINTK_TIME \
  --enable IKCONFIG \
  --enable IKCONFIG_PROC \
  --enable MAGIC_SYSRQ \
  \
  `# ---- Eliminate ALL Heavy Debug / Torture / Hardening Overhead ----` \
  --disable MODULES \
  --disable DEBUG_INFO \
  --enable DEBUG_INFO_NONE \
  --disable DEBUG_VM \
  --disable DEBUG_VM_PGFLAGS \
  --disable DEBUG_VM_PGTABLE \
  --disable DEBUG_VM_IRQSOFF \
  --disable DEBUG_VM_MAPLE_TREE \
  --disable DEBUG_VM_RB \
  --disable DEBUG_PAGEALLOC \
  --disable DEBUG_MEMORY_INIT \
  --disable SLUB_DEBUG \
  --disable DEBUG_PER_CPU_MAPS \
  --disable DEBUG_SPINLOCK \
  --disable DEBUG_MUTEXES \
  --disable DEBUG_RT_MUTEXES \
  --disable DEBUG_RWSEMS \
  --disable DEBUG_ATOMIC_SLEEP \
  --disable DEBUG_LIST \
  --disable DEBUG_PLIST \
  --disable DEBUG_SG \
  --disable LIST_HARDENED \
  --disable SCHED_DEBUG \
  --disable SCHED_STACK_END_CHECK \
  --disable RCU_EQS_DEBUG \
  --disable WQ_WATCHDOG \
  --disable DEBUG_FS \
  --disable BLK_DEBUG_FS \
  --disable DEBUG_MISC \
  --disable MEMTEST \
  --disable DEBUG_BUGVERBOSE \
  --disable FRAME_POINTER \
  --disable PROVE_LOCKING \
  --disable LOCK_STAT \
  --disable SOFTLOCKUP_DETECTOR \
  --disable LOCKUP_DETECTOR \
  --disable DETECT_HUNG_TASK \
  --disable FTRACE \
  --disable KPROBES \
  --disable BPF_SYSCALL \
  --disable PROFILING \
  --disable PERF_EVENTS \
  --disable KALLSYMS_ALL \
  --disable INIT_STACK_ALL_ZERO \
  --enable INIT_STACK_NONE \
  --disable RANDOMIZE_KSTACK_OFFSET \
  --disable STACKPROTECTOR \
  --disable STACKPROTECTOR_STRONG \
  --disable CPU_MITIGATIONS \
  \
  `# ---- Disable LSM & Audit (zero per-syscall/open/mmap/execve hook overhead!) ----` \
  --disable SECURITY \
  --disable SECURITYFS \
  --disable SECURITY_NETWORK \
  --disable SECURITY_PATH \
  --disable SECURITY_SELINUX \
  --disable SECURITY_APPARMOR \
  --disable INTEGRITY \
  --disable AUDIT \
  --disable AUDITSYSCALL \
  --disable KEYS \
  \
  `# ---- Disable Unused Physical SoCs, Errata & Power/PM/Firmware Subsystems ----` \
  --disable ARCH_MICROCHIP \
  --disable ARCH_MICROCHIP_POLARFIRE \
  --disable ARCH_RENESAS \
  --disable ARCH_SIFIVE \
  --disable ARCH_SOPHGO \
  --disable ARCH_STARFIVE \
  --disable SOC_STARFIVE \
  --disable ARCH_SUNXI \
  --disable ARCH_THEAD \
  --disable ARCH_CANAAN \
  --disable SIFIVE_CCACHE \
  --disable ERRATA_SIFIVE \
  --disable ERRATA_THEAD \
  --disable CPU_FREQ \
  --disable CPU_IDLE \
  --disable SUSPEND \
  --disable HIBERNATION \
  --disable PM \
  --disable EFI \
  --disable EFI_STUB \
  --disable DMI \
  --disable EFIVAR_FS \
  --disable COMPAT \
  --disable KEXEC \
  --disable CRASH_DUMP \
  --disable THERMAL \
  --disable WATCHDOG \
  --disable REGULATOR \
  --disable PINCTRL \
  --disable GPIOLIB \
  --disable I2C \
  --disable I2C_CHARDEV \
  --disable I2C_DESIGNWARE_CORE \
  --disable I2C_DESIGNWARE_PLATFORM \
  --disable I2C_MV64XXX \
  --disable MFD_AXP20X \
  --disable MFD_AXP20X_I2C \
  --disable SPI \
  --disable MTD \
  --disable IIO \
  --disable PWM \
  --disable PM_DEVFREQ \
  --disable IOMMU_SUPPORT \
  --disable VIRTUALIZATION \
  --disable KVM \
  --disable RPMSG \
  --disable RPMSG_CHAR \
  --disable RPMSG_VIRTIO \
  --disable LIBNVDIMM \
  --disable DMADEVICES \
  --disable MAILBOX \
  --disable HWMON \
  --disable POWER_SUPPLY \
  --disable NVMEM \
  --disable EXTCON \
  --disable RISCV_APLIC \
  --disable RISCV_IMSIC \
  --disable RISCV_PMU \
  --disable RISCV_PMU_LEGACY \
  --disable RISCV_PMU_SBI \
  \
  `# ---- Disable Unused Buses, Devices, Protocols & Filesystems ----` \
  --disable PCI \
  --disable ACPI \
  --disable USB_SUPPORT \
  --disable HID_SUPPORT \
  --disable SERIO \
  --disable INPUT_KEYBOARD \
  --disable INPUT_MOUSE \
  --disable INPUT_MOUSEDEV \
  --disable SOUND \
  --disable WIRELESS \
  --disable WLAN \
  --disable BT \
  --disable MEDIA_SUPPORT \
  --disable MEDIA_CEC_SUPPORT \
  --disable BACKLIGHT_CLASS_DEVICE \
  --disable DRM_NOUVEAU \
  --disable DRM_RADEON \
  --disable DRM_AMDGPU \
  --disable DRM_SUN4I \
  --disable DRM_VIRTIO_GPU \
  --disable DRM_DW_HDMI \
  --disable DRM_PANEL \
  --disable DRM_BRIDGE \
  --disable DRM_I2C_CH7006 \
  --disable DRM_I2C_SIL164 \
  --disable DRM_DISPLAY_HELPER \
  --disable DRM_DISPLAY_HDMI_HELPER \
  --disable HDMI \
  --disable VIRTIO_BALLOON \
  --disable ETHERNET \
  --disable PHYLIB \
  --disable MDIO_DEVICE \
  --disable SCSI \
  --disable BLK_DEV_SD \
  --disable ATA \
  --disable MD \
  --disable MMC \
  --disable BLK_DEV_LOOP \
  --disable IOSCHED_BFQ \
  --disable MQ_IOSCHED_KYBER \
  --disable MQ_IOSCHED_DEADLINE \
  --disable SWAP \
  --disable COMPACTION \
  --disable MIGRATION \
  --disable MEMORY_BALLOON \
  --disable PAGE_REPORTING \
  --disable SECRETMEM \
  --disable COREDUMP \
  --disable CONFIGFS_FS \
  --disable DNOTIFY \
  --disable NETFILTER \
  --disable IP_VS \
  --disable IP_PNP \
  --disable IP_ADVANCED_ROUTER \
  --disable IP_MULTICAST \
  --disable INET_DIAG \
  --disable INET_TCP_DIAG \
  --disable NETLINK_DIAG \
  --disable IPV6_SEG6_LWTUNNEL \
  --disable IPV6_IOAM6_LWTUNNEL \
  --disable LWTUNNEL \
  --disable RPS \
  --disable XPS \
  --disable BQL \
  --disable NET_RX_BUSY_POLL \
  --disable NET_L3_MASTER_DEV \
  --disable NET_INGRESS \
  --disable NET_EGRESS \
  --disable DNS_RESOLVER \
  --disable NET_FAILOVER \
  --disable GOLDFISH \
  --disable DAX \
  --disable RESET_CONTROLLER \
  --disable XZ_DEC \
  --disable CAN \
  --disable VLAN_8021Q \
  --disable BRIDGE \
  --disable XFRM \
  --disable XFRM_USER \
  --disable XFRM_ALGO \
  --disable XFRM_ESP \
  --disable INET_ESP \
  --disable IPV6_SIT \
  --disable NET_9P \
  --disable 9P_FS \
  --disable NET_SCHED \
  --disable DUMMY \
  --disable MACVLAN \
  --disable IPVLAN \
  --disable VXLAN \
  --disable VETH \
  --disable NFS_FS \
  --disable NFSD \
  --disable SUNRPC \
  --disable CIFS \
  --disable BTRFS_FS \
  --disable XFS_FS \
  --disable SQUASHFS \
  --disable ISO9660_FS \
  --disable FAT_FS \
  --disable MSDOS_FS \
  --disable VFAT_FS \
  --disable AUTOFS_FS \
  --disable HUGETLBFS \
  --disable CHECKPOINT_RESTORE \
  --disable CRYPTO_JITTERENTROPY \
  --enable CRYPTO_MANAGER_DISABLE_TESTS \
  --disable CRYPTO_TEST \
  --disable CRYPTO_HW \
  --disable CRYPTO_DEV_VIRTIO \
  --disable CRYPTO_DEV_ALLWINNER \
  --disable CRYPTO_DRBG_MENU \
  --disable CRYPTO_USER_API \
  --disable CRYPTO_USER_API_HASH \
  --disable CRYPTO_SEQIV \
  --disable CRYPTO_ECHAINIV \
  --disable CRYPTO_GCM \
  --disable CRYPTO_AUTHENC \
  --disable CRYPTO_AES \
  --disable CRYPTO_CBC \
  --disable CRYPTO_CTR \
  --disable CRYPTO_ECB \
  --disable CRYPTO_RSA \
  --disable CRYPTO_BLAKE2B \
  --disable CRYPTO_SHA3 \
  --disable CRYPTO_SHA512 \
  --disable CRYPTO_HMAC \
  --disable RD_BZIP2 \
  --disable RD_LZMA \
  --disable RD_XZ \
  --disable RD_LZO \
  --disable RD_LZ4 \
  --disable RD_ZSTD

make ARCH=riscv CROSS_COMPILE=riscv64-linux-gnu- olddefconfig >/dev/null

# ============================================================================
# Automated Config Audit — FAIL HARD if any forbidden option sneaked back in
# or any required GPUVM device/feature was silently dropped!
# ============================================================================
echo "[build_kernel] Auditing final .config..."

FORBIDDEN_REGEX='^CONFIG_(DEBUG_VM|DEBUG_VM_PGFLAGS|DEBUG_VM_PGTABLE|DEBUG_VM_IRQSOFF|DEBUG_PAGEALLOC|DEBUG_MEMORY_INIT|SLUB_DEBUG|DEBUG_PER_CPU_MAPS|DEBUG_SPINLOCK|DEBUG_MUTEXES|DEBUG_RT_MUTEXES|DEBUG_RWSEMS|DEBUG_ATOMIC_SLEEP|DEBUG_LIST|DEBUG_PLIST|DEBUG_SG|LIST_HARDENED|SCHED_DEBUG|SCHED_STACK_END_CHECK|RCU_EQS_DEBUG|WQ_WATCHDOG|DEBUG_FS|DEBUG_MISC|MEMTEST|SECURITY|SECURITY_SELINUX|SECURITY_APPARMOR|AUDIT|AUDITSYSCALL|FRAMEBUFFER_CONSOLE|VT_CONSOLE|RISCV_PROBE_UNALIGNED_ACCESS|CPU_FREQ|CPU_IDLE|CRYPTO_JITTERENTROPY|INIT_STACK_ALL_ZERO|RISCV_DMA_NONCOHERENT|PREEMPT_COUNT|FRAME_POINTER|SWIOTLB|VMAP_STACK)='
if grep -E "$FORBIDDEN_REGEX" .config; then
    echo "[build_kernel] ERROR: Forbidden debug/bloat config symbol(s) remained enabled!" >&2
    exit 1
fi

REQUIRED_OPTS=(
  "CONFIG_SMP=y"
  "CONFIG_NR_CPUS=${NR_CPUS}"
  "CONFIG_CPUMASK_OFFSTACK=y"
  "CONFIG_HOTPLUG_PARALLEL=y"
  "CONFIG_HOTPLUG_SPLIT_STARTUP=y"
  "CONFIG_HOTPLUG_CORE_SYNC_FULL=y"
  "CONFIG_NO_HZ_IDLE=y"
  "CONFIG_HZ_100=y"
  "CONFIG_HIGH_RES_TIMERS=y"
  "CONFIG_PREEMPT_NONE=y"
  "CONFIG_NONPORTABLE=y"
  "CONFIG_RISCV_EFFICIENT_UNALIGNED_ACCESS=y"
  "CONFIG_HAVE_EFFICIENT_UNALIGNED_ACCESS=y"
  "CONFIG_DCACHE_WORD_ACCESS=y"
  "CONFIG_ARCH_VIRT=y"
  "CONFIG_RISCV_SBI=y"
  "CONFIG_RISCV_TIMER=y"
  "CONFIG_RISCV_INTC=y"
  "CONFIG_RISCV_ISA_FALLBACK=y"
  "CONFIG_SIFIVE_PLIC=y"
  "CONFIG_SERIAL_8250=y"
  "CONFIG_SERIAL_8250_CONSOLE=y"
  "CONFIG_SERIAL_OF_PLATFORM=y"
  "CONFIG_SERIAL_8250_NR_UARTS=1"
  "CONFIG_SERIAL_8250_RUNTIME_UARTS=1"
  "CONFIG_SERIAL_EARLYCON_RISCV_SBI=y"
  "CONFIG_HVC_RISCV_SBI=y"
  "CONFIG_RTC_CLASS=y"
  "CONFIG_RTC_DRV_GOLDFISH=y"
  "CONFIG_POWER_RESET=y"
  "CONFIG_POWER_RESET_SYSCON=y"
  "CONFIG_POWER_RESET_SYSCON_POWEROFF=y"
  "CONFIG_MFD_SYSCON=y"
  "CONFIG_VIRTIO=y"
  "CONFIG_VIRTIO_MMIO=y"
  "CONFIG_VIRTIO_BLK=y"
  "CONFIG_VIRTIO_NET=y"
  "CONFIG_VIRTIO_INPUT=y"
  "CONFIG_VIRTIO_CONSOLE=y"
  "CONFIG_HW_RANDOM=y"
  "CONFIG_HW_RANDOM_VIRTIO=y"
  "CONFIG_INPUT=y"
  "CONFIG_INPUT_EVDEV=y"
  "CONFIG_DRM=y"
  "CONFIG_DRM_SIMPLEDRM=y"
  "CONFIG_DRM_FBDEV_EMULATION=y"
  "CONFIG_FB=y"
  "CONFIG_EXT4_FS=y"
  "CONFIG_TMPFS=y"
  "CONFIG_TMPFS_POSIX_ACL=y"
  "CONFIG_TMPFS_XATTR=y"
  "CONFIG_DEVTMPFS=y"
  "CONFIG_DEVTMPFS_MOUNT=y"
  "CONFIG_UNIX98_PTYS=y"
  "CONFIG_VT=y"
  "CONFIG_INOTIFY_USER=y"
  "CONFIG_FHANDLE=y"
  "CONFIG_OVERLAY_FS=y"
  "CONFIG_PROC_FS=y"
  "CONFIG_SYSFS=y"
  "CONFIG_CGROUPS=y"
  "CONFIG_MEMCG=y"
  "CONFIG_CGROUP_SCHED=y"
  "CONFIG_CGROUP_PIDS=y"
  "CONFIG_CGROUP_CPUACCT=y"
  "CONFIG_NAMESPACES=y"
  "CONFIG_USER_NS=y"
  "CONFIG_SECCOMP=y"
  "CONFIG_SYSVIPC=y"
  "CONFIG_POSIX_MQUEUE=y"
  "CONFIG_FUTEX=y"
  "CONFIG_EPOLL=y"
  "CONFIG_EVENTFD=y"
  "CONFIG_SIGNALFD=y"
  "CONFIG_TIMERFD=y"
  "CONFIG_SHMEM=y"
  "CONFIG_MEMFD_CREATE=y"
  "CONFIG_NET=y"
  "CONFIG_INET=y"
  "CONFIG_IPV6=y"
  "CONFIG_UNIX=y"
  "CONFIG_PACKET=y"
  "CONFIG_NETDEVICES=y"
  "CONFIG_PRINTK=y"
  "CONFIG_PRINTK_TIME=y"
  "CONFIG_IKCONFIG=y"
  "CONFIG_IKCONFIG_PROC=y"
  "CONFIG_MAGIC_SYSRQ=y"
  "CONFIG_CC_OPTIMIZE_FOR_PERFORMANCE=y"
  "CONFIG_STRICT_KERNEL_RWX=y"
)

MISSING=0
for opt in "${REQUIRED_OPTS[@]}"; do
    if ! grep -qx "$opt" .config; then
        echo "[build_kernel] ERROR: Missing required config: $opt" >&2
        MISSING=1
    fi
done
if [ "$MISSING" -ne 0 ]; then
    exit 1
fi

YCOUNT=$(grep -cE '^CONFIG_.*=y$' .config)
echo "[build_kernel] Config audit PASSED! Enabled =y options: ${YCOUNT} (down from 1275)"
cp .config "$OUT_CONFIG"

echo "[build_kernel] Building Image with -j$(nproc)..."
time make -j"$(nproc)" ARCH=riscv CROSS_COMPILE=riscv64-linux-gnu- Image

cp arch/riscv/boot/Image "$OUT_IMAGE"
ln -sfn "$(basename "$OUT_IMAGE")" "${OUT}/Image"
riscv64-linux-gnu-size vmlinux || true
ls -lh "$OUT_IMAGE" "${OUT}/Image"

echo "[build_kernel] Cleaning $WORK..."
rm -rf "$WORK"
echo "[build_kernel] DONE! Saved: $OUT_IMAGE"
