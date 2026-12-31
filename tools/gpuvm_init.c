// gpuvm-init: Zero-fork native C PID 1 init for Ubuntu 24.04.3 LTS on gpuvm
// Replaces /sbin/gpuvm-init (#!/bin/bash + 25+ fork/execs) with direct Linux syscalls.
#define _GNU_SOURCE
#include <arpa/inet.h>
#include <errno.h>
#include <fcntl.h>
#include <net/if.h>
#include <netinet/in.h>
#include <signal.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/ioctl.h>
#include <sys/mount.h>
#include <sys/reboot.h>
#include <sys/resource.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <sys/types.h>
#include <sys/utsname.h>
#include <sys/wait.h>
#include <unistd.h>

static void try_mount(const char *src, const char *tgt, const char *fstype) {
    (void)mount(src, tgt, fstype, 0, NULL);
}

static void ensure_dir(const char *path, mode_t mode) {
    (void)mkdir(path, mode);
    (void)chmod(path, mode);
}

static void config_iface(int sock, const char *name, const char *ip_str, const char *mask_str) {
    struct ifreq ifr;

    if (sock < 0) return;

    // Set IPv4 address
    memset(&ifr, 0, sizeof(ifr));
    strncpy(ifr.ifr_name, name, IFNAMSIZ - 1);
    struct sockaddr_in *sin = (struct sockaddr_in *)&ifr.ifr_addr;
    sin->sin_family = AF_INET;
    if (inet_pton(AF_INET, ip_str, &sin->sin_addr) == 1) {
        (void)ioctl(sock, SIOCSIFADDR, &ifr);
    }

    // Set IPv4 netmask
    if (mask_str) {
        memset(&ifr, 0, sizeof(ifr));
        strncpy(ifr.ifr_name, name, IFNAMSIZ - 1);
        sin = (struct sockaddr_in *)&ifr.ifr_netmask;
        sin->sin_family = AF_INET;
        if (inet_pton(AF_INET, mask_str, &sin->sin_addr) == 1) {
            (void)ioctl(sock, SIOCSIFNETMASK, &ifr);
        }
    }

    // Bring interface UP
    memset(&ifr, 0, sizeof(ifr));
    strncpy(ifr.ifr_name, name, IFNAMSIZ - 1);
    if (ioctl(sock, SIOCGIFFLAGS, &ifr) == 0) {
        ifr.ifr_flags |= (IFF_UP | IFF_RUNNING);
        (void)ioctl(sock, SIOCSIFFLAGS, &ifr);
    }
}

static ssize_t read_file_buf(const char *path, char *buf, size_t cap) {
    int fd = open(path, O_RDONLY);
    if (fd < 0) return -1;
    ssize_t n = read(fd, buf, cap - 1);
    close(fd);
    if (n < 0) return -1;
    buf[n] = '\0';
    return n;
}

static void trim_trailing(char *s) {
    size_t len = strlen(s);
    while (len > 0 && (s[len - 1] == '\n' || s[len - 1] == '\r' || s[len - 1] == ' ' || s[len - 1] == '\t')) {
        s[--len] = '\0';
    }
}

static unsigned long parse_memtotal_mib(void) {
    char buf[4096];
    if (read_file_buf("/proc/meminfo", buf, sizeof(buf)) <= 0) return 0;
    const char *p = strstr(buf, "MemTotal:");
    if (!p) return 0;
    unsigned long kb = 0;
    if (sscanf(p, "MemTotal: %lu", &kb) == 1) {
        return (kb + 512UL) / 1024UL;
    }
    return 0;
}

static int parse_autorun(char *out, size_t cap) {
    char cmdline[4096];
    if (read_file_buf("/proc/cmdline", cmdline, sizeof(cmdline)) <= 0) return 0;
    const char *key = "gpuvm_autorun=";
    const char *p = strstr(cmdline, key);
    if (!p) return 0;
    p += strlen(key);
    size_t i = 0;
    while (*p && *p != ' ' && *p != '\t' && *p != '\n' && *p != '\r' && i + 1 < cap) {
        out[i++] = *p++;
    }
    out[i] = '\0';
    return i > 0;
}

static void run_and_wait(const char *path, char *const argv[]) {
    pid_t pid = fork();
    if (pid == 0) {
        execv(path, argv);
        _exit(127);
    }
    if (pid < 0) return;

    for (;;) {
        int status = 0;
        pid_t r = waitpid(-1, &status, 0);
        if (r == pid) break;
        if (r < 0) {
            if (errno == EINTR) continue;
            if (errno == ECHILD) break;
        }
    }
}

int main(void) {
    // 1. Environment & RLIMIT_NOFILE
    setenv("PATH", "/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin", 1);
    setenv("HOME", "/root", 1);
    setenv("TERM", "xterm-256color", 1);

    struct rlimit rl = { 1024, 4096 };
    (void)setrlimit(RLIMIT_NOFILE, &rl);

    // 2. Mount pseudo-filesystems & prepare runtime dirs directly via syscalls
    try_mount("proc", "/proc", "proc");
    try_mount("sysfs", "/sys", "sysfs");
    try_mount("devtmpfs", "/dev", "devtmpfs");
    if (symlink("/proc/self/fd", "/dev/fd") < 0) {}

    ensure_dir("/dev/pts", 0755);
    ensure_dir("/dev/shm", 01777);
    ensure_dir("/run", 0755);
    ensure_dir("/tmp", 01777);

    try_mount("devpts", "/dev/pts", "devpts");
    try_mount("tmpfs", "/dev/shm", "tmpfs");
    try_mount("tmpfs", "/run", "tmpfs");
    try_mount("tmpfs", "/tmp", "tmpfs");

    (void)chmod("/dev/shm", 01777);
    (void)chmod("/tmp", 01777);
    ensure_dir("/tmp/.X11-unix", 01777);
    ensure_dir("/run/dbus", 0755);
    (void)mkdir("/root/.cache", 0755);

    // Pre-create Xorg -displayfd readiness FIFO in tmpfs so start_desktop.sh needs 0 forks!
    (void)unlink("/tmp/xready");
    (void)mkfifo("/tmp/xready", 0600);

    // Prepare adaptive tmpfs htoprc (hide kernel threads; compact aggregate CPU meter on >32 vCPUs)
    ensure_dir("/tmp/htop-cfg", 0755);
    ensure_dir("/tmp/htop-cfg/htop", 0755);

    // 3. Hostname
    if (sethostname("gpuvm-ubuntu", 12) < 0) {}

    // 4. Direct ioctl network configuration (lo + eth0, zero `ip` process spawns)
    int sock = socket(AF_INET, SOCK_DGRAM, 0);
    if (sock >= 0) {
        config_iface(sock, "lo", "127.0.0.1", "255.0.0.0");
        config_iface(sock, "eth0", "10.0.2.15", "255.255.255.0");
        close(sock);
    }

    // 5. Gather system info in C and print exact boot banner
    struct utsname uts;
    memset(&uts, 0, sizeof(uts));
    if (uname(&uts) != 0) {
        strcpy(uts.sysname, "Linux");
        strcpy(uts.release, "unknown");
        strcpy(uts.machine, "riscv64");
    }

    long ncpus = sysconf(_SC_NPROCESSORS_ONLN);
    if (ncpus < 1) ncpus = 1;

    // Write adaptive htoprc into tmpfs (zero ext4 writes; instant htop launch at 4..4096 vCPUs!)
    {
        int hfd = open("/tmp/htop-cfg/htop/htoprc", O_WRONLY | O_CREAT | O_TRUNC, 0644);
        if (hfd >= 0) {
            const char *htop_cfg = (ncpus > 32)
                ? "htop_version=3.3.0\nconfig_reader_min_version=3\nhide_kernel_threads=1\nhide_userland_threads=0\nshow_program_path=0\nhighlight_base_name=1\nheader_margin=0\nscreen_tabs=0\ncolumn_meters_0=CPU Memory Swap\ncolumn_meter_modes_0=1 1 1\ncolumn_meters_1=Tasks LoadAverage Uptime\ncolumn_meter_modes_1=2 2 2\n"
                : "htop_version=3.3.0\nconfig_reader_min_version=3\nhide_kernel_threads=1\nhide_userland_threads=0\nshow_program_path=0\nhighlight_base_name=1\nheader_margin=0\nscreen_tabs=0\ncolumn_meters_0=AllCPUs2 Memory Swap\ncolumn_meter_modes_0=1 1 1\ncolumn_meters_1=Tasks LoadAverage Uptime\ncolumn_meter_modes_1=2 2 2\n";
            (void)!write(hfd, htop_cfg, strlen(htop_cfg));
            close(hfd);
            setenv("HTOPRC", "/tmp/htop-cfg/htop/htoprc", 1);
        }
    }

    char online[128] = "0";
    if (read_file_buf("/sys/devices/system/cpu/online", online, sizeof(online)) > 0) {
        trim_trailing(online);
    }

    unsigned long mem_mib = parse_memtotal_mib();

    char disp[64] = "";
    if (access("/dev/dri/card0", F_OK) == 0) strcat(disp, "/dev/dri/card0 ");
    if (access("/dev/fb0", F_OK) == 0) strcat(disp, "/dev/fb0 ");

    // Export hardware info so autorun scripts avoid forking uname/nproc/cat/free/awk
    char buf[160];
    snprintf(buf, sizeof(buf), "%s %s %s", uts.sysname, uts.release, uts.machine);
    setenv("GPUVM_KERNEL", buf, 1);
    snprintf(buf, sizeof(buf), "%ld", ncpus);
    setenv("GPUVM_NCPUS", buf, 1);
    setenv("GPUVM_CPU_ONLINE", online, 1);
    snprintf(buf, sizeof(buf), "%lu MiB", mem_mib);
    setenv("GPUVM_MEM_MIB", buf, 1);

    printf("================================================================\n");
    printf("  Ubuntu 24.04.3 LTS (riscv64) booted on gpuvm CUDA GPU VM!\n");
    printf("  Kernel  : %s %s %s\n", uts.sysname, uts.release, uts.machine);
    printf("  CPUs    : %ld virtual RV64GC cores online (%s)\n", ncpus, online);
    printf("  Memory  : %lu MiB\n", mem_mib);
    printf("  Display : %s\n", disp);
    printf("================================================================\n");
    fflush(stdout);

    // 6. Execute gpuvm_autorun=<path> if present & executable
    char autorun[512];
    if (parse_autorun(autorun, sizeof(autorun)) && access(autorun, X_OK) == 0) {
        printf("[gpuvm-init] Running autorun: %s\n", autorun);
        fflush(stdout);

        char *const argv_run[] = { autorun, NULL };
        run_and_wait(autorun, argv_run);

        sync();
        printf("[gpuvm-init] Autorun finished, powering off cleanly...\n");
        fflush(stdout);

        int sfd = open("/proc/sysrq-trigger", O_WRONLY);
        if (sfd >= 0) {
            (void)!write(sfd, "o", 1);
            close(sfd);
        }
        (void)reboot(RB_POWER_OFF);
        sleep(2);
    }

    // 7. Interactive fallback shell
    for (;;) {
        char *const argv_sh[] = { "/bin/bash", "-i", NULL };
        run_and_wait("/bin/bash", argv_sh);
        sleep(1);
    }
    return 0;
}
