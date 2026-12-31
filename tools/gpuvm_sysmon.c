// gpuvm-sysmon: Ultra-fast native X11 Multi-Core System Monitor & Task Manager
// Built for gpuvm CUDA Many-Core RV64GC Ubuntu Desktop (0.1s launch, 1..4096 cores!)
#include <X11/Xlib.h>
#include <X11/Xutil.h>
#include <ctype.h>
#include <dirent.h>
#include <fcntl.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/select.h>
#include <unistd.h>

#define MAX_MON_CPUS 4096
#define HIST_LEN     120
#define MAX_PROCS    256
#define MAX_PID_LIST 32768
#define PF_KTHREAD   0x00200000ULL

typedef struct {
    unsigned long long busy;
    unsigned long long total;
    double pct;
} CpuSample;

typedef struct {
    int pid;
    char state;
    unsigned long rss_kb;
    unsigned long long cpu_ticks;
    char name[48];
} ProcInfo;

static CpuSample g_prev[MAX_MON_CPUS + 1];
static CpuSample g_curr[MAX_MON_CPUS + 1];
static int       g_ncpus = 1;
static double    g_hist[HIST_LEN];
static int       g_hist_pos = 0;
static unsigned long g_mem_total_kb = 1, g_mem_avail_kb = 0;
static ProcInfo  g_procs[MAX_PROCS];
static int       g_nprocs = 0;
static int       g_pid_list[MAX_PID_LIST];

static inline unsigned long long parse_u64_fast(const char** pp) {
    const char* p = *pp;
    while (*p == ' ' || *p == '\t') p++;
    unsigned long long v = 0;
    while (*p >= '0' && *p <= '9') {
        v = v * 10ULL + (unsigned long long)(*p - '0');
        p++;
    }
    *pp = p;
    return v;
}

static void read_cpu_stats(void) {
    int fd = open("/proc/stat", O_RDONLY);
    if (fd < 0) return;
    static char sbuf[262144];
    ssize_t tot_rd = 0;
    while (tot_rd < (ssize_t)sizeof(sbuf) - 1) {
        ssize_t r = read(fd, sbuf + tot_rd, (size_t)(sizeof(sbuf) - 1 - tot_rd));
        if (r <= 0) break;
        tot_rd += r;
    }
    close(fd);
    if (tot_rd <= 0) return;
    sbuf[tot_rd] = '\0';

    int ncpu = 0;
    const char* line = sbuf;
    while (*line) {
        const char* eol = strchr(line, '\n');
        if (line[0] != 'c' || line[1] != 'p' || line[2] != 'u') break;
        int idx = -1;
        const char* p = line + 3;
        if (*p == ' ') {
            idx = 0;
        } else if (*p >= '0' && *p <= '9') {
            int c = 0;
            while (*p >= '0' && *p <= '9') { c = c * 10 + (*p - '0'); p++; }
            if (c >= 0 && c < MAX_MON_CPUS) {
                idx = c + 1;
                if (c + 1 > ncpu) ncpu = c + 1;
            }
        }
        if (idx >= 0) {
            unsigned long long u    = parse_u64_fast(&p);
            unsigned long long n    = parse_u64_fast(&p);
            unsigned long long s    = parse_u64_fast(&p);
            unsigned long long id   = parse_u64_fast(&p);
            unsigned long long io   = parse_u64_fast(&p);
            unsigned long long irq  = parse_u64_fast(&p);
            unsigned long long sirq = parse_u64_fast(&p);
            unsigned long long st   = parse_u64_fast(&p);
            unsigned long long busy = u + n + s + irq + sirq + st;
            unsigned long long tot  = busy + id + io;
            unsigned long long db   = (tot > g_prev[idx].total) ? (busy - g_prev[idx].busy) : 0;
            unsigned long long dt   = (tot > g_prev[idx].total) ? (tot  - g_prev[idx].total) : 0;
            g_curr[idx].busy  = busy;
            g_curr[idx].total = tot;
            g_curr[idx].pct   = dt ? (100.0 * (double)db / (double)dt) : 0.0;
            if (g_curr[idx].pct > 100.0) g_curr[idx].pct = 100.0;
            g_prev[idx] = g_curr[idx];
        }
        if (!eol) break;
        line = eol + 1;
    }
    if (ncpu > 0) g_ncpus = ncpu;
    g_hist[g_hist_pos] = g_curr[0].pct;
    g_hist_pos = (g_hist_pos + 1) % HIST_LEN;
}

static void read_mem_stats(void) {
    FILE* f = fopen("/proc/meminfo", "r");
    if (!f) return;
    char line[256];
    int got = 0;
    while (fgets(line, sizeof(line), f)) {
        unsigned long v = 0;
        if (sscanf(line, "MemTotal: %lu kB", &v) == 1) {
            g_mem_total_kb = v ? v : 1;
            got |= 1;
        } else if (sscanf(line, "MemAvailable: %lu kB", &v) == 1) {
            g_mem_avail_kb = v;
            got |= 2;
        }
        if (got == 3) break;
    }
    fclose(f);
}

static int cmp_proc(const void* a, const void* b) {
    const ProcInfo* pa = (const ProcInfo*)a;
    const ProcInfo* pb = (const ProcInfo*)b;
    if (pb->rss_kb != pa->rss_kb) return (pb->rss_kb > pa->rss_kb) ? 1 : -1;
    return pa->pid - pb->pid;
}

// Parse /proc/<pid>/stat via raw openat/read/close (zero stdio malloc).
// Returns: 1 = user process recorded, 0 = kernel thread (PF_KTHREAD), -1 = unreadable/other.
static int scan_one_pid(int proc_fd, int pid, long page_kb) {
    char rel[32];
    snprintf(rel, sizeof(rel), "%d/stat", pid);
    int fd = openat(proc_fd, rel, O_RDONLY);
    if (fd < 0) return -1;
    char buf[512];
    ssize_t n = read(fd, buf, sizeof(buf) - 1);
    close(fd);
    if (n <= 0) return -1;
    buf[n] = '\0';

    char* lp = strchr(buf, '(');
    char* rp = strrchr(buf, ')');
    if (!lp || !rp || rp <= lp) return -1;

    // Fields after ')': state(3), ppid(4), ..., flags(9), ..., utime(14), stime(15), ..., rss(24)
    char st = '?';
    unsigned long long flags = 0, ut = 0, stt = 0;
    long rss_pages = 0;
    const char* p = rp + 2;
    int fld = 3;
    while (*p && fld <= 24) {
        if (fld == 3) st = *p;
        else if (fld == 9) flags = strtoull(p, NULL, 10);
        else if (fld == 14) ut = strtoull(p, NULL, 10);
        else if (fld == 15) stt = strtoull(p, NULL, 10);
        else if (fld == 24) rss_pages = strtol(p, NULL, 10);
        while (*p && *p != ' ') p++;
        while (*p == ' ') p++;
        fld++;
    }

    if (flags & PF_KTHREAD) return 0;

    unsigned long rss_kb = (rss_pages > 0) ? (unsigned long)(rss_pages * page_kb) : 0;
    if ((rss_kb > 0 || st == 'R') && g_nprocs < MAX_PROCS) {
        ProcInfo pi;
        memset(&pi, 0, sizeof(pi));
        pi.pid = pid;
        pi.state = st;
        pi.cpu_ticks = ut + stt;
        pi.rss_kb = rss_kb;
        size_t nlen = (size_t)(rp - lp - 1);
        if (nlen >= sizeof(pi.name)) nlen = sizeof(pi.name) - 1;
        memcpy(pi.name, lp + 1, nlen);
        pi.name[nlen] = '\0';
        g_procs[g_nprocs++] = pi;
        return 1;
    }
    return -1;
}

static void read_procs(void) {
    DIR* d = opendir("/proc");
    if (!d) return;
    int proc_fd = dirfd(d);
    g_nprocs = 0;

    long page_kb = sysconf(_SC_PAGESIZE) / 1024;
    if (page_kb <= 0) page_kb = 4;

    // Collect numeric PIDs in one fast getdents64 sweep (sorted ascending by Linux procfs)
    int total_pids = 0;
    struct dirent* de;
    while ((de = readdir(d)) != NULL && total_pids < MAX_PID_LIST) {
        if (!isdigit((unsigned char)de->d_name[0])) continue;
        g_pid_list[total_pids++] = atoi(de->d_name);
    }

    if (total_pids <= 512) {
        // Small-core system (1..64 CPUs): scan 100% of PIDs
        for (int i = 0; i < total_pids && g_nprocs < MAX_PROCS; ++i) {
            (void)scan_one_pid(proc_fd, g_pid_list[i], page_kb);
        }
    } else {
        // Many-core system (128..4096 CPUs with 1,000..20,000+ boot kernel threads):
        // Always check PID 1, then scan downward from highest PID (where all userspace processes live).
        // Stop once we enter the contiguous boot-time kernel thread block (64 consecutive PF_KTHREADs).
        if (total_pids > 0 && g_pid_list[0] == 1) {
            (void)scan_one_pid(proc_fd, 1, page_kb);
        }
        int consec_kthreads = 0;
        int scanned = 0;
        for (int i = total_pids - 1; i >= 0 && g_nprocs < MAX_PROCS && scanned < 384; --i) {
            if (g_pid_list[i] == 1) continue;
            int rc = scan_one_pid(proc_fd, g_pid_list[i], page_kb);
            scanned++;
            if (rc == 0) {
                consec_kthreads++;
                if (consec_kthreads >= 64 && g_nprocs > 0) break;
            } else if (rc == 1) {
                consec_kthreads = 0;
            }
        }
    }

    closedir(d);
    qsort(g_procs, (size_t)g_nprocs, sizeof(ProcInfo), cmp_proc);
}

static unsigned long rgb(unsigned r, unsigned g, unsigned b) {
    return ((r & 0xFFu) << 16) | ((g & 0xFFu) << 8) | (b & 0xFFu);
}

static unsigned long pct_color(double pct) {
    if (pct >= 80.0) return rgb(239, 68, 68);   // red
    if (pct >= 45.0) return rgb(245, 158, 11);  // amber
    return rgb(56, 189, 248);                   // cyan
}

static void draw_ui(Display* dpy, Window win, GC gc, int W, int H) {
    // Background
    XSetForeground(dpy, gc, rgb(13, 17, 23));
    XFillRectangle(dpy, win, gc, 0, 0, (unsigned)W, (unsigned)H);

    // Header strip
    XSetForeground(dpy, gc, rgb(22, 30, 46));
    XFillRectangle(dpy, win, gc, 0, 0, (unsigned)W, 30);
    XSetForeground(dpy, gc, rgb(56, 189, 248));
    char hdr[160];
    unsigned long used_mb  = (g_mem_total_kb > g_mem_avail_kb) ? (g_mem_total_kb - g_mem_avail_kb) / 1024 : 0;
    unsigned long total_mb = g_mem_total_kb / 1024;
    snprintf(hdr, sizeof(hdr), "gpuvm System Monitor  |  %d Virtual RV64GC Cores  |  CPU: %.1f%%  |  RAM: %lu / %lu MiB",
             g_ncpus, g_curr[0].pct, used_mb, total_mb);
    XDrawString(dpy, win, gc, 10, 20, hdr, (int)strlen(hdr));

    // Per-Core CPU Utilization Grid (<=16 cores: classic bars; >16 cores: compact many-core heatmap!)
    int y = 44;
    XSetForeground(dpy, gc, rgb(148, 163, 184));
    if (g_ncpus <= 16) {
        const char* s1 = "Per-Core RV64GC CPU Utilization";
        XDrawString(dpy, win, gc, 10, y, s1, (int)strlen(s1));
        y += 8;

        int cols = (g_ncpus <= 4) ? 2 : 4;
        int rows = (g_ncpus + cols - 1) / cols;
        int col_w = (W - 20) / cols;
        int bar_h = (rows <= 2) ? 20 : 16;

        for (int i = 0; i < g_ncpus; ++i) {
            int r = i / cols, c = i % cols;
            int bx = 10 + c * col_w;
            int by = y + r * (bar_h + 6);
            int bw = col_w - 8;

            XSetForeground(dpy, gc, rgb(26, 35, 51));
            XFillRectangle(dpy, win, gc, bx, by, (unsigned)bw, (unsigned)bar_h);

            double pct = g_curr[i + 1].pct;
            int fw = (int)((pct / 100.0) * bw);
            if (fw > 0) {
                XSetForeground(dpy, gc, pct_color(pct));
                XFillRectangle(dpy, win, gc, bx, by, (unsigned)fw, (unsigned)bar_h);
            }
            XSetForeground(dpy, gc, rgb(51, 65, 85));
            XDrawRectangle(dpy, win, gc, bx, by, (unsigned)(bw - 1), (unsigned)(bar_h - 1));

            char lbl[32];
            snprintf(lbl, sizeof(lbl), "C%d %3.0f%%", i, pct);
            XSetForeground(dpy, gc, rgb(241, 245, 249));
            XDrawString(dpy, win, gc, bx + 5, by + bar_h - 4, lbl, (int)strlen(lbl));
        }
        y += rows * (bar_h + 6) + 10;
    } else {
        int active = 0, peak_id = 0;
        double peak_pct = 0.0;
        for (int i = 0; i < g_ncpus; ++i) {
            double p = g_curr[i + 1].pct;
            if (p >= 1.0) active++;
            if (p > peak_pct) { peak_pct = p; peak_id = i; }
        }
        char s1[128];
        snprintf(s1, sizeof(s1), "Many-Core Heatmap (%d cores | Active: %d | Peak C%d: %.0f%%)",
                 g_ncpus, active, peak_id, peak_pct);
        XDrawString(dpy, win, gc, 10, y, s1, (int)strlen(s1));
        y += 8;

        int grid_w = W - 20;
        int cols = (g_ncpus <= 64) ? 16 : (g_ncpus <= 256 ? 32 : (g_ncpus <= 1024 ? 64 : 128));
        int rows = (g_ncpus + cols - 1) / cols;
        int cw = grid_w / cols;
        if (cw < 2) cw = 2;
        int ch = (rows <= 4) ? 14 : (rows <= 8 ? 10 : (rows <= 16 ? 5 : 3));
        int gap = (cw >= 5 && ch >= 5) ? 1 : 0;

        XSetForeground(dpy, gc, rgb(26, 35, 51));
        XFillRectangle(dpy, win, gc, 10, y, (unsigned)(cols * cw), (unsigned)(rows * ch));

        // Batch active cells into 4 color buckets via XFillRectangles (<=4 X11 calls instead of 4,096!)
        static XRectangle rects[4][MAX_MON_CPUS];
        int rcnt[4] = {0, 0, 0, 0};
        const unsigned long bcols[4] = {
            rgb(30, 80, 120),   // 1..10%
            rgb(56, 189, 248),  // 10..45%
            rgb(245, 158, 11),  // 45..80%
            rgb(239, 68, 68)    // >=80%
        };
        for (int i = 0; i < g_ncpus; ++i) {
            double p = g_curr[i + 1].pct;
            int b = (p >= 80.0) ? 3 : (p >= 45.0 ? 2 : (p >= 10.0 ? 1 : (p >= 1.0 ? 0 : -1)));
            if (b >= 0) {
                int r = i / cols, c = i % cols;
                XRectangle* xr = &rects[b][rcnt[b]++];
                xr->x = (short)(10 + c * cw);
                xr->y = (short)(y + r * ch);
                xr->width  = (unsigned short)(cw - gap);
                xr->height = (unsigned short)(ch - gap);
            }
        }
        for (int b = 0; b < 4; ++b) {
            if (rcnt[b] > 0) {
                XSetForeground(dpy, gc, bcols[b]);
                XFillRectangles(dpy, win, gc, rects[b], rcnt[b]);
            }
        }
        y += rows * ch + 10;
    }

    // Aggregate CPU History Graph + Memory Bar
    int gh = 68;
    int gw = W - 20;
    XSetForeground(dpy, gc, rgb(17, 24, 39));
    XFillRectangle(dpy, win, gc, 10, y, (unsigned)gw, (unsigned)gh);
    XSetForeground(dpy, gc, rgb(38, 50, 72));
    XDrawRectangle(dpy, win, gc, 10, y, (unsigned)(gw - 1), (unsigned)(gh - 1));
    XDrawLine(dpy, win, gc, 10, y + gh / 2, 10 + gw - 1, y + gh / 2);

    XSetForeground(dpy, gc, rgb(34, 197, 94));
    for (int i = 1; i < HIST_LEN; ++i) {
        int i0 = (g_hist_pos + i - 1) % HIST_LEN;
        int i1 = (g_hist_pos + i) % HIST_LEN;
        int x0 = 12 + (i - 1) * (gw - 4) / (HIST_LEN - 1);
        int x1 = 12 + i * (gw - 4) / (HIST_LEN - 1);
        int y0 = y + gh - 2 - (int)((g_hist[i0] / 100.0) * (gh - 6));
        int y1 = y + gh - 2 - (int)((g_hist[i1] / 100.0) * (gh - 6));
        XDrawLine(dpy, win, gc, x0, y0, x1, y1);
    }
    XSetForeground(dpy, gc, rgb(148, 163, 184));
    const char* glbl = "Aggregate CPU History (%)";
    XDrawString(dpy, win, gc, 16, y + 14, glbl, (int)strlen(glbl));
    y += gh + 10;

    // Memory bar
    int mh = 18;
    double mem_pct = 100.0 * (double)used_mb / (double)(total_mb ? total_mb : 1);
    XSetForeground(dpy, gc, rgb(26, 35, 51));
    XFillRectangle(dpy, win, gc, 10, y, (unsigned)gw, (unsigned)mh);
    XSetForeground(dpy, gc, rgb(139, 92, 246));
    XFillRectangle(dpy, win, gc, 10, y, (unsigned)((mem_pct / 100.0) * gw), (unsigned)mh);
    XSetForeground(dpy, gc, rgb(241, 245, 249));
    char mlbl[96];
    snprintf(mlbl, sizeof(mlbl), "VRAM Guest RAM: %lu / %lu MiB (%.1f%%)", used_mb, total_mb, mem_pct);
    XDrawString(dpy, win, gc, 16, y + 13, mlbl, (int)strlen(mlbl));
    y += mh + 16;

    // Top Processes Task Manager Table
    XSetForeground(dpy, gc, rgb(56, 189, 248));
    const char* thdr = "  PID   ST    RSS (MiB)   PROCESS";
    XDrawString(dpy, win, gc, 10, y, thdr, (int)strlen(thdr));
    y += 6;
    XSetForeground(dpy, gc, rgb(38, 50, 72));
    XDrawLine(dpy, win, gc, 10, y, W - 10, y);
    y += 14;

    for (int i = 0; i < g_nprocs && y < H - 8; ++i) {
        char row[128];
        snprintf(row, sizeof(row), "%5d    %c    %7.1f     %s",
                 g_procs[i].pid, g_procs[i].state, g_procs[i].rss_kb / 1024.0, g_procs[i].name);
        XSetForeground(dpy, gc, (i % 2 == 0) ? rgb(226, 232, 240) : rgb(148, 163, 184));
        XDrawString(dpy, win, gc, 10, y, row, (int)strlen(row));
        y += 15;
    }
    XFlush(dpy);
}

int main(int argc, char** argv) {
    int win_x = 460, win_y = 34, win_w = 545, win_h = 390;
    if (argc >= 5) {
        win_w = atoi(argv[1]); win_h = atoi(argv[2]);
        win_x = atoi(argv[3]); win_y = atoi(argv[4]);
    }

    Display* dpy = XOpenDisplay(NULL);
    if (!dpy) { fprintf(stderr, "gpuvm-sysmon: cannot open DISPLAY\n"); return 1; }
    int scr = DefaultScreen(dpy);
    Window win = XCreateSimpleWindow(dpy, RootWindow(dpy, scr),
                                     win_x, win_y, (unsigned)win_w, (unsigned)win_h,
                                     1, rgb(56, 189, 248), rgb(13, 17, 23));
    XStoreName(dpy, win, "Task Manager & System Monitor — gpuvm");
    XSelectInput(dpy, win, ExposureMask | StructureNotifyMask | KeyPressMask);
    XMapWindow(dpy, win);

    GC gc = XCreateGC(dpy, win, 0, NULL);
    Font fn = XLoadFont(dpy, "fixed");
    if (fn) XSetFont(dpy, gc, fn);

    long onln = sysconf(_SC_NPROCESSORS_ONLN);
    if (onln > 0 && onln <= MAX_MON_CPUS) g_ncpus = (int)onln;

    // Instant first paint (<0.1s even at 2048..4096 vCPUs!) before reading /proc/stat
    read_mem_stats();
    read_procs();
    draw_ui(dpy, win, gc, win_w, win_h);

    read_cpu_stats();
    draw_ui(dpy, win, gc, win_w, win_h);

    int xfd = ConnectionNumber(dpy);
    int cur_w = win_w, cur_h = win_h;

    for (;;) {
        while (XPending(dpy)) {
            XEvent ev;
            XNextEvent(dpy, &ev);
            if (ev.type == ConfigureNotify) {
                cur_w = ev.xconfigure.width;
                cur_h = ev.xconfigure.height;
            } else if (ev.type == Expose) {
                draw_ui(dpy, win, gc, cur_w, cur_h);
            }
        }
        fd_set rfds;
        FD_ZERO(&rfds);
        FD_SET(xfd, &rfds);
        struct timeval tv = { (g_ncpus > 64) ? 2 : 1, 0 };
        int r = select(xfd + 1, &rfds, NULL, NULL, &tv);
        if (r == 0) {
            read_cpu_stats();
            read_mem_stats();
            read_procs();
            draw_ui(dpy, win, gc, cur_w, cur_h);
        }
    }
    return 0;
}
