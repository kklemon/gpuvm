// gpuvm-panel: Instant-launch native X11 Top App Bar & Taskbar for gpuvm Desktop
// Clickable app launchers + live multi-core CPU/RAM status + clock (0.1s launch!)
#include <X11/Xlib.h>
#include <X11/Xatom.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>
#include <time.h>
#include <sys/select.h>
#include <signal.h>

typedef struct {
    const char* label;
    const char* cmd;
    int x, w;
} AppBtn;

static AppBtn g_btns[] = {
    { "Apps",      "xterm -geometry 80x24 -bg '#0d1117' -fg '#e6edf3' -fn fixed &", 8,   52 },
    { "Terminal",  "xterm -geometry 80x24 -bg '#0d1117' -fg '#e6edf3' -fn fixed &", 66,  72 },
    { "Task Mgr",  "/usr/local/bin/gpuvm-sysmon 540 390 464 38 &",                 144, 72 },
    { "htop",      "xterm -geometry 80x26 -bg '#0d1117' -fg '#e6edf3' -fn fixed -T 'htop - All RV64GC Cores' -e htop &", 222, 48 },
    { "Calc",      "xcalc &",                                                      276, 48 },
    { "Eyes",      "xeyes -geometry 140x95 &",                                     330, 48 },
    { "Clock",     "xclock -norender -geometry 150x150 -bg '#1e293b' -fg '#38bdf8' -hd '#fbbf24' -hl '#38bdf8' &", 384, 52 },
};
static const int N_BTNS = (int)(sizeof(g_btns) / sizeof(g_btns[0]));

static unsigned long g_prev_busy = 0, g_prev_tot = 0;
static double g_cpu_pct = 0.0;
static int g_ncpus = 1;
static unsigned long g_mem_used = 0, g_mem_tot = 1;

static unsigned long rgb(unsigned r, unsigned g, unsigned b) {
    return ((r & 0xFFu) << 16) | ((g & 0xFFu) << 8) | (b & 0xFFu);
}

static void poll_sys(void) {
    FILE* f = fopen("/proc/stat", "r");
    if (f) {
        char line[256];
        // Only read aggregate line 1 ("cpu ..."): avoids generating/parsing 2049 lines on 2048-vCPU boots!
        if (fgets(line, sizeof(line), f)) {
            unsigned long long u=0, ni=0, s=0, id=0, io=0, iq=0, si=0, st=0;
            if (sscanf(line, "cpu %llu %llu %llu %llu %llu %llu %llu %llu",
                       &u, &ni, &s, &id, &io, &iq, &si, &st) >= 4) {
                unsigned long b = (unsigned long)(u + ni + s + iq + si + st);
                unsigned long t = b + (unsigned long)(id + io);
                if (t > g_prev_tot) {
                    g_cpu_pct = 100.0 * (double)(b - g_prev_busy) / (double)(t - g_prev_tot);
                    if (g_cpu_pct > 100.0) g_cpu_pct = 100.0;
                }
                g_prev_busy = b; g_prev_tot = t;
            }
        }
        fclose(f);
    }
    f = fopen("/proc/meminfo", "r");
    if (f) {
        char line[256];
        unsigned long tot = 1, avail = 0;
        int got = 0;
        while (fgets(line, sizeof(line), f)) {
            unsigned long v = 0;
            if (sscanf(line, "MemTotal: %lu kB", &v) == 1) { tot = v ? v : 1; got |= 1; }
            else if (sscanf(line, "MemAvailable: %lu kB", &v) == 1) { avail = v; got |= 2; }
            if (got == 3) break;
        }
        g_mem_tot  = tot / 1024;
        g_mem_used = (tot > avail) ? (tot - avail) / 1024 : 0;
        fclose(f);
    }
}

static void draw_bar(Display* dpy, Window win, GC gc, int W, int H, int hover_idx) {
    XSetForeground(dpy, gc, rgb(17, 24, 39));
    XFillRectangle(dpy, win, gc, 0, 0, (unsigned)W, (unsigned)H);
    XSetForeground(dpy, gc, rgb(38, 50, 72));
    XDrawLine(dpy, win, gc, 0, H - 1, W, H - 1);

    for (int i = 0; i < N_BTNS; ++i) {
        int bg = (i == 0) ? (int)rgb(14, 116, 144)
               : (i == hover_idx ? (int)rgb(38, 56, 84) : (int)rgb(26, 35, 51));
        XSetForeground(dpy, gc, (unsigned long)bg);
        XFillRectangle(dpy, win, gc, g_btns[i].x, 4, (unsigned)g_btns[i].w, (unsigned)(H - 8));
        XSetForeground(dpy, gc, (i == 0 || i == hover_idx) ? rgb(56, 189, 248) : rgb(51, 65, 85));
        XDrawRectangle(dpy, win, gc, g_btns[i].x, 4, (unsigned)(g_btns[i].w - 1), (unsigned)(H - 9));
        XSetForeground(dpy, gc, rgb(241, 245, 249));
        XDrawString(dpy, win, gc, g_btns[i].x + 8, 18, g_btns[i].label, (int)strlen(g_btns[i].label));
    }

    // Right side: Live GPU VM core/RAM pill + UTC Clock
    time_t now = time(NULL);
    struct tm* tm = localtime(&now);
    char right[128];
    snprintf(right, sizeof(right), "RV64GC %dc | CPU %3.0f%% | RAM %lu/%luM | %02d:%02d:%02d",
             g_ncpus, g_cpu_pct, g_mem_used, g_mem_tot,
             tm ? tm->tm_hour : 0, tm ? tm->tm_min : 0, tm ? tm->tm_sec : 0);
    int rlen = (int)strlen(right);
    int rx = W - rlen * 6 - 14;
    if (rx < 450) rx = 450;
    XSetForeground(dpy, gc, rgb(56, 189, 248));
    XDrawString(dpy, win, gc, rx, 18, right, rlen);
    XFlush(dpy);
}

int main(void) {
    signal(SIGCHLD, SIG_IGN);
    long n = sysconf(_SC_NPROCESSORS_ONLN);
    if (n > 0) g_ncpus = (int)n;
    Display* dpy = XOpenDisplay(NULL);
    if (!dpy) return 1;
    int scr = DefaultScreen(dpy);
    Window root = RootWindow(dpy, scr);

    // Paint desktop root background (#0f172a) directly (eliminates separate xsetroot process!)
    XSetWindowBackground(dpy, root, rgb(0x0f, 0x17, 0x2a));
    XClearWindow(dpy, root);

    int W = DisplayWidth(dpy, scr);
    int H = 28;

    XSetWindowAttributes swa;
    swa.override_redirect = False;
    swa.background_pixel = rgb(17, 24, 39);
    Window win = XCreateWindow(dpy, root, 0, 0, (unsigned)W, (unsigned)H,
                               0, CopyFromParent, InputOutput, CopyFromParent,
                               CWBackPixel | CWOverrideRedirect, &swa);

    // Hint Openbox that this is a top Dock panel with strut reservation!
    Atom wt = XInternAtom(dpy, "_NET_WM_WINDOW_TYPE", False);
    Atom wd = XInternAtom(dpy, "_NET_WM_WINDOW_TYPE_DOCK", False);
    XChangeProperty(dpy, win, wt, XA_ATOM, 32, PropModeReplace, (unsigned char*)&wd, 1);

    Atom st = XInternAtom(dpy, "_NET_WM_STRUT", False);
    long strut[4] = { 0, 0, H, 0 };
    XChangeProperty(dpy, win, st, XA_CARDINAL, 32, PropModeReplace, (unsigned char*)strut, 4);

    XSelectInput(dpy, win, ExposureMask | ButtonPressMask | PointerMotionMask | LeaveWindowMask);
    XMapWindow(dpy, win);

    GC gc = XCreateGC(dpy, win, 0, NULL);
    Font fn = XLoadFont(dpy, "fixed");
    if (fn) XSetFont(dpy, gc, fn);

    poll_sys();
    int hover = -1;
    int xfd = ConnectionNumber(dpy);

    for (;;) {
        while (XPending(dpy)) {
            XEvent ev;
            XNextEvent(dpy, &ev);
            if (ev.type == Expose) {
                draw_bar(dpy, win, gc, W, H, hover);
            } else if (ev.type == MotionNotify) {
                int nh = -1;
                for (int i = 0; i < N_BTNS; ++i) {
                    if (ev.xmotion.x >= g_btns[i].x && ev.xmotion.x <= g_btns[i].x + g_btns[i].w) { nh = i; break; }
                }
                if (nh != hover) { hover = nh; draw_bar(dpy, win, gc, W, H, hover); }
            } else if (ev.type == LeaveNotify) {
                if (hover != -1) { hover = -1; draw_bar(dpy, win, gc, W, H, hover); }
            } else if (ev.type == ButtonPress && ev.xbutton.button == 1) {
                for (int i = 0; i < N_BTNS; ++i) {
                    if (ev.xbutton.x >= g_btns[i].x && ev.xbutton.x <= g_btns[i].x + g_btns[i].w) {
                        int rc = system(g_btns[i].cmd);
                        (void)rc;
                        break;
                    }
                }
            }
        }
        fd_set rfds;
        FD_ZERO(&rfds);
        FD_SET(xfd, &rfds);
        struct timeval tv = {1, 0};
        if (select(xfd + 1, &rfds, NULL, NULL, &tv) == 0) {
            poll_sys();
            draw_bar(dpy, win, gc, W, H, hover);
        }
    }
    return 0;
}
