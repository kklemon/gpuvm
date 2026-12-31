// xkbcomp_fast: Zero-fork precompiled XKB keymap accelerator for gpuvm X.Org
// Intercepts Xorg's default evdev/pc105/us AND core-keyboard xfree86/pc105/us
// `-xkm - <out.xkm>` invocations and copies the exact matching prebuilt `.xkm`
// directly via raw read/write syscalls (<0.1 ms, zero subshells/forks).
// Any custom layout, non-stdin source, or non-.xkm target transparently execs
// /usr/bin/xkbcomp.real with the buffered stdin intact.
#include <errno.h>
#include <fcntl.h>
#include <string.h>
#include <sys/stat.h>
#include <sys/types.h>
#include <unistd.h>

#define REAL_XKBCOMP       "/usr/bin/xkbcomp.real"
#define CACHE_EVDEV_XKM    "/var/lib/xkb/prebuilt-default.xkm"
#define CACHE_EVDEV_FB     "/etc/X11/gpuvm-evdev-us.xkm"
#define CACHE_EVDEV_KEY    "/var/lib/xkb/prebuilt-default.key"
#define CACHE_XFREE86_XKM  "/var/lib/xkb/prebuilt-xfree86.xkm"
#define CACHE_XFREE86_KEY  "/var/lib/xkb/prebuilt-xfree86.key"

static int ends_with(const char *s, const char *suf) {
    size_t sl = strlen(s);
    size_t fl = strlen(suf);
    return (sl >= fl) && (memcmp(s + sl - fl, suf, fl) == 0);
}

static ssize_t read_all(int fd, char *buf, size_t cap) {
    size_t total = 0;
    while (total < cap) {
        ssize_t n = read(fd, buf + total, cap - total);
        if (n < 0) {
            if (errno == EINTR) continue;
            return -1;
        }
        if (n == 0) break;
        total += (size_t)n;
    }
    return (ssize_t)total;
}

static int write_all(int fd, const char *buf, size_t len) {
    size_t off = 0;
    while (off < len) {
        ssize_t n = write(fd, buf + off, len - off);
        if (n < 0) {
            if (errno == EINTR) continue;
            return -1;
        }
        off += (size_t)n;
    }
    return 0;
}

static size_t trim_end(const char *buf, size_t len) {
    while (len > 0 && (buf[len - 1] == '\n' || buf[len - 1] == '\r' ||
                       buf[len - 1] == ' ' || buf[len - 1] == '\t')) {
        len--;
    }
    return len;
}

static int match_key_file(const char *key_path, const char *buf, size_t len) {
    int kfd = open(key_path, O_RDONLY);
    if (kfd < 0) return 0;
    char kbuf[4096];
    ssize_t kn = read_all(kfd, kbuf, sizeof(kbuf) - 1);
    close(kfd);
    if (kn <= 0) return 0;
    size_t t1 = trim_end(buf, len);
    size_t t2 = trim_end(kbuf, (size_t)kn);
    return (t1 == t2 && memcmp(buf, kbuf, t1) == 0);
}

static const char *match_prebuilt_xkm(const char *buf, size_t len) {
    if (len == 0 || len >= 4096) return NULL;

    // 1. Exact keyfile matches (fastest & strictest)
    if (match_key_file(CACHE_EVDEV_KEY, buf, len)) {
        if (access(CACHE_EVDEV_XKM, R_OK) == 0) return CACHE_EVDEV_XKM;
        if (access(CACHE_EVDEV_FB, R_OK) == 0) return CACHE_EVDEV_FB;
    }
    if (match_key_file(CACHE_XFREE86_KEY, buf, len)) {
        if (access(CACHE_XFREE86_XKM, R_OK) == 0) return CACHE_XFREE86_XKM;
    }

    // 2. Structural match for standard Xorg default pc105/us keymaps
    if (!strstr(buf, "xkb_keymap")) return NULL;
    if (!strstr(buf, "include \"complete\"")) return NULL;

    const char *sym = strstr(buf, "xkb_symbols");
    if (!sym) return NULL;
    const char *inc = strstr(sym, "include \"");
    if (!inc) return NULL;
    inc += 9;
    const char *endq = strchr(inc, '"');
    if (!endq) return NULL;
    size_t slen = (size_t)(endq - inc);

    if (strstr(buf, "include \"xfree86+aliases(qwerty)\"") ||
        strstr(buf, "include \"xfree86\"")) {
        if ((slen == 17 && memcmp(inc, "pc+us+inet(pc105)", 17) == 0) ||
            (slen == 5  && memcmp(inc, "pc+us", 5) == 0)) {
            if (access(CACHE_XFREE86_XKM, R_OK) == 0) return CACHE_XFREE86_XKM;
        }
    }

    if (strstr(buf, "include \"evdev") || strstr(buf, "include \"base")) {
        if ((slen == 17 && memcmp(inc, "pc+us+inet(evdev)", 17) == 0) ||
            (slen == 5  && memcmp(inc, "pc+us", 5) == 0) ||
            (slen == 17 && memcmp(inc, "pc+us+inet(pc105)", 17) == 0) ||
            (slen >= 28 && memcmp(inc, "pc+us+inet(evdev)+terminate(", 28) == 0)) {
            if (access(CACHE_EVDEV_XKM, R_OK) == 0) return CACHE_EVDEV_XKM;
            if (access(CACHE_EVDEV_FB, R_OK) == 0) return CACHE_EVDEV_FB;
        }
    }

    return NULL;
}

static int copy_file(const char *src, const char *dst) {
    int sfd = open(src, O_RDONLY);
    if (sfd < 0) return -1;
    int dfd = open(dst, O_WRONLY | O_CREAT | O_TRUNC, 0644);
    if (dfd < 0) {
        close(sfd);
        return -1;
    }
    char buf[32768];
    for (;;) {
        ssize_t n = read(sfd, buf, sizeof(buf));
        if (n < 0) {
            if (errno == EINTR) continue;
            close(sfd);
            close(dfd);
            return -1;
        }
        if (n == 0) break;
        if (write_all(dfd, buf, (size_t)n) != 0) {
            close(sfd);
            close(dfd);
            return -1;
        }
    }
    close(sfd);
    close(dfd);
    return 0;
}

int main(int argc, char **argv) {
    int want_xkm = 0;
    int stdin_src = 0;
    const char *out_path = NULL;

    for (int i = 1; i < argc; ++i) {
        if (strcmp(argv[i], "-xkm") == 0) {
            want_xkm = 1;
        } else if (strcmp(argv[i], "-") == 0) {
            stdin_src = 1;
        }
        out_path = argv[i];
    }

    if (want_xkm && stdin_src && out_path && ends_with(out_path, ".xkm")) {
        char stdin_buf[8192];
        ssize_t n = read_all(STDIN_FILENO, stdin_buf, sizeof(stdin_buf) - 1);
        if (n >= 0 && n < (ssize_t)(sizeof(stdin_buf) - 1)) {
            stdin_buf[n] = '\0';
            const char *cached_xkm = match_prebuilt_xkm(stdin_buf, (size_t)n);
            if (cached_xkm && copy_file(cached_xkm, out_path) == 0) {
                return 0;
            }
            // Non-matching stdin: replay buffered stdin into pipe (<= 8 KB fits in 64 KB pipe buffer without blocking!)
            int pfd[2];
            if (pipe(pfd) == 0) {
                if (n > 0) (void)write_all(pfd[1], stdin_buf, (size_t)n);
                close(pfd[1]);
                dup2(pfd[0], STDIN_FILENO);
                close(pfd[0]);
            }
        } else if (n == (ssize_t)(sizeof(stdin_buf) - 1)) {
            int pfd[2];
            if (pipe(pfd) == 0) {
                pid_t pid = fork();
                if (pid == 0) {
                    close(pfd[0]);
                    (void)write_all(pfd[1], stdin_buf, (size_t)n);
                    char tmp[4096];
                    ssize_t r;
                    while ((r = read(STDIN_FILENO, tmp, sizeof(tmp))) > 0) {
                        if (write_all(pfd[1], tmp, (size_t)r) != 0) break;
                    }
                    close(pfd[1]);
                    _exit(0);
                }
                close(pfd[1]);
                dup2(pfd[0], STDIN_FILENO);
                close(pfd[0]);
            }
        }
    }

    execv(REAL_XKBCOMP, argv);
    return 127;
}
