#!/usr/bin/env python3
"""
High-density CUDA hypervisor stress & concurrency test suite for build/gpuvmd:
  0. Golden snapshot preparation (16c/1024 MiB server + desktop seeds in /dev/shm)
  1. 15-VM simultaneous thundering-herd launch on 1x 24 GB RTX 3090 (240 emulated cores)
     + 15 parallel WebSocket sessions driving concurrent compute + CoW disk writes
  2. NVENC session pool saturation (--max-nvenc 2, 3 Desktop VMs, 4 concurrent viewers)
     + automatic lossless 0x05 PNG fallback + lazy release & re-acquisition
  3. Duplicate vm_id thundering-herd race (12 parallel POST -> 1x 201, 11x 409)
     + concurrent /flush-cow, /snapshot, /frame.png, /uart, /ws, and DELETE collision
  4. VRAM OOM graceful rejection + rollback + canary liveness
     + 20 rapid churn iterations (batches of 4 concurrent VMs with CoW writes & abrupt TCP/WS drops)
     + zero-leak audit on /proc/<pid>/fd (<= +2) and vram_free_bytes (<= 16 MiB)
"""

import base64
import concurrent.futures
import hashlib
import json
import os
import re
import shutil
import socket
import struct
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request

PORT = 19092
BASE = f"http://127.0.0.1:{PORT}"
STAGE_DIR = f"/dev/shm/gpuvmd_stress_{os.getpid()}"
KERNEL = "/gpuvm/images/Image"
GOLDEN = "/gpuvm/images/ubuntu-riscv64.img"
NVENC_IDLE_SEC = 3.0


def http_req(method, path, body=None, timeout=90):
    url = BASE + path
    data = json.dumps(body).encode("utf-8") if body is not None else None
    headers = {"Content-Type": "application/json"} if data is not None else {}
    req = urllib.request.Request(url, data=data, headers=headers, method=method)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            raw = resp.read()
            ctype = resp.headers.get("Content-Type", "")
            if "application/json" in ctype:
                return resp.status, json.loads(raw.decode("utf-8"))
            return resp.status, raw
    except urllib.error.HTTPError as e:
        raw = e.read()
        try:
            return e.code, json.loads(raw.decode("utf-8"))
        except Exception:
            return e.code, raw


class MiniWS:
    """Minimal pure-Python RFC 6455 WebSocket client."""

    def __init__(self, host, port, path, timeout=15.0):
        self.sock = socket.create_connection((host, port), timeout=timeout)
        self.sock.settimeout(timeout)
        key = base64.b64encode(os.urandom(16)).decode("ascii")
        req = (
            f"GET {path} HTTP/1.1\r\n"
            f"Host: {host}:{port}\r\n"
            f"Upgrade: websocket\r\n"
            f"Connection: Upgrade\r\n"
            f"Sec-WebSocket-Key: {key}\r\n"
            f"Sec-WebSocket-Version: 13\r\n\r\n"
        )
        self.sock.sendall(req.encode("ascii"))
        resp = b""
        while b"\r\n\r\n" not in resp:
            chunk = self.sock.recv(4096)
            if not chunk:
                raise RuntimeError("WS handshake closed")
            resp += chunk
        hdr, extra = resp.split(b"\r\n\r\n", 1)
        status_line = hdr.split(b"\r\n", 1)[0].decode("latin1")
        if " 101 " not in status_line:
            raise RuntimeError(f"WS handshake failed: {status_line}")
        exp = base64.b64encode(
            hashlib.sha1((key + "258EAFA5-E914-47DA-95CA-C5AB0DC85B11").encode()).digest()
        ).decode()
        if exp.encode() not in hdr:
            raise RuntimeError("WS Sec-WebSocket-Accept mismatch")
        self.buf = bytearray(extra)

    def _recv_exact(self, n):
        while len(self.buf) < n:
            chunk = self.sock.recv(65536)
            if not chunk:
                raise EOFError("WS closed")
            self.buf.extend(chunk)
        out = bytes(self.buf[:n])
        del self.buf[:n]
        return out

    def send_text(self, text):
        payload = text.encode("utf-8")
        mask = os.urandom(4)
        hdr = bytearray([0x81])
        plen = len(payload)
        if plen <= 125:
            hdr.append(0x80 | plen)
        elif plen <= 65535:
            hdr.append(0x80 | 126)
            hdr.extend(struct.pack("!H", plen))
        else:
            hdr.append(0x80 | 127)
            hdr.extend(struct.pack("!Q", plen))
        hdr.extend(mask)
        masked = bytes(b ^ mask[i & 3] for i, b in enumerate(payload))
        self.sock.sendall(bytes(hdr) + masked)

    def recv_frame(self):
        h2 = self._recv_exact(2)
        opcode = h2[0] & 0x0F
        masked = (h2[1] & 0x80) != 0
        plen = h2[1] & 0x7F
        if plen == 126:
            plen = struct.unpack("!H", self._recv_exact(2))[0]
        elif plen == 127:
            plen = struct.unpack("!Q", self._recv_exact(8))[0]
        mask = self._recv_exact(4) if masked else b""
        data = self._recv_exact(plen)
        if masked:
            data = bytes(b ^ mask[i & 3] for i, b in enumerate(data))
        return opcode, data

    def abrupt_reset(self):
        """Force immediate TCP RST without graceful FIN/WS-Close."""
        try:
            self.sock.setsockopt(socket.SOL_SOCKET, socket.SO_LINGER, struct.pack("ii", 1, 0))
        except Exception:
            pass
        try:
            self.sock.close()
        except Exception:
            pass

    def close(self):
        try:
            self.sock.close()
        except Exception:
            pass


def count_open_fds(pid):
    return len(os.listdir(f"/proc/{pid}/fd"))


def percentile(vals, p):
    if not vals:
        return 0.0
    s = sorted(vals)
    idx = (len(s) - 1) * (p / 100.0)
    lo = int(idx)
    hi = min(lo + 1, len(s) - 1)
    frac = idx - lo
    return s[lo] * (1.0 - frac) + s[hi] * frac


def wait_uart_contains(vm_id, needle, timeout=90.0):
    t0 = time.time()
    while time.time() - t0 < timeout:
        code, res = http_req("GET", f"/v1/vms/{vm_id}/uart", timeout=15)
        if code == 200:
            con = res.get("console", "")
            if needle in con:
                return con
        time.sleep(0.3)
    code, res = http_req("GET", f"/v1/vms/{vm_id}/uart", timeout=15)
    tail = res.get("console", "")[-800:] if code == 200 else str(res)
    raise AssertionError(f"Timeout waiting for {needle!r} on {vm_id}. Tail:\n{tail}")


def ensure_root_shell(vm_id, timeout=120.0):
    t0 = time.time()
    sent_user = False
    sent_pw = False
    sent_enter = False
    con = ""
    while time.time() - t0 < timeout:
        code, res = http_req("GET", f"/v1/vms/{vm_id}/uart", timeout=15)
        con = res.get("console", "") if code == 200 else ""
        tail = con[-400:]
        if (
            ("root@" in tail and ("# " in tail or ":~#" in tail or "/#" in tail))
            or "\n# " in tail
            or tail.endswith("# ")
            or tail.strip() == "#"
        ):
            return con
        if "login:" in tail and not sent_user:
            http_req("POST", f"/v1/vms/{vm_id}/uart", {"input": "root\n"})
            sent_user = True
        elif "Password:" in tail and not sent_pw:
            http_req("POST", f"/v1/vms/{vm_id}/uart", {"input": "root\n"})
            sent_pw = True
        elif (time.time() - t0 > 20.0) and not sent_enter and "systemd" in con:
            http_req("POST", f"/v1/vms/{vm_id}/uart", {"input": "\n"})
            sent_enter = True
        time.sleep(0.5)
    raise AssertionError(f"Could not reach root shell on {vm_id}. Tail:\n{con[-800:]}")


def run_guest_cmd(vm_id, cmd, marker, timeout=30.0):
    mid = len(marker) // 2
    p1, p2 = marker[:mid], marker[mid:]
    full = f"{cmd}; printf '\\n%s%s\\n' '{p1}' '{p2}'\n"
    http_req("POST", f"/v1/vms/{vm_id}/uart", {"input": full})
    return wait_uart_contains(vm_id, f"\n{marker}", timeout=timeout)


def prepare_golden_snapshots(stage_dir):
    srv_snap = os.path.join(stage_dir, "golden_16c_1g_server.snap")
    srv_cow = os.path.join(stage_dir, "golden_16c_1g_server.cow")
    dsk_snap = os.path.join(stage_dir, "golden_16c_1g_desktop.snap")
    dsk_cow = os.path.join(stage_dir, "golden_16c_1g_desktop.cow")

    if all(os.path.exists(p) for p in (srv_snap, srv_cow, dsk_snap, dsk_cow)):
        print("[0] Reusing existing golden snapshots in", stage_dir)
        return srv_snap, srv_cow, dsk_snap, dsk_cow

    print("[0] Generating 16c/1024 MiB server + desktop golden snapshots in parallel...")
    t0 = time.time()

    def build_seed(vm_id, mode, cow_path, snap_path):
        payload = {
            "vm_id": vm_id,
            "mode": mode,
            "cpus": 16,
            "ram_mib": 1024,
            "golden_image_id": "ubuntu-2404",
            "cow_path": cow_path,
            "logical_disk_gib": 5,
            "cow_vram_mib": 64,
            "kernel_path": KERNEL,
            "cmdline": "console=ttyS0 earlycon=sbi root=/dev/vda rw loglevel=7",
        }
        if mode == "desktop":
            payload["fb_width"] = 640
            payload["fb_height"] = 360
        code, res = http_req("POST", "/v1/vms", payload, timeout=60)
        assert code == 201 and res.get("ok"), f"Seed {vm_id} failed: {code} {res}"
        ensure_root_shell(vm_id, timeout=120.0)
        # Warm Linux page cache (dd, sha256sum, libc) & CUBIN cache before saving golden snapshot
        run_guest_cmd(
            vm_id,
            "dd if=/dev/urandom bs=64K count=1 of=/tmp/warm.bin status=none && sha256sum /tmp/warm.bin && rm -f /tmp/warm.bin && sync",
            f"SEED_{mode.upper()}_READY",
            timeout=45.0,
        )
        code, sres = http_req("POST", f"/v1/vms/{vm_id}/snapshot", {"snapshot_path": snap_path}, timeout=60)
        assert code == 200 and sres.get("ok"), f"Seed snapshot {vm_id} failed: {code} {sres}"
        code, dres = http_req("DELETE", f"/v1/vms/{vm_id}?flush=1", timeout=60)
        assert code == 200 and dres.get("ok"), f"Seed delete {vm_id} failed: {code} {dres}"
        return sres["elapsed_ms"]

    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as ex:
        f_srv = ex.submit(build_seed, "seed-srv", "server", srv_cow, srv_snap)
        f_dsk = ex.submit(build_seed, "seed-dsk", "desktop", dsk_cow, dsk_snap)
        ms_srv = f_srv.result()
        ms_dsk = f_dsk.result()

    print(
        f"  [OK] Prepared server & desktop golden snapshots in {time.time() - t0:.1f}s "
        f"(snap save: server={ms_srv:.1f} ms, desktop={ms_dsk:.1f} ms)"
    )
    return srv_snap, srv_cow, dsk_snap, dsk_cow


def main():
    if os.path.exists(STAGE_DIR):
        shutil.rmtree(STAGE_DIR)
    os.makedirs(STAGE_DIR, exist_ok=True)

    daemon_log_path = os.path.join(STAGE_DIR, "gpuvmd_stress.log")
    daemon_log = open(daemon_log_path, "wb")
    env = os.environ.copy()
    env["GPUVMD_NVENC_IDLE_SEC"] = str(NVENC_IDLE_SEC)

    proc = subprocess.Popen(
        [
            "/gpuvm/build/gpuvmd",
            "--listen", f"127.0.0.1:{PORT}",
            "--data-dir", STAGE_DIR,
            "--max-nvenc", "2",
        ],
        stdout=daemon_log,
        stderr=daemon_log,
        env=env,
    )

    try:
        # Wait for /health
        for _ in range(60):
            try:
                code, h = http_req("GET", "/health", timeout=2)
                if code == 200 and h.get("ok"):
                    break
            except Exception:
                pass
            time.sleep(0.2)
        else:
            raise RuntimeError("gpuvmd failed to become healthy")

        print(
            f"[INIT] gpuvmd pid={proc.pid} | {h['gpu_name']} ({h['sm_arch']}, {h['sm_count']} SMs) | "
            f"VRAM free={h['vram_free_bytes']/1024**3:.2f}/{h['vram_total_bytes']/1024**3:.2f} GiB | "
            f"max_nvenc={h['nvenc_max_sessions']}"
        )
        assert h["nvenc_max_sessions"] == 2

        # Load shared RO golden image
        code, gi = http_req("POST", "/v1/golden-images", {"image_id": "ubuntu-2404", "path": GOLDEN}, timeout=60)
        assert code == 200 and gi.get("ok"), f"Golden image load failed: {code} {gi}"
        print(f"[INIT] Golden image loaded: {gi['size_bytes']/1024**2:.1f} MiB in {gi['load_ms']:.1f} ms")

        # 0. Prepare golden server & desktop snapshots
        srv_snap, srv_cow, dsk_snap, dsk_cow = prepare_golden_snapshots(STAGE_DIR)
        time.sleep(0.5)

        # =====================================================================
        # TEST 1: 15-VM Simultaneous Thundering-Herd Launch (240 Emulated Cores)
        # =====================================================================
        print("\n=== TEST 1: 15-VM Simultaneous Thundering-Herd Launch (12x server + 3x desktop, 240 cores) ===")
        vm_specs = []
        for i in range(12):
            vid = f"srv-{i:02d}"
            cpath = os.path.join(STAGE_DIR, f"{vid}.cow")
            shutil.copy2(srv_cow, cpath)
            vm_specs.append((i, vid, "server", cpath, srv_snap))
        for i in range(3):
            idx = 12 + i
            vid = f"desk-{i:02d}"
            cpath = os.path.join(STAGE_DIR, f"{vid}.cow")
            shutil.copy2(dsk_cow, cpath)
            vm_specs.append((idx, vid, "desktop", cpath, dsk_snap))

        barrier15 = threading.Barrier(len(vm_specs))
        launch_results = {}
        launch_lock = threading.Lock()

        def launch_one(spec):
            idx, vid, mode, cpath, spath = spec
            payload = {
                "vm_id": vid,
                "mode": mode,
                "cpus": 16,
                "ram_mib": 1024,
                "golden_image_id": "ubuntu-2404",
                "cow_path": cpath,
                "logical_disk_gib": 5,
                "cow_vram_mib": 32,
                "snapshot_path": spath,
            }
            barrier15.wait()
            t_req = time.time()
            code, res = http_req("POST", "/v1/vms", payload, timeout=60)
            http_ms = (time.time() - t_req) * 1000.0
            with launch_lock:
                launch_results[vid] = (code, res, http_ms)

        t_herd0 = time.time()
        threads = [threading.Thread(target=launch_one, args=(sp,)) for sp in vm_specs]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        herd_wall_ms = (time.time() - t_herd0) * 1000.0

        boot_ms_list = []
        http_ms_list = []
        for _, vid, _, _, _ in vm_specs:
            code, res, hms = launch_results[vid]
            assert code == 201 and res.get("ok"), f"Launch failed for {vid}: {code} {res}"
            boot_ms_list.append(float(res["boot_ms"]))
            http_ms_list.append(hms)

        _, h15 = http_req("GET", "/health")
        assert h15["active_vms"] == 15, f"Expected 15 active VMs, got {h15['active_vms']}"
        print(
            f"  [OK] All 15 VMs launched (201 Created, 0 errors) in {herd_wall_ms:.1f} ms wall-clock!\n"
            f"       daemon boot_ms : p50={percentile(boot_ms_list, 50):.1f} ms | "
            f"p95={percentile(boot_ms_list, 95):.1f} ms | max={max(boot_ms_list):.1f} ms\n"
            f"       HTTP roundtrip : p50={percentile(http_ms_list, 50):.1f} ms | "
            f"p95={percentile(http_ms_list, 95):.1f} ms | max={max(http_ms_list):.1f} ms\n"
            f"       VRAM free now  : {h15['vram_free_bytes']/1024**3:.2f} GiB (active_vms=15, 240 emulated cores)"
        )

        # Drive ALL 15 VMs simultaneously via 15 concurrent WebSocket sessions!
        print("  Driving all 15 VMs simultaneously via 15 concurrent WebSocket sessions...")
        ws_barrier = threading.Barrier(len(vm_specs))
        sha_results = {}
        sha_errors = []
        sha_lock = threading.Lock()

        def drive_ws(spec):
            idx, vid, mode, _, _ = spec
            ws = None
            try:
                ws = MiniWS("127.0.0.1", PORT, f"/v1/vms/{vid}/ws", timeout=45.0)
                op, data = ws.recv_frame()
                assert op == 0x01 and "hello" in data.decode("utf-8"), f"Bad hello on {vid}"
                ws.send_text(json.dumps({"type": "mode", "mode": "terminal"}))
                ws_barrier.wait()

                cmd = (
                    f"dd if=/dev/urandom bs=64K count=8 of=/root/file_{idx}.bin status=none && "
                    f"sha256sum /root/file_{idx}.bin && "
                    f"printf '\\n%s%s\\n' 'DO' 'NE_{idx}'\n"
                )
                ws.send_text(json.dumps({"type": "uart_in", "data": cmd}))

                buf = ""
                t_cmd0 = time.time()
                done_marker = f"\nDONE_{idx}"
                while time.time() - t_cmd0 < 45.0 and done_marker not in buf:
                    op, data = ws.recv_frame()
                    if op == 0x01:
                        msg = json.loads(data.decode("utf-8"))
                        if msg.get("type") == "uart":
                            buf += msg.get("data", "")

                elapsed = time.time() - t_cmd0
                assert done_marker in buf, f"Timeout on {vid} after {elapsed:.2f}s. Tail: {buf[-300:]!r}"
                m = re.search(rf"([0-9a-f]{{64}})\s+/root/file_{idx}\.bin", buf)
                assert m, f"Missing sha256sum output on {vid}. Buf: {buf[-400:]!r}"
                with sha_lock:
                    sha_results[vid] = (m.group(1), elapsed)
            except Exception as e:
                with sha_lock:
                    sha_errors.append((vid, str(e)))
            finally:
                if ws:
                    ws.close()

        t_ws_all0 = time.time()
        ws_threads = [threading.Thread(target=drive_ws, args=(sp,)) for sp in vm_specs]
        for t in ws_threads:
            t.start()

        # Check /health responsiveness WHILE all 15 VMs are executing!
        time.sleep(0.5)
        t_h0 = time.time()
        hcode, h_busy = http_req("GET", "/health", timeout=5)
        h_lat_ms = (time.time() - t_h0) * 1000.0
        assert hcode == 200 and h_busy["active_vms"] == 15

        for t in ws_threads:
            t.join()
        ws_all_sec = time.time() - t_ws_all0

        assert not sha_errors, f"15-VM parallel WS workload errors: {sha_errors}"
        assert len(sha_results) == 15
        distinct_hashes = {v[0] for v in sha_results.values()}
        assert len(distinct_hashes) == 15, f"Expected 15 distinct SHA-256 hashes, got {len(distinct_hashes)}"
        max_vm_sec = max(v[1] for v in sha_results.values())
        assert ws_all_sec < 45.0, f"15-VM parallel workload took {ws_all_sec:.2f}s (>= 45s limit)"
        print(
            f"  [OK] All 15 VMs completed dd(512KiB urandom)+sha256sum in parallel in {ws_all_sec:.2f}s "
            f"(max per-VM={max_vm_sec:.2f}s, 15/15 distinct SHA-256, /health latency={h_lat_ms:.1f} ms)!"
        )

        # =====================================================================
        # TEST 2: NVENC Pool Saturation (--max-nvenc 2, 3 Desktop VMs, 4 Viewers)
        # =====================================================================
        print("\n=== TEST 2: NVENC Pool Saturation (--max-nvenc 2, 3 Desktop VMs, 4 Concurrent Viewers) ===")
        v_d0_a = MiniWS("127.0.0.1", PORT, "/v1/vms/desk-00/ws", timeout=15.0)
        v_d0_b = MiniWS("127.0.0.1", PORT, "/v1/vms/desk-00/ws", timeout=15.0)
        v_d1 = MiniWS("127.0.0.1", PORT, "/v1/vms/desk-01/ws", timeout=15.0)
        v_d2 = None

        def recv_video_until(ws, want_h264, timeout=10.0):
            got_cfg = False
            got_au = False
            got_png = False
            t0 = time.time()
            while time.time() - t0 < timeout:
                op, data = ws.recv_frame()
                if op == 0x02 and len(data) > 2:
                    tag = data[0]
                    if tag == 0x01:
                        got_cfg = True
                    elif tag == 0x02:
                        got_au = True
                    elif tag == 0x05:
                        assert data[1:9] == b"\x89PNG\r\n\x1a\n", "Invalid PNG magic in 0x05 fallback frame!"
                        got_png = True
                if want_h264 and got_cfg and got_au:
                    return True, got_png
                if not want_h264 and got_png:
                    return False, True
            return (got_cfg and got_au), got_png

        try:
            # Consume hello & request webcodecs on desk-00 (2 viewers) and desk-01 (1 viewer)
            for ws in (v_d0_a, v_d0_b, v_d1):
                op, _ = ws.recv_frame()
                assert op == 0x01
                ws.send_text(json.dumps({"type": "mode", "mode": "webcodecs"}))

            with concurrent.futures.ThreadPoolExecutor(max_workers=3) as ex:
                f0a = ex.submit(recv_video_until, v_d0_a, True, 10.0)
                f0b = ex.submit(recv_video_until, v_d0_b, True, 10.0)
                f1 = ex.submit(recv_video_until, v_d1, True, 10.0)
                h0a, _ = f0a.result()
                h0b, _ = f0b.result()
                h1, _ = f1.result()
            assert h0a and h0b and h1, f"Expected H.264 on desk-00 & desk-01 (got {h0a}, {h0b}, {h1})"

            _, h_nv = http_req("GET", "/health")
            assert h_nv["nvenc_active_sessions"] == 2, f"Expected 2 active NVENC sessions, got {h_nv}"

            # Now connect 4th viewer on desk-02 requesting webcodecs -> pool saturated -> must get 0x05 PNG!
            v_d2 = MiniWS("127.0.0.1", PORT, "/v1/vms/desk-02/ws", timeout=15.0)
            op, _ = v_d2.recv_frame()
            assert op == 0x01
            v_d2.send_text(json.dumps({"type": "mode", "mode": "webcodecs"}))

            got_h264_d2, got_png_d2 = recv_video_until(v_d2, False, 10.0)
            assert not got_h264_d2 and got_png_d2, f"Expected 0x05 PNG fallback on desk-02 (h264={got_h264_d2}, png={got_png_d2})"

            _, h_nv_sat = http_req("GET", "/health")
            _, m_d2 = http_req("GET", "/v1/vms/desk-02")
            assert h_nv_sat["nvenc_active_sessions"] == 2, f"NVENC cap exceeded: {h_nv_sat}"
            assert m_d2["nvenc_active"] is False, f"Expected desk-02 nvenc_active=False under saturation, got {m_d2}"
            print(
                "  [OK] 4 concurrent viewers across 3 Desktop VMs: nvenc_active_sessions capped at 2/2, "
                "desk-00 (2 viewers) & desk-01 stream H.264 0x01/0x02, desk-02 fell back cleanly to 0x05 PNG!"
            )

            # Disconnect desk-01 viewer (and close desk-02 temporarily), wait for lazy release, reconnect desk-02!
            v_d1.close()
            v_d1 = None
            v_d2.close()
            v_d2 = None

            t_rel0 = time.time()
            while time.time() - t_rel0 < NVENC_IDLE_SEC + 5.0:
                _, h_rel = http_req("GET", "/health")
                if h_rel["nvenc_active_sessions"] == 1:
                    break
                time.sleep(0.25)
            _, h_rel = http_req("GET", "/health")
            assert h_rel["nvenc_active_sessions"] == 1, f"Expected lazy release to 1 session, got {h_rel}"

            # Reconnect on desk-02 -> must now acquire hardware NVENC (0x01/0x02)!
            v_d2 = MiniWS("127.0.0.1", PORT, "/v1/vms/desk-02/ws", timeout=15.0)
            op, _ = v_d2.recv_frame()
            assert op == 0x01
            v_d2.send_text(json.dumps({"type": "mode", "mode": "webcodecs"}))
            got_h264_d2_new, _ = recv_video_until(v_d2, True, 10.0)
            assert got_h264_d2_new, "desk-02 failed to acquire NVENC H.264 after desk-01 lazy release!"
            _, m_d2_new = http_req("GET", "/v1/vms/desk-02")
            _, h_nv_reacq = http_req("GET", "/health")
            assert m_d2_new["nvenc_active"] is True
            assert h_nv_reacq["nvenc_active_sessions"] == 2
            print("  [OK] After desk-01 lazy release, desk-02 reconnected and acquired hardware NVENC (0x01/0x02)!")
        finally:
            for ws in (v_d0_a, v_d0_b, v_d1, v_d2):
                if ws:
                    ws.close()

        # Clean up the 15 VMs before Tests 3 & 4
        with concurrent.futures.ThreadPoolExecutor(max_workers=8) as ex:
            futs = [ex.submit(http_req, "DELETE", f"/v1/vms/{vid}?flush=0", None, 60) for _, vid, _, _, _ in vm_specs]
            for f in futs:
                code, res = f.result()
                assert code == 200 and res.get("ok"), f"Cleanup delete failed: {code} {res}"
        _, h_after15 = http_req("GET", "/health")
        assert h_after15["active_vms"] == 0
        assert h_after15["nvenc_active_sessions"] == 0

        # =====================================================================
        # TEST 3: Duplicate vm_id Race & Concurrent Op Collision on Same VM
        # =====================================================================
        print("\n=== TEST 3: Duplicate vm_id Race (12x POST) & Concurrent Op/DELETE Collision ===")
        dup_cow = os.path.join(STAGE_DIR, "dup_race.cow")
        shutil.copy2(dsk_cow, dup_cow)
        dup_barrier = threading.Barrier(12)
        dup_codes = []
        dup_lock = threading.Lock()

        def try_create_dup(i):
            payload = {
                "vm_id": "dup-race",
                "mode": "desktop",
                "cpus": 16,
                "ram_mib": 1024,
                "golden_image_id": "ubuntu-2404",
                "cow_path": dup_cow,
                "logical_disk_gib": 5,
                "cow_vram_mib": 32,
                "snapshot_path": dsk_snap,
            }
            dup_barrier.wait()
            code, res = http_req("POST", "/v1/vms", payload, timeout=60)
            with dup_lock:
                dup_codes.append((code, res))

        dthreads = [threading.Thread(target=try_create_dup, args=(i,)) for i in range(12)]
        for t in dthreads:
            t.start()
        for t in dthreads:
            t.join()

        c201 = sum(1 for c, _ in dup_codes if c == 201)
        c409 = sum(1 for c, _ in dup_codes if c == 409)
        assert c201 == 1 and c409 == 11, f"Duplicate race failed: 201={c201}, 409={c409}, codes={[c for c, _ in dup_codes]}"
        print("  [OK] 12 parallel POST /v1/vms with vm_id='dup-race' -> exactly 1x 201 Created, 11x 409 Conflict!")

        # Hammer /flush-cow, /snapshot, /frame.png, /uart, /ws, and 2x DELETE simultaneously!
        op_barrier = threading.Barrier(8)
        op_results = []
        op_lock = threading.Lock()

        def record_op(name, fn):
            try:
                op_barrier.wait()
                res = fn()
                with op_lock:
                    op_results.append((name, "ok", res))
            except Exception as e:
                with op_lock:
                    op_results.append((name, "err", str(e)))

        def op_flush():
            codes = []
            for _ in range(5):
                c, _ = http_req("POST", "/v1/vms/dup-race/flush-cow", None, timeout=30)
                codes.append(c)
            return codes

        def op_snap(idx):
            sp = os.path.join(STAGE_DIR, f"race_snap_{idx}.snap")
            c, _ = http_req("POST", "/v1/vms/dup-race/snapshot", {"snapshot_path": sp}, timeout=60)
            return [c]

        def op_frame():
            codes = []
            for _ in range(5):
                c, _ = http_req("GET", "/v1/vms/dup-race/frame.png", None, timeout=30)
                codes.append(c)
            return codes

        def op_uart():
            codes = []
            for k in range(6):
                c1, _ = http_req("POST", "/v1/vms/dup-race/uart", {"input": f"echo race_{k}\n"}, timeout=15)
                c2, _ = http_req("GET", "/v1/vms/dup-race/uart", None, timeout=15)
                codes.extend([c1, c2])
            return codes

        def op_ws():
            try:
                ws = MiniWS("127.0.0.1", PORT, "/v1/vms/dup-race/ws", timeout=10.0)
                try:
                    ws.send_text(json.dumps({"type": "mode", "mode": "webcodecs"}))
                    ws.send_text(json.dumps({"type": "uart_in", "data": "echo ws_race\n"}))
                    for _ in range(10):
                        ws.recv_frame()
                finally:
                    ws.close()
            except Exception:
                pass  # Expected EOF/404 when DELETE shuts down the VM
            return [200]

        def op_delete(delay_s):
            if delay_s > 0:
                time.sleep(delay_s)
            c, _ = http_req("DELETE", "/v1/vms/dup-race?flush=1", None, timeout=60)
            return [c]

        op_workers = [
            threading.Thread(target=record_op, args=("flush", op_flush)),
            threading.Thread(target=record_op, args=("snap0", lambda: op_snap(0))),
            threading.Thread(target=record_op, args=("snap1", lambda: op_snap(1))),
            threading.Thread(target=record_op, args=("frame", op_frame)),
            threading.Thread(target=record_op, args=("uart", op_uart)),
            threading.Thread(target=record_op, args=("ws", op_ws)),
            threading.Thread(target=record_op, args=("del0", lambda: op_delete(0.03))),
            threading.Thread(target=record_op, args=("del1", lambda: op_delete(0.035))),
        ]
        for t in op_workers:
            t.start()
        for t in op_workers:
            t.join()

        del_codes = []
        for name, status, vals in op_results:
            assert status == "ok", f"Concurrent op {name} threw exception: {vals}"
            for c in vals:
                assert c in (200, 404), f"Unexpected HTTP status {c} from {name}: {vals}"
            if name.startswith("del"):
                del_codes.extend(vals)
        assert sorted(del_codes) == [200, 404], f"Expected 1x 200 and 1x 404 from racing DELETEs, got {del_codes}"

        # Immediately re-create dup-race after DELETE completes!
        code, recreated = http_req("POST", "/v1/vms", {
            "vm_id": "dup-race",
            "mode": "server",
            "cpus": 16,
            "ram_mib": 1024,
            "golden_image_id": "ubuntu-2404",
            "cow_path": os.path.join(STAGE_DIR, "dup_race_re.cow"),
            "logical_disk_gib": 5,
            "cow_vram_mib": 32,
            "snapshot_path": srv_snap,
        }, timeout=60)
        assert code == 201 and recreated.get("ok"), f"Immediate recreate of dup-race failed: {code} {recreated}"
        code, _ = http_req("DELETE", "/v1/vms/dup-race?flush=0", timeout=60)
        assert code == 200
        print("  [OK] Concurrent flush-cow/snapshot/frame.png/uart/ws/2x-DELETE collision clean (200/404 only) & immediate recreate succeeded!")

        # =====================================================================
        # TEST 4: VRAM OOM Graceful Rejection & Rapid Churn Zero-Leak Audit
        # =====================================================================
        print("\n=== TEST 4: VRAM OOM Graceful Rejection & 20-Batch Rapid Churn Zero-Leak Audit ===")
        time.sleep(0.5)
        _, h_base = http_req("GET", "/health")
        assert h_base["active_vms"] == 0
        vram_free_base = h_base["vram_free_bytes"]
        fd_base = count_open_fds(proc.pid)
        print(f"  [BASE] 0 VMs (golden loaded): open_fds={fd_base}, vram_free={vram_free_base/1024**2:.1f} MiB")

        # 4a. Start canary VM, then provoke VRAM OOM past physical 24 GiB ceiling!
        canary_cow = os.path.join(STAGE_DIR, "oom_canary.cow")
        shutil.copy2(srv_cow, canary_cow)
        code, canary = http_req("POST", "/v1/vms", {
            "vm_id": "oom-canary",
            "mode": "server",
            "cpus": 16,
            "ram_mib": 1024,
            "golden_image_id": "ubuntu-2404",
            "cow_path": canary_cow,
            "logical_disk_gib": 5,
            "cow_vram_mib": 32,
            "snapshot_path": srv_snap,
        }, timeout=60)
        assert code == 201 and canary.get("ok")

        _, h_pre_oom = http_req("GET", "/health")
        vram_pre_oom = h_pre_oom["vram_free_bytes"]

        # Attempt oversized single allocation (28 GiB RAM > 24 GiB GPU)
        code_oom1, res_oom1 = http_req("POST", "/v1/vms", {
            "vm_id": "oom-giant",
            "mode": "server",
            "cpus": 16,
            "ram_mib": 28672,
            "golden_image_id": "ubuntu-2404",
            "cow_path": os.path.join(STAGE_DIR, "oom_giant.cow"),
            "logical_disk_gib": 5,
            "cow_vram_mib": 32,
            "kernel_path": KERNEL,
        }, timeout=60)
        assert code_oom1 == 500 and res_oom1.get("ok") is False, f"Expected HTTP 500 OOM, got {code_oom1} {res_oom1}"

        # Also attempt realistic overshoot by stacking 4 GiB VMs until physical VRAM exhaustion!
        filler_ids = []
        hit_oom_stack = False
        for k in range(8):
            fid = f"oom-fill-{k}"
            c, r = http_req("POST", "/v1/vms", {
                "vm_id": fid,
                "mode": "server",
                "cpus": 16,
                "ram_mib": 4096,
                "golden_image_id": "ubuntu-2404",
                "cow_path": os.path.join(STAGE_DIR, f"{fid}.cow"),
                "logical_disk_gib": 5,
                "cow_vram_mib": 64,
                "kernel_path": KERNEL,
            }, timeout=60)
            if c == 201:
                filler_ids.append(fid)
            else:
                assert c == 500 and r.get("ok") is False, f"Expected clean 500 JSON on stack OOM, got {c} {r}"
                hit_oom_stack = True
                break
        assert hit_oom_stack, "Expected stacking 4 GiB VMs to hit 24 GiB VRAM ceiling!"

        # Delete filler VMs and verify rollback + canary still alive & responsive!
        for fid in filler_ids:
            c, _ = http_req("DELETE", f"/v1/vms/{fid}?flush=0", timeout=60)
            assert c == 200

        _, h_post_oom = http_req("GET", "/health")
        oom_delta_mib = (vram_pre_oom - h_post_oom["vram_free_bytes"]) / (1024 * 1024)
        assert abs(oom_delta_mib) <= 16.0, f"OOM rollback leaked VRAM: {oom_delta_mib:+.1f} MiB"

        con_can = run_guest_cmd("oom-canary", "echo CANARY_ALIVE_POST_OOM", "CANARY_OK", timeout=20.0)
        assert "CANARY_ALIVE_POST_OOM" in con_can
        code, _ = http_req("DELETE", "/v1/vms/oom-canary?flush=0", timeout=60)
        assert code == 200
        print(
            f"  [OK] VRAM OOM rejected cleanly (500 JSON after {len(filler_ids)}x 4GiB fillers), "
            f"rollback delta={oom_delta_mib:+.1f} MiB, canary VM survived unharmed!"
        )

        # 4b. 20 rapid churn iterations (batches of 4 concurrent VMs = 80 VM lifecycles!)
        print("  Running 20 rapid churn iterations (4 concurrent VMs/batch = 80 VM lifecycles)...")
        t_churn0 = time.time()

        def churn_one(it, slot):
            vid = f"churn-{it:02d}-{slot}"
            cpath = os.path.join(STAGE_DIR, f"{vid}.cow")
            shutil.copy2(srv_cow, cpath)

            # Half-closed raw TCP probe to stress HTTP parser cleanup
            if slot == 0:
                try:
                    raw_s = socket.create_connection(("127.0.0.1", PORT), timeout=5.0)
                    raw_s.sendall(b"GET /health HTTP/1.1\r\nHost: loc")
                    raw_s.setsockopt(socket.SOL_SOCKET, socket.SO_LINGER, struct.pack("ii", 1, 0))
                    raw_s.close()
                except Exception:
                    pass

            code, res = http_req("POST", "/v1/vms", {
                "vm_id": vid,
                "mode": "server",
                "cpus": 16,
                "ram_mib": 1024,
                "golden_image_id": "ubuntu-2404",
                "cow_path": cpath,
                "logical_disk_gib": 5,
                "cow_vram_mib": 32,
                "snapshot_path": srv_snap,
            }, timeout=60)
            assert code == 201 and res.get("ok"), f"Churn create {vid} failed: {code} {res}"

            # Connect WS, inject CoW write, then abruptly drop socket with TCP RST!
            ws = MiniWS("127.0.0.1", PORT, f"/v1/vms/{vid}/ws", timeout=10.0)
            ws.recv_frame()  # hello
            ws.send_text(json.dumps({"type": "mode", "mode": "terminal"}))
            ws.send_text(json.dumps({
                "type": "uart_in",
                "data": f"dd if=/dev/zero bs=4K count=8 of=/root/c_{it}_{slot}.bin status=none && sync\n",
            }))
            time.sleep(0.08)
            ws.abrupt_reset()

            # Delete with flush=1, remove temp CoW file
            code, dres = http_req("DELETE", f"/v1/vms/{vid}?flush=1", timeout=60)
            assert code == 200 and dres.get("ok"), f"Churn delete {vid} failed: {code} {dres}"
            try:
                os.unlink(cpath)
            except OSError:
                pass

        for it in range(20):
            with concurrent.futures.ThreadPoolExecutor(max_workers=4) as ex:
                futs = [ex.submit(churn_one, it, slot) for slot in range(4)]
                for f in futs:
                    f.result()

        churn_sec = time.time() - t_churn0
        time.sleep(0.6)

        _, h_end = http_req("GET", "/health")
        assert h_end["active_vms"] == 0, f"Expected active_vms == 0, got {h_end['active_vms']}"
        fd_end = count_open_fds(proc.pid)
        fd_delta = fd_end - fd_base
        vram_free_end = h_end["vram_free_bytes"]
        vram_leak_mib = (vram_free_base - vram_free_end) / (1024 * 1024)

        print(
            f"  [OK] 20 churn iterations (80 VMs + abrupt TCP/WS drops) completed in {churn_sec:.1f}s!\n"
            f"       FD audit   : baseline={fd_base}, end={fd_end} (delta={fd_delta:+d}, limit <= +2)\n"
            f"       VRAM audit : baseline={vram_free_base/1024**2:.1f} MiB, "
            f"end={vram_free_end/1024**2:.1f} MiB (delta={vram_leak_mib:+.1f} MiB, limit <= 16.0 MiB)"
        )
        assert fd_delta <= 2, f"FD leak detected: baseline={fd_base}, end={fd_end} (delta={fd_delta:+d})"
        assert abs(vram_leak_mib) <= 16.0, f"VRAM leak detected: {vram_leak_mib:+.1f} MiB"

        print("\n=== ALL GPUVMD HIGH-DENSITY STRESS & CONCURRENCY TESTS PASSED 100%! ===")

    except Exception:
        try:
            daemon_log.flush()
            with open(daemon_log_path, "r", errors="replace") as f:
                tail = f.read()[-3000:]
            print("\n--- gpuvmd stderr tail ---\n" + tail + "\n--------------------------", file=sys.stderr)
        except Exception:
            pass
        raise
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=15)
        except subprocess.TimeoutExpired:
            proc.kill()
        daemon_log.close()
        if os.path.exists(STAGE_DIR):
            shutil.rmtree(STAGE_DIR, ignore_errors=True)


if __name__ == "__main__":
    main()
