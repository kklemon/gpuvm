#!/usr/bin/env python3
"""
End-to-end multi-VM verification suite for build/gpuvmd:
  1. Shared RO VRAM golden image loading (+ idempotency)
  2. Cold boot 16c/1G server VM with 5 GiB GPUVMCOW disk & live snapshot save
  3. Simultaneous 3-VM restore/boot (2x 16c/1G server <500ms restore + 1x desktop)
  4. Multi-tenant CoW isolation + GPUVMCOW binary format validation
  5. WebSocket UART terminal + lazy pooled NVENC H.264 lifecycle + /frame.png + token auth
  6. CoW persistence across VM stop & cold reboot
  7. Zero VRAM leak check after deleting all VMs
"""

import base64
import hashlib
import json
import os
import shutil
import socket
import struct
import subprocess
import sys
import time
import urllib.error
import urllib.request

PORT = 19091
BASE = f"http://127.0.0.1:{PORT}"
TEST_DIR = "/dev/shm/gpuvmd_multivm_test"
KERNEL = "/gpuvm/images/Image"
GOLDEN = "/gpuvm/images/ubuntu-riscv64.img"


def http_req(method, path, body=None, timeout=60):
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
        if b"101 " not in hdr.split(b"\r\n", 1)[0]:
            raise RuntimeError(f"WS handshake failed: {hdr.decode('latin1')}")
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

    def close(self):
        try:
            self.sock.close()
        except Exception:
            pass


def wait_uart_contains(vm_id, needles, timeout=90.0):
    if isinstance(needles, str):
        needles = [needles]
    t0 = time.time()
    while time.time() - t0 < timeout:
        code, res = http_req("GET", f"/v1/vms/{vm_id}/uart")
        if code == 200:
            con = res.get("console", "")
            for nd in needles:
                if nd in con:
                    return con, nd
        time.sleep(0.5)
    code, res = http_req("GET", f"/v1/vms/{vm_id}/uart")
    tail = res.get("console", "")[-800:] if code == 200 else str(res)
    raise AssertionError(f"Timeout waiting for {needles} on {vm_id}. Tail:\n{tail}")


def ensure_root_shell(vm_id, timeout=90.0):
    """Wait until guest reaches either root shell (#) or login prompt, and log in if needed."""
    t0 = time.time()
    sent_user = False
    sent_pw = False
    sent_enter = False
    while time.time() - t0 < timeout:
        code, res = http_req("GET", f"/v1/vms/{vm_id}/uart")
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
    raise AssertionError(f"Could not get shell on {vm_id}. Tail:\n{con[-800:]}")


def run_guest_cmd(vm_id, cmd, marker, timeout=30.0):
    # Split marker in printf so UART echo of the command line never falsely matches the output marker!
    mid = len(marker) // 2
    p1, p2 = marker[:mid], marker[mid:]
    full = f"{cmd}; printf '\\n%s%s\\n' '{p1}' '{p2}'\n"
    http_req("POST", f"/v1/vms/{vm_id}/uart", {"input": full})
    con, _ = wait_uart_contains(vm_id, f"\n{marker}", timeout=timeout)
    return con


def validate_cow_binary(cow_path, expected_logical_size, expected_base_size):
    with open(cow_path, "rb") as f:
        hdr_bytes = f.read(64)
        assert len(hdr_bytes) == 64, "Header shorter than 64 bytes"
        magic, ver, csz, log_sz, base_sz, nchunks, alloc_slots, sgen, data_off, resv = struct.unpack(
            "<8sIIQQIIQQQ", hdr_bytes
        )
        assert magic == b"GPUVMCOW", f"Bad magic: {magic!r}"
        assert ver == 1, f"Bad version: {ver}"
        assert csz == 65536, f"Bad chunk_size: {csz}"
        assert log_sz == expected_logical_size, f"logical_size {log_sz} != {expected_logical_size}"
        assert base_sz == expected_base_size, f"base_size {base_sz} != {expected_base_size}"
        assert nchunks == expected_logical_size // 65536, f"Bad num_chunks: {nchunks}"
        exp_doff = ((64 + nchunks * 12 + 65535) // 65536) * 65536
        assert data_off == exp_doff, f"data_offset {data_off} != {exp_doff}"
        assert resv == 0, f"reserved != 0: {resv}"
        assert alloc_slots > 0, f"Expected allocated_slots > 0, got {alloc_slots}"
        assert sgen >= 1, f"Expected sync_gen >= 1, got {sgen}"

        slot_map = struct.unpack(f"<{nchunks}I", f.read(nchunks * 4))
        chunk_gen = struct.unpack(f"<{nchunks}Q", f.read(nchunks * 8))
        mapped = [i for i, s in enumerate(slot_map) if s != 0xFFFFFFFF]
        assert len(mapped) == alloc_slots, f"mapped count {len(mapped)} != allocated_slots {alloc_slots}"
        for c in mapped:
            assert 0 <= slot_map[c] < alloc_slots
            assert 1 <= chunk_gen[c] <= sgen
        fsize = os.path.getsize(cow_path)
        assert fsize >= data_off + alloc_slots * 65536, f"File truncated: {fsize}"
        print(
            f"  [OK] GPUVMCOW validated: {cow_path} | chunks={nchunks} alloc={alloc_slots} "
            f"sync_gen={sgen} data_off={data_off} size={fsize/1024/1024:.2f} MiB"
        )


def main():
    if os.path.exists(TEST_DIR):
        shutil.rmtree(TEST_DIR)
    os.makedirs(TEST_DIR, exist_ok=True)

    daemon_log = open(os.path.join(TEST_DIR, "gpuvmd.log"), "wb")
    proc = subprocess.Popen(
        [
            "/gpuvm/build/gpuvmd",
            "--listen", f"127.0.0.1:{PORT}",
            "--data-dir", TEST_DIR,
            "--max-nvenc", "24",
        ],
        stdout=daemon_log,
        stderr=daemon_log,
    )

    try:
        # 1. Wait for /health
        for _ in range(50):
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
            f"[1] /health OK: {h['gpu_name']} ({h['sm_arch']}, {h['sm_count']} SMs, "
            f"VRAM free={h['vram_free_bytes']/1024**3:.2f}/{h['vram_total_bytes']/1024**3:.2f} GiB)"
        )
        assert h["nvenc_max_sessions"] == 24
        assert h["active_vms"] == 0

        # 2. Load shared RO VRAM golden image ONCE (+ idempotency check)
        code, gi = http_req("POST", "/v1/golden-images", {"image_id": "ubuntu-2404", "path": GOLDEN})
        assert code == 200 and gi["ok"], f"Golden load failed: {code} {gi}"
        assert gi["already_loaded"] is False
        print(f"[2] Golden image loaded: {gi['size_bytes']/1024**2:.1f} MiB in {gi['load_ms']:.1f} ms")

        code, gi2 = http_req("POST", "/v1/golden-images", {"image_id": "ubuntu-2404", "path": GOLDEN})
        assert code == 200 and gi2["ok"] and gi2["already_loaded"] is True
        code, gi_list = http_req("GET", "/v1/golden-images")
        assert code == 200 and len(gi_list["golden_images"]) == 1

        # Record post-golden VRAM baseline (for overhead & leak checks!)
        _, h_base = http_req("GET", "/health")
        vram_free_baseline = h_base["vram_free_bytes"]

        # 3. Cold-boot seed 16c/1G server VM (5 GiB CoW) & save golden snapshot
        seed_cow = os.path.join(TEST_DIR, "seed.cow")
        snap_path = os.path.join(TEST_DIR, "golden_16c_1g_server.snap")
        code, vm_seed = http_req("POST", "/v1/vms", {
            "vm_id": "vm-seed",
            "mode": "server",
            "cpus": 16,
            "ram_mib": 1024,
            "golden_image_id": "ubuntu-2404",
            "cow_path": seed_cow,
            "logical_disk_gib": 5,
            "cow_vram_mib": 64,
            "kernel_path": KERNEL,
            "cmdline": "console=ttyS0 earlycon=sbi root=/dev/vda rw loglevel=7",
        })
        assert code == 201 and vm_seed["ok"], f"Seed VM failed: {code} {vm_seed}"
        _, h_seed = http_req("GET", "/health")
        seed_vram_used_mib = (vram_free_baseline - h_seed["vram_free_bytes"]) / (1024 * 1024)
        print(
            f"[3] Seed 16c/1G server VM cold-booting (init={vm_seed['boot_ms']:.1f} ms, "
            f"total VRAM delta={seed_vram_used_mib:.1f} MiB for 1024M RAM + 64M CoW + metadata)..."
        )

        ensure_root_shell("vm-seed", timeout=90.0)
        # Verify guest sees exact 5 GiB CoW logical disk capacity (10485760 sectors) & sync before snapshot!
        con_sz = run_guest_cmd("vm-seed", "cat /sys/block/vda/size; sync", "SEED_READY_OK")
        assert "10485760" in con_sz, f"Expected 5 GiB (10485760 sectors) on /dev/vda, got:\n{con_sz[-400:]}"
        print("  [OK] Seed VM reached root shell & verified /dev/vda = 5 GiB (10485760 sectors)!")

        code, snap = http_req("POST", "/v1/vms/vm-seed/snapshot", {"snapshot_path": snap_path})
        assert code == 200 and snap["ok"], f"Snapshot failed: {code} {snap}"
        print(f"  [OK] Saved snapshot {snap_path} in {snap['elapsed_ms']:.1f} ms (cow_sync_gen={snap['cow_sync_gen']})")

        code, d_seed = http_req("DELETE", "/v1/vms/vm-seed?flush=1")
        assert code == 200 and d_seed["ok"]

        # 4. Restore 3 concurrent VMs simultaneously: 2x server from snapshot + 1x desktop!
        cow_a = os.path.join(TEST_DIR, "vm_a.cow")
        cow_b = os.path.join(TEST_DIR, "vm_b.cow")
        cow_d = os.path.join(TEST_DIR, "vm_desk.cow")
        # Copy seed.cow -> cow_a and cow_b so both restored snapshots start from exact matching fs state!
        shutil.copy2(seed_cow, cow_a)
        shutil.copy2(seed_cow, cow_b)

        t_ra = time.time()
        code, vm_a = http_req("POST", "/v1/vms", {
            "vm_id": "vm-a",
            "mode": "server",
            "cpus": 16,
            "ram_mib": 1024,
            "golden_image_id": "ubuntu-2404",
            "cow_path": cow_a,
            "logical_disk_gib": 5,
            "cow_vram_mib": 64,
            "snapshot_path": snap_path,
            "stream_token": "tok-a",
        })
        ra_ms = (time.time() - t_ra) * 1000.0
        assert code == 201 and vm_a["ok"], f"vm-a restore failed: {code} {vm_a}"

        t_rb = time.time()
        code, vm_b = http_req("POST", "/v1/vms", {
            "vm_id": "vm-b",
            "mode": "server",
            "cpus": 16,
            "ram_mib": 1024,
            "golden_image_id": "ubuntu-2404",
            "cow_path": cow_b,
            "logical_disk_gib": 5,
            "cow_vram_mib": 64,
            "snapshot_path": snap_path,
            "stream_token": "tok-b",
        })
        rb_ms = (time.time() - t_rb) * 1000.0
        assert code == 201 and vm_b["ok"], f"vm-b restore failed: {code} {vm_b}"

        code, vm_d = http_req("POST", "/v1/vms", {
            "vm_id": "vm-desk",
            "mode": "desktop",
            "cpus": 16,
            "ram_mib": 1024,
            "golden_image_id": "ubuntu-2404",
            "cow_path": cow_d,
            "logical_disk_gib": 5,
            "cow_vram_mib": 64,
            "kernel_path": KERNEL,
            "fb_width": 640,
            "fb_height": 360,
            "stream_token": "tok-desk",
        })
        assert code == 201 and vm_d["ok"], f"vm-desk start failed: {code} {vm_d}"

        print(
            f"[4] 3 concurrent VMs running! Snapshot restore times: "
            f"vm-a={vm_a['boot_ms']:.1f} ms (HTTP {ra_ms:.1f} ms), "
            f"vm-b={vm_b['boot_ms']:.1f} ms (HTTP {rb_ms:.1f} ms)"
        )
        assert vm_a["boot_ms"] < 500.0, f"vm-a restore too slow: {vm_a['boot_ms']} ms"
        assert vm_b["boot_ms"] < 500.0, f"vm-b restore too slow: {vm_b['boot_ms']} ms"

        _, h_3 = http_req("GET", "/health")
        assert h_3["active_vms"] == 3, f"Expected 3 active VMs, got {h_3['active_vms']}"
        _, vlist = http_req("GET", "/v1/vms")
        assert len(vlist["vms"]) == 3

        # 5. Isolated filesystems & CoW binary format verification
        run_guest_cmd("vm-a", "echo TENANT_A_SECRET_12345 > /root/tenant_a.txt && sync", "WRITE_A_DONE")
        run_guest_cmd("vm-b", "echo TENANT_B_SECRET_67890 > /root/tenant_b.txt && sync", "WRITE_B_DONE")

        con_b = run_guest_cmd("vm-b", "cat /root/tenant_a.txt 2>&1; cat /root/tenant_b.txt", "CHECK_B_DONE")
        assert "TENANT_A_SECRET_12345" not in con_b, "ISOLATION BREACH: vm-b saw tenant_a.txt!"
        assert "TENANT_B_SECRET_67890" in con_b, "vm-b missing its own tenant_b.txt!"

        con_a = run_guest_cmd("vm-a", "cat /root/tenant_b.txt 2>&1; cat /root/tenant_a.txt", "CHECK_A_DONE")
        assert "TENANT_B_SECRET_67890" not in con_a, "ISOLATION BREACH: vm-a saw tenant_b.txt!"
        assert "TENANT_A_SECRET_12345" in con_a, "vm-a missing its own tenant_a.txt!"
        print("[5] Multi-tenant CoW filesystem isolation verified across vm-a & vm-b!")

        code, fl_a = http_req("POST", "/v1/vms/vm-a/flush-cow")
        assert code == 200 and fl_a["ok"]
        validate_cow_binary(cow_a, 5 * 1024**3, os.path.getsize(GOLDEN))

        # 6. Token auth, HTML endpoints, WebSocket Terminal & Lazy Pooled NVENC!
        code, _ = http_req("GET", "/v1/vms/vm-a/terminal")
        assert code == 401, f"Expected 401 without token, got {code}"
        code, html_t = http_req("GET", "/v1/vms/vm-a/terminal?token=tok-a")
        assert code == 200 and b"gpuvm Terminal" in html_t and b"buildRelUrl" in html_t
        code, html_d = http_req("GET", "/v1/vms/vm-desk/desktop?token=tok-desk")
        assert code == 200 and b"gpuvm NVENC" in html_d and b"buildRelUrl" in html_d

        # Test WebSocket UART terminal on headless server vm-a
        ws_t = MiniWS("127.0.0.1", PORT, "/v1/vms/vm-a/ws?token=tok-a")
        op, data = ws_t.recv_frame()
        assert op == 0x01 and "hello" in data.decode("utf-8")
        ws_t.send_text(json.dumps({"type": "mode", "mode": "terminal"}))
        ws_t.send_text(json.dumps({"type": "uart_in", "data": "echo WS_TERMINAL_VERIFIED\n"}))
        got_ws_uart = ""
        t_ws0 = time.time()
        while time.time() - t_ws0 < 15.0 and "WS_TERMINAL_VERIFIED" not in got_ws_uart:
            op, data = ws_t.recv_frame()
            if op == 0x01:
                msg = json.loads(data.decode("utf-8"))
                if msg.get("type") == "uart":
                    got_ws_uart += msg.get("data", "")
        ws_t.close()
        assert "WS_TERMINAL_VERIFIED" in got_ws_uart, "WebSocket UART terminal roundtrip failed"
        print("[6a] WebSocket headless server terminal verified (uart_in -> uart)!")

        # Verify lazy NVENC on vm-desk: False before WS -> True on WS webcodecs -> False after >10s disconnect!
        _, m_desk0 = http_req("GET", "/v1/vms/vm-desk")
        assert m_desk0["nvenc_active"] is False, f"Expected lazy nvenc_active=False initially, got {m_desk0}"

        code, png_bytes = http_req("GET", "/v1/vms/vm-desk/frame.png?token=tok-desk")
        assert code == 200 and png_bytes[:8] == b"\x89PNG\r\n\x1a\n", "Invalid PNG from /frame.png"

        ws_d = MiniWS("127.0.0.1", PORT, "/v1/vms/vm-desk/ws?token=tok-desk")
        op, data = ws_d.recv_frame()
        assert op == 0x01 and json.loads(data.decode())["type"] == "hello"
        ws_d.send_text(json.dumps({"type": "mode", "mode": "webcodecs"}))

        got_cfg = False
        got_au = False
        t_v0 = time.time()
        while time.time() - t_v0 < 10.0 and not (got_cfg and got_au):
            op, data = ws_d.recv_frame()
            if op == 0x02 and len(data) > 2:
                if data[0] == 0x01:
                    got_cfg = True
                elif data[0] == 0x02:
                    got_au = True
        assert got_cfg and got_au, f"Missing H.264 packets (cfg={got_cfg}, au={got_au})"

        _, m_desk1 = http_req("GET", "/v1/vms/vm-desk")
        _, h_nv1 = http_req("GET", "/health")
        assert m_desk1["nvenc_active"] is True, f"Expected nvenc_active=True, got {m_desk1}"
        assert h_nv1["nvenc_active_sessions"] == 1, f"Expected 1 active NVENC session, got {h_nv1}"
        ws_d.close()
        print("[6b] Lazy NVENC activated on WebSocket connect (0x01 avcC + 0x02 H.264 AU + /frame.png OK)!")

        # Wait >10s for idle NVENC teardown
        print("     Waiting ~11s to verify automatic idle NVENC session release...")
        time.sleep(11.5)
        _, m_desk2 = http_req("GET", "/v1/vms/vm-desk")
        _, h_nv2 = http_req("GET", "/health")
        assert m_desk2["nvenc_active"] is False, f"NVENC did not release after idle: {m_desk2}"
        assert h_nv2["nvenc_active_sessions"] == 0, f"NVENC pool did not release: {h_nv2}"
        print("[6c] Lazy NVENC session cleanly released back to pool after >10s idle!")

        # 7. Stop vm-a, cold-boot vm-a-reboot with existing cow_a, verify /root/tenant_a.txt persists!
        code, _ = http_req("DELETE", "/v1/vms/vm-a?flush=1")
        assert code == 200
        code, vm_ar = http_req("POST", "/v1/vms", {
            "vm_id": "vm-a-reboot",
            "mode": "server",
            "cpus": 16,
            "ram_mib": 1024,
            "golden_image_id": "ubuntu-2404",
            "cow_path": cow_a,
            "logical_disk_gib": 5,
            "cow_vram_mib": 64,
            "kernel_path": KERNEL,
        })
        assert code == 201 and vm_ar["ok"]
        print("[7] Cold-booting vm-a-reboot against persisted vm_a.cow...")
        ensure_root_shell("vm-a-reboot", timeout=90.0)
        con_ar = run_guest_cmd("vm-a-reboot", "cat /root/tenant_a.txt", "PERSIST_CHECK_DONE")
        assert "TENANT_A_SECRET_12345" in con_ar, f"CoW persistence failed! Tail:\n{con_ar[-600:]}"
        print("  [OK] /root/tenant_a.txt survived VM stop & cold reboot via GPUVMCOW!")

        # 7b. Verify CoW VRAM pool overflow bounces cleanly to host overlay.cow without corruption!
        cow_ovf = os.path.join(TEST_DIR, "vm_ovf.cow")
        shutil.copy2(seed_cow, cow_ovf)
        code, vm_ovf = http_req("POST", "/v1/vms", {
            "vm_id": "vm-ovf",
            "mode": "server",
            "cpus": 16,
            "ram_mib": 1024,
            "golden_image_id": "ubuntu-2404",
            "cow_path": cow_ovf,
            "logical_disk_gib": 5,
            "cow_vram_mib": 1,  # Tiny 1 MiB (16-slot) CoW pool to force host overflow!
            "snapshot_path": snap_path,
        })
        assert code == 201 and vm_ovf["ok"]
        # Write 3 MiB (48 chunks > 16 VRAM slots), drop page cache, read back and verify md5sum!
        con_ovf = run_guest_cmd(
            "vm-ovf",
            "dd if=/dev/urandom of=/root/big.bin bs=65536 count=48 status=none && sync && "
            "H1=$(md5sum /root/big.bin | awk '{print $1}') && "
            "echo 3 > /proc/sys/vm/drop_caches && "
            "H2=$(md5sum /root/big.bin | awk '{print $1}') && "
            "test \"$H1\" = \"$H2\" && echo OVF_MD5_MATCH_$H1",
            "OVF_CHECK_DONE",
            timeout=40.0,
        )
        assert "OVF_MD5_MATCH_" in con_ovf, f"CoW overflow test failed! Tail:\n{con_ovf[-600:]}"
        print("[7b] CoW VRAM pool overflow (3 MiB write on 1 MiB VRAM pool + drop_caches verify) PASSED!")

        # 8. Delete all remaining VMs and check VRAM leak!
        for vid in ("vm-a-reboot", "vm-b", "vm-desk", "vm-ovf"):
            code, _ = http_req("DELETE", f"/v1/vms/{vid}?flush=1")
            assert code == 200

        time.sleep(0.5)
        _, h_end = http_req("GET", "/health")
        assert h_end["active_vms"] == 0
        leak_mib = (vram_free_baseline - h_end["vram_free_bytes"]) / (1024 * 1024)
        print(
            f"[8] Zero-VRAM-leak check: baseline_free={vram_free_baseline/1024**2:.1f} MiB, "
            f"after_cleanup_free={h_end['vram_free_bytes']/1024**2:.1f} MiB (delta={leak_mib:+.1f} MiB)"
        )
        assert abs(leak_mib) < 32.0, f"VRAM leak detected: {leak_mib:.1f} MiB!"
        print("\n=== ALL GPUVMD MULTI-VM TESTS PASSED 100%! ===")

    finally:
        proc.terminate()
        try:
            proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            proc.kill()
        daemon_log.close()
        if os.path.exists(TEST_DIR):
            shutil.rmtree(TEST_DIR, ignore_errors=True)


if __name__ == "__main__":
    main()
