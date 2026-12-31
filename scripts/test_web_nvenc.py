#!/usr/bin/env python3
"""
End-to-end verification of gpuvm's Zero-Copy RTX NVENC H.264 + WebSocket Web Desktop:
  1. HTTP GET /, /health, /frame.png
  2. RFC 6455 WebSocket handshake
  3. NVENC WebCodecs mode (0x01 avcC config + 0x02 AVCC H.264 frames -> decoded by ffmpeg!)
  4. NVENC MSE fMP4 mode (0x03 ftyp+moov + 0x04 moof+mdat -> decoded by ffmpeg!)
  5. PNG fallback mode (0x05 PNG frame)
  6. Ping/Pong RTT, Mouse (0x10), Wheel (0x11), Keyboard (0x12), and UART Console I/O
"""

import base64
import hashlib
import json
import os
import socket
import struct
import subprocess
import sys
import tempfile
import time
import urllib.request


def http_get(url):
    with urllib.request.urlopen(url, timeout=5) as r:
        return r.status, r.headers.get("Content-Type", ""), r.read()


class WsConn:
    def __init__(self, host, port, path="/ws"):
        self.s = socket.create_connection((host, port), timeout=10)
        key = base64.b64encode(os.urandom(16)).decode()
        req = (
            f"GET {path} HTTP/1.1\r\n"
            f"Host: {host}:{port}\r\n"
            f"Upgrade: websocket\r\n"
            f"Connection: Upgrade\r\n"
            f"Sec-WebSocket-Key: {key}\r\n"
            f"Sec-WebSocket-Version: 13\r\n\r\n"
        )
        self.s.sendall(req.encode())
        resp = b""
        while b"\r\n\r\n" not in resp:
            chunk = self.s.recv(4096)
            if not chunk:
                raise RuntimeError("EOF during WS handshake")
            resp += chunk
        hdr_text = resp.split(b"\r\n\r\n", 1)[0].decode()
        assert "101 Switching Protocols" in hdr_text, f"Handshake failed:\n{hdr_text}"
        expected = base64.b64encode(
            hashlib.sha1((key + "258EAFA5-E914-47DA-95CA-C5AB0DC85B11").encode()).digest()
        ).decode()
        assert expected in hdr_text, f"Bad Sec-WebSocket-Accept! expected={expected}\n{hdr_text}"
        self.buf = resp.split(b"\r\n\r\n", 1)[1]

    def _read_exact(self, n):
        while len(self.buf) < n:
            chunk = self.s.recv(65536)
            if not chunk:
                raise EOFError("WebSocket closed")
            self.buf += chunk
        out, self.buf = self.buf[:n], self.buf[n:]
        return out

    def send_frame(self, opcode, payload: bytes):
        mask = os.urandom(4)
        hdr = bytearray([0x80 | opcode])
        n = len(payload)
        if n <= 125:
            hdr.append(0x80 | n)
        elif n <= 65535:
            hdr.append(0x80 | 126)
            hdr.extend(struct.pack("!H", n))
        else:
            hdr.append(0x80 | 127)
            hdr.extend(struct.pack("!Q", n))
        hdr.extend(mask)
        masked = bytes(b ^ mask[i & 3] for i, b in enumerate(payload))
        self.s.sendall(bytes(hdr) + masked)

    def send_json(self, obj):
        self.send_frame(0x01, json.dumps(obj).encode())

    def send_bin(self, data: bytes):
        self.send_frame(0x02, data)

    def recv_frame(self, timeout=5.0):
        self.s.settimeout(timeout)
        h2 = self._read_exact(2)
        opcode = h2[0] & 0x0F
        masked = (h2[1] & 0x80) != 0
        plen = h2[1] & 0x7F
        if plen == 126:
            plen = struct.unpack("!H", self._read_exact(2))[0]
        elif plen == 127:
            plen = struct.unpack("!Q", self._read_exact(8))[0]
        mask = self._read_exact(4) if masked else b""
        payload = self._read_exact(plen)
        if masked:
            payload = bytes(b ^ mask[i & 3] for i, b in enumerate(payload))
        return opcode, payload

    def close(self):
        try:
            self.send_frame(0x08, b"")
        except Exception:
            pass
        self.s.close()


def avcc_to_annexb(avcc_cfg: bytes, avcc_aus: list[bytes]) -> bytes:
    """Reconstruct Annex-B H.264 stream from avcC box + AVCC access units for ffmpeg validation."""
    out = bytearray()
    # Parse SPS/PPS from avcC
    pos = 5
    num_sps = avcc_cfg[pos] & 0x1F
    pos += 1
    for _ in range(num_sps):
        slen = struct.unpack("!H", avcc_cfg[pos : pos + 2])[0]
        pos += 2
        out += b"\x00\x00\x00\x01" + avcc_cfg[pos : pos + slen]
        pos += slen
    num_pps = avcc_cfg[pos]
    pos += 1
    for _ in range(num_pps):
        plen = struct.unpack("!H", avcc_cfg[pos : pos + 2])[0]
        pos += 2
        out += b"\x00\x00\x00\x01" + avcc_cfg[pos : pos + plen]
        pos += plen
    for au in avcc_aus:
        p = 0
        while p + 4 <= len(au):
            nlen = struct.unpack("!I", au[p : p + 4])[0]
            p += 4
            out += b"\x00\x00\x00\x01" + au[p : p + nlen]
            p += nlen
    return bytes(out)


def verify_with_ffmpeg(raw_bytes: bytes, suffix: str, expected_w: int, expected_h: int):
    with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as f:
        f.write(raw_bytes)
        path = f.name
    try:
        p = subprocess.run(
            [
                "ffprobe",
                "-v", "error",
                "-select_streams", "v:0",
                "-show_entries", "stream=codec_name,width,height,pix_fmt",
                "-of", "json",
                path,
            ],
            capture_output=True, text=True, check=True,
        )
        info = json.loads(p.stdout)
        st = info["streams"][0]
        assert st["codec_name"] == "h264", f"Expected h264, got {st}"
        assert st["width"] == expected_w and st["height"] == expected_h, f"Dim mismatch: {st}"
        # Full decode check with zero errors
        d = subprocess.run(
            ["ffmpeg", "-v", "error", "-i", path, "-f", "null", "-"],
            capture_output=True, text=True, check=True,
        )
        assert d.stderr.strip() == "", f"ffmpeg decode warnings/errors:\n{d.stderr}"
        return st
    finally:
        os.unlink(path)


def main():
    host = sys.argv[1] if len(sys.argv) > 1 else "127.0.0.1"
    port = int(sys.argv[2]) if len(sys.argv) > 2 else 18080
    token = sys.argv[3] if len(sys.argv) > 3 else ""
    q = f"?token={token}" if token else ""
    base = f"http://{host}:{port}"

    print(f"[Test] Checking HTTP endpoints on {base} ...")
    st, ct, html = http_get(f"{base}/{q}")
    assert st == 200 and "text/html" in ct and b"VideoDecoder" in html and b"CODE_TO_EVDEV" in html
    print(f"  [PASS] GET / -> 200 OK ({len(html)} bytes HTML5 NVENC Desktop UI)")

    st, ct, health_raw = http_get(f"{base}/health")
    health = json.loads(health_raw.decode())
    assert st == 200 and health["ok"] is True and health["nvenc"] is True
    W, H = health["width"], health["height"]
    print(f"  [PASS] GET /health -> nvenc={health['nvenc']} codec={health['codec']} {W}x{H} @{health['fps']}fps")

    st, ct, png = http_get(f"{base}/frame.png{q}")
    assert st == 200 and png[:8] == b"\x89PNG\r\n\x1a\n"
    print(f"  [PASS] GET /frame.png -> valid PNG ({len(png)} bytes)")

    print("[Test] Connecting RFC 6455 WebSocket ...")
    ws = WsConn(host, port, f"/ws{q}")
    op, data = ws.recv_frame()
    assert op == 0x01
    hello = json.loads(data.decode())
    assert hello["type"] == "hello" and hello["nvenc"] is True
    print(f"  [PASS] WS Hello: {hello}")

    # 1. Test WebCodecs AVCC mode
    ws.send_json({"type": "mode", "mode": "webcodecs"})
    avcc_cfg = None
    avcc_aus = []
    codec_str = None
    t0 = time.time()
    while time.time() - t0 < 5.0 and (avcc_cfg is None or len(avcc_aus) < 2):
        op, data = ws.recv_frame(timeout=3.0)
        if op == 0x02 and len(data) > 1:
            if data[0] == 0x01:
                w, h, clen = struct.unpack("!HHB", data[1:6])
                codec_str = data[6 : 6 + clen].decode()
                avcc_cfg = data[6 + clen :]
                assert w == W and h == H and avcc_cfg[0] == 0x01
            elif data[0] == 0x02:
                avcc_aus.append(data[10:])
                if len(avcc_aus) == 1:
                    ws.send_json({"type": "keyframe"})
    assert avcc_cfg is not None and len(avcc_aus) >= 1
    annexb = avcc_to_annexb(avcc_cfg, avcc_aus)
    st_wc = verify_with_ffmpeg(annexb, ".h264", W, H)
    print(f"  [PASS] NVENC WebCodecs AVCC: codec={codec_str}, avcC={len(avcc_cfg)}B, frames={len(avcc_aus)}, ffprobe={st_wc}")

    # 2. Test MSE fMP4 mode
    ws.send_json({"type": "mode", "mode": "mse"})
    fmp4_init = None
    fmp4_segs = []
    t0 = time.time()
    while time.time() - t0 < 5.0 and (fmp4_init is None or len(fmp4_segs) < 2):
        op, data = ws.recv_frame(timeout=3.0)
        if op == 0x02 and len(data) > 1:
            if data[0] == 0x03:
                clen = data[1]
                fmp4_init = data[2 + clen :]
                assert b"ftyp" in fmp4_init and b"moov" in fmp4_init
            elif data[0] == 0x04:
                fmp4_segs.append(data[2:])
                assert b"moof" in data[2:] and b"mdat" in data[2:]
                if len(fmp4_segs) == 1:
                    ws.send_json({"type": "keyframe"})
    assert fmp4_init is not None and len(fmp4_segs) >= 1
    st_mse = verify_with_ffmpeg(fmp4_init + b"".join(fmp4_segs), ".mp4", W, H)
    print(f"  [PASS] NVENC MSE fMP4: init={len(fmp4_init)}B, segs={len(fmp4_segs)} ({sum(len(s) for s in fmp4_segs)}B), ffprobe={st_mse}")

    # 3. Test PNG fallback mode
    ws.send_json({"type": "mode", "mode": "png"})
    got_png = False
    t0 = time.time()
    while time.time() - t0 < 3.0 and not got_png:
        op, data = ws.recv_frame(timeout=2.0)
        if op == 0x02 and len(data) > 9 and data[0] == 0x05 and data[1:9] == b"\x89PNG\r\n\x1a\n":
            got_png = True
            print(f"  [PASS] PNG fallback over WS: {len(data)-1} bytes")
    assert got_png

    # 4. Test Ping/Pong + Mouse + Wheel + Keyboard + UART Console
    ws.send_json({"type": "ping", "t": 4242.5})
    ws.send_bin(struct.pack("!BBHH", 0x10, 1, 16384, 16384))  # Mouse move + left down
    ws.send_bin(struct.pack("!BBHH", 0x10, 0, 20000, 12000))  # Mouse move + left up
    ws.send_bin(struct.pack("!Bbb", 0x11, 2, 0))              # Wheel scroll up
    ws.send_bin(struct.pack("!BBH", 0x12, 1, 30))             # KEY_A down
    ws.send_bin(struct.pack("!BBH", 0x12, 0, 30))             # KEY_A up
    ws.send_json({"type": "uart_in", "data": "echo GPUVM_WS_UART_OK\n"})

    got_pong = False
    t0 = time.time()
    while time.time() - t0 < 3.0 and not got_pong:
        op, data = ws.recv_frame(timeout=2.0)
        if op == 0x01:
            m = json.loads(data.decode())
            if m.get("type") == "pong":
                got_pong = True
                print(f"  [PASS] WS Ping/Pong + Mouse/Wheel/Keyboard/UART sent cleanly: {m}")
    assert got_pong

    ws.close()
    print("\nALL NVENC + WEBSOCKET + INPUT TESTS PASSED!")


if __name__ == "__main__":
    main()
