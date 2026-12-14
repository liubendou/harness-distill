#!/usr/bin/env python3
"""Zero-dependency client for unauthenticated JupyterLab REST + Kernel WebSocket API.

Supports:
  - status
  - upload <local_path> <remote_rel_path>
  - download <remote_rel_path> <local_path>
  - run <shell_command>   (executes via Jupyter Python kernel, returns stdout/stderr & exit code)
"""
from __future__ import annotations

import argparse
import base64
import hashlib
import json
import os
import socket
import ssl
import struct
import sys
import urllib.error
import urllib.parse
import urllib.request
import uuid
from pathlib import Path


def _http_json(base_url: str, path: str, method: str = "GET", payload: dict | None = None, timeout: int = 120):
    url = base_url.rstrip("/") + path
    data = None if payload is None else json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(url, data=data, method=method)
    if data is not None:
        req.add_header("Content-Type", "application/json")
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        raw = resp.read()
        return json.loads(raw.decode("utf-8")) if raw else {}


class SimpleWS:
    """Minimal RFC6455 client over TLS/TCP using Python stdlib only."""

    def __init__(self, wss_url: str, timeout: int = 300):
        u = urllib.parse.urlparse(wss_url)
        host = u.hostname
        port = u.port or (443 if u.scheme == "wss" else 80)
        path = u.path + (f"?{u.query}" if u.query else "")
        raw_sock = socket.create_connection((host, port), timeout=timeout)
        if u.scheme == "wss":
            ctx = ssl.create_default_context()
            self.sock = ctx.wrap_socket(raw_sock, server_hostname=host)
        else:
            self.sock = raw_sock
        self.sock.settimeout(timeout)

        key = base64.b64encode(os.urandom(16)).decode("ascii")
        req = (
            f"GET {path} HTTP/1.1\r\n"
            f"Host: {host}\r\n"
            f"Upgrade: websocket\r\n"
            f"Connection: Upgrade\r\n"
            f"Sec-WebSocket-Key: {key}\r\n"
            f"Sec-WebSocket-Version: 13\r\n\r\n"
        )
        self.sock.sendall(req.encode("ascii"))
        buf = b""
        while b"\r\n\r\n" not in buf:
            chunk = self.sock.recv(4096)
            if not chunk:
                raise RuntimeError("WebSocket handshake closed prematurely")
            buf += chunk
        header, rest = buf.split(b"\r\n\r\n", 1)
        if b"101 " not in header.split(b"\r\n", 1)[0]:
            raise RuntimeError(f"WebSocket handshake failed: {header.decode('utf-8', 'replace')}")
        self._buf = bytearray(rest)

    def _read_exact(self, n: int) -> bytes:
        while len(self._buf) < n:
            chunk = self.sock.recv(max(4096, n - len(self._buf)))
            if not chunk:
                raise EOFError("WebSocket closed")
            self._buf.extend(chunk)
        out = bytes(self._buf[:n])
        del self._buf[:n]
        return out

    def send_text(self, text: str) -> None:
        data = text.encode("utf-8")
        header = bytearray([0x81])
        mask = os.urandom(4)
        n = len(data)
        if n < 126:
            header.append(0x80 | n)
        elif n < 65536:
            header.append(0x80 | 126)
            header.extend(struct.pack("!H", n))
        else:
            header.append(0x80 | 127)
            header.extend(struct.pack("!Q", n))
        header.extend(mask)
        masked = bytes(b ^ mask[i % 4] for i, b in enumerate(data))
        self.sock.sendall(bytes(header) + masked)

    def send_pong(self, payload: bytes) -> None:
        header = bytearray([0x8A, 0x80 | len(payload)])
        mask = os.urandom(4)
        header.extend(mask)
        masked = bytes(b ^ mask[i % 4] for i, b in enumerate(payload))
        self.sock.sendall(bytes(header) + masked)

    def recv_text(self) -> str:
        chunks = []
        while True:
            b1, b2 = self._read_exact(2)
            fin = (b1 & 0x80) != 0
            opcode = b1 & 0x0F
            masked = (b2 & 0x80) != 0
            length = b2 & 0x7F
            if length == 126:
                length = struct.unpack("!H", self._read_exact(2))[0]
            elif length == 127:
                length = struct.unpack("!Q", self._read_exact(8))[0]
            mask_key = self._read_exact(4) if masked else b""
            payload = self._read_exact(length)
            if masked:
                payload = bytes(b ^ mask_key[i % 4] for i, b in enumerate(payload))
            if opcode == 0x9:  # ping
                self.send_pong(payload)
                continue
            if opcode == 0x8:  # close
                raise EOFError("WebSocket close frame")
            if opcode in (0x1, 0x2, 0x0):
                chunks.append(payload)
                if fin:
                    return b"".join(chunks).decode("utf-8", "replace")

    def close(self) -> None:
        try:
            self.sock.close()
        except Exception:
            pass


def ensure_kernel(base_url: str, force_new: bool = False) -> tuple[str, bool]:
    if not force_new:
        kernels = _http_json(base_url, "/api/kernels")
        for k in kernels:
            if k.get("execution_state") == "idle":
                return k["id"], False
    created = _http_json(base_url, "/api/kernels", method="POST", payload={"name": "python3"})
    return created["id"], True


def run_shell(base_url: str, cmd: str, timeout: int = 300, force_new: bool = False) -> int:
    kid, created = ensure_kernel(base_url, force_new=force_new)
    ws_base = base_url.rstrip("/").replace("https://", "wss://").replace("http://", "ws://")
    session = uuid.uuid4().hex
    ws = SimpleWS(f"{ws_base}/api/kernels/{kid}/channels?session_id={session}", timeout=timeout)
    try:
        msg_id = uuid.uuid4().hex
        py_code = (
            "import subprocess, sys\n"
            f"_p = subprocess.Popen({cmd!r}, shell=True, executable='/bin/bash', "
            "stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)\n"
            "for _line in _p.stdout:\n"
            "    sys.stdout.write(_line); sys.stdout.flush()\n"
            "_rc = _p.wait()\n"
            "print(f'__REMOTE_RC__={_rc}')\n"
        )
        msg = {
            "header": {
                "msg_id": msg_id,
                "username": "user",
                "session": session,
                "msg_type": "execute_request",
                "version": "5.3",
            },
            "parent_header": {},
            "metadata": {},
            "content": {
                "code": py_code,
                "silent": False,
                "store_history": False,
                "user_expressions": {},
                "allow_stdin": False,
                "stop_on_error": True,
            },
            "channel": "shell",
        }
        ws.send_text(json.dumps(msg))
        rc = 0
        while True:
            raw = ws.recv_text()
            ev = json.loads(raw)
            if ev.get("parent_header", {}).get("msg_id") != msg_id:
                continue
            mtype = ev.get("msg_type")
            content = ev.get("content", {})
            if mtype == "stream":
                text = content.get("text", "")
                for line in text.splitlines(keepends=True):
                    if line.startswith("__REMOTE_RC__="):
                        try:
                            rc = int(line.split("=", 1)[1].strip())
                        except ValueError:
                            pass
                    else:
                        sys.stdout.write(line)
                        sys.stdout.flush()
            elif mtype == "error":
                sys.stderr.write("\n".join(content.get("traceback", [])) + "\n")
                rc = 1
            elif mtype == "status" and content.get("execution_state") == "idle":
                break
        return rc
    finally:
        ws.close()
        if created and force_new:
            try:
                _http_json(base_url, f"/api/kernels/{kid}", method="DELETE", timeout=10)
            except Exception:
                pass


def upload_file(base_url: str, local_path: Path, remote_rel: str) -> None:
    raw = local_path.read_bytes()
    b64 = base64.b64encode(raw).decode("ascii")
    payload = {
        "type": "file",
        "format": "base64",
        "content": b64,
    }
    remote_clean = urllib.parse.quote(remote_rel.lstrip("/"))
    _http_json(base_url, f"/api/contents/{remote_clean}", method="PUT", payload=payload, timeout=300)
    print(f"[uploaded] {local_path} ({len(raw)} bytes) -> /root/work/{remote_rel.lstrip('/')}")


def download_file(base_url: str, remote_rel: str, local_path: Path) -> None:
    remote_clean = urllib.parse.quote(remote_rel.lstrip("/"))
    url = base_url.rstrip("/") + f"/files/{remote_clean}"
    local_path.parent.mkdir(parents=True, exist_ok=True)
    with urllib.request.urlopen(url, timeout=600) as resp, local_path.open("wb") as out:
        total = 0
        while True:
            chunk = resp.read(1024 * 1024)
            if not chunk:
                break
            out.write(chunk)
            total += len(chunk)
    print(f"[downloaded] {remote_rel} -> {local_path} ({total} bytes)")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--url", required=True, help="JupyterLab base URL")
    sub = parser.add_subparsers(dest="action", required=True)
    sub.add_parser("status")
    p_up = sub.add_parser("upload")
    p_up.add_argument("local_path")
    p_up.add_argument("remote_rel")
    p_dl = sub.add_parser("download")
    p_dl.add_argument("remote_rel")
    p_dl.add_argument("local_path")
    p_run = sub.add_parser("run")
    p_run.add_argument("--timeout", type=int, default=600)
    p_run.add_argument("--new-kernel", action="store_true")
    p_run.add_argument("cmd")
    args = parser.parse_args()

    if args.action == "status":
        print(json.dumps(_http_json(args.url, "/api/status"), indent=2))
    elif args.action == "upload":
        upload_file(args.url, Path(args.local_path), args.remote_rel)
    elif args.action == "download":
        download_file(args.url, args.remote_rel, Path(args.local_path))
    elif args.action == "run":
        sys.exit(run_shell(args.url, args.cmd, timeout=args.timeout, force_new=args.new_kernel))


if __name__ == "__main__":
    main()
