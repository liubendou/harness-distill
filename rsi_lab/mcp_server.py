#!/usr/bin/env python3
"""Zero-dependency stdio MCP (Model Context Protocol) server for HarnessDistill.

Supports both newline-delimited JSON-RPC 2.0 and Content-Length framed stdio messages.
Exposes six structured tools for Claude Code, Cursor, Codex, and Antigravity:
  - hd_doctor: Check local llama-server health (or --offline) and installed coding harnesses.
  - hd_benchmarks: Return reproducible Round-1, Round-2, Holdout-20, Django-10, Holdout-30, and blend_50_50 metrics.
  - hd_export_qwen4_gguf: Convert a Qwen4 (qwen4exp) PEFT LoRA checkpoint to llama.cpp GGUF.
  - hd_quickstart: Return offline quickstart summary, links, llama-server launch, and MCP config.
  - hd_vram_plan: Estimate VRAM tier & cost (8 GB 3-tier offload vs 24 GB vs 80 GB cloud 40K).
  - hd_task_matrix: Query per-task outcomes from round2_holdout_ab_30bug.json with filters.
"""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
from typing import Any

from . import __version__
from .cli import (
    _load_benchmark_metrics,
    build_doctor_payload,
    build_quickstart_payload,
    build_task_matrix_payload,
    build_vram_plan_payload,
)

TOOLS: list[dict[str, Any]] = [
    {
        "name": "hd_doctor",
        "description": (
            "Inspect local OpenAI/llama-server health and verify installed agent harnesses "
            "(direct_react, pi, claude_code, codex, opencode, dsh). Pass offline=true to skip HTTP probing."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "offline": {"type": "boolean", "description": "Skip live HTTP probe to local LLM endpoint", "default": False},
            },
            "additionalProperties": False,
        },
    },
    {
        "name": "hd_benchmarks",
        "description": (
            "Return reproducible HarnessDistill Round-1 & Round-2 harvest funnels, Holdout-20, Django-10, "
            "Holdout-30, blend_50_50 paired A/B results, Union Oracle (36/60), and exact McNemar p-values."
        ),
        "inputSchema": {"type": "object", "properties": {}, "additionalProperties": False},
    },
    {
        "name": "hd_export_qwen4_gguf",
        "description": (
            "Export a Qwen4-35B-A3B (qwen4exp) PEFT safetensors adapter to a llama.cpp-compatible "
            "GGUF LoRA file with exact block-diagonal attn_qkv_gate fusion."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "adapter_dir": {"type": "string", "description": "Path to PEFT checkpoint directory containing adapter_model.safetensors"},
                "output_dir": {"type": "string", "description": "Target output directory for the exported .gguf LoRA file"},
            },
            "required": ["adapter_dir", "output_dir"],
            "additionalProperties": False,
        },
    },
    {
        "name": "hd_quickstart",
        "description": (
            "Return a 10-second offline quickstart summary with verified benchmark highlights, "
            "Explorer/Codespaces/Colab links, llama-server LoRA launch command, and MCP snippet."
        ),
        "inputSchema": {"type": "object", "properties": {}, "additionalProperties": False},
    },
    {
        "name": "hd_vram_plan",
        "description": (
            "Compute deterministic VRAM tier & cost plan comparing Local 8 GB 3-tier offload "
            "(tail_prune 8K, offload_layers=39), 24 GB hybrid, and 80 GB Cloud 40K GGUF-packed training."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "vram_gb": {"type": "number", "description": "Available GPU VRAM in GB (default: 8)"},
            },
            "additionalProperties": False,
        },
    },
    {
        "name": "hd_task_matrix",
        "description": (
            "Query individual task x language x arm outcomes from round2_holdout_ab_30bug.json "
            "with optional filters for repo, lang (en|zh), arm, and discordant-only diff."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "repo": {"type": "string", "description": "Substring filter on repo name (e.g., django, sympy, pytest)"},
                "lang": {"type": "string", "enum": ["en", "zh"], "description": "Filter by prompt language"},
                "arm": {"type": "string", "enum": ["base", "r1_ep3", "r2_ep3", "blend_50_50"], "description": "Filter to one arm"},
                "only_diff": {"type": "boolean", "description": "Only return rows where arms disagree", "default": False},
            },
            "additionalProperties": False,
        },
    },
]


def _jsonrpc_error(req_id: Any, code: int, message: str) -> dict[str, Any]:
    return {"jsonrpc": "2.0", "id": req_id, "error": {"code": code, "message": message}}


def _tool_text(payload: dict[str, Any]) -> dict[str, Any]:
    return {"content": [{"type": "text", "text": json.dumps(payload, ensure_ascii=False, indent=2)}]}


def _run_export_gguf(adapter_dir: str, output_dir: str) -> dict[str, Any]:
    root = Path(__file__).resolve().parent.parent
    script = root / "scripts" / "run_cloud_round1_gguf.py"
    res = subprocess.run(
        [
            sys.executable,
            str(script),
            "--export-only-dir",
            adapter_dir,
            "--output-dir",
            output_dir,
        ],
        check=False,
        capture_output=True,
        text=True,
        cwd=str(root),
    )
    return {
        "returncode": res.returncode,
        "adapter_dir": adapter_dir,
        "output_dir": output_dir,
        "stdout": res.stdout.strip(),
        "stderr": res.stderr.strip(),
    }


def _handle_request(req: dict[str, Any]) -> dict[str, Any] | None:
    method = req.get("method", "")
    req_id = req.get("id")
    if method == "notifications/initialized":
        return None
    if method == "ping":
        return {"jsonrpc": "2.0", "id": req_id, "result": {}}
    if method == "initialize":
        return {
            "jsonrpc": "2.0",
            "id": req_id,
            "result": {
                "protocolVersion": "2024-11-05",
                "capabilities": {"tools": {}},
                "serverInfo": {"name": "harness-distill", "version": __version__},
            },
        }
    if method == "tools/list":
        return {"jsonrpc": "2.0", "id": req_id, "result": {"tools": TOOLS}}
    if method == "tools/call":
        params = req.get("params")
        if not isinstance(params, dict):
            return _jsonrpc_error(req_id, -32602, "params must be an object")
        name = params.get("name")
        args = params.get("arguments")
        if args is None:
            args = {}
        if not isinstance(args, dict):
            return _jsonrpc_error(req_id, -32602, "arguments must be an object")

        if name == "hd_doctor":
            offline = args.get("offline", False)
            if not isinstance(offline, bool):
                return _jsonrpc_error(req_id, -32602, "'offline' must be a boolean")
            result = _tool_text(build_doctor_payload(offline=offline))
        elif name == "hd_benchmarks":
            result = _tool_text(_load_benchmark_metrics())
        elif name == "hd_quickstart":
            result = _tool_text(build_quickstart_payload())
        elif name == "hd_vram_plan":
            vram_gb = args.get("vram_gb", 8.0)
            if not isinstance(vram_gb, (int, float)) or isinstance(vram_gb, bool) or vram_gb <= 0:
                return _jsonrpc_error(req_id, -32602, "'vram_gb' must be a positive number")
            result = _tool_text(build_vram_plan_payload(vram_gb=float(vram_gb)))
        elif name == "hd_task_matrix":
            only_diff = args.get("only_diff", False)
            if not isinstance(only_diff, bool):
                return _jsonrpc_error(req_id, -32602, "'only_diff' must be a boolean")
            try:
                payload = build_task_matrix_payload(
                    repo=args.get("repo"),
                    lang=args.get("lang"),
                    arm=args.get("arm"),
                    only_diff=only_diff,
                )
            except ValueError as exc:
                return _jsonrpc_error(req_id, -32602, str(exc))
            result = _tool_text(payload)
        elif name == "hd_export_qwen4_gguf":
            adapter_dir = args.get("adapter_dir")
            output_dir = args.get("output_dir")
            if not isinstance(adapter_dir, str) or not adapter_dir.strip():
                return _jsonrpc_error(req_id, -32602, "Missing or invalid required string parameter 'adapter_dir'")
            if not isinstance(output_dir, str) or not output_dir.strip():
                return _jsonrpc_error(req_id, -32602, "Missing or invalid required string parameter 'output_dir'")
            result = _tool_text(_run_export_gguf(adapter_dir, output_dir))
        else:
            return _jsonrpc_error(req_id, -32601, f"Unknown tool: {name}")

        return {"jsonrpc": "2.0", "id": req_id, "result": result}

    return _jsonrpc_error(req_id, -32601, f"Unsupported method: {method}")


def _write_message(resp: dict[str, Any], framed: bool) -> None:
    body = json.dumps(resp, ensure_ascii=False)
    if framed:
        raw = body.encode("utf-8")
        sys.stdout.buffer.write(f"Content-Length: {len(raw)}\r\n\r\n".encode("ascii") + raw)
        sys.stdout.buffer.flush()
    else:
        sys.stdout.write(body + "\n")
        sys.stdout.flush()


def _read_next_message(stream: Any) -> tuple[dict[str, Any] | None, bool, str | None]:
    """Read one JSON-RPC message (either Content-Length framed or newline-delimited)."""
    while True:
        raw_line = stream.readline()
        if not raw_line:
            return None, False, None
        line = raw_line.decode("utf-8", errors="replace").strip()
        if not line:
            continue
        if line.lower().startswith("content-length:"):
            try:
                length = int(line.split(":", 1)[1].strip())
            except ValueError as exc:
                return None, True, f"Invalid Content-Length header: {exc}"
            while True:
                hdr = stream.readline()
                if not hdr or hdr in (b"\r\n", b"\n"):
                    break
            body = stream.read(length)
            try:
                return json.loads(body.decode("utf-8")), True, None
            except (UnicodeDecodeError, json.JSONDecodeError) as exc:
                return None, True, str(exc)
        try:
            return json.loads(line), False, None
        except json.JSONDecodeError as exc:
            return None, False, str(exc)


def serve_stdio() -> int:
    stream = sys.stdin.buffer
    while True:
        req, framed, err = _read_next_message(stream)
        if err is not None:
            _write_message(_jsonrpc_error(None, -32700, err), framed=framed)
            continue
        if req is None:
            break
        if not isinstance(req, dict):
            _write_message(_jsonrpc_error(None, -32600, "Invalid Request: expected JSON object"), framed=framed)
            continue
        resp = _handle_request(req)
        if resp is not None:
            _write_message(resp, framed=framed)
    return 0


if __name__ == "__main__":
    raise SystemExit(serve_stdio())
