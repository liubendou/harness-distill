#!/usr/bin/env python3
"""Minimal zero-dependency stdio MCP (Model Context Protocol) server for HarnessDistill.

Exposes three structured tools for Claude Code, Cursor, Codex, and Antigravity:
  - hd_doctor: Check local llama-server health and installed coding harnesses.
  - hd_benchmarks: Return reproducible Round-1 funnel and held-out A/B statistics.
  - hd_export_qwen4_gguf: Convert a Qwen4 (qwen4exp) PEFT LoRA checkpoint to llama.cpp GGUF.
"""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

from .cli import _cmd_doctor
from .config import AppConfig


TOOLS = [
    {
        "name": "hd_doctor",
        "description": "Inspect local OpenAI/llama-server health and verify installed agent harnesses (direct_react, pi, claude_code, codex, opencode, dsh).",
        "inputSchema": {"type": "object", "properties": {}, "additionalProperties": False},
    },
    {
        "name": "hd_benchmarks",
        "description": "Return reproducible HarnessDistill Round-1 SWE-bench harvest funnel metrics, held-out Base vs LoRA A/B results, and exact McNemar p-values.",
        "inputSchema": {"type": "object", "properties": {}, "additionalProperties": False},
    },
    {
        "name": "hd_export_qwen4_gguf",
        "description": "Export a Qwen4-35B-A3B (qwen4exp) PEFT safetensors adapter to a llama.cpp-compatible GGUF LoRA file with exact block-diagonal attn_qkv_gate fusion.",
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
]


def _run_cli_json(sub_args: list[str]) -> str:
    res = subprocess.run(
        [sys.executable, "-m", "rsi_lab.cli", *sub_args],
        capture_output=True,
        text=True,
        cwd=str(Path(__file__).resolve().parent.parent),
    )
    if res.returncode != 0:
        return json.dumps({"error": res.stderr.strip() or res.stdout.strip(), "returncode": res.returncode})
    return res.stdout.strip()


def _handle_request(req: dict) -> dict | None:
    method = req.get("method", "")
    req_id = req.get("id")
    if method == "notifications/initialized":
        return None
    if method == "initialize":
        return {
            "jsonrpc": "2.0",
            "id": req_id,
            "result": {
                "protocolVersion": "2024-11-05",
                "capabilities": {"tools": {}},
                "serverInfo": {"name": "harness-distill", "version": "0.1.0"},
            },
        }
    if method == "tools/list":
        return {"jsonrpc": "2.0", "id": req_id, "result": {"tools": TOOLS}}
    if method == "tools/call":
        params = req.get("params") or {}
        name = params.get("name")
        args = params.get("arguments") or {}
        if name == "hd_doctor":
            text = _run_cli_json(["doctor", "--json"])
        elif name == "hd_benchmarks":
            text = _run_cli_json(["benchmarks", "--json"])
        elif name == "hd_export_qwen4_gguf":
            text = _run_cli_json([
                "export-gguf",
                "--adapter-dir", str(args["adapter_dir"]),
                "--output-dir", str(args["output_dir"]),
                "--json",
            ])
        else:
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "error": {"code": -32601, "message": f"Unknown tool: {name}"},
            }
        return {
            "jsonrpc": "2.0",
            "id": req_id,
            "result": {"content": [{"type": "text", "text": text}]},
        }
    return {
        "jsonrpc": "2.0",
        "id": req_id,
        "error": {"code": -32601, "message": f"Unsupported method: {method}"},
    }


def serve_stdio() -> int:
    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        try:
            req = json.loads(line)
            resp = _handle_request(req)
            if resp is not None:
                sys.stdout.write(json.dumps(resp) + "\n")
                sys.stdout.flush()
        except Exception as exc:
            sys.stdout.write(json.dumps({"jsonrpc": "2.0", "id": None, "error": {"code": -32700, "message": str(exc)}}) + "\n")
            sys.stdout.flush()
    return 0


if __name__ == "__main__":
    raise SystemExit(serve_stdio())
