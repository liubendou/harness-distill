#!/usr/bin/env python3
"""Unified non-interactive CLI for HarnessDistill (supports --json and --yes)."""
from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
from pathlib import Path

from .config import AppConfig
from .llm_client import OpenAIClient


def _cmd_doctor(args: argparse.Namespace) -> int:
    cfg = AppConfig.load(args.config)
    harnesses_status = {}
    for name, hcfg in cfg.harnesses.items():
        if hcfg.get("kind") == "builtin":
            harnesses_status[name] = {"enabled": hcfg.get("enabled", True), "available": True, "kind": "builtin"}
        else:
            b = str(hcfg.get("binary", ""))
            avail = bool(b and (Path(b).exists() or shutil.which(b)))
            harnesses_status[name] = {"enabled": hcfg.get("enabled", True), "available": avail, "binary": b}

    llm_ok = False
    llm_detail = ""
    try:
        client = OpenAIClient(cfg.llm)
        models = client.health_check()
        llm_ok = True
        llm_detail = f"{len(models.get('data', []))} model(s) ready at {cfg.llm.base_url}"
    except Exception as exc:
        llm_detail = str(exc)

    payload = {
        "project": "harness-distill",
        "config_root": str(cfg.root_dir),
        "llm_endpoint": cfg.llm.base_url,
        "llm_model": cfg.llm.model,
        "llm_healthy": llm_ok,
        "llm_detail": llm_detail,
        "harnesses": harnesses_status,
    }
    if args.json:
        print(json.dumps(payload, ensure_ascii=False, indent=2))
    else:
        print(f"HarnessDistill Doctor | endpoint={cfg.llm.base_url} | healthy={llm_ok} ({llm_detail})")
        for name, st in harnesses_status.items():
            mark = "OK" if st["available"] else "MISSING"
            print(f"  - {name:14s}: {mark:7s} ({st.get('binary', st.get('kind'))})")
    return 0


def _cmd_export_gguf(args: argparse.Namespace) -> int:
    script = Path(__file__).resolve().parent.parent / "scripts" / "run_cloud_round1_gguf.py"
    cmd = [
        sys.executable,
        str(script),
        "--export-only-dir",
        args.adapter_dir,
        "--output-dir",
        args.output_dir,
    ]
    res = subprocess.run(cmd, capture_output=args.json, text=True)
    if args.json:
        print(json.dumps({
            "returncode": res.returncode,
            "adapter_dir": args.adapter_dir,
            "output_dir": args.output_dir,
            "stdout": res.stdout.strip(),
            "stderr": res.stderr.strip(),
        }, ensure_ascii=False, indent=2))
    return res.returncode


def _cmd_benchmark_stats(args: argparse.Namespace) -> int:
    script = Path(__file__).resolve().parent.parent / "benchmarks" / "reproduce_report.py"
    cmd = [sys.executable, str(script)]
    if args.json:
        cmd.append("--json")
    return subprocess.call(cmd)


def _cmd_mcp(args: argparse.Namespace) -> int:
    from .mcp_server import serve_stdio
    return serve_stdio()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="harness-distill",
        description="Multi-harness x multi-language RSI distillation into llama.cpp GGUF LoRA weights.",
    )
    parser.add_argument("--config", default=None, help="Optional path to config.json")
    parser.add_argument("--json", action="store_true", help="Emit machine-readable JSON output")
    parser.add_argument("-y", "--yes", action="store_true", help="Non-interactive mode (accept defaults)")
    sub = parser.add_subparsers(dest="command", required=True)

    p_doc = sub.add_parser("doctor", help="Check local LLM server health and installed agent harnesses")
    p_doc.add_argument("--json", action="store_true", help="Emit JSON output")
    p_doc.set_defaults(func=_cmd_doctor)

    p_exp = sub.add_parser("export-gguf", help="Convert a Qwen4 PEFT LoRA adapter (with fused attn_qkv_gate) to llama.cpp GGUF")
    p_exp.add_argument("--adapter-dir", required=True, help="Path to PEFT adapter_model.safetensors directory")
    p_exp.add_argument("--output-dir", required=True, help="Output directory for .gguf adapter")
    p_exp.add_argument("--json", action="store_true", help="Emit JSON output")
    p_exp.set_defaults(func=_cmd_export_gguf)

    p_bench = sub.add_parser("benchmarks", help="Print reproducible Round-1 funnel and held-out A/B statistics")
    p_bench.add_argument("--json", action="store_true", help="Emit JSON output")
    p_bench.set_defaults(func=_cmd_benchmark_stats)

    p_mcp = sub.add_parser("mcp", help="Run stdio MCP server (hd_doctor, hd_benchmarks, hd_export_qwen4_gguf)")
    p_mcp.set_defaults(func=_cmd_mcp)

    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
