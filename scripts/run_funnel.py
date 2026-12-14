#!/usr/bin/env python3
"""Stage A runner: 3-stage Multi-Harness x Multi-Language Upper-Bound Funnel."""
from __future__ import annotations

import argparse
import json
import shutil
import sys
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from rsi_lab.config import AppConfig
from rsi_lab.funnel import CascadeFunnelRunner
from rsi_lab.llm_client import OpenAIClient
from rsi_lab.sandbox import load_tasks


def check_environment(cfg: AppConfig, ping_llm: bool) -> None:
    print("=== Harness Availability ===")
    for name, hcfg in cfg.harnesses.items():
        enabled = hcfg.get("enabled", False)
        if hcfg.get("kind") == "builtin":
            status = "READY (builtin)"
        else:
            b = hcfg.get("binary", "")
            found = Path(b).exists() or shutil.which(b) is not None
            status = f"READY ({b})" if found else f"MISSING ({b})"
        print(f"  - {name:14s} enabled={str(enabled):5s} | {status}")

    if ping_llm:
        print("\n=== LLM Endpoint Check ===")
        client = OpenAIClient(cfg.llm)
        try:
            models = client.health_check()
            print(f"  [OK] {cfg.llm.base_url} -> {json.dumps(models, ensure_ascii=False)[:240]}")
        except Exception as exc:
            print(f"  [UNREACHABLE] {cfg.llm.base_url} -> {exc}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run 3-stage Multi-Harness x Multi-Language Funnel.")
    parser.add_argument("--config", default=None)
    parser.add_argument("--tasks", default=None, help="Path to tasks.jsonl")
    parser.add_argument("--run-name", default=None, help="Run directory name (for resume, pass same name)")
    parser.add_argument("--limit", type=int, default=None, help="Max tasks to run")
    parser.add_argument("--check-only", action="store_true", help="Check harness binaries (does NOT call GPU)")
    parser.add_argument("--ping-llm", action="store_true", help="Also ping 127.0.0.1:8080/v1/models")
    args = parser.parse_args()

    cfg = AppConfig.load(args.config)
    if args.check_only:
        check_environment(cfg, ping_llm=args.ping_llm)
        return

    tasks_path = Path(args.tasks) if args.tasks else cfg.paths["tasks_file"]
    tasks = load_tasks(tasks_path)
    if not tasks:
        print(f"No tasks found at {tasks_path}. Run scripts/prepare_tasks.py first.", file=sys.stderr)
        sys.exit(1)
    if args.limit:
        tasks = tasks[: args.limit]

    run_name = args.run_name or f"round1_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    run_dir = cfg.paths["runs_dir"] / run_name
    client = OpenAIClient(cfg.llm)

    print(f"[start] Funnel run '{run_name}' | tasks={len(tasks)} | endpoint={cfg.llm.base_url}")
    runner = CascadeFunnelRunner(cfg, client, run_dir)
    summary = runner.run_all(tasks)
    print("\n=== Funnel Summary ===")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
