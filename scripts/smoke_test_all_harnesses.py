#!/usr/bin/env python3
"""Live-test every enabled harness against local 127.0.0.1:8080 on one smoke bug."""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from rsi_lab.config import AppConfig
from rsi_lab.harnesses import run_harness
from rsi_lab.llm_client import OpenAIClient
from rsi_lab.sandbox import WorktreeSandbox, load_tasks
from rsi_lab.translator import build_bugfix_prompt


def main() -> None:
    parser = argparse.ArgumentParser(description="Live-test all enabled harnesses on a single task.")
    parser.add_argument("--tasks", default=None)
    parser.add_argument("--task-index", type=int, default=0)
    parser.add_argument("--harnesses", default=None, help="Comma-separated harness names (default: all enabled)")
    parser.add_argument("--timeout", type=int, default=180)
    args = parser.parse_args()

    cfg = AppConfig.load()
    cfg.funnel.per_trial_timeout_sec = args.timeout
    tasks = load_tasks(Path(args.tasks) if args.tasks else cfg.paths["tasks_file"])
    task = tasks[args.task_index]

    if args.harnesses:
        harness_list = [h.strip() for h in args.harnesses.split(",") if h.strip()]
    else:
        harness_list = [name for name, hcfg in cfg.harnesses.items() if hcfg.get("enabled")]

    client = OpenAIClient(cfg.llm)
    prompt = build_bugfix_prompt(task.problem_statement, task.repo, "en")
    results = []

    print(f"[smoke] Task: {task.task_id} | Harnesses: {harness_list}", flush=True)
    for h in harness_list:
        print(f"\n--- Testing harness: {h} ---", flush=True)
        sb = WorktreeSandbox(task, cfg.paths["worktrees_root"], f"livecheck__{h}__{int(time.time())}")
        wd = sb.setup()
        try:
            run_res = run_harness(cfg, client, h, wd, prompt, "en")
            ev = sb.verify()
        finally:
            sb.cleanup()

        row = {
            "harness": h,
            "passed": ev.passed,
            "cheating": ev.cheating_detected,
            "success_exit": run_res.success_exit,
            "duration_sec": run_res.duration_sec,
            "turns": run_res.turns,
            "patch_bytes": len(ev.agent_patch),
            "trace_bytes": len(run_res.raw_trace),
            "error": run_res.error,
            "stderr_tail": run_res.stderr[-400:] if run_res.stderr else "",
            "test_stderr_tail": ev.test_stderr[-300:] if ev.test_stderr else "",
        }
        results.append(row)
        print(
            f"  result: passed={row['passed']} exit_ok={row['success_exit']} "
            f"dur={row['duration_sec']}s patch={row['patch_bytes']}B trace={row['trace_bytes']}B "
            f"err={row['error']!r}",
            flush=True,
        )
        if not row["passed"] and row["stderr_tail"]:
            print(f"  stderr: {row['stderr_tail']}", flush=True)

    out_path = cfg.paths["runs_dir"] / "live_6harness_smoke.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n[saved] {out_path}", flush=True)


if __name__ == "__main__":
    main()
