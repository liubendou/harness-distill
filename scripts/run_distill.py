#!/usr/bin/env python3
"""Stage A.2 runner: Shell-Stripping Skill Extraction + Cross-Lingual Canonical Reconstruction."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from rsi_lab.config import AppConfig
from rsi_lab.distiller import ShellStrippingDistiller
from rsi_lab.funnel import TaskOutcome
from rsi_lab.llm_client import OpenAIClient
from rsi_lab.sandbox import load_tasks


def main() -> None:
    parser = argparse.ArgumentParser(description="Shell-strip winning trajectories and reconstruct clean gold data.")
    parser.add_argument("--run-dir", required=True, help="Existing funnel run directory containing outcomes.jsonl")
    parser.add_argument("--tasks", default=None, help="Path to tasks.jsonl")
    parser.add_argument("--config", default=None)
    parser.add_argument(
        "--include-l1",
        action="store_true",
        help="Also include L1 baseline wins as replay anchors to prevent forgetting",
    )
    args = parser.parse_args()

    cfg = AppConfig.load(args.config)
    run_dir = Path(args.run_dir).resolve()
    outcomes_path = run_dir / "outcomes.jsonl"
    if not outcomes_path.exists():
        print(f"Missing {outcomes_path}", file=sys.stderr)
        sys.exit(1)

    tasks_path = Path(args.tasks) if args.tasks else cfg.paths["tasks_file"]
    tasks_by_id = {t.task_id: t for t in load_tasks(tasks_path)}
    outcomes = [
        TaskOutcome(**json.loads(line))
        for line in outcomes_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]

    client = OpenAIClient(cfg.llm)
    distiller = ShellStrippingDistiller(cfg, client, run_dir)
    summary = distiller.run(tasks_by_id, outcomes, include_l1=args.include_l1)
    print("\n=== Shell-Stripping Distillation Summary ===")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
