#!/usr/bin/env python3
"""Quick live status dashboard for Round-1 local RSI autopilot."""
from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
run_name = sys.argv[1] if len(sys.argv) > 1 else "round1_swebench"
run_dir = ROOT / "runs" / run_name

print(f"=== RSI Lab Status: {run_name} ===")
if (run_dir / "funnel_summary.json").exists():
    summary = json.loads((run_dir / "funnel_summary.json").read_text(encoding="utf-8"))
    print(json.dumps(summary, ensure_ascii=False, indent=2))
else:
    print("No funnel_summary.json yet.")

gold_path = run_dir / "round1_gold.jsonl"
if gold_path.exists():
    rows = [json.loads(l) for l in gold_path.read_text(encoding="utf-8").splitlines() if l.strip()]
    by_lang = Counter(r["language"] for r in rows)
    by_stage = Counter(r["source_stage"] for r in rows)
    by_repo = Counter(r["repo"] for r in rows)
    print(f"\nGold trajectories (`round1_gold.jsonl`): {len(rows)} samples ({gold_path.stat().st_size // 1024} KB)")
    print(f"  By language : {dict(by_lang)}")
    print(f"  By stage    : {dict(by_stage)}")
    print(f"  By repo     : {dict(by_repo)}")

bundle = run_dir / "cloud_upload_bundle.tar.gz"
if bundle.exists():
    print(f"\nCloud upload bundle READY: {bundle} ({bundle.stat().st_size // 1024} KB)")

log_file = run_dir / "autopilot.log"
if log_file.exists():
    lines = log_file.read_text(encoding="utf-8", errors="replace").splitlines()
    print("\nRecent autopilot.log tail:")
    for line in lines[-8:]:
        print(" ", line)
