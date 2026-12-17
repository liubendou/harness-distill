#!/usr/bin/env python3
"""Safely expand Round-2 disjoint SWE-bench Verified pool from 48 -> 120 verified tasks.

Writes to a brand-new output file (`data/tasks/round2_train_pool_120.jsonl`) starting
from an exact copy of `round2_train_pool.jsonl` (so any live harvest reading the 48-task
file is untouched). Strictly guarantees 0% overlap with:
  - data/tasks/round1_train_pool.jsonl (40 Round-1 training bugs)
  - data/tasks/eval_holdout_20.jsonl   (20 strictly held-out evaluation bugs)
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from rsi_lab.config import AppConfig
from rsi_lab.sandbox import TaskSpec, load_tasks, save_tasks
from scripts.build_swebench_pool import (
    _ensure_commits_fetched,
    _extract_patch_paths,
    _preflight_task,
    _ver_sort_key,
)


def main() -> None:
    parser = argparse.ArgumentParser(description="Expand Round-2 disjoint SWE-bench pool safely.")
    parser.add_argument("--base", default="data/tasks/round2_train_pool.jsonl")
    parser.add_argument("--out", default="data/tasks/round2_train_pool_120.jsonl")
    parser.add_argument("--target", type=int, default=120)
    parser.add_argument("--offline-only", action="store_true", help="Skip git fetch; verify only locally cached commits")
    args = parser.parse_args()

    cfg = AppConfig.load()
    r1_train = load_tasks(cfg.root_dir / "data/tasks/round1_train_pool.jsonl")
    eval20 = load_tasks(cfg.root_dir / "data/tasks/eval_holdout_20.jsonl")
    base_tasks = load_tasks(cfg.root_dir / args.base)

    out_path = cfg.root_dir / args.out
    if out_path.exists():
        verified = load_tasks(out_path)
        print(f"[resume] Loaded {len(verified)} verified tasks from {out_path}", flush=True)
    else:
        verified = list(base_tasks)
        save_tasks(verified, out_path)
        print(f"[init] Seeded {len(verified)} base tasks from {args.base} -> {out_path}", flush=True)

    excluded_ids = {t.task_id for t in r1_train} | {t.task_id for t in eval20} | {t.task_id for t in verified}
    raw_rows = json.loads((cfg.root_dir / "data/tasks/swebench_verified_raw500.json").read_text(encoding="utf-8"))

    # Focus on fast, already-cached repos with highest remaining disjoint yield
    target_quotas = {
        "sympy/sympy": 50,
        "django/django": 100,   # easily fills remaining slots up to --target 120+
    }

    by_repo: dict[str, list[dict]] = defaultdict(list)
    for row in raw_rows:
        if row["instance_id"] not in excluded_ids and row["repo"] in target_quotas:
            by_repo[row["repo"]].append(row)

    py310 = str((cfg.paths["venvs_root"] / "py310_swebench" / "bin" / "python").resolve())
    py39 = str((cfg.paths["venvs_root"] / "py39_swebench" / "bin" / "python").resolve())
    py_candidates = [py310, py39]

    for repo, quota in target_quotas.items():
        if len(verified) >= args.target:
            break
        have_repo = sum(1 for t in verified if t.repo == repo)
        need = min(quota - have_repo, args.target - len(verified))
        if need <= 0:
            continue

        # Sort newest versions first (highest compatibility with py310_swebench)
        candidates = sorted(
            [r for r in by_repo.get(repo, []) if r["instance_id"] not in excluded_ids],
            key=_ver_sort_key,
            reverse=True,
        )
        print(f"\n=== Expanding {repo}: have={have_repo}, need={need}, candidates={len(candidates)} ===", flush=True)

        # Fetch & verify in clean chunks of 24 so transient TLS errors don't block the whole repo
        for start in range(0, len(candidates), 24):
            if need <= 0 or len(verified) >= args.target:
                break
            batch = candidates[start : start + 24]
            repo_dir = cfg.paths["repos_cache"] / repo.replace("/", "__")
            if not args.offline_only:
                try:
                    repo_dir = _ensure_commits_fetched(
                        repo,
                        [r["base_commit"] for r in batch],
                        cfg.paths["repos_cache"],
                    )
                except Exception as e:
                    print(f"  [warn] batch fetch error ({repo} @{start}): {e}", flush=True)

            for row in batch:
                if need <= 0 or len(verified) >= args.target:
                    break
                iid = row["instance_id"]
                if iid in excluded_ids:
                    continue
                chk = subprocess.run(
                    ["git", "-C", str(repo_dir), "cat-file", "-e", f"{row['base_commit']}^{{commit}}"],
                    capture_output=True,
                )
                if chk.returncode != 0:
                    continue
                f2p = json.loads(row["FAIL_TO_PASS"]) if isinstance(row["FAIL_TO_PASS"], str) else row["FAIL_TO_PASS"]
                p2p = json.loads(row["PASS_TO_PASS"]) if isinstance(row["PASS_TO_PASS"], str) else row["PASS_TO_PASS"]
                test_patch = row.get("test_patch", "")
                protected = _extract_patch_paths(test_patch) or ["tests", "testing"]
                spec = TaskSpec(
                    task_id=iid,
                    repo=repo,
                    repo_path=str(repo_dir),
                    base_commit=row["base_commit"],
                    problem_statement=row["problem_statement"],
                    fail_to_pass=f2p,
                    pass_to_pass=p2p[:12],
                    test_patch=test_patch,
                    protected_paths=protected,
                    python_bin=py310,
                    metadata={
                        "dataset": "SWE-bench_Verified",
                        "version": row.get("version", ""),
                        "split": "round2_train_ext120",
                    },
                )
                good_py = _preflight_task(spec, cfg, py_candidates)
                excluded_ids.add(iid)
                if not good_py:
                    print(f"  [skip] {iid}", flush=True)
                    continue
                spec.python_bin = good_py
                verified.append(spec)
                need -= 1
                save_tasks(verified, out_path)
                print(
                    f"  [OK {len(verified):3d}/{args.target}] {iid} ({repo}, py={Path(good_py).parent.parent.name})",
                    flush=True,
                )

    r1_ids = {t.task_id for t in r1_train}
    e20_ids = {t.task_id for t in eval20}
    r2_ids = {t.task_id for t in verified}
    assert len(r2_ids & r1_ids) == 0, "LEAKAGE with Round-1 train!"
    assert len(r2_ids & e20_ids) == 0, "LEAKAGE with Holdout-20!"
    print(f"\n=== Expanded Round-2 Pool Complete ({len(verified)} tasks) ===", flush=True)
    print(f"Saved: {out_path}", flush=True)
    print(f"Repo distribution: {dict(Counter(t.repo for t in verified))}", flush=True)
    print("Leakage check vs Round-1 (40) & Holdout (20): 0 overlap VERIFIED.", flush=True)


if __name__ == "__main__":
    main()
