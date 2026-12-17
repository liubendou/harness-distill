#!/usr/bin/env python3
"""Build a strictly disjoint, repo-balanced Round-2 SWE-bench Verified training pool.

Guarantees 0% overlap with:
  - data/tasks/round1_train_pool.jsonl (40 Round-1 training bugs)
  - data/tasks/eval_holdout_20.jsonl   (20 strictly held-out evaluation bugs)

Deliberately boosts repositories that were sparsely represented in Round 1
(`sphinx-doc/sphinx`, `django/django`, `pylint-dev/pylint`) while adding fresh
`sympy`, `pytest`, and `requests` tasks. Every selected bug is pre-flight
verified locally (base commit fails FAIL_TO_PASS tests, gold patch passes).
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

# Pass 1: deliberately balance repos sparse in Round 1 (sphinx had only 2, django 2, pylint 3)
PASS1_QUOTAS = {
    "sphinx-doc/sphinx": 15,
    "django/django": 14,
    "sympy/sympy": 12,
    "pylint-dev/pylint": 6,
    "pytest-dev/pytest": 2,
    "psf/requests": 1,
}

# Pass 2: fallback buffer if some older commits fail local venv pre-flight
PASS2_QUOTAS = {
    "sphinx-doc/sphinx": 20,
    "django/django": 20,
    "sympy/sympy": 20,
}


def main() -> None:
    parser = argparse.ArgumentParser(description="Build disjoint Round-2 repo-balanced SWE-bench pool.")
    parser.add_argument("--target", type=int, default=48, help="Target number of verified Round-2 tasks (default: 48)")
    parser.add_argument(
        "--out",
        default="data/tasks/round2_train_pool.jsonl",
        help="Output JSONL path relative to project root",
    )
    args = parser.parse_args()

    cfg = AppConfig.load()
    r1_train = load_tasks(cfg.root_dir / "data/tasks/round1_train_pool.jsonl")
    eval20 = load_tasks(cfg.root_dir / "data/tasks/eval_holdout_20.jsonl")
    excluded_ids = {t.task_id for t in r1_train} | {t.task_id for t in eval20}

    out_path = cfg.root_dir / args.out
    verified: list[TaskSpec] = []
    if out_path.exists():
        verified = load_tasks(out_path)
        excluded_ids |= {t.task_id for t in verified}
        print(f"[resume] Loaded {len(verified)} already-verified Round-2 tasks from {out_path}", flush=True)

    print(
        f"[init] Round-1 train={len(r1_train)}, Holdout-20={len(eval20)}, "
        f"Already-R2={len(verified)}, Target={args.target}",
        flush=True,
    )

    raw_rows = json.loads((cfg.root_dir / "data/tasks/swebench_verified_raw500.json").read_text(encoding="utf-8"))
    by_repo: dict[str, list[dict]] = defaultdict(list)
    for row in raw_rows:
        if row["instance_id"] not in excluded_ids and row["repo"] in PASS1_QUOTAS:
            by_repo[row["repo"]].append(row)

    py310 = str((cfg.paths["venvs_root"] / "py310_swebench" / "bin" / "python").resolve())
    py39 = str((cfg.paths["venvs_root"] / "py39_swebench" / "bin" / "python").resolve())
    py_candidates = [py310, py39]

    for pass_idx, quotas in enumerate([PASS1_QUOTAS, PASS2_QUOTAS], start=1):
        for repo, quota in quotas.items():
            if len(verified) >= args.target:
                break
            have_repo = sum(1 for t in verified if t.repo == repo)
            need = min(quota - have_repo, args.target - len(verified))
            if need <= 0:
                continue

            candidates = sorted(
                [r for r in by_repo.get(repo, []) if r["instance_id"] not in excluded_ids],
                key=_ver_sort_key,
                reverse=True,
            )
            if not candidates:
                continue

            fetch_batch = candidates[: need + 12]
            repo_dir = _ensure_commits_fetched(
                repo,
                [r["base_commit"] for r in fetch_batch],
                cfg.paths["repos_cache"],
            )
            print(
                f"\n=== Pass {pass_idx}: verifying {repo} (have={have_repo}, need={need}, batch={len(fetch_batch)}) ===",
                flush=True,
            )

            for row in fetch_batch:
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
                        "split": "round2_train",
                    },
                )
                good_py = _preflight_task(spec, cfg, py_candidates)
                if not good_py:
                    print(f"  [skip] {iid}: preflight failed", flush=True)
                    excluded_ids.add(iid)
                    continue

                spec.python_bin = good_py
                verified.append(spec)
                excluded_ids.add(iid)
                need -= 1
                # Incremental save so interrupted runs never lose progress
                save_tasks(verified, out_path)
                print(
                    f"  [OK {len(verified)}/{args.target}] {iid} (py={Path(good_py).parent.parent.name})",
                    flush=True,
                )

    # Final strict disjointness assertion
    r1_ids = {t.task_id for t in r1_train}
    e20_ids = {t.task_id for t in eval20}
    r2_ids = {t.task_id for t in verified}
    assert len(r2_ids & r1_ids) == 0, "LEAKAGE with Round-1 train!"
    assert len(r2_ids & e20_ids) == 0, "LEAKAGE with Holdout-20!"

    repo_counts = Counter(t.repo for t in verified)
    print(f"\n=== Round-2 Disjoint Pool Complete ({len(verified)} tasks) ===")
    print(f"Saved: {out_path}")
    print(f"Repo distribution: {dict(repo_counts)}")
    print("Leakage check vs Round-1 (40) & Holdout (20): 0 overlap VERIFIED.")


if __name__ == "__main__":
    main()
