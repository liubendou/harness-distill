#!/usr/bin/env python3
"""Expand strictly held-out SWE-bench Verified eval set from 7 to 20 tasks (0% overlap with train)."""
from __future__ import annotations

import json
import subprocess
import sys
from collections import defaultdict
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


TARGET_NEW_QUOTA = {
    "sympy/sympy": 4,
    "pytest-dev/pytest": 3,
    "django/django": 3,
    "sphinx-doc/sphinx": 2,
    "pylint-dev/pylint": 1,
    "psf/requests": 1,  # fallback buffer
}


def main() -> None:
    cfg = AppConfig.load()
    train_tasks = load_tasks(cfg.root_dir / "data/tasks/round1_train_pool.jsonl")
    orig_holdout = load_tasks(cfg.root_dir / "data/tasks/eval_holdout.jsonl")
    used_ids = {t.task_id for t in train_tasks} | {t.task_id for t in orig_holdout}
    print(f"[init] Existing train={len(train_tasks)}, holdout={len(orig_holdout)}, excluded={len(used_ids)}", flush=True)

    raw_rows = json.loads((cfg.root_dir / "data/tasks/swebench_verified_raw500.json").read_text(encoding="utf-8"))
    by_repo: dict[str, list[dict]] = defaultdict(list)
    for row in raw_rows:
        if row["instance_id"] not in used_ids and row["repo"] in TARGET_NEW_QUOTA:
            by_repo[row["repo"]].append(row)

    py310 = str((cfg.paths["venvs_root"] / "py310_swebench" / "bin" / "python").resolve())
    py39 = str((cfg.paths["venvs_root"] / "py39_swebench" / "bin" / "python").resolve())
    py_candidates = [py310, py39]

    new_tasks: list[TaskSpec] = []
    target_total_new = 13

    # First pass: honor per-repo diversity quotas; second pass: top up from sympy/django if needed
    for pass_idx, quotas in enumerate([
        TARGET_NEW_QUOTA,
        {"sympy/sympy": 8, "django/django": 6, "pytest-dev/pytest": 5, "sphinx-doc/sphinx": 4},
    ]):
        for repo, quota in quotas.items():
            if len(new_tasks) >= target_total_new:
                break
            already_repo = sum(1 for t in new_tasks if t.repo == repo)
            need = min(quota - already_repo, target_total_new - len(new_tasks))
            if need <= 0:
                continue
            candidates = sorted(
                [r for r in by_repo.get(repo, []) if r["instance_id"] not in used_ids],
                key=_ver_sort_key,
                reverse=True,
            )
            if not candidates:
                continue
            fetch_batch = candidates[: need + 8]
            repo_dir = _ensure_commits_fetched(
                repo,
                [r["base_commit"] for r in fetch_batch],
                cfg.paths["repos_cache"],
            )
            print(f"\n=== Pass {pass_idx+1}: verifying {repo} (need={need}, candidates={len(fetch_batch)}) ===", flush=True)
            for row in fetch_batch:
                if need <= 0 or len(new_tasks) >= target_total_new:
                    break
                if row["instance_id"] in used_ids:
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
                task = TaskSpec(
                    task_id=row["instance_id"],
                    repo=repo,
                    repo_path=str(repo_dir),
                    base_commit=row["base_commit"],
                    problem_statement=row["problem_statement"],
                    fail_to_pass=f2p,
                    pass_to_pass=p2p[:12],
                    test_patch=test_patch,
                    protected_paths=protected,
                    python_bin=py310,
                    metadata={"dataset": "SWE-bench_Verified", "version": row.get("version", ""), "split": "holdout_ext13"},
                )
                good_py = _preflight_task(task, cfg, py_candidates)
                if good_py:
                    task.python_bin = good_py
                    used_ids.add(task.task_id)
                    new_tasks.append(task)
                    need -= 1
                    print(
                        f"  [VERIFIED {len(new_tasks):2d}/{target_total_new}] {task.task_id:30s} "
                        f"({repo}, env={Path(good_py).parent.parent.name})",
                        flush=True,
                    )

    assert len(new_tasks) == target_total_new, f"Only verified {len(new_tasks)}/{target_total_new} new tasks"
    all_20 = list(orig_holdout) + new_tasks
    # Final zero-overlap guard
    train_ids = {t.task_id for t in train_tasks}
    assert not ({t.task_id for t in all_20} & train_ids), "FATAL: overlap between train and holdout!"

    ext13_path = cfg.root_dir / "data/tasks/eval_holdout_ext13.jsonl"
    all20_path = cfg.root_dir / "data/tasks/eval_holdout_20.jsonl"
    save_tasks(new_tasks, ext13_path)
    save_tasks(all_20, all20_path)
    print(f"\n[DONE] Saved {len(new_tasks)} new tasks -> {ext13_path}")
    print(f"[DONE] Saved {len(all_20)} total strictly held-out tasks -> {all20_path}")


if __name__ == "__main__":
    main()
