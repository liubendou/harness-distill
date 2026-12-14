#!/usr/bin/env python3
"""Clone diverse pure-Python SWE-bench Verified repos, pre-flight verify every task
across py310/py39 sandboxes, and build stratified train + held-out A/B eval splits.
"""
from __future__ import annotations

import argparse
import json
import os
import random
import subprocess
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from rsi_lab.config import AppConfig
from rsi_lab.sandbox import TaskSpec, WorktreeSandbox, save_tasks


DEFAULT_PER_REPO_QUOTA = {
    "pytest-dev/pytest": 19,
    "pallets/flask": 1,
    "psf/requests": 8,
    "pylint-dev/pylint": 10,
    "sphinx-doc/sphinx": 14,
    "sympy/sympy": 16,
    "django/django": 20,
}


def _extract_patch_paths(patch_text: str) -> list[str]:
    paths: list[str] = []
    for line in patch_text.splitlines():
        if line.startswith("+++ b/"):
            p = line[6:].strip()
            if p and p != "/dev/null" and p not in paths:
                paths.append(p)
    return paths


def _ensure_commits_fetched(repo: str, commits: list[str], cache_dir: Path) -> Path:
    """Fast shallow fetch of ONLY the exact needed base_commits (10x-25x smaller than full clone)."""
    dest = cache_dir / repo.replace("/", "__")
    url = f"https://github.com/{repo}.git"
    if not (dest / ".git").exists():
        dest.mkdir(parents=True, exist_ok=True)
        subprocess.run(["git", "init", "-q"], cwd=str(dest), check=True)
        subprocess.run(["git", "remote", "add", "origin", url], cwd=str(dest), check=True)

    missing = []
    for sha in commits:
        chk = subprocess.run(
            ["git", "-C", str(dest), "cat-file", "-e", f"{sha}^{{commit}}"],
            capture_output=True,
        )
        if chk.returncode != 0:
            missing.append(sha)

    if not missing:
        print(f"[cache-hit] {repo} ({len(commits)} commits already local)", flush=True)
        return dest

    print(f"[shallow-fetch] {repo}: fetching {len(missing)} exact commits (--depth=1)...", flush=True)
    batch_size = 6
    for i in range(0, len(missing), batch_size):
        chunk = missing[i : i + batch_size]
        res = subprocess.run(
            ["git", "-C", str(dest), "fetch", "--no-tags", "--depth=1", "origin", *chunk],
            capture_output=True,
            text=True,
            timeout=180,
        )
        if res.returncode != 0:
            print(f"  [warn] batch fetch failed for {repo} ({chunk[:2]}): {res.stderr[-180:].strip()}", flush=True)
            for sha in chunk:
                try:
                    subprocess.run(
                        ["git", "-C", str(dest), "fetch", "--no-tags", "--depth=1", "origin", sha],
                        capture_output=True,
                        text=True,
                        timeout=90,
                    )
                except subprocess.TimeoutExpired:
                    print(f"  [warn] timeout fetching {repo}@{sha[:8]}", flush=True)
    return dest


def _ver_sort_key(row: dict) -> tuple:
    ver = str(row.get("version") or "0")
    nums = []
    for part in ver.replace("-", ".").split("."):
        try:
            nums.append(int(part))
        except ValueError:
            nums.append(0)
    return tuple(nums)


def _preflight_task(task: TaskSpec, cfg: AppConfig, python_candidates: list[str]) -> str | None:
    """Return the first python_bin where test_patch applies, FAIL_TO_PASS fails, and PASS_TO_PASS passes."""
    for py_bin in python_candidates:
        if not Path(py_bin).exists():
            continue
        task.python_bin = py_bin
        sb = WorktreeSandbox(task, cfg.paths["worktrees_root"], f"pf_{Path(py_bin).parent.parent.name}")
        wd = sb.setup()
        try:
            if task.test_patch.strip():
                ap = subprocess.run(
                    ["git", "-C", str(wd), "apply", "--whitespace=nowarn", "-"],
                    input=task.test_patch,
                    capture_output=True,
                    text=True,
                )
                if ap.returncode != 0:
                    return None
            env = os.environ.copy()
            env["PYTHONDONTWRITEBYTECODE"] = "1"
            py_paths = ([str(wd / "src")] if (wd / "src").is_dir() else []) + [str(wd)]
            env["PYTHONPATH"] = ":".join(py_paths)
            env["PATH"] = f"{Path(py_bin).parent}:{env.get('PATH', '')}"

            f2p_ok, f2p_out, f2p_err = sb._run_pytest_targets(task.fail_to_pass, env, 45)
            if f2p_ok:
                # Unexpected pass on buggy commit — skip
                continue
            # Ensure failure is a genuine test failure, not ImportError/SyntaxError/ModuleNotFoundError
            combined_f2p = f2p_out + "\n" + f2p_err
            if any(bad in combined_f2p for bad in ("ModuleNotFoundError", "SyntaxError: invalid syntax", "No module named")):
                continue
            p2p_ok, _, _ = sb._run_pytest_targets(task.pass_to_pass[:4], env, 45)
            if p2p_ok:
                return py_bin
        finally:
            sb.cleanup()
    return None


def main() -> None:
    parser = argparse.ArgumentParser(description="Build verified multi-repo SWE-bench train & holdout pools.")
    parser.add_argument(
        "--raw",
        default="data/tasks/swebench_verified_raw500.json",
        help="Cached SWE-bench Verified 500 JSON",
    )
    parser.add_argument(
        "--repos",
        default=",".join(DEFAULT_PER_REPO_QUOTA.keys()),
        help="Comma-separated repos to include",
    )
    parser.add_argument("--holdout-ratio", type=float, default=0.2, help="Fraction per repo held out for A/B eval")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    cfg = AppConfig.load()
    raw_rows = json.loads((cfg.root_dir / args.raw).read_text(encoding="utf-8"))
    selected_repos = [r.strip() for r in args.repos.split(",") if r.strip()]

    py310 = str((cfg.paths["venvs_root"] / "py310_swebench" / "bin" / "python").resolve())
    py39 = str((cfg.paths["venvs_root"] / "py39_swebench" / "bin" / "python").resolve())
    py_candidates = [py310, py39]

    by_repo: dict[str, list[dict]] = defaultdict(list)
    for row in raw_rows:
        if row["repo"] in selected_repos:
            by_repo[row["repo"]].append(row)

    verified_by_repo: dict[str, list[TaskSpec]] = defaultdict(list)

    for repo in selected_repos:
        quota = DEFAULT_PER_REPO_QUOTA.get(repo, 10)
        candidates = sorted(by_repo.get(repo, []), key=_ver_sort_key, reverse=True)
        if not candidates:
            continue
        fetch_candidates = candidates[: quota + 6]
        repo_dir = _ensure_commits_fetched(
            repo,
            [r["base_commit"] for r in fetch_candidates],
            cfg.paths["repos_cache"],
        )
        print(f"\n=== Pre-flight verifying {repo} (target={quota}, fetched={len(fetch_candidates)}) ===", flush=True)

        for row in fetch_candidates:
            if len(verified_by_repo[repo]) >= quota:
                break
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
                metadata={"dataset": "SWE-bench_Verified", "version": row.get("version", "")},
            )
            good_py = _preflight_task(task, cfg, py_candidates)
            if good_py:
                task.python_bin = good_py
                env_tag = Path(good_py).parent.parent.name
                verified_by_repo[repo].append(task)
                print(
                    f"  [READY] {task.task_id:30s} ver={task.metadata['version']:5s} env={env_tag} "
                    f"({len(verified_by_repo[repo])}/{quota})",
                    flush=True,
                )

    # Stratified train / holdout split (deterministic seed)
    rng = random.Random(args.seed)
    train_pool: list[TaskSpec] = []
    eval_holdout: list[TaskSpec] = []
    for repo, tlist in verified_by_repo.items():
        shuffled = list(tlist)
        rng.shuffle(shuffled)
        if len(shuffled) >= 4:
            n_hold = max(1, round(len(shuffled) * args.holdout_ratio))
            eval_holdout.extend(shuffled[:n_hold])
            train_pool.extend(shuffled[n_hold:])
        else:
            train_pool.extend(shuffled)

    # Interleave train_pool across repos so even early batches cover ALL repos!
    grouped_train: dict[str, list[TaskSpec]] = defaultdict(list)
    for t in train_pool:
        grouped_train[t.repo].append(t)
    interleaved_train: list[TaskSpec] = []
    while any(grouped_train.values()):
        for repo in selected_repos:
            if grouped_train[repo]:
                interleaved_train.append(grouped_train[repo].pop(0))

    train_out = cfg.root_dir / "data/tasks/round1_train_pool.jsonl"
    holdout_out = cfg.root_dir / "data/tasks/eval_holdout.jsonl"
    save_tasks(interleaved_train, train_out)
    save_tasks(eval_holdout, holdout_out)

    summary = {
        "total_verified": len(interleaved_train) + len(eval_holdout),
        "train_pool_count": len(interleaved_train),
        "eval_holdout_count": len(eval_holdout),
        "by_repo": {r: len(v) for r, v in verified_by_repo.items()},
        "train_file": str(train_out),
        "holdout_file": str(holdout_out),
    }
    (cfg.root_dir / "data/tasks/pool_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print("\n=== Pool Build Summary ===")
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
