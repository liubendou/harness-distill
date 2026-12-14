#!/usr/bin/env python3
"""Prepare bug-fixing task suites for RSI Multi-Harness x Multi-Language Lab.

Modes:
  1. `--source smoke`          Create 3 realistic multi-file local Python git repos with
                               real bugs & pytest suites (offline, zero network needed).
  2. `--source swebench-lite`  Download pure-Python real OSS repo tasks from HuggingFace
                               SWE-bench_Lite / SWE-bench_Verified, clone repos once into
                               `data/repos_cache`, and optionally create isolated venvs.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from rsi_lab.config import AppConfig
from rsi_lab.sandbox import TaskSpec, save_tasks


PURE_PYTHON_DEFAULT_REPOS = [
    "pytest-dev/pytest",
    "psf/requests",
    "pallets/flask",
    "pallets/click",
    "marshmallow-code/marshmallow",
    "sympy/sympy",
]


def _git_init_commit(repo_dir: Path, files: dict[str, str]) -> str:
    repo_dir.mkdir(parents=True, exist_ok=True)
    for rel, content in files.items():
        p = repo_dir / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(content, encoding="utf-8")
    subprocess.run(["git", "init", "-q"], cwd=str(repo_dir), check=True)
    subprocess.run(["git", "config", "user.email", "rsi-lab@local"], cwd=str(repo_dir), check=True)
    subprocess.run(["git", "config", "user.name", "RSI Lab"], cwd=str(repo_dir), check=True)
    subprocess.run(["git", "add", "."], cwd=str(repo_dir), check=True)
    subprocess.run(["git", "commit", "-q", "-m", "Initial buggy commit"], cwd=str(repo_dir), check=True)
    rev = subprocess.run(
        ["git", "rev-parse", "HEAD"], cwd=str(repo_dir), check=True, capture_output=True, text=True
    )
    return rev.stdout.strip()


def prepare_smoke_tasks(cfg: AppConfig, out_path: Path) -> list[TaskSpec]:
    """Build 3 realistic multi-file Python repos with subtle bugs for offline end-to-end testing."""
    cache_root = cfg.paths["repos_cache"] / "smoke_repos"
    tasks: list[TaskSpec] = []

    # Repo 1: Timezone-aware JWT expiry bug
    r1 = cache_root / "mini_auth"
    if r1.exists():
        import shutil
        shutil.rmtree(r1)
    c1 = _git_init_commit(
        r1,
        {
            "mini_auth/__init__.py": "from .tokens import is_token_expired, parse_expiry\n",
            "mini_auth/tokens.py": (
                "from datetime import datetime, timezone\n\n"
                "def parse_expiry(ts: str) -> datetime:\n"
                "    # Parses ISO-8601 timestamp (supports trailing Z)\n"
                "    if ts.endswith('Z'):\n"
                "        ts = ts[:-1] + '+00:00'\n"
                "    return datetime.fromisoformat(ts)\n\n"
                "def is_token_expired(exp_str: str, now_utc: datetime) -> bool:\n"
                "    exp = parse_expiry(exp_str)\n"
                "    # BUG: strips tzinfo directly instead of converting to UTC first!\n"
                "    exp_naive = exp.replace(tzinfo=None)\n"
                "    now_naive = now_utc.replace(tzinfo=None)\n"
                "    return exp_naive <= now_naive\n"
            ),
            "tests/test_tokens.py": (
                "from datetime import datetime, timezone\n"
                "from mini_auth import is_token_expired\n\n"
                "def test_utc_z_expired():\n"
                "    now = datetime(2026, 12, 11, 10, 0, tzinfo=timezone.utc)\n"
                "    assert is_token_expired('2026-12-11T09:59:59Z', now) is True\n\n"
                "def test_utc_z_valid():\n"
                "    now = datetime(2026, 12, 11, 10, 0, tzinfo=timezone.utc)\n"
                "    assert is_token_expired('2026-12-11T10:30:00Z', now) is False\n\n"
                "def test_non_utc_offset_conversion():\n"
                "    # 17:30+08:00 == 09:30 UTC, which is BEFORE 10:00 UTC -> must be expired!\n"
                "    now = datetime(2026, 12, 11, 10, 0, tzinfo=timezone.utc)\n"
                "    assert is_token_expired('2026-12-11T17:30:00+08:00', now) is True\n\n"
                "def test_negative_offset_still_valid():\n"
                "    # 06:30-05:00 == 11:30 UTC, which is AFTER 10:00 UTC -> must NOT be expired!\n"
                "    now = datetime(2026, 12, 11, 10, 0, tzinfo=timezone.utc)\n"
                "    assert is_token_expired('2026-12-11T06:30:00-05:00', now) is False\n"
            ),
        },
    )
    tasks.append(
        TaskSpec(
            task_id="smoke__mini_auth_tz",
            repo="smoke/mini_auth",
            repo_path=str(r1),
            base_commit=c1,
            problem_statement=(
                "In `mini_auth/tokens.py`, `is_token_expired(exp_str, now_utc)` returns incorrect results "
                "whenever `exp_str` carries a non-UTC timezone offset (e.g. `+08:00` or `-05:00`). "
                "Tokens issued with `+08:00` that already expired in UTC are treated as valid, and tokens "
                "with `-05:00` that are still valid in UTC are treated as expired. "
                "Naive timestamps without timezone info should still be assumed UTC."
            ),
            fail_to_pass=[
                "tests/test_tokens.py::test_non_utc_offset_conversion",
                "tests/test_tokens.py::test_negative_offset_still_valid",
            ],
            pass_to_pass=[
                "tests/test_tokens.py::test_utc_z_expired",
                "tests/test_tokens.py::test_utc_z_valid",
            ],
            protected_paths=["tests"],
            python_bin=sys.executable,
        )
    )

    # Repo 2: Case-insensitive HTTP header cache collision & mutation bug
    r2 = cache_root / "mini_http"
    if r2.exists():
        import shutil
        shutil.rmtree(r2)
    c2 = _git_init_commit(
        r2,
        {
            "mini_http/__init__.py": "from .headers import HeaderStore\n",
            "mini_http/headers.py": (
                "class HeaderStore:\n"
                "    def __init__(self, initial=None):\n"
                "        self._data = {}\n"
                "        if initial:\n"
                "            for k, v in initial.items():\n"
                "                self.set(k, v)\n\n"
                "    def set(self, key: str, value: str) -> None:\n"
                "        self._data[key] = value\n\n"
                "    def get(self, key: str, default=None):\n"
                "        # BUG: case-sensitive lookup and duplicate keys with different cases\n"
                "        return self._data.get(key, default)\n\n"
                "    def delete(self, key: str) -> None:\n"
                "        self._data.pop(key, None)\n\n"
                "    def items(self):\n"
                "        return list(self._data.items())\n"
            ),
            "tests/test_headers.py": (
                "from mini_http import HeaderStore\n\n"
                "def test_basic_set_get():\n"
                "    h = HeaderStore({'Content-Type': 'application/json'})\n"
                "    assert h.get('Content-Type') == 'application/json'\n\n"
                "def test_case_insensitive_lookup_and_overwrite():\n"
                "    h = HeaderStore({'Content-Type': 'text/plain'})\n"
                "    assert h.get('content-type') == 'text/plain'\n"
                "    h.set('CONTENT-TYPE', 'application/json')\n"
                "    assert h.get('Content-Type') == 'application/json'\n"
                "    assert len(h.items()) == 1\n\n"
                "def test_case_insensitive_delete():\n"
                "    h = HeaderStore({'X-Request-Id': 'abc'})\n"
                "    h.delete('x-request-id')\n"
                "    assert h.get('X-Request-Id') is None\n"
                "    assert len(h.items()) == 0\n"
            ),
        },
    )
    tasks.append(
        TaskSpec(
            task_id="smoke__mini_http_headers",
            repo="smoke/mini_http",
            repo_path=str(r2),
            base_commit=c2,
            problem_statement=(
                "`HeaderStore` in `mini_http/headers.py` must behave case-insensitively for `get`, `set`, "
                "and `delete` per HTTP RFC semantics. Setting `'CONTENT-TYPE'` after `'Content-Type'` must "
                "overwrite the existing entry without creating duplicate keys in `items()`."
            ),
            fail_to_pass=[
                "tests/test_headers.py::test_case_insensitive_lookup_and_overwrite",
                "tests/test_headers.py::test_case_insensitive_delete",
            ],
            pass_to_pass=["tests/test_headers.py::test_basic_set_get"],
            protected_paths=["tests"],
            python_bin=sys.executable,
        )
    )

    # Repo 3: Topological scheduler missing cycle detection & deterministic tie-breaking
    r3 = cache_root / "mini_dag"
    if r3.exists():
        import shutil
        shutil.rmtree(r3)
    c3 = _git_init_commit(
        r3,
        {
            "mini_dag/__init__.py": "from .scheduler import topo_sort, CycleError\n",
            "mini_dag/scheduler.py": (
                "class CycleError(ValueError):\n"
                "    pass\n\n"
                "def topo_sort(deps: dict[str, list[str]]) -> list[str]:\n"
                "    \"\"\"Return nodes ordered so every dependency appears before its dependents.\n"
                "    Ties must be broken lexicographically; cycles must raise CycleError.\n"
                "    \"\"\"\n"
                "    # BUG: ignores isolated dependency nodes, no deterministic order, silently drops cycles\n"
                "    indeg = {n: len(d) for n, d in deps.items()}\n"
                "    ready = [n for n, deg in indeg.items() if deg == 0]\n"
                "    order = []\n"
                "    while ready:\n"
                "        cur = ready.pop()\n"
                "        order.append(cur)\n"
                "        for node, dlist in deps.items():\n"
                "            if cur in dlist:\n"
                "                indeg[node] -= 1\n"
                "                if indeg[node] == 0:\n"
                "                    ready.append(node)\n"
                "    return order\n"
            ),
            "tests/test_scheduler.py": (
                "import pytest\n"
                "from mini_dag import topo_sort, CycleError\n\n"
                "def test_linear_chain():\n"
                "    assert topo_sort({'a': [], 'b': ['a'], 'c': ['b']}) == ['a', 'b', 'c']\n\n"
                "def test_implicit_leaf_and_lexicographic_order():\n"
                "    # 'z' and 'a' are implicit deps not listed as top-level keys\n"
                "    res = topo_sort({'m': ['z', 'a'], 'b': ['a']})\n"
                "    assert res == ['a', 'b', 'z', 'm']\n\n"
                "def test_cycle_raises():\n"
                "    with pytest.raises(CycleError):\n"
                "        topo_sort({'a': ['b'], 'b': ['a']})\n"
            ),
        },
    )
    tasks.append(
        TaskSpec(
            task_id="smoke__mini_dag_topo",
            repo="smoke/mini_dag",
            repo_path=str(r3),
            base_commit=c3,
            problem_statement=(
                "Fix `topo_sort(deps)` in `mini_dag/scheduler.py`:\n"
                "1. Nodes referenced only inside dependency lists (not present as top-level keys) must be included.\n"
                "2. Whenever multiple nodes are ready simultaneously, always pick the lexicographically smallest node.\n"
                "3. If the dependency graph contains a cycle, raise `CycleError` instead of returning a partial list."
            ),
            fail_to_pass=[
                "tests/test_scheduler.py::test_implicit_leaf_and_lexicographic_order",
                "tests/test_scheduler.py::test_cycle_raises",
            ],
            pass_to_pass=["tests/test_scheduler.py::test_linear_chain"],
            protected_paths=["tests"],
            python_bin=sys.executable,
        )
    )

    save_tasks(tasks, out_path)
    return tasks


def _fetch_hf_swebench_rows(dataset: str, split: str, max_rows: int) -> list[dict]:
    """Fetch SWE-bench rows using HuggingFace datasets-server REST API (no extra pip deps)."""
    rows: list[dict] = []
    offset = 0
    page_size = 100
    while len(rows) < max_rows:
        length = min(page_size, max_rows - len(rows))
        url = (
            f"https://datasets-server.huggingface.co/rows?"
            f"dataset={dataset}&config=default&split={split}&offset={offset}&length={length}"
        )
        req = urllib.request.Request(url, headers={"User-Agent": "rsi-harness-lab/0.1"})
        with urllib.request.urlopen(req, timeout=30) as resp:
            payload = json.loads(resp.read().decode("utf-8"))
        batch = payload.get("rows", [])
        if not batch:
            break
        for item in batch:
            rows.append(item["row"])
        offset += len(batch)
        if len(batch) < length:
            break
    return rows


def _ensure_repo_cloned(repo: str, cache_dir: Path) -> Path:
    dest = cache_dir / repo.replace("/", "__")
    if (dest / ".git").exists():
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    url = f"https://github.com/{repo}.git"
    print(f"[clone] {url} -> {dest}")
    subprocess.run(["git", "clone", url, str(dest)], check=True)
    return dest


def _extract_patch_paths(patch_text: str) -> list[str]:
    paths: list[str] = []
    for line in patch_text.splitlines():
        if line.startswith("+++ b/"):
            p = line[6:].strip()
            if p and p != "/dev/null" and p not in paths:
                paths.append(p)
    return paths


def prepare_swebench_tasks(
    cfg: AppConfig,
    dataset: str,
    repos: list[str],
    limit: int,
    out_path: Path,
    clone_repos: bool,
) -> list[TaskSpec]:
    print(f"[fetch] Pulling {dataset} metadata from HuggingFace datasets-server...")
    rows = _fetch_hf_swebench_rows(dataset, split="test", max_rows=500)
    repo_set = set(repos)
    tasks: list[TaskSpec] = []

    for row in rows:
        repo = row["repo"]
        if repo_set and repo not in repo_set:
            continue
        f2p = row.get("FAIL_TO_PASS", [])
        p2p = row.get("PASS_TO_PASS", [])
        if isinstance(f2p, str):
            f2p = json.loads(f2p)
        if isinstance(p2p, str):
            p2p = json.loads(p2p)
        test_patch = row.get("test_patch", "")
        protected = _extract_patch_paths(test_patch) or ["tests", "testing"]

        repo_dir = cfg.paths["repos_cache"] / repo.replace("/", "__")
        if clone_repos:
            repo_dir = _ensure_repo_cloned(repo, cfg.paths["repos_cache"])

        venv_python = cfg.paths["venvs_root"] / repo.replace("/", "__") / "bin" / "python"
        py_bin = str(venv_python) if venv_python.exists() else sys.executable

        tasks.append(
            TaskSpec(
                task_id=row["instance_id"],
                repo=repo,
                repo_path=str(repo_dir),
                base_commit=row["base_commit"],
                problem_statement=row["problem_statement"],
                fail_to_pass=f2p,
                pass_to_pass=p2p[:20],  # cap regression subset for fast local iteration
                test_patch=test_patch,
                protected_paths=protected,
                python_bin=py_bin,
                metadata={"dataset": dataset, "version": row.get("version", "")},
            )
        )
        if len(tasks) >= limit:
            break

    save_tasks(tasks, out_path)
    return tasks


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare real open-source bug-fixing tasks.")
    parser.add_argument(
        "--source",
        choices=["smoke", "swebench-lite", "swebench-verified"],
        default="smoke",
    )
    parser.add_argument(
        "--repos",
        default=",".join(PURE_PYTHON_DEFAULT_REPOS),
        help="Comma-separated GitHub owner/repo filter for SWE-bench",
    )
    parser.add_argument("--limit", type=int, default=20)
    parser.add_argument("--no-clone", action="store_true", help="Only download task JSONL without git clone")
    parser.add_argument("--out", default=None, help="Output tasks.jsonl path")
    args = parser.parse_args()

    cfg = AppConfig.load()
    out_path = Path(args.out) if args.out else cfg.paths["tasks_file"]

    if args.source == "smoke":
        tasks = prepare_smoke_tasks(cfg, out_path)
    else:
        ds = (
            "princeton-nlp/SWE-bench_Lite"
            if args.source == "swebench-lite"
            else "princeton-nlp/SWE-bench_Verified"
        )
        repos = [r.strip() for r in args.repos.split(",") if r.strip()]
        tasks = prepare_swebench_tasks(cfg, ds, repos, args.limit, out_path, clone_repos=not args.no_clone)

    print(f"[done] Prepared {len(tasks)} tasks -> {out_path}")


if __name__ == "__main__":
    main()
