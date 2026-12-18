#!/usr/bin/env python3
"""Offline Adversarial Bug-Planter (Saboteur <-> Fixer) Infinite Task Generator.

Breaks the 500-task SWE-bench Verified ceiling by injecting subtle, realistic
1-5 line semantic bugs into any local git repository (with passing unit tests):
  1. Exports a clean single-commit snapshot of the target repo (never containing
     future history or the un-sabotaged parent commit!).
  2. Verifies a candidate test file passes cleanly before sabotage.
  3. Asks the local LLM (`Saboteur`) to inject a minimal semantic bug + write a
     realistic, spoiler-free GitHub issue describing ONLY the observed symptom.
  4. Applies the mutation, verifies `py_compile`, runs pytest, and keeps ONLY
     mutations where >= 1 test flips PASS -> FAIL AND >= 1 test stays PASS
     (rejecting broken imports / syntax errors / trivial wipeouts).
  5. Writes the sabotaged tree as a fresh single-commit hermetic git repo under
     `data/synthetic_repos/<task_id>` (zero parent commit!) and appends a standard
     `TaskSpec` JSONL entry ready for `scripts/run_round1_local.py --v2-funnel`.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from rsi_lab.config import AppConfig
from rsi_lab.llm_client import OpenAIClient
from rsi_lab.sandbox import TaskSpec, load_tasks


SABOTEUR_SYSTEM_PROMPT = (
    "You are an expert software engineer creating a realistic, subtle bug-fixing benchmark task "
    "from a real Python source file.\n"
    "Given a source file, return ONE strict JSON object with keys:\n"
    '  "old_str": exact unique substring copied verbatim from the source file (1-8 lines),\n'
    '  "new_str": subtly buggy replacement (1-8 lines, valid Python syntax, NO comment hinting at the bug),\n'
    '  "bug_category": short tag (e.g. "boundary", "precedence", "none_guard", "state_mutation", "encoding"),\n'
    '  "issue_title": realistic user-facing GitHub issue title,\n'
    '  "issue_body": realistic bug report describing ONLY the external user-visible symptom, input, and '
    "expected vs actual behavior.\n"
    "STRICT ANTI-SPOILER RULES:\n"
    "1. NEVER mention line numbers, the exact mutated diff, or words like 'injected', 'sabotage', 'mutated'.\n"
    "2. Do NOT break module imports, rename public functions, or insert syntax errors / `raise RuntimeError`.\n"
    "3. Output ONLY the raw JSON object (no markdown fences, no prose outside JSON)."
)

_SPOILER_RE = re.compile(
    r"\b(sabotag\w*|inject(?:ed|ion)|mutat(?:ed|ion)|synthetic\s+bug|planted\s+bug|line\s+\d+)\b",
    re.IGNORECASE,
)


def _build_env(workdir: Path, python_bin: str, disable_plugin_autoload: bool = False) -> dict[str, str]:
    env = os.environ.copy()
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    if disable_plugin_autoload or (workdir / "src" / "_pytest").is_dir():
        env.setdefault("PYTEST_DISABLE_PLUGIN_AUTOLOAD", "1")
    py_dir = str(Path(python_bin).resolve().parent)
    env["PATH"] = f"{py_dir}:{env.get('PATH', '')}"
    py_paths = []
    if (workdir / "src").is_dir():
        py_paths.append(str(workdir / "src"))
    py_paths.append(str(workdir))
    if env.get("PYTHONPATH"):
        py_paths.append(env["PYTHONPATH"])
    env["PYTHONPATH"] = ":".join(py_paths)
    return env


def _detect_pytest_version(src_repo: Path | None, ref: str, workdir: Path) -> tuple[str, tuple[int, int, int, str]]:
    """Infer a compatible setuptools-scm pytest version for `src/_pytest/_version.py`.

    Prevents third-party plugins (e.g. `hypothesispytest`) from registering pytest 7+
    `collection_path` hooks against pre-7.0 pytest snapshots.
    """
    if src_repo is not None:
        try:
            tag = subprocess.run(
                ["git", "-C", str(src_repo), "describe", "--tags", "--abbrev=0", ref],
                capture_output=True,
                text=True,
                timeout=10,
            )
            if tag.returncode == 0:
                m = re.match(r"^v?(\d+)\.(\d+)(?:\.(\d+))?", tag.stdout.strip())
                if m:
                    maj, minor, patch = int(m.group(1)), int(m.group(2)), int(m.group(3) or 0)
                    return f"{maj}.{minor}.{patch}.dev0", (maj, minor, patch, "dev0")
        except Exception:
            pass
    hookspec = workdir / "src" / "_pytest" / "hookspec.py"
    try:
        has_collection_path = "collection_path" in hookspec.read_text(encoding="utf-8", errors="replace")
    except OSError:
        has_collection_path = False
    if has_collection_path:
        return "7.2.0.dev0", (7, 2, 0, "dev0")
    return "6.2.0.dev0", (6, 2, 0, "dev0")


def _run_pytest_with_diag(
    workdir: Path,
    test_file: str,
    python_bin: str,
    timeout_sec: int = 90,
    disable_plugin_autoload: bool = False,
) -> tuple[dict[str, str], int, str]:
    """Run pytest -v on a single test file and return (node_statuses, returncode, err_hint)."""
    cmd = [python_bin, "-m", "pytest", "-v", "--tb=no", "--no-header", test_file]
    res = subprocess.run(
        cmd,
        cwd=str(workdir),
        env=_build_env(workdir, python_bin, disable_plugin_autoload=disable_plugin_autoload),
        capture_output=True,
        text=True,
        timeout=timeout_sec,
    )
    statuses: dict[str, str] = {}
    for line in res.stdout.splitlines():
        m = re.match(r"^(\S+::\S+)\s+(PASSED|FAILED|ERROR)\b", line.strip())
        if m:
            statuses[m.group(1)] = m.group(2)
    tail_lines = [ln.strip() for ln in (res.stderr.splitlines() or res.stdout.splitlines()) if ln.strip()]
    err_hint = tail_lines[-1][:180] if tail_lines else ""
    return statuses, res.returncode, err_hint


def _run_pytest_node_status(workdir: Path, test_file: str, python_bin: str, timeout_sec: int = 90) -> dict[str, str]:
    """Run pytest -v on a single test file and parse `nodeid -> PASSED|FAILED|ERROR`."""
    statuses, _, _ = _run_pytest_with_diag(workdir, test_file, python_bin, timeout_sec=timeout_sec)
    return statuses


def _discover_source_test_pairs(repo_dir: Path, src_glob: str, test_glob: str) -> list[tuple[str, str]]:
    """Heuristic matching of source files to test files by stem name."""
    tests = [p.relative_to(repo_dir).as_posix() for p in sorted(repo_dir.glob(test_glob)) if p.is_file()]
    test_by_stem: dict[str, list[str]] = {}
    for t in tests:
        stem = Path(t).stem.removeprefix("test_").removesuffix("_test")
        test_by_stem.setdefault(stem, []).append(t)

    pairs: list[tuple[str, str]] = []
    for p in sorted(repo_dir.glob(src_glob)):
        if not p.is_file() or p.name.startswith("_") and p.name != "__init__.py":
            continue
        if "test" in p.parts or "testing" in p.parts or "tests" in p.parts:
            continue
        try:
            n_lines = len(p.read_text(encoding="utf-8", errors="replace").splitlines())
        except OSError:
            continue
        if not (40 <= n_lines <= 600):
            continue
        rel = p.relative_to(repo_dir).as_posix()
        matched = test_by_stem.get(p.stem, [])
        for tf in matched[:1]:
            pairs.append((rel, tf))
    return pairs


def _extract_json_obj(raw: str) -> dict[str, Any] | None:
    """Extract a JSON object from LLM output, tolerating prose, fences, and extra braces."""
    candidates: list[dict[str, Any]] = []
    for m in re.finditer(r"```(?:json)?\s*(.*?)\s*```", raw, flags=re.IGNORECASE | re.DOTALL):
        try:
            obj = json.loads(m.group(1).strip())
            if isinstance(obj, dict):
                candidates.append(obj)
        except json.JSONDecodeError:
            pass
    decoder = json.JSONDecoder()
    for i, ch in enumerate(raw):
        if ch != "{":
            continue
        try:
            obj, _ = decoder.raw_decode(raw, i)
            if isinstance(obj, dict):
                candidates.append(obj)
        except json.JSONDecodeError:
            continue
    for obj in reversed(candidates):
        if "old_str" in obj and "new_str" in obj:
            return obj
    return candidates[-1] if candidates else None


def _is_spoiler_free(issue_body: str, new_str: str) -> bool:
    if _SPOILER_RE.search(issue_body):
        return False
    ns = new_str.strip()
    if len(ns) >= 18 and ns in issue_body:
        return False
    return True


def _export_single_commit_repo(src_dir: Path, dst_repo: Path) -> str:
    if dst_repo.exists():
        shutil.rmtree(dst_repo)
    shutil.copytree(src_dir, dst_repo, ignore=shutil.ignore_patterns(".git", "__pycache__", ".pytest_cache", "*.pyc"))
    subprocess.run(["git", "init", "-q"], cwd=str(dst_repo), check=True)
    subprocess.run(["git", "config", "user.email", "seed@local"], cwd=str(dst_repo), check=True)
    subprocess.run(["git", "config", "user.name", "Seed"], cwd=str(dst_repo), check=True)
    subprocess.run(["git", "add", "-A"], cwd=str(dst_repo), check=True)
    subprocess.run(["git", "commit", "-q", "-m", "initial snapshot"], cwd=str(dst_repo), check=True)
    sha = subprocess.run(
        ["git", "rev-parse", "HEAD"], cwd=str(dst_repo), capture_output=True, text=True, check=True
    ).stdout.strip()
    return sha


def main() -> None:
    parser = argparse.ArgumentParser(description="Offline Saboteur adversarial bug-planter for infinite RSI.")
    parser.add_argument("--repo-name", required=True, help="Logical repo slug, e.g. psf/requests")
    parser.add_argument("--repo-path", required=True, help="Path to local cached git repository")
    parser.add_argument("--ref", default="HEAD", help="Git ref/commit to snapshot as clean baseline")
    parser.add_argument("--python-bin", default=sys.executable, help="Python executable with repo test deps")
    parser.add_argument("--src-glob", default="**/*.py", help="Glob for candidate source files")
    parser.add_argument("--test-glob", default="**/test_*.py", help="Glob for candidate test files")
    parser.add_argument("--test-file", default="", help="Optional single test file override (for repos with monolithic test suites)")
    parser.add_argument("--count", type=int, default=5, help="Target number of verified synthetic tasks")
    parser.add_argument("--max-attempts", type=int, default=20, help="Max mutation attempts")
    parser.add_argument("--out", default="data/tasks/synthetic_saboteur.jsonl")
    parser.add_argument("--repos-out-dir", default="data/synthetic_repos")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--disable-plugin-autoload", action="store_true", help="Set PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 when running pytest")
    parser.add_argument("--dry-run", action="store_true", help="Only discover matching (src, test) pairs (no LLM)")
    args = parser.parse_args()

    cfg = AppConfig.load()
    src_repo = Path(args.repo_path).expanduser().resolve()
    out_path = Path(args.out) if Path(args.out).is_absolute() else cfg.root_dir / args.out
    repos_out = Path(args.repos_out_dir) if Path(args.repos_out_dir).is_absolute() else cfg.root_dir / args.repos_out_dir

    with tempfile.TemporaryDirectory(prefix="saboteur_base_") as tmp_s:
        tmp_dir = Path(tmp_s)
        arc = subprocess.Popen(["git", "-C", str(src_repo), "archive", "--format=tar", args.ref], stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        tar = subprocess.Popen(["tar", "-xf", "-", "-C", str(tmp_dir)], stdin=arc.stdout, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        assert arc.stdout is not None
        arc.stdout.close()
        _, t_err = tar.communicate()
        _, a_err = arc.communicate()
        if arc.returncode != 0 or tar.returncode != 0:
            raise RuntimeError(f"git archive failed: {a_err.decode(errors='replace')} {t_err.decode(errors='replace')}")

        # Bootstrap generated setuptools-scm version file for pytest-dev/pytest
        pytest_pkg = tmp_dir / "src" / "_pytest"
        pytest_ver = pytest_pkg / "_version.py"
        inferred_version = ""
        if pytest_pkg.is_dir() and not pytest_ver.exists():
            ver_str, ver_tuple = _detect_pytest_version(src_repo, args.ref, tmp_dir)
            inferred_version = f"{ver_tuple[0]}.{ver_tuple[1]}"
            pytest_ver.write_text(f'version = "{ver_str}"\nversion_tuple = {ver_tuple!r}\n', encoding="utf-8")

        if args.test_file:
            pairs = [
                (p.relative_to(tmp_dir).as_posix(), args.test_file)
                for p in sorted(tmp_dir.glob(args.src_glob))
                if p.is_file()
                and not any(seg in ("test", "tests", "testing") for seg in p.parts)
                and 40 <= len(p.read_text(encoding="utf-8", errors="replace").splitlines()) <= 600
            ]
        else:
            pairs = _discover_source_test_pairs(tmp_dir, args.src_glob, args.test_glob)
        rng = random.Random(args.seed)
        rng.shuffle(pairs)
        print(f"[saboteur] {args.repo_name}@{args.ref}: discovered {len(pairs)} (src, test) pairs", flush=True)
        for s_rel, t_rel in pairs[:15]:
            print(f"  - {s_rel}  <->  {t_rel}", flush=True)
        if args.dry_run:
            return
        if not pairs:
            print("[saboteur] No matching pairs found; adjust --src-glob / --test-glob.", flush=True)
            return

        client = OpenAIClient(cfg.llm)
        existing_ids = {t.task_id for t in load_tasks(out_path)} if out_path.exists() else set()
        created = 0
        attempts = 0
        consecutive_empty_baseline = 0
        slug = args.repo_name.replace("/", "__")

        for s_rel, t_rel in pairs:
            if created >= args.count or attempts >= args.max_attempts:
                break
            try:
                base_status, base_rc, base_hint = _run_pytest_with_diag(
                    tmp_dir, t_rel, args.python_bin, disable_plugin_autoload=args.disable_plugin_autoload
                )
            except Exception as exc:
                print(f"[skip] {t_rel} baseline error: {exc}", flush=True)
                continue
            passing_base = sorted(k for k, v in base_status.items() if v == "PASSED")
            if len(passing_base) < 2:
                print(
                    f"[skip] {t_rel} baseline: passed={len(passing_base)} total={len(base_status)} "
                    f"rc={base_rc} ({base_hint})",
                    flush=True,
                )
                if not base_status and base_rc != 0:
                    consecutive_empty_baseline += 1
                    if consecutive_empty_baseline >= 10:
                        print("[saboteur] Aborting: 10 consecutive baseline pytest runs collected 0 tests.", flush=True)
                        break
                else:
                    consecutive_empty_baseline = 0
                continue
            consecutive_empty_baseline = 0
            attempts += 1

            src_file = tmp_dir / s_rel
            orig_code = src_file.read_text(encoding="utf-8", errors="replace")
            resp = client.chat(
                messages=[
                    {"role": "system", "content": SABOTEUR_SYSTEM_PROMPT},
                    {
                        "role": "user",
                        "content": (
                            f"Repository: {args.repo_name}\nFile: {s_rel}\n"
                            f"Related test file: {t_rel} ({len(passing_base)} passing tests)\n\n"
                            f"```python\n{orig_code[:14000]}\n```"
                        ),
                    },
                ],
                temperature=0.7,
                max_tokens=16384,
            )
            proposal = _extract_json_obj(resp.content)
            if not proposal:
                print(
                    f"[{attempts}] invalid JSON proposal for {s_rel} "
                    f"(len={len(resp.content)}, reasoning_len={len(resp.reasoning_content)}, "
                    f"head={resp.content[:120]!r})",
                    flush=True,
                )
                continue

            old_s = str(proposal.get("old_str") or "")
            new_s = str(proposal.get("new_str") or "")
            title = str(proposal.get("issue_title") or "").strip()
            body = str(proposal.get("issue_body") or "").strip()
            cat = str(proposal.get("bug_category") or "semantic").strip()
            if not old_s or not new_s or old_s == new_s or orig_code.count(old_s) != 1:
                print(f"[{attempts}] non-unique or empty mutation for {s_rel}", flush=True)
                continue
            if not title or not body or not _is_spoiler_free(title + "\n" + body, new_s):
                print(f"[{attempts}] spoiler detected in issue for {s_rel}", flush=True)
                continue

            mutated_code = orig_code.replace(old_s, new_s, 1)
            src_file.write_text(mutated_code, encoding="utf-8")
            try:
                chk = subprocess.run([args.python_bin, "-m", "py_compile", str(src_file)], capture_output=True, text=True)
                if chk.returncode != 0:
                    print(f"[{attempts}] syntax error in mutation for {s_rel}", flush=True)
                    continue
                mut_status, _, _ = _run_pytest_with_diag(
                    tmp_dir, t_rel, args.python_bin, disable_plugin_autoload=args.disable_plugin_autoload
                )
                f2p = [nid for nid in passing_base if mut_status.get(nid) in ("FAILED", "ERROR")]
                p2p = [nid for nid in passing_base if mut_status.get(nid) == "PASSED"]
                if not f2p or not p2p:
                    print(f"[{attempts}] rejected {s_rel}: f2p={len(f2p)} p2p={len(p2p)}", flush=True)
                    continue

                h = hashlib.sha256(f"{slug}|{s_rel}|{new_s}".encode("utf-8")).hexdigest()[:8]
                task_id = f"syn__{slug}__{h}"
                if task_id in existing_ids:
                    continue

                dst_repo = repos_out / task_id
                sabotaged_sha = _export_single_commit_repo(tmp_dir, dst_repo)
                spec = TaskSpec(
                    task_id=task_id,
                    repo=args.repo_name,
                    repo_path=str(dst_repo),
                    base_commit=sabotaged_sha,
                    problem_statement=f"{title}\n\n{body}",
                    fail_to_pass=f2p[:10],
                    pass_to_pass=p2p[:20],
                    protected_paths=[t_rel],
                    python_bin=args.python_bin,
                    metadata={
                        "synthetic": True,
                        "bug_category": cat,
                        "source_file": s_rel,
                        "test_file": t_rel,
                        "f2p_count": len(f2p),
                        "p2p_count": len(p2p),
                        **({"version": inferred_version} if inferred_version else {}),
                    },
                )
                out_path.parent.mkdir(parents=True, exist_ok=True)
                with out_path.open("a", encoding="utf-8") as f:
                    f.write(json.dumps(spec.to_dict(), ensure_ascii=False) + "\n")
                existing_ids.add(task_id)
                created += 1
                print(f"[{attempts}] CREATED {task_id} ({cat}, f2p={len(f2p)}, p2p={len(p2p)})", flush=True)
            finally:
                # Restore clean baseline file before next candidate
                src_file.write_text(orig_code, encoding="utf-8")

        print(f"[saboteur] Done: created={created}/{args.count} in {attempts} attempts -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
