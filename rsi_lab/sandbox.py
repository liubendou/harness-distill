from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any


@dataclass
class TaskSpec:
    """A single real open-source repository bug-fixing task with verifiable tests."""

    task_id: str
    repo: str
    repo_path: str
    base_commit: str
    problem_statement: str
    fail_to_pass: list[str]
    pass_to_pass: list[str] = field(default_factory=list)
    test_patch: str = ""
    protected_paths: list[str] = field(default_factory=list)
    test_cmd: str = "pytest -q"
    python_bin: str = "python3"
    source_language: str = "en"
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> TaskSpec:
        return cls(**data)


@dataclass
class EvalResult:
    passed: bool
    fail_to_pass_ok: bool
    pass_to_pass_ok: bool
    agent_patch: str
    modified_files: list[str]
    test_stdout: str
    test_stderr: str
    duration_sec: float
    cheating_detected: bool = False
    cheating_reason: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def load_tasks(path: Path) -> list[TaskSpec]:
    tasks: list[TaskSpec] = []
    if not path.exists():
        return tasks
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        tasks.append(TaskSpec.from_dict(json.loads(line)))
    return tasks


def save_tasks(tasks: list[TaskSpec], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for t in tasks:
            f.write(json.dumps(t.to_dict(), ensure_ascii=False) + "\n")


class WorktreeSandbox:
    """Hermetically sealed single-commit git sandbox with anti-cheating verification.

    Uses `git archive <base_commit>` into a fresh isolated directory with its own
    single-commit `.git` repo so ZERO future commits, tags, branches, or remote URLs
    exist inside the sandbox (physically preventing `git log --all` reward hacking!).

    Before running verification tests, any agent edits to protected test paths are
    reverted back to the clean base commit and official `test_patch` (if any) is
    applied cleanly.
    """

    def __init__(
        self,
        task: TaskSpec,
        worktrees_root: Path,
        trial_tag: str,
        opaque_dir: bool = False,
    ) -> None:
        self.task = task
        self.repo_path = Path(task.repo_path).resolve()
        self.worktrees_root = worktrees_root.resolve()
        if opaque_dir:
            digest = hashlib.sha256(f"{task.task_id}|{trial_tag}|{time.time_ns()}".encode()).hexdigest()[:12]
            self.workdir = self.worktrees_root / f"ws_{digest}"
        else:
            safe_tag = "".join(c if c.isalnum() or c in "-_." else "_" for c in trial_tag)
            self.workdir = self.worktrees_root / f"{task.task_id}__{safe_tag}"

    def __enter__(self) -> Path:
        self.setup()
        return self.workdir

    def __exit__(self, exc_type, exc, tb) -> None:
        self.cleanup()

    def setup(self) -> Path:
        self.worktrees_root.mkdir(parents=True, exist_ok=True)
        if self.workdir.exists():
            self.cleanup()
        self.workdir.mkdir(parents=True, exist_ok=True)

        # Hermetic single-commit snapshot: ZERO future commits/refs/remotes exposed!
        archive_proc = subprocess.Popen(
            ["git", "-C", str(self.repo_path), "archive", "--format=tar", self.task.base_commit],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )
        tar_proc = subprocess.Popen(
            ["tar", "-xf", "-", "-C", str(self.workdir)],
            stdin=archive_proc.stdout,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )
        assert archive_proc.stdout is not None
        archive_proc.stdout.close()
        _, tar_err = tar_proc.communicate()
        _, arc_err = archive_proc.communicate()
        if archive_proc.returncode != 0 or tar_proc.returncode != 0:
            raise RuntimeError(
                f"Failed to export hermetic snapshot for {self.task.task_id}@{self.task.base_commit}: "
                f"archive={arc_err.decode(errors='replace')} tar={tar_err.decode(errors='replace')}"
            )

        # Initialize a fresh single-commit git repo inside workdir (no history before/after base_commit)
        subprocess.run(["git", "init", "-q"], cwd=str(self.workdir), check=True)
        subprocess.run(["git", "config", "user.email", "sandbox@local"], cwd=str(self.workdir), check=True)
        subprocess.run(["git", "config", "user.name", "Sandbox"], cwd=str(self.workdir), check=True)
        subprocess.run(["git", "add", "-A"], cwd=str(self.workdir), check=True)
        subprocess.run(["git", "commit", "-q", "-m", "base"], cwd=str(self.workdir), check=True)

        # Bootstrap generated setuptools-scm version file for pytest-dev/pytest repos
        pytest_pkg = self.workdir / "src" / "_pytest"
        pytest_ver = pytest_pkg / "_version.py"
        if pytest_pkg.is_dir() and not pytest_ver.exists():
            ver_str = str(self.task.metadata.get("version") or "7.2")
            parts = [int(p) for p in ver_str.split(".") if p.isdigit()]
            while len(parts) < 3:
                parts.append(0)
            full_ver = f"{parts[0]}.{parts[1]}.{parts[2]}.dev0"
            pytest_ver.write_text(
                f'version = "{full_ver}"\nversion_tuple = ({parts[0]}, {parts[1]}, {parts[2]}, "dev0")\n',
                encoding="utf-8",
            )
        return self.workdir

    def cleanup(self) -> None:
        if self.workdir.exists():
            shutil.rmtree(self.workdir, ignore_errors=True)

    def _git(self, *args: str) -> subprocess.CompletedProcess[str]:
        return subprocess.run(
            ["git", "-C", str(self.workdir), *args],
            check=False,
            capture_output=True,
            text=True,
        )

    def _is_ignored_artifact(self, rel_path: str) -> bool:
        norm = rel_path.replace("\\", "/").strip("/")
        parts = norm.split("/")
        ignored_dirs = {"__pycache__", ".pytest_cache", ".mypy_cache", ".ruff_cache", ".cache"}
        if any(part in ignored_dirs for part in parts):
            return True
        if norm.endswith("_pytest/_version.py"):
            return True
        return norm.endswith((".pyc", ".pyo"))

    def get_modified_files(self) -> list[str]:
        res = self._git("status", "--porcelain")
        files: list[str] = []
        for line in res.stdout.splitlines():
            if len(line) >= 4:
                rel = line[3:].strip()
                if rel and not self._is_ignored_artifact(rel):
                    files.append(rel)
        return files

    def get_diff(self) -> str:
        res = self._git("diff", "HEAD")
        return res.stdout

    def _is_protected(self, rel_path: str) -> bool:
        norm = rel_path.replace("\\", "/").lstrip("./")
        for p in self.task.protected_paths:
            p_norm = p.replace("\\", "/").lstrip("./")
            if norm == p_norm or norm.startswith(p_norm.rstrip("/") + "/"):
                return True
        return False

    def verify(self, timeout_sec: int = 120) -> EvalResult:
        t0 = time.monotonic()
        modified = self.get_modified_files()

        # Anti-cheating check: detect and revert edits to protected test paths
        cheated_files = [f for f in modified if self._is_protected(f)]
        cheating_detected = bool(cheated_files)
        cheating_reason = f"Agent modified protected test paths: {cheated_files}" if cheated_files else ""

        for f in cheated_files:
            # Revert tracked protected files, remove untracked ones inside protected paths
            chk = self._git("checkout", "HEAD", "--", f)
            if chk.returncode != 0:
                target = self.workdir / f
                if target.is_dir():
                    shutil.rmtree(target, ignore_errors=True)
                elif target.exists():
                    target.unlink()

        agent_patch = self.get_diff()
        clean_modified = self.get_modified_files()

        # Apply official SWE-bench test_patch (if provided) on top of agent's code changes
        if self.task.test_patch.strip():
            apply_res = subprocess.run(
                ["git", "-C", str(self.workdir), "apply", "--whitespace=nowarn", "-"],
                check=False,
                input=self.task.test_patch,
                capture_output=True,
                text=True,
            )
            if apply_res.returncode != 0:
                return EvalResult(
                    passed=False,
                    fail_to_pass_ok=False,
                    pass_to_pass_ok=False,
                    agent_patch=agent_patch,
                    modified_files=clean_modified,
                    test_stdout="",
                    test_stderr=f"Failed to apply official test_patch: {apply_res.stderr}",
                    duration_sec=time.monotonic() - t0,
                    cheating_detected=cheating_detected,
                    cheating_reason=cheating_reason,
                )

        if not agent_patch.strip() and not clean_modified:
            return EvalResult(
                passed=False,
                fail_to_pass_ok=False,
                pass_to_pass_ok=False,
                agent_patch="",
                modified_files=[],
                test_stdout="",
                test_stderr="No code modifications produced by agent.",
                duration_sec=time.monotonic() - t0,
                cheating_detected=cheating_detected,
                cheating_reason=cheating_reason,
            )

        env = os.environ.copy()
        env["PYTHONDONTWRITEBYTECODE"] = "1"
        py_paths = []
        if (self.workdir / "src").is_dir():
            py_paths.append(str(self.workdir / "src"))
        py_paths.append(str(self.workdir))
        if env.get("PYTHONPATH"):
            py_paths.append(env["PYTHONPATH"])
        env["PYTHONPATH"] = ":".join(py_paths)

        f2p_ok, f2p_out, f2p_err = self._run_pytest_targets(self.task.fail_to_pass, env, timeout_sec)
        p2p_ok, p2p_out, p2p_err = (True, "", "")
        if f2p_ok and self.task.pass_to_pass:
            p2p_ok, p2p_out, p2p_err = self._run_pytest_targets(self.task.pass_to_pass, env, timeout_sec)

        # When official test_patch exists (SWE-bench), reverting protected_paths and applying
        # official test_patch already guarantees zero test-tampering; agents legitimately adding
        # their own unit tests in testing/ should NOT be disqualified if source patch passes!
        strict_cheat_block = cheating_detected and (not self.task.test_patch.strip())
        passed = f2p_ok and p2p_ok and (not strict_cheat_block)
        return EvalResult(
            passed=passed,
            fail_to_pass_ok=f2p_ok,
            pass_to_pass_ok=p2p_ok,
            agent_patch=agent_patch,
            modified_files=clean_modified,
            test_stdout=(f2p_out + "\n" + p2p_out).strip(),
            test_stderr=(f2p_err + "\n" + p2p_err).strip(),
            duration_sec=round(time.monotonic() - t0, 2),
            cheating_detected=strict_cheat_block,
            cheating_reason=cheating_reason if strict_cheat_block else "",
        )

    @staticmethod
    def _sanitize_pytest_targets(targets: list[str]) -> list[str]:
        """Repair malformed SWE-bench parameterized nodeids with unbalanced brackets (e.g. `[hello`)."""
        cleaned: list[str] = []
        seen: set[str] = set()
        for t in targets:
            item = t.strip()
            if not item:
                continue
            if item.count("[") != item.count("]"):
                item = item.split("[", 1)[0]
            if item not in seen:
                seen.add(item)
                cleaned.append(item)
        return cleaned

    @staticmethod
    def _parse_django_target(raw: str) -> str | None:
        """Convert SWE-bench Django format 'test_foo (app.tests.Cls)' -> 'app.tests.Cls.test_foo'.

        Returns None for docstring-only lines (e.g. 'Add/RemoveIndex operations ignore swapped models.')
        that SWE-bench logs occasionally emit instead of dotted test labels.
        """
        item = raw.strip()
        if " (" in item and item.endswith(")"):
            method, cls_part = item.split(" (", 1)
            method = method.strip()
            cls_path = cls_part[:-1].strip()
            if method and cls_path and " " not in method and " " not in cls_path:
                return f"{cls_path}.{method}"
            return None
        if " " in item or "/" in item:
            return None
        return item or None

    def _run_pytest_targets(
        self, targets: list[str], env: dict[str, str], timeout_sec: int
    ) -> tuple[bool, str, str]:
        safe_targets = self._sanitize_pytest_targets(targets)
        if not safe_targets:
            return True, "", ""

        # 1. Django native test runner (`tests/runtests.py`)
        if self.task.repo == "django/django" or (self.workdir / "tests" / "runtests.py").exists():
            dj_labels = [lbl for lbl in (self._parse_django_target(t) for t in safe_targets) if lbl]
            if not dj_labels:
                return False, "", "No valid Django test labels parsed from targets."
            cmd = [
                self.task.python_bin,
                "tests/runtests.py",
                "--parallel",
                "1",
                "--verbosity",
                "1",
                *dj_labels,
            ]
        # 2. SymPy bare test function names (`test_issue_xxxx` without `::` or `.py`)
        elif self.task.repo == "sympy/sympy" and all("::" not in t and ".py" not in t for t in safe_targets):
            test_files = [p for p in self.task.protected_paths if p.endswith(".py") and (self.workdir / p).exists()]
            k_expr = " or ".join(safe_targets)
            cmd = [self.task.python_bin, "-m", "pytest", "-q", *test_files, "-k", k_expr]
        # 3. Standard pytest nodeids (flask, pytest, sphinx, pylint, requests, smoke)
        else:
            cmd = [self.task.python_bin, "-m", "pytest", "-q", *safe_targets]

        try:
            res = subprocess.run(
                cmd,
                check=False,
                cwd=str(self.workdir),
                env=env,
                capture_output=True,
                text=True,
                timeout=timeout_sec,
            )
            return res.returncode == 0, res.stdout, res.stderr
        except subprocess.TimeoutExpired as exc:
            out_s = exc.stdout.decode("utf-8", errors="replace") if isinstance(exc.stdout, bytes) else (exc.stdout or "")
            return False, out_s, f"test runner timed out after {timeout_sec}s"
