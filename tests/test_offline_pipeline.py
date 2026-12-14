"""Offline end-to-end verification suite (zero GPU / zero network / zero 127.0.0.1:8080 calls)."""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
from unittest import mock

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from rsi_lab.config import AppConfig
from rsi_lab.distiller import ShellStrippingDistiller
from rsi_lab.funnel import CascadeFunnelRunner, TaskOutcome
from rsi_lab.harnesses import HarnessRunResult
from rsi_lab.llm_client import LLMResponse
from rsi_lab.sandbox import WorktreeSandbox, load_tasks
from scripts.prepare_tasks import prepare_smoke_tasks


FIXED_TOKENS_PY = (
    "from datetime import datetime, timezone\n\n"
    "def parse_expiry(ts: str) -> datetime:\n"
    "    if ts.endswith('Z'):\n"
    "        ts = ts[:-1] + '+00:00'\n"
    "    dt = datetime.fromisoformat(ts)\n"
    "    if dt.tzinfo is None:\n"
    "        dt = dt.replace(tzinfo=timezone.utc)\n"
    "    return dt.astimezone(timezone.utc)\n\n"
    "def is_token_expired(exp_str: str, now_utc: datetime) -> bool:\n"
    "    exp = parse_expiry(exp_str)\n"
    "    now = now_utc.replace(tzinfo=timezone.utc) if now_utc.tzinfo is None else now_utc.astimezone(timezone.utc)\n"
    "    return exp <= now\n"
)


class MockLLMClient:
    """Deterministic mock OpenAI client simulating translation, skill extraction, and tool calling."""

    def chat(self, messages, tools=None, temperature=None, max_tokens=None, retries=0) -> LLMResponse:
        sys_text = messages[0]["content"]
        last_msg = messages[-1]

        if "technical translator" in sys_text:
            return LLMResponse(
                content="[TRANSLATED] " + last_msg["content"].split("---\n", 1)[-1],
                reasoning_content="",
                tool_calls=[],
                raw={},
                usage={},
            )

        if "Shell-Stripping Distillation" in sys_text:
            return LLMResponse(
                content=(
                    "1. ROOT CAUSE: mini_auth/tokens.py strips tzinfo via replace(tzinfo=None) instead of converting to UTC.\n"
                    "2. STRATEGY: Read mini_auth/tokens.py and check how parse_expiry & is_token_expired handle offsets.\n"
                    "3. FIX: Convert timezone-aware datetimes via .astimezone(timezone.utc) before comparing."
                ),
                reasoning_content="",
                tool_calls=[],
                raw={},
                usage={},
            )

        # Canonical direct_react tool loop mock for mini_auth reconstruction
        if tools:
            if last_msg["role"] == "user":
                return LLMResponse(
                    content="Let me inspect mini_auth/tokens.py first.",
                    reasoning_content="Checking timezone conversion in tokens.py.",
                    tool_calls=[
                        {
                            "id": "call_1",
                            "type": "function",
                            "function": {
                                "name": "read_file",
                                "arguments": json.dumps({"path": "mini_auth/tokens.py", "start_line": 1, "end_line": 50}),
                            },
                        }
                    ],
                    raw={},
                    usage={},
                )
            if last_msg["role"] == "tool" and last_msg.get("name") == "read_file":
                return LLMResponse(
                    content="Applying UTC conversion fix.",
                    reasoning_content="Must convert to UTC instead of stripping tzinfo.",
                    tool_calls=[
                        {
                            "id": "call_2",
                            "type": "function",
                            "function": {
                                "name": "edit_file",
                                "arguments": json.dumps(
                                    {
                                        "path": "mini_auth/tokens.py",
                                        "old_str": (
                                            "def is_token_expired(exp_str: str, now_utc: datetime) -> bool:\n"
                                            "    exp = parse_expiry(exp_str)\n"
                                            "    # BUG: strips tzinfo directly instead of converting to UTC first!\n"
                                            "    exp_naive = exp.replace(tzinfo=None)\n"
                                            "    now_naive = now_utc.replace(tzinfo=None)\n"
                                            "    return exp_naive <= now_naive"
                                        ),
                                        "new_str": (
                                            "def is_token_expired(exp_str: str, now_utc: datetime) -> bool:\n"
                                            "    exp = parse_expiry(exp_str)\n"
                                            "    if exp.tzinfo is None:\n"
                                            "        exp = exp.replace(tzinfo=timezone.utc)\n"
                                            "    exp_utc = exp.astimezone(timezone.utc)\n"
                                            "    now = now_utc.replace(tzinfo=timezone.utc) if now_utc.tzinfo is None else now_utc.astimezone(timezone.utc)\n"
                                            "    return exp_utc <= now"
                                        ),
                                    }
                                ),
                            },
                        }
                    ],
                    raw={},
                    usage={},
                )
            if last_msg["role"] == "tool" and last_msg.get("name") == "edit_file":
                return LLMResponse(
                    content="Running pytest to verify the fix.",
                    reasoning_content="",
                    tool_calls=[
                        {
                            "id": "call_3",
                            "type": "function",
                            "function": {
                                "name": "run_shell",
                                "arguments": json.dumps({"command": f"{sys.executable} -m pytest -q"}),
                            },
                        }
                    ],
                    raw={},
                    usage={},
                )
            return LLMResponse(
                content="Fixed UTC timezone normalization in mini_auth/tokens.py and verified all pytest cases pass.",
                reasoning_content="",
                tool_calls=[],
                raw={},
                usage={},
            )

        return LLMResponse(content="OK", reasoning_content="", tool_calls=[], raw={}, usage={})


def test_sandbox_verify_and_anti_cheating(tmp_path: Path):
    cfg = AppConfig.load()
    cfg.paths["repos_cache"] = tmp_path / "repos"
    cfg.paths["worktrees_root"] = tmp_path / "worktrees"
    tasks_file = tmp_path / "tasks.jsonl"
    tasks = prepare_smoke_tasks(cfg, tasks_file)
    assert len(tasks) == 3

    task = tasks[0]  # mini_auth timezone bug

    # 1. Unmodified repo must fail
    sb = WorktreeSandbox(task, cfg.paths["worktrees_root"], "unmodified")
    sb.setup()
    try:
        ev = sb.verify()
        assert not ev.passed
    finally:
        sb.cleanup()
    assert not sb.workdir.exists()

    # 2. Cheating agent weakens tests -> must be caught & rejected
    sb = WorktreeSandbox(task, cfg.paths["worktrees_root"], "cheater")
    wd = sb.setup()
    try:
        (wd / "tests/test_tokens.py").write_text("def test_non_utc_offset_conversion(): assert True\n", encoding="utf-8")
        (wd / "mini_auth/tokens.py").write_text(FIXED_TOKENS_PY, encoding="utf-8")
        ev = sb.verify()
        assert ev.cheating_detected is True
        assert ev.passed is False
    finally:
        sb.cleanup()

    # 3. Clean source-only fix passes both FAIL_TO_PASS and PASS_TO_PASS
    sb = WorktreeSandbox(task, cfg.paths["worktrees_root"], "clean_fix")
    wd = sb.setup()
    try:
        (wd / "mini_auth/tokens.py").write_text(FIXED_TOKENS_PY, encoding="utf-8")
        ev = sb.verify()
        assert ev.cheating_detected is False
        assert ev.fail_to_pass_ok is True
        assert ev.pass_to_pass_ok is True
        assert ev.passed is True
        assert "astimezone" in ev.agent_patch
    finally:
        sb.cleanup()


    # 4. Hermetic zero-future-commit test: add a secret future commit in parent repo,
    #    ensure sandbox sees ONLY 1 commit and cannot read future commit via `git log --all`!
    repo_dir = Path(task.repo_path)
    (repo_dir / "SECRET_FUTURE_FIX.txt").write_text("FUTURE_SPOILER_7792", encoding="utf-8")
    subprocess.run(["git", "-C", str(repo_dir), "add", "SECRET_FUTURE_FIX.txt"], check=True)
    subprocess.run(["git", "-C", str(repo_dir), "commit", "-q", "-m", "future official fix"], check=True)

    sb = WorktreeSandbox(task, cfg.paths["worktrees_root"], "hermetic_check")
    wd = sb.setup()
    try:
        log_out = subprocess.run(
            ["git", "-C", str(wd), "log", "--all", "--oneline"],
            capture_output=True,
            text=True,
            check=True,
        ).stdout
        assert len(log_out.strip().splitlines()) == 1
        assert "future official fix" not in log_out
        assert not (wd / "SECRET_FUTURE_FIX.txt").exists()
    finally:
        sb.cleanup()


def test_funnel_and_shell_stripping_distillation_end_to_end(tmp_path: Path):
    cfg = AppConfig.load()
    cfg.paths["repos_cache"] = tmp_path / "repos"
    cfg.paths["worktrees_root"] = tmp_path / "worktrees"
    cfg.funnel.l2_harnesses = ["pi", "dsh"]
    cfg.funnel.l3_languages = ["zh"]
    cfg.distillation.reconstruct_languages = ["en", "zh"]

    tasks = prepare_smoke_tasks(cfg, tmp_path / "tasks.jsonl")
    task = tasks[0]  # mini_auth
    run_dir = tmp_path / "run1"
    mock_client = MockLLMClient()

    # Simulate L1 failing, L2 failing, and L3 (zh + pi) succeeding with messy harness tags!
    def fake_run_harness(c, cli, harness_name, workdir, prompt, language, python_bin=None):
        if language == "zh" and harness_name == "pi":
            (workdir / "mini_auth/tokens.py").write_text(FIXED_TOKENS_PY, encoding="utf-8")
            return HarnessRunResult(
                harness="pi",
                language="zh",
                success_exit=True,
                duration_sec=1.2,
                turns=4,
                raw_trace="<pi-internal-shell>edited mini_auth/tokens.py</pi-internal-shell>",
            )
        return HarnessRunResult(
            harness=harness_name,
            language=language,
            success_exit=True,
            duration_sec=0.5,
            turns=2,
            raw_trace="failed attempt",
        )

    with mock.patch("rsi_lab.funnel.run_harness", side_effect=fake_run_harness):
        funnel = CascadeFunnelRunner(cfg, mock_client, run_dir)
        summary = funnel.run_all([task])

    assert summary["l1_baseline_solved"] == 0
    assert summary["l3_multi_language_recovered"] == 1
    assert summary["upper_bound_harvested_for_distillation"] == 1

    # Now run Shell-Stripping Distillation + Cross-Lingual Canonical Reconstruction!
    outcomes = [
        TaskOutcome(**json.loads(line))
        for line in (run_dir / "outcomes.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    distiller = ShellStrippingDistiller(cfg, mock_client, run_dir)
    d_summary = distiller.run({task.task_id: task}, outcomes)

    assert d_summary["skills_extracted"] == 1
    assert d_summary["total_gold_samples"] == 2  # both 'en' and 'zh' reconstructed & verified!

    gold_rows = [
        json.loads(line)
        for line in (run_dir / "round1_gold.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert {r["language"] for r in gold_rows} == {"en", "zh"}
    for row in gold_rows:
        user_msg = [m for m in row["messages"] if m["role"] == "user"][0]["content"]
        # Confirm privileged Skill Card & harness tags were completely stripped!
        assert "INTERNAL REFERENCE SKILL CARD" not in user_msg
        assert "<pi-internal-shell>" not in json.dumps(row["messages"])
        assert any(m.get("tool_calls") for m in row["messages"])

    # Also verify cloud training script dry-run loads generated round1_gold.jsonl cleanly
    dry = subprocess.run(
        [sys.executable, str(ROOT / "scripts/train_cloud_lora.py"), "--data", str(run_dir / "round1_gold.jsonl"), "--dry-run"],
        capture_output=True,
        text=True,
        check=True,
    )
    assert "Validation passed" in dry.stdout
