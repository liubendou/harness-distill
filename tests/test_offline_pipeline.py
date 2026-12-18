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


def test_phase0_v2_guards_and_helpers(tmp_path: Path):
    from rsi_lab.sandbox import TaskSpec
    from scripts.ab_eval_lora import parse_arm_specs
    from scripts.run_cloud_round2_gguf import load_and_balance_rows, normalize_messages_for_qwen4
    from scripts.sanitize_and_pack import clean_text

    # 1. Django empty parsed test labels must NOT silently pass
    dummy_repo = tmp_path / "dj_repo"
    (dummy_repo / "tests").mkdir(parents=True)
    (dummy_repo / "tests" / "runtests.py").write_text("print('noop')\n", encoding="utf-8")
    subprocess.run(["git", "init", "-q"], cwd=str(dummy_repo), check=True)
    subprocess.run(["git", "config", "user.email", "t@local"], cwd=str(dummy_repo), check=True)
    subprocess.run(["git", "config", "user.name", "T"], cwd=str(dummy_repo), check=True)
    subprocess.run(["git", "add", "-A"], cwd=str(dummy_repo), check=True)
    subprocess.run(["git", "commit", "-q", "-m", "init"], cwd=str(dummy_repo), check=True)
    base_sha = subprocess.run(
        ["git", "rev-parse", "HEAD"], cwd=str(dummy_repo), capture_output=True, text=True, check=True
    ).stdout.strip()

    dj_task = TaskSpec(
        task_id="django__django-99999",
        repo="django/django",
        repo_path=str(dummy_repo),
        base_commit=base_sha,
        problem_statement="dummy",
        fail_to_pass=["Docstring only sentence with spaces."],
    )
    sb = WorktreeSandbox(dj_task, tmp_path / "wt", "distill__en", opaque_dir=True)
    wd = sb.setup()
    try:
        assert wd.name.startswith("ws_")
        assert "django" not in wd.name and "distill" not in wd.name
        ok, _, err = sb._run_pytest_targets(dj_task.fail_to_pass, {}, 10)
        assert ok is False
        assert "No valid Django" in err
    finally:
        sb.cleanup()

    # 2. Sanitizer removes implicit privileged leaks & optional benchmark meta without deleting clean prose
    raw = (
        "Let me inspect `models.py`. "
        "The card says to apply the verified winning diff right away. "
        "The hidden tests and grader will check FAIL_TO_PASS. "
        "Checking `parse_expiry` next."
    )
    cleaned_hard, h_cnt, m_cnt = clean_text(raw, strip_benchmark_meta=False)
    assert h_cnt == 1 and m_cnt == 0
    assert "winning diff" not in cleaned_hard and "The card" not in cleaned_hard
    assert "parse_expiry" in cleaned_hard and "hidden tests" in cleaned_hard

    cleaned_all, h_cnt2, m_cnt2 = clean_text(raw, strip_benchmark_meta=True)
    assert h_cnt2 == 1 and m_cnt2 == 1
    assert "hidden tests" not in cleaned_all and "grader" not in cleaned_all
    assert "models.py" in cleaned_all and "parse_expiry" in cleaned_all

    notes_raw = "Step back. The investigation notes mention `src/foo.py` and `self.bar`. Check release notes for compatibility."
    notes_clean, nh, _ = clean_text(notes_raw)
    assert nh == 1 and "investigation notes" not in notes_clean and "py`" not in notes_clean and "release notes" in notes_clean

    # 3. Trainer message normalization strips train_mask and converts tool_call args to dicts
    norm = normalize_messages_for_qwen4([
        {"role": "assistant", "content": None, "train_mask": 0, "tool_calls": [{"function": {"name": "read_file", "arguments": '{"path": "a.py"}'}}]}
    ])
    assert "train_mask" not in norm[0]
    assert norm[0]["content"] == ""
    assert norm[0]["tool_calls"][0]["function"]["arguments"] == {"path": "a.py"}

    # 4. Repo balancing upsamples minority repos deterministically with cap
    ds_p = tmp_path / "ds.jsonl"
    rows = [{"task_id": f"big-{i}", "repo": "big/repo", "messages": []} for i in range(8)]
    rows += [{"task_id": f"small-{i}", "repo": "small/repo", "messages": []} for i in range(2)]
    ds_p.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    bal = load_and_balance_rows([ds_p], repo_balance_alpha=0.5, repo_balance_max_mult=2.5, seed=42)
    assert sum(1 for r in bal if r["repo"] == "small/repo") == 4  # sqrt(8/2) = 2x -> 4
    assert sum(1 for r in bal if r["repo"] == "big/repo") == 8

    # 5. Multi-LoRA arm spec parser (including negative anti-LoRA weights)
    all_ids = [0, 1]
    arms = parse_arm_specs("r1=0:1.0;blend=0:0.6,1:0.5,2:-0.15", all_ids)
    assert arms == [
        ("r1", {0: 1.0, 1: 0.0, 2: 0.0}),
        ("blend", {0: 0.6, 1: 0.5, 2: -0.15}),
    ]


def test_v2_funnel_compress_and_saboteur_helpers(tmp_path: Path):
    from rsi_lab.funnel import summarize_outcomes
    from scripts.compress_thinking import compress_sample_distill_cot
    from scripts.saboteur_generate import (
        _build_env,
        _detect_pytest_version,
        _discover_source_test_pairs,
        _extract_json_obj,
        _is_spoiler_free,
    )

    # 1. Dynamic L2 harness ordering promotes winner over streak-failing harness
    cfg = AppConfig.load()
    cfg.funnel.l2_dynamic_order = True
    runner = CascadeFunnelRunner(cfg, MockLLMClient(), tmp_path / "r_dyn")
    runner._record_harness_result("dsh", False)
    runner._record_harness_result("dsh", False)
    runner._record_harness_result("pi", True)
    ordered = runner._order_l2_harnesses(["dsh", "pi", "codex"])
    assert ordered[0] == "pi"
    assert ordered[-1] == "dsh"

    # 2. summarize_outcomes counts L2_5_meta_protocol and L3_representation in harvested total
    outs = [
        TaskOutcome("t1", "r", True, "L1_baseline", "direct_react", "en", "", "", 1, 1.0),
        TaskOutcome("t2", "r", True, "L2_5_meta_protocol", "meta:repro_first", "en", "", "", 4, 2.0),
        TaskOutcome("t3", "r", True, "L3_representation", "direct_react", "repr:invariant", "", "", 7, 3.0),
    ]
    s = summarize_outcomes(outs)
    assert s["total_solved"] == 3
    assert s["l2_5_meta_protocol_recovered"] == 1
    assert s["l3_representation_recovered"] == 1
    assert s["upper_bound_harvested_for_distillation"] == 2

    # 3. rotate_representation caches and transforms via client
    class ReprMockClient(MockLLMClient):
        def __init__(self):
            self.calls = 0

        def chat(self, messages, tools=None, temperature=None, max_tokens=None, retries=0) -> LLMResponse:
            self.calls += 1
            return LLMResponse(content="PRECONDITION: x > 0\nINVARIANT: f(x) == x", reasoning_content="", tool_calls=[], raw={}, usage={})

    rm = ReprMockClient()
    from rsi_lab.translator import PromptTranslator
    tr = PromptTranslator(rm, tmp_path / "tcache.json")
    r1 = tr.rotate_representation("Bug prose here", "invariant")
    r2 = tr.rotate_representation("Bug prose here", "invariant")
    assert r1 == r2 and rm.calls == 1 and "PRECONDITION" in r1

    # 4. compress_sample_distill_cot compresses verbose turns while preserving tool_calls verbatim
    class CompMockClient:
        def chat(self, messages, tools=None, temperature=None, max_tokens=None, retries=0) -> LLMResponse:
            return LLMResponse(content="Short causal deduction: check foo() return value.", reasoning_content="", tool_calls=[], raw={}, usage={})

    tc_orig = [{"id": "c1", "type": "function", "function": {"name": "read_file", "arguments": '{"path":"a.py"}'}}]
    sample = {
        "task_id": "x-1",
        "repo": "a/b",
        "language": "en",
        "source_stage": "L2_multi_harness",
        "messages": [
            {"role": "user", "content": "fix bug"},
            {"role": "assistant", "reasoning_content": "rambling " * 300, "content": "reading", "tool_calls": tc_orig},
        ],
    }
    comp, oc, nc = compress_sample_distill_cot(CompMockClient(), sample, min_turn_chars=500, target_turn_chars=200)
    assert nc < oc * 0.2
    assert comp["messages"][1]["tool_calls"] == tc_orig
    assert comp["compressed_turns"] == 1

    # 5. Saboteur helpers: spoiler filter, JSON extractor, pair discovery
    assert _is_spoiler_free("Calling foo(0) returns None instead of 0.", "if x > 0:") is True
    assert _is_spoiler_free("I injected a bug on line 42.", "if x > 0:") is False
    assert _is_spoiler_free("Bug when running if x is not None and len(x) > 3:", "if x is not None and len(x) > 3:") is False
    assert _extract_json_obj('```json\n{"old_str":"a","new_str":"b"}\n```') == {"old_str": "a", "new_str": "b"}

    fake_repo = tmp_path / "fake_pkg"
    (fake_repo / "pkg").mkdir(parents=True)
    (fake_repo / "tests").mkdir(parents=True)
    (fake_repo / "pkg" / "utils.py").write_text("x = 1\n" * 60, encoding="utf-8")
    (fake_repo / "tests" / "test_utils.py").write_text("def test_x(): assert True\n", encoding="utf-8")
    pairs = _discover_source_test_pairs(fake_repo, "**/*.py", "**/test_*.py")
    assert pairs == [("pkg/utils.py", "tests/test_utils.py")]

    # Prose with stray braces + fenced JSON proposal
    noisy = 'Note {unrelated} text.\n```json\n{"old_str": "x = 1", "new_str": "x = 2"}\n```\nTrailing {brace}'
    assert _extract_json_obj(noisy) == {"old_str": "x = 1", "new_str": "x = 2"}
    assert _extract_json_obj("no json here") is None

    # Pytest version inference & plugin autoload guard
    pt_old = tmp_path / "pt_old"
    (pt_old / "src" / "_pytest").mkdir(parents=True)
    (pt_old / "src" / "_pytest" / "hookspec.py").write_text("def pytest_ignore_collect(path, config): pass\n")
    assert _detect_pytest_version(None, "HEAD", pt_old)[1][:2] == (6, 2)
    assert _build_env(pt_old, sys.executable).get("PYTEST_DISABLE_PLUGIN_AUTOLOAD") == "1"

    pt_new = tmp_path / "pt_new"
    (pt_new / "src" / "_pytest").mkdir(parents=True)
    (pt_new / "src" / "_pytest" / "hookspec.py").write_text("def pytest_ignore_collect(collection_path, config): pass\n")
    assert _detect_pytest_version(None, "HEAD", pt_new)[1][:2] == (7, 2)

    # 6. Tail-prune window compaction keeps header, never orphans tool msgs, keeps tail edit_file, masks first kept turn
    from scripts.run_cloud_round2_gguf import compact_messages_for_window

    long_msgs = [
        {"role": "system", "content": "sys"},
        {"role": "user", "content": "Fix bug in foo.py"},
    ]
    for i in range(6):
        fn = "edit_file" if i == 5 else "read_file"
        long_msgs.append({
            "role": "assistant",
            "reasoning_content": f"think {i} " * 40,
            "content": f"step {i}",
            "tool_calls": [{"id": f"c{i}", "type": "function", "function": {"name": fn, "arguments": f'{{"path":"f{i}.py"}}'}}],
        })
        long_msgs.append({"role": "tool", "tool_call_id": f"c{i}", "content": (f"line {i}\n" * 400)})

    char_tok = lambda ms: sum(len(str(m.get("content") or "")) + len(str(m.get("reasoning_content") or "")) for m in ms)
    comp_msgs, dropped, tot_t = compact_messages_for_window(long_msgs, char_tok, max_seq_len=4500, keep_recent_turns=2)
    assert tot_t == 6 and dropped >= 1
    assert comp_msgs[0]["role"] == "system" and comp_msgs[1]["role"] == "user"
    assert "earlier exploration turn" in comp_msgs[1]["content"]
    assert comp_msgs[2]["role"] == "assistant" and comp_msgs[2].get("train_mask") == 0
    # Final edit_file turn preserved and no orphan tool message
    for k, m in enumerate(comp_msgs):
        if m["role"] == "tool":
            assert k > 0 and comp_msgs[k - 1]["role"] in ("assistant", "tool")
    assert any(
        (tc.get("function") or {}).get("name") == "edit_file"
        for m in comp_msgs
        if m["role"] == "assistant"
        for tc in (m.get("tool_calls") or [])
    )
