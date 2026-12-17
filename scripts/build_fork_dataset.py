#!/usr/bin/env python3
"""Track B: Counterfactual Fork / Pivotal-Turn Recovery Dataset Builder.

Mines real L1_baseline failed trajectories from `trials.jsonl` for tasks that were
subsequently solved by L2/L3, selects a genuine dead-end fork point `k` (prefix
turns 1..k kept on-policy and marked `train_mask=0`), and optionally drives the
local model from turn `k+1` to:
  1. Pause and recognize the flawed assumption naturally (no mention of hints),
  2. Pivot to the real root cause and apply a minimal clean fix,
  3. Pass official sandbox verification (`WorktreeSandbox.verify()`),
  4. Strip the temporary steering prompt & sanitize any residual leak phrases.

Two modes:
  - `--extract-only` (0 GPU): writes `fork_candidates.jsonl` with exact prefix slices.
  - `--generate` (uses local llama-server): generates & verifies `fork_gold.jsonl`.
"""
from __future__ import annotations

import argparse
import copy
import json
import re
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from rsi_lab.config import AppConfig
from rsi_lab.harnesses import _exec_canonical_tool, run_direct_react
from rsi_lab.llm_client import OpenAIClient
from rsi_lab.sandbox import TaskSpec, WorktreeSandbox, load_tasks
from scripts.sanitize_and_pack import clean_text, sanitize_messages


def _turn_boundaries(messages: list[dict[str, Any]]) -> list[tuple[int, int, dict[str, Any], list[dict[str, Any]]]]:
    """Return list of (turn_idx_1based, end_msg_exclusive, assistant_msg, tool_msgs)."""
    boundaries: list[tuple[int, int, dict[str, Any], list[dict[str, Any]]]] = []
    i = 0
    turn = 0
    n = len(messages)
    while i < n:
        m = messages[i]
        if m.get("role") == "assistant":
            turn += 1
            j = i + 1
            tools: list[dict[str, Any]] = []
            while j < n and messages[j].get("role") == "tool":
                tools.append(messages[j])
                j += 1
            # Only treat as a valid fork boundary if every tool_call got its tool reply
            expected_tc = len(m.get("tool_calls") or [])
            if expected_tc > 0 and len(tools) == expected_tc:
                boundaries.append((turn, j, m, tools))
            i = j
        else:
            i += 1
    return boundaries


def _msg_chars(msgs: list[dict[str, Any]]) -> int:
    return sum(len(json.dumps(m, ensure_ascii=False)) for m in msgs)


def _tool_signature(asst_msg: dict[str, Any]) -> list[tuple[str, str]]:
    sigs: list[tuple[str, str]] = []
    for tc in asst_msg.get("tool_calls") or []:
        fn = tc.get("function") or {}
        name = str(fn.get("name") or "")
        args = fn.get("arguments")
        arg_s = args if isinstance(args, str) else json.dumps(args, sort_keys=True, ensure_ascii=False)
        sigs.append((name, arg_s))
    return sigs


def select_fork_point(
    messages: list[dict[str, Any]],
    min_turn: int = 3,
    max_turn: int = 10,
    max_prefix_chars: int = 42000,
) -> tuple[int, int, str, list[dict[str, Any]]] | None:
    """Pick a realistic dead-end turn boundary within token budget.

    Returns (fork_turn, end_msg_idx, reason, prefix_edit_calls) or None.
    """
    bounds = _turn_boundaries(messages)
    if not bounds:
        return None

    seen_sigs: set[tuple[str, str]] = set()
    candidates: list[tuple[int, int, int, str, list[dict[str, Any]]]] = []
    safe_bounds: list[tuple[int, int, list[dict[str, Any]]]] = []
    edits_so_far: list[dict[str, Any]] = []

    for turn, end_idx, asst, tools in bounds:
        # Track edits performed up to this boundary so sandbox replay matches transcript
        has_risky_shell_write = False
        for tc, tout in zip(asst.get("tool_calls") or [], tools):
            fn = tc.get("function") or {}
            fn_name = fn.get("name", "")
            raw_args = fn.get("arguments", "{}")
            try:
                parsed = json.loads(raw_args) if isinstance(raw_args, str) else (raw_args or {})
            except json.JSONDecodeError:
                parsed = {}
            out_s = str(tout.get("content") or "")
            if fn_name == "edit_file" and out_s.startswith("OK:"):
                edits_so_far.append(parsed)
            elif fn_name == "run_shell":
                cmd = str(parsed.get("command") or "")
                # Skip boundaries after shell commands that likely mutated tracked files
                if any(tok in cmd for tok in (" > ", " >> ", "sed -i", "git apply", "git checkout", "rm ", "mv ", "tee ")):
                    has_risky_shell_write = True
        if has_risky_shell_write:
            break

        prefix = messages[:end_idx]
        if _msg_chars(prefix) > max_prefix_chars:
            break
        if turn >= 2:
            safe_bounds.append((turn, end_idx, copy.deepcopy(edits_so_far)))
        if turn < min_turn:
            for sig in _tool_signature(asst):
                seen_sigs.add(sig)
            continue
        if turn > max_turn:
            break

        reason = "exploration_midpoint"
        score = 1
        # Highest priority: a shell test failure right after inspecting/editing (classic wrong-turn pivot!)
        if any(
            (tc.get("function") or {}).get("name") == "run_shell"
            and not str(tout.get("content") or "").startswith("exit_code=0")
            for tc, tout in zip(asst.get("tool_calls") or [], tools)
        ):
            reason = "failed_shell_check"
            score = 4 + (2 if edits_so_far else 0)
        # Second priority: repeated identical tool call (loop trap)
        elif any(sig in seen_sigs for sig in _tool_signature(asst)):
            reason = "repeated_tool_call"
            score = 3
        # Third priority: empty search / failed edit_file
        elif any(
            str(tout.get("content") or "").startswith("ERROR:")
            or str(tout.get("content") or "").strip() == "(no matches)"
            for tout in tools
        ):
            reason = "dead_end_lookup_or_edit"
            score = 2

        candidates.append((score, turn, end_idx, reason, copy.deepcopy(edits_so_far)))
        for sig in _tool_signature(asst):
            seen_sigs.add(sig)

    if not candidates:
        if not safe_bounds:
            return None
        ft, fe, edits = safe_bounds[-1]
        return ft, fe, "budget_fallback", edits

    # Prefer highest score, then slightly deeper turn (more realistic dead-end)
    candidates.sort(key=lambda x: (x[0], x[1]), reverse=True)
    _, ft, fe, reason, edits = candidates[0]
    return ft, fe, reason, edits


def extract_candidates(
    run_dirs: list[Path],
    out_path: Path,
    min_turn: int = 3,
    max_turn: int = 10,
    max_prefix_chars: int = 42000,
    exclude_ids: set[str] | None = None,
) -> list[dict[str, Any]]:
    excluded = exclude_ids or set()
    seen_tasks: set[str] = set()
    records: list[dict[str, Any]] = []

    for rdir in run_dirs:
        outcomes_p = rdir / "outcomes.jsonl"
        skills_p = rdir / "skill_cards.jsonl"
        trials_p = rdir / "trials.jsonl"
        if not (outcomes_p.exists() and skills_p.exists() and trials_p.exists()):
            print(f"[skip] Incomplete run dir: {rdir}", flush=True)
            continue

        outcomes = {
            json.loads(l)["task_id"]: json.loads(l)
            for l in outcomes_p.read_text(encoding="utf-8").splitlines()
            if l.strip()
        }
        skills = {
            json.loads(l)["task_id"]: json.loads(l)
            for l in skills_p.read_text(encoding="utf-8").splitlines()
            if l.strip()
        }
        target_ids = {
            tid
            for tid, o in outcomes.items()
            if o.get("solved")
            and o.get("solved_stage") in ("L2_multi_harness", "L3_multi_language")
            and tid in skills
            and tid not in excluded
            and tid not in seen_tasks
        }
        if not target_ids:
            continue

        l1_fails: dict[str, dict[str, Any]] = {}
        with trials_p.open("r", encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                row = json.loads(line)
                tid = row.get("task_id")
                if tid in target_ids and row.get("stage") == "L1_baseline" and not row.get("passed"):
                    if row.get("messages") and tid not in l1_fails:
                        l1_fails[tid] = row

        for tid in sorted(l1_fails.keys()):
            trial = l1_fails[tid]
            msgs = trial["messages"]
            pick = select_fork_point(
                msgs,
                min_turn=min_turn,
                max_turn=max_turn,
                max_prefix_chars=max_prefix_chars,
            )
            if pick is None:
                continue
            ft, fe, reason, edits = pick
            prefix_msgs = []
            for m in msgs[:fe]:
                nm = copy.deepcopy(m)
                nm["train_mask"] = 0
                prefix_msgs.append(nm)

            records.append({
                "task_id": tid,
                "repo": outcomes[tid]["repo"],
                "source_run": rdir.name,
                "source_stage": outcomes[tid]["solved_stage"],
                "source_harness": outcomes[tid]["winning_harness"],
                "source_language": outcomes[tid]["winning_language"],
                "language": trial.get("language", "en"),
                "l1_total_turns": int(trial.get("turns") or 0),
                "fork_turn": ft,
                "fork_reason": reason,
                "prefix_msg_count": len(prefix_msgs),
                "prefix_chars": _msg_chars(prefix_msgs),
                "prefix_edits": edits,
                "prefix_messages": prefix_msgs,
                "skill_card": skills[tid]["skill_card"],
                "winning_patch": outcomes[tid].get("winning_patch") or skills[tid].get("winning_patch", ""),
            })
            seen_tasks.add(tid)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in records) + "\n",
        encoding="utf-8",
    )
    print(f"[extract] Saved {len(records)} fork candidates -> {out_path}", flush=True)
    print("  repos:", dict(Counter(r["repo"] for r in records)), flush=True)
    print("  reasons:", dict(Counter(r["fork_reason"] for r in records)), flush=True)
    print("  with_prefix_edits:", sum(1 for r in records if r["prefix_edits"]), flush=True)
    if records:
        pcs = sorted(r["prefix_chars"] for r in records)
        print(f"  prefix_chars: min={pcs[0]} p50={pcs[len(pcs)//2]} max={pcs[-1]}", flush=True)
    return records


_OLD_WORKTREE_RE = re.compile(r"/[^\s\"'`]+/data/worktrees/[^\s\"'`/]+")


def _rewrite_worktree_paths(messages: list[dict[str, Any]], replacement: str) -> list[dict[str, Any]]:
    """Rewrite stale historical worktree paths inside L1 prefix messages so the model
    never tries to `cd` into a deleted sandbox directory during fork recovery.
    """
    out: list[dict[str, Any]] = []
    for raw in messages:
        m = copy.deepcopy(raw)
        for field in ("content", "reasoning_content"):
            val = m.get(field)
            if isinstance(val, str) and "/data/worktrees/" in val:
                m[field] = _OLD_WORKTREE_RE.sub(replacement, val)
        if m.get("tool_calls"):
            for tc in m["tool_calls"]:
                fn = tc.get("function")
                if isinstance(fn, dict) and isinstance(fn.get("arguments"), str) and "/data/worktrees/" in fn["arguments"]:
                    fn["arguments"] = _OLD_WORKTREE_RE.sub(replacement, fn["arguments"])
        out.append(m)
    return out


def _neutralize_guide(text: str) -> str:
    """Rename legacy fallback headings so generation prompts never utter leak keywords."""
    out = text.replace("Debugging Skill Card", "Technical Investigation Notes")
    out = out.replace("Verified Winning Diff", "Minimal Change Summary")
    cleaned, _, _ = clean_text(out, strip_benchmark_meta=True)
    return cleaned or out


def generate_recoveries(
    cfg: AppConfig,
    candidates: list[dict[str, Any]],
    tasks_by_id: dict[str, TaskSpec],
    out_gold: Path,
    limit: int | None = None,
    max_recovery_turns: int = 22,
    max_retries: int = 2,
    temperature: float = 0.5,
) -> None:
    client = OpenAIClient(cfg.llm)
    done_ids: set[str] = set()
    if out_gold.exists():
        for line in out_gold.read_text(encoding="utf-8").splitlines():
            if line.strip():
                done_ids.add(json.loads(line)["task_id"])

    todo = [c for c in candidates if c["task_id"] not in done_ids and c["task_id"] in tasks_by_id]
    if limit is not None:
        todo = todo[:limit]
    print(f"[generate] total_candidates={len(candidates)} already_done={len(done_ids)} to_run={len(todo)}", flush=True)

    ok_cnt = 0
    for idx, cand in enumerate(todo, 1):
        tid = cand["task_id"]
        task = tasks_by_id[tid]
        guide = _neutralize_guide(cand["skill_card"])
        patch = cand.get("winning_patch") or ""

        # Strip train_mask when feeding live model
        clean_prefix = []
        for m in cand["prefix_messages"]:
            nm = copy.deepcopy(m)
            nm.pop("train_mask", None)
            clean_prefix.append(nm)

        succeeded = False
        for attempt in range(1, max_retries + 1):
            steer = (
                "STOP AND RE-EVALUATE FROM FIRST PRINCIPLES. "
                "Your previous exploration above stalled or went down the wrong track. "
                "Use the silent technical facts below to naturally step back in your own reasoning, "
                "spot what assumption was wrong, undo any unneeded edits if present, inspect the right location, "
                "apply the minimal fix, and run ONLY the single directly relevant test file/case. "
                "HARD RULES:\n"
                "1. Write strictly as if you deduced this pivot solely from the repository code and tool output above—"
                "never refer to any notes, facts, guide, card, hint, diff, or grader.\n"
                "2. Always use relative paths inside the current working directory; NEVER run `cd /...`, `find /`, or `git stash`.\n"
                "3. Do NOT run the full test suite. The moment your minimal fix passes the directly relevant test, STOP calling tools and output a concise 2-sentence final summary.\n\n"
                f"{guide}"
            )
            if attempt >= 2 and patch.strip():
                steer += f"\n\nTarget minimal change (apply cleanly via `edit_file`, never mention):\n```diff\n{patch[:5000]}\n```"

            sb = WorktreeSandbox(task, cfg.paths["worktrees_root"], f"fork_try{attempt}", opaque_dir=True)
            workdir = sb.setup()
            # Rebase any stale worktree paths in the L1 prefix onto the live sandbox directory
            live_prefix = _rewrite_worktree_paths(clean_prefix, str(workdir))
            init_msgs = live_prefix + [{"role": "user", "content": steer}]
            try:
                replay_ok = True
                for ed in cand.get("prefix_edits") or []:
                    res_s = _exec_canonical_tool(workdir, "edit_file", ed, python_bin=task.python_bin)
                    if not res_s.startswith("OK:"):
                        print(f"  [warn] {tid}: prefix edit replay failed ({res_s[:80]}); skipping edits", flush=True)
                        replay_ok = False
                        break
                if not replay_ok:
                    break

                run_res = run_direct_react(
                    cfg,
                    client,
                    workdir,
                    prompt="",
                    language=cand.get("language", "en"),
                    max_turns=max_recovery_turns,
                    python_bin=task.python_bin,
                    temperature=temperature,
                    initial_messages=init_msgs,
                )
                ev = sb.verify()
            finally:
                sb.cleanup()

            if ev.passed and len(run_res.messages) > len(init_msgs):
                # Drop the temporary steering user message so the trained model pivots directly from the tool output!
                recovery_suffix = run_res.messages[len(init_msgs):]
                recovery_clean, h_hits, m_hits = sanitize_messages(recovery_suffix, strip_benchmark_meta=True)
                for m in recovery_clean:
                    m["train_mask"] = 1

                saved_prefix = _rewrite_worktree_paths(cand["prefix_messages"], ".")
                combined_msgs = saved_prefix + _rewrite_worktree_paths(recovery_clean, ".")
                sample = {
                    "task_id": tid,
                    "repo": task.repo,
                    "language": cand.get("language", "en"),
                    "source_stage": f"fork_from_{cand['source_stage']}",
                    "source_harness": cand["source_harness"],
                    "source_language": cand["source_language"],
                    "fork_turn": cand["fork_turn"],
                    "fork_reason": cand["fork_reason"],
                    "recovery_turns": run_res.turns,
                    "leak_sentences_removed": h_hits + m_hits,
                    "messages": combined_msgs,
                    "verified_patch": ev.agent_patch,
                }
                out_gold.parent.mkdir(parents=True, exist_ok=True)
                with out_gold.open("a", encoding="utf-8") as f:
                    f.write(json.dumps(sample, ensure_ascii=False) + "\n")
                ok_cnt += 1
                succeeded = True
                print(
                    f"[{idx}/{len(todo)}] PASS {tid} (fork@{cand['fork_turn']}, rec_turns={run_res.turns}, "
                    f"attempt={attempt}, cleaned={h_hits + m_hits}, dur={run_res.duration_sec:.1f}s)",
                    flush=True,
                )
                break
            else:
                print(
                    f"[{idx}/{len(todo)}] retry {tid} attempt={attempt} passed={ev.passed} "
                    f"f2p={ev.fail_to_pass_ok} p2p={ev.pass_to_pass_ok} files={ev.modified_files[:4]} "
                    f"turns={run_res.turns} err={(run_res.error or ev.test_stderr[:80])[:100]!r}",
                    flush=True,
                )
        if not succeeded:
            print(f"[{idx}/{len(todo)}] FAIL {tid}", flush=True)

    print(f"[generate] Done: newly_generated={ok_cnt}/{len(todo)} -> {out_gold}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Build counterfactual fork / pivotal-turn recovery dataset.")
    parser.add_argument(
        "--run-dirs",
        default="runs/round1_swebench,runs/round2_swebench",
        help="Comma-separated run directories containing trials.jsonl, outcomes.jsonl, skill_cards.jsonl",
    )
    parser.add_argument(
        "--task-pools",
        default="data/tasks/round1_train_pool.jsonl,data/tasks/round2_train_pool_110.jsonl",
        help="Comma-separated task pool JSONLs to resolve TaskSpec metadata during --generate",
    )
    parser.add_argument(
        "--exclude-tasks",
        default="data/tasks/eval_holdout_30.jsonl",
        help="Holdout JSONL to exclude from extraction",
    )
    parser.add_argument("--candidates-out", default="runs/round2_swebench/fork_candidates.jsonl")
    parser.add_argument("--gold-out", default="runs/round2_swebench/round2_fork_gold.jsonl")
    parser.add_argument("--min-turn", type=int, default=3)
    parser.add_argument("--max-turn", type=int, default=10)
    parser.add_argument("--max-prefix-chars", type=int, default=42000)
    parser.add_argument("--extract-only", action="store_true", help="Only extract fork candidates (no LLM calls)")
    parser.add_argument("--generate", action="store_true", help="Run local LLM to generate verified pivot recoveries")
    parser.add_argument("--limit", type=int, default=None, help="Optional max candidates to generate this invocation")
    parser.add_argument("--max-recovery-turns", type=int, default=22)
    parser.add_argument("--max-retries", type=int, default=2)
    parser.add_argument("--temperature", type=float, default=0.5)
    args = parser.parse_args()

    cfg = AppConfig.load()
    run_dirs = [(Path(p.strip()) if Path(p.strip()).is_absolute() else cfg.root_dir / p.strip()) for p in args.run_dirs.split(",") if p.strip()]
    cand_path = Path(args.candidates_out) if Path(args.candidates_out).is_absolute() else cfg.root_dir / args.candidates_out
    gold_path = Path(args.gold_out) if Path(args.gold_out).is_absolute() else cfg.root_dir / args.gold_out

    exclude_ids: set[str] = set()
    if args.exclude_tasks:
        ep = Path(args.exclude_tasks) if Path(args.exclude_tasks).is_absolute() else cfg.root_dir / args.exclude_tasks
        if ep.exists():
            exclude_ids = {t.task_id for t in load_tasks(ep)}

    if args.extract_only or not cand_path.exists():
        candidates = extract_candidates(
            run_dirs,
            cand_path,
            min_turn=args.min_turn,
            max_turn=args.max_turn,
            max_prefix_chars=args.max_prefix_chars,
            exclude_ids=exclude_ids,
        )
    else:
        candidates = [json.loads(l) for l in cand_path.read_text(encoding="utf-8").splitlines() if l.strip()]
        print(f"[load] Loaded {len(candidates)} existing candidates from {cand_path}", flush=True)

    if args.generate and not args.extract_only:
        tasks_by_id: dict[str, TaskSpec] = {}
        for tp_s in args.task_pools.split(","):
            tp_s = tp_s.strip()
            if not tp_s:
                continue
            tp = Path(tp_s) if Path(tp_s).is_absolute() else cfg.root_dir / tp_s
            for t in load_tasks(tp):
                tasks_by_id[t.task_id] = t
        generate_recoveries(
            cfg,
            candidates,
            tasks_by_id,
            gold_path,
            limit=args.limit,
            max_recovery_turns=args.max_recovery_turns,
            max_retries=args.max_retries,
            temperature=args.temperature,
        )


if __name__ == "__main__":
    main()
