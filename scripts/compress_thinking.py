#!/usr/bin/env python3
"""Compute-Shell Stripping (`xhigh -> concise`) Thinking Compressor.

Compresses verbose 20K-45K token `reasoning_content` trajectories from verified
gold datasets into crisp, decisive expert-intuition reasoning (targeting 3K-6K
tokens) while keeping verified tool calls & patches intact (and optionally
re-verifying end-to-end inside a fresh `WorktreeSandbox`).

Modes:
  - `distill-cot` (default, fast): compresses each verbose assistant turn's
    `reasoning_content` directly while keeping exact verified `tool_calls` and
    `tool` responses verbatim (so the verified patch stays 100% identical).
  - `rewrite-verify`: re-runs `run_direct_react` inside a fresh opaque sandbox
    with a concise-reasoning system prompt & neutral action summary, verifying
    with `WorktreeSandbox.verify()` before accepting.
"""
from __future__ import annotations

import argparse
import copy
import json
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from rsi_lab.config import AppConfig
from rsi_lab.harnesses import run_direct_react
from rsi_lab.llm_client import OpenAIClient
from rsi_lab.sandbox import TaskSpec, WorktreeSandbox, load_tasks
from scripts.sanitize_and_pack import clean_text, sanitize_messages


COT_COMPRESS_SYSTEM = (
    "You are an expert software engineer distilling verbose internal debugging thoughts "
    "into crisp, decisive expert-level reasoning. Given the context, the verbose thought, "
    "and the exact tool calls/reply taken on this turn, rewrite ONLY the internal thought "
    "into 2-6 tight, logical sentences (or short bullets) that directly motivate the exact "
    "action taken.\n"
    "STRICT RULES:\n"
    "1. Remove circular second-guessing, dead-end rambling, and repetition.\n"
    "2. Keep all exact file paths, line numbers, symbols, and real causal deductions.\n"
    "3. Never mention any hint, skill card, reference diff, gold patch, grader, or hidden test.\n"
    "4. Output ONLY the compressed reasoning text in the SAME language as the original thought."
)

CONCISE_SYSTEM_PROMPT = (
    "You are an expert software engineer fixing bugs in real open-source repositories. "
    "Think crisply and decisively—avoid repetitive second-guessing or long meanders. "
    "Inspect the exact relevant code, apply the minimal clean edit, and verify with the "
    "relevant test in as few turns as possible."
)


def _reasoning_chars(messages: list[dict[str, Any]]) -> int:
    return sum(len(m.get("reasoning_content") or "") for m in messages if m.get("role") == "assistant")


def _build_action_digest(messages: list[dict[str, Any]], verified_patch: str) -> str:
    lines = ["## Minimal Action Sequence"]
    step = 0
    for m in messages:
        if m.get("role") != "assistant":
            continue
        for tc in m.get("tool_calls") or []:
            step += 1
            fn = tc.get("function") or {}
            name = fn.get("name", "")
            args = fn.get("arguments", "")
            if not isinstance(args, str):
                args = json.dumps(args, ensure_ascii=False)
            if name == "edit_file":
                try:
                    d = json.loads(args)
                    lines.append(f"{step}. edit_file({d.get('path')})")
                except Exception:
                    lines.append(f"{step}. edit_file(...)")
            else:
                lines.append(f"{step}. {name}({args[:160]})")
    if verified_patch.strip():
        lines.append("\n## Minimal Change Summary\n```diff\n" + verified_patch[:4000] + "\n```")
    return "\n".join(lines)


def compress_sample_distill_cot(
    client: OpenAIClient,
    row: dict[str, Any],
    min_turn_chars: int = 1200,
    target_turn_chars: int = 700,
    temperature: float = 0.2,
) -> tuple[dict[str, Any], int, int]:
    """Compress verbose reasoning_content turn-by-turn while preserving verified tool_calls."""
    orig_msgs = row["messages"]
    new_msgs = copy.deepcopy(orig_msgs)
    orig_chars = _reasoning_chars(orig_msgs)
    compressed_turns = 0

    for i, m in enumerate(new_msgs):
        if m.get("role") != "assistant":
            continue
        rc = (m.get("reasoning_content") or "").strip()
        if len(rc) < min_turn_chars:
            continue

        tcs = m.get("tool_calls") or []
        tc_summary = json.dumps(
            [
                {
                    "name": (tc.get("function") or {}).get("name"),
                    "arguments": str((tc.get("function") or {}).get("arguments", ""))[:300],
                }
                for tc in tcs
            ],
            ensure_ascii=False,
        )
        content_snip = (m.get("content") or "")[:300]
        user_prompt = (
            f"Target max length: ~{target_turn_chars} characters.\n"
            f"Action taken (tool_calls): {tc_summary}\n"
            f"Assistant reply snippet: {content_snip}\n\n"
            f"=== VERBOSE THOUGHT ({len(rc)} chars) ===\n{rc[:14000]}"
        )
        resp = client.chat(
            messages=[
                {"role": "system", "content": COT_COMPRESS_SYSTEM},
                {"role": "user", "content": user_prompt},
            ],
            temperature=temperature,
            max_tokens=max(8192, target_turn_chars * 2),
        )
        cand = resp.content.strip()
        if not cand and resp.reasoning_content:
            # Guard in case xhigh server placed output inside reasoning_content
            cand = resp.reasoning_content.strip()[:target_turn_chars * 2]
        cand, _, _ = clean_text(cand, strip_benchmark_meta=True)
        if cand and len(cand) < int(len(rc) * 0.85):
            m["reasoning_content"] = cand
            compressed_turns += 1

    new_msgs, _, _ = sanitize_messages(new_msgs, strip_benchmark_meta=True)
    new_chars = _reasoning_chars(new_msgs)
    out = dict(row)
    out["messages"] = new_msgs
    out["source_stage"] = f"concise_cot_from_{row.get('source_stage', 'unknown')}"
    out["compression_mode"] = "distill-cot"
    out["orig_reasoning_chars"] = orig_chars
    out["compressed_reasoning_chars"] = new_chars
    out["compression_ratio"] = round(new_chars / max(1, orig_chars), 3)
    out["compressed_turns"] = compressed_turns
    return out, orig_chars, new_chars


def compress_sample_rewrite_verify(
    cfg: AppConfig,
    client: OpenAIClient,
    row: dict[str, Any],
    task: TaskSpec,
    max_turns: int = 12,
    temperature: float = 0.3,
) -> dict[str, Any] | None:
    """Re-solve cleanly inside a fresh opaque sandbox with concise-reasoning steering & verify."""
    orig_msgs = row["messages"]
    orig_chars = _reasoning_chars(orig_msgs)
    clean_user = next((m["content"] for m in orig_msgs if m.get("role") == "user"), "")
    if not clean_user:
        return None
    digest = _build_action_digest(orig_msgs, row.get("verified_patch") or "")
    guided = (
        f"{clean_user}\n\n"
        "=== PRIVATE CONCISE EXECUTION NOTES (NEVER MENTION) ===\n"
        f"{digest}\n\n"
        "Inspect the relevant code, apply the minimal fix, and run the relevant test. "
        "Keep every thought crisp and decisive; never refer to any notes, summary, or diff."
    )

    sb = WorktreeSandbox(task, cfg.paths["worktrees_root"], f"concise_{row.get('language', 'en')}", opaque_dir=True)
    workdir = sb.setup()
    try:
        res = run_direct_react(
            cfg,
            client,
            workdir,
            guided,
            language=row.get("language", "en"),
            system_prompt=CONCISE_SYSTEM_PROMPT,
            max_turns=max_turns,
            python_bin=task.python_bin,
            temperature=temperature,
        )
        ev = sb.verify()
    finally:
        sb.cleanup()

    if not ev.passed or not res.messages:
        return None

    saved = copy.deepcopy(res.messages)
    for m in saved:
        if m.get("role") == "user":
            m["content"] = clean_user
            break
    saved, _, _ = sanitize_messages(saved, strip_benchmark_meta=True)
    new_chars = _reasoning_chars(saved)
    out = dict(row)
    out["messages"] = saved
    out["verified_patch"] = ev.agent_patch
    out["source_stage"] = f"concise_rw_from_{row.get('source_stage', 'unknown')}"
    out["compression_mode"] = "rewrite-verify"
    out["orig_reasoning_chars"] = orig_chars
    out["compressed_reasoning_chars"] = new_chars
    out["compression_ratio"] = round(new_chars / max(1, orig_chars), 3)
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Compress verbose xhigh reasoning_content into concise expert CoT.")
    parser.add_argument("--input", default="runs/round2_swebench/round2_v2_clean_gold.jsonl")
    parser.add_argument("--output", default="runs/round2_swebench/round2_concise_gold.jsonl")
    parser.add_argument(
        "--task-pools",
        default="data/tasks/round1_train_pool.jsonl,data/tasks/round2_train_pool_110.jsonl",
        help="Task pools used when --mode rewrite-verify",
    )
    parser.add_argument("--mode", choices=["distill-cot", "rewrite-verify"], default="distill-cot")
    parser.add_argument("--top-n", type=int, default=25, help="Pick the N longest-reasoning samples to compress")
    parser.add_argument("--min-total-reasoning-chars", type=int, default=18000)
    parser.add_argument("--min-turn-chars", type=int, default=1200)
    parser.add_argument("--target-turn-chars", type=int, default=700)
    parser.add_argument("--max-ratio", type=float, default=0.70, help="Accept only if compressed/orig <= max-ratio")
    parser.add_argument("--dry-run", action="store_true", help="List selected longest samples without calling LLM")
    args = parser.parse_args()

    cfg = AppConfig.load()
    in_path = Path(args.input) if Path(args.input).is_absolute() else cfg.root_dir / args.input
    out_path = Path(args.output) if Path(args.output).is_absolute() else cfg.root_dir / args.output

    rows = [json.loads(l) for l in in_path.read_text(encoding="utf-8").splitlines() if l.strip()]
    scored = sorted(
        [(r, _reasoning_chars(r["messages"])) for r in rows],
        key=lambda x: x[1],
        reverse=True,
    )
    selected = [(r, c) for r, c in scored if c >= args.min_total_reasoning_chars][: args.top_n]
    print(f"[compress] mode={args.mode} | total={len(rows)} | selected={len(selected)} (min_rc={args.min_total_reasoning_chars})", flush=True)
    for r, c in selected[:10]:
        print(f"  - {r['task_id']} ({r['language']}) reasoning_chars={c:,}", flush=True)
    if args.dry_run:
        return

    done_keys: set[tuple[str, str]] = set()
    if out_path.exists():
        for l in out_path.read_text(encoding="utf-8").splitlines():
            if l.strip():
                d = json.loads(l)
                done_keys.add((d["task_id"], d["language"]))

    tasks_by_id: dict[str, TaskSpec] = {}
    if args.mode == "rewrite-verify":
        for tp_s in args.task_pools.split(","):
            tp_s = tp_s.strip()
            if not tp_s:
                continue
            tp = Path(tp_s) if Path(tp_s).is_absolute() else cfg.root_dir / tp_s
            for t in load_tasks(tp):
                tasks_by_id[t.task_id] = t

    client = OpenAIClient(cfg.llm)
    kept = 0
    for idx, (row, orig_c) in enumerate(selected, 1):
        key = (row["task_id"], row["language"])
        if key in done_keys:
            print(f"[{idx}/{len(selected)}] [SKIP] {key} already done", flush=True)
            continue
        if args.mode == "distill-cot":
            res_row, oc, nc = compress_sample_distill_cot(
                client, row, min_turn_chars=args.min_turn_chars, target_turn_chars=args.target_turn_chars
            )
            ratio = nc / max(1, oc)
            if ratio <= args.max_ratio:
                out_path.parent.mkdir(parents=True, exist_ok=True)
                with out_path.open("a", encoding="utf-8") as f:
                    f.write(json.dumps(res_row, ensure_ascii=False) + "\n")
                kept += 1
                print(f"[{idx}/{len(selected)}] KEEP {key}: {oc:,} -> {nc:,} chars ({ratio:.2f}x)", flush=True)
            else:
                print(f"[{idx}/{len(selected)}] DROP {key}: {oc:,} -> {nc:,} chars ({ratio:.2f}x > {args.max_ratio})", flush=True)
        else:
            task = tasks_by_id.get(row["task_id"])
            if not task:
                print(f"[{idx}/{len(selected)}] [SKIP] {key} TaskSpec missing", flush=True)
                continue
            res_row = compress_sample_rewrite_verify(cfg, client, row, task)
            if res_row and res_row["compression_ratio"] <= args.max_ratio:
                out_path.parent.mkdir(parents=True, exist_ok=True)
                with out_path.open("a", encoding="utf-8") as f:
                    f.write(json.dumps(res_row, ensure_ascii=False) + "\n")
                kept += 1
                print(
                    f"[{idx}/{len(selected)}] PASS {key}: {res_row['orig_reasoning_chars']:,} -> "
                    f"{res_row['compressed_reasoning_chars']:,} ({res_row['compression_ratio']:.2f}x)",
                    flush=True,
                )
            else:
                print(f"[{idx}/{len(selected)}] FAIL/DROP {key}", flush=True)

    print(f"[compress] Finished: newly_kept={kept} -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
