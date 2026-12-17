#!/usr/bin/env python3
"""Zero-restart A/B Evaluator for local llama-server using POST /lora-adapters.

Evaluates held-out repository bugs across multiple languages using ONLY the naked
canonical `direct_react` baseline (zero heavy harnesses, zero skill cards):
  - Arm A: Base Qwen4-35B-A3B (`scale = 0.0`)
  - Arm B+: Single or blended multi-LoRA recipes (e.g. `blend=0:0.6,1:0.5,2:-0.15`)

Also supports optional `--probe-swap-latency` to measure whether `llama-server`
triggers KV-cache re-prefill when switching LoRA weights mid-conversation.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from rsi_lab.config import AppConfig
from rsi_lab.harnesses import run_direct_react
from rsi_lab.llm_client import OpenAIClient
from rsi_lab.sandbox import WorktreeSandbox, load_tasks
from rsi_lab.translator import PromptTranslator, build_bugfix_prompt


def parse_arm_specs(spec_str: str, all_lora_ids: list[int]) -> list[tuple[str, dict[int, float]]]:
    """Parse semicolon-separated `name=id:scale,id:scale` specs into arm recipes."""
    arms: list[tuple[str, dict[int, float]]] = []
    for raw_arm in spec_str.split(";"):
        raw_arm = raw_arm.strip()
        if not raw_arm:
            continue
        if "=" not in raw_arm:
            raise ValueError(f"Invalid --arm-specs entry (expected name=id:scale,...): {raw_arm!r}")
        name, rhs = raw_arm.split("=", 1)
        name = name.strip()
        weights: dict[int, float] = {i: 0.0 for i in all_lora_ids}
        for pair in rhs.split(","):
            pair = pair.strip()
            if not pair:
                continue
            lid_s, sc_s = pair.split(":", 1)
            lid = int(lid_s.strip())
            weights[lid] = float(sc_s.strip())
            if lid not in all_lora_ids:
                all_lora_ids.append(lid)
        arms.append((name, weights))
    # Normalize every arm dict to contain all known lora ids
    all_sorted = sorted(set(all_lora_ids))
    return [(n, {i: w.get(i, 0.0) for i in all_sorted}) for n, w in arms]


def weights_to_payload(weights: dict[int, float]) -> list[dict[str, float | int]]:
    return [{"id": i, "scale": float(weights[i])} for i in sorted(weights.keys())]


def probe_swap_latency(client: OpenAIClient, base_weights: dict[int, float], target_weights: dict[int, float]) -> None:
    """Measure mid-conversation POST /lora-adapters RPC latency and KV-cache re-prefill timing."""
    filler = "def helper_fn(x):\n    return (x * 31 + 17) ^ 0x5A5A\n\n" * 180  # ~2K tokens
    base_msgs = [
        {"role": "system", "content": "Reply with a single word OK."},
        {"role": "user", "content": f"Context:\n{filler}\nAcknowledge receipt."},
        {"role": "assistant", "content": "OK"},
    ]

    print("=== Probing mid-conversation LoRA swap latency ===", flush=True)
    client.set_lora_adapters(weights_to_payload(base_weights))
    r0 = client.chat(base_msgs + [{"role": "user", "content": "Say OK again."}], temperature=0.0, max_tokens=8, seed=1)
    t0 = r0.raw.get("timings") or {}
    print(f"  [warm-up / base]   prompt_n={t0.get('prompt_n')} cache_n={t0.get('cache_n')} prompt_ms={t0.get('prompt_ms')}", flush=True)

    # Control: same adapter, extended turn
    r1 = client.chat(
        base_msgs + [{"role": "user", "content": "Say OK again."}, {"role": "assistant", "content": "OK"}, {"role": "user", "content": "Third OK."}],
        temperature=0.0,
        max_tokens=8,
        seed=1,
    )
    t1 = r1.raw.get("timings") or {}
    print(f"  [no-swap / base]   prompt_n={t1.get('prompt_n')} cache_n={t1.get('cache_n')} prompt_ms={t1.get('prompt_ms')}", flush=True)

    # Swap to target adapter right before next continuation turn
    ts0 = time.monotonic()
    client.set_lora_adapters(weights_to_payload(target_weights))
    rpc_ms = round((time.monotonic() - ts0) * 1000.0, 2)
    r2 = client.chat(
        base_msgs + [{"role": "user", "content": "Say OK again."}, {"role": "assistant", "content": "OK"}, {"role": "user", "content": "Third OK."}],
        temperature=0.0,
        max_tokens=8,
        seed=1,
    )
    t2 = r2.raw.get("timings") or {}
    print(f"  [after-swap]       rpc_ms={rpc_ms} prompt_n={t2.get('prompt_n')} cache_n={t2.get('cache_n')} prompt_ms={t2.get('prompt_ms')}", flush=True)


def eval_arm(
    cfg: AppConfig,
    client: OpenAIClient,
    translator: PromptTranslator,
    tasks,
    languages: list[str],
    arm_name: str,
    report: dict,
    out_path: Path,
    temperature: float | None = None,
    seed: int | None = None,
    repeats: int = 1,
) -> tuple[dict[str, dict[str, int]], list[dict]]:
    stats = {lang: {"passed": 0, "total": 0} for lang in languages}
    existing = report.get("details", {}).get(arm_name, [])
    by_key = {(d["task_id"], d["lang"], int(d.get("repeat", 0))): d for d in existing}
    details: list[dict] = list(existing)

    for rep in range(repeats):
        rep_seed = (seed + rep) if seed is not None else None
        for task in tasks:
            for lang in languages:
                key = (task.task_id, lang, rep)
                if key in by_key:
                    d = by_key[key]
                    stats[lang]["total"] += 1
                    if d["passed"]:
                        stats[lang]["passed"] += 1
                    print(
                        f"  [{arm_name}] {task.task_id} ({lang}, r{rep}) -> {'PASS' if d['passed'] else 'FAIL'} (cached)",
                        flush=True,
                    )
                    continue
                text = translator.translate(task.problem_statement, task.source_language, lang)
                prompt = build_bugfix_prompt(text, task.repo, lang)
                sandbox = WorktreeSandbox(task, cfg.paths["worktrees_root"], f"ab_{arm_name}_{lang}_r{rep}", opaque_dir=True)
                workdir = sandbox.setup()
                try:
                    res = run_direct_react(
                        cfg,
                        client,
                        workdir,
                        prompt,
                        language=lang,
                        python_bin=task.python_bin,
                        temperature=temperature,
                        seed=rep_seed,
                    )
                    ev = sandbox.verify()
                finally:
                    sandbox.cleanup()
                stats[lang]["total"] += 1
                if ev.passed:
                    stats[lang]["passed"] += 1
                rec = {
                    "task_id": task.task_id,
                    "repo": task.repo,
                    "lang": lang,
                    "repeat": rep,
                    "seed": rep_seed,
                    "passed": ev.passed,
                    "fail_to_pass_ok": ev.fail_to_pass_ok,
                    "pass_to_pass_ok": ev.pass_to_pass_ok,
                    "modified_files": ev.modified_files,
                    "duration_sec": round(res.duration_sec, 1),
                    "turns": res.turns,
                    "error": res.error or ev.cheating_reason,
                }
                details.append(rec)
                report.setdefault("details", {})[arm_name] = details
                report.setdefault("summary", {})[arm_name] = stats
                out_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
                print(
                    f"  [{arm_name}] {task.task_id} ({lang}, r{rep}) -> {'PASS' if ev.passed else 'FAIL'} "
                    f"({res.duration_sec:.1f}s, turns={res.turns})",
                    flush=True,
                )
    return stats, details


def print_repo_breakdown(report: dict, arm_names: list[str], task_ids: set[str]) -> None:
    repos = sorted({d["repo"] for an in arm_names for d in report.get("details", {}).get(an, []) if d["task_id"] in task_ids})
    if not repos:
        return
    print("\n=== Per-Repo Breakdown ===", flush=True)
    for repo in repos:
        parts = []
        for an in arm_names:
            rows = [d for d in report.get("details", {}).get(an, []) if d["repo"] == repo and d["task_id"] in task_ids]
            ok = sum(1 for d in rows if d["passed"])
            parts.append(f"{an}: {ok}/{len(rows)}")
        print(f"  [{repo:20s}] " + "  |  ".join(parts), flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Hot-swap A/B evaluation of base vs single/blended RSI LoRA arms.")
    parser.add_argument("--tasks", required=True, help="Held-out evaluation tasks.jsonl")
    parser.add_argument("--languages", default="en,zh", help="Comma-separated languages to evaluate")
    parser.add_argument("--lora-ids", default="0", help="Comma-separated adapter indices loaded in llama-server (e.g. 0,1,2)")
    parser.add_argument("--all-lora-ids", default="0,1,2", help="All adapter indices loaded in llama-server (for zeroing unused adapters)")
    parser.add_argument("--arm-names", default="", help="Optional comma-separated names matching --lora-ids (e.g. epoch2,epoch3)")
    parser.add_argument(
        "--arm-specs",
        default="",
        help="Optional multi-LoRA recipe specs `name=id:scale,id:scale;...` (overrides --lora-ids/--arm-names)",
    )
    parser.add_argument("--skip-base", action="store_true", help="Skip evaluating the all-zero base arm")
    parser.add_argument("--temperature", type=float, default=None, help="Optional sampling temperature override")
    parser.add_argument("--seed", type=int, default=None, help="Optional RNG seed (incremented per repeat)")
    parser.add_argument("--repeats", type=int, default=1, help="Number of paired repeats per (task, lang)")
    parser.add_argument("--probe-swap-latency", action="store_true", help="Only probe mid-conversation LoRA swap / KV cache latency")
    parser.add_argument("--out", default="runs/ab_eval_report.json")
    args = parser.parse_args()

    cfg = AppConfig.load()
    tasks = load_tasks(Path(args.tasks))
    languages = [x.strip() for x in args.languages.split(",") if x.strip()]
    all_lora_ids = [int(x.strip()) for x in args.all_lora_ids.split(",") if x.strip()]

    if args.arm_specs.strip():
        arms = parse_arm_specs(args.arm_specs, all_lora_ids)
        all_lora_ids = sorted(set(all_lora_ids))
    else:
        lora_ids = [int(x.strip()) for x in args.lora_ids.split(",") if x.strip()]
        arm_names = [x.strip() for x in args.arm_names.split(",") if x.strip()] if args.arm_names else [f"lora_{i}" for i in lora_ids]
        assert len(arm_names) == len(lora_ids)
        all_lora_ids = sorted(set(all_lora_ids) | set(lora_ids))
        arms = [(an, {i: (1.0 if i == lid else 0.0) for i in all_lora_ids}) for lid, an in zip(lora_ids, arm_names)]

    base_weights = {i: 0.0 for i in all_lora_ids}
    client = OpenAIClient(cfg.llm)

    if args.probe_swap_latency:
        assert arms, "Provide at least one non-base arm via --lora-ids or --arm-specs for --probe-swap-latency"
        probe_swap_latency(client, base_weights, arms[0][1])
        return

    translator = PromptTranslator(client, cfg.paths["runs_dir"] / "ab_translation_cache.json")
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    report: dict = json.loads(out_path.read_text(encoding="utf-8")) if out_path.exists() else {"summary": {}, "details": {}}
    report.setdefault("arm_recipes", {})["base"] = base_weights

    evaluated_arms: list[str] = []
    if not args.skip_base and all(n != "base" for n, _ in arms):
        print("=== Arm 0: Base Model (all LoRA scales = 0.0) ===", flush=True)
        client.set_lora_adapters(weights_to_payload(base_weights))
        eval_arm(
            cfg, client, translator, tasks, languages, "base", report, out_path,
            temperature=args.temperature, seed=args.seed, repeats=args.repeats,
        )
        evaluated_arms.append("base")

    for aname, weights in arms:
        report["arm_recipes"][aname] = weights
        active_desc = ", ".join(f"{i}:{w}" for i, w in sorted(weights.items()) if w != 0.0) or "all 0.0"
        print(f"\n=== Arm {aname}: [{active_desc}] ===", flush=True)
        client.set_lora_adapters(weights_to_payload(weights))
        eval_arm(
            cfg, client, translator, tasks, languages, aname, report, out_path,
            temperature=args.temperature, seed=args.seed, repeats=args.repeats,
        )
        evaluated_arms.append(aname)

    print("\n=== A/B Comparison Summary ===", flush=True)
    task_ids = {t.task_id for t in tasks}
    for lang in languages:
        parts = []
        for aname in evaluated_arms:
            r = report["summary"][aname][lang]
            parts.append(f"{aname}: {r['passed']}/{r['total']}")
        print(f"  [{lang}] " + "  |  ".join(parts), flush=True)
    # Overall totals across languages
    totals = []
    for aname in evaluated_arms:
        ok = sum(report["summary"][aname][lang]["passed"] for lang in languages)
        tot = sum(report["summary"][aname][lang]["total"] for lang in languages)
        totals.append(f"{aname}: {ok}/{tot} ({100.0 * ok / max(1, tot):.1f}%)")
    print("  [ALL] " + "  |  ".join(totals), flush=True)
    print_repo_breakdown(report, evaluated_arms, task_ids)


if __name__ == "__main__":
    main()
