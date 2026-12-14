#!/usr/bin/env python3
"""Zero-restart A/B Evaluator for local llama-server using POST /lora-adapters.

Evaluates held-out repository bugs across multiple languages using ONLY the naked
canonical `direct_react` baseline (zero heavy harnesses, zero skill cards):
  - Arm A: Base Qwen4-35B-A3B (`scale = 0.0`)
  - Arm B: Evolved RSI LoRA   (`scale = 1.0`)
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from rsi_lab.config import AppConfig
from rsi_lab.harnesses import run_direct_react
from rsi_lab.llm_client import OpenAIClient
from rsi_lab.sandbox import WorktreeSandbox, load_tasks
from rsi_lab.translator import PromptTranslator, build_bugfix_prompt


def eval_arm(
    cfg: AppConfig,
    client: OpenAIClient,
    translator: PromptTranslator,
    tasks,
    languages: list[str],
    arm_name: str,
    report: dict,
    out_path: Path,
) -> tuple[dict[str, dict[str, int]], list[dict]]:
    stats = {lang: {"passed": 0, "total": 0} for lang in languages}
    existing = report.get("details", {}).get(arm_name, [])
    by_key = {(d["task_id"], d["lang"]): d for d in existing}
    details: list[dict] = list(existing)

    for task in tasks:
        for lang in languages:
            if (task.task_id, lang) in by_key:
                d = by_key[(task.task_id, lang)]
                stats[lang]["total"] += 1
                if d["passed"]:
                    stats[lang]["passed"] += 1
                print(
                    f"  [{arm_name}] {task.task_id} ({lang}) -> {'PASS' if d['passed'] else 'FAIL'} (cached)",
                    flush=True,
                )
                continue
            text = translator.translate(task.problem_statement, task.source_language, lang)
            prompt = build_bugfix_prompt(text, task.repo, lang)
            sandbox = WorktreeSandbox(task, cfg.paths["worktrees_root"], f"ab_{arm_name}_{lang}")
            workdir = sandbox.setup()
            try:
                res = run_direct_react(
                    cfg, client, workdir, prompt, language=lang, python_bin=task.python_bin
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
                f"  [{arm_name}] {task.task_id} ({lang}) -> {'PASS' if ev.passed else 'FAIL'} "
                f"({res.duration_sec:.1f}s, turns={res.turns})",
                flush=True,
            )
    return stats, details


def main() -> None:
    parser = argparse.ArgumentParser(description="Hot-swap A/B evaluation of base vs RSI LoRA epochs.")
    parser.add_argument("--tasks", required=True, help="Held-out evaluation tasks.jsonl")
    parser.add_argument("--languages", default="en,zh", help="Comma-separated languages to evaluate")
    parser.add_argument("--lora-ids", default="0", help="Comma-separated adapter indices loaded in llama-server (e.g. 0,1,2)")
    parser.add_argument("--all-lora-ids", default="0,1,2", help="All adapter indices loaded in llama-server (for zeroing unused adapters)")
    parser.add_argument("--arm-names", default="", help="Optional comma-separated names matching --lora-ids (e.g. epoch2,epoch3)")
    parser.add_argument("--out", default="runs/ab_eval_report.json")
    args = parser.parse_args()

    cfg = AppConfig.load()
    tasks = load_tasks(Path(args.tasks))
    languages = [x.strip() for x in args.languages.split(",") if x.strip()]
    lora_ids = [int(x.strip()) for x in args.lora_ids.split(",") if x.strip()]
    all_lora_ids = [int(x.strip()) for x in args.all_lora_ids.split(",") if x.strip()]
    arm_names = [x.strip() for x in args.arm_names.split(",") if x.strip()] if args.arm_names else [f"lora_{i}" for i in lora_ids]
    assert len(arm_names) == len(lora_ids)

    client = OpenAIClient(cfg.llm)
    translator = PromptTranslator(client, cfg.paths["runs_dir"] / "ab_translation_cache.json")
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    report: dict = json.loads(out_path.read_text(encoding="utf-8")) if out_path.exists() else {"summary": {}, "details": {}}

    print("=== Arm 0: Base Model (all LoRA scales = 0.0) ===", flush=True)
    client.set_lora_adapters([{"id": i, "scale": 0.0} for i in all_lora_ids])
    base_stats, _ = eval_arm(cfg, client, translator, tasks, languages, "base", report, out_path)

    for lid, aname in zip(lora_ids, arm_names):
        print(f"\n=== Arm {aname}: LoRA id={lid} (scale = 1.0) ===", flush=True)
        client.set_lora_adapters([{"id": i, "scale": 1.0 if i == lid else 0.0} for i in all_lora_ids])
        eval_arm(cfg, client, translator, tasks, languages, aname, report, out_path)

    print("\n=== A/B Comparison Summary ===", flush=True)
    for lang in languages:
        row_str = f"  [{lang}] Base: {base_stats[lang]['passed']}/{base_stats[lang]['total']}"
        for aname in arm_names:
            r = report["summary"][aname][lang]
            row_str += f"  |  {aname}: {r['passed']}/{r['total']}"
        print(row_str, flush=True)


if __name__ == "__main__":
    main()
