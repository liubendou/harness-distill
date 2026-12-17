#!/usr/bin/env python3
"""Local Round-1 Autopilot:
1. Runs the 3-stage Multi-Harness x Multi-Language Funnel on `round1_train_pool.jsonl`
   (crash-safe resume across restarts).
2. Incrementally runs Shell-Stripping + Cross-Lingual Reconstruction after each task
   so `round1_gold.jsonl` and `round1_opsd_pairs.jsonl` grow in real time.
3. Packages a clean `cloud_upload_bundle/` + `.tar.gz` ready to upload the moment you
   rent a single 80GB H100/A100 GPU!
"""
from __future__ import annotations

import argparse
import json
import shutil
import tarfile
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from rsi_lab.config import AppConfig
from rsi_lab.distiller import ShellStrippingDistiller
from rsi_lab.funnel import CascadeFunnelRunner, summarize_outcomes
from rsi_lab.llm_client import OpenAIClient
from rsi_lab.sandbox import load_tasks


CLOUD_README_TEMPLATE = """# Cloud 80GB Single-GPU Training Bundle (Qwen4-35B-A3B RSI)

This bundle contains ONLY the compact, pytest-verified, zero-leakage datasets harvested locally
at 0 GPU-rental cost on your laptop.

## Files Included
- `round1_gold.jsonl`       — Clean canonical multi-lingual trajectories (Skill Cards stripped) for Round 1 SFT
- `round1_opsd_pairs.jsonl` — Paired student + privileged teacher contexts for Round 2 OPSD / COPSD
- `train_cloud_lora.py`     — Round 1 safe-target LoRA trainer (16K-32K full context, freezes Engram/Vision/MoE Router)
- `train_cloud_opsd.py`     — Round 2 shared-base OPSD + COPSD trainer
- `funnel_summary.json` & `distill_summary.json` — Local harvesting & distillation metrics

## 1. Install Dependencies on Rented 1x 80GB H100 / A100
```bash
pip install -U unsloth trl datasets accelerate bitsandbytes
```

## 2. Run Round 1 Full-Context LoRA (40K covers p95=41.8K, assistant-only loss, ~40-90 min)
Replace `--model` with the exact HF repo matching your local `abliterated` GGUF!
```bash
# On 1x H200 (141GB, pure BF16 lossless, 40K full context):
python3 train_cloud_lora.py \\
  --model huihui-ai/Huihui-Qwen4-35B-A3B-abliterated \\
  --data round1_gold.jsonl \\
  --output-dir ./outputs/qwen4-rsi-round1 \\
  --max-seq-len 40960 \\
  --lora-r 32 \\
  --lr 5e-5 \\
  --epochs 3

# On 1x H100 (80GB) or 1x H20 (96GB), append `--load-in-4bit`:
python3 train_cloud_lora.py \\
  --model huihui-ai/Huihui-Qwen4-35B-A3B-abliterated \\
  --data round1_gold.jsonl \\
  --output-dir ./outputs/qwen4-rsi-round1 \\
  --max-seq-len 40960 \\
  --lora-r 32 \\
  --lr 5e-5 \\
  --epochs 3 \\
  --load-in-4bit
```

## 3. Convert to Compact `.gguf` LoRA & Download Back to Laptop
```bash
python3 convert_lora_to_gguf.py \\
  --base Qwen/Qwen4-35B-A3B \\
  --outfile round1-lora.gguf \\
  ./outputs/qwen4-rsi-round1/lora_hf
```
Download `round1-lora.gguf` (~96 MB) to `./outputs/loras/round1-lora.gguf`, add:
```bash
--lora-init-without-apply --lora ./outputs/loras/round1-lora.gguf
```
to your `llama-server` launch script, and run zero-restart A/B evaluation on the strictly held-out test set:
```bash
python3 scripts/ab_eval_lora.py --tasks data/tasks/eval_holdout.jsonl --languages en,zh
```
"""


def build_cloud_bundle(run_dir: Path) -> Path:
    bundle_dir = run_dir / "cloud_upload_bundle"
    bundle_dir.mkdir(parents=True, exist_ok=True)

    for fn in ("round1_gold.jsonl", "round1_opsd_pairs.jsonl", "skill_cards.jsonl", "funnel_summary.json", "distill_summary.json"):
        src = run_dir / fn
        if src.exists():
            shutil.copy2(src, bundle_dir / fn)

    for script in ("train_cloud_lora.py", "train_cloud_opsd.py"):
        shutil.copy2(ROOT / "scripts" / script, bundle_dir / script)

    (bundle_dir / "README_CLOUD.md").write_text(CLOUD_README_TEMPLATE, encoding="utf-8")

    archive_path = run_dir / "cloud_upload_bundle.tar.gz"
    with tarfile.open(archive_path, "w:gz") as tar:
        tar.add(bundle_dir, arcname="cloud_upload_bundle")
    return archive_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Local Round-1 Autopilot (Funnel + Live Distill + Cloud Bundle).")
    parser.add_argument("--tasks", default="data/tasks/round1_train_pool.jsonl")
    parser.add_argument("--run-name", default="round1_swebench")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--reconstruct-langs", default="en,zh", help="Comma-separated languages for canonical reconstruction")
    parser.add_argument("--l1-replay-every", type=int, default=5, help="Include 1 of every N L1 baseline wins as anti-forgetting anchor (0=disabled)")
    parser.add_argument(
        "--exclude-tasks",
        default="data/tasks/eval_holdout_30.jsonl",
        help="Optional holdout JSONL whose task_ids are automatically excluded to prevent leakage (ignored if missing)",
    )
    parser.add_argument("--v2-funnel", action="store_true", help="Enable L2 dynamic ordering, L2.5 meta-protocols, and L3 representation rotation")
    parser.add_argument("--package-only", action="store_true", help="Only build cloud_upload_bundle from existing run")
    args = parser.parse_args()

    cfg = AppConfig.load()
    cfg.distillation.reconstruct_languages = [x.strip() for x in args.reconstruct_langs.split(",") if x.strip()]
    if args.v2_funnel:
        cfg.funnel.l2_dynamic_order = True
        if not cfg.funnel.l2_5_protocols:
            cfg.funnel.l2_5_protocols = ["repro_first", "three_hypotheses", "meta_custom"]
        if not cfg.funnel.l3_representations:
            cfg.funnel.l3_representations = ["invariant", "pseudocode", "socratic"]
    run_dir = cfg.paths["runs_dir"] / args.run_name
    run_dir.mkdir(parents=True, exist_ok=True)

    if args.package_only:
        tar_path = build_cloud_bundle(run_dir)
        print(f"[packaged] {tar_path} ({tar_path.stat().st_size // 1024} KB)")
        return

    tasks = load_tasks(cfg.root_dir / args.tasks)
    if args.exclude_tasks:
        excl_path = Path(args.exclude_tasks)
        if not excl_path.is_absolute():
            excl_path = cfg.root_dir / excl_path
        if excl_path.exists():
            excl_ids = {t.task_id for t in load_tasks(excl_path)}
            before_n = len(tasks)
            tasks = [t for t in tasks if t.task_id not in excl_ids]
            if len(tasks) != before_n:
                print(f"[guard] Excluded {before_n - len(tasks)} holdout task(s) from {excl_path.name}", flush=True)
    if args.limit:
        tasks = tasks[: args.limit]
    if not tasks:
        print(f"No tasks in {args.tasks}", file=sys.stderr)
        sys.exit(1)

    client = OpenAIClient(cfg.llm)
    funnel = CascadeFunnelRunner(cfg, client, run_dir)
    distiller = ShellStrippingDistiller(cfg, client, run_dir)

    completed = funnel._load_completed_task_ids()
    all_outcomes = []
    l1_counter = 0

    print(
        f"[autopilot] run={args.run_name} | total_tasks={len(tasks)} | already_done={len(completed)} | "
        f"reconstruct_langs={cfg.distillation.reconstruct_languages}",
        flush=True,
    )

    for idx, task in enumerate(tasks, 1):
        if task.task_id in completed:
            outcome = completed[task.task_id]
            print(f"[{idx}/{len(tasks)}] [RESUME] {task.task_id} -> {outcome.solved_stage} ({outcome.winning_harness}/{outcome.winning_language})", flush=True)
        else:
            print(f"\n[{idx}/{len(tasks)}] [RUN] {task.task_id} ({task.repo}) ...", flush=True)
            try:
                outcome = funnel.run_task(task)
            except Exception as exc:
                import traceback
                print(f"[{idx}/{len(tasks)}] [ERROR] {task.task_id} raised {exc!r}; skipping cleanly:", flush=True)
                traceback.print_exc()
                continue
            print(
                f"[{idx}/{len(tasks)}] [DONE] {task.task_id} -> solved={outcome.solved} "
                f"stage={outcome.solved_stage} winner={outcome.winning_harness}({outcome.winning_language}) "
                f"trials={outcome.trials_run} dur={outcome.total_duration_sec}s",
                flush=True,
            )
        all_outcomes.append(outcome)

        # Incrementally distill every L2/L3 upper-bound win (plus periodic L1 replay anchor)
        should_distill = False
        if outcome.solved and outcome.solved_stage in (
            "L2_multi_harness",
            "L2_5_meta_protocol",
            "L3_multi_language",
            "L3_representation",
        ):
            should_distill = True
        elif outcome.solved and outcome.solved_stage == "L1_baseline" and args.l1_replay_every > 0:
            l1_counter += 1
            if l1_counter % args.l1_replay_every == 1:
                should_distill = True

        if should_distill:
            print(f"  [distill] Shell-stripping & reconstructing {task.task_id} ({outcome.solved_stage})...", flush=True)
            ds = distiller.run({task.task_id: task}, [outcome], include_l1=True)
            print(
                f"  [distill] total_gold_samples={ds['total_gold_samples']} "
                f"(new={ds['new_reconstructed_samples']}, failed={ds['failed_reconstructions']})",
                flush=True,
            )

        # Update running summary & cloud bundle after each task so you can stop anytime cleanly!
        summary = summarize_outcomes(all_outcomes)
        (run_dir / "funnel_summary.json").write_text(
            json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        build_cloud_bundle(run_dir)

    tar_path = build_cloud_bundle(run_dir)
    print("\n=== ROUND-1 LOCAL AUTOPILOT COMPLETE ===", flush=True)
    print(json.dumps(summarize_outcomes(all_outcomes), ensure_ascii=False, indent=2), flush=True)
    print(f"[cloud_bundle] Ready for upload -> {tar_path} ({tar_path.stat().st_size // 1024} KB)", flush=True)


if __name__ == "__main__":
    main()
