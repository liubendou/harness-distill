---
name: harness-distill
description: >-
  Use when the user wants to run multi-harness x multi-language recursive self-improvement (RSI)
  distillation on real open-source repository bugs, train Qwen4-35B-A3B LoRA either on cloud (<$2.50)
  or offline on an 8 GB VRAM laptop via 3-tier offload and tail_prune 8K compaction, convert Qwen4
  (qwen4exp with fused attn_qkv_gate) PEFT LoRAs to llama.cpp GGUF adapters, or inspect reproducible
  Round-1 / Round-2 / Holdout-30 / Django-10 / blend_50_50 SWE-bench benchmarks.
---

# HarnessDistill Skill (`v0.3.0`)

## When to Trigger
- The user wants to convert external coding-agent harness gains (`Claude Code`, `Codex`, `Pi`, `OpenCode`, `DeepSeek Harness`) and cross-lingual gains (`en`, `zh`, `ja`, `ru`) into compact `llama.cpp` GGUF LoRA weights.
- The user needs to train `Qwen4-35B-A3B` (`UD-IQ4_XS`) offline on an **8 GB VRAM laptop** (`scripts/run_local_v030.sh`: 3-tier offload + `tail_prune` 8K compaction) or on a single cloud GPU (`< ¥20 / ~$2.50`).
- The user needs to export a HuggingFace PEFT LoRA for `Qwen4-35B-A3B` (`qwen4exp`) to a `llama.cpp` `.gguf` adapter without hitting `attn_qkv_gate` fusion mismatches.
- The user wants to reproduce HarnessDistill's Holdout-20 / Django-10 / Holdout-30 / `blend_50_50` SWE-bench benchmarks or run an offline doctor/VRAM check.

## Non-Interactive Execution Steps

1. **Install & run zero-GPU onboarding (always use `--json` for structured output)**:
   ```bash
   pip install -e ".[dev]"
   harness-distill quickstart --json
   harness-distill doctor --offline --json
   ```
2. **Inspect verified Round-1, Round-2, Holdout-30, Django-10 & `blend_50_50` metrics**:
   ```bash
   harness-distill benchmarks --json
   ```
3. **Estimate VRAM & cost (8 GB local 3-tier offload vs 24 GB / 80 GB cloud tiers)**:
   ```bash
   harness-distill vram-plan --vram-gb 8 --json
   ```
4. **Convert any Qwen4 (`qwen4exp`) PEFT LoRA checkpoint to `llama.cpp` GGUF**:
   ```bash
   harness-distill export-gguf \
     --adapter-dir ./outputs/qwen4-rsi-round2/checkpoint-51 \
     --output-dir ./outputs/gguf_loras \
     --json
   ```
5. **Run offline 8 GB laptop training (when user explicitly requests local training)**:
   ```bash
   bash scripts/run_local_v030.sh
   ```
6. **Sanitize & redact trajectories before training or public upload**:
   ```bash
   python scripts/sanitize_and_pack.py \
     --input-gold runs/round2_swebench/round2_combined_gold.jsonl \
     --output-gold runs/round2_swebench/round2_v2_clean_gold.jsonl \
     --strip-benchmark-meta --redact-paths --no-pack
   ```
7. **Run offline hermetic verification tests before modifying code**:
   ```bash
   pytest -v
   ```

## MCP Server (`harness-distill mcp`)
Exposes 6 zero-dependency JSON-RPC 2.0 stdio tools (inspect with `harness-distill mcp --list-tools`):
- `hd_doctor`, `hd_benchmarks`, `hd_export_qwen4_gguf`, `hd_quickstart`, `hd_vram_plan`, `hd_task_matrix`

## Guardrails & Anti-Patterns
- Never use `git worktree` sharing a parent `.git` object store for SWE-bench evaluation — always use `WorktreeSandbox` (`git archive` single-commit isolation) to prevent future-commit reward hacking.
- Always run `scripts/sanitize_and_pack.py --strip-benchmark-meta --redact-paths` before cloud training and assert `remaining_leaks_after_clean == 0`.
- When training `Qwen4-35B-A3B`, freeze the 20B Engram table, vision tower, and 256-expert MoE router; attach LoRA only to Attention / Gated DeltaNet + Shared Expert.
- Always use `pytest -v` (never `python tests/test_offline_pipeline.py`), and pass `--json` and `-y` / `--yes` when invoking CLI commands autonomously.
- Report exact McNemar `p` values honestly — overall Holdout-20/30 totals (`p = 0.07–0.17`) do not cross `α = 0.05`; statistical significance is on the `zh` subsets (`R2 Holdout-20 zh p=0.03125`, `R1 Holdout-30 zh p=0.03516`).
