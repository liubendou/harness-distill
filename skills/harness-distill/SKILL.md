---
name: harness-distill
description: >-
  Use when the user wants to run multi-harness x multi-language recursive self-improvement (RSI)
  distillation on real open-source repository bugs, sanitize and pack agent trajectories for
  40K GGUF-packed LoRA training, convert Qwen4 (qwen4exp with fused attn_qkv_gate) PEFT LoRAs
  to llama.cpp GGUF adapters, or run zero-restart hot-swap A/B evaluations on local llama-server.
---

# HarnessDistill Skill

## When to Trigger
- The user wants to convert external coding agent harness gains (`Claude Code`, `Codex`, `Pi`, `OpenCode`, `DeepSeek Harness`) and cross-lingual gains (`en`, `zh`, `ja`, `ru`) into compact `llama.cpp` GGUF LoRA weights.
- The user needs to export a HuggingFace PEFT LoRA for `Qwen4-35B-A3B` (`qwen4exp`) to a `llama.cpp` `.gguf` adapter without hitting `attn_qkv_gate` fusion mismatches.
- The user wants to reproduce HarnessDistill's held-out SWE-bench A/B benchmarks or run a local doctor check.

## Non-Interactive Execution Steps

1. **Install & verify environment (always use `--json` for structured output)**:
   ```bash
   pip install -e .
   harness-distill doctor --json
   ```
2. **Inspect verified Round-1 & Round-2 benchmark metrics & McNemar p-values**:
   ```bash
   harness-distill benchmarks --json
   ```
3. **Convert any Qwen4 (`qwen4exp`) PEFT LoRA checkpoint to `llama.cpp` GGUF**:
   ```bash
   harness-distill export-gguf \
     --adapter-dir ./outputs/qwen4-rsi-round2/checkpoint-51 \
     --output-dir ./outputs/gguf_loras \
     --json
   ```
4. **Sanitize & redact trajectories before training or public upload**:
   ```bash
   python scripts/sanitize_and_pack.py \
     --input-gold runs/round2_swebench/round2_combined_gold.jsonl \
     --output-gold runs/round2_swebench/round2_v2_clean_gold.jsonl \
     --strip-benchmark-meta --redact-paths --no-pack
   ```
5. **Run offline hermetic verification tests before modifying code**:
   ```bash
   pytest -q tests/test_offline_pipeline.py
   ```

## Guardrails & Anti-Patterns
- Never use `git worktree` sharing a parent `.git` object store for SWE-bench evaluation — always use `WorktreeSandbox` (`git archive` single-commit isolation) to prevent future-commit reward hacking.
- Always run `scripts/sanitize_and_pack.py` before cloud training and assert `remaining_leaks_after_clean == 0`.
- When training `Qwen4-35B-A3B`, freeze the 20B Engram table, vision tower, and 256-expert MoE router; attach LoRA only to Attention / Gated DeltaNet + Shared Expert.
- Always pass `--json` and `-y` / `--yes` when invoking CLI commands from autonomous agents.
