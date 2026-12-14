# HarnessDistill Benchmarks

This directory contains reproducible evaluation data and statistical scripts for **HarnessDistill** Round 1 on real SWE-bench Verified open-source repository bugs.

## Quick Verification (Zero GPU Required)

```bash
python benchmarks/reproduce_report.py
# Or structured JSON output for CI / agents:
python benchmarks/reproduce_report.py --json
```

## Verified Round-1 Results Summary (20 Strictly Disjoint Held-Out Bugs · 40 Paired Trials)

| Evaluation Split | Paired Trials | Base (`scale=0.0`) | **Round-1 Epoch 3 (`scale=1.0`)** | Discordant (Wins / Regr.) | McNemar 1-Sided `p` |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Initial 7-Bug Split (`round1_holdout_ab_7bug.json`) | 14 (`en+zh`) | 3 / 14 (`21.4%`) | **7 / 14 (`50.0%`)** | `5 / 1` | `0.10938` |
| Independent 13-Bug Replication (`round1_holdout_ab_ext13.json`) | 26 (`en+zh`) | 8 / 26 (`30.8%`) | **9 / 26 (`34.6%`)** | `2 / 1` | `0.50000` |
| **Combined 20-Bug Suite (Overall)** | **40 (`en+zh`)** | **11 / 40 (`27.5%`)** | **16 / 40 (`40.0%`, +12.5 pp)** | **`7 / 2`** | **`0.08984`** |
| **Combined 20-Bug Suite — Chinese (`zh`) Only** | **20 (`zh`)** | **4 / 20 (`20.0%`)** | **8 / 20 (`40.0%`, 2.00×)** | **`4 / 0` (0 regr.)** | **`0.06250`** |
| **Combined 20-Bug Suite — English (`en`) Only** | **20 (`en`)** | **7 / 20 (`35.0%`)** | **8 / 20 (`40.0%`, +5.0 pp)** | `3 / 2` | `0.50000` |

## Methodology & Anti-Leakage Guarantees

1. **Zero Train/Test Overlap**: Held-out evaluation bugs are strictly disjoint from all 40 training tasks (`set(train) & set(holdout) == ∅`).
2. **Hermetic Git Sandboxes**: Every trial runs in a fresh `git archive <base_commit> | tar -x` single-commit sandbox so no agent can inspect future git history (`git log --all` returns 1 commit).
3. **Zero-Restart Identical-Seed A/B**: Both Base (`scale = 0.0`) and Evolved LoRA (`scale = 1.0`) run on the exact same `llama-server` process via `POST /lora-adapters`, using the exact same lightweight `direct_react` baseline (20 turns max, zero heavy harnesses, zero skill cards) and identical cached Chinese translations.
4. **Sanitized Distillation**: All 75 reconstructed trajectories are scrubbed of privileged-context leak phrases (`remaining_leaks_after_clean = 0`) and re-verified against official `FAIL_TO_PASS` + `PASS_TO_PASS` test suites.

## Re-Running Live A/B Evaluation Locally

```bash
# 1. Start local llama-server with hot-swap LoRA disabled by default
MODEL_PATH=/path/to/Qwen4-35B-A3B-abliterated-UD-IQ4_XS-00001-of-00002.gguf \
LORA_PATH=/path/to/round1-epoch3.gguf \
  bash scripts/start_qwen4_ab_fast.sh

# 2. Run paired Base (scale=0.0) vs LoRA (scale=1.0) evaluation
python scripts/ab_eval_lora.py \
  --tasks data/tasks/eval_holdout_20.jsonl \
  --languages en,zh \
  --lora-ids 0 --all-lora-ids 0 \
  --arm-names epoch3 \
  --out benchmarks/results/my_ab_eval.json
```
