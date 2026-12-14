#!/usr/bin/env bash
set -euo pipefail

# Portable llama-server launcher for Qwen4-35B-A3B + HarnessDistill Round-1 LoRA
# Override LLAMA_SERVER_BIN, MODEL_PATH, LORA_PATH, CTX_SIZE, or MOE_CACHE_MIB via env vars.
LLAMA_SERVER_BIN="${LLAMA_SERVER_BIN:-llama-server}"
MODEL="${1:-${MODEL_PATH:?Set MODEL_PATH or pass base GGUF path as arg 1}}"
LORA="${LORA_PATH:-./outputs/qwen4_rsi_round1/gguf_loras/round1-epoch3.gguf}"
N_CPU_MOE="${N_CPU_MOE:-40}"
MOE_CACHE_MIB="${MOE_CACHE_MIB:-2688}"
MOE_CPU_SHARE="${MOE_CPU_SHARE:-0.90}"
CTX_SIZE="${CTX_SIZE:-131072}"
SPEC_TYPE="${SPEC_TYPE:-ngram-mod}"
UBATCH="${UBATCH:-512}"

exec "$LLAMA_SERVER_BIN" \
  -m "$MODEL" \
  --alias 6.5astra \
  --lora "$LORA" \
  --load-mode mmap \
  --lazy-mode on \
  -ot per_layer_token_embd=CPU \
  -ngl 99 \
  --n-cpu-moe "$N_CPU_MOE" \
  --moe-cache-mib "$MOE_CACHE_MIB" \
  --moe-cache-cpu-share "$MOE_CPU_SHARE" \
  -c "$CTX_SIZE" \
  --parallel 1 \
  --kv-unified \
  -fa on \
  -ctk q4_0 \
  -ctv q4_0 \
  -t 12 \
  -tb 16 \
  --poll 50 \
  -b 2048 \
  -ub "$UBATCH" \
  --cache-ram 0 \
  --spec-type "$SPEC_TYPE" \
  --temp 1.0 \
  --top-p 0.95 \
  --top-k 20 \
  --min-p 0.0 \
  --presence-penalty 0.0 \
  --repeat-penalty 1.0 \
  --reasoning on \
  --reasoning-effort xhigh \
  --reasoning-budget -1 \
  --reasoning-format deepseek \
  --host 127.0.0.1 \
  --port 8080
