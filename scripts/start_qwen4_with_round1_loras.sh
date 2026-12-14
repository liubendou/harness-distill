#!/usr/bin/env bash
set -euo pipefail

# Portable multi-epoch hot-swap llama-server launcher for comparing Epoch 1/2/3 LoRAs
LLAMA_SERVER_BIN="${LLAMA_SERVER_BIN:-llama-server}"
MODEL="${1:-${MODEL_PATH:?Set MODEL_PATH or pass base GGUF path as arg 1}}"
LORA_DIR="${LORA_DIR:-./outputs/qwen4_rsi_round1/gguf_loras}"
N_CPU_MOE="${N_CPU_MOE:-40}"
MOE_CACHE_MIB="${MOE_CACHE_MIB:-2048}"
MOE_CPU_SHARE="${MOE_CPU_SHARE:-0.90}"
CTX_SIZE="${CTX_SIZE:-49152}"
DRAFT_MAX="${DRAFT_MAX:-2}"
SPEC_TYPE="${SPEC_TYPE:-draft-mtp}"
UBATCH="${UBATCH:-512}"

exec "$LLAMA_SERVER_BIN" \
  -m "$MODEL" \
  --alias 6.5astra \
  --lora-init-without-apply \
  --lora "$LORA_DIR/round1-epoch1.gguf,$LORA_DIR/round1-epoch2.gguf,$LORA_DIR/round1-epoch3.gguf" \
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
  --spec-draft-n-max "$DRAFT_MAX" \
  --spec-draft-type-k q4_0 \
  --spec-draft-type-v q4_0 \
  --spec-draft-n-ubatch 256 \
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
