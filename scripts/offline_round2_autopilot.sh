#!/usr/bin/env bash
# 100% Offline, Self-Healing Round-2 Autopilot (independent of Antigravity / internet).
# Launch with: setsid nohup bash scripts/offline_round2_autopilot.sh > runs/round2_swebench/offline_autopilot.log 2>&1 < /dev/null &
set -uo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="${HARNESS_DISTILL_ROOT:-$(cd "$SCRIPT_DIR/.." && pwd)}"
RUN_NAME="${ROUND2_RUN_NAME:-round2_swebench}"
RUN_DIR="$ROOT/runs/$RUN_NAME"
POOL_PRIMARY="${ROUND2_POOL:-$ROOT/data/tasks/round2_train_pool_110.jsonl}"
POOL_FALLBACK="$ROOT/data/tasks/round2_train_pool.jsonl"
SERVER_LOG="$RUN_DIR/offline_llama_server.log"

LLAMA_ROOT="${LLAMA_ROOT:-$HOME/opt/llama-b13146}"
LLAMA_BIN="${LLAMA_BIN:-$LLAMA_ROOT/llama-b13146/llama-server}"
CUDA_LIB_DIR="${CUDA_LIB_DIR:-$LLAMA_ROOT/cudart-llama-b13146-bin-ubuntu-cuda-13.5-x64}"
BASE_GGUF="${BASE_GGUF:-$HOME/models/Qwen4-35B-A3B-abliterated-UD-IQ4_XS/Qwen4-35B-A3B-abliterated-UD-IQ4_XS-00001-of-00002.gguf}"
INIT_LORA="${INIT_LORA:-$HOME/models/loras/qwen4_rsi_round1/round1-epoch3.gguf}"
MODEL_ALIAS="${MODEL_ALIAS:-6.5astra}"
EXTRA_PATH="${EXTRA_PATH:-$HOME/.local/node-v22/bin:$HOME/.opencode/bin}"

mkdir -p "$RUN_DIR"

# Disable ALL CLI auto-updaters, telemetry, and online hub checks so offline runs never hang
export DISABLE_AUTOUPDATER=1
export CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC=1
export DO_NOT_TRACK=1
export NO_UPDATE_NOTIFIER=1
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export PYTHONDONTWRITEBYTECODE=1
export PATH="$EXTRA_PATH:$ROOT/tools/node_modules/.bin:$PATH"

log() {
  echo "[$(date '+%Y-%m-%d %H:%M:%S')] $*"
}

server_healthy() {
  curl -sf --max-time 3 http://127.0.0.1:8080/health >/dev/null 2>&1
}

ensure_server() {
  if server_healthy; then
    return 0
  fi
  log "llama-server not responding; launching resilient 48K MTP Round-1 Epoch 3 server..."
  # Kill any wedged server first
  pkill -f "[l]lama-b13146/llama-server" 2>/dev/null || true
  sleep 2

  for cache_mib in 2688 2304 2048 1792; do
    log "Trying llama-server with MOE_CACHE_MIB=${cache_mib}..."
    (
      export LD_LIBRARY_PATH="$CUDA_LIB_DIR"
      cd "$LLAMA_ROOT"
      LORA_ARGS=()
      if [ -n "$INIT_LORA" ] && [ -f "$INIT_LORA" ]; then
        LORA_ARGS=(--lora "$INIT_LORA")
      fi
      exec setsid "$LLAMA_BIN" \
        -m "$BASE_GGUF" \
        --alias "$MODEL_ALIAS" \
        "${LORA_ARGS[@]}" \
        --load-mode mmap \
        --lazy-mode on \
        -ot per_layer_token_embd=CPU \
        -ngl 99 \
        --n-cpu-moe 40 \
        --moe-cache-mib "$cache_mib" \
        --moe-cache-cpu-share 0.90 \
        -c 49152 \
        --parallel 1 \
        --kv-unified \
        -fa on \
        -ctk q4_0 \
        -ctv q4_0 \
        -t 12 \
        -tb 16 \
        --poll 50 \
        -b 2048 \
        -ub 512 \
        --cache-ram 0 \
        --spec-type draft-mtp \
        --spec-draft-n-max 2 \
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
        --port 8080 >> "$SERVER_LOG" 2>&1 < /dev/null
    ) &
    local spid=$!
    for _ in $(seq 1 45); do
      if server_healthy; then
        # Verify one tiny real inference so cuBLAS allocation succeeds
        if curl -sf --max-time 60 http://127.0.0.1:8080/v1/chat/completions \
          -H "Content-Type: application/json" \
          -d '{"model":"6.5astra","messages":[{"role":"user","content":"OK"}],"max_tokens":4}' >/dev/null 2>&1; then
          log "llama-server READY and inference-verified (MOE_CACHE_MIB=${cache_mib}, pid=${spid})."
          return 0
        fi
        break
      fi
      sleep 1
    done
    log "MOE_CACHE_MIB=${cache_mib} failed readiness/inference check; falling back..."
    kill "$spid" 2>/dev/null || true
    sleep 2
  done
  log "ERROR: All llama-server VRAM fallback configs failed!"
  return 1
}

log "=== Offline Round-2 Autopilot started (PID=$$) ==="

# Step 1: Wait for any in-flight expand_round2_pool.py to finish
while pgrep -f "[e]xpand_round2_pool.py" >/dev/null 2>&1; do
  log "Waiting for expand_round2_pool.py to finish building round2_train_pool_120.jsonl..."
  sleep 30
done

TARGET_POOL="$POOL_PRIMARY"
if [ ! -f "$TARGET_POOL" ] || [ "$(wc -l < "$TARGET_POOL")" -lt 48 ]; then
  TARGET_POOL="$POOL_FALLBACK"
fi
TOTAL_TASKS=$(wc -l < "$TARGET_POOL")
log "Selected offline harvest pool: $TARGET_POOL ($TOTAL_TASKS verified tasks, excluding holdout_30)"

# Step 2: Wait for any existing 48-task run_round1_local.py to finish cleanly (zero lost in-flight work)
while pgrep -f "[r]un_round1_local.py" >/dev/null 2>&1; do
  if ! server_healthy; then
    log "Detected dead llama-server while existing run_round1_local.py is alive; reviving..."
    ensure_server || true
  fi
  sleep 30
done

# Step 3: Self-healing resume loop across ALL tasks in TARGET_POOL (100% offline!)
cd "$ROOT"
for attempt in $(seq 1 50); do
  DONE_CNT=0
  if [ -f "$RUN_DIR/outcomes.jsonl" ]; then
    DONE_CNT=$(wc -l < "$RUN_DIR/outcomes.jsonl")
  fi
  if [ "$DONE_CNT" -ge "$TOTAL_TASKS" ]; then
    log "ALL $DONE_CNT / $TOTAL_TASKS tasks completed!"
    break
  fi
  ensure_server || { sleep 30; continue; }
  log "Launch attempt #$attempt: resuming Round-2 harvest ($DONE_CNT / $TOTAL_TASKS done) -> $TARGET_POOL"
  python3 -u scripts/run_round1_local.py \
    --tasks "$TARGET_POOL" \
    --run-name "$RUN_NAME" \
    --reconstruct-langs en,zh,ja \
    --l1-replay-every 4
  RC=$?
  log "run_round1_local.py exited with code $RC; sleeping 10s before checking resume state..."
  sleep 10
done

# Step 4: Final sanitization & cloud bundle packaging (100% offline)
log "Running final leak sanitization & Round-2 cloud bundle packaging..."
if [ -f "$RUN_DIR/round1_gold.jsonl" ]; then
  cp -f "$RUN_DIR/round1_gold.jsonl" "$RUN_DIR/round2_gold.raw.backup.jsonl"
  python3 -u scripts/sanitize_and_pack.py --run-dir "$RUN_DIR" --strip-benchmark-meta || true
fi
python3 -u scripts/run_round1_local.py --tasks "$TARGET_POOL" --run-name "$RUN_NAME" --package-only || true

RUN_DIR="$RUN_DIR" python3 - <<'PY' > "$RUN_DIR/OFFLINE_ALL_DONE.txt"
import json, os
from collections import Counter
from pathlib import Path
from datetime import datetime

rdir = Path(os.environ["RUN_DIR"])
print(f"Completed at: {datetime.now().isoformat()}")
if (rdir / "funnel_summary.json").exists():
    print("\n=== FUNNEL SUMMARY ===")
    print((rdir / "funnel_summary.json").read_text())
if (rdir / "round1_gold.jsonl").exists():
    rows = [json.loads(l) for l in (rdir / "round1_gold.jsonl").read_text().splitlines() if l.strip()]
    print(f"\n=== GOLD TRAJECTORIES: {len(rows)} ({len({r['task_id'] for r in rows})} unique tasks) ===")
    print("Repos:", dict(Counter(r.get("repo") or r.get("task_id","").split("__")[0] for r in rows)))
    print("Langs:", dict(Counter(r.get("language") for r in rows)))
if (rdir / "round1_opsd_pairs.jsonl").exists():
    opsd = sum(1 for l in (rdir / "round1_opsd_pairs.jsonl").read_text().splitlines() if l.strip())
    print(f"OPSD PAIRS: {opsd}")
PY

cat "$RUN_DIR/OFFLINE_ALL_DONE.txt"
sync
log "=== ALL DONE! Stopping llama-server to cool down GPU. ==="
pkill -f "[l]lama-b13146/llama-server" 2>/dev/null || true
