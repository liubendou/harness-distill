#!/usr/bin/env bash
# 100% offline local low-VRAM (8 GB) LoRA trainer for Qwen4-35B-A3B (`qwen4exp`).
#
# Uses Unsloth gguf_packed=True + 39-layer 3-tier offload (GPU / host RAM / O_DIRECT NVMe in-place
# GGUF reads) + tail_prune 8K compaction (retains 92%+ of edit_file turns & ~0.53 supervised ratio).
#
# Override any default via env vars, or append extra CLI flags at the end.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

PYTHON_BIN="${PYTHON_BIN:-$HOME/opt/unsloth-py312/bin/python}"
MODEL_DIR="${MODEL_DIR:-$HOME/models/Qwen4-35B-A3B-abliterated-UD-IQ4_XS}"
GGUF_FILE="${GGUF_FILE:-Qwen4-35B-A3B-abliterated-UD-IQ4_XS-00001-of-00002.gguf}"
DATA_PRIMARY="${DATA_PRIMARY:-$ROOT/runs/round2_swebench/round3_clean_concise_133.jsonl}"
DATA_EXTRA="${DATA_EXTRA:-$ROOT/runs/round2_swebench/round2_fork_gold.clean.jsonl}"
OUT_DIR="${OUT_DIR:-$ROOT/outputs/qwen4_rsi_round3_local}"
PREFIX="${PREFIX:-round3_local}"
CACHE_ROOT="${CACHE_ROOT:-$HOME/.cache}"

MAX_SEQ_LEN="${MAX_SEQ_LEN:-8192}"
LORA_R="${LORA_R:-16}"
LORA_ALPHA="${LORA_ALPHA:-32}"
EPOCHS="${EPOCHS:-2}"
LR="${LR:-3.5e-5}"
GRAD_ACCUM="${GRAD_ACCUM:-8}"
REPO_BALANCE_ALPHA="${REPO_BALANCE_ALPHA:-0.5}"
OFFLOAD_LAYERS="${OFFLOAD_LAYERS:-39}"
HOST_LIMIT="${HOST_LIMIT:-11GB}"

LOCK_FILE="$OUT_DIR/.train.lock"
mkdir -p "$OUT_DIR" "$CACHE_ROOT/unsloth_offload" "$CACHE_ROOT/tmp" "$CACHE_ROOT/torchinductor" "$CACHE_ROOT/triton"

exec 9>"$LOCK_FILE"
if ! flock -n 9; then
  echo "[error] Another local training process holds $LOCK_FILE" >&2
  exit 1
fi

if [ ! -x "$PYTHON_BIN" ]; then
  echo "[error] Training python not found at $PYTHON_BIN" >&2
  exit 1
fi
if [ ! -f "$MODEL_DIR/$GGUF_FILE" ]; then
  echo "[error] Base GGUF not found at $MODEL_DIR/$GGUF_FILE" >&2
  exit 1
fi
if pgrep -f "llama-server" >/dev/null 2>&1; then
  echo "[error] llama-server is currently running and holding VRAM; stop it first." >&2
  exit 1
fi

# 100% offline & low-VRAM 3-tier offload settings (verified on 8 GB RTX 5070 + 22 GiB RAM)
unset ALL_PROXY all_proxy || true
export UNSLOTH_DISABLE_STATISTICS=1
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export UNSLOTH_OFFLOAD_DISK_DIR="$CACHE_ROOT/unsloth_offload"
export UNSLOTH_OFFLOAD_HOST_LIMIT="$HOST_LIMIT"
export TMPDIR="$CACHE_ROOT/tmp"
export TORCHINDUCTOR_CACHE_DIR="$CACHE_ROOT/torchinductor"
export TRITON_CACHE_DIR="$CACHE_ROOT/triton"
export UNSLOTH_GC_KEEP_LAYERS=0
export UNSLOTH_OFFLOAD_OPTIMIZER_STATE=1
export UNSLOTH_OFFLOAD_OPTIMIZER_STATE_RESIDENT=auto
export PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True"
export PYTHONUNBUFFERED=1

MON_LOG="$OUT_DIR/telemetry.log"
: > "$MON_LOG"
(
  while true; do
    ts="$(date +%H:%M:%S)"
    gpu="$(nvidia-smi --query-gpu=memory.used,memory.total,utilization.gpu,temperature.gpu,power.draw --format=csv,noheader,nounits 2>/dev/null | head -n1 || echo 'n/a')"
    ram="$(LC_ALL=C free -m | awk '/Mem:/ {printf "%d/%d(avail:%d)", $3, $2, $7}')"
    swp="$(LC_ALL=C free -m | awk '/Swap:/ {printf "%d/%d", $3, $2}')"
    echo "$ts GPU=[$gpu] RAM=${ram}MiB SWP=${swp}MiB" >> "$MON_LOG"
    sleep 30
  done
) &
MON_PID=$!
trap 'kill "$MON_PID" 2>/dev/null || true' EXIT

echo "=== HarnessDistill Local v0.3.0 Training Start: $(date -Iseconds) ==="
echo "  python=$PYTHON_BIN | out=$OUT_DIR | prefix=$PREFIX"
echo "  seq=$MAX_SEQ_LEN (tail_prune) | r=$LORA_R alpha=$LORA_ALPHA | epochs=$EPOCHS | ga=$GRAD_ACCUM | lr=$LR | balance=$REPO_BALANCE_ALPHA"
echo "  offload_layers=$OFFLOAD_LAYERS | host_limit=$HOST_LIMIT"

"$PYTHON_BIN" -u "$ROOT/scripts/run_cloud_round2_gguf.py" \
  --model-dir "$MODEL_DIR" \
  --gguf-file "$GGUF_FILE" \
  --data "$DATA_PRIMARY" \
  --extra-data "$DATA_EXTRA" \
  --output-dir "$OUT_DIR" \
  --prefix "$PREFIX" \
  --max-seq-len "$MAX_SEQ_LEN" \
  --window-mode tail_prune \
  --lora-r "$LORA_R" \
  --lora-alpha "$LORA_ALPHA" \
  --epochs "$EPOCHS" \
  --lr "$LR" \
  --weight-decay 0.05 \
  --lora-l2-anchor 1e-4 \
  --repo-balance-alpha "$REPO_BALANCE_ALPHA" \
  --warmup-steps 4 \
  --grad-accum "$GRAD_ACCUM" \
  --save-strategy epoch \
  --offload-layers "$OFFLOAD_LAYERS" \
  "$@"

echo "=== SHA256 Checksums ==="
if [ -d "$OUT_DIR/gguf_loras" ]; then
  (cd "$OUT_DIR/gguf_loras" && sha256sum *.gguf | tee SHA256SUMS.txt)
fi
echo "=== HarnessDistill Local v0.3.0 Training Done: $(date -Iseconds) ==="
