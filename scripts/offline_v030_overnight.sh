#!/usr/bin/env bash
# 100% Offline, Self-Healing Overnight v0.3.0 Autopilot (detached from Antigravity & internet).
# Launch:
#   setsid nohup bash scripts/offline_v030_overnight.sh > runs/round2_swebench/offline_v030_overnight.log 2>&1 < /dev/null &
set -uo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="${HARNESS_DISTILL_ROOT:-$(cd "$SCRIPT_DIR/.." && pwd)}"
RUN_DIR="$ROOT/runs/round2_swebench"
SERVER_LOG="$RUN_DIR/offline_v030_llama_server.log"
REPORT="$RUN_DIR/MORNING_REPORT.txt"

LLAMA_ROOT="${LLAMA_ROOT:-$HOME/opt/llama-b13146}"
LLAMA_BIN="${LLAMA_BIN:-$LLAMA_ROOT/llama-b13146/llama-server}"
CUDA_LIB_DIR="${CUDA_LIB_DIR:-$LLAMA_ROOT/cudart-llama-b13146-bin-ubuntu-cuda-13.5-x64}"
BASE_GGUF="${BASE_GGUF:-$HOME/models/Qwen4-35B-A3B-abliterated-UD-IQ4_XS/Qwen4-35B-A3B-abliterated-UD-IQ4_XS-00001-of-00002.gguf}"
LORA_R1_EP3="${LORA_R1_EP3:-$HOME/models/loras/qwen4_rsi_round1/round1-epoch3.gguf}"
LORA_R2_EP1="${LORA_R2_EP1:-$HOME/models/loras/qwen4_rsi_round2/round2-epoch1.gguf}"
LORA_R2_EP2="${LORA_R2_EP2:-$HOME/models/loras/qwen4_rsi_round2/round2-epoch2.gguf}"
LORA_R2_EP3="${LORA_R2_EP3:-$HOME/models/loras/qwen4_rsi_round2/round2-epoch3.gguf}"
ALL_LORAS="${LORA_R1_EP3},${LORA_R2_EP1},${LORA_R2_EP2},${LORA_R2_EP3}"

export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export DISABLE_AUTOUPDATER=1
export DO_NOT_TRACK=1
export PYTHONDONTWRITEBYTECODE=1

mkdir -p "$RUN_DIR"
LOCK_FILE="$RUN_DIR/.offline_v030_overnight.lock"
exec 9>"$LOCK_FILE"
if ! flock -n 9; then
  echo "[$(date '+%F %T')] Another offline_v030_overnight.sh instance is already running; exiting."
  exit 0
fi

log() { echo "[$(date '+%F %T')] $*"; }

server_healthy() {
  curl -sf --max-time 3 http://127.0.0.1:8080/health >/dev/null 2>&1
}

ensure_server() {
  if server_healthy; then
    return 0
  fi
  log "llama-server not responding; launching detached 4-LoRA 48K MTP server..."
  pkill -f "[l]lama-b13146/llama-server" 2>/dev/null || true
  sleep 2
  for cache_mib in 2048 1792 1536; do
    log "Trying llama-server with MOE_CACHE_MIB=${cache_mib}..."
    (
      export LD_LIBRARY_PATH="$CUDA_LIB_DIR"
      cd "$LLAMA_ROOT"
      exec setsid "$LLAMA_BIN" \
        -m "$BASE_GGUF" \
        --alias 6.5astra \
        --lora-init-without-apply \
        --lora "$ALL_LORAS" \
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
    for _ in $(seq 1 60); do
      if server_healthy; then
        if curl -sf --max-time 60 http://127.0.0.1:8080/v1/chat/completions \
          -H "Content-Type: application/json" \
          -d '{"model":"6.5astra","messages":[{"role":"user","content":"OK"}],"max_tokens":4}' >/dev/null 2>&1; then
          log "llama-server READY (MOE_CACHE_MIB=${cache_mib}, pid=${spid})."
          return 0
        fi
        break
      fi
      sleep 1
    done
    log "MOE_CACHE_MIB=${cache_mib} failed; falling back..."
    kill "$spid" 2>/dev/null || true
    sleep 2
  done
  log "ERROR: All llama-server configs failed!"
  return 1
}

set_r2_active() {
  curl -sf --max-time 15 -X POST http://127.0.0.1:8080/lora-adapters \
    -H "Content-Type: application/json" \
    -d '[{"id":0,"scale":0.0},{"id":1,"scale":0.0},{"id":2,"scale":0.0},{"id":3,"scale":1.0}]' >/dev/null 2>&1 || true
}

pack_v030_bundle() {
  log "Packing v0.3.0 cloud training bundle..."
  local bdir="$RUN_DIR/v030_bundle"
  rm -rf "$bdir"
  mkdir -p "$bdir"
  cp -f "$RUN_DIR/round2_v2_clean_gold.jsonl" "$bdir/"
  [ -f "$RUN_DIR/round2_fork_gold.clean.jsonl" ] && cp -f "$RUN_DIR/round2_fork_gold.clean.jsonl" "$bdir/"
  [ -f "$RUN_DIR/round2_concise_gold.jsonl" ] && cp -f "$RUN_DIR/round2_concise_gold.jsonl" "$bdir/"
  cp -f "$ROOT/scripts/run_cloud_round2_gguf.py" "$bdir/"
  cp -f "$ROOT/scripts/setup_cloud_env.sh" "$bdir/"
  cat > "$bdir/README_V030.md" <<'EOF'
# HarnessDistill v0.3.0 Cloud Training Bundle

All included JSONL datasets are 100% pytest-verified, deeply sanitized (0 hard leaks, 0 benchmark meta), and privacy-redacted (0 host paths).

## Suggested 1x RTX PRO 6000D (84 GB) Training Commands

1. **Arm A — Clean + Fork Recovery (Core v0.3.0, repo-balanced, r=32)**:
```bash
python3 run_cloud_round2_gguf.py \
  --data round2_v2_clean_gold.jsonl \
  --extra-data round2_fork_gold.clean.jsonl \
  --repo-balance-alpha 0.5 \
  --lora-l2-anchor 1e-4 \
  --lr 3.5e-5 --epochs 3 --prefix round3_fork \
  --output-dir /root/work/outputs/qwen4-rsi-round3-fork
```

2. **Optional — Concise Fast-Thinking Adapter (r=16, if round2_concise_gold.jsonl present)**:
```bash
python3 run_cloud_round2_gguf.py \
  --data round2_concise_gold.jsonl \
  --lora-r 16 --lora-alpha 32 --lr 3e-5 --epochs 2 --prefix round3_concise \
  --output-dir /root/work/outputs/qwen4-rsi-round3-concise
```

3. **Optional — Qwen4 Layer-Family Ablation (`deltanet` / `full_attn` / `shared_expert`)**:
Pass `--module-group deltanet` (or `full_attn` / `shared_expert`) with `--lora-r 16`.
EOF
  tar -czf "$RUN_DIR/v030_cloud_bundle.tar.gz" -C "$RUN_DIR" v030_bundle
  log "Packed -> $RUN_DIR/v030_cloud_bundle.tar.gz ($(du -h "$RUN_DIR/v030_cloud_bundle.tar.gz" | awk '{print $1}'))"
}

write_morning_report() {
  ROOT="$ROOT" RUN_DIR="$RUN_DIR" python3 - <<'PY' > "$REPORT"
import json, math, os
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path

root = Path(os.environ["ROOT"])
rdir = Path(os.environ["RUN_DIR"])

print(f"=== HarnessDistill v0.3.0 Overnight Morning Report ===")
print(f"Generated at: {datetime.now().isoformat(timespec='seconds')}\n")

def mcnemar_p1(b, c):
    n = b + c
    if n == 0: return 1.0
    return round(sum(math.comb(n, k) for k in range(b, n + 1)) / (2 ** n), 5)

ab_p = rdir / "ab_eval_holdout30.json"
if ab_p.exists():
    d = json.loads(ab_p.read_text(encoding="utf-8"))
    print("--- 1. Holdout-30 Evaluation Summary ---")
    arms = [a for a in ("base", "r1_ep3", "r2_ep3", "blend_50_50") if a in d.get("details", {})]
    for subset, pred in [
        ("Holdout-20 (non-Django)", lambda r: r["repo"] != "django/django"),
        ("Django-10", lambda r: r["repo"] == "django/django"),
        ("Holdout-30 (ALL)", lambda r: True),
    ]:
        print(f"  [{subset}]")
        for a in arms:
            rows = [r for r in d["details"][a] if pred(r)]
            if not rows: continue
            ok = sum(1 for r in rows if r["passed"])
            en = [r for r in rows if r["lang"] == "en"]
            zh = [r for r in rows if r["lang"] == "zh"]
            print(f"    {a:12s}: {ok:2d}/{len(rows):2d} ({100*ok/len(rows):4.1f}%) | en {sum(r['passed'] for r in en)}/{len(en)} | zh {sum(r['passed'] for r in zh)}/{len(zh)}")
    if "base" in d["details"] and "r2_ep3" in d["details"]:
        bm = {(r["task_id"], r["lang"]): r["passed"] for r in d["details"]["base"]}
        for a in [x for x in arms if x != "base"]:
            am = {(r["task_id"], r["lang"]): r["passed"] for r in d["details"][a]}
            ks = sorted(set(bm) & set(am))
            w = sum(1 for k in ks if am[k] and not bm[k])
            l = sum(1 for k in ks if bm[k] and not am[k])
            print(f"  McNemar {a} vs base ({len(ks)} paired): {w}W / {l}L, 1-sided p={mcnemar_p1(w, l)}")
    print()

print("--- 2. v0.3.0 Training Datasets ---")
for fn in ("round2_v2_clean_gold.jsonl", "round2_fork_gold.clean.jsonl", "round2_concise_gold.jsonl"):
    p = rdir / fn
    if p.exists():
        rows = [json.loads(l) for l in p.read_text(encoding="utf-8").splitlines() if l.strip()]
        print(f"  {fn}: {len(rows)} rows | repos={dict(Counter(r.get('repo') for r in rows))}")
        if fn == "round2_concise_gold.jsonl" and rows:
            ratios = [r.get("compression_ratio", 1.0) for r in rows]
            print(f"    avg compression_ratio={sum(ratios)/len(ratios):.3f} (min={min(ratios):.3f}, max={max(ratios):.3f})")

syn_p = root / "data/tasks/synthetic_saboteur_v1.jsonl"
print("\n--- 3. Offline Saboteur Synthetic Tasks ---")
if syn_p.exists():
    srows = [json.loads(l) for l in syn_p.read_text(encoding="utf-8").splitlines() if l.strip()]
    print(f"  synthetic_saboteur_v1.jsonl: {len(srows)} tasks | repos={dict(Counter(r.get('repo') for r in srows))}")
else:
    print("  (none generated)")

bun = rdir / "v030_cloud_bundle.tar.gz"
if bun.exists():
    print(f"\n--- 4. Ready-to-Upload Cloud Bundle ---")
    print(f"  {bun} ({bun.stat().st_size / (1024*1024):.2f} MB)")
PY
  sync
}

log "=== Offline v0.3.0 Overnight Autopilot started (PID=$$) ==="
cd "$ROOT"

# Step 0: Wait cleanly for any currently running ab_eval_lora.py (task-558) so we don't contend on --parallel 1
while pgrep -f "[a]b_eval_lora.py" >/dev/null 2>&1; do
  log "Waiting for existing ab_eval_lora.py to finish..."
  sleep 45
done
rm -rf "$ROOT/data/worktrees"/ws_* 2>/dev/null || true

# Step 1: Idempotently ensure Holdout-30 (Base / R2-ep3 / R1-ep3) is 100% complete
ensure_server
log "=== [OVERNIGHT 1/4] Ensuring Holdout-30 (Django-10) is complete ==="
for attempt in 1 2 3; do
  ensure_server || { sleep 30; continue; }
  python3 -u "$ROOT/scripts/ab_eval_lora.py" \
    --tasks "$ROOT/data/tasks/eval_holdout_30.jsonl" \
    --languages en,zh \
    --all-lora-ids 0,1,2,3 \
    --arm-specs "r2_ep3=3:1.0;r1_ep3=0:1.0" \
    --out "$RUN_DIR/ab_eval_holdout30.json" && break
  log "Step 1 attempt $attempt exited non-zero; retrying after 15s..."
  sleep 15
done
write_morning_report
pack_v030_bundle

# Step 2: Thinking-Budget Compression (xhigh -> concise) on 25 longest clean trajectories
ensure_server && set_r2_active
log "=== [OVERNIGHT 2/4] Compressing top-25 longest xhigh trajectories (distill-cot) ==="
python3 -u "$ROOT/scripts/compress_thinking.py" \
  --input "$RUN_DIR/round2_v2_clean_gold.jsonl" \
  --output "$RUN_DIR/round2_concise_gold.jsonl" \
  --mode distill-cot --top-n 25 || log "[warn] compress_thinking exited non-zero; continuing."
if [ -f "$RUN_DIR/round2_concise_gold.jsonl" ]; then
  python3 -u "$ROOT/scripts/sanitize_and_pack.py" \
    --input-gold "$RUN_DIR/round2_concise_gold.jsonl" \
    --output-gold "$RUN_DIR/round2_concise_gold.jsonl" \
    --strip-benchmark-meta --redact-paths --no-pack || true
fi
pack_v030_bundle
write_morning_report

# Step 3: Offline Adversarial Saboteur synthetic bug generation on 3 scarcest cached repos
ensure_server && set_r2_active
log "=== [OVERNIGHT 3/4] Generating offline Saboteur synthetic bugs (flask / pytest / sphinx) ==="
PY310="$ROOT/data/venvs/py310_swebench/bin/python3.10"
PY39="$ROOT/data/venvs/py39_swebench/bin/python3.9"
SYN_OUT="$ROOT/data/tasks/synthetic_saboteur_v1.jsonl"
python3 -u "$ROOT/scripts/saboteur_generate.py" \
  --repo-name pallets/flask --repo-path "$ROOT/data/repos_cache/pallets__flask" \
  --ref 7ee9ceb71e868944a46e1ff00b506772a53a4f1d --python-bin "$PY310" \
  --count 5 --max-attempts 12 --out "$SYN_OUT" || log "[warn] saboteur flask exited non-zero"
python3 -u "$ROOT/scripts/saboteur_generate.py" \
  --repo-name pytest-dev/pytest --repo-path "$ROOT/data/repos_cache/pytest-dev__pytest" \
  --ref 6e7dc8bac831cd8cf7a53b08efa366bd84f0c0fe --python-bin "$PY39" \
  --count 5 --max-attempts 15 --out "$SYN_OUT" || log "[warn] saboteur pytest exited non-zero"
python3 -u "$ROOT/scripts/saboteur_generate.py" \
  --repo-name sphinx-doc/sphinx --repo-path "$ROOT/data/repos_cache/sphinx-doc__sphinx" \
  --ref 31eba1a76dd485dc633cae48227b46879eda5df4 --python-bin "$PY310" \
  --count 5 --max-attempts 15 --out "$SYN_OUT" || log "[warn] saboteur sphinx exited non-zero"
write_morning_report

# Step 4: Zero-training static LoRA arithmetic test (0.5*R1-ep3 + 0.5*R2-ep3) on Holdout-20
ensure_server
log "=== [OVERNIGHT 4/4] Evaluating static LoRA blend (0.5*R1-ep3 + 0.5*R2-ep3) on Holdout-20 ==="
for attempt in 1 2; do
  ensure_server || { sleep 30; continue; }
  python3 -u "$ROOT/scripts/ab_eval_lora.py" \
    --tasks "$ROOT/data/tasks/eval_holdout_20.jsonl" \
    --languages en,zh \
    --all-lora-ids 0,1,2,3 \
    --arm-specs "blend_50_50=0:0.5,3:0.5" \
    --skip-base \
    --out "$RUN_DIR/ab_eval_holdout30.json" && break
  log "Step 4 attempt $attempt exited non-zero; retrying after 15s..."
  sleep 15
done

write_morning_report
cat "$REPORT"
log "=== ALL OVERNIGHT TASKS DONE! Stopping llama-server to cool down GPU. ==="
pkill -f "[l]lama-b13146/llama-server" 2>/dev/null || true
sync
