# Quickstart Guide

HarnessDistill runs in decoupled stages so you can choose either a **100% local 8 GB VRAM laptop path** or a **single-GPU cloud 40K path**:
1. **Stage A (Local 8 GB Laptop / Desktop)**: Harvest multi-harness × multi-language upper bounds on real open-source repository bugs, reconstruct canonical shell-stripped trajectories, sanitize privileged leaks, and pack a ~3.3 MB cloud bundle (or keep local for 8 GB training).
2. **Stage B — Option 1: Single Cloud GPU (~$1.90–$2.50 / round)** (`scripts/run_cloud_round1_gguf.py`, `scripts/run_cloud_round2_gguf.py`): Train 40K full-context GGUF-packed LoRA directly on exact quantized base weights (`Unsloth gguf_packed=True`, `20.6/84 GB VRAM` on RTX PRO 6000D) and export a `95.7 MB` `llama.cpp` `.gguf` LoRA adapter.
3. **Stage B — Option 2: 100% Local 8 GB 3-Tier Offload (`v0.3.0`, `scripts/run_local_v030.sh`)**: Offline LoRA training on an 8 GB RTX 5070 + 22 GiB RAM using `offload_layers=39`, `host_limit=11GB`, `O_DIRECT` NVMe reads, `tail_prune` 8K compaction, `repo_balance_alpha=0.5`, and per-epoch GGUF export.

---

## 1. Zero-GPU Install & Verify (30 Seconds)

Try instantly without installing locally:
- **[Open in GitHub Codespaces](https://codespaces.new/liubendou/harness-distill)**
- **[Open in Google Colab](https://colab.research.google.com/github/liubendou/harness-distill/blob/main/notebooks/harness_distill_quickstart.ipynb)**
- **[Live Interactive Explorer](https://liubendou.github.io/harness-distill/)**

Or install locally:

```bash
git clone https://github.com/liubendou/harness-distill.git
cd harness-distill
pip install -e ".[dev]"

# Zero-GPU onboarding summary, hardware guide & MCP config
harness-distill quickstart

# Offline environment check (skips probing local port 8080)
harness-distill doctor --offline --json

# Run hermetic offline unit test suite (pytest)
pytest -v

# Print reproducible Round-1, Round-2, Holdout-30 & blend_50_50 benchmarks
harness-distill benchmarks --json

# Compare 8 GB local 3-tier offload vs 24 GB / 80 GB cloud tiers
harness-distill vram-plan --vram-gb 8 --json

# List all stdio MCP tools
harness-distill mcp --list-tools
```

---

## 2. Stage A — Local Upper-Bound Harvesting & Distillation

Point `config.json` (or `OPENAI_BASE_URL` / `HARNESS_DISTILL_MODEL`) to your local OpenAI-compatible `llama-server` (`http://127.0.0.1:8080/v1`):

```bash
# Build a pre-flight verified multi-repo SWE-bench pool + strictly disjoint holdout split
python scripts/build_swebench_pool.py

# Run unattended Cascade Funnel + Shell-Stripping Cross-Lingual Distillation
# Add --v2-funnel for dynamic L2 ordering, L2.5 meta-protocols & L3 representation rotation
python scripts/run_round1_local.py --run-name round1_swebench --v2-funnel

# Scrub privileged-context leak phrases, benchmark meta & personal paths (asserts 0 leaks)
python scripts/sanitize_and_pack.py --run-dir runs/round1_swebench --strip-benchmark-meta --redact-paths
```

Output: `runs/round1_swebench/cloud_upload_bundle.tar.gz` (~3.3 MB).

---

## 3. Stage B (Option 1) — Cloud 40K GGUF-Packed LoRA (`R1: ¥13.75 / ~$1.90` · `R2: < ¥20 / ~$2.50`)

Upload `cloud_upload_bundle.tar.gz` to a single 80 GB+ CUDA GPU (RTX PRO 6000D / H100 / H200 / H20):

```bash
tar -xzf cloud_upload_bundle.tar.gz
python scripts/run_cloud_round2_gguf.py \
  --model-dir /path/to/Qwen4-35B-A3B-UD-IQ4_XS \
  --gguf-file Qwen4-35B-A3B-abliterated-UD-IQ4_XS-00001-of-00002.gguf \
  --data cloud_upload_bundle/round2_v2_clean_gold.jsonl \
  --output-dir ./outputs/qwen4-rsi-round2 \
  --max-seq-len 40960 \
  --lora-r 32 --lora-alpha 64 --lr 5e-5 --epochs 3 \
  --repo-balance-alpha 0.5
```

Every epoch automatically exports a verified `95.7 MB` `qwen4exp` `.gguf` adapter under `./outputs/qwen4-rsi-round2/gguf_loras/`.

---

## 4. Stage B (Option 2) — Local 8 GB 3-Tier Offload (`v0.3.0`, 100% Offline)

Train directly on an 8 GB VRAM laptop (`RTX 5070` + `22 GiB RAM` + NVMe SSD) with **no cloud rental**:

```bash
# Uses offload_layers=39, host_limit=11GB, tail_prune 8K compaction,
# r=16/alpha=32, lr=3.5e-5, epochs=2, repo_balance_alpha=0.5,
# flock .train.lock, and pgrep -x llama-server guard.
MODEL_DIR=/path/to/Qwen4-35B-A3B-abliterated-UD-IQ4_XS \
DATA_PRIMARY=./runs/round2_swebench/round3_clean_concise_133.jsonl \
DATA_EXTRA=./runs/round2_swebench/round2_fork_gold.clean.jsonl \
  bash scripts/run_local_v030.sh
```

Check `SHA256SUMS.txt` and per-epoch `.gguf` outputs inside `outputs/qwen4_rsi_round3_local/gguf_loras/`.

---

## 5. Local Zero-Restart Hot-Swap A/B Evaluation

```bash
# Start local llama-server with LoRA pre-loaded at scale=0.0
MODEL_PATH=/path/to/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf \
LORA_PATH=/path/to/round2-epoch3.gguf \
  bash scripts/start_qwen4_ab_fast.sh

# Run paired naked direct_react evaluation (Base scale=0.0 vs LoRA scale=1.0)
python scripts/ab_eval_lora.py \
  --tasks data/tasks/eval_holdout_20.jsonl \
  --languages en,zh \
  --all-lora-ids 0 \
  --arm-specs r2_ep3=0:1.0 \
  --out benchmarks/results/my_ab_eval.json
```

See [docs/qwen4_gguf_lora_export.md](./qwen4_gguf_lora_export.md) for the exact fused `attn_qkv_gate` tensor math.
