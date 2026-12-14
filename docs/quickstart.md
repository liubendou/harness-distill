# Quickstart Guide

HarnessDistill runs in two decoupled stages:
1. **Stage A (Local 8 GB Laptop / Desktop)**: Harvest multi-harness × multi-language upper bounds on real open-source repository bugs, reconstruct canonical shell-stripped trajectories, sanitize privileged leaks, and pack a ~3.3 MB cloud bundle.
2. **Stage B (Single Cloud GPU, ~40 min / ~$2)**: Train a 40K full-context GGUF-packed LoRA directly on the exact quantized base weights (`Unsloth gguf_packed=True`), export a compact `95.7 MB` `llama.cpp` `.gguf` LoRA adapter, download it locally, and run zero-restart hot-swap A/B evaluation.

---

## 1. Install & Verify (30 Seconds, Zero GPU Required)

```bash
git clone https://github.com/liubendou/harness-distill.git
cd harness-distill
pip install -e ".[dev]"

# Verify environment & installed harnesses (machine-readable JSON)
harness-distill doctor --json

# Verify offline hermetic sandboxes and distillation pipeline
python tests/test_offline_pipeline.py

# Print reproducible Round-1 benchmark report & McNemar p-values
harness-distill benchmarks --json
```

---

## 2. Stage A — Local Upper-Bound Harvesting & Distillation

Point `config.json` (or `OPENAI_BASE_URL` / `HARNESS_DISTILL_MODEL`) to your local OpenAI-compatible `llama-server` (`http://127.0.0.1:8080/v1`):

```bash
# Build a pre-flight verified multi-repo SWE-bench pool + strictly disjoint holdout split
python scripts/build_swebench_pool.py

# Run unattended Round-1 Cascade Funnel + Shell-Stripping Cross-Lingual Distillation
python scripts/run_round1_local.py --run-name round1_swebench

# Scrub any privileged-context leak phrases (asserts remaining_leaks_after_clean == 0)
python scripts/sanitize_and_pack.py --run-dir runs/round1_swebench
```

Output: `runs/round1_swebench/cloud_upload_bundle.tar.gz` (~3.3 MB).

---

## 3. Stage B — Cloud 40K GGUF-Packed LoRA Training (~$2 on 1x RTX PRO 6000D)

Upload `cloud_upload_bundle.tar.gz` to a single 80GB+ CUDA GPU (RTX PRO 6000D / H100 / H200 / H20) and run:

```bash
tar -xzf cloud_upload_bundle.tar.gz
python scripts/run_cloud_round1_gguf.py \
  --model-dir /path/to/Qwen4-35B-A3B-UD-IQ4_XS \
  --gguf-file Qwen4-35B-A3B-abliterated-UD-IQ4_XS-00001-of-00002.gguf \
  --data cloud_upload_bundle/round1_gold.jsonl \
  --output-dir ./outputs/qwen4-rsi-round1 \
  --max-seq-len 40960 \
  --lora-r 32 --lora-alpha 64 --lr 5e-5 --epochs 3
```

Every epoch automatically exports a verified `95.7 MB` `qwen4exp` `.gguf` adapter under `./outputs/qwen4-rsi-round1/gguf_loras/`.

---

## 4. Local Zero-Restart Hot-Swap A/B Evaluation

```bash
# Start local llama-server with LoRA pre-loaded at scale=0.0
MODEL_PATH=/path/to/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf \
LORA_PATH=/path/to/round1-epoch3.gguf \
  bash scripts/start_qwen4_ab_fast.sh

# Run paired naked direct_react evaluation (Base scale=0.0 vs LoRA scale=1.0)
python scripts/ab_eval_lora.py \
  --tasks data/tasks/eval_holdout_20.jsonl \
  --languages en,zh \
  --lora-ids 0 --all-lora-ids 0 \
  --arm-names epoch3 \
  --out benchmarks/results/my_ab_eval.json
```
