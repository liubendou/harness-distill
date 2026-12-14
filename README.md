<div align="center">
  <h1>HarnessDistill</h1>
  <p><strong>Convert multi-agent harness &amp; multi-language upper bounds into a 95.7 MB <code>llama.cpp</code> GGUF LoRA for under $2.</strong></p>

  <p>
    <a href="LICENSE"><img src="https://img.shields.io/badge/license-MIT-blue.svg" alt="License: MIT"></a>
    <a href=".github/workflows/ci.yml"><img src="https://img.shields.io/badge/tests-offline%20hermetic%20CI-brightgreen.svg" alt="CI"></a>
    <a href="docs/qwen4_gguf_lora_export.md"><img src="https://img.shields.io/badge/Qwen4%20GGUF%20LoRA-440%2F440%20tensors-purple.svg" alt="Qwen4 GGUF LoRA"></a>
    <a href="README.zh-CN.md">简体中文</a>
  </p>
</div>

**HarnessDistill** is an open-source Python recursive self-improvement (RSI) distillation pipeline that harvests verified bug-fixing solutions across 6 coding-agent harnesses (`direct_react`, `Claude Code`, `Codex`, `Pi`, `OpenCode`, `DeepSeek Harness`) and 4 languages (`en`, `zh`, `ja`, `ru`), strips harness-specific scaffolding via cross-lingual trajectory reconstruction, and trains a compact `llama.cpp` GGUF LoRA adapter on a single GPU. On 40 real SWE-bench Verified bugs running locally on an 8 GB RTX 5070 laptop (`Qwen4-35B-A3B`), the harvest funnel lifted solve rate from **47.5% to 97.5%**; after **37.5 minutes (¥13.75 / ~$1.90)** of 40K GGUF-packed LoRA training on 1× RTX PRO 6000D, naked held-out pass rate across **20 strictly disjoint SWE-bench bugs (40 paired `en+zh` trials)** rose from **27.5% to 40.0% (+12.5 pp, 1.45×)**, and Chinese naked pass rate doubled from **20.0% to 40.0% (2.00×, 0 regressions)**—completely closing the 15 pp English–Chinese gap with zero external harness at inference time.

![HarnessDistill Before vs After Demo](./assets/before_after_demo.gif)

### Before vs After (20 Strictly Disjoint Held-Out Bugs · 40 Paired Trials)

| Without HarnessDistill (Before · `Base`, `scale=0.0`) | With HarnessDistill (After · `Round-1 Epoch 3`, `scale=1.0`) |
| :--- | :--- |
| **27.5%** bilingual held-out pass rate (`11 / 40`) | **40.0%** bilingual held-out pass rate (`16 / 40`, **+12.5 pp / 1.45×**) |
| **20.0%** Chinese (`zh`) naked pass rate (`4 / 20`) | **40.0%** Chinese (`zh`) naked pass rate (`8 / 20`, **2.00× · 0 regressions**, `p=0.0625`) |
| **35.0%** English (`en`) naked pass rate (`7 / 20`) | **40.0%** English (`en`) naked pass rate (`8 / 20`, **+5.0 pp**, parity with ZH) |
| **40.0%** unique held-out bugs solved (`8 / 20`) | **50.0%** unique held-out bugs solved (`10 / 20`, **+10.0 pp**) |
| `pytest-dev` held-out trials: **25.0%** (`2 / 8`) | `pytest-dev` held-out trials: **75.0%** (`6 / 8`, **3.00×**) |
| Requires heavy external agent scaffolds every run | **95.7 MB** hot-swappable `llama.cpp` GGUF LoRA (**¥13.75 / ~$1.90** cloud spend) |

> **Split Transparency & Statistical Test** ([`benchmarks/reproduce_report.py`](./benchmarks/reproduce_report.py)):
> - **Initial 7-bug split** (`14` trials): `21.4% → 50.0%` (`zh: 14.3% → 57.1%`, `en: 28.6% → 42.9%`, `5` wins / `1` regression).
> - **Independent 13-bug replication** (`26` trials): `30.8% → 34.6%` (`zh: 23.1% → 30.8%`, `en: 38.5% → 38.5%`, `2` wins / `1` regression; flipped `pytest-7205` from `0/2 → 2/2`).
> - **Combined 20-bug total** (`40` paired trials across 5 repos): `7` LoRA wins vs `2` Base regressions (exact 1-sided McNemar `p = 0.08984`; Chinese alone `4` wins vs `0` regressions, `p = 0.0625`). Per repo: `pytest-dev` `2/8 → 6/8`, `sympy` `9/22 → 10/22`, while sparsely-trained repos (`sphinx-doc` `0/6`, `pylint-dev` `0/2`, `psf/requests` `0/2`) remained `0%` on both Base and LoRA.

---

### Zero-Friction Install: Let Your AI Set It Up

Paste this into **Claude Code, Codex, Cursor, Pi, or Antigravity**:

> Clone and install `https://github.com/liubendou/harness-distill` with `pip install -e ".[dev]"`, run `harness-distill doctor --json`, `harness-distill benchmarks`, and `python tests/test_offline_pipeline.py` to verify everything works.

Or install manually in one line:

```bash
# Option A: Install as an Agent Skill (Claude Code / Cursor / Codex / Antigravity)
npx skills add liubendou/harness-distill

# Option B: Editable Python CLI + stdio MCP Server (`harness-distill mcp`)
git clone https://github.com/liubendou/harness-distill.git && cd harness-distill && pip install -e ".[dev]"
```

<details>
<summary>MCP Server configuration (Claude Code / Cursor / Antigravity / Glama / Smithery)</summary>

```json
{
  "mcpServers": {
    "harness-distill": {
      "command": "harness-distill",
      "args": ["mcp"]
    }
  }
}
```
Exposes `hd_doctor`, `hd_benchmarks`, and `hd_export_qwen4_gguf` over standard JSON-RPC stdio.
</details>

---

### Why HarnessDistill? (Comparison with Mainstream Self-Improvement Stacks)

> Reproducible benchmark & statistical test script: [`benchmarks/reproduce_report.py`](./benchmarks/reproduce_report.py).

| Dimension | **HarnessDistill** | `PrimeIntellect/prime-agent` | `Letta` / `Agent-Beacon` | `mini-swe-agent` |
| :--- | :---: | :---: | :---: | :---: |
| **Updates Model Weights?** | **Yes (95.7 MB GGUF LoRA)** | Yes (RL / RLM training) | No (external memory/prompts) | No (eval/agent harness only) |
| **Multi-Harness Upper-Bound Mining** | **6 harnesses (`Claude Code`, `Codex`, `Pi`, `OpenCode`, `DSH`, `ReAct`)** | Single RL loop | Cross-harness memory sync | Single bash loop |
| **Cross-Lingual Rotation & Transfer** | **4-language harvest (`EN/ZH/JA/RU`) → trilingual distillation** | English-focused | No | No |
| **Minimum Hardware & Cloud Cost** | **8 GB laptop + ~$2 single-GPU LoRA** | Multi-GPU RL cluster | API / CPU server | API / local GPU |
| **Direct `Qwen4` (`qwen4exp`) GGUF LoRA Export** | **Built-in (exact fused `attn_qkv_gate`, 440/440 tensors)** | Not included | N/A | N/A |
| **Hermetic Anti-Reward-Hacking Sandbox** | **Single-commit `git archive` (0 future commits)** | Containerized | N/A | Docker |
| **License & Non-Interactive `--json` CLI** | **MIT · `--json` / `--yes`** | Open source | Apache-2.0 / MIT | MIT |

**Honest Selection Guide**:
- Choose **Letta / Agent-Beacon** if you use closed-weight frontier APIs and want persistent cross-session memory without touching model weights.
- Choose **PrimeIntellect / prime-agent** if you have multi-GPU RL compute and want continuous online reinforcement learning at scale.
- Choose **mini-swe-agent** if you only need a minimal 100-line evaluation harness.
- Choose **HarnessDistill** if you run open-weights local models (like `Qwen4-35B-A3B`) and want to permanently distill multi-harness + cross-lingual upper-bound capability into a compact `llama.cpp` GGUF LoRA for a few dollars.

---

### How the 3-Stage Pipeline Works

1. **Stage 1 · Hermetic Cascade Funnel (`rsi_lab/funnel.py`, 100% Local)**:
   - **L1 Baseline**: Runs canonical `direct_react` in English (`19/40 = 47.5%`).
   - **L2 Multi-Harness Race**: Failed bugs escalate to `Claude Code`, `Pi`, `Codex`, `OpenCode`, and `DeepSeek Harness` (`+14 bugs → 33/40 = 82.5%`).
   - **L3 Multi-Language Rotation**: Remaining failures rotate across `zh`, `ja`, and `ru` (`+6 bugs: +2 zh, +2 ja, +2 ru → 39/40 = 97.5%`).
   - **Anti-Cheating Guarantee**: Every sandbox is created via `git archive <base_commit> | tar -x` + fresh single-commit `git init`, physically preventing agents from inspecting future fix commits via `git log --all`.
2. **Stage 2 · Shell-Stripping Cross-Lingual Distillation (`rsi_lab/distiller.py` + `scripts/sanitize_and_pack.py`)**:
   - Extracts a harness-agnostic **Skill Card** from each L2/L3 breakthrough, then asks the model itself to re-solve the bug from scratch inside the clean `direct_react` format across `en`, `zh`, and `ja`, re-verifying every reconstructed trajectory against official unit tests.
   - Scrubs privileged-context leakage phrases (`remaining_leaks_after_clean = 0`; 200 hint sentences removed in Round 1) and mixes 20% L1 anchor trajectories to prevent catastrophic forgetting.
3. **Stage 3 · Full-Context 40K GGUF-Packed LoRA + Exact `qwen4exp` GGUF Export (`scripts/run_cloud_round1_gguf.py`)**:
   - Loads the exact quantized base GGUF (`Unsloth gguf_packed=True`, only **20.6 GB VRAM** out of 84 GB on RTX PRO 6000D).
   - Trains **40K full-context trajectories** (covering 97.3% of samples untruncated) using Qwen4's native `{%- generation -%}` mask (`return_assistant_tokens_mask=True`, masking 62.7% system/user/tool outputs to `-100`).
   - Freezes the 20B Engram table, vision tower, and 256-expert MoE router; attaches LoRA (`r=32`, 38.34M params = 0.19%) only to Attention / Gated DeltaNet + Shared Expert.
   - Exports exact `llama.cpp`-compatible `qwen4exp` GGUF LoRAs with mathematically exact block-diagonal `attn_qkv_gate` fusion ([technical spec](./docs/qwen4_gguf_lora_export.md)).

---

### 30-Second Minimal Example

```bash
# 1. Verify environment, harnesses, and offline hermetic sandbox tests (no GPU needed)
harness-distill doctor --json
python tests/test_offline_pipeline.py

# 2. Reproduce Round-1 funnel and held-out A/B statistics (with McNemar p-value)
harness-distill benchmarks

# 3. Standalone: convert any Qwen4 (qwen4exp) PEFT checkpoint to llama.cpp GGUF LoRA
harness-distill export-gguf \
  --adapter-dir ./outputs/qwen4-rsi-round1/checkpoint-30 \
  --output-dir ./outputs/gguf_loras --json
```

---

### Known Limitations & Round-2 Roadmap

- **Single-task regressions under pure SFT**: Across all 40 paired held-out trials, Epoch 3 achieved **7 trial wins** (`pytest-7205 en/zh`, `pytest-7432 zh`, `pytest-7490 zh`, `sympy-23413 en`, `sympy-24213 en/zh`) with **2 English regressions** (`sympy-20916 en`, `sympy-23262 en`) and **0 Chinese regressions**. Round 2 (`scripts/train_cloud_opsd.py`) introduces shared-base **On-Policy Self-Distillation (OPSD + COPSD)** with KL anchoring to suppress regressions.
- **Repository coverage tracks training support**: Held-out gains concentrated in well-represented repos (`pytest-dev`: `2/8 → 6/8`, 24/75 training trajectories; `sympy`: `9/22 → 10/22`, 24/75 trajectories), whereas sparsely represented repos (`sphinx-doc`: `0/6`, only 6/75 training trajectories) stayed flat. Round 2 will expand balanced multi-repo harvesting.
- **Cosine annealing sensitivity**: Epoch 2 (mid-schedule, high LR) underperformed Base (`14.3%` on initial 7-bug split), whereas fully annealed Epoch 3 (`lr → 1.7e-7`) delivered the cross-lingual leap. Always evaluate all saved epoch checkpoints via zero-restart `ab_eval_lora.py`.

---

### FAQ

#### 1. How is HarnessDistill different from pure self-play or memory-based self-improvement (like Letta)?
Pure self-play often collapses when a model repeats its own blind spots, while memory-based agents (like Letta or Agent-Beacon) keep gains in external prompts that vanish without the runtime. HarnessDistill exploits genuine **capability asymmetry** across different harnesses (`Claude Code`, `Codex`, `Pi`, `OpenCode`) and languages (`en/zh/ja/ru`), then permanently compresses those verified wins into `95.7 MB` of LoRA weights.

#### 2. Does HarnessDistill work with Claude Code, Codex, Pi, OpenCode, and `llama.cpp`?
Yes. All 6 harnesses are configured out of the box in `config.json` with isolated non-destructive config overlays under `runtime_configs/`, and exported `.gguf` LoRA adapters hot-swap directly into `llama-server` via `--lora` and `POST /lora-adapters`.

#### 3. Can I use only the `Qwen4` (`qwen4exp`) GGUF LoRA exporter without the full RSI pipeline?
Yes. Run `harness-distill export-gguf --adapter-dir <peft_dir> --output-dir <out> --json` — see [docs/qwen4_gguf_lora_export.md](./docs/qwen4_gguf_lora_export.md) for the exact fused `attn_qkv_gate` tensor math.

---

## License

Released under the [MIT License](./LICENSE).
