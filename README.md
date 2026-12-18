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

**HarnessDistill** is an open-source Python recursive self-improvement (RSI) distillation pipeline that harvests verified bug-fixing solutions across 6 coding-agent harnesses (`direct_react`, `Claude Code`, `Codex`, `Pi`, `OpenCode`, `DeepSeek Harness`), dynamic `L2.5` meta-protocols, and multi-language / representation rotations, strips harness-specific scaffolding via cross-lingual & counterfactual fork reconstruction, and trains compact `llama.cpp` GGUF LoRA adapters on a single GPU. Starting from `Qwen4-35B-A3B` (`UD-IQ4_XS`) on an 8 GB RTX 5070 laptop plus single-GPU cloud runs (**¥13.75** in Round 1, **under ¥20 / ~USD 2.50** in Round 2), **two true RSI rounds** lifted naked held-out pass rate across **20 strictly disjoint SWE-bench Verified bugs (40 paired `en+zh` trials)** monotonically from **27.5% → 40.0% → 42.5% (`+15.0 pp / 1.55×`)**, pushed Chinese naked pass rate from **20.0% → 40.0% → 45.0% (`2.25×`, `5W/0L`, 0 regressions, exact 1-sided McNemar `p = 0.03125` — surpassing English `9/20 vs 8/20`)**, and expanded distinct repos solved from **2/5 → 4/5** with zero external harness at inference time.

- **HuggingFace Models**: [Round-2 GGUF LoRA (`v0.2.0`, recommended)](https://huggingface.co/liubendou/Qwen4-35B-A3B-HarnessDistill-Round2) · [Round-1 GGUF LoRA](https://huggingface.co/liubendou/Qwen4-35B-A3B-HarnessDistill-Round1)
- **HuggingFace Datasets**: [Round-2 Clean (133 trajectories, 0 leaks / 0 host paths)](https://huggingface.co/datasets/liubendou/harness-distill-round2-swebench) · [Round-1 (75 trajectories)](https://huggingface.co/datasets/liubendou/harness-distill-round1-swebench)

![HarnessDistill Before vs After Demo](./assets/before_after_demo.gif)

### Before vs After (20 Strictly Disjoint Held-Out Bugs · 40 Paired Trials)

| Metric | Base (`scale=0.0`) | Round-1 Epoch 3 (`v0.1.0`) | **Round-2 Epoch 3 (`v0.2.0`)** |
| :--- | :---: | :---: | :---: |
| **Bilingual pass rate (`en+zh`)** | 11 / 40 (`27.5%`) | 16 / 40 (`40.0%`) | **17 / 40 (`42.5%`, +15.0 pp / 1.55×)** |
| **Chinese (`zh`) pass rate** | 4 / 20 (`20.0%`) | 8 / 20 (`40.0%`) | **9 / 20 (`45.0%`, 2.25× · 5W/0L, `p=0.03125`)** |
| **English (`en`) pass rate** | 7 / 20 (`35.0%`) | 8 / 20 (`40.0%`) | **8 / 20 (`40.0%`, +5.0 pp)** |
| **Unique held-out bugs solved** | 8 / 20 (`40.0%`) | 10 / 20 (`50.0%`) | **10 / 20 (`50.0%`, +10.0 pp)** |
| **Distinct repos solved** | 2 / 5 | 2 / 5 | **4 / 5** (`requests` & `sphinx` unlocked!) |
| **`pytest-dev` held-out trials** | 2 / 8 (`25.0%`) | 6 / 8 (`75.0%`) | **7 / 8 (`87.5%`, 3.50×)** |
| **Inference overhead & cloud cost** | Heavy external scaffolds | 95.7 MB LoRA (`¥13.75`) | **95.7 MB LoRA (under `¥20` / ~USD 2.50)** |

> **Split Transparency & Statistical Test** ([`benchmarks/reproduce_report.py`](./benchmarks/reproduce_report.py)):
> - **Round-1 (`75` trajectories, 25 bugs)**: `11/40 → 16/40` (`7W/2L` vs Base, exact 1-sided McNemar `p = 0.08984`; initial 7-bug `3/14 → 7/14`, replication 13-bug `8/26 → 9/26`).
> - **Round-2 (`133` trajectories, 45 bugs, `R1-ep3` harvested +58 trajectories & re-trained `ReST^EM` from base)**: `11/40 → 17/40` (`9W/3L` vs Base, exact 1-sided `p = 0.073`; `4W/3L` vs R1; Chinese alone **`5W/0L`, `p = 0.03125`**). Initial 7-bug split: `3/14 (21.4%) → 7/14 (50.0%) → 9/14 (64.3%)` (`7W/1L`, `p = 0.03516`); replication 13-bug split: `8/26 → 9/26 → 8/26` (one trial `sympy-19495 zh` hit `HTTP 400` context limit on turn 20). Round-2 was evaluated inside stricter opaque `ws_<hash>` sandboxes against the archived Round-1 Base/R1 rows.
> - **Per-repo progression on Holdout-20 (`Base → R1 → R2`)**: `pytest-dev` `2/8 → 6/8 → 7/8`, `psf/requests` `0/2 → 0/2 → 1/2` (0 new `requests` training data), `sphinx-doc` `0/6 → 0/6 → 1/6` (training expanded `6 → 24`), `pylint-dev` `0/2 → 0/2 → 0/2`, `sympy` `9/22 → 10/22 → 8/22` (all 3 English regressions vs Base occurred in `sympy`).
> - **Expanded Holdout-30 follow-up (`Holdout-20 + Django-10`, 60 paired trials)**:
>   - `Django-10` (20 fresh trials): Base `12/20 (60.0%)` | **`R1-ep3` `14/20 (70.0%, 9/10 bugs)`** | `R2-ep3` `11/20 (55.0%, 7/10 bugs; en 7/10, zh 4/10)`.
>   - `Holdout-30` combined (60 trials): Base `23/60 (38.3%, 3/6 repos)` | `R2-ep3` `28/60 (46.7%, 11W/6L vs Base, p=0.16615, 5/6 repos, en 15/30)` | **`R1-ep3` `30/60 (50.0%, 12W/5L vs Base, p=0.07173, 3/6 repos; zh 16/30, 7W/1L, p=0.03516 < 0.05)`**. `R1` and `R2` are complementary (`8W/6L`, `p=0.39526`), with a **Union Oracle of `36/60 (60.0%)`**.
>   - Static LoRA blend (`0.5*R1 + 0.5*R2`, Holdout-20, 40 trials): `15/40 (37.5%, 8W/4L vs Base, p=0.19385, 4/5 repos)` — slightly below peak single adapters on average, yet uniquely solved 3 extra trials (`requests-1142 en`, `sphinx-11445 zh`, `sympy-19495 zh`), raising the 3-LoRA Union Oracle on Holdout-20 from `20/40` to **`23/40 (57.5%)`**.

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

### What's New in `v0.2.0` & `v0.3.0` Roadmap

- **Shipped in `v0.2.0` (Double-Helix & Liquid LoRA Toolkit)**:
  - **Counterfactual Fork Recovery** (`scripts/build_fork_dataset.py`): splices real `L1` failed prefixes (`train_mask=0`) with verified recovery pivots (`train_mask=1`) to train repo-agnostic error recovery.
  - **Thinking-Budget Compression** (`scripts/compress_thinking.py`): compresses verbose `xhigh` CoT (`distill-cot` & `rewrite-verify`).
  - **Dynamic Funnel (`--v2-funnel`)**: win-rate dynamic `L2` ordering, `L2.5` meta-protocols (`repro_first`, `three_hypotheses`, `meta_custom`), and `L3` representation rotation (`invariant`, `pseudocode`, `socratic`).
  - **Offline Adversarial Bug-Planter** (`scripts/saboteur_generate.py`): generates hermetic, spoiler-free `PASS→FAIL` verified synthetic bugs from any local git repository.
  - **Deep Sanitizer & Redaction** (`scripts/sanitize_and_pack.py`): dot-safe sentence splitting, implicit leak stripping, `--strip-benchmark-meta`, and `--redact-paths`.
  - **Modular Trainer & Multi-LoRA Evaluator**: `--module-group` Qwen4 ablation (`deltanet`/`full_attn`/`shared_expert`), `--repo-balance-alpha`, separate `ce_loss`/`l2_loss` logging, `--arm-specs` blended LoRA recipes, and `--probe-swap-latency`.
- **Measured `llama-b13146` Swap Latency** (RTX 5070 8 GB, 5,115-token prefix): `POST /lora-adapters` RPC takes `0.81 ms`, followed by full KV-cache re-prefill (`8.59 s` vs `0.31 s` cached). Static blended LoRAs add `0 ms` overhead; mid-conversation swaps are best triggered selectively (e.g., on repeated test failures).
- **Known Limitations & `v0.3.0` Plan**:
  - **Single-repo regressions under pure SFT (`sympy`)**: All 3 English regressions vs Base in Round 2 (`sympy-19495 en`, `sympy-20916 en`, `sympy-23262 en`) were in `sympy` (`10/22 → 8/22`). `v0.3.0` will train on the deep-cleaned snapshot + counterfactual fork recoveries + static `R1+R2` LoRA blending and optional KL-anchored OPSD.
  - **Post-hoc public dataset audit**: Round-2 weights trained on the pre-deep-scrub 133-trajectory snapshot; the public HuggingFace dataset (`round2_v2_clean_gold.jsonl`) has an additional 502 implicit leak sentences, 837 benchmark meta sentences, and all host paths scrubbed (`0` remaining).
  - **Django-10 & Holdout-30 follow-up (completed)**: Archived in [`benchmarks/results/round2_holdout_ab_30bug.json`](./benchmarks/results/round2_holdout_ab_30bug.json). On the 10-bug Django suite (`20` fresh trials), `R1-ep3` leads at `14/20 (70.0%)` vs Base `12/20 (60.0%)` and `R2-ep3` `11/20 (55.0%)`; across all 30 bugs (`60` trials), `R1-ep3` (`30/60`, strongest on `django`/`sympy`/`zh`) and `R2-ep3` (`28/60`, strongest on `en` and `5/6` repo breadth) both beat Base (`23/60`) with a complementary `36/60` union oracle. This confirms `v0.3.0` should train on the deep-cleaned dataset + counterfactual fork recoveries (`31/34` verified) + repo balancing (`--repo-balance-alpha 0.5`).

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
