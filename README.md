<div align="center">
  <h1>HarnessDistill</h1>
  <p><strong>Convert multi-agent harness &amp; multi-language upper bounds into a 95.7 MB <code>llama.cpp</code> GGUF LoRA — for under $2.50 on cloud or offline on an 8 GB laptop.</strong></p>

  <p>
    <a href="https://liubendou.github.io/harness-distill/"><img src="https://img.shields.io/badge/Interactive%20Explorer-GitHub%20Pages-0ea5e9.svg" alt="Live Interactive Explorer"></a>
    <a href=".github/workflows/ci.yml"><img src="https://img.shields.io/badge/tests-offline%20hermetic%20CI-brightgreen.svg" alt="CI"></a>
    <a href="docs/qwen4_gguf_lora_export.md"><img src="https://img.shields.io/badge/Qwen4%20GGUF%20LoRA-440%2F440%20tensors-purple.svg" alt="Qwen4 GGUF LoRA"></a>
    <a href="LICENSE"><img src="https://img.shields.io/badge/license-MIT-blue.svg" alt="License: MIT"></a>
  </p>
  <p>
    <a href="https://codespaces.new/liubendou/harness-distill">Open in Codespaces</a> ·
    <a href="https://colab.research.google.com/github/liubendou/harness-distill/blob/main/notebooks/harness_distill_quickstart.ipynb">Open in Colab</a> ·
    <a href="#zero-friction-install-let-your-ai-set-it-up">MCP (6 stdio tools)</a> ·
    <a href="README.zh-CN.md">简体中文</a>
  </p>
</div>

**HarnessDistill** (`v0.3.0`) is an open-source Python recursive self-improvement (RSI) distillation pipeline that harvests verified bug-fixing solutions across 6 coding-agent harnesses (`direct_react`, `Claude Code`, `Codex`, `Pi`, `OpenCode`, `DeepSeek Harness`), dynamic `L2.5` meta-protocols, and multi-language / representation rotations (`en/zh/ja/ru`), strips harness scaffolding via cross-lingual & counterfactual fork reconstruction, and trains compact `llama.cpp` GGUF LoRA adapters on a single cloud GPU (**Round 1: `¥13.75 / ~$1.90`**, **Round 2: `< ¥20 / ~$2.50`**) — or **100% offline on an 8 GB VRAM laptop** via 3-tier offload and `tail_prune` 8K compaction (`scripts/run_local_v030.sh`). Starting from `Qwen4-35B-A3B` (`UD-IQ4_XS`), **two true RSI rounds** lifted naked held-out pass rate on **20 strictly disjoint SWE-bench Verified bugs (40 paired `en+zh` trials)** monotonically from **27.5% → 40.0% → 42.5% (`+15.0 pp / 1.55×`, 1s `p=0.073`)**, pushed Chinese naked pass rate from **20.0% → 40.0% → 45.0% (`2.25×`, `5W/0L`, 0 regressions, exact 1-sided McNemar `p = 0.03125 < 0.05`)**, and doubled distinct repos solved from **2/5 → 4/5** with zero external harness at inference time.

- **Live Interactive Explorer**: [liubendou.github.io/harness-distill](https://liubendou.github.io/harness-distill/) — Holdout-20/30 charts, task × arm matrix, Cost/VRAM Simulator, 8-stage pipeline walkthrough
- **HuggingFace Models**: [Round-2 GGUF LoRA (`v0.2.0`, recommended)](https://huggingface.co/liubendou/Qwen4-35B-A3B-HarnessDistill-Round2) · [Round-1 GGUF LoRA](https://huggingface.co/liubendou/Qwen4-35B-A3B-HarnessDistill-Round1)
- **HuggingFace Datasets**: [Round-2 Clean (133 trajectories, 0 leaks / 0 host paths)](https://huggingface.co/datasets/liubendou/harness-distill-round2-swebench) · [Round-1 (75 trajectories)](https://huggingface.co/datasets/liubendou/harness-distill-round1-swebench)

![HarnessDistill Before / After Demo](./assets/before_after_demo.gif)

### Before / After (Without vs With HarnessDistill · 20 Disjoint Held-Out Bugs)

| Metric | **Before** — Base (`scale=0.0`) | **After** — Round-1 Ep3 (`v0.1.0`) | **After** — Round-2 Ep3 (`v0.2.0`) |
| :--- | :---: | :---: | :---: |
| **Bilingual pass rate (`en+zh`, 40 trials)** | `11 / 40` (`27.5%`) | `16 / 40` (`40.0%`, `1s p=0.08984`) | **`17 / 40` (`42.5%`, +15.0 pp / 1.55×, `1s p=0.073`)** |
| **Chinese (`zh`, 20 trials)** | `4 / 20` (`20.0%`) | `8 / 20` (`40.0%`, `4W/0L`, `1s p=0.06250`) | **`9 / 20` (`45.0%`, 2.25× · `5W/0L`, `1s p=0.03125` < 0.05)** |
| **English (`en`, 20 trials)** | `7 / 20` (`35.0%`) | `8 / 20` (`40.0%`, `3W/2L`, `1s p=0.50000`) | **`8 / 20` (`40.0%`, +5.0 pp)** |
| **Unique held-out bugs solved** | `8 / 20` (`40.0%`) | `10 / 20` (`50.0%`) | **`10 / 20` (`50.0%`)** |
| **Distinct repos solved** | `2 / 5` | `2 / 5` | **`4 / 5`** (`requests` & `sphinx` unlocked!) |
| **`pytest-dev` held-out trials** | `2 / 8` (`25.0%`) | `6 / 8` (`75.0%`) | **`7 / 8` (`87.5%`, 3.50×)** |
| **Inference overhead & cloud cost** | Heavy external scaffolds | 95.7 MB LoRA (`¥13.75 / ~$1.90`) | **95.7 MB LoRA (`< ¥20 / ~$2.50`)** |

> **Expanded Holdout-30 & Statistical Transparency** ([`benchmarks/README.md`](./benchmarks/README.md) · [`benchmarks/reproduce_report.py`](./benchmarks/reproduce_report.py)):
> - **`Django-10` (20 fresh `en+zh` trials)**: Base `12/20 (60.0%)` | **`R1-ep3` `14/20 (70.0%, 9/10 bugs)`** | `R2-ep3` `11/20 (55.0%, 7/10 bugs; en 7/10, zh 4/10)`.
> - **`Holdout-30` combined (60 paired trials)**: Base `23/60 (38.3%, 3/6 repos)` | **`R1-ep3` `30/60 (50.0%, 12W/5L, 1s p=0.07173, 3/6 repos; zh 16/30, 7W/1L, 1s p=0.03516 < 0.05)`** | `R2-ep3` `28/60 (46.7%, 11W/6L, 1s p=0.16615, 5/6 repos, en 15/30)`. `R1` and `R2` are complementary (`8W/6L`, `1s p=0.39526`), with a **Union Oracle of `36/60 (60.0%)`**.
> - **Static `blend_50_50` (`0.5*R1 + 0.5*R2`, Holdout-20 only, 40 trials)**: `15/40 (37.5%, 8W/4L vs Base, 1s p=0.19385, 4/5 repos)` — uniquely solved 3 extra trials (`requests-1142 en`, `sphinx-11445 zh`, `sympy-19495 zh`), raising the 3-LoRA Holdout-20 Union Oracle from `20/40` to **`23/40 (57.5%)`**.
> - **Honest caveats**: Overall `N=40–60` totals are positive trends (`1s p = 0.07–0.17`) below `α = 0.05`; statistical significance (`p < 0.05`) is reached on the **Chinese (`zh`) subsets** (`R2 Holdout-20 zh p=0.03125`, `R1 Holdout-30 zh p=0.03516`). As documented in `round2_holdout_ab_30bug.json`, Holdout-20 `base`/`r1_ep3` rows are seeded from Round-1 archives. Protected test-path edits were actively blocked on `django-15695` (4/6 runs) and `sphinx-11510` (1 run).

---

### Zero-Friction Install: Let Your AI Set It Up

Paste this into **Claude Code, Codex, Cursor, Pi, or Antigravity**:

> Clone and install `https://github.com/liubendou/harness-distill` with `pip install -e ".[dev]"`, run `harness-distill quickstart`, `harness-distill doctor --offline --json`, `harness-distill benchmarks`, and `pytest -v` to verify everything works offline.

Or install manually in one line:

```bash
# Option A: Install as an Agent Skill (Claude Code / Cursor / Codex / Antigravity)
npx skills add liubendou/harness-distill

# Option B: Editable Python CLI + zero-dep stdio MCP Server (`harness-distill mcp`)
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
Exposes **6 zero-dep JSON-RPC 2.0 stdio tools** (inspect live with `harness-distill mcp --list-tools`): `hd_doctor`, `hd_benchmarks`, `hd_export_qwen4_gguf`, `hd_quickstart`, `hd_vram_plan`, and `hd_task_matrix`.
</details>

---

### Why HarnessDistill? (Comparison with Mainstream Self-Improvement Stacks)

> Reproducible benchmark & statistical test script: [`benchmarks/reproduce_report.py`](./benchmarks/reproduce_report.py).

| Dimension | **HarnessDistill** | `PrimeIntellect/prime-agent` | `Letta` / `Agent-Beacon` | `mini-swe-agent` |
| :--- | :---: | :---: | :---: | :---: |
| **Updates Model Weights?** | **Yes (95.7 MB GGUF LoRA)** | Yes (RL / RLM training) | No (external memory/prompts) | No (eval/agent harness only) |
| **Multi-Harness Upper-Bound Mining** | **6 harnesses (`Claude Code`, `Codex`, `Pi`, `OpenCode`, `DSH`, `ReAct`)** | Single RL loop | Cross-harness memory sync | Single bash loop |
| **Cross-Lingual Rotation & Transfer** | **4-language harvest (`EN/ZH/JA/RU`) → trilingual distillation** | English-focused | No | No |
| **Minimum Hardware & Cloud Cost** | **8 GB laptop 3-tier offload or ~$1.90–$2.50 single-GPU cloud** | Multi-GPU RL cluster | API / CPU server | API / local GPU |
| **Direct `Qwen4` (`qwen4exp`) GGUF LoRA Export** | **Built-in (exact fused `attn_qkv_gate`, 440/440 tensors)** | Not included | N/A | N/A |
| **Hermetic Anti-Reward-Hacking Sandbox** | **Single-commit `git archive` (0 future commits)** | Containerized | N/A | Docker |
| **License & Non-Interactive `--json` CLI / MCP** | **MIT · `--json` / `--yes` · 6 MCP tools** | Open source | Apache-2.0 / MIT | MIT |

**Honest Selection Guide**:
- Choose **Letta / Agent-Beacon** if you use closed-weight frontier APIs and want persistent cross-session memory without touching model weights.
- Choose **PrimeIntellect / prime-agent** if you have multi-GPU RL compute and want continuous online reinforcement learning at scale.
- Choose **mini-swe-agent** if you only need a minimal 100-line evaluation harness.
- Choose **HarnessDistill** if you run open-weights local models (like `Qwen4-35B-A3B`) and want to permanently distill multi-harness + cross-lingual upper-bound capability into a compact `llama.cpp` GGUF LoRA for a few dollars — or offline on an 8 GB laptop.

---

### How the 3-Stage Pipeline Works

1. **Stage 1 · Hermetic Cascade Funnel (`rsi_lab/funnel.py`, 100% Local)**:
   - **L1 Baseline**: Runs canonical `direct_react` in English (R1: `19/40 = 47.5%`).
   - **L2 Multi-Harness Race**: Failed bugs escalate to `Claude Code`, `Pi`, `Codex`, `OpenCode`, and `DeepSeek Harness` (`+14 → 33/40 = 82.5%`). With `--v2-funnel`, adds `L2.5` meta-protocols (`repro_first`, `three_hypotheses`, `meta_custom`).
   - **L3 Multi-Language Rotation**: Remaining failures rotate across `zh`, `ja`, and `ru` (`+6 → 39/40 = 97.5%`) and representation rotations (`invariant`, `pseudocode`, `socratic`).
   - **Anti-Cheating Guarantee**: Every sandbox uses `git archive <base_commit> | tar -x` + fresh single-commit `git init` and protected test-path enforcement.
2. **Stage 2 · Shell-Stripping Cross-Lingual & Fork Distillation (`rsi_lab/distiller.py`, `scripts/build_fork_dataset.py`, `scripts/sanitize_and_pack.py`)**:
   - Extracts a harness-agnostic **Skill Card**, re-solves cleanly in `direct_react` (`en`, `zh`, `ja`), splices counterfactual fork recoveries (`L1` fail prefix `train_mask=0` → verified pivot `train_mask=1`), and scrubs implicit leaks, benchmark meta sentences, and host paths (`remaining_leaks_after_clean = 0`).
3. **Stage 3 · Cloud 40K *or* Local 8 GB 3-Tier Offload Training + Exact `qwen4exp` GGUF Export**:
   - **Cloud 40K path** (`scripts/run_cloud_round1_gguf.py`, `scripts/run_cloud_round2_gguf.py`): Unsloth `gguf_packed=True` (`20.6/84 GB VRAM` on RTX PRO 6000D), Qwen4 native `{%- generation -%}` assistant-only loss mask, 256-expert router & 20B Engram table frozen, `--repo-balance-alpha 0.5`.
   - **Local 8 GB laptop path (`v0.3.0`, `scripts/run_local_v030.sh`)**: 100% offline **3-tier offload** (`GPU / host RAM / O_DIRECT NVMe`, `offload_layers=39`, `host_limit=11GB`) + **`tail_prune` 8K compaction** + `lora_r=16`/`alpha=32` + per-epoch GGUF export with `flock` `.train.lock` & `pgrep -x llama-server` guard.
   - **Exact GGUF Export**: Block-diagonal `attn_qkv_gate` fusion (`440/440` F16 tensors, `95.7 MB` at `r=32`; [technical spec](./docs/qwen4_gguf_lora_export.md)). Measured `llama-b13146` hot-swap latency (RTX 5070 8 GB, 5,115-tok prefix): `0.81 ms` RPC + `8.59 s` KV re-prefill vs `0.31 s` cached.

---

### 30-Second Minimal Example

```bash
# 1. Zero-GPU onboarding, offline doctor & hermetic pytest suite
harness-distill quickstart
harness-distill doctor --offline --json
pytest -v

# 2. Reproduce Round-1, Round-2, Holdout-30 & blend_50_50 statistics
harness-distill benchmarks

# 3. Compare 8 GB local 3-tier offload vs 24 GB / 80 GB cloud tiers
harness-distill vram-plan --vram-gb 8 --json

# 4. Standalone: convert any Qwen4 (qwen4exp) PEFT checkpoint to llama.cpp GGUF LoRA
harness-distill export-gguf \
  --adapter-dir ./outputs/qwen4-rsi-round2/checkpoint-51 \
  --output-dir ./outputs/gguf_loras --json
```

---

### No H100? 3-Rung Participation Ladder

You don't need cloud GPUs to contribute — see [CONTRIBUTING.md](./CONTRIBUTING.md):

1. **Test the 95.7 MB GGUF LoRA locally (10–20 min)**: Run `v0.2.0` Round-2 against Base on your own repo with `llama-server` and submit wins *and* regressions via [`.github/ISSUE_TEMPLATE/community_eval.yml`](./.github/ISSUE_TEMPLATE/community_eval.yml).
2. **Contribute a lightweight recipe (`good first issue`)**: Add a Saboteur synthetic bug mutation (`scripts/saboteur_generate.py`), an `L2.5` meta-protocol, or an `L3` language/representation rotation via [`.github/ISSUE_TEMPLATE/new_recipe.yml`](./.github/ISSUE_TEMPLATE/new_recipe.yml).
3. **Extend harnesses & architectures**: Add adapters (Aider, Cline, Roo Code, Goose), new hybrid SSM/MoE GGUF exporters, or local 8 GB / cloud OPSD benchmark runs.

---

### What's New in `v0.3.0` (Full [CHANGELOG.md](./CHANGELOG.md))

- **8 GB Local 3-Tier Offload & `tail_prune` 8K Compaction**: `scripts/run_local_v030.sh` + `run_cloud_round2_gguf.py` per-epoch GGUF export for 100% offline laptop training.
- **Holdout-30, Django-10 & `blend_50_50` Benchmarks**: Archived in [`benchmarks/results/round2_holdout_ab_30bug.json`](./benchmarks/results/round2_holdout_ab_30bug.json) and visualized at [liubendou.github.io/harness-distill](https://liubendou.github.io/harness-distill/).
- **Zero-Install Onboarding & MCP Upgrade**: `quickstart`, `doctor --offline`, `vram-plan`, `mcp --list-tools`, 6 stdio MCP tools, Codespaces devcontainer, Colab notebook, and fixed `pytest -v` CI + `--json` flag order.
- **Previously Shipped in `v0.2.0`**: Counterfactual fork recovery (`build_fork_dataset.py`), thinking compression (`compress_thinking.py`), `--v2-funnel`, offline adversarial `saboteur_generate.py`, deep leak/path sanitizer (`sanitize_and_pack.py`), modular `--module-group` trainer, and `--arm-specs` blended LoRA eval.

---

### FAQ

#### 1. How is HarnessDistill different from pure self-play or memory-based self-improvement (like Letta)?
Pure self-play often collapses when a model repeats its own blind spots, while memory-based agents keep gains in external prompts that vanish without the runtime. HarnessDistill exploits **capability asymmetry** across 6 harnesses and 4 languages, then compresses verified wins into `95.7 MB` of LoRA weights.

#### 2. Can I train on an 8 GB VRAM laptop without renting a cloud GPU?
Yes (`v0.3.0`). Run `bash scripts/run_local_v030.sh` to train `Qwen4-35B-A3B` (`UD-IQ4_XS`) offline using 3-tier offload (`offload_layers=39`, `host_limit=11GB`, `O_DIRECT` NVMe) and `tail_prune` 8K compaction.

#### 3. Can I use only the `Qwen4` (`qwen4exp`) GGUF LoRA exporter without the full RSI pipeline?
Yes. Run `harness-distill export-gguf --adapter-dir <peft_dir> --output-dir <out> --json` — see [docs/qwen4_gguf_lora_export.md](./docs/qwen4_gguf_lora_export.md).

---

## Citation & License

See [CITATION.cff](./CITATION.cff) and [CODE_OF_CONDUCT.md](./CODE_OF_CONDUCT.md). Released under the [MIT License](./LICENSE).
