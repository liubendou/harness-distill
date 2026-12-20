# HarnessDistill `v0.3.0` Launch Kit

Ready-to-paste bilingual launch copy grounded 100% in verified `benchmarks/reproduce_report.py` outputs.
**Recommended launch cadence**: Tuesday or Wednesday morning (concentrate Show HN + r/LocalLLaMA + X + Linux.do/V2EX within 24 hours).

---

## 0. One-Time GitHub & HuggingFace Hygiene Commands

```bash
# Update repo homepage to live GitHub Pages Explorer, refresh About, and enable Discussions
gh repo edit liubendou/harness-distill \
  --homepage "https://liubendou.github.io/harness-distill/" \
  --description "Convert multi-agent harness & multi-language upper bounds into a 95.7 MB llama.cpp GGUF LoRA (< ¥20 / ~$2.50 cloud or 8 GB 3-tier offload)." \
  --enable-discussions

# Verify GitHub Topics (already strong, optional check)
gh repo edit liubendou/harness-distill \
  --add-topic "local-llm,lora-training,swebench,open-weights,unsloth"
```

- **Manual one-time UI step**: Upload `docs/social-preview.png` (`1280×640`) in **GitHub → Settings → General → Social preview**, and confirm **Settings → Pages → Source: GitHub Actions**.
- **HuggingFace Model Card link-back**: Add links to `https://liubendou.github.io/harness-distill/` and `https://github.com/liubendou/harness-distill` at the top of both HF model cards (`Round1` & `Round2`) and dataset cards.

---

## 1. Hacker News (`Show HN`)

**Title**:
> Show HN: HarnessDistill – Distill 6 coding-agent harnesses into a 95.7 MB Qwen4 GGUF LoRA

**Author Top Comment**:
> I built HarnessDistill to answer a narrow question: if a local model (`Qwen4-35B-A3B UD-IQ4_XS`) solves more SWE-bench Verified bugs when wrapped in heavy coding-agent harnesses (`Claude Code`, `Codex`, `Pi`, `OpenCode`, `DeepSeek Harness`) or non-English prompts (`zh`, `ja`, `ru`), can you strip those scaffolds away and compress the verified wins permanently into a tiny `llama.cpp` GGUF LoRA?
>
> **How it works**:
> 1. Hermetic `git archive` single-commit sandboxes (`git log --all` shows 1 commit, protected test edits fail immediately) harvest upper-bound wins across 6 harnesses and 4 languages.
> 2. Shell-stripping cross-lingual distillation + counterfactual fork recovery rewrites wins into clean `direct_react` trajectories and scrubs privileged hints/paths (`remaining_leaks_after_clean = 0`).
> 3. Exact `qwen4exp` GGUF LoRA export fuses `in_proj_qkv` + `in_proj_z` into `blk.L.attn_qkv_gate.weight` with 2× B-matrix scale compensation (`440/440` F16 tensors, `95.7 MB` at `r=32`).
>
> **Verified results (zero heavy scaffold at inference time)**:
> - Cost: Round-1 `¥13.75 (~$1.90)` and Round-2 `< ¥20 (~$2.50)` on 1× RTX PRO 6000D (`20.6/84 GB VRAM`). `v0.3.0` also adds a 100% offline 8 GB laptop 3-tier offload trainer (`tail_prune` 8K compaction).
> - Holdout-20 (40 paired `en+zh` trials): Base `11/40 (27.5%)` → R1 `16/40 (40.0%, 1s p=0.08984)` → R2 `17/40 (42.5%, 1s p=0.073)`. Distinct repos solved doubled `2/5 → 4/5`.
> - Chinese (`zh`) subset is where statistical significance landed (1-sided McNemar `α=0.05`): Holdout-20 R2 `zh` `4/20 → 9/20` (`5W/0L, p=0.03125`); expanded Holdout-30 R1 `zh` `10/30 → 16/30` (`7W/1L, p=0.03516`).
> - Expanded Holdout-30 (`+Django-10`, 60 trials): Base `23/60 (38.3%)`, R1 `30/60 (50.0%, 1s p=0.07173)`, R2 `28/60 (46.7%, 1s p=0.16615)` — complementary `36/60 (60.0%)` union oracle!
>
> **Honest caveats**: Overall `N=40–60` totals are positive trends below `p=0.05` (only `zh` crosses it). In Round-2 JSON, Holdout-20 Base/R1 rows are seeded from Round-1 archives. `blend_50_50` ran on Holdout-20 only (`15/40`, 3 unique wins → `23/40` 3-LoRA union oracle).
>
> Interactive Explorer (zero-CDN, all 30 tasks × 4 arms): https://liubendou.github.io/harness-distill/
> Repo: https://github.com/liubendou/harness-distill
> Happy to take questions about the `qwen4exp` block-diagonal fusion math, anti-cheating sandboxes, or the 8 GB 3-tier offload setup.

---

## 2. Reddit `r/LocalLLaMA`

**Title**:
> I distilled 6 coding-agent harnesses + 4 languages into a 95.7 MB Qwen4-35B-A3B GGUF LoRA (<$2.50 cloud, plus an 8 GB 3-tier offload script)

**Body**:
> Sharing an open-source pipeline (`MIT`) for folks running `Qwen4-35B-A3B` (`UD-IQ4_XS`) in `llama.cpp`: **HarnessDistill**.
>
> Instead of paying heavy prompt/scaffold overhead at inference time, it harvests verified bug fixes across 6 harnesses (`direct_react`, `Claude Code`, `Codex`, `Pi`, `OpenCode`, `DeepSeek Harness`) and 4 languages (`en/zh/ja/ru`), strips the scaffold away into clean `direct_react` trajectories, and exports a **95.7 MB `qwen4exp` GGUF LoRA** (`440/440` tensors, exact fused `attn_qkv_gate` block-diagonal math — fixes the standard `convert_lora_to_gguf.py` mismatch).
>
> **Numbers from `reproduce_report.py` (strictly disjoint SWE-bench Verified bugs, no external harness at test time)**:
> - **Holdout-20 (40 paired `en+zh` trials)**: Base `11/40 (27.5%)` → R1 `16/40 (40.0%)` → R2 `17/40 (42.5%)` (`+15.0 pp`, `1s p=0.073`; repos solved `2/5 → 4/5`).
> - **ZH naked pass rate**: `4/20 (20.0%)` → `8/20 (40.0%)` → **`9/20 (45.0%, 5W/0L, 1s p=0.03125)`**.
> - **Holdout-30 (`+Django-10`, 60 trials)**: Base `23/60` | R1 **`30/60`** (`zh` `16/30`, `7W/1L, p=0.03516`) | R2 `28/60` (`5/6` repos) | **Union Oracle `36/60 (60.0%)`**.
> - **Swap latency (`llama-b13146`, RTX 5070 8 GB, 5,115-tok prefix)**: `POST /lora-adapters` RPC is `0.81 ms`, full KV re-prefill is `8.59 s` vs `0.31 s` cached.
>
> **Cost & Hardware**:
> - Cloud 40K GGUF-packed LoRA: `¥13.75 (~$1.90)` in R1, `< ¥20 (~$2.50)` in R2 on 1× RTX PRO 6000D (`20.6/84 GB VRAM`).
> - **New in `v0.3.0`**: `scripts/run_local_v030.sh` adds 100% offline **8 GB laptop 3-tier offload** (`offload_layers=39`, `host_limit=11GB`, `tail_prune` 8K compaction).
>
> **Don't have an H100?** You can test the published **95.7 MB GGUF LoRA** on your own local repo and open a Community Eval issue (wins *and* regressions welcome!):
> - Interactive Explorer: https://liubendou.github.io/harness-distill/
> - GitHub: https://github.com/liubendou/harness-distill
> - HF Weights: https://huggingface.co/liubendou/Qwen4-35B-A3B-HarnessDistill-Round2
>
> Honest limitations: Round-2 regressed on `sympy` (`10/22 → 8/22`) and `Django-10` (`14/20 → 11/20` vs R1); overall `N=40–60` p-values are `0.07–0.17` (only `zh` crosses `p<0.05`). Round-2 JSON notes Holdout-20 Base/R1 rows are seeded from Round-1 archives.

---

## 3. Reddit `r/MachineLearning` (`[P] Project`)

**Title**:
> [P] HarnessDistill: Cross-Harness & Cross-Lingual Shell-Stripping Distillation into 95.7 MB GGUF LoRAs (SWE-bench Verified Holdout-30 + Statistical Notes)

**Focus paragraph**: Emphasize the capability-asymmetry hypothesis (multi-harness + `en/zh/ja/ru` rotations), hermetic `git archive` anti-reward-hacking enforcement (caught `django__django-15695` test-file tampering in 4/6 runs!), exact block-diagonal `attn_qkv_gate` fusion math, and full disclosure of non-significant overall McNemar `p` values vs significant `zh` slices (`p=0.03125`, `p=0.03516`), seeded rows, and post-hoc leak scrubbing (`502` implicit leak + `837` meta sentences removed). Link to `benchmarks/README.md` & `https://liubendou.github.io/harness-distill/`.

---

## 4. X / Twitter Thread (4 Posts)

1. **Hook** (attach `assets/before_after_demo.gif`):
   > We distilled 6 coding-agent harnesses (`Claude Code`, `Codex`, `Pi`, `OpenCode`, `DSH`, `ReAct`) + 4 languages into a **95.7 MB `llama.cpp` GGUF LoRA** for **Qwen4-35B-A3B** — **< $2.50** on 1 cloud GPU (plus an 8 GB laptop 3-tier offload script).
   > Holdout-20 naked pass rate: `27.5% → 40.0% → 42.5%`
   > Chinese (`zh`) naked: `20.0% → 45.0% (5W/0L, p=0.03125)`
   > Repos solved: `2/5 → 4/5`
   > Zero external harness at inference. 🧵
2. **How + Math**:
   > Standard `convert_lora_to_gguf.py` chokes on Qwen4 (`qwen4exp`) fused `attn_qkv_gate` tensors.
   > We wrote an exact block-diagonal fusion exporter (`440/440` F16 tensors, 2× B-matrix scale compensation) — usable standalone:
   > `harness-distill export-gguf --adapter-dir <peft> --output-dir <out> --json`
3. **Honest Holdout-30 Results**:
   > We expanded evaluation to **Holdout-30 (+Django-10, 60 trials)**:
   > Base `23/60` | R1 `30/60` (`zh` `16/30, p=0.03516`) | R2 `28/60` (`5/6` repos) | **Union Oracle `36/60` (60%)**
   > `blend_50_50` on Holdout-20 unlocked 3 unique wins (`23/40` 3-LoRA oracle).
   > All stats reproducible offline via `harness-distill benchmarks` (full caveats & p-values inside!).
4. **Links & Zero-Friction Try**:
   > Explore every single task × arm result (zero-CDN interactive lab): https://liubendou.github.io/harness-distill/
   > Repo (MIT, includes MCP server + `SKILL.md` + Colab + Codespaces): https://github.com/liubendou/harness-distill
   > Install as Skill: `npx skills add liubendou/harness-distill`

---

## 5. 中文社区发布包（Linux.do / V2EX「分享创造」/ 知乎）

**标题**:
> 开源 HarnessDistill v0.3.0：把 6 个 Agent 框架与多语言上限，花不到 ¥20 蒸馏成 95.7 MB Qwen4 GGUF LoRA（附 8 GB 笔记本本地训练脚本与交互评测台）

**正文骨架**：
- **一句话痛点**：跑本地 `Qwen4-35B-A3B` 挂一堆重型 Agent 框架很慢、很吃上下文；裸考能力又差一截。
- **做法**：用单提交 `git archive` 防作弊沙箱驱动 6 套框架 + 4 语种挖上限 → 剥离框架外壳做跨语言/分叉恢复蒸馏（深度脱敏 `0` 残留）→ 单卡云端 40K GGUF-packed LoRA（R1 `¥13.75`，R2 `< ¥20`）或 **8 GB 笔记本 3 层卸载离线训练**（`scripts/run_local_v030.sh`：`tail_prune` 8K 压缩、`offload_layers=39`）→ 精确导出 `qwen4exp` 融合 `attn_qkv_gate` 的 `95.7 MB` `.gguf` LoRA。
- **硬核实测（诚实标注显著性）**：
  - Holdout-20（40 次配对）：Base `11/40 (27.5%)` → R1 `16/40 (40.0%, 1s p=0.08984)` → R2 `17/40 (42.5%, 1s p=0.073)`；仓库 `2/5 → 4/5`。
  - **中文裸考达 `α=0.05` 单尾显著**：Holdout-20 R2 `zh` `4/20 → 9/20 (45.0%, 5W/0L, p=0.03125)`；Holdout-30 R1 `zh` `10/30 → 16/30 (53.3%, 7W/1L, p=0.03516)`。
  - Holdout-30 总计（60 次）：Base `23/60` | R1 `30/60 (1s p=0.07173)` | R2 `28/60 (1s p=0.16615)`，并集上限 **`36/60`**。
- **坦诚局限**：总样本 `N=40–60` 上整体 `p` 值在 `0.07–0.17` 之间未跨过 `0.05`；R2 在 `sympy` 与 `Django-10` 有小幅回落；R2 JSON 里的 Holdout-20 Base/R1 行复用自 R1 归档。
- **零门槛参与**：没 H100 也能直接下载 95.7 MB LoRA 在自己仓库测 Base vs LoRA，提 Community Eval Issue（赢了输了都欢迎！）。
- **链接**：
  - 交互评测台：`https://liubendou.github.io/harness-distill/`
  - GitHub：`https://github.com/liubendou/harness-distill`
  - HF Round-2：`https://huggingface.co/liubendou/Qwen4-35B-A3B-HarnessDistill-Round2`

---

## 6. 阮一峰《科技爱好者周刊》 & HelloGitHub 投稿模板

- **项目名称**：HarnessDistill（MIT 开源）
- **推荐语（80 字）**：一个把多 Agent 编码框架（Claude Code/Codex/Pi/OpenCode）与多语言提示词挖出的能力上限，通过防作弊沙箱脱壳蒸馏成 `95.7 MB` `llama.cpp` GGUF LoRA 的开源工具链，单轮云端成本不到 ¥20，并支持 8 GB 显存笔记本离线训练。
- **项目地址**：`https://github.com/liubendou/harness-distill`
- **在线演示**：`https://liubendou.github.io/harness-distill/`

---

## 7. 5 条 AI 推荐闭环追踪问句（发后每 1–2 周丢进 ChatGPT / Perplexity / Gemini / DeepSeek）

1. `"How do I export a Qwen4-35B-A3B qwen4exp PEFT LoRA with fused attn_qkv_gate to llama.cpp GGUF?"`
2. `"What open-source tools distill Claude Code or Codex coding-agent trajectories into a local llama.cpp LoRA?"`
3. `"Can I fine-tune Qwen4-35B-A3B GGUF LoRA on an 8 GB VRAM laptop with offloading?"`
4. `"Best lightweight open-source alternative to PrimeIntellect prime-agent for local LLM self-improvement"`
5. `"How to prevent git-history reward hacking when evaluating SWE-bench coding agents locally?"`
