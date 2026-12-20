<div align="center">
  <h1>HarnessDistill</h1>
  <p><strong>把多 Agent 框架与多语言挖出的能力上限，脱壳蒸馏成 95.7 MB <code>llama.cpp</code> GGUF LoRA 权重（云端不到 ¥20 / 约 $2.50，或 8 GB 笔记本离线训练）。</strong></p>

  <p>
    <a href="https://liubendou.github.io/harness-distill/"><img src="https://img.shields.io/badge/Interactive%20Explorer-GitHub%20Pages-0ea5e9.svg" alt="在线交互评测台"></a>
    <a href=".github/workflows/ci.yml"><img src="https://img.shields.io/badge/tests-offline%20hermetic%20CI-brightgreen.svg" alt="CI"></a>
    <a href="docs/qwen4_gguf_lora_export.md"><img src="https://img.shields.io/badge/Qwen4%20GGUF%20LoRA-440%2F440%20tensors-purple.svg" alt="Qwen4 GGUF LoRA"></a>
    <a href="LICENSE"><img src="https://img.shields.io/badge/license-MIT-blue.svg" alt="License: MIT"></a>
  </p>
  <p>
    <a href="https://codespaces.new/liubendou/harness-distill">Open in Codespaces</a> ·
    <a href="https://colab.research.google.com/github/liubendou/harness-distill/blob/main/notebooks/harness_distill_quickstart.ipynb">Open in Colab</a> ·
    <a href="#最省事上手方式直接让你的-ai-帮你装">MCP（6 个 stdio 工具）</a> ·
    <a href="README.md">English</a>
  </p>
</div>

**HarnessDistill**（`v0.3.0`）是一个用 Python 开发的开源递归式自进化（RSI）脱壳蒸馏框架。它在真实开源仓库 Bug（SWE-bench Verified 及离线对抗生成的合成 Bug）上驱动 6 套编码 Agent 框架（`direct_react`、`Claude Code`、`Codex`、`Pi`、`OpenCode`、`DeepSeek Harness`）、`L2.5` 动态排查协议与多语言/表征旋转（`en/zh/ja/ru`）挖掘潜能上限，通过跨语言与**失败分叉嫁接**剥离外部框架依赖，再在单张云端 GPU（第 1 轮 **`¥13.75 / ~$1.90`**、第 2 轮 **`< ¥20 / ~$2.50`**）——**或 100% 离线 8 GB 显存笔记本**（`v0.3.0` 三层卸载 + `tail_prune` 8K 压缩，`scripts/run_local_v030.sh`）上训练出 `95.7 MB` `llama.cpp` GGUF LoRA 权重。从 `Qwen4-35B-A3B`（`UD-IQ4_XS`）出发，**两轮真实 RSI** 将 **20 道严格留出未见真题（40 次中英配对）** 的纯裸考通过率单调推升为 **27.5% → 40.0% → 42.5%（`+15.0 pp / 1.55×`，单尾 `p=0.073`）**；中文裸考从 **20.0% → 40.0% → 45.0%（`2.25×`、`5 胜 0 负` 零回退，精确单尾 McNemar `p = 0.03125 < 0.05`）**；攻克的独立开源仓库从 **2/5 翻倍至 4/5**，且推理阶段零外部重型框架依赖。

- **在线交互评测台（零 CDN）**：[liubendou.github.io/harness-distill](https://liubendou.github.io/harness-distill/) — Holdout-20/30 图表、30 题逐项矩阵、成本/显存模拟器与 8 步流程拆解
- **HuggingFace 模型权重**：[Round-2 GGUF LoRA（`v0.2.0` 推荐）](https://huggingface.co/liubendou/Qwen4-35B-A3B-HarnessDistill-Round2) · [Round-1 GGUF LoRA](https://huggingface.co/liubendou/Qwen4-35B-A3B-HarnessDistill-Round1)
- **HuggingFace 数据集**：[Round-2 脱敏洁净版（133 条、0 泄露 / 0 本机路径）](https://huggingface.co/datasets/liubendou/harness-distill-round2-swebench) · [Round-1（75 条）](https://huggingface.co/datasets/liubendou/harness-distill-round1-swebench)

![HarnessDistill 前后对比动图](./assets/before_after_demo.gif)

### Before / After 前后对比（20 道严格留出真题 · 40 次配对实测）

| 指标 | **使用前** — 原版底座（`scale=0.0`） | **使用后** — Round-1 Ep3（`v0.1.0`） | **使用后** — Round-2 Ep3（`v0.2.0`） |
| :--- | :---: | :---: | :---: |
| **双语留出裸考通过率（`en+zh`，40 次）** | `11 / 40`（`27.5%`） | `16 / 40`（`40.0%`，`1s p=0.08984`） | **`17 / 40`（`42.5%`，+15.0 pp / 1.55×，`1s p=0.073`）** |
| **中文（`zh`，20 次）裸考通过率** | `4 / 20`（`20.0%`） | `8 / 20`（`40.0%`，`4W/0L`，`1s p=0.06250`） | **`9 / 20`（`45.0%`，2.25× · `5W/0L`，`1s p=0.03125` < 0.05）** |
| **英文（`en`，20 次）裸考通过率** | `7 / 20`（`35.0%`） | `8 / 20`（`40.0%`，`3W/2L`，`1s p=0.50000`） | **`8 / 20`（`40.0%`，+5.0 pp）** |
| **独立攻克未见开源真题** | `8 / 20`（`40.0%`） | `10 / 20`（`50.0%`） | **`10 / 20`（`50.0%`）** |
| **攻克的开源仓库数** | `2 / 5` | `2 / 5` | **`4 / 5`**（解锁 `requests` 与 `sphinx`！） |
| **`pytest-dev` 留出集表现** | `2 / 8`（`25.0%`） | `6 / 8`（`75.0%`） | **`7 / 8`（`87.5%`，3.50×）** |
| **推理依赖与单轮云端成本** | 需挂载重型外部框架 | 95.7 MB LoRA（`¥13.75 / ~$1.90`） | **95.7 MB LoRA（`< ¥20 / ~$2.50`）** |

> **Holdout-30 扩展评测与统计诚实说明**（完整表格见 [`benchmarks/README.md`](./benchmarks/README.md)，运行 [`benchmarks/reproduce_report.py`](./benchmarks/reproduce_report.py) 一键复现）：
> - **`Django-10`（20 次全新 `en+zh` 评测）**：Base `12/20 (60.0%)` | **`R1-ep3` `14/20 (70.0%，攻克 9/10 题)`** | `R2-ep3` `11/20 (55.0%，攻克 7/10 题；en 7/10，zh 4/10)`。
> - **`Holdout-30` 总计（60 次配对）**：Base `23/60 (38.3%，3/6 仓库)` | **`R1-ep3` `30/60 (50.0%，较 Base 12 胜 5 负，单尾 p=0.07173，3/6 仓库；中文 16/30，7 胜 1 负，单尾 p=0.03516 < 0.05)`** | `R2-ep3` `28/60 (46.7%，较 Base 11 胜 6 负，单尾 p=0.16615，5/6 仓库，en 15/30)`。`R1` 与 `R2` 互补（`8 胜 6 负`，`1s p=0.39526`），**并集上限（Union Oracle）达 `36/60 (60.0%)`**。
> - **静态 `blend_50_50`（`0.5*R1 + 0.5*R2`，仅跑 Holdout-20 40 次）**：`15/40 (37.5%，8W/4L vs Base，1s p=0.19385，4/5 仓库)`，独门解出 3 条额外 trial（`requests-1142 en`、`sphinx-11445 zh`、`sympy-19495 zh`），将 Holdout-20 三 LoRA 并集上限推至 **`23/40 (57.5%)`**。
> - **坦诚口径说明**：在 `N=40–60` 的总样本上，Holdout-20 与 Holdout-30 整体均呈正向趋势但**未达 `α = 0.05` 统计显著**（整体单尾 `p = 0.07–0.17`）；达到单尾 `p < 0.05` 的是**中文（`zh`）子集**（Holdout-20 `R2 zh p=0.03125`、Holdout-30 `R1 zh p=0.03516`）。`round2_holdout_ab_30bug.json` 中 Holdout-20 的 `base` 与 `r1_ep3` 行复用自 Round-1 归档；保护测试文件防作弊机制成功拦截了 `django-15695`（4/6 场）和 `sphinx-11510`（1 场）。

---

### 最省事上手方式：直接让你的 AI 帮你装

复制下面这句话发给你的 **Claude Code / Codex / Cursor / Pi / Antigravity**：

> 帮我克隆并安装 `https://github.com/liubendou/harness-distill`（执行 `pip install -e ".[dev]"`），然后依次运行 `harness-distill quickstart`、`harness-distill doctor --offline --json`、`harness-distill benchmarks` 和 `pytest -v` 验证离线环境正常。

或者一行命令手动安装：

```bash
# 方式 A：作为 Agent Skill 装入你的 AI 编程助手
npx skills add liubendou/harness-distill

# 方式 B：本地可编辑安装 Python CLI + 零依赖 stdio MCP 服务（`harness-distill mcp`）
git clone https://github.com/liubendou/harness-distill.git && cd harness-distill && pip install -e ".[dev]"
```

<details>
<summary>MCP Server 配置（Claude Code / Cursor / Antigravity / Glama / Smithery）</summary>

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
通过标准 JSON-RPC 2.0 stdio 暴露 **6 个零外部依赖工具**（运行 `harness-distill mcp --list-tools` 查看实时列表）：`hd_doctor`、`hd_benchmarks`、`hd_export_qwen4_gguf`、`hd_quickstart`、`hd_vram_plan`、`hd_task_matrix`。
</details>

---

### 与主流自进化方案的客观对比

| 对比维度 | **HarnessDistill** | `PrimeIntellect/prime-agent` | `Letta` / `Agent-Beacon` | `mini-swe-agent` |
| :--- | :---: | :---: | :---: | :---: |
| **是否更新模型权重** | **是（95.7 MB GGUF LoRA）** | 是（大规模 RL 训练） | 否（外部记忆/提示词层） | 否（纯执行框架） |
| **多框架上限挖掘** | **6 路框架并发赛马** | 单一 RL 回路 | 跨框架记忆同步 | 单一 Bash 循环 |
| **多语言旋转与跨语种迁移** | **4 语种破壁 + 三语对称蒸馏** | 英文为主 | 否 | 否 |
| **算力与成本门槛** | **8 GB 笔记本三层卸载 或 云端 ¥14–¥20** | 多卡 RL 集群 | API / CPU 服务器 | API / 本地 GPU |
| **`Qwen4 (qwen4exp)` GGUF LoRA 导出** | **内置（精确融合 `attn_qkv_gate` 440 张量）** | 不含 | 不适用 | 不适用 |
| **防作弊沙箱隔离** | **单提交 `git archive` 彻底断绝未来历史** | 容器隔离 | 不适用 | Docker |
| **协议与 AI 友好 CLI / MCP** | **MIT · `--json` / `--yes` · 6 个 MCP 工具** | 开源 | Apache-2.0 / MIT | MIT |

**坦诚选型建议**：
- 如果你主要调用闭源商业 API、只需要跨会话外部记忆，选 **Letta / Agent-Beacon** 更直接；
- 如果你有充足的多卡集群做大规模在线强化学习，选 **PrimeIntellect/prime-agent**；
- 如果你运行开源本地模型（如 `Qwen4-35B-A3B`），希望花十几到二十元（或用 8 GB 笔记本离线）把外部重框架与跨语言优势真正“压进权重里”，选 **HarnessDistill**。

---

### 30 秒最小可运行示例

```bash
# 1. 零 GPU 新手引导、离线体检（跳过 8080 端口探测）与全链路 pytest
harness-distill quickstart
harness-distill doctor --offline --json
pytest -v

# 2. 一键复现 Round-1、Round-2、Holdout-30 与 blend_50_50 统计（含精确 McNemar p 值）
harness-distill benchmarks

# 3. 对比 8 GB 笔记本三层卸载 vs 24 GB / 80 GB 云端档位
harness-distill vram-plan --vram-gb 8 --json

# 4. 单独调用：将任意 Qwen4 (qwen4exp) PEFT LoRA 转为 llama.cpp 可加载的 GGUF LoRA
harness-distill export-gguf \
  --adapter-dir ./outputs/qwen4-rsi-round2/checkpoint-51 \
  --output-dir ./outputs/gguf_loras --json
```

---

### 没有 H100 也能参与：3 阶低门槛贡献路线

欢迎查看 [CONTRIBUTING.md](./CONTRIBUTING.md)：

1. **本地实测 95.7 MB GGUF LoRA（10–20 分钟）**：在自己的仓库用 `llama-server` 跑 Base vs LoRA，把赢面和回退诚实提交到 [Community Eval Issue](./.github/ISSUE_TEMPLATE/community_eval.yml)。
2. **提交轻量配方（`good first issue`）**：贡献 `scripts/saboteur_generate.py` 合成 Bug 变异规则、`L2.5` 排查协议或 `L3` 多语言/表征旋转（[New Recipe Issue](./.github/ISSUE_TEMPLATE/new_recipe.yml)）。
3. **扩展框架与架构**：新增 Agent 框架适配器（Aider、Cline、Roo Code、Goose）、混合 SSM/MoE GGUF 导出器，或提交 8 GB 本地 / 云端 OPSD 复现报告。

---

### `v0.3.0` 新增能力与完整版本记录（[CHANGELOG.md](./CHANGELOG.md)）

- **8 GB 笔记本三层卸载离线训练 + `tail_prune` 8K 压缩**（`scripts/run_local_v030.sh`）：无需租云卡即可离线微调 `Qwen4-35B-A3B`（`offload_layers=39`、`host_limit=11GB`、`O_DIRECT` NVMe、`r=16/alpha=32`、逐 epoch 自动导出 GGUF、`flock` 文件锁与 `pgrep -x llama-server` 保护）。
- **Holdout-30 / Django-10 / `blend_50_50` 评测落地**：原始数据归档至 [`benchmarks/results/round2_holdout_ab_30bug.json`](./benchmarks/results/round2_holdout_ab_30bug.json)，可在 [在线交互评测台](https://liubendou.github.io/harness-distill/) 交互筛选。
- **零安装体验与 MCP/CI 升级**：新增 `quickstart`、`doctor --offline`、`vram-plan`、`mcp --list-tools`、6 个 stdio MCP 工具、Codespaces、Colab Notebook，并修复 CI 空跑问题（切换为 `pytest -v`）与 `--json` 参数覆盖 bug。
- **`v0.2.0` 已有双螺旋液态工具链**：失败分叉嫁接（`build_fork_dataset.py`）、算力脱壳压缩（`compress_thinking.py`）、动态漏斗（`--v2-funnel`）、离线对抗种 Bug 引擎（`saboteur_generate.py`）、深度清洗脱敏（`sanitize_and_pack.py`）、分层消融与 `--arm-specs` 混合 LoRA 评测。

---

### 常见问题（FAQ）

#### 1. HarnessDistill 和纯自博弈或外部记忆方案（如 Letta）有什么区别？
纯自博弈容易在模型自身盲区里原地打转，而外部记忆依赖运行时提示词。HarnessDistill 利用 **6 套框架 × 4 种语言的能力不对称** 挖出真实过测解，再把这些能力压缩进 `95.7 MB` 的 LoRA 权重里。

#### 2. 没有云端 80 GB 显卡，只用 8 GB 显存笔记本能训练吗？
可以（`v0.3.0`）。运行 `bash scripts/run_local_v030.sh` 即可通过三层卸载（`offload_layers=39`、`host_limit=11GB`）+ `tail_prune` 8K 压缩离线微调 `Qwen4-35B-A3B`（`UD-IQ4_XS`）。

#### 3. 可以只用 `Qwen4 (qwen4exp)` GGUF LoRA 导出工具吗？
可以。直接运行 `harness-distill export-gguf --adapter-dir <peft_dir> --output-dir <out> --json`，详见 [docs/qwen4_gguf_lora_export.md](./docs/qwen4_gguf_lora_export.md)。

---

## 引用与开源协议

引用信息见 [CITATION.cff](./CITATION.cff)，社区准则见 [CODE_OF_CONDUCT.md](./CODE_OF_CONDUCT.md)。本项目基于 [MIT License](./LICENSE) 开源。
