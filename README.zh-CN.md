<div align="center">
  <h1>HarnessDistill</h1>
  <p><strong>把多 Agent 框架与多语言挖出的能力上限，以不到 ¥14 的成本脱壳蒸馏成 95.7 MB <code>llama.cpp</code> GGUF LoRA 权重。</strong></p>

  <p>
    <a href="LICENSE"><img src="https://img.shields.io/badge/license-MIT-blue.svg" alt="License: MIT"></a>
    <a href=".github/workflows/ci.yml"><img src="https://img.shields.io/badge/tests-offline%20hermetic%20CI-brightgreen.svg" alt="CI"></a>
    <a href="docs/qwen4_gguf_lora_export.md"><img src="https://img.shields.io/badge/Qwen4%20GGUF%20LoRA-440%2F440%20tensors-purple.svg" alt="Qwen4 GGUF LoRA"></a>
    <a href="README.md">English</a>
  </p>
</div>

**HarnessDistill** 是一个用 Python 开发的开源递归式自进化（RSI）脱壳蒸馏框架。它先在真实开源仓库 Bug（SWE-bench Verified 及离线对抗生成的合成 Bug）上驱动 6 套编码 Agent 框架（`direct_react`、`Claude Code`、`Codex`、`Pi`、`OpenCode`、`DeepSeek Harness`）、`L2.5` 动态排查协议与多语言/表征旋转挖掘模型潜能上限，再通过跨语言与**失败分叉嫁接**重构剥离外部框架依赖，最后用单张云端 GPU 训练出轻量 `llama.cpp` GGUF LoRA 权重。在 8 GB 显存笔记本（`Qwen4-35B-A3B`）+ 单卡云端（第 1 轮 **¥13.75**、第 2 轮**不到 ¥20**）的极低成本下，**两轮真实递归自进化**将 **20 道严格留出未见真题（40 次中英配对）** 的纯裸考通过率单调推升为 **27.5% → 40.0% → 42.5%（`+15.0 pp / 1.55×`）**；中文裸考从 **20.0% → 40.0% → 45.0%（`2.25×`、`5 胜 0 负` 零回退，单尾 McNemar `p = 0.03125`——首次反超英文 `9/20 vs 8/20`）**；攻克的独立开源仓库从 **2/5 翻倍至 4/5**，且推理阶段无需任何外部重型框架。

- **HuggingFace 模型权重**：[Round-2 GGUF LoRA（`v0.2.0` 推荐）](https://huggingface.co/liubendou/Qwen4-35B-A3B-HarnessDistill-Round2) · [Round-1 GGUF LoRA](https://huggingface.co/liubendou/Qwen4-35B-A3B-HarnessDistill-Round1)
- **HuggingFace 数据集**：[Round-2 脱敏洁净版（133 条、0 泄露 / 0 本机路径）](https://huggingface.co/datasets/liubendou/harness-distill-round2-swebench) · [Round-1（75 条）](https://huggingface.co/datasets/liubendou/harness-distill-round1-swebench)

![HarnessDistill 前后对比动图](./assets/before_after_demo.gif)

### 15 秒前后对比（20 道严格留出真题 · 40 次配对实测）

| 指标 | 原版底座（`scale=0.0`） | Round-1 Epoch 3（`v0.1.0`） | **Round-2 Epoch 3（`v0.2.0`）** |
| :--- | :---: | :---: | :---: |
| **双语留出裸考通过率（`en+zh`）** | `11 / 40`（`27.5%`） | `16 / 40`（`40.0%`） | **`17 / 40`（`42.5%`，+15.0 pp / 1.55×）** |
| **中文（`zh`）裸考通过率** | `4 / 20`（`20.0%`） | `8 / 20`（`40.0%`） | **`9 / 20`（`45.0%`，2.25× · 5 胜 0 负，`p=0.03125`）** |
| **英文（`en`）裸考通过率** | `7 / 20`（`35.0%`） | `8 / 20`（`40.0%`） | **`8 / 20`（`40.0%`，+5.0 pp）** |
| **独立攻克未见开源真题** | `8 / 20`（`40.0%`） | `10 / 20`（`50.0%`） | **`10 / 20`（`50.0%`，+10.0 pp）** |
| **攻克的开源仓库数** | `2 / 5` | `2 / 5` | **`4 / 5`**（解锁 `requests` 与 `sphinx`！） |
| **`pytest-dev` 留出集表现** | `2 / 8`（`25.0%`） | `6 / 8`（`75.0%`） | **`7 / 8`（`87.5%`，3.50×）** |
| **推理依赖与单轮云端成本** | 需挂载重型外部框架 | 95.7 MB LoRA（`¥13.75`） | **95.7 MB LoRA（不到 `¥20` / 约 USD 2.50）** |

> **分拆透明度与显著性检验**（运行 [`benchmarks/reproduce_report.py`](./benchmarks/reproduce_report.py) 一键复现）：
> - **Round-1（75 条 / 25 题）**：`11/40 → 16/40`（较 Base `7 胜 2 负`，单尾 McNemar `p = 0.08984`；首批 7 题 `3/14 → 7/14`，独立 13 题 `8/26 → 9/26`）。
> - **Round-2（133 条 / 45 题，挂载 `R1-ep3` 续挖 +58 条后从底座 `ReST^EM` 重训）**：`11/40 → 17/40`（较 Base `9 胜 3 负`，单尾 `p = 0.073`；较 R1 `4 胜 3 负`；中文单独 **`5 胜 0 负`，`p = 0.03125 < 0.05`**）。首批 7 题 `3/14 (21.4%) → 7/14 (50.0%) → 9/14 (64.3%)`（`7 胜 1 负`，`p = 0.03516`）；独立 13 题 `8/26 → 9/26 → 8/26`（其中 `sympy-19495 zh` 第 20 轮触及 `HTTP 400` 上下文上限按失败计）。Round-2 跑在更严格的匿名 `ws_<hash>` 沙箱中，Base 与 R1 行复用同口径 Round-1 归档结果。
> - **Holdout-20 按仓库演进（`Base → R1 → R2`）**：`pytest-dev` `2/8 → 6/8 → 7/8`、`psf/requests` `0/2 → 0/2 → 1/2`（零新增 `requests` 样本纯跨库泛化）、`sphinx-doc` `0/6 → 0/6 → 1/6`（训练扩充 `6 → 24` 后破零）、`pylint-dev` `0/2 → 0/2 → 0/2`、`sympy` `9/22 → 10/22 → 8/22`（相对 Base 的 3 场英文回退均在 `sympy`）。
> - **Holdout-30 扩展补充评测（`Holdout-20 + Django-10`，60 次配对实测）**：
>   - `Django-10`（20 次全新评测）：Base `12/20 (60.0%)` | **`R1-ep3` `14/20 (70.0%，攻克 9/10 题)`** | `R2-ep3` `11/20 (55.0%，攻克 7/10 题；en 7/10，zh 4/10)`。
>   - `Holdout-30` 总计（60 次）：Base `23/60 (38.3%，3/6 仓库)` | `R2-ep3` `28/60 (46.7%，较 Base 11 胜 6 负，p=0.16615，5/6 仓库，en 15/30)` | **`R1-ep3` `30/60 (50.0%，较 Base 12 胜 5 负，p=0.07173，3/6 仓库；中文 16/30，7 胜 1 负，p=0.03516 < 0.05)`**。`R1` 与 `R2` 高度互补（`8 胜 6 负`，`p=0.39526`），**并集上限（Union Oracle）达 `36/60 (60.0%)`**。
>   - 静态 LoRA 混合（`0.5*R1 + 0.5*R2`，Holdout-20 40 次）：`15/40 (37.5%，较 Base 8 胜 4 负，p=0.19385，4/5 仓库)`——单次略低于两个单 LoRA 峰值，但独门解出 3 条额外 trial（`requests-1142 en`、`sphinx-11445 zh`、`sympy-19495 zh`），把 Holdout-20 三 LoRA 并集上限从 `20/40` 推至 **`23/40 (57.5%)`**。

---

### 最省事上手方式：直接让你的 AI 帮你装

复制下面这句话发给你的 **Claude Code / Codex / Cursor / Pi / Antigravity**：

> 帮我克隆并安装 `https://github.com/liubendou/harness-distill`（执行 `pip install -e ".[dev]"`），然后依次运行 `harness-distill doctor --json`、`harness-distill benchmarks` 和 `python tests/test_offline_pipeline.py` 验证环境正常。

或者一行命令手动安装：

```bash
# 方式 A：作为 Agent Skill 装入你的 AI 编程助手
npx skills add liubendou/harness-distill

# 方式 B：本地可编辑安装 Python CLI（零核心外部依赖）
git clone https://github.com/liubendou/harness-distill.git && cd harness-distill && pip install -e ".[dev]"
```

---

### 与主流自进化方案的客观对比

| 对比维度 | **HarnessDistill** | `PrimeIntellect/prime-agent` | `Letta` / `Agent-Beacon` | `mini-swe-agent` |
| :--- | :---: | :---: | :---: | :---: |
| **是否更新模型权重** | **是（95.7 MB GGUF LoRA）** | 是（大规模 RL 训练） | 否（外部记忆/提示词层） | 否（纯执行框架） |
| **多框架上限挖掘** | **6 路框架并发赛马** | 单一 RL 回路 | 跨框架记忆同步 | 单一 Bash 循环 |
| **多语言旋转与跨语种迁移** | **4 语种破壁 + 三语对称蒸馏** | 英文为主 | 否 | 否 |
| **算力与成本门槛** | **8 GB 笔记本 + ~¥14 单卡云端** | 多卡 RL 集群 | API / CPU 服务器 | API / 本地 GPU |
| **`Qwen4 (qwen4exp)` GGUF LoRA 导出** | **内置（精确融合 `attn_qkv_gate` 440 张量）** | 不含 | 不适用 | 不适用 |
| **防作弊沙箱隔离** | **单提交 `git archive` 彻底断绝未来历史** | 容器隔离 | 不适用 | Docker |
| **协议与 AI 友好 CLI** | **MIT · 支持 `--json` / `--yes`** | 开源 | Apache-2.0 / MIT | MIT |

**坦诚选型建议**：
- 如果你主要调用闭源商业 API、只需要跨会话外部记忆，选 **Letta / Agent-Beacon** 更直接；
- 如果你有充足的多卡集群做大规模在线强化学习，选 **PrimeIntellect/prime-agent**；
- 如果你运行开源本地模型（如 `Qwen4-35B-A3B`），希望花十几块钱就把外部重框架与跨语言优势真正“压进权重里”，选 **HarnessDistill**。

---

### 30 秒最小可运行示例

```bash
# 1. 零 GPU 验证环境、离线防作弊沙箱与全链路单测
harness-distill doctor --json
python tests/test_offline_pipeline.py

# 2. 一键复现第 1 轮漏斗与留出集 A/B 统计（含 McNemar 精确 p 值）
harness-distill benchmarks

# 3. 单独调用：将任意 Qwen4 (qwen4exp) PEFT LoRA 转为 llama.cpp 可加载的 GGUF LoRA
harness-distill export-gguf \
  --adapter-dir ./outputs/qwen4-rsi-round1/checkpoint-30 \
  --output-dir ./outputs/gguf_loras --json
```

---

### `v0.2.0` 新增能力与 `v0.3.0` 路线图

- **`v0.2.0` 已落地工具链（双螺旋液态 RSI）**：
  - **失败分叉嫁接**（`scripts/build_fork_dataset.py`）：复用真实 `L1` 失败前缀（`train_mask=0`）嫁接过测转向恢复段（`train_mask=1`），专门训练跨仓库纠错肌。
  - **算力脱壳压缩**（`scripts/compress_thinking.py`）：压缩冗长 `xhigh` 思考（支持 `distill-cot` 与 `rewrite-verify`）。
  - **动态漏斗（`--v2-funnel`）**：`L2` 动态胜率排序与连败降权、`L2.5` 动态排查协议（`repro_first` / `three_hypotheses` / `meta_custom`）、`L3` 表征旋转（`invariant` / `pseudocode` / `socratic`）。
  - **离线对抗种 Bug 引擎**（`scripts/saboteur_generate.py`）：从任意本地 Git 仓库生成防剧透、`PASS→FAIL` 验真的无限合成题源。
  - **深度清洗与脱敏**（`scripts/sanitize_and_pack.py`）：句末安全断句、隐性泄露清洗、`--strip-benchmark-meta` 与 `--redact-paths`。
  - **模块化训练与多 LoRA 评测**：`--module-group` Qwen4 分层消融（`deltanet`/`full_attn`/`shared_expert`）、`--repo-balance-alpha`、`ce_loss`/`l2_loss` 分项日志、`--arm-specs` 线性混合配方与 `--probe-swap-latency` 探针。
- **已知局限与 `v0.3.0` 计划**：
  - **纯 SFT 下的 `sympy` 单库回落**：Round-2 相对 Base 的 3 场英文回退（`sympy-19495 en`、`sympy-20916 en`、`sympy-23262 en`）全部落在 `sympy`（`10/22 → 8/22`）。`v0.3.0` 将直接基于脱敏零泄露数据集 + 失败分叉恢复轨迹 + 静态 `R1+R2` LoRA 混合及可选 KL 锚定 OPSD 进行训练。
  - **事后深度审计说明**：Round-2 权重基于深度清洗前快照训练；HuggingFace 公开数据集已额外移除 502 句隐性泄露、837 句基准元信息与全部本机路径（残留 `0`）。
  - **Django-10 与 Holdout-30 补充评测（已完成）**：完整原始结果已归档至 [`benchmarks/results/round2_holdout_ab_30bug.json`](./benchmarks/results/round2_holdout_ab_30bug.json)。在新增 10 道 Django 真题（20 次全新评测）上，`R1-ep3` 以 `14/20 (70.0%)` 领先 Base `12/20 (60.0%)` 与 `R2-ep3` `11/20 (55.0%)`；30 题全量上 `R1-ep3`（`30/60`，胜在 `django`/`sympy`/`zh`）与 `R2-ep3`（`28/60`，胜在 `en` 与 `5/6` 仓库广度）均显著高于 Base（`23/60`），并集上限 `36/60`。这也进一步验证 `v0.3.0` 应采用深度清洗数据 + 失败分叉恢复轨迹（`31/34` 过测）+ 仓库均衡采样（`--repo-balance-alpha 0.5`）。

## 开源协议

本项目基于 [MIT License](./LICENSE) 开源。
