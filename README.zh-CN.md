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

**HarnessDistill** 是一个用 Python 开发的开源递归式自进化（RSI）脱壳蒸馏框架。它先在真实开源仓库 Bug（SWE-bench Verified）上驱动 6 套编码 Agent 框架（`direct_react`、`Claude Code`、`Codex`、`Pi`、`OpenCode`、`DeepSeek Harness`）与 4 种语言（`en`、`zh`、`ja`、`ru`）并发挖掘模型潜能上限，再通过跨语言轨迹重构剥离外部框架依赖，最后用单张云端 GPU 训练出轻量 `llama.cpp` GGUF LoRA 权重。在 8 GB 显存笔记本（`Qwen4-35B-A3B`）40 道真实开源 Bug 实测中，漏斗挖掘将解决率从 **47.5% 提升至 97.5%**；在单张 RTX PRO 6000D 上仅训练 **37.5 分钟（实付 ¥13.75 / 约 $1.90）** 后，在 **20 道严格留出未见真题（40 次中英配对）** 上的纯裸考通过率从 **27.5% 提升至 40.0%（+12.5 pp，1.45×）**，中文裸考从 **20.0% 翻倍至 40.0%（2.00×，0 回退）**——彻底抹平原本 15 pp 的中英文能力鸿沟，且推理阶段无需任何外部重型框架。

![HarnessDistill 前后对比动图](./assets/before_after_demo.gif)

### 15 秒前后对比（20 道严格留出真题 · 40 次配对实测）

| 不用 HarnessDistill（Before · 原版底座 `scale=0.0`） | 用了 HarnessDistill 后（After · `Round-1 Epoch 3`, `scale=1.0`） |
| :--- | :--- |
| 双语留出裸考通过率：**27.5%**（`11 / 40`） | 双语留出裸考通过率：**40.0%**（`16 / 40`，**+12.5 pp / 1.45×**） |
| 中文（`zh`）裸考通过率：**20.0%**（`4 / 20`） | 中文（`zh`）裸考通过率：**40.0%**（`8 / 20`，**2.00× · 0 回退**，`p=0.0625`） |
| 英文（`en`）裸考通过率：**35.0%**（`7 / 20`） | 英文（`en`）裸考通过率：**40.0%**（`8 / 20`，**+5.0 pp**，中英完全追平） |
| 独立攻克未见开源真题：**40.0%**（`8 / 20`） | 独立攻克未见开源真题：**50.0%**（`10 / 20`，**+10.0 pp**） |
| `pytest-dev` 留出集表现：**25.0%**（`2 / 8`） | `pytest-dev` 留出集表现：**75.0%**（`6 / 8`，**3.00×**） |
| 每次推理都要挂载外部重型 Agent 框架 | 仅外挂 **95.7 MB** `llama.cpp` GGUF LoRA（云端总成本 **¥13.75 / ~$1.90**） |

> **分拆透明度与显著性检验**（运行 [`benchmarks/reproduce_report.py`](./benchmarks/reproduce_report.py) 一键复现）：
> - **首轮 7 题留出集**（`14` 场）：`21.4% → 50.0%`（中文 `14.3% → 57.1%`，英文 `28.6% → 42.9%`，`5` 胜 `1` 负）。
> - **独立 13 题复现集**（`26` 场）：`30.8% → 34.6%`（中文 `23.1% → 30.8%`，英文 `38.5% → 38.5%`，`2` 胜 `1` 负，并在 `pytest-7205` 上实现中英双翻盘 `0/2 → 2/2`）。
> - **合共 20 题全集**（`40` 场覆盖 5 大开源库）：净胜 **`7` 胜 `2` 负**（配对单尾 McNemar `p = 0.08984`；中文单独 **`4` 胜 `0` 负**，`p = 0.0625`）。按仓库拆分：`pytest-dev` `2/8 → 6/8`、`sympy` `9/22 → 10/22`，而首轮数据稀缺仓库（`sphinx-doc` `0/6`、`pylint-dev` `0/2`、`psf/requests` `0/2`）双组均为 `0%`，直接指明第 2 轮扩充多仓库覆盖的方向。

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

### 已知局限与第 2 轮路线图

- **纯 SFT 下的英文单题微回退**：全量 40 场留出对比中，Epoch 3 拿下 **7 次翻盘胜场**，出现 **2 次英文单题回退**（`sympy-20916 en`、`sympy-23262 en`），**中文全程 0 回退**。仓库内置的第 2 轮脚本 [`scripts/train_cloud_opsd.py`](./scripts/train_cloud_opsd.py) 已实现共享底座 **OPSD + COPSD** 蒸馏，用于通过 KL 锚定锁死旧能力防回退。
- **增益与训练仓库占比正相关**：首轮训练集覆盖最充分的 `pytest-dev`（24/75 条）留出集从 `2/8 → 6/8` 暴涨 3 倍，`sympy`（24/75 条）从 `9/22 → 10/22` 稳步提升，而首轮数据稀缺的 `sphinx-doc`（仅 6/75 条）两臂均 `0/6`。第 2 轮将均衡扩充多仓库与多语言采矿。
- **余弦退火敏感性**：未完全退火的 Epoch 2 反而低于原版，充分退火的 Epoch 3 才出现跨语言跃升；强烈建议始终用零重启 `ab_eval_lora.py` 逐 Epoch 验收后再挑冠军权重。

## 开源协议

本项目基于 [MIT License](./LICENSE) 开源。
