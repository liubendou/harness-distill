# Contributing to HarnessDistill

Thank you for your interest in contributing to **HarnessDistill**! You do **not** need an H100 cluster to make a high-impact contribution.

## Quick Setup (Zero GPU Required)

```bash
git clone https://github.com/liubendou/harness-distill.git
cd harness-distill
pip install -e ".[dev]"
harness-distill doctor --offline --json
pytest -v
```

Prefer zero local setup? Click **Open in Codespaces** or **Open in Google Colab** from the [README](./README.md).

## 3-Rung Low-Friction Participation Ladder

### Rung 1 — No Cloud GPU Needed (10–20 min · Best First Contribution)
- **Test the 95.7 MB GGUF LoRA on your own repo** (`v0.2.0` Round-2 or `v0.1.0` Round-1) using `llama-server` and submit paired Base vs LoRA results (wins **and** regressions!) via the [Community Eval issue template](.github/ISSUE_TEMPLATE/community_eval.yml) or a PR adding a sanitized report under `benchmarks/results/`.
- **Reproduce & inspect** our numbers with `harness-distill benchmarks` and explore task-level outcomes in the [Interactive Explorer](https://liubendou.github.io/harness-distill/).

### Rung 2 — Recipes, Mutations & Translations (`good first issue`)
- Add a **Saboteur mutation** rule in `scripts/saboteur_generate.py` to generate tougher offline synthetic `PASS→FAIL` bugs from any local git repo.
- Propose an **L2.5 meta-protocol** or **L3 language / representation rotation** (e.g., `de`, `fr`, `ko`, `es`, AST/diff-sketch prompts).
- Improve bilingual docs (`README.zh-CN.md`), add a small offline unit test, or open a [New Recipe issue](.github/ISSUE_TEMPLATE/new_recipe.yml).

### Rung 3 — Systems, Harnesses & Architectures
- Add new coding-agent harness adapters (e.g., Aider, Cline, Roo Code, Goose) under `rsi_lab/harnesses.py` and `runtime_configs/`.
- Extend the `qwen4exp` GGUF LoRA exporter to additional hybrid SSM/MoE architectures.
- Run local **8 GB 3-tier offload** (`scripts/run_local_v030.sh`) or cloud OPSD+COPSD (`scripts/train_cloud_opsd.py`) on additional open-weights models and share reproducible benchmark JSONs.

## Engineering & Integrity Guardrails

1. **Zero Data Leakage**: Every evaluation sandbox must be hermetically sealed via single-commit `git archive` + fresh `git init` so agents cannot inspect future commits.
2. **Privilege Sanitization**: Any new distillation pass must run `scripts/sanitize_and_pack.py --strip-benchmark-meta --redact-paths` and confirm `remaining_leaks_after_clean == 0`.
3. **Statistical Honesty**: Report exact paired McNemar 1-sided and 2-sided `p` values, discordant wins/regressions, and disclose any seeded rows, API errors, or anti-cheating triggers. Never claim `p < 0.05` on slices where it does not hold.
4. **CLI & MCP Compatibility**: All public CLI commands must support `--json` (in either top-level or subcommand position) and `-y` / `--yes` non-interactive flags.
5. **Sync Docs & Skills**: If you add or change CLI flags, MCP tools, or benchmark JSONs, update `README.md`, `README.zh-CN.md`, `AGENTS.md`, `skills/harness-distill/SKILL.md`, and run `python3 scripts/build_showcase.py` in the same PR.

## Community Standards

Please review our [Code of Conduct](./CODE_OF_CONDUCT.md) and [Security Policy](./SECURITY.md).
