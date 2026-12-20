# Changelog

All notable changes to **HarnessDistill** are documented in this file.
Format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and [Semantic Versioning](https://semver.org/).

## [v0.3.0] — Unreleased

### Added
- **Local 8 GB 3-Tier Offload Training & `tail_prune` 8K Compaction** (`scripts/run_local_v030.sh`, `scripts/run_cloud_round2_gguf.py`): Runs offline LoRA training of `Qwen4-35B-A3B` (`UD-IQ4_XS`) on an 8 GB VRAM laptop (`offload_layers=39`, `host_limit=11GB`, `max_seq_len=8192`, `window_mode=tail_prune`, `lora_r=16`/`alpha=32`, `repo_balance_alpha=0.5`) with per-epoch `qwen4exp` GGUF LoRA export, `flock` `.train.lock`, and `pgrep -x llama-server` guard.
- **Expanded Holdout-30, Django-10 & `blend_50_50` Benchmarks** (`benchmarks/results/round2_holdout_ab_30bug.json`, `benchmarks/reproduce_report.py`):
  - Fresh `Django-10` (20 paired trials): Base `12/20 (60.0%)` | `R1-ep3` `14/20 (70.0%, 9/10 bugs)` | `R2-ep3` `11/20 (55.0%, 7/10 bugs)`.
  - Combined `Holdout-30` (60 paired trials): Base `23/60 (38.3%, 3/6 repos)` | `R1-ep3` `30/60 (50.0%, 12W/5L, 1s p=0.07173, zh 16/30 7W/1L p=0.03516)` | `R2-ep3` `28/60 (46.7%, 11W/6L, 1s p=0.16615, 5/6 repos)` | Union Oracle `36/60 (60.0%)`.
  - Static `blend_50_50` (`0.5*R1 + 0.5*R2`, Holdout-20, 40 trials): `15/40 (37.5%, 8W/4L, 1s p=0.19385, 4/5 repos)`, raising 3-LoRA Holdout-20 Union Oracle from `20/40` to `23/40 (57.5%)`.
- **Interactive GitHub Pages Explorer & Social Preview** (`docs/index.html`, `docs/social-preview.{svg,png}`, `scripts/build_showcase.py`, `.github/workflows/pages.yml`): Zero-external-CDN bilingual (`EN / 中文`) benchmark explorer, Cost/VRAM simulator, 8-stage pipeline walkthrough, and 1-click copy hub.
- **Zero-Friction Onboarding & MCP Expansion**: Added `harness-distill quickstart`, `doctor --offline`, `vram-plan`, `mcp --list-tools`, expanded MCP tools (`hd_quickstart`, `hd_vram_plan`, `hd_task_matrix`), `.devcontainer/devcontainer.json`, and `notebooks/harness_distill_quickstart.ipynb`.
- **Community & Launch Infrastructure**: Added `CHANGELOG.md`, `CITATION.cff`, `CODE_OF_CONDUCT.md`, `.github/ISSUE_TEMPLATE/{community_eval,new_recipe,bug_report}.yml`, `.github/PULL_REQUEST_TEMPLATE.md`, `docs/LAUNCH_KIT.md`, and gated `.github/workflows/publish-pypi.yml`.

### Fixed
- **CI Silent No-Op & CLI `--json` Override**: Switched CI and docs from `python tests/test_offline_pipeline.py` (which executed 0 tests) to `pytest -v`, and fixed argparse subparser `--json` overwriting the top-level flag.
- **Process Guard Precision**: Switched `scripts/run_local_v030.sh` from broad matching to `pgrep -x llama-server`.
- **Saboteur Pytest Bootstrap & xhigh `max_tokens`**: Improved synthetic bug generation bootstrap in `scripts/saboteur_generate.py` and raised `xhigh` token budget in `scripts/compress_thinking.py`.
- **Statistical Precision in Docs**: Corrected `README.zh-CN.md` to accurately distinguish overall `Holdout-30` exact McNemar `p` values (`0.07173` / `0.16615`) from the statistically significant `zh` subsets (`p=0.03125` on Holdout-20 `R2`, `p=0.03516` on Holdout-30 `R1`).

## [v0.2.0] — 2026-12-17

### Added
- **Round-2 True RSI Results (`133` trajectories, `45` bugs, `< ¥20 / ~USD 2.50` cloud run)**: Holdout-20 (`en+zh`, 40 paired trials) rose `11/40 (27.5%) → 16/40 (40.0%) → 17/40 (42.5%, +15.0 pp / 1.55×, 1s p=0.073)`; Chinese naked pass rate rose `4/20 (20.0%) → 8/20 (40.0%) → 9/20 (45.0%, 5W/0L, 1s p=0.03125)`; distinct repos solved doubled `2/5 → 4/5` (`requests` and `sphinx` unlocked).
- **Double-Helix & Liquid LoRA Toolkit**:
  - Counterfactual fork recovery (`scripts/build_fork_dataset.py`).
  - Thinking-budget compression (`scripts/compress_thinking.py`).
  - Dynamic funnel (`--v2-funnel`) with `L2.5` meta-protocols (`repro_first`, `three_hypotheses`, `meta_custom`) and `L3` representation rotations (`invariant`, `pseudocode`, `socratic`).
  - Offline adversarial bug-planter (`scripts/saboteur_generate.py`).
  - Deep sanitizer & path redaction (`scripts/sanitize_and_pack.py --strip-benchmark-meta --redact-paths`).
  - Modular trainer (`--module-group`, `--repo-balance-alpha`, `ce_loss`/`l2_loss` logging) and multi-LoRA evaluator (`--arm-specs`, `--probe-swap-latency`).

## [v0.1.0] — 2026-12-16

### Added
- Initial open-source release of **HarnessDistill** (`MIT`).
- **3-Stage Hermetic Cascade Funnel, Shell-Stripping Cross-Lingual Distillation & 40K GGUF-Packed LoRA Pipeline** across 6 coding-agent harnesses (`direct_react`, `Claude Code`, `Codex`, `Pi`, `OpenCode`, `DeepSeek Harness`) and 4 languages (`en`, `zh`, `ja`, `ru`).
- **Exact `Qwen4` (`qwen4exp`) GGUF LoRA Exporter** (`440/440` F16 tensors, `95.7 MB` at `r=32`, algebraically exact fused `attn_qkv_gate` block-diagonal math).
- **Round-1 Results (`75` trajectories, `25` bugs, `¥13.75 / ~$1.90` on 1× RTX PRO 6000D)**: Holdout-20 rose `11/40 (27.5%) → 16/40 (40.0%, 7W/2L, 1s p=0.08984)`; `zh` rose `4/20 (20.0%) → 8/20 (40.0%, 4W/0L, 1s p=0.06250)`.
- CLI (`harness-distill`), stdio MCP server (`hd_doctor`, `hd_benchmarks`, `hd_export_qwen4_gguf`), Agent Skill (`skills/harness-distill/SKILL.md`), and offline hermetic test suite.
