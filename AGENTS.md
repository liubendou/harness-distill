# AGENTS.md

## Common Commands (Non-Interactive)
- Editable install: `pip install -e ".[dev]"`
- Zero-GPU onboarding summary: `harness-distill quickstart --json`
- Offline environment & harness doctor (skips port 8080): `harness-distill doctor --offline --json`
- Hardware VRAM & cost estimator: `harness-distill vram-plan --vram-gb 8 --json`
- List stdio MCP tools: `harness-distill mcp --list-tools`
- Offline hermetic unit tests: `pytest -v` (always use `pytest`, NOT `python tests/test_offline_pipeline.py`)
- Lint check: `ruff check rsi_lab benchmarks tests`
- Reproducible benchmark report (R1, R2, Holdout-30, Django-10, `blend_50_50`): `harness-distill benchmarks --json`
- Verify web showcase freshness: `python3 scripts/build_showcase.py --check`
- Export Qwen4 (`qwen4exp`) PEFT LoRA to GGUF: `harness-distill export-gguf --adapter-dir <dir> --output-dir <out> --json`
- Local 8 GB 3-tier offload offline training (`tail_prune` 8K, `offload_layers=39`): `bash scripts/run_local_v030.sh`
- Sanitize & redact distilled trajectories: `python scripts/sanitize_and_pack.py --input-gold runs/round2_swebench/round2_combined_gold.jsonl --output-gold runs/round2_swebench/round2_v2_clean_gold.jsonl --strip-benchmark-meta --redact-paths --no-pack`
- Extract/generate counterfactual fork recoveries: `python scripts/build_fork_dataset.py --extract-only` (then `--generate`)
- Run zero-restart local A/B holdout eval (single or blended LoRA recipes): `python scripts/ab_eval_lora.py --tasks data/tasks/eval_holdout_20.jsonl --languages en,zh --all-lora-ids 0,1,2,3 --arm-specs r2_ep3=3:1.0`

## Repository Map
- `rsi_lab/`: Core Python package (`__init__.py`, `config.py`, `sandbox.py`, `harnesses.py`, `funnel.py`, `distiller.py`, `translator.py`, `llm_client.py`, `mcp_server.py`, `cli.py`).
- `scripts/`: End-to-end orchestration (`run_round1_local.py --v2-funnel`), cloud GGUF-packed LoRA training (`run_cloud_round1_gguf.py`, `run_cloud_round2_gguf.py` with `--module-group`, `train_mask`, `--repo-balance-alpha`, `--window-mode tail_prune`, `--offload-layers`), **local 8 GB 3-tier offload launcher** (`run_local_v030.sh`), counterfactual fork recovery (`build_fork_dataset.py`), thinking compression (`compress_thinking.py`), offline adversarial bug-planter (`saboteur_generate.py`), OPSD+COPSD (`train_cloud_opsd.py`), dataset sanitization/redaction (`sanitize_and_pack.py`), multi-LoRA hot-swap A/B evaluation (`ab_eval_lora.py`), and static showcase generator (`build_showcase.py`).
- `benchmarks/`: Reproducible statistical reports (`reproduce_report.py`), complete Round-1/Round-2/Holdout-30/`blend_50_50` docs (`README.md`), and archived JSON results (`benchmarks/results/`).
- `docs/`: Interactive GitHub Pages Explorer (`index.html`), social preview (`social-preview.{svg,png}`), `quickstart.md`, `qwen4_gguf_lora_export.md`, and `LAUNCH_KIT.md`.
- `.devcontainer/` & `notebooks/`: Zero-install GitHub Codespaces and Google Colab quickstart.
- `skills/harness-distill/SKILL.md`: Agent Skill package for `npx skills add`.
- `tests/`: Zero-GPU hermetic offline tests (`test_offline_pipeline.py`, `test_mcp_and_cli.py`, `test_showcase_web.py`).

## Engineering Guardrails
- Keep `rsi_lab/cli.py` commands compatible with `--json` (in both top-level and subcommand positions) and `-y` / `--yes` non-interactive flags.
- Never commit personal `/home/<user>` paths, local IPs, raw `.gguf` / `.safetensors` weights, or unverified traces under `data/` or `runs/`.
- When reporting benchmark results, keep exact McNemar `p` values honest — overall Holdout-20/30 totals are `p = 0.07–0.17`; only `zh` subsets cross 1-sided `α = 0.05`.
- When modifying CLI options, MCP tools, harness adapters, or benchmark JSONs, update `README.md`, `README.zh-CN.md`, `skills/harness-distill/SKILL.md`, `docs/index.html` (`python3 scripts/build_showcase.py`), and tests in the same change.
