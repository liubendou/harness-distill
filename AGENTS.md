# AGENTS.md

## Common Commands (Non-Interactive)
- Editable install: `pip install -e ".[dev]"`
- Environment & harness doctor: `harness-distill doctor --json`
- Offline hermetic unit tests: `python tests/test_offline_pipeline.py`
- Reproducible benchmark report: `harness-distill benchmarks --json`
- Export Qwen4 (`qwen4exp`) PEFT LoRA to GGUF: `harness-distill export-gguf --adapter-dir <dir> --output-dir <out> --json`
- Sanitize & redact distilled trajectories: `python scripts/sanitize_and_pack.py --input-gold runs/round2_swebench/round2_combined_gold.jsonl --output-gold runs/round2_swebench/round2_v2_clean_gold.jsonl --strip-benchmark-meta --redact-paths --no-pack`
- Extract/generate counterfactual fork recoveries: `python scripts/build_fork_dataset.py --extract-only` (then `--generate`)
- Run zero-restart local A/B holdout eval (single or blended LoRA recipes): `python scripts/ab_eval_lora.py --tasks data/tasks/eval_holdout_20.jsonl --languages en,zh --all-lora-ids 0,1,2,3 --arm-specs r2_ep3=3:1.0`

## Repository Map
- `rsi_lab/`: Core Python package (`config.py`, `sandbox.py`, `harnesses.py`, `funnel.py`, `distiller.py`, `translator.py`, `llm_client.py`, `cli.py`).
- `scripts/`: End-to-end orchestration (`run_round1_local.py --v2-funnel`), cloud GGUF-packed LoRA training (`run_cloud_round1_gguf.py`, `run_cloud_round2_gguf.py` with `--module-group`, `train_mask`, `--repo-balance-alpha`), counterfactual fork recovery (`build_fork_dataset.py`), thinking compression (`compress_thinking.py`), offline adversarial bug-planter (`saboteur_generate.py`), OPSD+COPSD (`train_cloud_opsd.py`), dataset sanitization/redaction (`sanitize_and_pack.py`), and multi-LoRA hot-swap A/B evaluation (`ab_eval_lora.py`).
- `benchmarks/`: Reproducible statistical reports (`reproduce_report.py`) and archived Round-1 JSON results (`benchmarks/results/`).
- `skills/harness-distill/SKILL.md`: Agent Skill package for `npx skills add`.
- `docs/`: Quickstart guide and standalone `qwen4exp` GGUF LoRA export technical specification.
- `tests/`: Zero-GPU hermetic offline tests verifying anti-cheating sandboxes, funnel/distillation mocks, and dry-run trainers.

## Engineering Guardrails
- Keep `rsi_lab/cli.py` commands compatible with `--json` structured output and `-y` / `--yes` non-interactive flags.
- Never commit personal paths, raw `.gguf` / `.safetensors` weights, or unverified traces under `data/` or `runs/`.
- When modifying CLI options, harness adapters, or GGUF export mappings, update `README.md`, `skills/harness-distill/SKILL.md`, and `tests/test_offline_pipeline.py` in the same change.
