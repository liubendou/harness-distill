# Contributing to HarnessDistill

Thank you for your interest in contributing to **HarnessDistill**!

## Development Setup

```bash
git clone https://github.com/liubendou/harness-distill.git
cd harness-distill
pip install -e ".[dev]"
python tests/test_offline_pipeline.py
```

## Key Guidelines

1. **Zero Data Leakage**: Every evaluation sandbox must be hermetically sealed via single-commit `git archive` + fresh `git init` so agents cannot inspect future commits.
2. **Privilege Sanitization**: Any new distillation pass must run `scripts/sanitize_and_pack.py` and confirm `remaining_leaks_after_clean == 0`.
3. **CLI Compatibility**: All public CLI commands must support `--json` structured output and `-y` / `--yes` non-interactive flags.
4. **Update Docs & Skills**: If you add or change CLI flags or harness adapters, update `README.md`, `AGENTS.md`, and `skills/harness-distill/SKILL.md` in the same PR.

## High-Impact PR Ideas

- Adding new agent harness adapters (e.g., Aider, Cline, Roo Code, Goose).
- Extending the `qwen4exp` GGUF LoRA exporter to additional hybrid SSM/MoE architectures.
- Running Round-2 OPSD+COPSD (`scripts/train_cloud_opsd.py`) on additional open-weights models and submitting reproducible benchmark reports to `benchmarks/results/`.
