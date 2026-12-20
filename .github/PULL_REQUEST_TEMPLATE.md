## Summary
<!-- What does this PR change and why? -->

## Type of Change
- [ ] Bug fix / CI / lint
- [ ] Community benchmark eval (`benchmarks/results/*.json`)
- [ ] Low-barrier recipe (L2.5 meta-protocol / L3 rotation / Saboteur mutation)
- [ ] Harness adapter / GGUF exporter / trainer
- [ ] Docs / web showcase / skill update

## Verification Checklist
- [ ] `pytest -v` passes offline (zero GPU required)
- [ ] `ruff check rsi_lab benchmarks tests` is clean (if Python code changed)
- [ ] `python3 scripts/build_showcase.py --check` passes (if `benchmarks/results/` or showcase changed)
- [ ] Zero personal `/home/<user>` paths, local IPs, API keys, or raw `.gguf`/`.safetensors` weights committed
- [ ] If adding a distillation/eval artifact: ran `scripts/sanitize_and_pack.py` (`remaining_leaks_after_clean == 0`) and noted any seeded rows or non-significant `p` values honestly
- [ ] Updated relevant docs (`README.md`, `README.zh-CN.md`, `AGENTS.md`, `skills/harness-distill/SKILL.md`) when CLI flags or MCP tools changed
