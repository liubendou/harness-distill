# Security Policy

## Sandbox Isolation & Threat Model

HarnessDistill executes untrusted LLM-generated shell commands and test suites during bug harvesting and evaluation.

- **Hermetic Git Isolation**: Sandboxes are created via `git archive <base_commit> | tar -x` followed by a fresh single-commit `git init`, preventing both git-history reward hacking and accidental writes to parent repositories.
- **Path Traversal Prevention**: Built-in `direct_react` file tools (`read_file`, `edit_file`, `list_files`) resolve and enforce strict containment inside the active sandbox workdir.
- **No Credential Exposure**: Local `config.local.json`, API keys, session traces, and raw model weights are excluded via `.gitignore`.
- **Recommendation**: For untrusted repositories or continuous overnight runs, execute HarnessDistill inside a rootless container or dedicated unprivileged OS user with network egress restricted.

## Reporting a Vulnerability

Please report security issues privately via GitHub Security Advisories rather than opening a public issue.
