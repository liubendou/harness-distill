from __future__ import annotations

import json
import os
import re
import subprocess
import time
from collections.abc import Callable
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from .config import AppConfig
from .llm_client import OpenAIClient


@dataclass
class HarnessRunResult:
    harness: str
    language: str
    success_exit: bool
    duration_sec: float
    turns: int
    raw_trace: str
    messages: list[dict[str, Any]] = field(default_factory=list)
    stderr: str = ""
    error: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


CANONICAL_TOOLS: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "list_files",
            "description": "List files under a relative path in the repository.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "Relative directory path (default '.')"},
                    "max_results": {"type": "integer", "description": "Max files to return (default 100)"},
                },
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "search_code",
            "description": "Search repository files using regex pattern.",
            "parameters": {
                "type": "object",
                "properties": {
                    "pattern": {"type": "string", "description": "Regex or literal string to search for"},
                    "path": {"type": "string", "description": "Relative directory or file path (default '.')"},
                },
                "required": ["pattern"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "read_file",
            "description": "Read a range of lines from a repository file.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "Relative file path"},
                    "start_line": {"type": "integer", "description": "1-based start line (default 1)"},
                    "end_line": {"type": "integer", "description": "1-based inclusive end line (default 200)"},
                },
                "required": ["path"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "edit_file",
            "description": "Replace an exact unique substring in a file.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "Relative file path"},
                    "old_str": {"type": "string", "description": "Exact text to replace"},
                    "new_str": {"type": "string", "description": "Replacement text"},
                },
                "required": ["path", "old_str", "new_str"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "run_shell",
            "description": "Run a shell command (such as pytest) inside the repository root.",
            "parameters": {
                "type": "object",
                "properties": {
                    "command": {"type": "string", "description": "Shell command to execute"},
                },
                "required": ["command"],
            },
        },
    },
]


def _safe_path(workdir: Path, rel_path: str) -> Path:
    target = (workdir / rel_path).resolve()
    root = workdir.resolve()
    if target != root and root not in target.parents:
        raise ValueError(f"Path escapes repository workdir: {rel_path}")
    return target


def _build_workdir_env(workdir: Path, python_bin: str | None = None) -> dict[str, str]:
    env = os.environ.copy()
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    if python_bin:
        py_dir = str(Path(python_bin).resolve().parent)
        env["PATH"] = f"{py_dir}:{env.get('PATH', '')}"
    py_paths = []
    if (workdir / "src").is_dir():
        py_paths.append(str(workdir / "src"))
    py_paths.append(str(workdir))
    if env.get("PYTHONPATH"):
        py_paths.append(env["PYTHONPATH"])
    env["PYTHONPATH"] = ":".join(py_paths)
    return env


def _exec_canonical_tool(workdir: Path, name: str, args: dict[str, Any], python_bin: str | None = None) -> str:
    try:
        if name == "list_files":
            base = _safe_path(workdir, args.get("path") or ".")
            max_results = int(args.get("max_results") or 100)
            results: list[str] = []
            for p in sorted(base.rglob("*")):
                if ".git" in p.parts or "__pycache__" in p.parts:
                    continue
                if p.is_file():
                    results.append(str(p.relative_to(workdir)))
                    if len(results) >= max_results:
                        break
            return "\n".join(results) if results else "(no files found)"

        if name == "search_code":
            pattern = args["pattern"]
            base = _safe_path(workdir, args.get("path") or ".")
            regex = re.compile(pattern)
            matches: list[str] = []
            files = [base] if base.is_file() else sorted(base.rglob("*"))
            for p in files:
                if not p.is_file() or ".git" in p.parts or "__pycache__" in p.parts:
                    continue
                try:
                    text = p.read_text(encoding="utf-8", errors="ignore")
                except OSError:
                    continue
                for idx, line in enumerate(text.splitlines(), 1):
                    if regex.search(line):
                        matches.append(f"{p.relative_to(workdir)}:{idx}: {line[:200]}")
                        if len(matches) >= 80:
                            return "\n".join(matches) + "\n...(truncated)"
            return "\n".join(matches) if matches else "(no matches)"

        if name == "read_file":
            p = _safe_path(workdir, args["path"])
            lines = p.read_text(encoding="utf-8", errors="replace").splitlines()
            start = max(1, int(args.get("start_line") or 1))
            end = min(len(lines), int(args.get("end_line") or (start + 199)))
            numbered = [f"{i}: {lines[i - 1]}" for i in range(start, end + 1)]
            return "\n".join(numbered) if numbered else "(empty range)"

        if name == "edit_file":
            p = _safe_path(workdir, args["path"])
            content = p.read_text(encoding="utf-8")
            old_str = args["old_str"]
            new_str = args["new_str"]
            count = content.count(old_str)
            if count == 0:
                return "ERROR: old_str not found in file."
            if count > 1:
                return f"ERROR: old_str matched {count} times; provide more surrounding context."
            p.write_text(content.replace(old_str, new_str, 1), encoding="utf-8")
            return f"OK: updated {args['path']}."

        if name == "run_shell":
            cmd = args["command"]
            env = _build_workdir_env(workdir, python_bin)
            res = subprocess.run(
                cmd,
                shell=True,
                check=False,
                cwd=str(workdir),
                env=env,
                capture_output=True,
                text=True,
                timeout=60,
            )
            out = (res.stdout + "\n" + res.stderr).strip()
            if len(out) > 6000:
                out = out[:3000] + "\n...(truncated)...\n" + out[-2500:]
            return f"exit_code={res.returncode}\n{out}"

        return f"ERROR: unknown tool '{name}'"
    except Exception as exc:  # noqa: BLE001 - surface tool execution failures back to agent loop
        return f"ERROR executing {name}: {exc}"


def run_direct_react(
    cfg: AppConfig,
    client: OpenAIClient,
    workdir: Path,
    prompt: str,
    language: str,
    system_prompt: str | None = None,
    max_turns: int | None = None,
    python_bin: str | None = None,
    temperature: float | None = None,
    seed: int | None = None,
    initial_messages: list[dict[str, Any]] | None = None,
    lora_router: Callable[[int, str, int], list[dict[str, Any]] | None] | None = None,
) -> HarnessRunResult:
    """Built-in canonical OpenAI tool-calling loop.

    Used both as the L1 lightweight baseline and as the clean unified format
    target during Shell-Stripping Reconstruction (and fork-recovery continuation).
    """
    t0 = time.monotonic()
    if initial_messages is not None:
        messages = [dict(m) for m in initial_messages]
    else:
        sys_msg = system_prompt or cfg.distillation.target_system_prompt
        messages = [
            {"role": "system", "content": sys_msg},
            {"role": "user", "content": prompt},
        ]
    limit = max_turns or cfg.funnel.max_turns_direct_react
    turns = 0
    error = ""
    phase = "explore"
    consec_shell_fails = 0
    last_adapters: list[dict[str, Any]] | None = None

    try:
        for turn in range(1, limit + 1):
            turns = turn
            if lora_router is not None:
                desired = lora_router(turn, phase, consec_shell_fails)
                if desired is not None and desired != last_adapters:
                    client.set_lora_adapters(desired)
                    last_adapters = desired

            chat_kwargs: dict[str, Any] = {"messages": messages, "tools": CANONICAL_TOOLS}
            if temperature is not None:
                chat_kwargs["temperature"] = temperature
            if seed is not None:
                chat_kwargs["seed"] = seed
            resp = client.chat(**chat_kwargs)
            assistant_msg: dict[str, Any] = {"role": "assistant", "content": resp.content}
            if resp.reasoning_content:
                assistant_msg["reasoning_content"] = resp.reasoning_content
            if resp.tool_calls:
                assistant_msg["tool_calls"] = resp.tool_calls
            messages.append(assistant_msg)

            if not resp.tool_calls:
                break

            for tc in resp.tool_calls:
                fn = tc.get("function", {})
                fn_name = fn.get("name", "")
                raw_args = fn.get("arguments", "{}")
                try:
                    parsed_args = json.loads(raw_args) if isinstance(raw_args, str) else raw_args
                except json.JSONDecodeError:
                    parsed_args = {}
                tool_out = _exec_canonical_tool(workdir, fn_name, parsed_args, python_bin=python_bin)
                if fn_name == "edit_file" and tool_out.startswith("OK:"):
                    phase = "edit"
                    consec_shell_fails = 0
                elif fn_name == "run_shell":
                    if tool_out.startswith("exit_code=0"):
                        consec_shell_fails = 0
                    else:
                        consec_shell_fails += 1
                        if consec_shell_fails >= 2:
                            phase = "pivot"
                messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": tc.get("id", f"call_{turn}_{fn_name}"),
                        "name": fn_name,
                        "content": tool_out,
                    }
                )
    except Exception as exc:  # noqa: BLE001 - capture agent loop failures in HarnessRunResult
        error = str(exc)

    return HarnessRunResult(
        harness="direct_react",
        language=language,
        success_exit=(error == ""),
        duration_sec=round(time.monotonic() - t0, 2),
        turns=turns,
        raw_trace=json.dumps(messages, ensure_ascii=False),
        messages=messages,
        error=error,
    )


def run_cli_harness(
    cfg: AppConfig,
    harness_name: str,
    workdir: Path,
    prompt: str,
    language: str,
    python_bin: str | None = None,
) -> HarnessRunResult:
    """Invoke an external CLI agent harness (pi / dsh / opencode / codex / claude_code) inside workdir."""
    hcfg = cfg.harnesses[harness_name]
    binary = hcfg["binary"]
    timeout_sec = cfg.funnel.per_trial_timeout_sec
    env = _build_workdir_env(workdir, python_bin)
    env["OPENAI_BASE_URL"] = cfg.llm.base_url
    env["OPENAI_API_KEY"] = cfg.llm.api_key
    env["ASTRA_LOCAL_API_KEY"] = cfg.llm.api_key

    cmd: list[str]
    if harness_name == "pi":
        cmd = [
            binary,
            *hcfg.get("extra_args", ["-p", "--mode", "json", "--no-session", "--offline", "--no-extensions", "--no-mcp"]),
            "--model",
            hcfg.get("model", f"astra/{cfg.llm.model}"),
            prompt,
        ]
    elif harness_name == "dsh":
        patch_path = str((cfg.root_dir / hcfg["patch_file"]).resolve())
        env["DSH_PERMISSION_MODE"] = "danger-full-access"
        env["DSH_TELEMETRY_MODE"] = "OFF"
        # NOTE: `--patch` is a dsh launcher flag and MUST appear BEFORE headless app args (`--json`).
        cmd = [
            binary,
            "--profile",
            "headless",
            "--patch",
            patch_path,
            *hcfg.get("extra_args", ["--json"]),
            prompt,
        ]
    elif harness_name == "opencode":
        cfg_root = (cfg.root_dir / hcfg["config_dir"]).resolve()
        # Isolate XDG dirs so we never pollute user's ~/.config/opencode
        xdg_base = cfg.root_dir / "data" / "opencode_xdg"
        (xdg_base / "config" / "opencode").mkdir(parents=True, exist_ok=True)
        (xdg_base / "data").mkdir(parents=True, exist_ok=True)
        (xdg_base / "state").mkdir(parents=True, exist_ok=True)
        (xdg_base / "cache").mkdir(parents=True, exist_ok=True)
        src_cfg = cfg_root / "opencode.json"
        dst_cfg = xdg_base / "config" / "opencode" / "opencode.json"
        if src_cfg.exists():
            dst_cfg.write_text(src_cfg.read_text(encoding="utf-8"), encoding="utf-8")
        env["XDG_CONFIG_HOME"] = str(xdg_base / "config")
        env["XDG_DATA_HOME"] = str(xdg_base / "data")
        env["XDG_STATE_HOME"] = str(xdg_base / "state")
        env["XDG_CACHE_HOME"] = str(xdg_base / "cache")
        cmd = [
            binary,
            *hcfg.get("extra_args", ["run", "--standalone", "--auto", "--archived", "--format", "json", "--thinking"]),
            "-m",
            hcfg.get("model", f"astra/{cfg.llm.model}"),
            prompt,
        ]
    elif harness_name == "codex":
        # Isolate CODEX_HOME to project runtime_configs/codex so ~/.codex is untouched
        codex_home = cfg.root_dir / "data" / "codex_home"
        codex_home.mkdir(parents=True, exist_ok=True)
        src_toml = (cfg.root_dir / hcfg["config_file"]).resolve()
        if src_toml.exists():
            (codex_home / "config.toml").write_text(src_toml.read_text(encoding="utf-8"), encoding="utf-8")
        env["CODEX_HOME"] = str(codex_home)
        env["ASTRA_LOCAL_API_KEY"] = cfg.llm.api_key
        cmd = [
            binary,
            *hcfg.get("extra_args", ["exec", "--json", "-s", "workspace-write", "--ephemeral", "--skip-git-repo-check"]),
            "-m",
            hcfg.get("model", cfg.llm.model),
            prompt,
        ]
    elif harness_name == "claude_code":
        # Point Claude Code natively at llama-server's built-in /v1/messages endpoint
        root_base = cfg.llm.base_url.rstrip("/")
        root_base = root_base.removesuffix("/v1")
        env["ANTHROPIC_BASE_URL"] = root_base
        env["ANTHROPIC_API_KEY"] = cfg.llm.api_key
        env["ANTHROPIC_AUTH_TOKEN"] = cfg.llm.api_key
        model_id = hcfg.get("model", cfg.llm.model)
        env["ANTHROPIC_MODEL"] = model_id
        env["ANTHROPIC_DEFAULT_SONNET_MODEL"] = model_id
        env["ANTHROPIC_DEFAULT_OPUS_MODEL"] = model_id
        env["ANTHROPIC_DEFAULT_HAIKU_MODEL"] = model_id
        env["CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC"] = "1"
        env["DISABLE_TELEMETRY"] = "1"
        claude_cfg = cfg.root_dir / "data" / "claude_config"
        claude_cfg.mkdir(parents=True, exist_ok=True)
        env["CLAUDE_CONFIG_DIR"] = str(claude_cfg)
        cmd = [
            binary,
            *hcfg.get(
                "extra_args",
                [
                    "--bare",
                    "-p",
                    "--verbose",
                    "--output-format",
                    "stream-json",
                    "--dangerously-skip-permissions",
                    "--no-session-persistence",
                    "--effort",
                    "xhigh",
                ],
            ),
            "--model",
            model_id,
            prompt,
        ]
    else:
        cmd = [binary, *hcfg.get("extra_args", []), prompt]

    t0 = time.monotonic()
    try:
        res = subprocess.run(
            cmd,
            check=False,
            cwd=str(workdir),
            env=env,
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            timeout=timeout_sec,
        )
        raw_out = res.stdout
        turns = max(1, raw_out.count("\n"))
        return HarnessRunResult(
            harness=harness_name,
            language=language,
            success_exit=(res.returncode == 0),
            duration_sec=round(time.monotonic() - t0, 2),
            turns=turns,
            raw_trace=raw_out,
            stderr=res.stderr[-4000:],
            error="" if res.returncode == 0 else f"exit_code={res.returncode}",
        )
    except subprocess.TimeoutExpired as exc:
        raw_out = exc.stdout.decode("utf-8", errors="replace") if isinstance(exc.stdout, bytes) else (exc.stdout or "")
        raw_err = exc.stderr.decode("utf-8", errors="replace") if isinstance(exc.stderr, bytes) else (exc.stderr or "")
        return HarnessRunResult(
            harness=harness_name,
            language=language,
            success_exit=False,
            duration_sec=round(time.monotonic() - t0, 2),
            turns=0,
            raw_trace=raw_out,
            stderr=raw_err[-4000:],
            error=f"timeout after {timeout_sec}s",
        )
    except FileNotFoundError as exc:
        return HarnessRunResult(
            harness=harness_name,
            language=language,
            success_exit=False,
            duration_sec=round(time.monotonic() - t0, 2),
            turns=0,
            raw_trace="",
            error=f"harness binary not found: {exc}",
        )


def run_harness(
    cfg: AppConfig,
    client: OpenAIClient,
    harness_name: str,
    workdir: Path,
    prompt: str,
    language: str,
    python_bin: str | None = None,
) -> HarnessRunResult:
    if harness_name == "direct_react":
        return run_direct_react(cfg, client, workdir, prompt, language, python_bin=python_bin)
    return run_cli_harness(cfg, harness_name, workdir, prompt, language, python_bin=python_bin)
