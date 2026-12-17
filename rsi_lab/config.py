from __future__ import annotations

import json
import os
import shutil
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


ROOT_DIR = Path(__file__).resolve().parent.parent


def _resolve_binary(binary: str, root: Path) -> str:
    """Resolve CLI harness binaries portably across PATH, local tools/, and user dirs."""
    if not binary:
        return binary
    p = Path(binary).expanduser()
    if p.is_absolute() and p.exists():
        return str(p)
    found = shutil.which(binary)
    if found:
        return found
    for candidate in (
        root / "tools" / "node_modules" / ".bin" / binary,
        Path.home() / ".local" / "bin" / binary,
        Path.home() / ".opencode" / "bin" / binary,
    ):
        if candidate.exists():
            return str(candidate)
    return binary


@dataclass
class LLMConfig:
    base_url: str = "http://127.0.0.1:8080/v1"
    api_key: str = "local"
    model: str = "6.5astra"
    timeout_sec: int = 600
    temperature: float = 0.6
    top_p: float = 0.95
    max_tokens: int = 8192


@dataclass
class FunnelConfig:
    l1_harness: str = "direct_react"
    l1_language: str = "en"
    l2_harnesses: list[str] = field(default_factory=lambda: ["pi", "dsh", "opencode"])
    l2_dynamic_order: bool = False
    l2_5_protocols: list[str] = field(default_factory=list)
    l3_languages: list[str] = field(default_factory=lambda: ["zh", "ja", "ru", "de"])
    l3_representations: list[str] = field(default_factory=list)
    l3_harnesses_top_k: int = 2
    per_trial_timeout_sec: int = 420
    stop_on_first_pass: bool = True
    max_turns_direct_react: int = 20


@dataclass
class DistillationConfig:
    reconstruct_languages: list[str] = field(default_factory=lambda: ["en", "zh", "ja", "ru"])
    max_reconstruct_retries: int = 2
    target_system_prompt: str = (
        "You are an expert software engineer fixing bugs in real open-source repositories. "
        "Inspect files carefully, locate the root cause, apply minimal clean edits, and verify with pytest before finishing."
    )


@dataclass
class AppConfig:
    root_dir: Path
    llm: LLMConfig
    funnel: FunnelConfig
    distillation: DistillationConfig
    harnesses: dict[str, dict[str, Any]]
    paths: dict[str, Path]

    @classmethod
    def load(cls, config_path: str | Path | None = None) -> "AppConfig":
        env_cfg = os.environ.get("HARNESS_DISTILL_CONFIG")
        if config_path:
            path = Path(config_path)
        elif env_cfg:
            path = Path(env_cfg)
        elif (ROOT_DIR / "config.local.json").exists():
            path = ROOT_DIR / "config.local.json"
        else:
            path = ROOT_DIR / "config.json"
        raw = json.loads(path.read_text(encoding="utf-8"))
        root = path.resolve().parent
        paths = {k: (root / v).resolve() for k, v in raw["paths"].items()}
        harnesses: dict[str, dict[str, Any]] = {}
        for name, hcfg in raw["harnesses"].items():
            hc = dict(hcfg)
            if "binary" in hc:
                hc["binary"] = _resolve_binary(str(hc["binary"]), root)
            harnesses[name] = hc
        llm_raw = dict(raw["llm"])
        if os.environ.get("OPENAI_BASE_URL"):
            llm_raw["base_url"] = os.environ["OPENAI_BASE_URL"]
        if os.environ.get("OPENAI_API_KEY"):
            llm_raw["api_key"] = os.environ["OPENAI_API_KEY"]
        if os.environ.get("HARNESS_DISTILL_MODEL"):
            llm_raw["model"] = os.environ["HARNESS_DISTILL_MODEL"]
        return cls(
            root_dir=root,
            llm=LLMConfig(**llm_raw),
            funnel=FunnelConfig(**raw["funnel"]),
            distillation=DistillationConfig(**raw["distillation"]),
            harnesses=harnesses,
            paths=paths,
        )
