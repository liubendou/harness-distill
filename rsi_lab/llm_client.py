from __future__ import annotations

import json
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from typing import Any

from .config import LLMConfig


@dataclass
class LLMResponse:
    content: str
    reasoning_content: str
    tool_calls: list[dict[str, Any]]
    raw: dict[str, Any]
    usage: dict[str, Any]


class OpenAIClient:
    """Zero-dependency OpenAI-compatible HTTP client for local llama-server (127.0.0.1:8080)."""

    def __init__(self, cfg: LLMConfig) -> None:
        self.cfg = cfg

    def health_check(self) -> dict[str, Any]:
        url = self.cfg.base_url.rstrip("/") + "/models"
        req = urllib.request.Request(
            url,
            headers={"Authorization": f"Bearer {self.cfg.api_key}"},
            method="GET",
        )
        with urllib.request.urlopen(req, timeout=10) as resp:
            return json.loads(resp.read().decode("utf-8"))

    def set_lora_adapters(self, adapters: list[dict[str, Any]]) -> dict[str, Any]:
        """Hot-swap LoRA scales on llama-server without restart via POST /lora-adapters."""
        root_url = self.cfg.base_url.rstrip("/")
        if root_url.endswith("/v1"):
            root_url = root_url[:-3]
        url = root_url + "/lora-adapters"
        body = json.dumps(adapters).encode("utf-8")
        req = urllib.request.Request(
            url,
            data=body,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=30) as resp:
            raw = resp.read().decode("utf-8")
            return json.loads(raw) if raw.strip() else {"status": "ok"}

    def chat(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
        temperature: float | None = None,
        max_tokens: int | None = None,
        retries: int = 2,
        seed: int | None = None,
    ) -> LLMResponse:
        url = self.cfg.base_url.rstrip("/") + "/chat/completions"
        payload: dict[str, Any] = {
            "model": self.cfg.model,
            "messages": messages,
            "temperature": self.cfg.temperature if temperature is None else temperature,
            "top_p": self.cfg.top_p,
            "max_tokens": self.cfg.max_tokens if max_tokens is None else max_tokens,
        }
        if tools:
            payload["tools"] = tools
            payload["tool_choice"] = "auto"
        if seed is not None:
            payload["seed"] = seed

        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        headers = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {self.cfg.api_key}",
        }

        last_err: Exception | None = None
        for attempt in range(retries + 1):
            try:
                req = urllib.request.Request(url, data=body, headers=headers, method="POST")
                with urllib.request.urlopen(req, timeout=self.cfg.timeout_sec) as resp:
                    data = json.loads(resp.read().decode("utf-8"))
                choice = data["choices"][0]
                msg = choice.get("message", {})
                return LLMResponse(
                    content=msg.get("content") or "",
                    reasoning_content=msg.get("reasoning_content") or "",
                    tool_calls=msg.get("tool_calls") or [],
                    raw=data,
                    usage=data.get("usage") or {},
                )
            except (urllib.error.URLError, urllib.error.HTTPError, TimeoutError, KeyError) as exc:
                last_err = exc
                if attempt < retries:
                    time.sleep(2 * (attempt + 1))
        raise RuntimeError(f"LLM request failed after {retries + 1} attempts: {last_err}")
