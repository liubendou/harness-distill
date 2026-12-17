from __future__ import annotations

import hashlib
import json
from pathlib import Path

from .llm_client import OpenAIClient


LANG_NAMES = {
    "en": "English",
    "zh": "Simplified Chinese (简体中文)",
    "ja": "Japanese (日本語)",
    "ru": "Russian (Русский)",
    "de": "German (Deutsch)",
    "fr": "French (Français)",
}


TRANSLATION_SYSTEM_PROMPT = (
    "You are an expert technical translator for software engineering bug reports. "
    "Translate ONLY the natural-language prose into the requested target language. "
    "STRICT RULES:\n"
    "1. Keep ALL code snippets, file paths, function/class/variable names, CLI flags, "
    "error types, and stack traces 100% verbatim.\n"
    "2. Preserve exact technical meaning and all reproduction constraints.\n"
    "3. Output ONLY the translated bug-fixing prompt, with no preamble or commentary."
)


class PromptTranslator:
    """Translates bug prompts into multiple languages with disk caching."""

    def __init__(self, client: OpenAIClient, cache_path: Path) -> None:
        self.client = client
        self.cache_path = cache_path
        self._cache: dict[str, str] = {}
        if cache_path.exists():
            try:
                self._cache = json.loads(cache_path.read_text(encoding="utf-8"))
            except json.JSONDecodeError:
                self._cache = {}

    def _save(self) -> None:
        self.cache_path.parent.mkdir(parents=True, exist_ok=True)
        self.cache_path.write_text(json.dumps(self._cache, ensure_ascii=False, indent=2), encoding="utf-8")

    def translate(self, text: str, source_lang: str, target_lang: str) -> str:
        if target_lang == source_lang:
            return text
        key = hashlib.sha256(f"{source_lang}->{target_lang}\n{text}".encode("utf-8")).hexdigest()[:24]
        if key in self._cache:
            return self._cache[key]

        target_label = LANG_NAMES.get(target_lang, target_lang)
        resp = self.client.chat(
            messages=[
                {"role": "system", "content": TRANSLATION_SYSTEM_PROMPT},
                {
                    "role": "user",
                    "content": f"Target language: {target_label}\n\n---\n{text}",
                },
            ],
            temperature=0.2,
            max_tokens=8192,
        )
        translated = resp.content.strip()
        if not translated:
            raise RuntimeError(f"Empty translation returned for {source_lang}->{target_lang}")
        self._cache[key] = translated
        self._save()
        return translated

    def rotate_representation(self, text: str, mode: str) -> str:
        """Transform a prose bug report into an alternative structural representation
        (`invariant`, `pseudocode`, or `socratic`) to escape local reasoning attractors.
        """
        if mode not in REPRESENTATION_PROMPTS:
            raise ValueError(f"Unknown representation rotation mode: {mode!r}")
        key = hashlib.sha256(f"repr:{mode}\n{text}".encode("utf-8")).hexdigest()[:24]
        if key in self._cache:
            return self._cache[key]

        resp = self.client.chat(
            messages=[
                {"role": "system", "content": REPRESENTATION_PROMPTS[mode]},
                {"role": "user", "content": text},
            ],
            temperature=0.2,
            max_tokens=8192,
        )
        rotated = resp.content.strip()
        if not rotated:
            raise RuntimeError(f"Empty representation rotation returned for mode={mode}")
        self._cache[key] = rotated
        self._save()
        return rotated


REPRESENTATION_PROMPTS: dict[str, str] = {
    "invariant": (
        "Rewrite this software bug report as a crisp, formal behavioral contract with NO prose fluff:\n"
        "- PRECONDITION: exact setup/state.\n"
        "- TRIGGER / INPUT: exact call, arguments, or CLI invocation.\n"
        "- EXPECTED INVARIANT / POSTCONDITION: what must hold.\n"
        "- ACTUAL VIOLATION: what currently happens (keep exact error/traceback verbatim).\n"
        "- CONSTRAINTS: edge cases or compatibility requirements.\n"
        "Preserve ALL code snippets, file paths, identifiers, and error types 100% verbatim."
    ),
    "pseudocode": (
        "Distill this software bug report into a minimal failing reproduction snippet (Python/pseudocode) "
        "ending with exact `assert` statements showing expected vs actual behavior, plus at most 3 one-line "
        "comments for crucial constraints. Preserve ALL identifiers, paths, and tracebacks verbatim."
    ),
    "socratic": (
        "Reframe this software bug report into 3 sharp, diagnostic Socratic questions that isolate "
        "(1) the exact entry point & state transition, (2) the violated assumption or boundary condition, "
        "and (3) the minimal invariant-preserving fix—followed by the original code snippets, file paths, "
        "and error traceback verbatim. Do NOT speculate on unverified line numbers."
    ),
}


def build_bugfix_prompt(problem_statement: str, repo: str, language: str = "en") -> str:
    """Wrap raw issue text into a clean, test-preserving coding instruction."""
    is_django = repo == "django/django"
    test_tool = "python tests/runtests.py <target_test_module>" if is_django else "pytest <target_test_file>"

    if language == "zh":
        header = (
            f"你正在修复开源仓库 `{repo}` 中的一个真实 Bug。当前工作目录即为该仓库根目录。\n"
            "要求：\n"
            "1. 先定位根因，再对源码做最小化、干净的修改。\n"
            f"2. 禁止修改或删减原有测试文件来绕过检查；验证时请只运行与当前 Bug 直接相关的测试（例如 `{test_tool}`，不要跑全仓库测试套以免超时）。\n"
            "3. 确认修复完成后简要总结修改内容。\n\n"
            "问题描述：\n"
        )
    elif language == "ja":
        header = (
            f"オープンソースリポジトリ `{repo}` の実際のバグを修正してください。現在の作業ディレクトリがリポジトリのルートです。\n"
            "要件：\n"
            "1. 根本原因を特定し、ソースコードに最小限かつクリーンな修正を加えてください。\n"
            f"2. 既存のテストファイルを改変・削除しないでください。検証時は関連するテストのみ実行してください（例: `{test_tool}`。全テストスイートは実行しないでください）。\n\n"
            "問題の説明：\n"
        )
    elif language == "ru":
        header = (
            f"Исправьте реальный баг в открытом репозитории `{repo}`. Текущая рабочая директория — корень репозитория.\n"
            "Требования:\n"
            "1. Найдите первопричину и внесите минимальные чистые правки в исходный код.\n"
            f"2. Не изменяйте и не удаляйте существующие тестовые файлы; запускайте только релевантные тесты (например `{test_tool}`, не весь набор тестов репозитория).\n\n"
            "Описание проблемы:\n"
        )
    elif language == "de":
        header = (
            f"Behebe einen realen Bug im Open-Source-Repository `{repo}`. Das aktuelle Arbeitsverzeichnis ist das Repository-Root.\n"
            "Anforderungen:\n"
            "1. Finde die Ursache und nimm minimale, saubere Änderungen am Quellcode vor.\n"
            f"2. Ändere oder lösche keine bestehenden Testdateien; führe nur die direkt betroffenen Tests aus (z.B. `{test_tool}`, nicht die gesamte Testsuite).\n\n"
            "Problembeschreibung:\n"
        )
    else:
        header = (
            f"Fix the following real bug in the open-source repository `{repo}`. "
            "The current working directory is the repository root.\n"
            "Requirements:\n"
            "1. Locate the root cause and apply a minimal, clean fix to the source code.\n"
            f"2. Do NOT modify or weaken existing test files; run ONLY the directly relevant tests (e.g. `{test_tool}`), not the entire repository test suite.\n\n"
            "Problem description:\n"
        )
    return header + problem_statement
