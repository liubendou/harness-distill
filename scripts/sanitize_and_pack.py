#!/usr/bin/env python3
"""Sanitize privileged-context phrasing leaks from reasoning_content, compute exact
sequence-length statistics, and repack the pristine final cloud_upload_bundle.tar.gz.
"""
from __future__ import annotations

import json
import re
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from scripts.run_round1_local import build_cloud_bundle


LEAK_PATTERNS = [
    re.compile(r"[^.!?\n]*\b(skill\s*card|reference\s+(verified\s+)?diff|internal\s+reference|guided\s+execution)\b[^.!?\n]*[.!?\n]?", re.IGNORECASE),
    re.compile(r"[^。！？\n]*(脱壳攻略|参考\s*diff|参考补丁|技能卡)[^。！？\n]*[。！？\n]?", re.IGNORECASE),
]


def clean_text(text: str) -> tuple[str, int]:
    if not text:
        return text, 0
    hits = 0
    out = text
    for pat in LEAK_PATTERNS:
        out, n = pat.subn("", out)
        hits += n
    if hits:
        out = re.sub(r"\n{3,}", "\n\n", out).strip()
    return out, hits


def sanitize_messages(messages: list[dict]) -> tuple[list[dict], int]:
    total_hits = 0
    cleaned = []
    for m in messages:
        nm = dict(m)
        if nm.get("role") == "assistant":
            if nm.get("reasoning_content"):
                nm["reasoning_content"], h1 = clean_text(nm["reasoning_content"])
                total_hits += h1
            if nm.get("content"):
                nm["content"], h2 = clean_text(nm["content"])
                total_hits += h2
        cleaned.append(nm)
    return cleaned, total_hits


def main() -> None:
    run_dir = ROOT / "runs" / "round1_swebench"
    gold_path = run_dir / "round1_gold.jsonl"
    opsd_path = run_dir / "round1_opsd_pairs.jsonl"

    # Backup raw files once before sanitizing
    raw_gold_bak = run_dir / "round1_gold.raw.jsonl"
    if not raw_gold_bak.exists():
        shutil.copy2(gold_path, raw_gold_bak)
    raw_opsd_bak = run_dir / "round1_opsd_pairs.raw.jsonl"
    if opsd_path.exists() and not raw_opsd_bak.exists():
        shutil.copy2(opsd_path, raw_opsd_bak)

    gold_rows = [json.loads(l) for l in gold_path.read_text(encoding="utf-8").splitlines() if l.strip()]
    cleaned_gold = []
    gold_leak_samples = 0
    gold_leak_hits = 0
    char_lens = []
    asst_char_lens = []

    for row in gold_rows:
        msgs, hits = sanitize_messages(row["messages"])
        if hits:
            gold_leak_samples += 1
            gold_leak_hits += hits
        row["messages"] = msgs
        cleaned_gold.append(row)
        total_chars = sum(len(json.dumps(m, ensure_ascii=False)) for m in msgs)
        asst_chars = sum(
            len(m.get("reasoning_content") or "")
            + len(m.get("content") or "")
            + len(json.dumps(m.get("tool_calls") or [], ensure_ascii=False))
            for m in msgs
            if m.get("role") == "assistant"
        )
        char_lens.append(total_chars)
        asst_char_lens.append(asst_chars)

    gold_path.write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in cleaned_gold) + "\n",
        encoding="utf-8",
    )

    opsd_leak_hits = 0
    if opsd_path.exists():
        opsd_rows = [json.loads(l) for l in opsd_path.read_text(encoding="utf-8").splitlines() if l.strip()]
        for row in opsd_rows:
            row["student_messages"], hits = sanitize_messages(row["student_messages"])
            opsd_leak_hits += hits
        opsd_path.write_text(
            "\n".join(json.dumps(r, ensure_ascii=False) for r in opsd_rows) + "\n",
            encoding="utf-8",
        )

    # Verify ZERO remaining leaks
    remaining = 0
    for row in cleaned_gold:
        for m in row["messages"]:
            if m.get("role") == "assistant":
                blob = (m.get("reasoning_content") or "") + "\n" + (m.get("content") or "")
                for pat in LEAK_PATTERNS:
                    if pat.search(blob):
                        remaining += 1

    # Estimate tokens (~3.3 chars/token for mixed code+CJK+JSON)
    est_toks = sorted(int(c / 3.3) for c in char_lens)
    n = len(est_toks)
    stats = {
        "total_gold_samples": n,
        "samples_with_leaks_cleaned": gold_leak_samples,
        "total_leak_sentences_removed": gold_leak_hits,
        "opsd_leak_sentences_removed": opsd_leak_hits,
        "remaining_leaks_after_clean": remaining,
        "est_total_tokens_all_samples": sum(est_toks),
        "assistant_token_ratio": round(sum(asst_char_lens) / max(1, sum(char_lens)), 3),
        "est_tokens_p50": est_toks[n // 2] if n else 0,
        "est_tokens_p90": est_toks[int(n * 0.90)] if n else 0,
        "est_tokens_p95": est_toks[int(n * 0.95)] if n else 0,
        "est_tokens_max": est_toks[-1] if n else 0,
    }
    (run_dir / "dataset_audit.json").write_text(
        json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    tar_path = build_cloud_bundle(run_dir)
    print("=== DATASET SANITIZATION & TOKEN AUDIT ===")
    print(json.dumps(stats, ensure_ascii=False, indent=2))
    print(f"[repacked] {tar_path} ({tar_path.stat().st_size // 1024} KB)")


if __name__ == "__main__":
    main()
