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


HARD_TRIGGER_PATTERNS = [
    re.compile(
        r"\b("
        r"skill\s*card|diff\s*card|internal\s+(?:reference|card|guide)|guided\s+execution|"
        r"reference\s+(?:verified\s+|winning\s+)?(?:diff|patch|solution|guide|card)|"
        r"(?:verified\s+)?winning\s+(?:diff|patch|harness)|gold\s+(?:diff|patch)|"
        r"(?:provided|given)\s+(?:verified\s+)?(?:diff|patch|hint|card|reference)|"
        r"the\s+card(?:'s)?|the\s+hint|the\s+harness's|"
        r"(?:card|hint|reference)\s+(?:says|mentions|notes|points|suggests|states|indicates|shows|includes|diff)|"
        r"(?:the|these|private|engineering|investigation|technical)\s+notes\s+(?:suggest|say|mention|show|indicate|point|state|note|recommend|specify|give|provide|contain|describe)|"
        r"(?:private|investigation)\s+(?:engineering\s+)?notes|minimal\s+change\s+summary|"
        r"(?:as\s+(?:noted|mentioned|shown|stated)|according\s+to|per)\s+the\s+(?:reference|guide|card|hint|diff|patch|notes)|"
        r"(?:do\s+not|never)\s+mention\s+(?:this|the|any)\s+(?:card|hint|diff|patch|reference)|"
        r"distill(?:ed|ation)?\s*(?:task|worktree|process|pipeline)?"
        r")\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"(脱壳攻略|参考\s*diff|参考补丁|参考答案|技能卡|内部参考|提示说|上面给的|给出的\s*diff|标准补丁|不要提及|不要提到)",
        re.IGNORECASE,
    ),
    re.compile(
        r"(スキルカード|参考\s*diff|参考パッチ|内部参照|ガイド付き|ヒント)",
        re.IGNORECASE,
    ),
]

META_TRIGGER_PATTERNS = [
    re.compile(
        r"\b(swe[- ]?bench|fail_to_pass|pass_to_pass|test_patch|graders?|hidden\s+tests?)\b",
        re.IGNORECASE,
    ),
]

# Split only on true sentence-ending punctuation (not dots inside `foo.py` or `self.x`!)
_SENT_SPLIT_RE = re.compile(r"(?<=[.!?])(?=\s|$)|(?<=[。！？])")

# Backward-compatible alias for any callers importing LEAK_PATTERNS
LEAK_PATTERNS = HARD_TRIGGER_PATTERNS


def _has_any(text: str, patterns: list[re.Pattern[str]]) -> bool:
    return any(p.search(text) for p in patterns)


def clean_text(text: str, strip_benchmark_meta: bool = False) -> tuple[str, int, int]:
    if not text:
        return text, 0, 0
    # Fast path: skip splitting if neither trigger set matches anywhere in text
    need_hard = _has_any(text, HARD_TRIGGER_PATTERNS)
    need_meta = strip_benchmark_meta and _has_any(text, META_TRIGGER_PATTERNS)
    if not need_hard and not need_meta:
        return text, 0, 0

    hard_hits = 0
    meta_hits = 0
    out_lines: list[str] = []
    for line in text.splitlines():
        if not line:
            out_lines.append("")
            continue
        line_hard = need_hard and _has_any(line, HARD_TRIGGER_PATTERNS)
        line_meta = need_meta and _has_any(line, META_TRIGGER_PATTERNS)
        if not line_hard and not line_meta:
            out_lines.append(line)
            continue
        kept_parts: list[str] = []
        for seg in _SENT_SPLIT_RE.split(line):
            if not seg:
                continue
            if line_hard and _has_any(seg, HARD_TRIGGER_PATTERNS):
                hard_hits += 1
                continue
            if line_meta and _has_any(seg, META_TRIGGER_PATTERNS):
                meta_hits += 1
                continue
            kept_parts.append(seg)
        joined = re.sub(r"[ \t]{2,}", " ", "".join(kept_parts)).strip()
        if joined:
            out_lines.append(joined)
    out = re.sub(r"\n{3,}", "\n\n", "\n".join(out_lines)).strip()
    return out, hard_hits, meta_hits


# Optional host-path redaction patterns (longest/most-specific prefix first)
_REDACT_PATH_PATTERNS: list[tuple[re.Pattern[str], str]] = [
    (re.compile(r"(?:/home/[^/\s\"'`\\,):]+/[^\s\"'`\\,):]*|[A-Za-z0-9_.-]+/\.gemini/[^\s\"'`\\,):]*)/data/worktrees/[^/\s\"'`\\,):?]+"), "/workspace"),
    (re.compile(r"(?:/home/[^/\s\"'`\\,):]+/[^\s\"'`\\,):]*|[A-Za-z0-9_.-]+/\.gemini/[^\s\"'`\\,):]*)/data/venvs/[^/\s\"'`\\,):?]+"), "/opt/venv"),
    (re.compile(r"(?:/home/[^/\s\"'`\\,):]+/[^\s\"'`\\,):]*|[A-Za-z0-9_.-]+/\.gemini/[^\s\"'`\\,):]*)/rsi-harness-lab"), "/opt/project"),
    (re.compile(r"/home/[^/\s\"'`\\,):?]+"), "/home/user"),
    (re.compile(r"pytest-of-[A-Za-z0-9_.-]+"), "pytest-of-user"),
]


def redact_host_paths(text: str) -> tuple[str, int]:
    if not text or ("/home/" not in text and "rsi-harness-lab" not in text and "pytest-of-" not in text):
        return text, 0
    total = 0
    out = text
    for pat, repl in _REDACT_PATH_PATTERNS:
        out, n = pat.subn(repl, out)
        total += n
    return out, total


def sanitize_messages(
    messages: list[dict],
    strip_benchmark_meta: bool = False,
    redact_paths: bool = False,
) -> tuple[list[dict], int, int]:
    total_hard = 0
    total_meta = 0
    cleaned = []
    for m in messages:
        nm = dict(m)
        if nm.get("role") == "assistant":
            if nm.get("reasoning_content"):
                nm["reasoning_content"], h1, m1 = clean_text(
                    nm["reasoning_content"], strip_benchmark_meta=strip_benchmark_meta
                )
                total_hard += h1
                total_meta += m1
            if nm.get("content"):
                nm["content"], h2, m2 = clean_text(
                    nm["content"], strip_benchmark_meta=strip_benchmark_meta
                )
                total_hard += h2
                total_meta += m2
        if redact_paths:
            for field in ("reasoning_content", "content"):
                if isinstance(nm.get(field), str):
                    nm[field], _ = redact_host_paths(nm[field])
            if nm.get("tool_calls"):
                new_tcs = []
                for tc in nm["tool_calls"]:
                    ntc = dict(tc)
                    fn = ntc.get("function")
                    if isinstance(fn, dict) and isinstance(fn.get("arguments"), str):
                        nfn = dict(fn)
                        nfn["arguments"], _ = redact_host_paths(nfn["arguments"])
                        ntc["function"] = nfn
                    new_tcs.append(ntc)
                nm["tool_calls"] = new_tcs
        cleaned.append(nm)
    return cleaned, total_hard, total_meta


def sanitize_jsonl(
    src_path: Path,
    dst_path: Path,
    strip_benchmark_meta: bool = False,
    redact_paths: bool = False,
    msg_key: str = "messages",
    heavy_threshold: int = 15,
) -> dict:
    rows = [json.loads(l) for l in src_path.read_text(encoding="utf-8").splitlines() if l.strip()]
    cleaned_rows = []
    samples_hard_cleaned = 0
    samples_meta_cleaned = 0
    total_hard_hits = 0
    total_meta_hits = 0
    heavy_samples: list[dict] = []
    char_lens_before: list[int] = []
    char_lens_after: list[int] = []
    asst_char_lens: list[int] = []

    for row in rows:
        msgs_before = row[msg_key]
        before_asst = sum(
            len(m.get("reasoning_content") or "") + len(m.get("content") or "")
            for m in msgs_before
            if m.get("role") == "assistant"
        )
        char_lens_before.append(before_asst)

        msgs, h_hits, m_hits = sanitize_messages(
            msgs_before, strip_benchmark_meta=strip_benchmark_meta, redact_paths=redact_paths
        )
        if h_hits:
            samples_hard_cleaned += 1
            total_hard_hits += h_hits
        if m_hits:
            samples_meta_cleaned += 1
            total_meta_hits += m_hits
        if h_hits >= heavy_threshold:
            heavy_samples.append({
                "task_id": row.get("task_id"),
                "language": row.get("language"),
                "hard_leak_sentences": h_hits,
                "meta_leak_sentences": m_hits,
            })

        new_row = dict(row)
        new_row[msg_key] = msgs
        if msg_key == "messages":
            new_row["leak_sentences_removed"] = h_hits + m_hits
        cleaned_rows.append(new_row)

        total_chars = sum(len(json.dumps(m, ensure_ascii=False)) for m in msgs)
        after_asst_text = sum(
            len(m.get("reasoning_content") or "") + len(m.get("content") or "")
            for m in msgs
            if m.get("role") == "assistant"
        )
        asst_chars = after_asst_text + sum(
            len(json.dumps(m.get("tool_calls") or [], ensure_ascii=False))
            for m in msgs
            if m.get("role") == "assistant"
        )
        char_lens_after.append(total_chars)
        asst_char_lens.append(asst_chars)

    dst_path.parent.mkdir(parents=True, exist_ok=True)
    dst_path.write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in cleaned_rows) + "\n",
        encoding="utf-8",
    )

    remaining_hard = 0
    remaining_meta = 0
    for row in cleaned_rows:
        for m in row[msg_key]:
            if m.get("role") == "assistant":
                blob = (m.get("reasoning_content") or "") + "\n" + (m.get("content") or "")
                for pat in HARD_TRIGGER_PATTERNS:
                    if pat.search(blob):
                        remaining_hard += 1
                for pat in META_TRIGGER_PATTERNS:
                    if pat.search(blob):
                        remaining_meta += 1

    est_toks = sorted(int(c / 3.3) for c in char_lens_after)
    n = len(est_toks)
    total_before_text = max(1, sum(char_lens_before))
    total_after_text = sum(
        len(m.get("reasoning_content") or "") + len(m.get("content") or "")
        for r in cleaned_rows
        for m in r[msg_key]
        if m.get("role") == "assistant"
    )
    heavy_samples.sort(key=lambda x: x["hard_leak_sentences"], reverse=True)
    return {
        "source": str(src_path),
        "output": str(dst_path),
        "strip_benchmark_meta": strip_benchmark_meta,
        "total_gold_samples": n,
        "samples_with_leaks_cleaned": samples_hard_cleaned,
        "samples_with_meta_cleaned": samples_meta_cleaned,
        "total_leak_sentences_removed": total_hard_hits,
        "total_meta_sentences_removed": total_meta_hits,
        "asst_chars_removed_ratio": round((total_before_text - total_after_text) / total_before_text, 4),
        "remaining_leaks_after_clean": remaining_hard,
        "remaining_meta_after_clean": remaining_meta,
        "heavy_leak_samples_count": len(heavy_samples),
        "heavy_leak_samples_top10": heavy_samples[:10],
        "est_total_tokens_all_samples": sum(est_toks),
        "assistant_token_ratio": round(sum(asst_char_lens) / max(1, sum(char_lens_after)), 3),
        "est_tokens_p50": est_toks[n // 2] if n else 0,
        "est_tokens_p90": est_toks[int(n * 0.90)] if n else 0,
        "est_tokens_p95": est_toks[int(n * 0.95)] if n else 0,
        "est_tokens_max": est_toks[-1] if n else 0,
    }


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser(
        description="Sanitize privileged-context leaks from harvested trajectories."
    )
    parser.add_argument(
        "--run-dir",
        default=str(ROOT / "runs" / "round1_swebench"),
        help="Run directory containing round1_gold.jsonl (used when --input-gold is omitted)",
    )
    parser.add_argument("--input-gold", default="", help="Optional explicit input gold JSONL (non-destructive mode)")
    parser.add_argument("--output-gold", default="", help="Optional explicit output gold JSONL (non-destructive mode)")
    parser.add_argument("--audit-out", default="", help="Optional explicit audit JSON output path")
    parser.add_argument(
        "--strip-benchmark-meta",
        action="store_true",
        help="Also strip benchmark meta-gaming sentences (grader, hidden tests, SWE-bench, FAIL_TO_PASS)",
    )
    parser.add_argument(
        "--redact-paths",
        action="store_true",
        help="Anonymize local /home/<user>, worktree, and venv paths for safe public dataset release",
    )
    parser.add_argument("--no-pack", action="store_true", help="Skip repacking cloud_upload_bundle.tar.gz")
    args = parser.parse_args()

    if args.input_gold:
        src = Path(args.input_gold).resolve()
        dst = Path(args.output_gold).resolve() if args.output_gold else src.with_name(src.stem + ".clean.jsonl")
        audit_path = Path(args.audit_out).resolve() if args.audit_out else dst.with_suffix(".audit.json")
        if src == dst:
            bak = src.with_name(src.stem + ".raw.jsonl")
            if not bak.exists():
                shutil.copy2(src, bak)
        stats = sanitize_jsonl(
            src, dst, strip_benchmark_meta=args.strip_benchmark_meta, redact_paths=args.redact_paths, msg_key="messages"
        )
        audit_path.write_text(json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8")
        print("=== DATASET SANITIZATION & TOKEN AUDIT (EXPLICIT) ===")
        print(json.dumps(stats, ensure_ascii=False, indent=2))
        return

    run_dir = Path(args.run_dir).resolve()
    gold_path = run_dir / "round1_gold.jsonl"
    opsd_path = run_dir / "round1_opsd_pairs.jsonl"

    raw_gold_bak = run_dir / "round1_gold.raw.jsonl"
    if not raw_gold_bak.exists():
        shutil.copy2(gold_path, raw_gold_bak)
    raw_opsd_bak = run_dir / "round1_opsd_pairs.raw.jsonl"
    if opsd_path.exists() and not raw_opsd_bak.exists():
        shutil.copy2(opsd_path, raw_opsd_bak)

    stats = sanitize_jsonl(
        gold_path, gold_path, strip_benchmark_meta=args.strip_benchmark_meta, redact_paths=args.redact_paths, msg_key="messages"
    )

    opsd_hard_hits = 0
    opsd_meta_hits = 0
    if opsd_path.exists():
        opsd_stats = sanitize_jsonl(
            opsd_path, opsd_path, strip_benchmark_meta=args.strip_benchmark_meta, redact_paths=args.redact_paths, msg_key="student_messages"
        )
        opsd_hard_hits = opsd_stats["total_leak_sentences_removed"]
        opsd_meta_hits = opsd_stats["total_meta_sentences_removed"]
    stats["opsd_leak_sentences_removed"] = opsd_hard_hits
    stats["opsd_meta_sentences_removed"] = opsd_meta_hits

    audit_path = Path(args.audit_out).resolve() if args.audit_out else (run_dir / "dataset_audit.json")
    audit_path.write_text(json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8")

    print("=== DATASET SANITIZATION & TOKEN AUDIT ===")
    print(json.dumps(stats, ensure_ascii=False, indent=2))
    if not args.no_pack:
        tar_path = build_cloud_bundle(run_dir)
        print(f"[repacked] {tar_path} ({tar_path.stat().st_size // 1024} KB)")


if __name__ == "__main__":
    main()
