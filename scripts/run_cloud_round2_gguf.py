#!/usr/bin/env python3
"""Production Cloud Round-2 GGUF-Packed 44K Regularized LoRA Trainer (ReST^EM R1+R2) + Exact qwen4exp GGUF LoRA Exporter.

Trains directly on the exact byte-matched UD-IQ4_XS GGUF base via Unsloth gguf_packed=True:
  - Uses Qwen4's native chat_template.jinja with CANONICAL_TOOLS, preserve_thinking=True,
    and official return_assistant_tokens_mask=True (100% system/user/tool outputs masked -100!).
  - Attaches LoRA ONLY to Attention/Gated DeltaNet + Shared Expert (Engram & MoE routers frozen).
  - Saves every Epoch checkpoint and exports exact llama-b13146-compatible `qwen4exp` GGUF LoRA files.
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import re
import time
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np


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

SAFE_TARGET_MODULES = [
    "q_proj",
    "k_proj",
    "v_proj",
    "o_proj",
    "in_proj_qkv",
    "in_proj_z",
    "out_proj",
    "shared_expert.gate_proj",
    "shared_expert.up_proj",
    "shared_expert.down_proj",
]

MODULE_GROUPS: dict[str, list[str]] = {
    "all": list(SAFE_TARGET_MODULES),
    "deltanet": ["in_proj_qkv", "in_proj_z", "out_proj"],
    "full_attn": ["q_proj", "k_proj", "v_proj", "o_proj"],
    "attention": ["q_proj", "k_proj", "v_proj", "o_proj", "in_proj_qkv", "in_proj_z", "out_proj"],
    "shared_expert": ["shared_expert.gate_proj", "shared_expert.up_proj", "shared_expert.down_proj"],
}

DIRECT_HF_TO_GGUF = {
    "self_attn.q_proj": "attn_q.weight",
    "self_attn.k_proj": "attn_k.weight",
    "self_attn.v_proj": "attn_v.weight",
    "self_attn.o_proj": "attn_output.weight",
    "linear_attn.out_proj": "ssm_out.weight",
    "mlp.shared_expert.gate_proj": "ffn_gate_shexp.weight",
    "mlp.shared_expert.up_proj": "ffn_up_shexp.weight",
    "mlp.shared_expert.down_proj": "ffn_down_shexp.weight",
}


def normalize_messages_for_qwen4(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Convert OpenAI-format JSON-string tool_call arguments to dicts required by Qwen4 Jinja template.

    Strips optional `train_mask` metadata so chat templates never see unexpected keys.
    """
    out: list[dict[str, Any]] = []
    for raw in messages:
        m = copy.deepcopy(raw)
        m.pop("train_mask", None)
        if m.get("content") is None:
            m["content"] = ""
        if "tool_calls" in m and m["tool_calls"]:
            fixed_tcs = []
            for tc in m["tool_calls"]:
                tc2 = copy.deepcopy(tc)
                fn = tc2.get("function")
                if isinstance(fn, dict):
                    args = fn.get("arguments")
                    if isinstance(args, str):
                        s = args.strip()
                        if not s:
                            fn["arguments"] = {}
                        else:
                            try:
                                parsed = json.loads(s)
                                fn["arguments"] = parsed if isinstance(parsed, dict) else {"value": parsed}
                            except Exception:
                                fn["arguments"] = {"raw": s}
                    elif args is None:
                        fn["arguments"] = {}
                    elif not isinstance(args, dict):
                        fn["arguments"] = {"value": args}
                fixed_tcs.append(tc2)
            m["tool_calls"] = fixed_tcs
        out.append(m)
    return out


def _truncate_head_tail(text: str, max_chars: int) -> str:
    """Keep both the head (headers/paths) and tail (tracebacks/summaries) of a long tool output."""
    if max_chars <= 0 or len(text) <= max_chars:
        return text
    omitted = len(text) - max_chars
    head = int(max_chars * 0.55)
    tail = max_chars - head
    suffix = text[-tail:] if tail > 0 else ""
    return f"{text[:head]}\n... [output omitted: {omitted} chars] ...\n{suffix}"


def _group_atomic_turns(msgs: list[dict[str, Any]]) -> list[list[dict[str, Any]]]:
    """Group messages into atomic turns so no `tool` output is detached from its parent `assistant`."""
    turns: list[list[dict[str, Any]]] = []
    cur: list[dict[str, Any]] = []
    for m in msgs:
        if m.get("role") == "tool" and cur:
            cur.append(m)
        else:
            if cur:
                turns.append(cur)
            cur = [m]
    if cur:
        turns.append(cur)
    return turns


def _summarize_dropped_turns(turns: list[list[dict[str, Any]]], max_items: int = 8) -> str:
    """Build a short, spoiler-free list of tool calls executed in omitted earlier turns."""
    seen: list[str] = []
    seen_set: set[str] = set()
    for turn in turns:
        for m in turn:
            if m.get("role") != "assistant":
                continue
            for tc in m.get("tool_calls") or []:
                fn = tc.get("function") or {}
                name = str(fn.get("name") or "").strip()
                if not name:
                    continue
                raw_args = fn.get("arguments")
                if isinstance(raw_args, str):
                    try:
                        parsed = json.loads(raw_args)
                    except Exception:
                        parsed = {}
                elif isinstance(raw_args, dict):
                    parsed = raw_args
                else:
                    parsed = {}
                arg_hint = ""
                for key in ("path", "pattern", "command"):
                    val = parsed.get(key)
                    if val:
                        s = str(val).splitlines()[0].strip()
                        if len(s) > 40:
                            s = s[:37] + "..."
                        arg_hint = s
                        break
                label = f"{name}({arg_hint})" if arg_hint else name
                if label not in seen_set:
                    seen_set.add(label)
                    seen.append(label)
                    if len(seen) >= max_items:
                        return ", ".join(seen)
    return ", ".join(seen)


def _prune_turns_tool_outputs(
    turns: list[list[dict[str, Any]]],
    prune_old_tool_chars: int,
    keep_recent_turns: int,
    max_recent_tool_chars: int,
) -> list[list[dict[str, Any]]]:
    n = len(turns)
    cutoff = max(0, n - max(0, keep_recent_turns))
    out: list[list[dict[str, Any]]] = []
    for idx, turn in enumerate(turns):
        # Preserve extra context on turns immediately preceding an edit_file call
        next_has_edit = idx + 1 < n and any(
            (tc.get("function") or {}).get("name") == "edit_file"
            for m in turns[idx + 1]
            if m.get("role") == "assistant"
            for tc in (m.get("tool_calls") or [])
        )
        cap = max_recent_tool_chars if (idx >= cutoff or next_has_edit) else prune_old_tool_chars
        new_turn: list[dict[str, Any]] = []
        for m in turn:
            mc = copy.deepcopy(m)
            if mc.get("role") == "tool" and isinstance(mc.get("content"), str) and cap > 0:
                mc["content"] = _truncate_head_tail(mc["content"], cap)
            new_turn.append(mc)
        out.append(new_turn)
    return out


def compact_messages_for_window(
    raw_msgs: list[dict[str, Any]],
    count_tokens_fn,
    max_seq_len: int,
    prune_old_tool_chars: int = 360,
    keep_recent_turns: int = 4,
    max_recent_tool_chars: int = 2400,
    mask_first_kept_if_dropped: bool = True,
) -> tuple[list[dict[str, Any]], int, int]:
    """Fit a multi-turn trajectory into `max_seq_len` while preserving header + tail fix/recovery turns.

    Returns `(compacted_msgs, dropped_turns, total_turns)`:
      1. Keeps leading `system` + first `user` messages verbatim (appending a short breadcrumb when
         earlier turns are dropped so strict `system -> user -> assistant` alternation stays intact).
      2. Compacts older `tool` outputs (head+tail), keeping recent & pre-edit tool outputs fuller.
      3. If still over budget, binary-searches the smallest prefix of atomic `(assistant, tool*)`
         turns to drop so the tail (edit_file, pytest verification, fork pivot) stays intact.
      4. Optionally sets `train_mask=0` on the first kept assistant turn when turns were dropped.
    """
    hdr_end = 0
    while hdr_end < len(raw_msgs) and raw_msgs[hdr_end].get("role") == "system":
        hdr_end += 1
    if hdr_end < len(raw_msgs) and raw_msgs[hdr_end].get("role") == "user":
        hdr_end += 1
    header = copy.deepcopy(raw_msgs[:hdr_end])
    turns = _group_atomic_turns(raw_msgs[hdr_end:])
    total_turns = len(turns)
    if total_turns == 0 or count_tokens_fn(raw_msgs) <= max_seq_len:
        return copy.deepcopy(raw_msgs), 0, total_turns

    def _assemble(cur_turns: list[list[dict[str, Any]]], drop: int) -> list[dict[str, Any]]:
        hdr = copy.deepcopy(header)
        kept = copy.deepcopy(cur_turns[drop:])
        if drop > 0:
            summary = _summarize_dropped_turns(turns[:drop])
            note = (
                f"[Context note: {drop} earlier exploration turn(s) omitted to fit window"
                + (f"; prior actions: {summary}" if summary else "")
                + ". Continue from the latest state below.]"
            )
            if hdr and hdr[-1].get("role") == "user":
                hdr[-1]["content"] = (str(hdr[-1].get("content") or "").rstrip() + "\n\n" + note).strip()
            else:
                hdr.append({"role": "user", "content": note, "train_mask": 0})
            if mask_first_kept_if_dropped and len(kept) >= 2:
                for m in kept[0]:
                    if m.get("role") == "assistant":
                        m["train_mask"] = 0
        flat = list(hdr)
        for t in kept:
            flat.extend(t)
        return flat

    # Stage A: progressive tool-output pruning (gentle -> tighter)
    pruned = _prune_turns_tool_outputs(turns, prune_old_tool_chars, keep_recent_turns, max_recent_tool_chars)
    cand = _assemble(pruned, 0)
    if count_tokens_fn(cand) <= max_seq_len:
        return cand, 0, total_turns

    tighter = _prune_turns_tool_outputs(
        turns,
        min(prune_old_tool_chars, 180),
        min(keep_recent_turns, 3),
        min(max_recent_tool_chars, 1600),
    )
    cand_t = _assemble(tighter, 0)
    if count_tokens_fn(cand_t) <= max_seq_len:
        return cand_t, 0, total_turns

    # Stage B: binary-search smallest prefix `drop` using tighter tool pruning
    lo, hi = 1, total_turns - 1
    best_drop = total_turns - 1
    best_msgs = _assemble(tighter, best_drop)
    while lo <= hi:
        mid = (lo + hi) // 2
        trial = _assemble(tighter, mid)
        if count_tokens_fn(trial) <= max_seq_len:
            best_drop = mid
            best_msgs = trial
            hi = mid - 1
        else:
            lo = mid + 1
    return best_msgs, best_drop, total_turns


def _lcp_len(a: list[int], b: list[int]) -> int:
    limit = min(len(a), len(b))
    i = 0
    while i < limit and a[i] == b[i]:
        i += 1
    return i


def load_and_balance_rows(
    data_paths: list[Path],
    repo_balance_alpha: float = 0.0,
    repo_balance_max_mult: float = 2.5,
    seed: int = 42,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for p in data_paths:
        if not p.exists():
            raise FileNotFoundError(f"Dataset file not found: {p}")
        for line in p.read_text(encoding="utf-8").splitlines():
            if line.strip():
                rows.append(json.loads(line))
    before_repos = Counter(r.get("repo") or r.get("task_id", "unknown").split("__")[0] for r in rows)
    print(f"[load_rows] files={len(data_paths)} rows={len(rows)} repos={dict(before_repos)}", flush=True)

    if repo_balance_alpha <= 0.0 or len(before_repos) <= 1:
        return rows

    max_cnt = max(before_repos.values())
    rng = np.random.default_rng(seed)
    by_repo: dict[str, list[dict[str, Any]]] = {}
    for r in rows:
        repo = r.get("repo") or r.get("task_id", "unknown").split("__")[0]
        by_repo.setdefault(repo, []).append(r)

    balanced: list[dict[str, Any]] = []
    for repo in sorted(by_repo.keys()):
        group = by_repo[repo]
        mult = min(repo_balance_max_mult, (max_cnt / len(group)) ** repo_balance_alpha)
        whole = int(math.floor(mult))
        frac = mult - whole
        for _ in range(whole):
            balanced.extend(group)
        extra_n = int(round(frac * len(group)))
        if extra_n > 0:
            picks = rng.choice(len(group), size=min(extra_n, len(group)), replace=False)
            for pi in sorted(picks.tolist()):
                balanced.append(group[pi])

    after_repos = Counter(r.get("repo") or r.get("task_id", "unknown").split("__")[0] for r in balanced)
    print(
        f"[repo_balance] alpha={repo_balance_alpha} max_mult={repo_balance_max_mult} | "
        f"{len(rows)} -> {len(balanced)} rows | repos={dict(after_repos)}",
        flush=True,
    )
    return balanced


def build_tokenized_dataset(
    rows: list[dict[str, Any]],
    tokenizer,
    max_seq_len: int,
    window_mode: str = "head",
    prune_old_tool_chars: int = 360,
    keep_recent_turns: int = 4,
    max_recent_tool_chars: int = 2400,
) -> list[dict[str, list[int]]]:
    examples = []
    lengths = []
    ratios = []
    truncated = 0
    compacted_rows = 0
    dropped_turns_total = 0
    total_turns_all = 0
    edit_kept = 0
    edit_total = 0
    skipped_empty = 0
    masked_samples = 0
    masked_tokens_total = 0

    def _count_toks(candidate_msgs: list[dict[str, Any]]) -> int:
        norm = normalize_messages_for_qwen4(candidate_msgs)
        enc_c = tokenizer.apply_chat_template(
            norm,
            tools=CANONICAL_TOOLS,
            tokenize=True,
            add_generation_prompt=False,
            return_dict=True,
            preserve_thinking=True,
        )
        return len(enc_c["input_ids"])

    def _has_edit(msgs_list: list[dict[str, Any]]) -> bool:
        return any(
            (tc.get("function") or {}).get("name") == "edit_file"
            for m in msgs_list
            if m.get("role") == "assistant"
            for tc in (m.get("tool_calls") or [])
        )

    for idx, row in enumerate(rows):
        orig_msgs = row["messages"]
        had_edit = _has_edit(orig_msgs)
        if had_edit:
            edit_total += 1
        if window_mode == "tail_prune":
            raw_msgs, dropped, tot_t = compact_messages_for_window(
                orig_msgs,
                _count_toks,
                max_seq_len=max_seq_len,
                prune_old_tool_chars=prune_old_tool_chars,
                keep_recent_turns=keep_recent_turns,
                max_recent_tool_chars=max_recent_tool_chars,
            )
            total_turns_all += tot_t
            if dropped > 0 or raw_msgs != orig_msgs:
                compacted_rows += 1
                dropped_turns_total += dropped
        else:
            raw_msgs = orig_msgs
        mask_flags = [int(m.get("train_mask", 1)) for m in raw_msgs]
        has_custom_mask = any(f == 0 for f in mask_flags)
        msgs = normalize_messages_for_qwen4(raw_msgs)

        enc = tokenizer.apply_chat_template(
            msgs,
            tools=CANONICAL_TOOLS,
            tokenize=True,
            add_generation_prompt=False,
            return_assistant_tokens_mask=True,
            return_dict=True,
            preserve_thinking=True,
        )
        input_ids = list(enc["input_ids"])
        asst_mask = list(enc["assistant_masks"])
        assert len(input_ids) == len(asst_mask), f"Sample {idx}: length mismatch"

        if has_custom_mask:
            masked_samples += 1
            # Compute token span of each contiguous zero-masked message slice via longest-common-prefix
            prefix_cache: dict[int, int] = {0: 0}

            def _offset(k: int) -> int:
                if k in prefix_cache:
                    return prefix_cache[k]
                penc = tokenizer.apply_chat_template(
                    msgs[:k],
                    tools=CANONICAL_TOOLS,
                    tokenize=True,
                    add_generation_prompt=False,
                    return_dict=True,
                    preserve_thinking=True,
                )
                off = _lcp_len(input_ids, list(penc["input_ids"]))
                prefix_cache[k] = off
                return off

            i = 0
            while i < len(mask_flags):
                if mask_flags[i] == 0:
                    j = i
                    while j < len(mask_flags) and mask_flags[j] == 0:
                        j += 1
                    start_tok = _offset(i)
                    end_tok = _offset(j)
                    for t_idx in range(start_tok, end_tok):
                        if asst_mask[t_idx] == 1:
                            asst_mask[t_idx] = 0
                            masked_tokens_total += 1
                    i = j
                else:
                    i += 1

        was_truncated = len(input_ids) > max_seq_len
        if was_truncated:
            truncated += 1
            input_ids = input_ids[:max_seq_len]
            asst_mask = asst_mask[:max_seq_len]
        labels = [tok if m == 1 else -100 for tok, m in zip(input_ids, asst_mask)]
        n_asst = sum(1 for m in asst_mask if m == 1)
        if n_asst == 0:
            skipped_empty += 1
            print(
                f"[dataset][warn] Skipping sample {idx} ({row.get('task_id')}) with 0 supervised tokens after mask/truncation",
                flush=True,
            )
            continue
        if had_edit and _has_edit(raw_msgs) and not was_truncated:
            edit_kept += 1
        lengths.append(len(input_ids))
        ratios.append(n_asst / len(input_ids))
        examples.append({
            "input_ids": input_ids,
            "attention_mask": [1] * len(input_ids),
            "labels": labels,
        })

    assert examples, "No valid tokenized training examples remain!"
    s_len = sorted(lengths)
    n = len(s_len)
    print(
        f"[dataset] mode={window_mode} n={n} | skipped_empty={skipped_empty} | truncated(>{max_seq_len})={truncated} | "
        f"compacted={compacted_rows} (dropped_turns={dropped_turns_total}/{total_turns_all}) | "
        f"edit_file_kept={edit_kept}/{edit_total} | "
        f"train_mask_samples={masked_samples} (zeroed_asst_toks={masked_tokens_total:,}) | "
        f"total_tokens={sum(s_len):,} | supervised_ratio={sum(ratios)/n:.3f} | "
        f"min={s_len[0]} p50={s_len[n//2]} p90={s_len[int(n*0.9)]} p95={s_len[min(n-1, int(n*0.95))]} max={s_len[-1]}",
        flush=True,
    )
    return examples


def export_peft_to_qwen4_gguf(adapter_dir: Path, out_gguf: Path, adapter_name: str) -> None:
    """Convert HuggingFace PEFT safetensors adapter to exact llama-b13146 qwen4exp GGUF LoRA."""
    import gguf
    from safetensors.torch import load_file

    cfg = json.loads((adapter_dir / "adapter_config.json").read_text(encoding="utf-8"))
    lora_alpha = float(cfg["lora_alpha"])
    lora_r = int(cfg["r"])
    state = load_file(str(adapter_dir / "adapter_model.safetensors"))

    # Group by (layer_idx, subpath) -> {"A": tensor, "B": tensor}
    grouped: dict[tuple[int, str], dict[str, np.ndarray]] = {}
    layer_re = re.compile(r"\.layers\.(\d+)\.(.+?)\.lora_([AB])(?:\.default)?\.weight$")
    unmatched = []
    for k, v in state.items():
        m = layer_re.search(k)
        if not m:
            unmatched.append(k)
            continue
        layer_idx = int(m.group(1))
        subpath = m.group(2)
        ab = m.group(3)
        arr = v.detach().float().cpu().numpy()
        grouped.setdefault((layer_idx, subpath), {})[ab] = arr

    if unmatched:
        print(f"[export][warn] Unmatched adapter keys ({len(unmatched)}): {unmatched[:5]}")

    writer = gguf.GGUFWriter(str(out_gguf), arch="qwen4exp")
    writer.add_type(gguf.GGUFType.ADAPTER)
    writer.add_name(adapter_name)
    writer.add_string("adapter.type", "lora")
    writer.add_float32("adapter.lora.alpha", lora_alpha)

    tensors_written = 0
    layers_present = sorted({layer for layer, _ in grouped.keys()})
    for L in layers_present:
        # 1) Direct 1-to-1 modules
        for hf_sub, gguf_base in DIRECT_HF_TO_GGUF.items():
            pair = grouped.get((L, hf_sub))
            if not pair:
                continue
            a = np.ascontiguousarray(pair["A"].astype(np.float16))
            b = np.ascontiguousarray(pair["B"].astype(np.float16))
            writer.add_tensor(f"blk.{L}.{gguf_base}.lora_a", a, raw_dtype=gguf.GGMLQuantizationType.F16)
            writer.add_tensor(f"blk.{L}.{gguf_base}.lora_b", b, raw_dtype=gguf.GGMLQuantizationType.F16)
            tensors_written += 2

        # 2) Fused attn_qkv_gate = stack([in_proj_qkv; in_proj_z], axis=0)
        qkv_pair = grouped.get((L, "linear_attn.in_proj_qkv"))
        z_pair = grouped.get((L, "linear_attn.in_proj_z"))
        if qkv_pair and z_pair:
            aq, bq = qkv_pair["A"], qkv_pair["B"]  # (r, 2048), (8192, r)
            az, bz = z_pair["A"], z_pair["B"]      # (r, 2048), (4096, r)
            rq, in_dim = aq.shape
            rz, in_dim2 = az.shape
            assert in_dim == in_dim2 and rq == rz == lora_r
            a_fused = np.concatenate([aq, az], axis=0)  # (2r, 2048)
            out_q, out_z = bq.shape[0], bz.shape[0]
            b_fused = np.zeros((out_q + out_z, rq + rz), dtype=np.float32)
            # Compensate llama.cpp scaling: llama uses (alpha / (2r)) instead of (alpha / r)
            b_fused[:out_q, :rq] = bq * 2.0
            b_fused[out_q:, rq:] = bz * 2.0
            a_fused_f16 = np.ascontiguousarray(a_fused.astype(np.float16))
            b_fused_f16 = np.ascontiguousarray(b_fused.astype(np.float16))
            writer.add_tensor(f"blk.{L}.attn_qkv_gate.weight.lora_a", a_fused_f16, raw_dtype=gguf.GGMLQuantizationType.F16)
            writer.add_tensor(f"blk.{L}.attn_qkv_gate.weight.lora_b", b_fused_f16, raw_dtype=gguf.GGMLQuantizationType.F16)
            tensors_written += 2
        elif qkv_pair or z_pair:
            print(f"[export][warn] Layer {L} only had one half of attn_qkv_gate; skipping fused pair.")

    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()

    # Verify readable via GGUFReader
    reader = gguf.GGUFReader(str(out_gguf))
    sz_mb = out_gguf.stat().st_size / (1024 * 1024)
    print(
        f"[exported] {out_gguf} ({sz_mb:.1f} MB) | tensors={len(reader.tensors)} (expected {tensors_written}) | "
        f"alpha={lora_alpha} r={lora_r}",
        flush=True,
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-dir", default="/root/work/base_gguf/UD-IQ4_XS")
    parser.add_argument("--gguf-file", default="Qwen4-35B-A3B-abliterated-UD-IQ4_XS-00001-of-00002.gguf")
    parser.add_argument(
        "--data",
        default="/root/work/round2_bundle/round2_combined_gold.jsonl",
        help="Primary gold JSONL (supports comma-separated list of JSONL files)",
    )
    parser.add_argument(
        "--extra-data",
        default="",
        help="Optional comma-separated extra JSONL files (e.g. fork recovery or concise datasets)",
    )
    parser.add_argument("--output-dir", default="/root/work/outputs/qwen4-rsi-round2")
    parser.add_argument("--prefix", default="round2", help="Output GGUF filename prefix (e.g. round2)")
    parser.add_argument(
        "--module-group",
        default="all",
        choices=sorted(MODULE_GROUPS.keys()),
        help="Target module subset for Qwen4 ablation or specialized prism LoRAs",
    )
    parser.add_argument("--max-seq-len", type=int, default=45056)
    parser.add_argument(
        "--window-mode",
        default="head",
        choices=["head", "tail_prune"],
        help="'head'=standard prefix truncation (cloud 44K); 'tail_prune'=prune old tool outputs & keep tail fix/recovery turns (local 8K)",
    )
    parser.add_argument("--prune-old-tool-chars", type=int, default=360)
    parser.add_argument("--keep-recent-turns", type=int, default=4)
    parser.add_argument("--max-recent-tool-chars", type=int, default=2400)
    parser.add_argument("--lora-r", type=int, default=32)
    parser.add_argument("--lora-alpha", type=int, default=64)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--lr", type=float, default=3.5e-5)
    parser.add_argument("--weight-decay", type=float, default=0.05)
    parser.add_argument("--lora-l2-anchor", type=float, default=1e-4, help="Soft L2 penalty on lora_B params (0=disabled)")
    parser.add_argument(
        "--repo-balance-alpha",
        type=float,
        default=0.0,
        help="Inverse-frequency repo upsampling exponent (0=off, 0.5=sqrt balance, 1.0=full balance)",
    )
    parser.add_argument("--repo-balance-max-mult", type=float, default=2.5, help="Max duplication factor per repo")
    parser.add_argument("--warmup-steps", type=int, default=4)
    parser.add_argument("--grad-accum", type=int, default=8)
    parser.add_argument("--max-steps", type=int, default=-1, help="Optional cap on optimizer steps (-1=full epochs)")
    parser.add_argument("--save-strategy", default="epoch", choices=["epoch", "steps", "no"])
    parser.add_argument("--optim", default="adamw_8bit", help="Optimizer name (e.g. adamw_8bit, paged_adamw_8bit)")
    parser.add_argument(
        "--offload-layers",
        default="",
        help="Optional Unsloth block swap (''=off for cloud, 'auto', or integer layer count for low-VRAM GPUs)",
    )
    parser.add_argument("--tiled-mlp", action="store_true", help="Enable Unsloth unsloth_tiled_mlp for lower peak VRAM")
    parser.add_argument("--skip-export", action="store_true", help="Skip saving final adapter & GGUF export (for smoke tests)")
    parser.add_argument("--dry-run-load", action="store_true", help="Validate JSONL loading/balancing without tokenizer/GPU")
    parser.add_argument("--verify-dataset-only", action="store_true")
    parser.add_argument("--export-only-dir", default="", help="Only convert existing HF adapter dir to GGUF")
    args = parser.parse_args()

    out_dir = Path(args.output_dir)
    if args.export_only_dir:
        out_dir.mkdir(parents=True, exist_ok=True)
        src = Path(args.export_only_dir)
        export_peft_to_qwen4_gguf(src, out_dir / f"{src.name}.gguf", adapter_name=src.name)
        return

    data_paths = [Path(p.strip()) for p in args.data.split(",") if p.strip()]
    if args.extra_data:
        data_paths.extend(Path(p.strip()) for p in args.extra_data.split(",") if p.strip())
    rows = load_and_balance_rows(
        data_paths,
        repo_balance_alpha=args.repo_balance_alpha,
        repo_balance_max_mult=args.repo_balance_max_mult,
        seed=42,
    )
    target_modules = MODULE_GROUPS[args.module_group]
    print(f"[config] module_group={args.module_group} ({len(target_modules)} targets): {target_modules}", flush=True)

    if args.dry_run_load:
        masked_n = sum(1 for r in rows if any(int(m.get("train_mask", 1)) == 0 for m in r["messages"]))
        print(f"[dry-run-load] OK | rows={len(rows)} | samples_with_train_mask={masked_n}", flush=True)
        return

    if not args.verify_dataset_only:
        import unsloth  # noqa: F401  # Must be imported before transformers for full 2x speed/VRAM patches

    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(args.model_dir, trust_remote_code=True)
    examples = build_tokenized_dataset(
        rows,
        tokenizer,
        args.max_seq_len,
        window_mode=args.window_mode,
        prune_old_tool_chars=args.prune_old_tool_chars,
        keep_recent_turns=args.keep_recent_turns,
        max_recent_tool_chars=args.max_recent_tool_chars,
    )

    if args.verify_dataset_only:
        print("[verify-dataset-only] Sample 0 first 10 supervised tokens decoded:")
        s0 = examples[0]
        sup = [t for t, l in zip(s0["input_ids"], s0["labels"]) if l != -100]
        print(" ", repr(tokenizer.decode(sup[:40])))
        print("[verify-dataset-only] PASSED!")
        return

    import torch
    from datasets import Dataset
    from unsloth import FastLanguageModel
    from transformers import Trainer, TrainerCallback, TrainingArguments

    out_dir.mkdir(parents=True, exist_ok=True)

    t0 = time.time()
    load_kwargs: dict[str, Any] = dict(
        model_name=args.model_dir,
        gguf_file=args.gguf_file,
        gguf_packed=True,
        max_seq_length=args.max_seq_len,
        dtype=torch.bfloat16,
        load_in_4bit=False,
        text_only=True,
        trust_remote_code=True,
    )
    if args.offload_layers.strip():
        ov = args.offload_layers.strip().lower()
        load_kwargs["offload_layers"] = "auto" if ov == "auto" else int(ov)
    if args.tiled_mlp:
        load_kwargs["unsloth_tiled_mlp"] = True
    print(
        f"[load] Loading {args.model_dir}/{args.gguf_file} (gguf_packed=True, "
        f"offload_layers={load_kwargs.get('offload_layers', 'off')}, tiled_mlp={args.tiled_mlp})...",
        flush=True,
    )
    model, tokenizer = FastLanguageModel.from_pretrained(**load_kwargs)
    print(f"[load] Loaded in {time.time()-t0:.1f}s | VRAM={torch.cuda.memory_allocated()/1e9:.2f} GB", flush=True)

    model = FastLanguageModel.get_peft_model(
        model,
        r=args.lora_r,
        target_modules=target_modules,
        lora_alpha=args.lora_alpha,
        lora_dropout=0.0,
        bias="none",
        use_gradient_checkpointing="unsloth",
        random_state=42,
    )
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    matched_lora_layers = [n for n, _ in model.named_modules() if n.endswith(".lora_A.default")]
    print(
        f"[peft] Trainable params: {trainable:,} / {total:,} ({100*trainable/max(1,total):.3f}%) | "
        f"LoRA modules: {len(matched_lora_layers)}",
        flush=True,
    )
    print(f"[peft] First 10 LoRA modules: {matched_lora_layers[:10]}", flush=True)

    # Shuffle deterministically and create HF Dataset with exact pre-tokenized labels
    rng = np.random.default_rng(42)
    order = rng.permutation(len(examples)).tolist()
    shuffled = [examples[i] for i in order]
    train_ds = Dataset.from_list(shuffled)

    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id

    def exact_collator(features: list[dict[str, Any]]) -> dict[str, torch.Tensor]:
        max_len = max(len(f["input_ids"]) for f in features)
        # Pad to multiple of 8 for tensor cores
        max_len = int(math.ceil(max_len / 8) * 8)
        batch_ids, batch_mask, batch_labels = [], [], []
        for f in features:
            pad_n = max_len - len(f["input_ids"])
            batch_ids.append(f["input_ids"] + [pad_id] * pad_n)
            batch_mask.append(f["attention_mask"] + [0] * pad_n)
            batch_labels.append(f["labels"] + [-100] * pad_n)
        return {
            "input_ids": torch.tensor(batch_ids, dtype=torch.long),
            "attention_mask": torch.tensor(batch_mask, dtype=torch.long),
            "labels": torch.tensor(batch_labels, dtype=torch.long),
        }

    train_args = TrainingArguments(
        output_dir=str(out_dir),
        per_device_train_batch_size=1,
        gradient_accumulation_steps=args.grad_accum,
        num_train_epochs=args.epochs,
        max_steps=args.max_steps,
        learning_rate=args.lr,
        bf16=True,
        logging_steps=1,
        save_strategy=args.save_strategy,
        optim=args.optim,
        lr_scheduler_type="cosine",
        warmup_steps=args.warmup_steps,
        weight_decay=args.weight_decay,
        max_grad_norm=1.0,
        report_to="none",
        remove_unused_columns=False,
        dataloader_num_workers=0,
        seed=42,
    )

    class AnchoredLoRATrainer(Trainer):
        def __init__(self, *t_args, **t_kwargs):
            super().__init__(*t_args, **t_kwargs)
            self._ce_sum = 0.0
            self._l2_sum = 0.0
            self._micro_cnt = 0

        def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
            if return_outputs:
                ce_loss, outputs = super().compute_loss(
                    model, inputs, return_outputs=True, num_items_in_batch=num_items_in_batch
                )
            else:
                ce_loss = super().compute_loss(
                    model, inputs, return_outputs=False, num_items_in_batch=num_items_in_batch
                )
                outputs = None

            loss = ce_loss
            l2_val = 0.0
            if args.lora_l2_anchor > 0.0:
                l2_terms = [
                    p.float().pow(2).sum().to(ce_loss.device)
                    for n, p in model.named_parameters()
                    if p.requires_grad and "lora_B" in n
                ]
                l2_b = sum(l2_terms) if l2_terms else ce_loss.new_zeros(())
                raw_l2 = args.lora_l2_anchor * l2_b
                l2_val = float(raw_l2.detach().item())
                # Keep effective L2 penalty invariant to gradient accumulation when Trainer pre-scales by num_items_in_batch
                if num_items_in_batch is not None and getattr(self, "model_accepts_loss_kwargs", False):
                    loss = ce_loss + raw_l2 / max(1, self.args.gradient_accumulation_steps)
                else:
                    loss = ce_loss + raw_l2

            self._ce_sum += float(ce_loss.detach().item())
            self._l2_sum += l2_val
            self._micro_cnt += 1
            return (loss, outputs) if return_outputs else loss

        def log(self, logs: dict[str, float], *t_args, **t_kwargs) -> None:
            if self._micro_cnt > 0 and "loss" in logs:
                enriched = dict(logs)
                if getattr(self, "model_accepts_loss_kwargs", False):
                    steps_in_window = max(1.0, self._micro_cnt / max(1, self.args.gradient_accumulation_steps))
                    enriched["ce_loss"] = round(self._ce_sum / steps_in_window, 5)
                else:
                    enriched["ce_loss"] = round(self._ce_sum / self._micro_cnt, 5)
                enriched["l2_loss"] = round(self._l2_sum / self._micro_cnt, 5)
                self._ce_sum = 0.0
                self._l2_sum = 0.0
                self._micro_cnt = 0
                super().log(enriched, *t_args, **t_kwargs)
                return
            super().log(logs, *t_args, **t_kwargs)

    gguf_out_dir = out_dir / "gguf_loras"
    exported_ckpts: set[str] = set()

    class ExportOnSaveCallback(TrainerCallback):
        def on_save(self, cb_args, state, control, **kwargs):
            if args.skip_export:
                return control
            ckpt = out_dir / f"checkpoint-{state.global_step}"
            if ckpt.is_dir() and (ckpt / "adapter_model.safetensors").exists() and ckpt.name not in exported_ckpts:
                gguf_out_dir.mkdir(parents=True, exist_ok=True)
                ep_num = max(1, int(round(state.epoch or len(exported_ckpts) + 1)))
                out_gguf = gguf_out_dir / f"{args.prefix}-epoch{ep_num}.gguf"
                export_peft_to_qwen4_gguf(
                    ckpt,
                    out_gguf,
                    adapter_name=f"Qwen4-35B-A3B-RSI-{args.prefix.upper()}-Epoch{ep_num}",
                )
                exported_ckpts.add(ckpt.name)
            return control

    trainer = AnchoredLoRATrainer(
        model=model,
        args=train_args,
        train_dataset=train_ds,
        data_collator=exact_collator,
        callbacks=[ExportOnSaveCallback()],
    )
    print(f"[train] Starting {args.prefix} ({args.max_seq_len} ctx, lr={args.lr}, wd={args.weight_decay}, l2_anchor={args.lora_l2_anchor}, n={len(train_ds)})...", flush=True)
    t_train = time.time()
    stats = trainer.train()
    peak_gb = torch.cuda.max_memory_allocated() / 1e9 if torch.cuda.is_available() else 0.0
    print(f"[train] Finished in {(time.time()-t_train)/60:.1f} min | peak_vram={peak_gb:.2f} GB | stats={stats}", flush=True)

    if args.skip_export:
        print("=== SKIP EXPORT (--skip-export) ===", flush=True)
        return

    final_hf = out_dir / "lora_hf_final"
    model.save_pretrained(str(final_hf))
    tokenizer.save_pretrained(str(final_hf))

    # Export any remaining epoch checkpoints + final to exact qwen4exp GGUF LoRA
    gguf_out_dir.mkdir(parents=True, exist_ok=True)
    ckpts = sorted(
        [p for p in out_dir.glob("checkpoint-*") if p.is_dir() and (p / "adapter_model.safetensors").exists()],
        key=lambda p: int(p.name.split("-")[-1]),
    )
    for ep_idx, ckpt in enumerate(ckpts, start=1):
        out_gguf = gguf_out_dir / f"{args.prefix}-epoch{ep_idx}.gguf"
        if out_gguf.exists():
            continue
        export_peft_to_qwen4_gguf(
            ckpt,
            out_gguf,
            adapter_name=f"Qwen4-35B-A3B-RSI-{args.prefix.upper()}-Epoch{ep_idx}",
        )
    export_peft_to_qwen4_gguf(
        final_hf,
        gguf_out_dir / f"{args.prefix}-final.gguf",
        adapter_name=f"Qwen4-35B-A3B-RSI-{args.prefix.upper()}-Final",
    )
    print("=== ALL DONE ===", flush=True)


if __name__ == "__main__":
    main()
