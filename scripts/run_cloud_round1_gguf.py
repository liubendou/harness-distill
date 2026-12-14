#!/usr/bin/env python3
"""Production Cloud Round-1 GGUF-Packed 40K LoRA Trainer + Exact qwen4exp GGUF LoRA Exporter.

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
    """Convert OpenAI-format JSON-string tool_call arguments to dicts required by Qwen4 Jinja template."""
    out: list[dict[str, Any]] = []
    for raw in messages:
        m = copy.deepcopy(raw)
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


def build_tokenized_dataset(jsonl_path: Path, tokenizer, max_seq_len: int) -> list[dict[str, list[int]]]:
    rows = []
    for line in jsonl_path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            rows.append(json.loads(line))

    examples = []
    lengths = []
    ratios = []
    truncated = 0
    for idx, row in enumerate(rows):
        msgs = normalize_messages_for_qwen4(row["messages"])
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
        if len(input_ids) > max_seq_len:
            truncated += 1
            input_ids = input_ids[:max_seq_len]
            asst_mask = asst_mask[:max_seq_len]
        labels = [tok if m == 1 else -100 for tok, m in zip(input_ids, asst_mask)]
        n_asst = sum(1 for m in asst_mask if m == 1)
        assert n_asst > 0, f"Sample {idx} has 0 supervised assistant tokens!"
        lengths.append(len(input_ids))
        ratios.append(n_asst / len(input_ids))
        examples.append({
            "input_ids": input_ids,
            "attention_mask": [1] * len(input_ids),
            "labels": labels,
        })

    s_len = sorted(lengths)
    n = len(s_len)
    print(
        f"[dataset] n={n} | truncated(>{max_seq_len})={truncated} | "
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
    parser.add_argument("--data", default="/root/work/cloud_upload_bundle/round1_gold.jsonl")
    parser.add_argument("--output-dir", default="/root/work/outputs/qwen4-rsi-round1")
    parser.add_argument("--max-seq-len", type=int, default=40960)
    parser.add_argument("--lora-r", type=int, default=32)
    parser.add_argument("--lora-alpha", type=int, default=64)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--lr", type=float, default=5e-5)
    parser.add_argument("--grad-accum", type=int, default=8)
    parser.add_argument("--verify-dataset-only", action="store_true")
    parser.add_argument("--export-only-dir", default="", help="Only convert existing HF adapter dir to GGUF")
    args = parser.parse_args()

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.export_only_dir:
        src = Path(args.export_only_dir)
        export_peft_to_qwen4_gguf(src, out_dir / f"{src.name}.gguf", adapter_name=src.name)
        return

    if not args.verify_dataset_only:
        import unsloth  # noqa: F401  # Must be imported before transformers for full 2x speed/VRAM patches

    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(args.model_dir, trust_remote_code=True)
    examples = build_tokenized_dataset(Path(args.data), tokenizer, args.max_seq_len)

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
    from transformers import Trainer, TrainingArguments

    t0 = time.time()
    print(f"[load] Loading {args.model_dir}/{args.gguf_file} (gguf_packed=True)...", flush=True)
    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=args.model_dir,
        gguf_file=args.gguf_file,
        gguf_packed=True,
        max_seq_length=args.max_seq_len,
        dtype=torch.bfloat16,
        load_in_4bit=False,
        text_only=True,
        trust_remote_code=True,
    )
    print(f"[load] Loaded in {time.time()-t0:.1f}s | VRAM={torch.cuda.memory_allocated()/1e9:.2f} GB", flush=True)

    model = FastLanguageModel.get_peft_model(
        model,
        r=args.lora_r,
        target_modules=SAFE_TARGET_MODULES,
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
        learning_rate=args.lr,
        bf16=True,
        logging_steps=1,
        save_strategy="epoch",
        optim="adamw_8bit",
        lr_scheduler_type="cosine",
        warmup_steps=3,
        weight_decay=0.01,
        max_grad_norm=1.0,
        report_to="none",
        remove_unused_columns=False,
        dataloader_num_workers=0,
        seed=42,
    )

    trainer = Trainer(
        model=model,
        args=train_args,
        train_dataset=train_ds,
        data_collator=exact_collator,
    )
    print("[train] Starting Round 1 40K LoRA training...", flush=True)
    t_train = time.time()
    stats = trainer.train()
    print(f"[train] Finished in {(time.time()-t_train)/60:.1f} min | stats={stats}", flush=True)

    final_hf = out_dir / "lora_hf_final"
    model.save_pretrained(str(final_hf))
    tokenizer.save_pretrained(str(final_hf))

    # Export EVERY epoch checkpoint + final to exact qwen4exp GGUF LoRA
    gguf_out_dir = out_dir / "gguf_loras"
    gguf_out_dir.mkdir(parents=True, exist_ok=True)
    ckpts = sorted(
        [p for p in out_dir.glob("checkpoint-*") if p.is_dir() and (p / "adapter_model.safetensors").exists()],
        key=lambda p: int(p.name.split("-")[-1]),
    )
    for ep_idx, ckpt in enumerate(ckpts, start=1):
        export_peft_to_qwen4_gguf(
            ckpt,
            gguf_out_dir / f"round1-epoch{ep_idx}.gguf",
            adapter_name=f"Qwen4-35B-A3B-RSI-Round1-Epoch{ep_idx}",
        )
    export_peft_to_qwen4_gguf(
        final_hf,
        gguf_out_dir / "round1-final.gguf",
        adapter_name="Qwen4-35B-A3B-RSI-Round1-Final",
    )
    print("=== ALL DONE ===", flush=True)


if __name__ == "__main__":
    main()
