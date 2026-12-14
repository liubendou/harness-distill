#!/usr/bin/env python3
"""Round 2 Cloud 80GB Trainer: Cross-Lingual On-Policy Self-Distillation (OPSD + COPSD)
for Qwen4-35B-A3B.

Uses ONE shared frozen base model in VRAM (zero double-model memory overhead!):
  - Student forward (with LoRA active, naked prompt): produces student logits on assistant tokens.
  - Teacher forward (`torch.no_grad()`, privileged Skill Card + cross-lingual reference in prompt):
    produces dense per-token target distribution over the SAME assistant trajectory.
  - Optimizes reverse/forward KL divergence (plus small NLL anchor) ONLY on Attention/Gated DeltaNet
    + Shared Expert LoRA adapters, keeping 20B Engram, Vision, and 256-expert MoE Router frozen.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from train_cloud_lora import QWEN4_SAFE_TARGET_MODULES


def load_opsd_pairs(path: Path) -> list[dict]:
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            rows.append(json.loads(line))
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description="Cloud 80GB OPSD+COPSD trainer for Qwen4-35B-A3B.")
    parser.add_argument("--model", default="Qwen/Qwen4-35B-A3B")
    parser.add_argument("--init-lora", default=None, help="Optional Round-1 HF LoRA checkpoint to continue from")
    parser.add_argument("--data", required=True, help="Path to round1_opsd_pairs.jsonl")
    parser.add_argument("--output-dir", default="./outputs/qwen4-rsi-round2-opsd")
    parser.add_argument("--max-seq-len", type=int, default=16384)
    parser.add_argument("--lora-r", type=int, default=32)
    parser.add_argument("--lora-alpha", type=int, default=64)
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--lr", type=float, default=5e-5)
    parser.add_argument("--kl-temp", type=float, default=1.0)
    parser.add_argument("--nll-weight", type=float, default=0.1, help="Small CE anchor for stability")
    parser.add_argument("--grad-accum", type=int, default=8)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    pairs = load_opsd_pairs(Path(args.data))
    print(f"[opsd] Loaded {len(pairs)} cross-lingual teacher-student pairs from {args.data}")
    if args.dry_run:
        print("[dry-run] OPSD dataset validated cleanly.")
        return

    import torch
    import torch.nn.functional as F
    from unsloth import FastLanguageModel

    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=args.model,
        max_seq_length=args.max_seq_len,
        dtype=torch.bfloat16,
        load_in_4bit=False,
    )
    existing_suffixes = {name.split(".")[-1] for name, _ in model.named_modules()}
    active_targets = [t for t in QWEN4_SAFE_TARGET_MODULES if t.split(".")[-1] in existing_suffixes]

    model = FastLanguageModel.get_peft_model(
        model,
        r=args.lora_r,
        target_modules=active_targets,
        lora_alpha=args.lora_alpha,
        lora_dropout=0.0,
        bias="none",
        use_gradient_checkpointing="unsloth",
        random_state=42,
    )
    if args.init_lora:
        model.load_adapter(args.init_lora, adapter_name="default")

    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=args.lr,
        weight_decay=0.01,
    )
    model.train()

    step = 0
    for epoch in range(args.epochs):
        optimizer.zero_grad()
        for idx, item in enumerate(pairs, 1):
            student_msgs = item["student_messages"]
            teacher_msgs = [dict(m) for m in student_msgs]
            for m in teacher_msgs:
                if m.get("role") == "user":
                    m["content"] = item["teacher_privileged_prompt"]
                    break

            # Build aligned prefix/completion split so KL is computed strictly on assistant completion tokens
            prefix_s = tokenizer.apply_chat_template(student_msgs[:2], tokenize=False, add_generation_prompt=True)
            full_s = tokenizer.apply_chat_template(student_msgs, tokenize=False, add_generation_prompt=False)
            prefix_t = tokenizer.apply_chat_template(teacher_msgs[:2], tokenize=False, add_generation_prompt=True)
            full_t = tokenizer.apply_chat_template(teacher_msgs, tokenize=False, add_generation_prompt=False)

            s_ids = tokenizer(full_s, return_tensors="pt", truncation=True, max_length=args.max_seq_len).input_ids.to(model.device)
            t_ids = tokenizer(full_t, return_tensors="pt", truncation=True, max_length=args.max_seq_len).input_ids.to(model.device)
            s_pref_len = len(tokenizer(prefix_s, add_special_tokens=False).input_ids)
            t_pref_len = len(tokenizer(prefix_t, add_special_tokens=False).input_ids)

            s_comp_len = s_ids.shape[1] - s_pref_len
            t_comp_len = t_ids.shape[1] - t_pref_len
            align_len = min(s_comp_len, t_comp_len) - 1
            if align_len <= 4:
                continue

            # 1. Shared-base Teacher forward (privileged Skill Card in prompt, no grad)
            with torch.no_grad():
                t_logits = model(input_ids=t_ids).logits[:, t_pref_len - 1 : t_pref_len - 1 + align_len, :]
                t_probs = F.softmax(t_logits / args.kl_temp, dim=-1)

            # 2. Student forward (naked prompt, LoRA gradients enabled)
            s_logits = model(input_ids=s_ids).logits[:, s_pref_len - 1 : s_pref_len - 1 + align_len, :]
            s_log_probs = F.log_softmax(s_logits / args.kl_temp, dim=-1)

            kl_loss = F.kl_div(s_log_probs, t_probs, reduction="batchmean") * (args.kl_temp ** 2) / align_len
            targets = s_ids[:, s_pref_len : s_pref_len + align_len]
            nll_loss = F.cross_entropy(s_logits.reshape(-1, s_logits.size(-1)), targets.reshape(-1))
            loss = (kl_loss + args.nll_weight * nll_loss) / args.grad_accum
            loss.backward()

            if idx % args.grad_accum == 0 or idx == len(pairs):
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                optimizer.zero_grad()
                step += 1
                print(
                    f"[epoch {epoch+1} step {step}] kl={kl_loss.item():.4f} nll={nll_loss.item():.4f} align_toks={align_len}",
                    flush=True,
                )

    out_dir = Path(args.output_dir) / "lora_hf"
    out_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(out_dir))
    tokenizer.save_pretrained(str(out_dir))
    print(f"[done] Saved OPSD+COPSD LoRA -> {out_dir}")


if __name__ == "__main__":
    main()
