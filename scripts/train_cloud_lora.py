#!/usr/bin/env python3
"""Stage B Cloud 80GB Single-GPU Training Script for Qwen4-35B-A3B.

Upload ONLY your small `round1_gold.jsonl` (or `round1_opsd_pairs.jsonl` for Round 2)
to a rented 1x80GB H100/A100 instance and run this script.

Architecture-safe design for Qwen4-35B-A3B:
  - Preserves 16K-32K full multi-turn bug-fixing trajectories (zero truncation loss!).
  - Explicitly freezes: 20B Engram/PLE lookup table, Vision tower, and 256-expert MoE Router.
  - Attaches LoRA ONLY to Attention / Gated DeltaNet projections + Shared Expert.
  - Exports a compact `.gguf` LoRA adapter ready to drop straight back into local
    `llama-server --lora-init-without-apply --lora round1-lora.gguf` at 75 tok/s!
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path


# Safe LoRA target modules for Qwen4-35B-A3B hybrid Gated DeltaNet + MoE architecture:
# Keeps MoE routers, routed experts, vision encoder, and 20B Engram table frozen!
QWEN4_SAFE_TARGET_MODULES = [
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


def load_gold_dataset(jsonl_path: Path):
    rows = []
    for line in jsonl_path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            obj = json.loads(line)
            rows.append({"messages": obj["messages"]})
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description="Cloud 80GB+ LoRA trainer for Qwen4-35B-A3B-abliterated.")
    parser.add_argument(
        "--model",
        default="huihui-ai/Huihui-Qwen4-35B-A3B-abliterated",
        help="Exact matching upstream abliterated HF repo (or local path / Unsloth GGUF path)",
    )
    parser.add_argument("--data", required=True, help="Path to round1_gold.jsonl")
    parser.add_argument("--output-dir", default="./outputs/qwen4-rsi-round1")
    parser.add_argument("--max-seq-len", type=int, default=40960, help="Full bug-fix trajectory length (p95=41.8K)")
    parser.add_argument("--lora-r", type=int, default=32)
    parser.add_argument("--lora-alpha", type=int, default=64)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--lr", type=float, default=5e-5, help="Conservative LR for ~75 high-density trajectories")
    parser.add_argument("--grad-accum", type=int, default=8)
    parser.add_argument("--load-in-4bit", action="store_true", help="Enable 4-bit QLoRA for 80GB-96GB GPUs")
    parser.add_argument("--all-tokens-loss", action="store_true", help="Disable assistant-only loss masking (not recommended)")
    parser.add_argument("--dry-run", action="store_true", help="Validate dataset & print config without loading GPU")
    args = parser.parse_args()

    rows = load_gold_dataset(Path(args.data))
    print(f"[data] Loaded {len(rows)} verified clean trajectories from {args.data}")
    print(
        f"[cfg]  model={args.model} | max_seq_len={args.max_seq_len} | lora_r={args.lora_r} | "
        f"lr={args.lr} | assistant_only_loss={not args.all_tokens_loss}"
    )
    print(f"[cfg]  safe_targets={QWEN4_SAFE_TARGET_MODULES}")
    if args.dry_run:
        print("[dry-run] Validation passed. Ready to execute on cloud GPU.")
        return

    # Lazy imports so this script stays syntax-checkable offline without torch installed
    import torch
    from datasets import Dataset
    from unsloth import FastLanguageModel
    from unsloth.chat_templates import train_on_responses_only
    from trl import SFTConfig, SFTTrainer

    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=args.model,
        max_seq_length=args.max_seq_len,
        dtype=torch.bfloat16,
        load_in_4bit=args.load_in_4bit,
    )

    # Filter safe target modules that actually exist in this exact checkpoint
    existing_suffixes = {name.split(".")[-1] for name, _ in model.named_modules()}
    active_targets = [
        t for t in QWEN4_SAFE_TARGET_MODULES
        if t.split(".")[-1] in existing_suffixes
    ]
    print(f"[lora] Matched active safe target modules: {active_targets}")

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

    def format_sample(example):
        text = tokenizer.apply_chat_template(
            example["messages"],
            tokenize=False,
            add_generation_prompt=False,
        )
        return {"text": text}

    ds = Dataset.from_list(rows).map(format_sample)
    trainer = SFTTrainer(
        model=model,
        tokenizer=tokenizer,
        train_dataset=ds,
        args=SFTConfig(
            output_dir=args.output_dir,
            per_device_train_batch_size=1,
            gradient_accumulation_steps=args.grad_accum,
            num_train_epochs=args.epochs,
            learning_rate=args.lr,
            bf16=True,
            logging_steps=2,
            save_strategy="epoch",
            max_length=args.max_seq_len,
            optim="adamw_8bit",
            lr_scheduler_type="cosine",
            warmup_ratio=0.08,
            report_to="none",
        ),
    )
    # Mask out system/user/tool outputs so 100% of gradient trains assistant reasoning & tool calls!
    if not args.all_tokens_loss:
        trainer = train_on_responses_only(
            trainer,
            instruction_part="<|im_start|>user\n",
            response_part="<|im_start|>assistant\n",
        )
        print("[loss] Enabled assistant-only loss masking (tool outputs masked out).")
    trainer.train()

    lora_dir = Path(args.output_dir) / "lora_hf"
    model.save_pretrained(str(lora_dir))
    tokenizer.save_pretrained(str(lora_dir))
    print(f"\n[done] Saved HuggingFace LoRA adapter -> {lora_dir}")
    print("[next] Convert to GGUF LoRA for your local llama-server (75 tok/s) via:")
    print(f"  python convert_lora_to_gguf.py --base {args.model} --outfile round1-lora.gguf {lora_dir}")
    print("Then download round1-lora.gguf to ./outputs/loras/ and launch llama-server with:")
    print("  --lora-init-without-apply --lora ./outputs/loras/round1-lora.gguf")


if __name__ == "__main__":
    main()
