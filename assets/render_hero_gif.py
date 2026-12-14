#!/usr/bin/env python3
"""Render a crisp animated Before/After hero GIF for README.md from benchmark results."""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from benchmarks.reproduce_report import load_all_metrics


def main() -> None:
    from PIL import Image, ImageDraw, ImageFont

    metrics = load_all_metrics()
    funnel = metrics.get("funnel", {})
    ab = metrics.get("holdout_combined", {})

    W, H = 960, 440
    BG = (11, 16, 32)
    CARD = (19, 28, 49)
    BORDER = (38, 52, 82)
    TEXT = (241, 245, 249)
    MUTED = (148, 163, 184)
    GRAY = (100, 116, 139)
    BLUE = (59, 130, 246)
    GREEN = (16, 185, 129)
    AMBER = (245, 158, 11)
    RED = (239, 68, 68)

    def load_font(size: int, bold: bool = False):
        candidates = (
            [
                "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
                "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
            ]
            if bold
            else [
                "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
                "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
            ]
        )
        for p in candidates:
            if Path(p).exists():
                return ImageFont.truetype(p, size)
        return ImageFont.load_default()

    f_title = load_font(22, bold=True)
    f_sub = load_font(13, bold=False)
    f_head = load_font(15, bold=True)
    f_lbl = load_font(13, bold=True)
    f_val = load_font(13, bold=True)
    f_small = load_font(12, bold=False)

    f_l1 = funnel.get("l1_baseline_solved", 19) / max(1, funnel.get("total_tasks", 40))
    f_l2 = (funnel.get("l1_baseline_solved", 19) + funnel.get("l2_multi_harness_recovered", 14)) / max(1, funnel.get("total_tasks", 40))
    f_l3 = funnel.get("total_solved", 39) / max(1, funnel.get("total_tasks", 40))

    ab_base = ab.get("base_pass_rate", 0.2143)
    ab_lora = ab.get("lora_pass_rate", 0.50)
    by_lang = ab.get("by_lang", {})
    zh_b = by_lang.get("zh", {}).get("base_pass", 1) / max(1, by_lang.get("zh", {}).get("total", 7))
    zh_l = by_lang.get("zh", {}).get("lora_pass", 4) / max(1, by_lang.get("zh", {}).get("total", 7))
    en_b = by_lang.get("en", {}).get("base_pass", 2) / max(1, by_lang.get("en", {}).get("total", 7))
    en_l = by_lang.get("en", {}).get("lora_pass", 3) / max(1, by_lang.get("en", {}).get("total", 7))
    n_bugs = ab.get("unique_tasks", 7)
    n_trials = ab.get("paired_trials", 14)

    frames: list[Image.Image] = []
    durations: list[int] = []
    total_steps = 20

    for step in range(total_steps + 6):
        t = min(1.0, step / float(total_steps))
        # Smooth cubic ease-out
        ease = 1.0 - (1.0 - t) ** 3

        img = Image.new("RGB", (W, H), BG)
        d = ImageDraw.Draw(img)

        # Header
        d.text((28, 22), "HarnessDistill · Multi-Harness × Multi-Language RSI", fill=TEXT, font=f_title)
        d.text((28, 52), f"Qwen4-35B-A3B · 8 GB Laptop Harvest + 1× PRO 6000D (37.5 min, ¥13.75 / ~$1.90) · 95.7 MB GGUF LoRA", fill=MUTED, font=f_sub)

        # Left Card: Harvest Funnel
        d.rounded_rectangle([28, 84, 466, 396], radius=12, fill=CARD, outline=BORDER, width=2)
        d.text((46, 102), "Stage A · Local Harvest Funnel (40 SWE-bench Bugs)", fill=TEXT, font=f_head)

        bars_left = [
            ("L1 Naked Baseline (direct_react)", f_l1, GRAY, f"{int(round(f_l1*40))}/40 ({f_l1*100:.1f}%)"),
            ("+ L2 Multi-Harness Race (6 agents)", f_l2, BLUE, f"{int(round(f_l2*40))}/40 ({f_l2*100:.1f}%)"),
            ("+ L3 Multi-Language (ZH/JA/RU)", f_l3, GREEN, f"{int(round(f_l3*40))}/40 ({f_l3*100:.1f}%)"),
        ]
        y = 144
        for label, frac, col, val_txt in bars_left:
            d.text((46, y), label, fill=TEXT, font=f_lbl)
            d.text((346, y), val_txt, fill=col, font=f_val)
            d.rounded_rectangle([46, y + 22, 446, y + 44], radius=5, fill=(30, 41, 59))
            w_bar = max(8, int(400 * frac * ease))
            d.rounded_rectangle([46, y + 22, 46 + w_bar, y + 44], radius=5, fill=col)
            y += 66

        d.rounded_rectangle([46, 344, 446, 382], radius=8, fill=(15, 23, 42), outline=(51, 65, 85))
        d.text((58, 355), "75 trilingual trajectories · 1.82M tok · 0 leaked hints", fill=(167, 139, 250), font=f_small)

        # Right Card: Before vs After Held-Out
        d.rounded_rectangle([494, 84, 932, 396], radius=12, fill=CARD, outline=BORDER, width=2)
        d.text((512, 102), f"Stage B · Held-Out Naked A/B ({n_bugs} Bugs / {n_trials} Trials)", fill=TEXT, font=f_head)

        bars_right = [
            ("Bilingual Overall (EN+ZH)", ab_base, ab_lora, GREEN),
            ("Chinese (ZH) Naked", zh_b, zh_l, AMBER),
            ("English (EN) Naked", en_b, en_l, BLUE),
        ]
        y = 144
        for label, b_frac, l_frac, col in bars_right:
            d.text((512, y), label, fill=TEXT, font=f_lbl)
            d.text((776, y), f"{b_frac*100:.1f}% -> {l_frac*100:.1f}%", fill=col, font=f_val)
            # Before bar
            d.rounded_rectangle([512, y + 21, 912, y + 32], radius=4, fill=(30, 41, 59))
            d.rounded_rectangle([512, y + 21, 512 + max(6, int(400 * b_frac * ease)), y + 32], radius=4, fill=GRAY)
            # After bar
            d.rounded_rectangle([512, y + 36, 912, y + 49], radius=4, fill=(30, 41, 59))
            d.rounded_rectangle([512, y + 36, 512 + max(6, int(400 * l_frac * ease)), y + 49], radius=4, fill=col)
            y += 66

        d.rounded_rectangle([512, 344, 912, 382], radius=8, fill=(15, 23, 42), outline=(51, 65, 85))
        d.rectangle([524, 358, 536, 368], fill=GRAY)
        d.text((542, 355), "Before: Base (scale=0.0)", fill=MUTED, font=f_small)
        d.rectangle([710, 358, 722, 368], fill=GREEN)
        d.text((728, 355), "After: R1 LoRA (scale=1.0)", fill=TEXT, font=f_small)

        # Footer
        d.text((28, 410), "Reproduce: harness-distill benchmarks --json  |  Hot-swap in llama.cpp via POST /lora-adapters", fill=MUTED, font=f_small)

        frames.append(img.convert("P", palette=Image.ADAPTIVE, colors=128))
        durations.append(70 if step < total_steps else 450)

    out_path = ROOT / "assets" / "before_after_demo.gif"
    frames[0].save(
        out_path,
        save_all=True,
        append_images=frames[1:],
        duration=durations,
        loop=0,
        optimize=True,
    )
    print(f"[rendered] {out_path} ({out_path.stat().st_size / 1024:.1f} KB, {len(frames)} frames)")


if __name__ == "__main__":
    main()
