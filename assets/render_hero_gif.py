#!/usr/bin/env python3
"""Render a crisp animated Before/After hero GIF for README.md from benchmark results.

Reads Round-1, Round-2, Holdout-20, Holdout-30, and Union Oracle metrics directly
from `benchmarks/results/` via `benchmarks/reproduce_report.py::load_all_metrics()`.
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from benchmarks.reproduce_report import load_all_metrics


def main() -> None:
    from PIL import Image, ImageDraw, ImageFont

    m = load_all_metrics()
    f1 = m.get("funnel", {})
    f2 = m.get("round2_funnel", {})
    r1 = m.get("holdout_combined", {})
    r2 = m.get("round2_vs_base_combined", {})
    zh2 = m.get("round2_vs_base_zh", {})
    h30_r1 = m.get("holdout30_r1_vs_base", {})
    h30_r2 = m.get("holdout30_r2_vs_base", {})
    u30 = m.get("holdout30_union_r1_r2_pass", 36)

    W, H = 960, 460
    BG = (11, 16, 32)
    CARD = (19, 28, 49)
    BORDER = (34, 48, 76)
    TEXT = (241, 245, 249)
    MUTED = (148, 163, 184)
    GRAY = (100, 116, 139)
    BLUE = (59, 130, 246)
    GREEN = (16, 185, 129)
    AMBER = (245, 158, 11)
    VIOLET = (139, 92, 246)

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

    f_title = load_font(21, bold=True)
    f_sub = load_font(12, bold=False)
    f_head = load_font(14, bold=True)
    f_lbl = load_font(12, bold=True)
    f_val = load_font(12, bold=True)
    f_small = load_font(11, bold=False)

    f1_tot = max(1, f1.get("total_tasks", 40))
    f1_l1 = f1.get("l1_baseline_solved", 19)
    f1_l2 = f1_l1 + f1.get("l2_multi_harness_recovered", 14)
    f1_l3 = f1.get("total_solved", 39)

    f2_tot = max(1, f2.get("total_tasks", 49))
    f2_l3 = f2.get("total_solved", 33)

    h20_base = r1.get("base_total_pass", 11)
    h20_r1 = r1.get("lora_total_pass", 16)
    h20_r2 = r2.get("lora_total_pass", 17)
    zh_base = zh2.get("base_total_pass", 4)
    zh_r2 = zh2.get("lora_total_pass", 9)

    h30_b = h30_r1.get("base_total_pass", 23)
    h30_1 = h30_r1.get("lora_total_pass", 30)
    h30_2 = h30_r2.get("lora_total_pass", 28)

    frames: list[Image.Image] = []
    durations: list[int] = []
    total_steps = 18

    for step in range(total_steps + 6):
        t = min(1.0, step / float(total_steps))
        ease = 1.0 - (1.0 - t) ** 3

        img = Image.new("RGB", (W, H), BG)
        d = ImageDraw.Draw(img)

        d.text((28, 20), "HarnessDistill v0.3.0 · Round-1 + Round-2 RSI + Holdout-30", fill=TEXT, font=f_title)
        d.text((28, 50), "Qwen4-35B-A3B · 95.7 MB GGUF LoRA · R1 ¥13.75 ($1.90) / R2 <¥20 · 8 GB 3-Tier Offload", fill=MUTED, font=f_sub)

        # Left Card: Holdout-20 R1 -> R2
        d.rounded_rectangle([28, 82, 466, 412], radius=12, fill=CARD, outline=BORDER, width=2)
        d.text((46, 100), "Holdout-20 Naked A/B (20 Bugs · 40 Trials)", fill=TEXT, font=f_head)

        rows_left = [
            ("EN+ZH Base -> R1 -> R2", h20_base/40, h20_r1/40, h20_r2/40, GREEN, f"{100*h20_base/40:.1f}% -> {100*h20_r2/40:.1f}%"),
            ("ZH Naked (5W/0L p=0.031)", zh_base/20, 8/20, zh_r2/20, AMBER, f"{100*zh_base/20:.1f}% -> {100*zh_r2/20:.1f}%"),
        ]
        y = 140
        for label, b_f, r1_f, r2_f, col, val_txt in rows_left:
            d.text((46, y), label, fill=TEXT, font=f_lbl)
            d.text((446, y), val_txt, fill=col, font=f_val, anchor="ra")
            d.rounded_rectangle([46, y + 20, 446, y + 30], radius=4, fill=(30, 41, 59))
            d.rounded_rectangle([46, y + 20, 46 + max(6, int(400 * b_f * ease)), y + 30], radius=4, fill=GRAY)
            d.rounded_rectangle([46, y + 34, 446, y + 44], radius=4, fill=(30, 41, 59))
            d.rounded_rectangle([46, y + 34, 46 + max(6, int(400 * r1_f * ease)), y + 44], radius=4, fill=BLUE)
            d.rounded_rectangle([46, y + 48, 446, y + 60], radius=4, fill=(30, 41, 59))
            d.rounded_rectangle([46, y + 48, 46 + max(6, int(400 * r2_f * ease)), y + 60], radius=4, fill=col)
            y += 88

        # Funnel summary strip inside left card
        d.text((46, 316), "R1 Harvest Funnel (40 bugs)", fill=TEXT, font=f_lbl)
        d.text((446, 316), f"{f1_l1}->{f1_l2}->{f1_l3}/40 ({100*f1_l3/f1_tot:.1f}%)", fill=GREEN, font=f_val, anchor="ra")
        d.rounded_rectangle([46, 336, 446, 350], radius=5, fill=(30, 41, 59))
        d.rounded_rectangle([46, 336, 46 + max(6, int(400 * (f1_l3/f1_tot) * ease)), 350], radius=5, fill=GREEN)

        d.rounded_rectangle([46, 364, 446, 398], radius=8, fill=(15, 23, 42), outline=(51, 65, 85))
        d.rectangle([58, 376, 68, 386], fill=GRAY)
        d.text((74, 374), "Base", fill=MUTED, font=f_small)
        d.rectangle([126, 376, 136, 386], fill=BLUE)
        d.text((142, 374), "R1-ep3", fill=TEXT, font=f_small)
        d.rectangle([206, 376, 216, 386], fill=GREEN)
        d.text((222, 374), "R2-ep3", fill=TEXT, font=f_small)
        d.text((284, 374), "Repos 2/5 -> 4/5", fill=AMBER, font=f_small)

        # Right Card: Holdout-30 & Union Oracle
        d.rounded_rectangle([494, 82, 932, 412], radius=12, fill=CARD, outline=BORDER, width=2)
        d.text((512, 100), "Holdout-30 (+Django-10 · 60 Paired Trials)", fill=TEXT, font=f_head)

        bars_right = [
            ("Base (3/6 repos)", h30_b/60, GRAY, f"{h30_b}/60 ({100*h30_b/60:.1f}%)"),
            ("R1-ep3 (ZH p=0.03516)", h30_1/60, BLUE, f"{h30_1}/60 ({100*h30_1/60:.1f}%)"),
            ("R2-ep3 (5/6 repos)", h30_2/60, GREEN, f"{h30_2}/60 ({100*h30_2/60:.1f}%)"),
            ("R1 | R2 Union Oracle", u30/60, VIOLET, f"{u30}/60 ({100*u30/60:.1f}%)"),
        ]
        y = 142
        for label, frac, col, val_txt in bars_right:
            d.text((512, y), label, fill=TEXT, font=f_lbl)
            d.text((912, y), val_txt, fill=col, font=f_val, anchor="ra")
            d.rounded_rectangle([512, y + 20, 912, y + 38], radius=5, fill=(30, 41, 59))
            d.rounded_rectangle([512, y + 20, 512 + max(6, int(400 * frac * ease)), y + 38], radius=5, fill=col)
            y += 54

        d.rounded_rectangle([512, 364, 912, 398], radius=8, fill=(15, 23, 42), outline=(51, 65, 85))
        d.text((524, 374), f"R2 Funnel: {f2_l3}/{f2_tot} | 8 GB offload=39 · tail_prune 8K", fill=(196, 181, 253), font=f_small)

        # Footer
        d.text((28, 428), "Explore: liubendou.github.io/harness-distill  |  Verify: python3 benchmarks/reproduce_report.py --json", fill=MUTED, font=f_small)

        frames.append(img.convert("P", palette=Image.ADAPTIVE, colors=96))
        durations.append(75 if step < total_steps else 500)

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
