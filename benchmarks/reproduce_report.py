#!/usr/bin/env python3
"""Reproducible statistical reporter for HarnessDistill (Round-1, Round-2, Holdout-30, Django-10).

Reads saved JSON benchmark artifacts in `benchmarks/results/` and computes:
  - Funnel harvest progression (L1 baseline -> +L2 multi-harness -> +L3 multi-language)
  - Held-out naked A/B pass rates (Base vs R1-ep3 vs R2-ep3 vs blend_50_50)
  - Paired McNemar exact binomial p-values (discordant wins vs regressions)
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

RESULTS_DIR = Path(__file__).resolve().parent / "results"


def _exact_mcnemar_pvalue(b_wins: int, c_losses: int) -> tuple[float, float]:
    """Exact binomial test on discordant pairs: (one_sided_p, two_sided_p)."""
    n = b_wins + c_losses
    if n == 0:
        return 1.0, 1.0
    # One-sided P(X >= b_wins | X ~ Bin(n, 0.5))
    one_sided = sum(math.comb(n, k) for k in range(b_wins, n + 1)) / (2 ** n)
    k_min = min(b_wins, c_losses)
    two_sided = min(1.0, 2.0 * sum(math.comb(n, k) for k in range(k_min + 1)) / (2 ** n))
    return round(one_sided, 5), round(two_sided, 5)


def _summarize_ab(records_base: list[dict], records_lora: list[dict]) -> dict:
    base_map = {(r["task_id"], r["lang"]): bool(r["passed"]) for r in records_base}
    lora_map = {(r["task_id"], r["lang"]): bool(r["passed"]) for r in records_lora}
    paired_keys = sorted(set(base_map.keys()) & set(lora_map.keys()))

    by_lang: dict[str, dict[str, int]] = {}
    wins = 0
    losses = 0
    both_pass = 0
    both_fail = 0
    tasks_base_pass: set[str] = set()
    tasks_lora_pass: set[str] = set()
    all_tasks: set[str] = set()

    for tid, lang in paired_keys:
        all_tasks.add(tid)
        bp = base_map[(tid, lang)]
        lp = lora_map[(tid, lang)]
        st = by_lang.setdefault(lang, {"base_pass": 0, "lora_pass": 0, "total": 0})
        st["total"] += 1
        if bp:
            st["base_pass"] += 1
            tasks_base_pass.add(tid)
        if lp:
            st["lora_pass"] += 1
            tasks_lora_pass.add(tid)
        if lp and not bp:
            wins += 1
        elif bp and not lp:
            losses += 1
        elif bp and lp:
            both_pass += 1
        else:
            both_fail += 1

    total_trials = len(paired_keys)
    base_total = sum(v["base_pass"] for v in by_lang.values())
    lora_total = sum(v["lora_pass"] for v in by_lang.values())
    p_one, p_two = _exact_mcnemar_pvalue(wins, losses)

    return {
        "paired_trials": total_trials,
        "unique_tasks": len(all_tasks),
        "by_lang": by_lang,
        "base_total_pass": base_total,
        "lora_total_pass": lora_total,
        "base_pass_rate": round(base_total / max(1, total_trials), 4),
        "lora_pass_rate": round(lora_total / max(1, total_trials), 4),
        "delta_pp": round(100.0 * (lora_total - base_total) / max(1, total_trials), 2),
        "unique_tasks_base_pass": len(tasks_base_pass),
        "unique_tasks_lora_pass": len(tasks_lora_pass),
        "discordant_lora_wins": wins,
        "discordant_base_wins": losses,
        "both_pass": both_pass,
        "both_fail": both_fail,
        "mcnemar_one_sided_p": p_one,
        "mcnemar_two_sided_p": p_two,
    }


def load_all_metrics() -> dict:
    funnel_path = RESULTS_DIR / "round1_funnel_summary.json"
    ab7_path = RESULTS_DIR / "round1_holdout_ab_7bug.json"
    ab13_path = RESULTS_DIR / "round1_holdout_ab_ext13.json"

    out: dict = {}
    if funnel_path.exists():
        out["funnel"] = json.loads(funnel_path.read_text(encoding="utf-8"))

    base_all: list[dict] = []
    lora_all: list[dict] = []
    if ab7_path.exists():
        d7 = json.loads(ab7_path.read_text(encoding="utf-8"))
        b7 = d7.get("details", {}).get("base", [])
        l7 = d7.get("details", {}).get("epoch3", [])
        out["holdout_initial_7bug"] = _summarize_ab(b7, l7)
        base_all.extend(b7)
        lora_all.extend(l7)
    if ab13_path.exists():
        d13 = json.loads(ab13_path.read_text(encoding="utf-8"))
        b13 = d13.get("details", {}).get("base", [])
        l13 = d13.get("details", {}).get("epoch3", [])
        if b13 and l13:
            out["holdout_replication_13bug"] = _summarize_ab(b13, l13)
            base_all.extend(b13)
            lora_all.extend(l13)

    if base_all and lora_all:
        out["holdout_combined"] = _summarize_ab(base_all, lora_all)

    r2_funnel_path = RESULTS_DIR / "round2_funnel_summary.json"
    if r2_funnel_path.exists():
        out["round2_funnel"] = json.loads(r2_funnel_path.read_text(encoding="utf-8"))

    r2_ab_path = RESULTS_DIR / "round2_holdout_ab_20bug.json"
    if r2_ab_path.exists():
        d_r2 = json.loads(r2_ab_path.read_text(encoding="utf-8"))
        b20 = d_r2.get("details", {}).get("base", [])
        r1_20 = d_r2.get("details", {}).get("r1_ep3", [])
        r2_20 = d_r2.get("details", {}).get("r2_ep3", [])
        if b20 and r2_20:
            out["round2_vs_base_combined"] = _summarize_ab(b20, r2_20)
            out["round2_vs_base_zh"] = _summarize_ab(
                [r for r in b20 if r["lang"] == "zh"], [r for r in r2_20 if r["lang"] == "zh"]
            )
            out["round2_vs_base_en"] = _summarize_ab(
                [r for r in b20 if r["lang"] == "en"], [r for r in r2_20 if r["lang"] == "en"]
            )
        if r1_20 and r2_20:
            out["round2_vs_r1_combined"] = _summarize_ab(r1_20, r2_20)

    r2_ab30_path = RESULTS_DIR / "round2_holdout_ab_30bug.json"
    if r2_ab30_path.exists():
        d30 = json.loads(r2_ab30_path.read_text(encoding="utf-8"))
        det = d30.get("details", {})
        b30 = det.get("base", [])
        r1_30 = det.get("r1_ep3", [])
        r2_30 = det.get("r2_ep3", [])
        bl20 = det.get("blend_50_50", [])
        is_dj = lambda r: r.get("repo") == "django/django"
        if b30 and r1_30:
            out["holdout30_r1_vs_base"] = _summarize_ab(b30, r1_30)
            out["holdout30_r1_vs_base_zh"] = _summarize_ab(
                [r for r in b30 if r["lang"] == "zh"], [r for r in r1_30 if r["lang"] == "zh"]
            )
            out["holdout30_r1_vs_base_en"] = _summarize_ab(
                [r for r in b30 if r["lang"] == "en"], [r for r in r1_30 if r["lang"] == "en"]
            )
            out["django10_r1_vs_base"] = _summarize_ab([r for r in b30 if is_dj(r)], [r for r in r1_30 if is_dj(r)])
        if b30 and r2_30:
            out["holdout30_r2_vs_base"] = _summarize_ab(b30, r2_30)
            out["holdout30_r2_vs_base_zh"] = _summarize_ab(
                [r for r in b30 if r["lang"] == "zh"], [r for r in r2_30 if r["lang"] == "zh"]
            )
            out["holdout30_r2_vs_base_en"] = _summarize_ab(
                [r for r in b30 if r["lang"] == "en"], [r for r in r2_30 if r["lang"] == "en"]
            )
            out["django10_r2_vs_base"] = _summarize_ab([r for r in b30 if is_dj(r)], [r for r in r2_30 if is_dj(r)])
        if r1_30 and r2_30:
            out["holdout30_r1_vs_r2"] = _summarize_ab(r2_30, r1_30)
            r1_pass = {(r["task_id"], r["lang"]) for r in r1_30 if r.get("passed")}
            r2_pass = {(r["task_id"], r["lang"]) for r in r2_30 if r.get("passed")}
            out["holdout30_union_r1_r2_pass"] = len(r1_pass | r2_pass)
        if b30 and bl20:
            out["holdout20_blend_vs_base"] = _summarize_ab([r for r in b30 if not is_dj(r)], bl20)
            if r1_30 and r2_30:
                r1_20p = {(r["task_id"], r["lang"]) for r in r1_30 if not is_dj(r) and r.get("passed")}
                r2_20p = {(r["task_id"], r["lang"]) for r in r2_30 if not is_dj(r) and r.get("passed")}
                bl_20p = {(r["task_id"], r["lang"]) for r in bl20 if r.get("passed")}
                out["holdout20_union_r1_r2_pass"] = len(r1_20p | r2_20p)
                out["holdout20_union_r1_r2_blend_pass"] = len(r1_20p | r2_20p | bl_20p)
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Print reproducible HarnessDistill benchmark metrics.")
    parser.add_argument("--json", action="store_true", help="Emit JSON summary")
    args = parser.parse_args()
    metrics = load_all_metrics()
    if args.json:
        print(json.dumps(metrics, ensure_ascii=False, indent=2))
        return

    print("=== HarnessDistill Reproducible Benchmark Report ===")
    if "funnel" in metrics:
        f = metrics["funnel"]
        l1 = f["l1_baseline_solved"]
        l2 = f["l2_multi_harness_recovered"]
        tot = f["total_tasks"]
        print(
            f"[Harvest Funnel] Total={tot} | "
            f"L1={l1}/{tot} ({100*l1/tot:.1f}%) -> "
            f"+L2={l1+l2}/{tot} ({100*(l1+l2)/tot:.1f}%) -> "
            f"+L3={f['total_solved']}/{tot} ({100*f['total_solved']/tot:.1f}%)"
        )
    for key in ("holdout_initial_7bug", "holdout_replication_13bug", "holdout_combined"):
        if key not in metrics:
            continue
        m = metrics[key]
        print(
            f"[{key}] {m['unique_tasks']} bugs / {m['paired_trials']} paired trials | "
            f"Base: {m['base_total_pass']}/{m['paired_trials']} ({100*m['base_pass_rate']:.1f}%) -> "
            f"Epoch3: {m['lora_total_pass']}/{m['paired_trials']} ({100*m['lora_pass_rate']:.1f}%) "
            f"[+{m['delta_pp']} pp | wins={m['discordant_lora_wins']}, regressions={m['discordant_base_wins']}, "
            f"McNemar 1-sided p={m['mcnemar_one_sided_p']}]"
        )
        for lang, st in sorted(m["by_lang"].items()):
            print(f"    lang={lang}: Base {st['base_pass']}/{st['total']} -> Epoch3 {st['lora_pass']}/{st['total']}")

    if "round2_funnel" in metrics:
        f2 = metrics["round2_funnel"]
        l1 = f2["l1_baseline_solved"]
        l2 = f2["l2_multi_harness_recovered"]
        tot = f2["total_tasks"]
        print(
            f"\n[Round-2 Funnel (R1-ep3)] Total={tot} | "
            f"L1={l1}/{tot} ({100*l1/tot:.1f}%) -> "
            f"+L2={l1+l2}/{tot} ({100*(l1+l2)/tot:.1f}%) -> "
            f"+L3={f2['total_solved']}/{tot} ({100*f2['total_solved']/tot:.1f}%)"
        )
    if "round2_vs_base_combined" in metrics:
        m = metrics["round2_vs_base_combined"]
        print(
            f"[round2_holdout_20_vs_base] {m['unique_tasks']} bugs / {m['paired_trials']} paired trials | "
            f"Base: {m['base_total_pass']}/{m['paired_trials']} ({100*m['base_pass_rate']:.1f}%) -> "
            f"R2-Epoch3: {m['lora_total_pass']}/{m['paired_trials']} ({100*m['lora_pass_rate']:.1f}%) "
            f"[+{m['delta_pp']} pp | wins={m['discordant_lora_wins']}, regressions={m['discordant_base_wins']}, "
            f"McNemar 1-sided p={m['mcnemar_one_sided_p']}]"
        )
        for lang, st in sorted(m["by_lang"].items()):
            print(f"    lang={lang}: Base {st['base_pass']}/{st['total']} -> R2-Epoch3 {st['lora_pass']}/{st['total']}")
    if "round2_vs_r1_combined" in metrics:
        m = metrics["round2_vs_r1_combined"]
        print(
            f"[round2_holdout_20_vs_r1] R1-Epoch3: {m['base_total_pass']}/{m['paired_trials']} -> "
            f"R2-Epoch3: {m['lora_total_pass']}/{m['paired_trials']} "
            f"[+{m['delta_pp']} pp | wins={m['discordant_lora_wins']}, regressions={m['discordant_base_wins']}, "
            f"McNemar 1-sided p={m['mcnemar_one_sided_p']}]"
        )
    if "holdout30_r1_vs_base" in metrics or "holdout30_r2_vs_base" in metrics:
        print("\n[Expanded Holdout-30 (Holdout-20 + Django-10)]")
        print("  Note: base/r1_ep3 Holdout-20 rows are seeded from Round-1 archives; blend_50_50 ran on Holdout-20 only.")
        for key, label in (
            ("django10_r1_vs_base", "django10_r1_vs_base"),
            ("django10_r2_vs_base", "django10_r2_vs_base"),
            ("holdout30_r1_vs_base", "holdout30_r1_vs_base"),
            ("holdout30_r1_vs_base_en", "holdout30_r1_vs_base_en"),
            ("holdout30_r1_vs_base_zh", "holdout30_r1_vs_base_zh"),
            ("holdout30_r2_vs_base", "holdout30_r2_vs_base"),
            ("holdout30_r2_vs_base_en", "holdout30_r2_vs_base_en"),
            ("holdout30_r2_vs_base_zh", "holdout30_r2_vs_base_zh"),
            ("holdout30_r1_vs_r2", "holdout30_r1_vs_r2"),
            ("holdout20_blend_vs_base", "holdout20_blend_vs_base"),
        ):
            if key not in metrics:
                continue
            m = metrics[key]
            sign = "+" if m["delta_pp"] >= 0 else ""
            print(
                f"  [{label}] {m['base_total_pass']}/{m['paired_trials']} ({100*m['base_pass_rate']:.1f}%) -> "
                f"{m['lora_total_pass']}/{m['paired_trials']} ({100*m['lora_pass_rate']:.1f}%) "
                f"[{sign}{m['delta_pp']} pp | {m['discordant_lora_wins']}W/{m['discordant_base_wins']}L, "
                f"McNemar 1s={m['mcnemar_one_sided_p']}, 2s={m['mcnemar_two_sided_p']}]"
            )
        if "holdout30_union_r1_r2_pass" in metrics:
            print(f"  [union_oracle_h30_r1_r2] {metrics['holdout30_union_r1_r2_pass']}/60")
        if "holdout20_union_r1_r2_blend_pass" in metrics:
            print(
                f"  [union_oracle_h20_r1_r2_blend] {metrics['holdout20_union_r1_r2_blend_pass']}/40 "
                f"(r1|r2={metrics.get('holdout20_union_r1_r2_pass')}/40)"
            )


if __name__ == "__main__":
    main()
