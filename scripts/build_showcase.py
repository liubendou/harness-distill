#!/usr/bin/env python3
"""Build the zero-external-CDN single-file bilingual HarnessDistill showcase (docs/index.html).

Reads verified benchmark JSON artifacts from `benchmarks/results/` via
`benchmarks/reproduce_report.py::load_all_metrics()` plus task-level records from
`round2_holdout_ab_30bug.json` and `round1_holdout_ab_7bug.json`.

Usage:
    python3 scripts/build_showcase.py          # Generate docs/index.html
    python3 scripts/build_showcase.py --check  # Fail non-zero if docs/index.html is out of date
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from benchmarks.reproduce_report import load_all_metrics

RESULTS_DIR = ROOT / "benchmarks" / "results"
OUT_HTML = ROOT / "docs" / "index.html"

SITE_URL = "https://liubendou.github.io/harness-distill/"
REPO_URL = "https://github.com/liubendou/harness-distill"
HF_R2_MODEL = "https://huggingface.co/liubendou/Qwen4-35B-A3B-HarnessDistill-Round2"
HF_R1_MODEL = "https://huggingface.co/liubendou/Qwen4-35B-A3B-HarnessDistill-Round1"
HF_R2_DATA = "https://huggingface.co/datasets/liubendou/harness-distill-round2-swebench"
CODESPACES_URL = "https://codespaces.new/liubendou/harness-distill"
COLAB_URL = "https://colab.research.google.com/github/liubendou/harness-distill/blob/main/notebooks/harness_distill_quickstart.ipynb"
COMMUNITY_EVAL_URL = f"{REPO_URL}/issues/new?template=community_eval.yml"
NEW_RECIPE_URL = f"{REPO_URL}/issues/new?template=new_recipe.yml"


def _repo_short(repo: str) -> str:
    return repo.split("/")[-1] if "/" in repo else repo


def build_data_payload() -> dict[str, Any]:
    metrics = load_all_metrics()

    # Epoch 2 from initial 7-bug split (for complete H7 progression note)
    h7_epoch2 = None
    h7_path = RESULTS_DIR / "round1_holdout_ab_7bug.json"
    if h7_path.exists():
        d7 = json.loads(h7_path.read_text(encoding="utf-8"))
        ep2 = d7.get("details", {}).get("epoch2", [])
        if ep2:
            h7_epoch2 = {
                "passed": sum(bool(r.get("passed")) for r in ep2),
                "total": len(ep2),
                "en_pass": sum(bool(r.get("passed")) for r in ep2 if r.get("lang") == "en"),
                "en_total": sum(r.get("lang") == "en" for r in ep2),
                "zh_pass": sum(bool(r.get("passed")) for r in ep2 if r.get("lang") == "zh"),
                "zh_total": sum(r.get("lang") == "zh" for r in ep2),
            }

    # Build task-level matrix + per-repo aggregates from round2_holdout_ab_30bug.json
    ab30_path = RESULTS_DIR / "round2_holdout_ab_30bug.json"
    d30 = json.loads(ab30_path.read_text(encoding="utf-8"))
    det = d30.get("details", {})

    arm_maps: dict[str, dict[tuple[str, str], dict[str, Any]]] = {}
    for arm in ("base", "r1_ep3", "r2_ep3", "blend_50_50"):
        arm_maps[arm] = {(r["task_id"], r["lang"]): r for r in det.get(arm, [])}

    all_tasks: dict[str, str] = {}
    for r in det.get("base", []):
        all_tasks[r["task_id"]] = r["repo"]

    repo_stats: dict[str, dict[str, Any]] = defaultdict(
        lambda: {
            "repo": "",
            "short": "",
            "bugs": 0,
            "trials": 0,
            "base": 0,
            "r1_ep3": 0,
            "r2_ep3": 0,
            "blend_50_50": 0,
            "blend_trials": 0,
        }
    )

    matrix: list[dict[str, Any]] = []
    anti_cheat_count = 0
    for task_id in sorted(all_tasks):
        repo = all_tasks[task_id]
        rs = repo_stats[repo]
        rs["repo"] = repo
        rs["short"] = _repo_short(repo)
        rs["bugs"] += 1
        row: dict[str, Any] = {
            "id": task_id,
            "repo": repo,
            "short": _repo_short(repo),
            "split": "django10" if repo == "django/django" else "holdout20",
            "langs": {},
        }
        for lang in ("en", "zh"):
            key = (task_id, lang)
            b_rec = arm_maps["base"].get(key)
            r1_rec = arm_maps["r1_ep3"].get(key)
            r2_rec = arm_maps["r2_ep3"].get(key)
            bl_rec = arm_maps["blend_50_50"].get(key)
            if b_rec is None:
                continue
            rs["trials"] += 1
            bp = 1 if b_rec.get("passed") else 0
            r1p = 1 if (r1_rec and r1_rec.get("passed")) else 0
            r2p = 1 if (r2_rec and r2_rec.get("passed")) else 0
            blp = (1 if bl_rec.get("passed") else 0) if bl_rec is not None else None
            rs["base"] += bp
            rs["r1_ep3"] += r1p
            rs["r2_ep3"] += r2p
            if blp is not None:
                rs["blend_50_50"] += blp
                rs["blend_trials"] += 1

            # Compact error / note flag (strictly sanitized, no paths)
            note = ""
            for arm_lbl, rec in (("base", b_rec), ("r1", r1_rec), ("r2", r2_rec), ("blend", bl_rec)):
                if not rec:
                    continue
                err = str(rec.get("error") or "")
                if "cheating" in err.lower() or "anti-cheat" in err.lower() or "tamper" in err.lower() or "git" in err.lower() and "blocked" in err.lower():
                    anti_cheat_count += 1
                    note = "anti-cheat"
                elif "400" in err:
                    note = f"{arm_lbl}:HTTP400"
                elif "timeout" in err.lower():
                    note = f"{arm_lbl}:timeout"

            # Check complementary flags
            unique_win = ""
            if blp == 1 and r1p == 0 and r2p == 0:
                unique_win = "blend"
            elif r2p == 1 and r1p == 0 and bp == 0:
                unique_win = "r2"
            elif r1p == 1 and r2p == 0 and bp == 0:
                unique_win = "r1"

            row["langs"][lang] = {
                "base": bp,
                "r1": r1p,
                "r2": r2p,
                "blend": blp,
                "turns_r2": r2_rec.get("turns") if r2_rec else None,
                "turns_r1": r1_rec.get("turns") if r1_rec else None,
                "note": note,
                "uniq": unique_win,
            }
        matrix.append(row)

    # Order repos cleanly: Holdout-20 winners first, Django-10, then others
    repo_order = [
        "pytest-dev/pytest",
        "django/django",
        "psf/requests",
        "sphinx-doc/sphinx",
        "sympy/sympy",
        "pylint-dev/pylint",
    ]
    repos_list = [repo_stats[r] for r in repo_order if r in repo_stats]
    for r, st in repo_stats.items():
        if r not in repo_order:
            repos_list.append(st)

    # Detect exact anti-cheat mentions from errors directly
    flagged_trials = []
    for arm, rows in det.items():
        for rec in rows:
            err = str(rec.get("error") or "")
            if err:
                short_err = "HTTP 400 ctx limit" if "400" in err else ("anti-cheat guard" if any(k in err.lower() for k in ("cheat", "tamper", "forbidden", "test file", "modify test", "guard")) else err[:48])
                flagged_trials.append({
                    "arm": arm,
                    "task_id": rec["task_id"],
                    "lang": rec["lang"],
                    "reason": short_err,
                })

    return {
        "version": "0.3.0",
        "metrics": metrics,
        "h7_epoch2": h7_epoch2,
        "repos": repos_list,
        "matrix": matrix,
        "note": d30.get("note", ""),
        "flagged_count": len(flagged_trials),
        "urls": {
            "site": SITE_URL,
            "repo": REPO_URL,
            "hf_r2_model": HF_R2_MODEL,
            "hf_r1_model": HF_R1_MODEL,
            "hf_r2_data": HF_R2_DATA,
            "codespaces": CODESPACES_URL,
            "colab": COLAB_URL,
            "community_eval": COMMUNITY_EVAL_URL,
            "new_recipe": NEW_RECIPE_URL,
        },
        "ops": {
            # Documented in README.md, docs/qwen4_gguf_lora_export.md, scripts/run_local_v030.sh
            "lora_size_mb": 95.7,
            "gguf_tensors": 440,
            "trainable_params_m": 38.34,
            "trainable_pct": 0.192,
            "r1_trajectories": 75,
            "r1_tokens_m": 1.82,
            "r1_cost_cny": 13.75,
            "r1_cost_usd": 1.90,
            "r1_train_min": 37.5,
            "r2_trajectories": 133,
            "r2_cost_cny_cap": 20.0,
            "r2_cost_usd_est": 2.50,
            "cloud_vram_gb": 20.6,
            "cloud_gpu_total_gb": 84,
            "local_vram_gb": 8,
            "local_offload_layers": 39,
            "local_host_limit_gb": 11,
            "local_seq_len": 8192,
            "cloud_seq_len": 40960,
            "fork_verified": "31/34",
            "swap_rpc_ms": 0.81,
            "swap_prefill_s": 8.59,
            "swap_cached_s": 0.31,
            "swap_prefix_tokens": 5115,
            "r1_leaks_removed": 200,
            "r2_implicit_leaks_removed": 502,
            "r2_meta_removed": 837,
        },
    }


def render_html(payload: dict[str, Any]) -> str:
    data_json = json.dumps(payload, ensure_ascii=False, separators=(",", ":")).replace("</", "<\\/")

    json_ld = {
        "@context": "https://schema.org",
        "@graph": [
            {
                "@type": "SoftwareApplication",
                "name": "HarnessDistill",
                "applicationCategory": "DeveloperApplication",
                "operatingSystem": "Linux, macOS",
                "softwareVersion": payload["version"],
                "license": "https://opensource.org/licenses/MIT",
                "url": SITE_URL,
                "codeRepository": REPO_URL,
                "description": (
                    "Open-source Python recursive self-improvement (RSI) distillation pipeline that converts "
                    "multi-agent harness and cross-lingual upper bounds into a 95.7 MB llama.cpp GGUF LoRA adapter."
                ),
                "author": {"@type": "Person", "name": "liubendou"},
                "offers": {"@type": "Offer", "price": "0", "priceCurrency": "USD"},
            },
            {
                "@type": "Dataset",
                "name": "HarnessDistill SWE-bench Verified Round-1 & Round-2 Benchmarks",
                "description": (
                    "Paired EN/ZH held-out evaluation records across 30 SWE-bench Verified bugs (60 paired trials), "
                    "including Base, Round-1 LoRA, Round-2 LoRA, and 50/50 static LoRA blend outcomes."
                ),
                "url": HF_R2_DATA,
                "license": "https://opensource.org/licenses/MIT",
                "isBasedOn": "SWE-bench Verified",
            },
        ],
    }
    json_ld_str = json.dumps(json_ld, ensure_ascii=False, indent=2).replace("</", "<\\/")

    favicon_svg = (
        "data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 64 64'%3E"
        "%3Crect width='64' height='64' rx='14' fill='%230b1020'/%3E"
        "%3Cpath d='M16 18 C32 18 32 46 48 46' stroke='%2310b981' stroke-width='5' fill='none' stroke-linecap='round'/%3E"
        "%3Cpath d='M16 46 C32 46 32 18 48 18' stroke='%233b82f6' stroke-width='5' fill='none' stroke-linecap='round'/%3E"
        "%3Ccircle cx='16' cy='18' r='4.5' fill='%2334d399'/%3E"
        "%3Ccircle cx='48' cy='46' r='4.5' fill='%2334d399'/%3E"
        "%3Ccircle cx='16' cy='46' r='4.5' fill='%2360a5fa'/%3E"
        "%3Ccircle cx='48' cy='18' r='4.5' fill='%2360a5fa'/%3E"
        "%3C/svg%3E"
    )

    return f"""<!DOCTYPE html>
<html lang="en" data-theme="dark">
<head>
<meta charset="UTF-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>HarnessDistill — Interactive RSI Explorer &amp; Cost/VRAM Lab</title>
<meta name="description" content="Convert multi-agent coding harness &amp; cross-lingual upper bounds into a 95.7 MB llama.cpp GGUF LoRA for under $2.50. Explore real SWE-bench Verified Holdout-20/30 benchmarks, task-level matrix, Cost/VRAM simulator, and 8-stage Double-Helix RSI pipeline." />
<link rel="canonical" href="{SITE_URL}" />
<link rel="icon" type="image/svg+xml" href="{favicon_svg}" />
<meta property="og:type" content="website" />
<meta property="og:title" content="HarnessDistill — Interactive RSI Explorer &amp; Cost/VRAM Lab" />
<meta property="og:description" content="Holdout-20 EN+ZH: 27.5% → 40.0% → 42.5% · ZH: 20.0% → 45.0% (2.25×, p=0.03125) · Holdout-30 Union Oracle 36/60 · 95.7 MB GGUF LoRA · 8 GB 3-Tier Offload." />
<meta property="og:url" content="{SITE_URL}" />
<meta property="og:image" content="{SITE_URL}social-preview.png" />
<meta property="og:image:width" content="1280" />
<meta property="og:image:height" content="640" />
<meta name="twitter:card" content="summary_large_image" />
<meta name="twitter:title" content="HarnessDistill — Distill Agent Harnesses into a 95.7 MB GGUF LoRA" />
<meta name="twitter:description" content="Two true RSI rounds lift Qwen4-35B-A3B naked pass rate 27.5% → 42.5% on Holdout-20 (ZH 2.25×, p=0.03125) for under ¥20." />
<meta name="twitter:image" content="{SITE_URL}social-preview.png" />
<script type="application/ld+json">
{json_ld_str}
</script>
<style>
  :root {{
    --bg: #0b1020;
    --bg-elev: #11182c;
    --card: #131c31;
    --card-2: #0e1526;
    --border: #22304c;
    --border-strong: #33476b;
    --fg: #f1f5f9;
    --fg-2: #cbd5e1;
    --muted: #94a3b8;
    --dim: #64748b;
    --emerald: #10b981;
    --emerald-soft: rgba(16, 185, 129, 0.14);
    --emerald-txt: #34d399;
    --blue: #3b82f6;
    --blue-soft: rgba(59, 130, 246, 0.14);
    --blue-txt: #60a5fa;
    --violet: #8b5cf6;
    --violet-soft: rgba(139, 92, 246, 0.16);
    --violet-txt: #a78bfa;
    --amber: #f59e0b;
    --amber-soft: rgba(245, 158, 11, 0.15);
    --amber-txt: #fbbf24;
    --slate: #64748b;
    --red: #ef4444;
    --red-soft: rgba(239, 68, 68, 0.14);
    --red-txt: #f87171;
    --shadow: 0 12px 32px rgba(0, 0, 0, 0.35);
    --radius: 14px;
    --radius-sm: 9px;
    --font-sans: ui-sans-serif, system-ui, -apple-system, "Segoe UI", Roboto, "PingFang SC", "Hiragino Sans GB", "Microsoft YaHei", sans-serif;
    --font-mono: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, "Liberation Mono", monospace;
  }}
  [data-theme="light"] {{
    --bg: #f4f7fb;
    --bg-elev: #ffffff;
    --card: #ffffff;
    --card-2: #f1f5f9;
    --border: #d8e1ee;
    --border-strong: #b8c7dc;
    --fg: #0f172a;
    --fg-2: #334155;
    --muted: #475569;
    --dim: #64748b;
    --emerald: #059669;
    --emerald-soft: rgba(5, 150, 105, 0.11);
    --emerald-txt: #047857;
    --blue: #2563eb;
    --blue-soft: rgba(37, 99, 235, 0.10);
    --blue-txt: #1d4ed8;
    --violet: #7c3aed;
    --violet-soft: rgba(124, 58, 237, 0.10);
    --violet-txt: #6d28d9;
    --amber: #d97706;
    --amber-soft: rgba(217, 119, 6, 0.12);
    --amber-txt: #b45309;
    --slate: #64748b;
    --red: #dc2626;
    --red-soft: rgba(220, 38, 38, 0.10);
    --red-txt: #b91c1c;
    --shadow: 0 8px 24px rgba(15, 23, 42, 0.08);
  }}

  * {{ box-sizing: border-box; }}
  html {{ scroll-behavior: smooth; }}
  body {{
    margin: 0;
    font-family: var(--font-sans);
    background: var(--bg);
    color: var(--fg);
    line-height: 1.55;
    -webkit-font-smoothing: antialiased;
    overflow-x: hidden;
  }}
  a {{ color: var(--blue-txt); text-decoration: none; }}
  a:hover {{ text-decoration: underline; }}
  button, input, select {{ font-family: inherit; }}
  code, pre, .mono {{ font-family: var(--font-mono); }}

  .skip-link {{
    position: absolute; left: -9999px; top: 8px;
    background: var(--emerald); color: #052e16;
    padding: 8px 14px; border-radius: 8px; font-weight: 700; z-index: 100;
  }}
  .skip-link:focus {{ left: 8px; }}

  /* Sticky Nav */
  .topbar {{
    position: sticky; top: 0; z-index: 40;
    background: color-mix(in srgb, var(--bg-elev) 88%, transparent);
    backdrop-filter: blur(12px);
    border-bottom: 1px solid var(--border);
  }}
  .topbar-inner {{
    max-width: 1240px; margin: 0 auto; padding: 12px 20px;
    display: flex; align-items: center; justify-content: space-between; gap: 12px; flex-wrap: wrap;
  }}
  .brand {{
    display: flex; align-items: center; gap: 10px;
    font-weight: 800; font-size: 16px; color: var(--fg); letter-spacing: -0.02em;
  }}
  .brand-sub {{ font-size: 11px; font-weight: 600; color: var(--emerald-txt); background: var(--emerald-soft); border: 1px solid color-mix(in srgb, var(--emerald) 35%, transparent); padding: 2px 7px; border-radius: 999px; font-family: var(--font-mono); }}
  .nav-links {{ display: flex; gap: 14px; align-items: center; flex-wrap: wrap; font-size: 13px; color: var(--muted); }}
  .nav-links a {{ color: var(--muted); font-weight: 600; }}
  .nav-links a:hover {{ color: var(--fg); text-decoration: none; }}
  .controls {{ display: flex; gap: 8px; align-items: center; }}
  .icon-btn {{
    background: var(--card); color: var(--fg); border: 1px solid var(--border);
    padding: 6px 11px; border-radius: 8px; cursor: pointer; font-size: 12px; font-weight: 700;
    display: inline-flex; align-items: center; gap: 5px; transition: border-color .15s, background .15s;
  }}
  .icon-btn:hover {{ border-color: var(--border-strong); background: var(--card-2); }}

  /* Layout */
  .wrap {{ max-width: 1240px; margin: 0 auto; padding: 0 20px; }}
  section {{ padding: 44px 0; }}
  .sec-head {{ margin-bottom: 20px; display: flex; justify-content: space-between; align-items: flex-end; gap: 16px; flex-wrap: wrap; }}
  .sec-kicker {{ font-family: var(--font-mono); font-size: 11px; font-weight: 700; text-transform: uppercase; letter-spacing: 0.08em; color: var(--emerald-txt); margin-bottom: 6px; }}
  h2 {{ margin: 0; font-size: clamp(22px, 3vw, 28px); letter-spacing: -0.02em; line-height: 1.2; }}
  .sec-desc {{ margin: 6px 0 0; color: var(--muted); font-size: 14px; max-width: 720px; }}

  /* Hero */
  .hero {{
    padding: 48px 0 36px;
    background:
      radial-gradient(900px 380px at 15% 0%, rgba(16, 185, 129, 0.12), transparent 65%),
      radial-gradient(700px 360px at 90% 10%, rgba(59, 130, 246, 0.13), transparent 65%);
    border-bottom: 1px solid var(--border);
  }}
  .hero-badge-row {{ display: flex; gap: 8px; flex-wrap: wrap; margin-bottom: 16px; }}
  .pill {{
    display: inline-flex; align-items: center; gap: 6px;
    font-family: var(--font-mono); font-size: 11px; font-weight: 700;
    padding: 4px 10px; border-radius: 999px; border: 1px solid var(--border);
    background: var(--card); color: var(--fg-2);
  }}
  .pill.green {{ background: var(--emerald-soft); border-color: color-mix(in srgb, var(--emerald) 40%, transparent); color: var(--emerald-txt); }}
  .pill.blue {{ background: var(--blue-soft); border-color: color-mix(in srgb, var(--blue) 40%, transparent); color: var(--blue-txt); }}
  .pill.violet {{ background: var(--violet-soft); border-color: color-mix(in srgb, var(--violet) 40%, transparent); color: var(--violet-txt); }}
  .pill.amber {{ background: var(--amber-soft); border-color: color-mix(in srgb, var(--amber) 40%, transparent); color: var(--amber-txt); }}

  .hero h1 {{
    margin: 0; font-size: clamp(28px, 4.4vw, 46px); line-height: 1.12;
    letter-spacing: -0.03em; max-width: 920px;
  }}
  .grad {{
    background: linear-gradient(90deg, var(--emerald-txt), var(--blue-txt), var(--violet-txt));
    -webkit-background-clip: text; background-clip: text; color: transparent;
  }}
  .hero-sub {{ margin: 16px 0 24px; font-size: clamp(15px, 1.8vw, 17px); color: var(--fg-2); max-width: 820px; }}
  .cta-row {{ display: flex; gap: 10px; flex-wrap: wrap; align-items: center; }}
  .btn {{
    display: inline-flex; align-items: center; gap: 7px;
    padding: 10px 16px; border-radius: 10px; font-weight: 700; font-size: 13px;
    border: 1px solid var(--border); background: var(--card); color: var(--fg);
    cursor: pointer; transition: transform .12s, border-color .15s, background .15s;
  }}
  .btn:hover {{ transform: translateY(-1px); border-color: var(--border-strong); text-decoration: none; }}
  .btn-primary {{ background: var(--emerald); color: #052e16; border-color: var(--emerald); }}
  .btn-primary:hover {{ background: #34d399; border-color: #34d399; }}

  /* KPI Ribbon */
  .kpi-grid {{
    display: grid; grid-template-columns: repeat(auto-fit, minmax(195px, 1fr));
    gap: 12px; margin-top: 28px;
  }}
  .kpi {{
    background: var(--card); border: 1px solid var(--border); border-radius: var(--radius);
    padding: 16px; box-shadow: var(--shadow);
  }}
  .kpi-lbl {{ font-size: 12px; color: var(--muted); font-weight: 600; display: flex; justify-content: space-between; align-items: center; gap: 6px; }}
  .kpi-val {{ font-family: var(--font-mono); font-size: 24px; font-weight: 800; margin-top: 6px; letter-spacing: -0.02em; }}
  .kpi-sub {{ font-size: 11.5px; color: var(--muted); margin-top: 4px; }}
  .src-tag {{ font-family: var(--font-mono); font-size: 9.5px; padding: 1px 5px; border-radius: 4px; background: var(--card-2); color: var(--dim); border: 1px solid var(--border); white-space: nowrap; }}

  /* Cards & Tabs */
  .card {{
    background: var(--card); border: 1px solid var(--border);
    border-radius: var(--radius); padding: 20px; box-shadow: var(--shadow);
  }}
  .tablist {{ display: flex; gap: 8px; flex-wrap: wrap; margin-bottom: 16px; }}
  .tab-btn {{
    padding: 8px 14px; border-radius: 9px; border: 1px solid var(--border);
    background: var(--card); color: var(--muted); font-size: 13px; font-weight: 700;
    cursor: pointer; transition: all .15s;
  }}
  .tab-btn:hover {{ color: var(--fg); border-color: var(--border-strong); }}
  .tab-btn[aria-selected="true"] {{
    background: var(--blue-soft); color: var(--blue-txt);
    border-color: color-mix(in srgb, var(--blue) 50%, transparent);
  }}
  .panel {{ display: none; }}
  .panel.active {{ display: block; }}

  /* Bar Chart Rows */
  .chart-grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(290px, 1fr)); gap: 18px; }}
  .subcard {{ background: var(--card-2); border: 1px solid var(--border); border-radius: var(--radius-sm); padding: 16px; }}
  .subcard h3 {{ margin: 0 0 4px; font-size: 15px; }}
  .subcard .meta {{ font-size: 12px; color: var(--muted); margin-bottom: 14px; }}
  .bar-row {{ margin-bottom: 12px; }}
  .bar-row:last-child {{ margin-bottom: 0; }}
  .bar-lbl {{ display: flex; justify-content: space-between; font-size: 12.5px; margin-bottom: 5px; gap: 8px; }}
  .bar-lbl strong {{ font-family: var(--font-mono); }}
  .bar-track {{ height: 14px; background: color-mix(in srgb, var(--border) 65%, transparent); border-radius: 6px; overflow: hidden; }}
  .bar-fill {{ height: 100%; border-radius: 6px; transition: width .45s cubic-bezier(.2,.8,.2,1); }}
  .bar-fill.base {{ background: var(--slate); }}
  .bar-fill.r1 {{ background: linear-gradient(90deg, var(--blue), #60a5fa); }}
  .bar-fill.r2 {{ background: linear-gradient(90deg, var(--emerald), #34d399); }}
  .bar-fill.blend {{ background: linear-gradient(90deg, var(--violet), #a78bfa); }}
  .bar-fill.amber {{ background: linear-gradient(90deg, var(--amber), #fbbf24); }}
  .bar-fill.oracle {{ background: linear-gradient(90deg, var(--violet), var(--emerald)); }}

  /* Notice / Honesty Box */
  .callout {{
    margin-top: 16px; padding: 12px 14px; border-radius: var(--radius-sm);
    background: var(--amber-soft); border: 1px solid color-mix(in srgb, var(--amber) 35%, transparent);
    font-size: 12.5px; color: var(--fg-2);
  }}
  .callout strong {{ color: var(--amber-txt); }}
  .callout-blue {{
    background: var(--blue-soft); border-color: color-mix(in srgb, var(--blue) 35%, transparent);
  }}
  .callout-blue strong {{ color: var(--blue-txt); }}

  /* Data Tables */
  .table-wrap {{ overflow-x: auto; }}
  table {{ width: 100%; border-collapse: collapse; font-size: 12.5px; }}
  th, td {{ padding: 9px 10px; border-bottom: 1px solid var(--border); text-align: left; white-space: nowrap; }}
  th {{ color: var(--muted); font-size: 11px; text-transform: uppercase; letter-spacing: 0.05em; background: var(--card-2); font-weight: 700; }}
  td.num, th.num {{ text-align: right; font-family: var(--font-mono); }}
  tr:hover td {{ background: color-mix(in srgb, var(--blue) 5%, transparent); }}

  /* Task Matrix */
  .filter-bar {{ display: flex; gap: 10px; flex-wrap: wrap; align-items: center; margin-bottom: 14px; }}
  .filter-bar input, .filter-bar select {{
    background: var(--card-2); color: var(--fg); border: 1px solid var(--border);
    padding: 7px 11px; border-radius: 8px; font-size: 12.5px;
  }}
  .filter-bar input {{ min-width: 210px; flex: 1; max-width: 340px; }}
  .chip {{
    display: inline-flex; align-items: center; justify-content: center;
    min-width: 28px; height: 22px; padding: 0 6px; border-radius: 5px;
    font-family: var(--font-mono); font-size: 11px; font-weight: 700;
  }}
  .chip.pass {{ background: var(--emerald-soft); color: var(--emerald-txt); border: 1px solid color-mix(in srgb, var(--emerald) 40%, transparent); }}
  .chip.fail {{ background: var(--card-2); color: var(--dim); border: 1px solid var(--border); }}
  .chip.na {{ background: transparent; color: var(--dim); border: 1px dashed var(--border); }}
  .chip.uniq {{ background: var(--violet-soft); color: var(--violet-txt); border: 1px solid color-mix(in srgb, var(--violet) 50%, transparent); }}

  /* Cost & VRAM Simulator */
  .sim-grid {{ display: grid; grid-template-columns: 330px 1fr; gap: 18px; align-items: start; }}
  @media (max-width: 880px) {{ .sim-grid {{ grid-template-columns: 1fr; }} }}
  .field {{ margin-bottom: 16px; }}
  .field label {{ display: flex; justify-content: space-between; font-size: 12.5px; font-weight: 700; margin-bottom: 6px; gap: 8px; }}
  .field input[type="range"] {{ width: 100%; accent-color: var(--emerald); cursor: pointer; }}
  .seg {{ display: grid; grid-template-columns: repeat(2, 1fr); gap: 6px; }}
  .seg button {{
    padding: 8px 10px; border-radius: 8px; border: 1px solid var(--border);
    background: var(--card-2); color: var(--muted); font-size: 12px; font-weight: 700; cursor: pointer;
  }}
  .seg button.active {{
    background: var(--emerald-soft); color: var(--emerald-txt);
    border-color: color-mix(in srgb, var(--emerald) 50%, transparent);
  }}
  .tier-cards {{ display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 12px; }}
  @media (max-width: 600px) {{ .tier-cards {{ grid-template-columns: 1fr; }} }}
  .tier {{
    background: var(--card-2); border: 1px solid var(--border); border-radius: var(--radius-sm);
    padding: 15px; display: flex; flex-direction: column; gap: 8px;
  }}
  .tier.highlight {{ border-color: color-mix(in srgb, var(--emerald) 55%, transparent); background: linear-gradient(180deg, var(--emerald-soft), var(--card-2) 55%); }}
  .tier-title {{ font-weight: 800; font-size: 14px; display: flex; justify-content: space-between; gap: 6px; align-items: center; }}
  .tier-cost {{ font-family: var(--font-mono); font-size: 22px; font-weight: 800; }}
  .tier-specs {{ margin: 0; padding-left: 16px; font-size: 12px; color: var(--fg-2); display: flex; flex-direction: column; gap: 3px; }}

  /* Pipeline Walkthrough */
  .stage-rail {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(128px, 1fr)); gap: 8px; margin-bottom: 16px; }}
  .stage-btn {{
    text-align: left; padding: 10px 11px; border-radius: var(--radius-sm);
    border: 1px solid var(--border); background: var(--card-2); color: var(--muted);
    cursor: pointer; transition: all .15s;
  }}
  .stage-btn:hover {{ border-color: var(--border-strong); color: var(--fg); }}
  .stage-btn.active {{
    background: var(--emerald-soft); border-color: color-mix(in srgb, var(--emerald) 55%, transparent);
    color: var(--fg);
  }}
  .stage-num {{ font-family: var(--font-mono); font-size: 10.5px; font-weight: 800; color: var(--emerald-txt); display: block; }}
  .stage-name {{ font-size: 12px; font-weight: 700; display: block; margin-top: 2px; line-height: 1.25; }}
  .stage-detail {{
    background: var(--card-2); border: 1px solid var(--border); border-radius: var(--radius-sm);
    padding: 20px; display: grid; grid-template-columns: 1.2fr 1fr; gap: 18px;
  }}
  @media (max-width: 820px) {{ .stage-detail {{ grid-template-columns: 1fr; }} }}
  .stage-detail h3 {{ margin: 0 0 8px; font-size: 18px; }}
  .code-box {{
    background: #070b14; color: #e2e8f0; border: 1px solid #22304c;
    border-radius: 9px; padding: 12px 14px; font-family: var(--font-mono);
    font-size: 12px; line-height: 1.55; overflow-x: auto; white-space: pre; margin: 0;
  }}
  [data-theme="light"] .code-box {{ background: #0f172a; color: #f1f5f9; border-color: #334155; }}

  /* Copy Hub */
  .hub-grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(300px, 1fr)); gap: 14px; }}
  .hub-card {{
    background: var(--card); border: 1px solid var(--border); border-radius: var(--radius);
    padding: 18px; display: flex; flex-direction: column; gap: 10px; box-shadow: var(--shadow);
  }}
  .hub-head {{ display: flex; justify-content: space-between; align-items: center; gap: 8px; }}
  .hub-head h3 {{ margin: 0; font-size: 15px; }}
  .hub-card p {{ margin: 0; font-size: 13px; color: var(--muted); }}
  .copy-btn {{
    background: var(--card-2); color: var(--fg); border: 1px solid var(--border);
    padding: 5px 10px; border-radius: 7px; font-size: 11.5px; font-weight: 700; cursor: pointer;
    white-space: nowrap;
  }}
  .copy-btn:hover {{ border-color: var(--emerald); color: var(--emerald-txt); }}
  .hub-actions {{ display: flex; gap: 8px; flex-wrap: wrap; margin-top: auto; }}

  /* Footer */
  footer {{
    border-top: 1px solid var(--border); padding: 28px 0 40px;
    color: var(--muted); font-size: 12.5px;
  }}
  .foot-inner {{ display: flex; justify-content: space-between; flex-wrap: wrap; gap: 12px; align-items: center; }}

  /* Toast */
  .toast {{
    position: fixed; bottom: 20px; right: 20px; z-index: 90;
    background: var(--emerald); color: #052e16; font-weight: 800; font-size: 12.5px;
    padding: 10px 16px; border-radius: 10px; box-shadow: var(--shadow);
    opacity: 0; transform: translateY(8px); pointer-events: none; transition: all .2s;
  }}
  .toast.show {{ opacity: 1; transform: translateY(0); }}

  /* Responsive tweaks */
  @media (max-width: 640px) {{
    .topbar-inner {{ padding: 10px 14px; }}
    .wrap {{ padding: 0 14px; }}
    .nav-links {{ display: none; }}
    .card {{ padding: 14px; }}
    section {{ padding: 30px 0; }}
    .kpi-val {{ font-size: 21px; }}
  }}
</style>
</head>
<body>
<a class="skip-link" href="#main">Skip to content</a>

<header class="topbar">
  <div class="topbar-inner">
    <a class="brand" href="#top">
      <svg width="24" height="24" viewBox="0 0 64 64" aria-hidden="true">
        <rect width="64" height="64" rx="14" fill="#0b1020" stroke="#22304c" stroke-width="3"/>
        <path d="M16 18 C32 18 32 46 48 46" stroke="#10b981" stroke-width="5.5" fill="none" stroke-linecap="round"/>
        <path d="M16 46 C32 46 32 18 48 18" stroke="#3b82f6" stroke-width="5.5" fill="none" stroke-linecap="round"/>
        <circle cx="16" cy="18" r="5" fill="#34d399"/><circle cx="48" cy="46" r="5" fill="#34d399"/>
        <circle cx="16" cy="46" r="5" fill="#60a5fa"/><circle cx="48" cy="18" r="5" fill="#60a5fa"/>
      </svg>
      <span>HarnessDistill</span>
      <span class="brand-sub">v{payload["version"]}</span>
    </a>
    <nav class="nav-links" aria-label="Section navigation">
      <a href="#benchmarks" data-i18n="nav_bench">Benchmarks</a>
      <a href="#simulator" data-i18n="nav_sim">Cost &amp; VRAM</a>
      <a href="#pipeline" data-i18n="nav_pipe">Pipeline</a>
      <a href="#participate" data-i18n="nav_hub">Quickstart &amp; PRs</a>
      <a href="{REPO_URL}" target="_blank" rel="noopener">GitHub</a>
    </nav>
    <div class="controls">
      <button class="icon-btn" id="lang-toggle" type="button" aria-label="Switch language">中文</button>
      <button class="icon-btn" id="theme-toggle" type="button" aria-label="Toggle color theme">☀️</button>
    </div>
  </div>
</header>

<main id="main">
  <!-- HERO -->
  <section class="hero" id="top">
    <div class="wrap">
      <div class="hero-badge-row">
        <span class="pill green" data-i18n="pill_lora">95.7 MB GGUF LoRA · 440/440 qwen4exp tensors</span>
        <span class="pill blue" data-i18n="pill_cost">R1 ¥13.75 ($1.90) · R2 &lt;¥20 (~$2.50)</span>
        <span class="pill violet" data-i18n="pill_local">8 GB Laptop 3-Tier Offload (tail_prune 8K)</span>
        <span class="pill amber" data-i18n="pill_mit">MIT · Zero External CDN</span>
      </div>
      <h1 data-i18n-html="hero_title">Distill Multi-Agent Harnesses into a <span class="grad">95.7 MB GGUF LoRA</span></h1>
      <p class="hero-sub" data-i18n="hero_sub">
        Two recursive self-improvement (RSI) rounds lift Qwen4-35B-A3B naked pass rate across 20 strictly disjoint SWE-bench Verified bugs (40 paired EN+ZH trials) from 27.5% → 40.0% → 42.5%, pushing Chinese to 45.0% (2.25×, 5W/0L, exact 1-sided McNemar p=0.03125) with zero heavy external scaffold at inference time.
      </p>
      <div class="cta-row">
        <a class="btn btn-primary" href="#benchmarks" data-i18n="cta_explore">Explore Real Benchmarks</a>
        <a class="btn" href="{CODESPACES_URL}" target="_blank" rel="noopener" data-i18n="cta_codespaces">Open in Codespaces</a>
        <a class="btn" href="{COLAB_URL}" target="_blank" rel="noopener" data-i18n="cta_colab">Open in Colab</a>
        <a class="btn" href="{HF_R2_MODEL}" target="_blank" rel="noopener" data-i18n="cta_hf">HuggingFace Weights</a>
        <a class="btn" href="{REPO_URL}" target="_blank" rel="noopener">GitHub Repo</a>
      </div>

      <div class="kpi-grid" id="kpi-grid"></div>
    </div>
  </section>

  <!-- BENCHMARK EXPLORER -->
  <section id="benchmarks">
    <div class="wrap">
      <div class="sec-head">
        <div>
          <div class="sec-kicker" data-i18n="bench_kicker">Verified Benchmark Truth · benchmarks/results/*.json</div>
          <h2 data-i18n="bench_title">Interactive SWE-bench Verified Explorer</h2>
          <p class="sec-desc" data-i18n="bench_desc">
            Every percentage, win/loss count, and exact McNemar p-value below is generated directly from the repository JSON artifacts by scripts/build_showcase.py.
          </p>
        </div>
        <span class="pill" data-i18n="bench_badge">0% train/test overlap · single-commit git archive</span>
      </div>

      <div class="card">
        <div class="tablist" role="tablist" aria-label="Benchmark views">
          <button class="tab-btn" role="tab" aria-selected="true" data-tab="h20" data-i18n="tab_h20">Holdout-20 (R1 → R2)</button>
          <button class="tab-btn" role="tab" aria-selected="false" data-tab="h30" data-i18n="tab_h30">Holdout-30 &amp; Django-10</button>
          <button class="tab-btn" role="tab" aria-selected="false" data-tab="repos" data-i18n="tab_repos">Per-Repo Breakdown (6)</button>
          <button class="tab-btn" role="tab" aria-selected="false" data-tab="matrix" data-i18n="tab_matrix">Task × Arm Matrix (30 Bugs)</button>
          <button class="tab-btn" role="tab" aria-selected="false" data-tab="funnel" data-i18n="tab_funnel">Harvest Funnels (R1 &amp; R2)</button>
        </div>

        <div class="panel active" id="panel-h20" role="tabpanel"></div>
        <div class="panel" id="panel-h30" role="tabpanel"></div>
        <div class="panel" id="panel-repos" role="tabpanel"></div>
        <div class="panel" id="panel-matrix" role="tabpanel"></div>
        <div class="panel" id="panel-funnel" role="tabpanel"></div>

        <div class="callout" data-i18n-html="stat_honesty">
          <strong>Statistical &amp; Audit Transparency:</strong> Only the <strong>Chinese (zh) subset</strong> reaches 1-sided McNemar <code>p &lt; 0.05</code> (R2 Holdout-20 zh: <code>5W/0L, p=0.03125</code>; R1 Holdout-30 zh: <code>7W/1L, p=0.03516</code>). Combined EN+ZH lifts are promising (Holdout-20 R2 <code>p=0.073</code>; Holdout-30 R1 <code>p=0.07173</code>, R2 <code>p=0.16615</code>) but not below 0.05 overall. In <code>round2_holdout_ab_30bug.json</code>, <code>base</code> and <code>r1_ep3</code> Holdout-20 rows are seeded from Round-1 archives, and <code>blend_50_50</code> ran on Holdout-20 (40 trials) only — not Django-10.
        </div>
      </div>
    </div>
  </section>

  <!-- COST & VRAM SIMULATOR -->
  <section id="simulator">
    <div class="wrap">
      <div class="sec-head">
        <div>
          <div class="sec-kicker" data-i18n="sim_kicker">Hardware Economics · Measured vs User Estimates</div>
          <h2 data-i18n="sim_title">Interactive Cost &amp; VRAM Simulator</h2>
          <p class="sec-desc" data-i18n="sim_desc">
            Compare actual HarnessDistill training costs (RTX PRO 6000D &amp; local 8 GB 3-tier offload in scripts/run_local_v030.sh) against editable Cloud H100/H200 and Multi-Agent Frontier API baselines.
          </p>
        </div>
      </div>

      <div class="card">
        <div class="sim-grid">
          <div>
            <div class="field">
              <label><span data-i18n="sim_lora_rank">LoRA Rank (r)</span><span class="mono" id="sim-rank-lbl">r=32 (95.7 MB)</span></label>
              <div class="seg" id="sim-rank-seg">
                <button type="button" data-rank="16">r=16 (Local 8GB)</button>
                <button type="button" class="active" data-rank="32">r=32 (Cloud 40K)</button>
              </div>
            </div>
            <div class="field">
              <label><span data-i18n="sim_rounds">RSI Rounds</span><span class="mono" id="sim-rounds-val">2</span></label>
              <input id="sim-rounds" type="range" min="1" max="4" step="1" value="2" />
            </div>
            <div class="field">
              <label><span data-i18n="sim_tok">Harvest Tokens / Round (M)</span><span class="mono" id="sim-tok-val">1.82M</span></label>
              <input id="sim-tok" type="range" min="0.5" max="10" step="0.1" value="1.8" />
            </div>
            <div class="field">
              <label><span data-i18n="sim_api_rate">Frontier API Price ($ / 1M tok blended)</span><span class="mono" id="sim-api-val">$6.00</span></label>
              <input id="sim-api-rate" type="range" min="1" max="25" step="0.5" value="6" />
            </div>
            <div class="field">
              <label><span data-i18n="sim_h100_rate">Cloud H100/H200 Rental ($ / hr)</span><span class="mono" id="sim-h100-val">$2.80</span></label>
              <input id="sim-h100-rate" type="range" min="1.5" max="6" step="0.1" value="2.8" />
            </div>
            <div class="field" style="margin-bottom:0;">
              <label><span data-i18n="sim_fx">USD / CNY Rate</span><span class="mono" id="sim-fx-val">¥7.25</span></label>
              <input id="sim-fx" type="range" min="6.5" max="8.0" step="0.05" value="7.25" />
            </div>
          </div>

          <div>
            <div class="tier-cards" id="sim-tiers"></div>
            <div class="subcard" style="margin-top:14px;">
              <h3 data-i18n="sim_vram_title">Peak VRAM &amp; Total Cost Comparison</h3>
              <div class="meta" data-i18n="sim_vram_meta">Tags show exact source: [measured] from logs/README, [script] from run_local_v030.sh, [estimate] from your sliders.</div>
              <div id="sim-bars"></div>
            </div>
          </div>
        </div>
      </div>
    </div>
  </section>

  <!-- DOUBLE-HELIX RSI PIPELINE -->
  <section id="pipeline">
    <div class="wrap">
      <div class="sec-head">
        <div>
          <div class="sec-kicker" data-i18n="pipe_kicker">Architecture · Hermetic Cascade → Shell-Stripped Weights</div>
          <h2 data-i18n="pipe_title">8-Stage Double-Helix RSI Walkthrough</h2>
          <p class="sec-desc" data-i18n="pipe_desc">
            Click any stage to inspect exact mechanics, tensor math, anti-cheat guarantees, and measured operational telemetry.
          </p>
        </div>
      </div>
      <div class="card">
        <div class="stage-rail" id="stage-rail" role="tablist" aria-label="RSI pipeline stages"></div>
        <div class="stage-detail" id="stage-detail"></div>
      </div>
    </div>
  </section>

  <!-- 1-CLICK COPY & PARTICIPATE HUB -->
  <section id="participate">
    <div class="wrap">
      <div class="sec-head">
        <div>
          <div class="sec-kicker" data-i18n="hub_kicker">No H100 Required · Try, Verify, or Submit a PR in 60s</div>
          <h2 data-i18n="hub_title">1-Click Copy &amp; Community Hub</h2>
          <p class="sec-desc" data-i18n="hub_desc">
            Run the 95.7 MB GGUF LoRA locally with llama-server, wire up the zero-dependency stdio MCP server, launch in Codespaces/Colab, or submit a verified community eval receipt.
          </p>
        </div>
      </div>
      <div class="hub-grid" id="hub-grid"></div>
    </div>
  </section>
</main>

<footer>
  <div class="wrap foot-inner">
    <div>
      <strong>HarnessDistill v{payload["version"]}</strong> · MIT License ·
      <a href="{REPO_URL}" target="_blank" rel="noopener">GitHub</a> ·
      <a href="{HF_R2_MODEL}" target="_blank" rel="noopener">HuggingFace Round-2</a> ·
      <a href="{HF_R2_DATA}" target="_blank" rel="noopener">Dataset (133 clean)</a>
    </div>
    <div class="mono" data-i18n="foot_gen">Generated from benchmarks/results/*.json · Zero external CDNs · Zero host-path leaks</div>
  </div>
</footer>

<div class="toast" id="toast" role="status" aria-live="polite">Copied!</div>

<script id="hd-data" type="application/json">{data_json}</script>
<script>
(() => {{
  "use strict";
  const DATA = JSON.parse(document.getElementById("hd-data").textContent);
  const M = DATA.metrics;
  const OPS = DATA.ops;
  const URLS = DATA.urls;

  const esc = s => String(s ?? "").replace(/[&<>"']/g, c => ({{"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;","'":"&#39;"}}[c]));
  const pct = (n, d) => d ? ((100 * n) / d).toFixed(1) + "%" : "—";

  const I18N = {{
    en: {{
      nav_bench: "Benchmarks",
      nav_sim: "Cost & VRAM",
      nav_pipe: "Pipeline",
      nav_hub: "Quickstart & PRs",
      pill_lora: "95.7 MB GGUF LoRA · 440/440 qwen4exp tensors",
      pill_cost: "R1 ¥13.75 ($1.90) · R2 <¥20 (~$2.50)",
      pill_local: "8 GB Laptop 3-Tier Offload (tail_prune 8K)",
      pill_mit: "MIT · Zero External CDN",
      hero_title: 'Distill Multi-Agent Harnesses into a <span class="grad">95.7 MB GGUF LoRA</span>',
      hero_sub: "Two recursive self-improvement (RSI) rounds lift Qwen4-35B-A3B naked pass rate across 20 strictly disjoint SWE-bench Verified bugs (40 paired EN+ZH trials) from 27.5% → 40.0% → 42.5%, pushing Chinese to 45.0% (2.25×, 5W/0L, exact 1-sided McNemar p=0.03125) with zero heavy external scaffold at inference time.",
      cta_explore: "Explore Real Benchmarks",
      cta_codespaces: "Open in Codespaces",
      cta_colab: "Open in Colab",
      cta_hf: "HuggingFace Weights",
      bench_kicker: "Verified Benchmark Truth · benchmarks/results/*.json",
      bench_title: "Interactive SWE-bench Verified Explorer",
      bench_desc: "Every percentage, win/loss count, and exact McNemar p-value below is generated directly from the repository JSON artifacts by scripts/build_showcase.py.",
      bench_badge: "0% train/test overlap · single-commit git archive",
      tab_h20: "Holdout-20 (R1 → R2)",
      tab_h30: "Holdout-30 & Django-10",
      tab_repos: "Per-Repo Breakdown (6)",
      tab_matrix: "Task × Arm Matrix (30 Bugs)",
      tab_funnel: "Harvest Funnels (R1 & R2)",
      stat_honesty: '<strong>Statistical &amp; Audit Transparency:</strong> Only the <strong>Chinese (zh) subset</strong> reaches 1-sided McNemar <code>p &lt; 0.05</code> (R2 Holdout-20 zh: <code>5W/0L, p=0.03125</code>; R1 Holdout-30 zh: <code>7W/1L, p=0.03516</code>). Combined EN+ZH lifts are promising (Holdout-20 R2 <code>p=0.073</code>; Holdout-30 R1 <code>p=0.07173</code>, R2 <code>p=0.16615</code>) but not below 0.05 overall. In <code>round2_holdout_ab_30bug.json</code>, <code>base</code> and <code>r1_ep3</code> Holdout-20 rows are seeded from Round-1 archives, and <code>blend_50_50</code> ran on Holdout-20 (40 trials) only — not Django-10.',
      sim_kicker: "Hardware Economics · Measured vs User Estimates",
      sim_title: "Interactive Cost & VRAM Simulator",
      sim_desc: "Compare actual HarnessDistill training costs (RTX PRO 6000D & local 8 GB 3-tier offload in scripts/run_local_v030.sh) against editable Cloud H100/H200 and Multi-Agent Frontier API baselines.",
      sim_lora_rank: "LoRA Rank (r)",
      sim_rounds: "RSI Rounds",
      sim_tok: "Harvest Tokens / Round (M)",
      sim_api_rate: "Frontier API Price ($ / 1M tok blended)",
      sim_h100_rate: "Cloud H100/H200 Rental ($ / hr)",
      sim_fx: "USD / CNY Rate",
      sim_vram_title: "Peak VRAM & Total Cost Comparison",
      sim_vram_meta: "Tags show exact source: [measured] from logs/README, [script] from run_local_v030.sh, [estimate] from your sliders.",
      pipe_kicker: "Architecture · Hermetic Cascade → Shell-Stripped Weights",
      pipe_title: "8-Stage Double-Helix RSI Walkthrough",
      pipe_desc: "Click any stage to inspect exact mechanics, tensor math, anti-cheat guarantees, and measured operational telemetry.",
      hub_kicker: "No H100 Required · Try, Verify, or Submit a PR in 60s",
      hub_title: "1-Click Copy & Community Hub",
      hub_desc: "Run the 95.7 MB GGUF LoRA locally with llama-server, wire up the zero-dependency stdio MCP server, launch in Codespaces/Colab, or submit a verified community eval receipt.",
      foot_gen: "Generated from benchmarks/results/*.json · Zero external CDNs · Zero host-path leaks",
      copy: "Copy",
      copied: "Copied!",
      toggle_lang: "中文",
      search_ph: "Filter task ID or repo...",
      all_splits: "All 30 bugs",
      only_h20: "Holdout-20 (20)",
      only_dj: "Django-10 (10)",
      all_filters: "All outcomes",
      only_diff: "Discordant only",
      only_uniq: "Unique R1/R2/Blend wins",
      showing: "Showing",
      bugs: "bugs",
      tag_json: "JSON",
      tag_ops: "README/ops",
      tag_script: "script",
      tag_est: "estimate",
    }},
    zh: {{
      nav_bench: "基准实测",
      nav_sim: "成本与显存",
      nav_pipe: "架构流程",
      nav_hub: "快速上手与PR",
      pill_lora: "95.7 MB GGUF LoRA · 440/440 qwen4exp 张量",
      pill_cost: "R1 ¥13.75 ($1.90) · R2 <¥20 (~$2.50)",
      pill_local: "8 GB 笔记本三层卸载 (tail_prune 8K)",
      pill_mit: "MIT · 零外部 CDN",
      hero_title: '把多 Agent 框架能力上限脱壳压入 <span class="grad">95.7 MB GGUF LoRA</span>',
      hero_sub: "两轮真实递归自进化（RSI）将 Qwen4-35B-A3B 在 20 道严格留出 SWE-bench Verified 真题（40 次中英配对）上的纯裸考通过率推升至 27.5% → 40.0% → 42.5%，中文跃升至 45.0%（2.25×，5 胜 0 负，单尾精确 McNemar p=0.03125），推理阶段无需任何外部重型框架。",
      cta_explore: "探索真实基准数据",
      cta_codespaces: "在 Codespaces 打开",
      cta_colab: "在 Colab 打开",
      cta_hf: "HuggingFace 权重",
      bench_kicker: "真实基准数据来源 · benchmarks/results/*.json",
      bench_title: "SWE-bench Verified 交互式评测浏览器",
      bench_desc: "下方每个百分比、胜负场次与精确 McNemar p 值均由 scripts/build_showcase.py 直接从仓库 JSON 原始结果生成。",
      bench_badge: "0% 训练/测试重叠 · 单提交 git archive 隔离",
      tab_h20: "Holdout-20 (R1 → R2)",
      tab_h30: "Holdout-30 与 Django-10",
      tab_repos: "按仓库拆解 (6 库)",
      tab_matrix: "逐题 × 权重矩阵 (30 题)",
      tab_funnel: "收获漏斗 (R1 与 R2)",
      stat_honesty: '<strong>统计学与审计透明度说明：</strong>仅<strong>中文（zh）子集</strong>达到单尾 McNemar <code>p &lt; 0.05</code>（R2 Holdout-20 zh：<code>5胜0负，p=0.03125</code>；R1 Holdout-30 zh：<code>7胜1负，p=0.03516</code>）。中英合并提升为正向趋势（Holdout-20 R2 <code>p=0.073</code>；Holdout-30 R1 <code>p=0.07173</code>，R2 <code>p=0.16615</code>），整体未低于 0.05。<code>round2_holdout_ab_30bug.json</code> 中 <code>base</code> 与 <code>r1_ep3</code> 的 Holdout-20 行复用 Round-1 归档记录，且 <code>blend_50_50</code> 仅在 Holdout-20（40 次）评测，未跑 Django-10。',
      sim_kicker: "硬件经济学 · 实测数据 vs 可调估算",
      sim_title: "交互式成本与显存模拟器",
      sim_desc: "将 HarnessDistill 真实训练成本（云端 RTX PRO 6000D 与本地 8 GB 三层卸载 run_local_v030.sh）与可调参数的云端 H100/H200 及多 Agent 商业 API 成本进行对比。",
      sim_lora_rank: "LoRA 秩 (r)",
      sim_rounds: "RSI 迭代轮数",
      sim_tok: "每轮收获 Token 量 (M)",
      sim_api_rate: "商业前沿 API 均价 ($ / 1M tok)",
      sim_h100_rate: "云端 H100/H200 租金 ($ / 小时)",
      sim_fx: "美元 / 人民币汇率",
      sim_vram_title: "峰值显存与总成本对比",
      sim_vram_meta: "标签标注数据来源：[measured] 日志/README 实测，[script] 脚本默认值，[estimate] 随滑块估算。",
      pipe_kicker: "核心架构 · 防作弊级联漏斗 → 脱壳写入权重",
      pipe_title: "8 阶段双螺旋 RSI 全流程交互导览",
      pipe_desc: "点击任意阶段查看实现机制、张量融合数学、防作弊隔离措施及实测运行遥测。",
      hub_kicker: "无需 H100 · 60 秒本地试用、验证或提交 PR",
      hub_title: "一键复制与社区参与中心",
      hub_desc: "用 llama-server 本地热加载 95.7 MB GGUF LoRA、接入零依赖 stdio MCP 服务、启动 Codespaces/Colab，或提交你的社区复测回执。",
      foot_gen: "由 benchmarks/results/*.json 自动构建 · 零外部 CDN · 零本机路径泄露",
      copy: "复制",
      copied: "已复制！",
      toggle_lang: "EN",
      search_ph: "搜索题号或仓库...",
      all_splits: "全部 30 题",
      only_h20: "Holdout-20 (20)",
      only_dj: "Django-10 (10)",
      all_filters: "全部结果",
      only_diff: "仅看分歧题",
      only_uniq: "独门胜出 (R1/R2/Blend)",
      showing: "当前显示",
      bugs: "题",
      tag_json: "JSON",
      tag_ops: "实测/文档",
      tag_script: "脚本参数",
      tag_est: "估算",
    }},
  }};

  let lang = new URLSearchParams(location.search).get("lang") || localStorage.getItem("hd-lang") || "en";
  if (lang !== "en" && lang !== "zh") lang = "en";
  let theme = localStorage.getItem("hd-theme") || "dark";
  if (theme !== "dark" && theme !== "light") theme = "dark";

  const t = k => (I18N[lang] && I18N[lang][k]) || I18N.en[k] || k;

  function showToast(msg) {{
    const el = document.getElementById("toast");
    el.textContent = msg;
    el.classList.add("show");
    clearTimeout(showToast._tid);
    showToast._tid = setTimeout(() => el.classList.remove("show"), 1600);
  }}

  async function copyText(txt) {{
    try {{
      await navigator.clipboard.writeText(txt);
      showToast(t("copied"));
    }} catch (_e) {{
      const ta = document.createElement("textarea");
      ta.value = txt;
      ta.style.position = "fixed";
      ta.style.opacity = "0";
      document.body.appendChild(ta);
      ta.select();
      try {{ document.execCommand("copy"); showToast(t("copied")); }} catch (_e2) {{}}
      document.body.removeChild(ta);
    }}
  }}

  function renderKPIs() {{
    const h20r1 = M.holdout_combined;
    const h20r2 = M.round2_vs_base_combined;
    const h20zh = M.round2_vs_base_zh;
    const h30r1 = M.holdout30_r1_vs_base;
    const u30 = M.holdout30_union_r1_r2_pass;
    const items = [
      {{
        lbl: lang === "zh" ? "Holdout-20 双语裸考" : "Holdout-20 (EN+ZH)",
        val: `${{pct(h20r2.lora_total_pass, h20r2.paired_trials)}}`,
        sub: `${{pct(h20r1.base_total_pass, 40)}} → ${{pct(h20r1.lora_total_pass, 40)}} → ${{h20r2.lora_total_pass}}/40 (+15.0 pp)`,
        color: "var(--emerald-txt)",
        tag: t("tag_json"),
      }},
      {{
        lbl: lang === "zh" ? "Holdout-20 中文裸考" : "Holdout-20 Chinese (ZH)",
        val: `${{pct(h20zh.lora_total_pass, 20)}}`,
        sub: `${{h20zh.base_total_pass}}/20 → ${{h20zh.lora_total_pass}}/20 (2.25× · 5W/0L · p=${{h20zh.mcnemar_one_sided_p}})`,
        color: "var(--amber-txt)",
        tag: t("tag_json"),
      }},
      {{
        lbl: lang === "zh" ? "Holdout-30 并集上限" : "Holdout-30 Union Oracle",
        val: `${{u30}}/60`,
        sub: `R1 ${{h30r1.lora_total_pass}}/60 · R2 ${{M.holdout30_r2_vs_base.lora_total_pass}}/60 · Base ${{h30r1.base_total_pass}}/60`,
        color: "var(--violet-txt)",
        tag: t("tag_json"),
      }},
      {{
        lbl: lang === "zh" ? "GGUF LoRA 体积" : "Exported GGUF LoRA",
        val: `${{OPS.lora_size_mb}} MB`,
        sub: `${{OPS.gguf_tensors}}/${{OPS.gguf_tensors}} tensors · ${{OPS.trainable_params_m}}M params (${{OPS.trainable_pct}}%)`,
        color: "var(--blue-txt)",
        tag: t("tag_ops"),
      }},
      {{
        lbl: lang === "zh" ? "单轮云端成本" : "Cloud Cost / Round",
        val: `¥13.75`,
        sub: lang === "zh" ? "R1 实付 ¥13.75 ($1.90) · R2 不到 ¥20 (~$2.50)" : "R1 ¥13.75 ($1.90) · R2 <¥20 (~$2.50)",
        color: "var(--emerald-txt)",
        tag: t("tag_ops"),
      }},
    ];
    document.getElementById("kpi-grid").innerHTML = items.map(it => `
      <div class="kpi">
        <div class="kpi-lbl"><span>${{esc(it.lbl)}}</span><span class="src-tag">${{esc(it.tag)}}</span></div>
        <div class="kpi-val" style="color:${{it.color}}">${{esc(it.val)}}</div>
        <div class="kpi-sub">${{esc(it.sub)}}</div>
      </div>
    `).join("");
  }}

  function barRow(label, valueText, frac, cls) {{
    const w = Math.max(2, Math.min(100, frac * 100)).toFixed(1);
    return `
      <div class="bar-row">
        <div class="bar-lbl"><span>${{esc(label)}}</span><strong>${{esc(valueText)}}</strong></div>
        <div class="bar-track"><div class="bar-fill ${{cls}}" style="width:${{w}}%"></div></div>
      </div>`;
  }}

  function renderH20() {{
    const r1 = M.holdout_combined;
    const r2 = M.round2_vs_base_combined;
    const bl = M.holdout20_blend_vs_base;
    const h7 = M.holdout_initial_7bug;
    const h13 = M.holdout_replication_13bug;
    const zh = M.round2_vs_base_zh;
    const en = M.round2_vs_base_en;
    const u2 = M.holdout20_union_r1_r2_pass;
    const u3 = M.holdout20_union_r1_r2_blend_pass;
    const ep2 = DATA.h7_epoch2;

    document.getElementById("panel-h20").innerHTML = `
      <div class="chart-grid">
        <div class="subcard">
          <h3>${{lang === "zh" ? "双语总通过率 (EN+ZH · 40 次配对)" : "Bilingual Pass Rate (EN+ZH · 40 Trials)"}}</h3>
          <div class="meta">${{lang === "zh" ? "20 道严格留出未见真题 · 单调提升 Base → R1 → R2" : "20 strictly disjoint held-out bugs · Monotonic Base → R1 → R2"}}</div>
          ${{barRow("Base (scale=0.0)", `${{r1.base_total_pass}}/40 (${{pct(r1.base_total_pass,40)}})`, r1.base_total_pass/40, "base")}}
          ${{barRow("R1-ep3 (v0.1.0)", `${{r1.lora_total_pass}}/40 (${{pct(r1.lora_total_pass,40)}}) · p=${{r1.mcnemar_one_sided_p}}`, r1.lora_total_pass/40, "r1")}}
          ${{barRow("R2-ep3 (v0.2.0)", `${{r2.lora_total_pass}}/40 (${{pct(r2.lora_total_pass,40)}}) · p=${{r2.mcnemar_one_sided_p}}`, r2.lora_total_pass/40, "r2")}}
          ${{barRow("blend_50_50 (0.5 R1+0.5 R2)", `${{bl.lora_total_pass}}/40 (${{pct(bl.lora_total_pass,40)}}) · p=${{bl.mcnemar_one_sided_p}}`, bl.lora_total_pass/40, "blend")}}
          ${{barRow(lang==="zh"?"三 LoRA 并集上限 (R1|R2|Blend)":"3-LoRA Union Oracle (R1|R2|Blend)", `${{u3}}/40 (${{pct(u3,40)}})`, u3/40, "oracle")}}
        </div>

        <div class="subcard">
          <h3>${{lang === "zh" ? "分语种拆解 (ZH 2.25× 首次反超 EN)" : "Language Split (ZH 2.25× surpasses EN)"}}</h3>
          <div class="meta">${{lang === "zh" ? "各 20 次配对 · 中文 R2 零回退 (5W/0L, p=0.03125)" : "20 paired trials each · ZH R2 has 0 regressions (5W/0L, p=0.03125)"}}</div>
          ${{barRow("ZH · Base", `${{zh.base_total_pass}}/20 (${{pct(zh.base_total_pass,20)}})`, zh.base_total_pass/20, "base")}}
          ${{barRow("ZH · R1-ep3 (4W/0L, p=0.0625)", `${{r1.by_lang.zh.lora_pass}}/20 (${{pct(r1.by_lang.zh.lora_pass,20)}})`, r1.by_lang.zh.lora_pass/20, "r1")}}
          ${{barRow("ZH · R2-ep3 (5W/0L, p=0.03125 ★)", `${{zh.lora_total_pass}}/20 (${{pct(zh.lora_total_pass,20)}})`, zh.lora_total_pass/20, "amber")}}
          ${{barRow("EN · Base", `${{en.base_total_pass}}/20 (${{pct(en.base_total_pass,20)}})`, en.base_total_pass/20, "base")}}
          ${{barRow("EN · R1-ep3 / R2-ep3 / Blend", `${{en.lora_total_pass}}/20 (${{pct(en.lora_total_pass,20)}})`, en.lora_total_pass/20, "r2")}}
        </div>
      </div>

      <div class="table-wrap" style="margin-top:16px;">
        <table>
          <thead><tr>
            <th>${{lang==="zh"?"评测分片":"Split"}}</th>
            <th class="num">${{lang==="zh"?"配对次数":"Trials"}}</th>
            <th class="num">Base</th>
            <th class="num">Arm</th>
            <th class="num">Δ pp</th>
            <th class="num">W / L</th>
            <th class="num">McNemar 1s p</th>
            <th class="num">McNemar 2s p</th>
          </tr></thead>
          <tbody>
            <tr><td>Initial 7-bug (R1 vs Base)${{ep2 ? ` · ep2=${{ep2.passed}}/14` : ""}}</td><td class="num">14</td><td class="num">${{h7.base_total_pass}}/14</td><td class="num">${{h7.lora_total_pass}}/14</td><td class="num">+${{h7.delta_pp}}</td><td class="num">${{h7.discordant_lora_wins}}/${{h7.discordant_base_wins}}</td><td class="num">${{h7.mcnemar_one_sided_p}}</td><td class="num">${{h7.mcnemar_two_sided_p}}</td></tr>
            <tr><td>Replication 13-bug (R1 vs Base)</td><td class="num">26</td><td class="num">${{h13.base_total_pass}}/26</td><td class="num">${{h13.lora_total_pass}}/26</td><td class="num">+${{h13.delta_pp}}</td><td class="num">${{h13.discordant_lora_wins}}/${{h13.discordant_base_wins}}</td><td class="num">${{h13.mcnemar_one_sided_p}}</td><td class="num">${{h13.mcnemar_two_sided_p}}</td></tr>
            <tr><td>Holdout-20 Combined (R1 vs Base)</td><td class="num">40</td><td class="num">${{r1.base_total_pass}}/40</td><td class="num">${{r1.lora_total_pass}}/40</td><td class="num">+${{r1.delta_pp}}</td><td class="num">${{r1.discordant_lora_wins}}/${{r1.discordant_base_wins}}</td><td class="num">${{r1.mcnemar_one_sided_p}}</td><td class="num">${{r1.mcnemar_two_sided_p}}</td></tr>
            <tr><td>Holdout-20 Combined (R2 vs Base)</td><td class="num">40</td><td class="num">${{r2.base_total_pass}}/40</td><td class="num">${{r2.lora_total_pass}}/40</td><td class="num">+${{r2.delta_pp}}</td><td class="num">${{r2.discordant_lora_wins}}/${{r2.discordant_base_wins}}</td><td class="num">${{r2.mcnemar_one_sided_p}}</td><td class="num">${{r2.mcnemar_two_sided_p}}</td></tr>
            <tr><td><strong>Holdout-20 ZH (R2 vs Base) ★</strong></td><td class="num">20</td><td class="num">${{zh.base_total_pass}}/20</td><td class="num">${{zh.lora_total_pass}}/20</td><td class="num">+${{zh.delta_pp}}</td><td class="num"><strong>${{zh.discordant_lora_wins}}/${{zh.discordant_base_wins}}</strong></td><td class="num"><strong>${{zh.mcnemar_one_sided_p}}</strong></td><td class="num">${{zh.mcnemar_two_sided_p}}</td></tr>
            <tr><td>Holdout-20 blend_50_50 vs Base</td><td class="num">40</td><td class="num">${{bl.base_total_pass}}/40</td><td class="num">${{bl.lora_total_pass}}/40</td><td class="num">+${{bl.delta_pp}}</td><td class="num">${{bl.discordant_lora_wins}}/${{bl.discordant_base_wins}}</td><td class="num">${{bl.mcnemar_one_sided_p}}</td><td class="num">${{bl.mcnemar_two_sided_p}}</td></tr>
          </tbody>
        </table>
      </div>
      <div class="callout callout-blue" style="margin-top:12px;">
        <strong>${{lang==="zh"?"并集互补效应":"Union Oracle Synergy"}}:</strong>
        ${{lang==="zh"
          ? `R1|R2 并集为 <code>${{u2}}/40 (${{pct(u2,40)}})</code>；加入 <code>blend_50_50</code> 后独门解出 <code>requests-1142 en</code>、<code>sphinx-11445 zh</code>、<code>sympy-19495 zh</code>，推高至 <code>${{u3}}/40 (${{pct(u3,40)}})</code>。`
          : `R1|R2 union reaches <code>${{u2}}/40 (${{pct(u2,40)}})</code>; <code>blend_50_50</code> uniquely solves <code>requests-1142 en</code>, <code>sphinx-11445 zh</code>, and <code>sympy-19495 zh</code>, lifting the 3-LoRA oracle to <code>${{u3}}/40 (${{pct(u3,40)}})</code>.`}}
      </div>`;
  }}

  function renderH30() {{
    const r1 = M.holdout30_r1_vs_base;
    const r1zh = M.holdout30_r1_vs_base_zh;
    const r1en = M.holdout30_r1_vs_base_en;
    const r2 = M.holdout30_r2_vs_base;
    const r2zh = M.holdout30_r2_vs_base_zh;
    const r2en = M.holdout30_r2_vs_base_en;
    const dj1 = M.django10_r1_vs_base;
    const dj2 = M.django10_r2_vs_base;
    const r1r2 = M.holdout30_r1_vs_r2;
    const u30 = M.holdout30_union_r1_r2_pass;

    document.getElementById("panel-h30").innerHTML = `
      <div class="chart-grid">
        <div class="subcard">
          <h3>${{lang==="zh"?"Holdout-30 全量 (Holdout-20 + Django-10)":"Holdout-30 Combined (60 Paired Trials)"}}</h3>
          <div class="meta">${{lang==="zh"?"R1 强在 django/sympy/zh · R2 强在 en 与 5/6 仓库广度":"R1 leads django/sympy/zh · R2 leads en & 5/6 repo breadth"}}</div>
          ${{barRow("Base (3/6 repos)", `${{r1.base_total_pass}}/60 (${{pct(r1.base_total_pass,60)}})`, r1.base_total_pass/60, "base")}}
          ${{barRow(`R1-ep3 (3/6 repos · p=${{r1.mcnemar_one_sided_p}})`, `${{r1.lora_total_pass}}/60 (${{pct(r1.lora_total_pass,60)}})`, r1.lora_total_pass/60, "r1")}}
          ${{barRow(`R2-ep3 (5/6 repos · p=${{r2.mcnemar_one_sided_p}})`, `${{r2.lora_total_pass}}/60 (${{pct(r2.lora_total_pass,60)}})`, r2.lora_total_pass/60, "r2")}}
          ${{barRow("R1|R2 Union Oracle", `${{u30}}/60 (${{pct(u30,60)}})`, u30/60, "oracle")}}
        </div>

        <div class="subcard">
          <h3>${{lang==="zh"?"Django-10 全新实测 (20 次配对)":"Django-10 Fresh Suite (20 Paired Trials)"}}</h3>
          <div class="meta">${{lang==="zh"?"blend_50_50 尚未在 Django-10 上评测":"blend_50_50 was NOT evaluated on Django-10"}}</div>
          ${{barRow("Base (7/10 bugs)", `${{dj1.base_total_pass}}/20 (${{pct(dj1.base_total_pass,20)}})`, dj1.base_total_pass/20, "base")}}
          ${{barRow(`R1-ep3 (9/10 bugs · p=${{dj1.mcnemar_one_sided_p}})`, `${{dj1.lora_total_pass}}/20 (${{pct(dj1.lora_total_pass,20)}})`, dj1.lora_total_pass/20, "r1")}}
          ${{barRow(`R2-ep3 (7/10 bugs · en 7/10, zh 4/10)`, `${{dj2.lora_total_pass}}/20 (${{pct(dj2.lora_total_pass,20)}})`, dj2.lora_total_pass/20, "r2")}}
          ${{barRow("R1-ep3 ZH on Holdout-30 (7W/1L, p=0.03516 ★)", `${{r1zh.lora_total_pass}}/30 (${{pct(r1zh.lora_total_pass,30)}})`, r1zh.lora_total_pass/30, "amber")}}
        </div>
      </div>

      <div class="table-wrap" style="margin-top:16px;">
        <table>
          <thead><tr><th>Comparison</th><th class="num">Trials</th><th class="num">Base / Ref</th><th class="num">Arm</th><th class="num">Δ pp</th><th class="num">W / L</th><th class="num">1s p</th><th class="num">2s p</th></tr></thead>
          <tbody>
            <tr><td>Holdout-30 · R1-ep3 vs Base</td><td class="num">60</td><td class="num">${{r1.base_total_pass}}/60</td><td class="num">${{r1.lora_total_pass}}/60</td><td class="num">+${{r1.delta_pp}}</td><td class="num">${{r1.discordant_lora_wins}}/${{r1.discordant_base_wins}}</td><td class="num">${{r1.mcnemar_one_sided_p}}</td><td class="num">${{r1.mcnemar_two_sided_p}}</td></tr>
            <tr><td><strong>Holdout-30 ZH · R1-ep3 vs Base ★</strong></td><td class="num">30</td><td class="num">${{r1zh.base_total_pass}}/30</td><td class="num">${{r1zh.lora_total_pass}}/30</td><td class="num">+${{r1zh.delta_pp}}</td><td class="num"><strong>${{r1zh.discordant_lora_wins}}/${{r1zh.discordant_base_wins}}</strong></td><td class="num"><strong>${{r1zh.mcnemar_one_sided_p}}</strong></td><td class="num">${{r1zh.mcnemar_two_sided_p}}</td></tr>
            <tr><td>Holdout-30 EN · R1-ep3 vs Base</td><td class="num">30</td><td class="num">${{r1en.base_total_pass}}/30</td><td class="num">${{r1en.lora_total_pass}}/30</td><td class="num">+${{r1en.delta_pp}}</td><td class="num">${{r1en.discordant_lora_wins}}/${{r1en.discordant_base_wins}}</td><td class="num">${{r1en.mcnemar_one_sided_p}}</td><td class="num">${{r1en.mcnemar_two_sided_p}}</td></tr>
            <tr><td>Holdout-30 · R2-ep3 vs Base</td><td class="num">60</td><td class="num">${{r2.base_total_pass}}/60</td><td class="num">${{r2.lora_total_pass}}/60</td><td class="num">+${{r2.delta_pp}}</td><td class="num">${{r2.discordant_lora_wins}}/${{r2.discordant_base_wins}}</td><td class="num">${{r2.mcnemar_one_sided_p}}</td><td class="num">${{r2.mcnemar_two_sided_p}}</td></tr>
            <tr><td>Holdout-30 EN · R2-ep3 vs Base</td><td class="num">30</td><td class="num">${{r2en.base_total_pass}}/30</td><td class="num">${{r2en.lora_total_pass}}/30</td><td class="num">+${{r2en.delta_pp}}</td><td class="num">${{r2en.discordant_lora_wins}}/${{r2en.discordant_base_wins}}</td><td class="num">${{r2en.mcnemar_one_sided_p}}</td><td class="num">${{r2en.mcnemar_two_sided_p}}</td></tr>
            <tr><td>Holdout-30 ZH · R2-ep3 vs Base</td><td class="num">30</td><td class="num">${{r2zh.base_total_pass}}/30</td><td class="num">${{r2zh.lora_total_pass}}/30</td><td class="num">+${{r2zh.delta_pp}}</td><td class="num">${{r2zh.discordant_lora_wins}}/${{r2zh.discordant_base_wins}}</td><td class="num">${{r2zh.mcnemar_one_sided_p}}</td><td class="num">${{r2zh.mcnemar_two_sided_p}}</td></tr>
            <tr><td>Holdout-30 · R1-ep3 vs R2-ep3 (complementary)</td><td class="num">60</td><td class="num">${{r1r2.base_total_pass}}/60</td><td class="num">${{r1r2.lora_total_pass}}/60</td><td class="num">+${{r1r2.delta_pp}}</td><td class="num">${{r1r2.discordant_lora_wins}}/${{r1r2.discordant_base_wins}}</td><td class="num">${{r1r2.mcnemar_one_sided_p}}</td><td class="num">${{r1r2.mcnemar_two_sided_p}}</td></tr>
          </tbody>
        </table>
      </div>`;
  }}

  function renderRepos() {{
    const cards = DATA.repos.map(r => `
      <div class="subcard">
        <h3>${{esc(r.repo)}}</h3>
        <div class="meta">${{r.bugs}} ${{lang==="zh"?"题":"bugs"}} · ${{r.trials}} ${{lang==="zh"?"次配对":"trials"}}</div>
        ${{barRow("Base", `${{r.base}}/${{r.trials}} (${{pct(r.base, r.trials)}})`, r.base/r.trials, "base")}}
        ${{barRow("R1-ep3", `${{r.r1_ep3}}/${{r.trials}} (${{pct(r.r1_ep3, r.trials)}})`, r.r1_ep3/r.trials, "r1")}}
        ${{barRow("R2-ep3", `${{r.r2_ep3}}/${{r.trials}} (${{pct(r.r2_ep3, r.trials)}})`, r.r2_ep3/r.trials, "r2")}}
        ${{r.blend_trials ? barRow("blend_50_50", `${{r.blend_50_50}}/${{r.blend_trials}} (${{pct(r.blend_50_50, r.blend_trials)}})`, r.blend_50_50/r.blend_trials, "blend") : `<div class="meta" style="margin:6px 0 0;">blend_50_50: ${{"not run"}}</div>`}}
      </div>
    `).join("");
    document.getElementById("panel-repos").innerHTML = `<div class="chart-grid">${{cards}}</div>`;
  }}

  let mQuery = "", mSplit = "all", mOutcome = "all";
  function renderMatrixShell() {{
    document.getElementById("panel-matrix").innerHTML = `
      <div class="filter-bar">
        <input type="search" id="mx-search" placeholder="${{esc(t("search_ph"))}}" value="${{esc(mQuery)}}" aria-label="Filter tasks" />
        <select id="mx-split" aria-label="Filter split">
          <option value="all">${{esc(t("all_splits"))}}</option>
          <option value="holdout20">${{esc(t("only_h20"))}}</option>
          <option value="django10">${{esc(t("only_dj"))}}</option>
        </select>
        <select id="mx-outcome" aria-label="Filter outcome">
          <option value="all">${{esc(t("all_filters"))}}</option>
          <option value="diff">${{esc(t("only_diff"))}}</option>
          <option value="uniq">${{esc(t("only_uniq"))}}</option>
        </select>
        <span class="pill" id="mx-count"></span>
      </div>
      <div class="table-wrap"><table id="mx-table"></table></div>`;
    document.getElementById("mx-split").value = mSplit;
    document.getElementById("mx-outcome").value = mOutcome;
    document.getElementById("mx-search").addEventListener("input", e => {{ mQuery = e.target.value; updateMatrixRows(); }});
    document.getElementById("mx-split").addEventListener("change", e => {{ mSplit = e.target.value; updateMatrixRows(); }});
    document.getElementById("mx-outcome").addEventListener("change", e => {{ mOutcome = e.target.value; updateMatrixRows(); }});
    updateMatrixRows();
  }}

  function chip(val, isUniq) {{
    if (val === null || val === undefined) return `<span class="chip na">—</span>`;
    if (val === 1) return `<span class="chip ${{isUniq ? "uniq" : "pass"}}">${{isUniq ? "★P" : "P"}}</span>`;
    return `<span class="chip fail">·</span>`;
  }}

  function updateMatrixRows() {{
    const q = mQuery.trim().toLowerCase();
    const filtered = DATA.matrix.filter(row => {{
      if (mSplit !== "all" && row.split !== mSplit) return false;
      if (q && !row.id.toLowerCase().includes(q) && !row.repo.toLowerCase().includes(q)) return false;
      const ls = Object.values(row.langs);
      if (mOutcome === "diff") {{
        return ls.some(v => {{
          const vals = [v.base, v.r1, v.r2].concat(v.blend !== null ? [v.blend] : []);
          return vals.some(x => x === 1) && vals.some(x => x === 0);
        }});
      }}
      if (mOutcome === "uniq") {{
        return ls.some(v => v.uniq !== "");
      }}
      return true;
    }});
    document.getElementById("mx-count").textContent = `${{t("showing")}} ${{filtered.length}}/${{DATA.matrix.length}} ${{t("bugs")}}`;
    const body = filtered.map(row => {{
      const en = row.langs.en || {{}};
      const zh = row.langs.zh || {{}};
      const flags = [en.note && `EN:${{en.note}}`, zh.note && `ZH:${{zh.note}}`].filter(Boolean).join(" · ");
      return `<tr>
        <td class="mono">${{esc(row.id)}}</td>
        <td>${{esc(row.short)}}</td>
        <td>${{chip(en.base, false)}}</td><td>${{chip(en.r1, en.uniq==="r1")}}</td><td>${{chip(en.r2, en.uniq==="r2")}}</td><td>${{chip(en.blend, en.uniq==="blend")}}</td>
        <td>${{chip(zh.base, false)}}</td><td>${{chip(zh.r1, zh.uniq==="r1")}}</td><td>${{chip(zh.r2, zh.uniq==="r2")}}</td><td>${{chip(zh.blend, zh.uniq==="blend")}}</td>
        <td class="mono" style="font-size:11px;color:var(--muted);">${{esc(flags || (en.uniq||zh.uniq ? `uniq:${{en.uniq||zh.uniq}}` : ""))}}</td>
      </tr>`;
    }}).join("");
    document.getElementById("mx-table").innerHTML = `
      <thead>
        <tr>
          <th rowspan="2">Task ID</th><th rowspan="2">Repo</th>
          <th colspan="4" style="text-align:center;border-bottom:1px solid var(--border);">English (EN)</th>
          <th colspan="4" style="text-align:center;border-bottom:1px solid var(--border);">Chinese (ZH)</th>
          <th rowspan="2">Note</th>
        </tr>
        <tr>
          <th>Base</th><th>R1</th><th>R2</th><th>Blend</th>
          <th>Base</th><th>R1</th><th>R2</th><th>Blend</th>
        </tr>
      </thead>
      <tbody>${{body || '<tr><td colspan="11" style="text-align:center;color:var(--muted);padding:18px;">No matching bugs</td></tr>'}}</tbody>`;
  }}

  function renderFunnel() {{
    const f1 = M.funnel;
    const f2 = M.round2_funnel;
    const hRows = f => Object.entries(f.wins_by_harness).sort((a,b)=>b[1]-a[1])
      .map(([k,v]) => barRow(k, `${{v}}/${{f.total_solved}}`, v/f.total_solved, k==="direct_react"?"base":k==="claude_code"?"r1":k==="pi"?"r2":"blend")).join("");
    const lRows = f => Object.entries(f.wins_by_language).sort((a,b)=>b[1]-a[1])
      .map(([k,v]) => barRow(k.toUpperCase(), `${{v}}/${{f.total_solved}}`, v/f.total_solved, k==="en"?"r1":"amber")).join("");

    document.getElementById("panel-funnel").innerHTML = `
      <div class="chart-grid">
        <div class="subcard">
          <h3>Round-1 Harvest Funnel (Base → 40 Bugs)</h3>
          <div class="meta">Upper bound harvested: ${{f1.upper_bound_harvested_for_distillation}} bugs · Unsolved: ${{f1.unsolved}}</div>
          ${{barRow("L1 direct_react (EN)", `${{f1.l1_baseline_solved}}/40 (${{pct(f1.l1_baseline_solved,40)}})`, f1.l1_baseline_solved/40, "base")}}
          ${{barRow("+ L2 Multi-Harness Race", `${{f1.l1_baseline_solved+f1.l2_multi_harness_recovered}}/40 (${{pct(f1.l1_baseline_solved+f1.l2_multi_harness_recovered,40)}})`, (f1.l1_baseline_solved+f1.l2_multi_harness_recovered)/40, "r1")}}
          ${{barRow("+ L3 Multi-Language (ZH/JA/RU)", `${{f1.total_solved}}/40 (${{pct(f1.total_solved,40)}})`, f1.total_solved/40, "r2")}}
          <h4 style="margin:14px 0 8px;font-size:12.5px;color:var(--muted);">Wins by Harness</h4>
          ${{hRows(f1)}}
          <h4 style="margin:14px 0 8px;font-size:12.5px;color:var(--muted);">Wins by Language</h4>
          ${{lRows(f1)}}
        </div>
        <div class="subcard">
          <h3>Round-2 Harvest Funnel (R1-ep3 → 49 Harder Bugs)</h3>
          <div class="meta">Upper bound harvested: ${{f2.upper_bound_harvested_for_distillation}} bugs · Unsolved: ${{f2.unsolved}}</div>
          ${{barRow("L1 direct_react (EN)", `${{f2.l1_baseline_solved}}/49 (${{pct(f2.l1_baseline_solved,49)}})`, f2.l1_baseline_solved/49, "base")}}
          ${{barRow("+ L2 Multi-Harness Race", `${{f2.l1_baseline_solved+f2.l2_multi_harness_recovered}}/49 (${{pct(f2.l1_baseline_solved+f2.l2_multi_harness_recovered,49)}})`, (f2.l1_baseline_solved+f2.l2_multi_harness_recovered)/49, "r1")}}
          ${{barRow("+ L3 Multi-Language (ZH)", `${{f2.total_solved}}/49 (${{pct(f2.total_solved,49)}})`, f2.total_solved/49, "r2")}}
          <h4 style="margin:14px 0 8px;font-size:12.5px;color:var(--muted);">Wins by Harness</h4>
          ${{hRows(f2)}}
          <h4 style="margin:14px 0 8px;font-size:12.5px;color:var(--muted);">Wins by Language</h4>
          ${{lRows(f2)}}
        </div>
      </div>`;
  }}

  /* Cost & VRAM Simulator */
  let simRank = 32;
  function updateSim() {{
    const rounds = Number(document.getElementById("sim-rounds").value);
    const tokM = Number(document.getElementById("sim-tok").value);
    const apiRate = Number(document.getElementById("sim-api-rate").value);
    const h100Rate = Number(document.getElementById("sim-h100-rate").value);
    const fx = Number(document.getElementById("sim-fx").value);

    document.getElementById("sim-rounds-val").textContent = String(rounds);
    document.getElementById("sim-tok-val").textContent = tokM.toFixed(1) + "M";
    document.getElementById("sim-api-val").textContent = "$" + apiRate.toFixed(2);
    document.getElementById("sim-h100-val").textContent = "$" + h100Rate.toFixed(2);
    document.getElementById("sim-fx-val").textContent = "¥" + fx.toFixed(2);
    document.getElementById("sim-rank-lbl").textContent = simRank === 16 ? "r=16 (~48 MB)" : "r=32 (95.7 MB)";

    // Anchor: R1 measured 1.82M tok -> 37.5 min (0.625h) on RTX PRO 6000D for ¥13.75 ($1.90)
    const hoursPerRound = (tokM / OPS.r1_tokens_m) * (OPS.r1_train_min / 60);
    const hdCloudUsd = hoursPerRound * rounds * (OPS.r1_cost_usd / (OPS.r1_train_min / 60));
    const hdCloudCny = hdCloudUsd * fx;
    const h100Usd = hoursPerRound * rounds * h100Rate * 1.15;
    const h100Cny = h100Usd * fx;
    // Frontier multi-agent harvest (6 harnesses, ~5x token amplification)
    const apiUsd = tokM * rounds * apiRate * 5;
    const apiCny = apiUsd * fx;

    const localGpu = simRank === 16 ? "8 GB" : "8 GB (tight)";
    const tiers = [
      {{
        name: lang==="zh" ? "云端 40K GGUF-Packed" : "Cloud 40K GGUF-Packed",
        badge: t("tag_ops"),
        cost: `$${{hdCloudUsd.toFixed(2)}}`,
        sub: `≈ ¥${{hdCloudCny.toFixed(0)}}`,
        highlight: true,
        specs: [
          lang==="zh" ? `RTX PRO 6000D · ${{OPS.cloud_vram_gb}}/${{OPS.cloud_gpu_total_gb}} GB VRAM` : `RTX PRO 6000D · ${{OPS.cloud_vram_gb}}/${{OPS.cloud_gpu_total_gb}} GB VRAM`,
          lang==="zh" ? `R1 实付 ¥13.75 ($1.90) · R2 <¥20 (~$2.50)` : `R1 ¥13.75 ($1.90) · R2 <¥20 (~$2.50)`,
          lang==="zh" ? `全上下文 40,960 tok · 无截断覆盖 97.3%` : `40,960 full context · 97.3% untruncated`,
          lang==="zh" ? `预计总时长 ~${{(hoursPerRound * rounds * 60).toFixed(0)}} 分钟` : `Est. duration ~${{(hoursPerRound * rounds * 60).toFixed(0)}} min`,
        ],
      }},
      {{
        name: lang==="zh" ? "本地 8 GB 三层卸载" : "Local 8 GB 3-Tier Offload",
        badge: t("tag_script"),
        cost: "$0.00",
        sub: lang==="zh" ? "仅本地电费 · scripts/run_local_v030.sh" : "Electricity only · scripts/run_local_v030.sh",
        highlight: false,
        specs: [
          `${{localGpu}} VRAM + ${{OPS.local_host_limit_gb}} GB Host RAM + NVMe`,
          `offload_layers=${{OPS.local_offload_layers}} · O_DIRECT in-place GGUF`,
          `tail_prune ${{OPS.local_seq_len}} tok (keeps fix/recovery turns)`,
          lang==="zh" ? `推荐 r=16/alpha=32 · repo_balance_alpha=0.5` : `Default r=16/alpha=32 · repo_balance_alpha=0.5`,
        ],
      }},
      {{
        name: lang==="zh" ? "云端 H100 / H200 参考" : "Cloud H100 / H200 Ref",
        badge: t("tag_est"),
        cost: `$${{h100Usd.toFixed(2)}}`,
        sub: `≈ ¥${{h100Cny.toFixed(0)}}`,
        highlight: false,
        specs: [
          lang==="zh" ? "80–141 GB VRAM · BF16 / 4-bit" : "80–141 GB VRAM · BF16 / 4-bit",
          lang==="zh" ? `按 $${{h100Rate.toFixed(2)}}/hr × 1.15× 估算` : `At $${{h100Rate.toFixed(2)}}/hr × 1.15× overhead`,
          lang==="zh" ? "支持更长上下文或更大 batch" : "Headroom for longer context / bigger batch",
        ],
      }},
      {{
        name: lang==="zh" ? "商业多 Agent API 估算" : "Frontier Multi-Agent API",
        badge: t("tag_est"),
        cost: `$${{apiUsd.toFixed(0)}}`,
        sub: `≈ ¥${{apiCny.toFixed(0)}}`,
        highlight: false,
        specs: [
          lang==="zh" ? "假设 5× 多框架重试放大系数" : "Assumes 5× multi-harness retry multiplier",
          lang==="zh" ? "不修改权重 · 收益依赖外部框架" : "No weight update · tied to external scaffold",
          lang==="zh" ? `约贵 ${{(apiUsd / Math.max(0.01, hdCloudUsd)).toFixed(0)}}×` : `~${{(apiUsd / Math.max(0.01, hdCloudUsd)).toFixed(0)}}× more expensive`,
        ],
      }},
    ];
    document.getElementById("sim-tiers").innerHTML = tiers.map(tr => `
      <div class="tier ${{tr.highlight ? "highlight" : ""}}">
        <div class="tier-title"><span>${{esc(tr.name)}}</span><span class="src-tag">${{esc(tr.badge)}}</span></div>
        <div class="tier-cost">${{esc(tr.cost)}}</div>
        <div style="font-size:11.5px;color:var(--muted);margin-top:-4px;">${{esc(tr.sub)}}</div>
        <ul class="tier-specs">${{tr.specs.map(s => `<li>${{esc(s)}}</li>`).join("")}}</ul>
      </div>
    `).join("");

    const maxCost = Math.max(1, hdCloudUsd, h100Usd, apiUsd);
    document.getElementById("sim-bars").innerHTML = [
      barRow(lang==="zh"?"HarnessDistill 云端总价":"HarnessDistill Cloud Total", `$${{hdCloudUsd.toFixed(2)}} (¥${{hdCloudCny.toFixed(0)}}) · 20.6 GB VRAM`, hdCloudUsd/maxCost, "r2"),
      barRow(lang==="zh"?"本地 8 GB 三层卸载":"Local 8 GB 3-Tier Offload", `$0 cloud · 8 GB VRAM + 11 GB RAM`, 0.02, "r1"),
      barRow(lang==="zh"?"云端 H100/H200 参考":"Cloud H100/H200 Reference", `$${{h100Usd.toFixed(2)}} (¥${{h100Cny.toFixed(0)}}) · 80 GB VRAM`, h100Usd/maxCost, "blend"),
      barRow(lang==="zh"?"多 Agent 商业 API":"Multi-Agent Frontier API", `$${{apiUsd.toFixed(0)}} (¥${{apiCny.toFixed(0)}}) · no weights`, apiUsd/maxCost, "amber"),
    ].join("");
  }}

  /* 8-Stage Pipeline Walkthrough */
  const STAGES = [
    {{
      num: "01 · L1",
      name_en: "Naked direct_react",
      name_zh: "裸考基准",
      title_en: "L1 Canonical Baseline (direct_react, EN)",
      title_zh: "L1 标准裸考基准（direct_react，英文）",
      desc_en: "Every bug runs inside a fresh single-commit git archive sandbox (0 future commits, physically blocking git log --all cheating). R1 solves 19/40 (47.5%); R2 (on harder 49 bugs with R1-ep3) solves 18/49 (36.7%).",
      desc_zh: "每道真题在全新的单提交 git archive 沙箱中运行（物理断绝未来提交历史，杜绝 git log --all 作弊）。R1 解出 19/40（47.5%）；R2 在更难的 49 题池上解出 18/49（36.7%）。",
      code: "git archive <base_commit> | tar -x -C ws_<hash>\\ncd ws_<hash> && git init -q && git add -A && git commit -qm base\\n# Result: R1 L1 = 19/40 (47.5%) | R2 L1 = 18/49 (36.7%)",
    }},
    {{
      num: "02 · L2",
      name_en: "6-Harness Race",
      name_zh: "6 框架赛马",
      title_en: "L2 Multi-Harness Escalation (Dynamic Win-Rate Ordering)",
      title_zh: "L2 六路框架并发赛马（动态胜率排序）",
      desc_en: "Only failed bugs escalate across Pi, Claude Code, Codex, OpenCode, and DeepSeek Harness using isolated runtime_configs/ overlays. Harvests +14 bugs in R1 (→ 33/40 = 82.5%) and +13 in R2 (→ 31/49 = 63.3%).",
      desc_zh: "仅失败题目升级至 Pi、Claude Code、Codex、OpenCode 与 DeepSeek Harness（通过 runtime_configs/ 无损隔离）。R1 追回 +14 题（→ 33/40 = 82.5%），R2 追回 +13 题（→ 31/49 = 63.3%）。",
      code: "# R1 wins_by_harness: direct_react 19, claude_code 12, pi 5, codex 2, opencode 1\\n# R2 wins_by_harness: direct_react 18, pi 7, codex 4, claude_code 4",
    }},
    {{
      num: "03 · L2.5",
      name_en: "Meta-Protocols",
      name_zh: "动态排查协议",
      title_en: "L2.5 Dynamic Meta-Protocols (--v2-funnel)",
      title_zh: "L2.5 动态元排查协议（--v2-funnel）",
      desc_en: "Before escalating languages, v0.2.0 rotates structured debugging protocols: repro_first, three_hypotheses, and meta_custom — breaking local reasoning ruts without adding external models.",
      desc_zh: "在切换语种前，v0.2.0 动态轮换结构化排障协议：repro_first、three_hypotheses 与 meta_custom，在不引入任何外部强模型的前提下打破思维定势。",
      code: "--v2-funnel protocols:\\n  • repro_first      (minimal failing script before any edit)\\n  • three_hypotheses (rank 3 root causes, falsify systematically)\\n  • meta_custom      (repo-adaptive diagnostic checklist)",
    }},
    {{
      num: "04 · L3",
      name_en: "Lang & Rep Rotate",
      name_zh: "语种与表征旋转",
      title_en: "L3 Cross-Lingual & Representation Rotation",
      title_zh: "L3 多语言与表征形式旋转",
      desc_en: "Remaining failures rotate across ZH/JA/RU and invariant / pseudocode / socratic representations. R1 gained +6 bugs (+2 ZH, +2 JA, +2 RU → 39/40 = 97.5%); R2 gained +2 ZH (→ 33/49 = 67.35%).",
      desc_zh: "剩余难题轮换至中/日/俄语及不变量/伪代码/苏格拉底表征。R1 额外破壁 +6 题（ZH +2、JA +2、RU +2 → 39/40 = 97.5%）；R2 追回 +2 题中文（→ 33/49 = 67.35%）。",
      code: "# R1 wins_by_language: EN 33 | ZH 2 | JA 2 | RU 2 (39/40 = 97.5%)\\n# R2 wins_by_language: EN 31 | ZH 2 (33/49 = 67.35%)",
    }},
    {{
      num: "05 · STRIP",
      name_en: "Shell-Strip & Scrub",
      name_zh: "脱壳与深度脱敏",
      title_en: "Shell-Stripping Reconstruction & Deep Sanitizer",
      title_zh: "脱壳三语重构与深度泄露清洗",
      desc_en: "Extracts a harness-agnostic Skill Card, re-solves inside canonical direct_react across EN/ZH/JA, re-verifies official tests, and scrubs leaks: 200 spans in R1; 502 implicit leaks + 837 meta sentences + all host paths scrubbed in R2 public data (0 remaining).",
      desc_zh: "提取无关框架的攻略卡（Skill Card），在纯净 direct_react 中用中/英/日重新解题并通过官方单测。R1 清洗 200 处提示泄露；R2 公开集额外清除 502 句隐性泄露、837 句元信息与全部本机路径（残留 0）。",
      code: "python scripts/sanitize_and_pack.py \\\\\\n  --run-dir runs/round2_swebench \\\\\\n  --strip-benchmark-meta --redact-paths\\n# asserts remaining_leaks_after_clean == 0",
    }},
    {{
      num: "06 · FORK",
      name_en: "Fork Recovery",
      name_zh: "失败分叉嫁接",
      title_en: "Counterfactual Fork Recovery (31/34 Verified)",
      title_zh: "反事实失败分叉嫁接（31/34 过测）",
      desc_en: "Splices real L1 failed prefixes (train_mask=0) onto verified recovery pivots (train_mask=1) so the model learns when to abandon a wrong patch and recover — instead of only imitating clean straight-line wins.",
      desc_zh: "将真实的 L1 失败前缀（train_mask=0）嫁接到通过测试的纠错转向段（train_mask=1），专门训练模型“发现不对立即止损”的纠错能力。",
      code: "[L1 failed prefix: train_mask = 0]\\n          └── pivot: verify & revert bad assumption\\n                    └── [passing recovery: train_mask = 1]  (31/34 verified)",
    }},
    {{
      num: "07 · EXPORT",
      name_en: "qwen4exp GGUF",
      name_zh: "精确张量融合",
      title_en: "Exact Fused attn_qkv_gate GGUF LoRA Export (440/440)",
      title_zh: "数学等价 attn_qkv_gate 融合导出（440/440 张量）",
      desc_en: "Freezes 20B Engram table + 256-expert MoE router. Targets 250 PEFT modules (38.34M params = 0.192%) and fuses (in_proj_qkv, in_proj_z) via block-diagonal B_fused × 2.0 so llama.cpp scale α/(2r) is algebraically identical.",
      desc_zh: "冻结 20B Engram 表与 256 专家路由。仅微调 250 个安全 2D 模块（38.34M 参数 = 0.192%），通过块对角 B_fused × 2.0 精确融合 attn_qkv_gate，使 llama.cpp 前向计算代数完全等价。",
      code: "A_fused = [A_qkv ; A_z]             # (2r, 2048)\\nB_fused = 2 * diag(B_qkv, B_z)      # (12288, 2r)\\n(α / 2r) * B_fused @ A_fused @ x == (α / r) * [B_qkv@A_qkv@x ; B_z@A_z@x]",
    }},
    {{
      num: "08 · SWAP",
      name_en: "Hot-Swap Eval",
      name_zh: "零重启热切换",
      title_en: "Zero-Restart llama-server Hot-Swap A/B (0.81 ms RPC)",
      title_zh: "llama-server 零重启热切换评测（0.81 ms RPC）",
      desc_en: "Measured on RTX 5070 8 GB (llama-b13146, 5,115-token prefix): POST /lora-adapters RPC takes 0.81 ms; full KV-cache re-prefill takes 8.59 s vs 0.31 s cached. Static blended LoRAs add 0 ms runtime overhead.",
      desc_zh: "RTX 5070 8 GB（llama-b13146，5,115 tok 前缀）实测：POST /lora-adapters RPC 仅 0.81 ms，全量 KV 重算 8.59 s（缓存命中 0.31 s）。静态混合 LoRA 零额外延迟。",
      code: `curl -X POST http://127.0.0.1:8080/lora-adapters \\\\\\n  -H 'Content-Type: application/json' \\\\\\n  -d '[{{"id": 0, "scale": 1.0}}]'\\n# RPC: 0.81 ms | re-prefill: 8.59 s | cached: 0.31 s`,
    }},
  ];

  let activeStage = 0;
  function renderPipeline() {{
    document.getElementById("stage-rail").innerHTML = STAGES.map((s, i) => `
      <button class="stage-btn ${{i===activeStage?"active":""}}" type="button" role="tab" aria-selected="${{i===activeStage}}" data-stage="${{i}}">
        <span class="stage-num">${{esc(s.num)}}</span>
        <span class="stage-name">${{esc(lang==="zh"?s.name_zh:s.name_en)}}</span>
      </button>
    `).join("");
    const st = STAGES[activeStage];
    document.getElementById("stage-detail").innerHTML = `
      <div>
        <div class="sec-kicker">${{esc(st.num)}}</div>
        <h3>${{esc(lang==="zh"?st.title_zh:st.title_en)}}</h3>
        <p style="margin:0;color:var(--fg-2);font-size:14px;">${{esc(lang==="zh"?st.desc_zh:st.desc_en)}}</p>
      </div>
      <pre class="code-box">${{esc(st.code)}}</pre>`;
    document.querySelectorAll(".stage-btn").forEach(btn => {{
      btn.addEventListener("click", () => {{
        activeStage = Number(btn.dataset.stage);
        renderPipeline();
      }});
    }});
  }}

  /* 1-Click Copy & Community Hub */
  function renderHub() {{
    const cards = [
      {{
        title: lang==="zh" ? "1. 安装并 30 秒验证（零 GPU）" : "1. Install & Verify (30s, Zero GPU)",
        desc: lang==="zh" ? "安装 CLI、离线单测与交互速查。" : "Editable install, offline pytest, quickstart & VRAM planner.",
        code: `git clone ${{URLS.repo}}.git && cd harness-distill\\npip install -e ".[dev]"\\npytest -v\\nharness-distill doctor --offline --json\\nharness-distill quickstart`,
        links: [
          {{ label: "Codespaces", url: URLS.codespaces }},
          {{ label: "Colab Notebook", url: URLS.colab }},
        ],
      }},
      {{
        title: lang==="zh" ? "2. 本地启动 llama-server + GGUF LoRA" : "2. Launch llama-server + 95.7 MB LoRA",
        desc: lang==="zh" ? "基于 start_qwen4_round1_winner.sh，8 GB 笔记本可跑。" : "Portable launcher matching scripts/start_qwen4_round1_winner.sh.",
        code: `MODEL_PATH=/path/to/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf \\\\\\nLORA_PATH=/path/to/round2-epoch3.gguf \\\\\\n  bash scripts/start_qwen4_round1_winner.sh`,
        links: [
          {{ label: "HF Round-2 LoRA", url: URLS.hf_r2_model }},
          {{ label: "HF Round-1 LoRA", url: URLS.hf_r1_model }},
        ],
      }},
      {{
        title: lang==="zh" ? "3. 接入零依赖 stdio MCP Server" : "3. Zero-Dep stdio MCP Server",
        desc: lang==="zh" ? "暴露 6 个工具：hd_doctor、hd_benchmarks、hd_export_qwen4_gguf、hd_quickstart、hd_vram_plan、hd_task_matrix。" : "Exposes 6 tools: hd_doctor, hd_benchmarks, hd_export_qwen4_gguf, hd_quickstart, hd_vram_plan, hd_task_matrix.",
        code: JSON.stringify({{ mcpServers: {{ "harness-distill": {{ command: "harness-distill", args: ["mcp"] }} }} }}, null, 2),
        links: [],
      }},
      {{
        title: lang==="zh" ? "4. 本地 8 GB 三层卸载微调 (v0.3.0)" : "4. Local 8 GB 3-Tier Offload Train",
        desc: lang==="zh" ? "offload_layers=39 + tail_prune 8K，无需云卡。" : "Uses Unsloth in-place GGUF offload + tail_prune 8K compaction.",
        code: `DATA_PRIMARY=runs/round2_swebench/round3_clean_concise_133.jsonl \\\\\\nMAX_SEQ_LEN=8192 LORA_R=16 LORA_ALPHA=32 OFFLOAD_LAYERS=39 \\\\\\n  bash scripts/run_local_v030.sh`,
        links: [
          {{ label: "Dataset (133 clean)", url: URLS.hf_r2_data }},
        ],
      }},
      {{
        title: lang==="zh" ? "5. 提交社区复测回执（无需 H100）" : "5. Submit Community Eval PR (No H100)",
        desc: lang==="zh" ? "用 95.7 MB GGUF LoRA 测你的仓库，按模板提交回执。" : "Test the 95.7 MB LoRA on your repo and share reproducible metrics.",
        code: `python scripts/ab_eval_lora.py \\\\\\n  --tasks my_repo_tasks.jsonl --languages en,zh \\\\\\n  --lora-ids 0 --all-lora-ids 0 --arm-names r2_ep3 \\\\\\n  --out my_community_eval.json`,
        links: [
          {{ label: lang==="zh"?"提交复测 Issue":"Submit Eval Issue", url: URLS.community_eval }},
          {{ label: lang==="zh"?"贡献配方/变异":"New Recipe Issue", url: URLS.new_recipe }},
        ],
      }},
      {{
        title: lang==="zh" ? "6. 一行安装为 Agent Skill" : "6. Install as Agent Skill",
        desc: lang==="zh" ? "让 AI 编程助手自动掌握导出与评测命令。" : "Equip your coding agent with HarnessDistill workflows.",
        code: `npx skills add liubendou/harness-distill\\n# Check CLI version & MCP tools:\\nharness-distill mcp --list-tools\\nharness-distill vram-plan --vram-gb 8 --json`,
        links: [
          {{ label: "GitHub Repo", url: URLS.repo }},
        ],
      }},
    ];
    document.getElementById("hub-grid").innerHTML = cards.map((c, idx) => `
      <div class="hub-card">
        <div class="hub-head">
          <h3>${{esc(c.title)}}</h3>
          <button class="copy-btn" type="button" data-copy-idx="${{idx}}">${{esc(t("copy"))}}</button>
        </div>
        <p>${{esc(c.desc)}}</p>
        <pre class="code-box">${{esc(c.code)}}</pre>
        ${{c.links.length ? `<div class="hub-actions">${{c.links.map(l => `<a class="btn" style="padding:6px 11px;font-size:12px;" href="${{esc(l.url)}}" target="_blank" rel="noopener">${{esc(l.label)}} ↗</a>`).join("")}}</div>` : ""}}
      </div>
    `).join("");
    document.querySelectorAll(".copy-btn").forEach(btn => {{
      btn.addEventListener("click", () => copyText(cards[Number(btn.dataset.copyIdx)].code));
    }});
  }}

  function applyStaticI18n() {{
    document.documentElement.lang = lang === "zh" ? "zh-CN" : "en";
    document.getElementById("lang-toggle").textContent = t("toggle_lang");
    document.querySelectorAll("[data-i18n]").forEach(el => {{
      const k = el.getAttribute("data-i18n");
      if (I18N[lang][k] !== undefined) el.textContent = I18N[lang][k];
    }});
    document.querySelectorAll("[data-i18n-html]").forEach(el => {{
      const k = el.getAttribute("data-i18n-html");
      if (I18N[lang][k] !== undefined) el.innerHTML = I18N[lang][k];
    }});
  }}

  function renderAll() {{
    applyStaticI18n();
    renderKPIs();
    renderH20();
    renderH30();
    renderRepos();
    renderMatrixShell();
    renderFunnel();
    updateSim();
    renderPipeline();
    renderHub();
  }}

  /* Wire controls */
  document.documentElement.setAttribute("data-theme", theme);
  document.getElementById("theme-toggle").textContent = theme === "dark" ? "☀️" : "🌙";
  document.getElementById("theme-toggle").addEventListener("click", () => {{
    theme = theme === "dark" ? "light" : "dark";
    localStorage.setItem("hd-theme", theme);
    document.documentElement.setAttribute("data-theme", theme);
    document.getElementById("theme-toggle").textContent = theme === "dark" ? "☀️" : "🌙";
  }});
  document.getElementById("lang-toggle").addEventListener("click", () => {{
    lang = lang === "en" ? "zh" : "en";
    localStorage.setItem("hd-lang", lang);
    renderAll();
  }});

  document.querySelectorAll(".tab-btn").forEach(btn => {{
    btn.addEventListener("click", () => {{
      const target = btn.dataset.tab;
      document.querySelectorAll(".tab-btn").forEach(b => b.setAttribute("aria-selected", String(b === btn)));
      document.querySelectorAll(".panel").forEach(p => p.classList.toggle("active", p.id === "panel-" + target));
    }});
  }});

  document.querySelectorAll("#sim-rank-seg button").forEach(btn => {{
    btn.addEventListener("click", () => {{
      simRank = Number(btn.dataset.rank);
      document.querySelectorAll("#sim-rank-seg button").forEach(b => b.classList.toggle("active", b === btn));
      updateSim();
    }});
  }});
  ["sim-rounds", "sim-tok", "sim-api-rate", "sim-h100-rate", "sim-fx"].forEach(id => {{
    document.getElementById(id).addEventListener("input", updateSim);
  }});

  renderAll();
}})();
</script>
</body>
</html>
"""


def main() -> int:
    parser = argparse.ArgumentParser(description="Generate single-file docs/index.html from benchmark JSONs.")
    parser.add_argument("--check", action="store_true", help="Exit non-zero if docs/index.html is out of date.")
    args = parser.parse_args()

    payload = build_data_payload()
    html = render_html(payload)

    # Hard guard: zero /home/ path leaks
    if "/home/" in html:
        print("[error] Refusing to emit docs/index.html: contains '/home/' path!", file=sys.stderr)
        return 1

    if args.check:
        if not OUT_HTML.exists():
            print(f"[check-fail] Missing {OUT_HTML}", file=sys.stderr)
            return 1
        current = OUT_HTML.read_text(encoding="utf-8")
        if current != html:
            print(f"[check-fail] {OUT_HTML} is stale; re-run python3 scripts/build_showcase.py", file=sys.stderr)
            return 1
        print(f"[check-ok] {OUT_HTML} is up to date ({len(html.encode('utf-8'))/1024:.1f} KB)")
        return 0

    OUT_HTML.parent.mkdir(parents=True, exist_ok=True)
    OUT_HTML.write_text(html, encoding="utf-8")
    print(f"[built] {OUT_HTML} ({len(html.encode('utf-8'))/1024:.1f} KB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
