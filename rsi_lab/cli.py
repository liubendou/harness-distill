#!/usr/bin/env python3
"""Unified non-interactive CLI for HarnessDistill (supports --json and --yes)."""
from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
import urllib.error
from pathlib import Path
from typing import Any

from . import __version__
from .config import AppConfig
from .llm_client import OpenAIClient

PAGES_URL = "https://liubendou.github.io/harness-distill/"
REPO_URL = "https://github.com/liubendou/harness-distill"
CODESPACES_URL = "https://codespaces.new/liubendou/harness-distill"
COLAB_URL = "https://colab.research.google.com/github/liubendou/harness-distill/blob/main/notebooks/harness_distill_quickstart.ipynb"


def _repo_root() -> Path:
    return Path(__file__).resolve().parent.parent


def _load_benchmark_metrics() -> dict[str, Any]:
    """Load verified benchmark metrics directly from benchmarks/reproduce_report.py."""
    root = _repo_root()
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))
    from benchmarks.reproduce_report import load_all_metrics

    return load_all_metrics()


def build_doctor_payload(config_path: str | None = None, offline: bool = False) -> dict[str, Any]:
    """Build machine-readable health status for local endpoint and agent harnesses."""
    cfg = AppConfig.load(config_path)
    harnesses_status: dict[str, dict[str, Any]] = {}
    for name, hcfg in cfg.harnesses.items():
        if hcfg.get("kind") == "builtin":
            harnesses_status[name] = {
                "enabled": hcfg.get("enabled", True),
                "available": True,
                "kind": "builtin",
            }
        else:
            b = str(hcfg.get("binary", ""))
            avail = bool(b and (Path(b).exists() or shutil.which(b)))
            harnesses_status[name] = {
                "enabled": hcfg.get("enabled", True),
                "available": avail,
                "binary": b,
            }

    if offline:
        llm_ok: bool | None = None
        llm_detail = "skipped (--offline)"
    else:
        try:
            client = OpenAIClient(cfg.llm)
            models = client.health_check()
            llm_ok = True
            llm_detail = f"{len(models.get('data', []))} model(s) ready at {cfg.llm.base_url}"
        except (urllib.error.URLError, TimeoutError, OSError, ValueError) as exc:
            llm_ok = False
            llm_detail = str(exc)

    return {
        "project": "harness-distill",
        "version": __version__,
        "config_root": str(cfg.root_dir),
        "offline_mode": offline,
        "llm_endpoint": cfg.llm.base_url,
        "llm_model": cfg.llm.model,
        "llm_healthy": llm_ok,
        "llm_detail": llm_detail,
        "harnesses": harnesses_status,
    }


def build_vram_plan_payload(vram_gb: float = 8.0) -> dict[str, Any]:
    """Return deterministic VRAM & cost recommendations for Qwen4-35B-A3B GGUF-packed LoRA."""
    if vram_gb <= 0:
        raise ValueError("vram_gb must be positive")

    tiers = [
        {
            "tier": "local_8gb_3tier_offload",
            "min_vram_gb": 8,
            "recommended": vram_gb < 20,
            "hardware_example": "RTX 5070 Laptop (8 GB VRAM + 22 GiB RAM + NVMe)",
            "training_script": "scripts/run_local_v030.sh",
            "mode": "Unsloth gguf_packed=True + 3-tier offload (GPU/RAM/O_DIRECT NVMe)",
            "max_seq_len": 8192,
            "window_mode": "tail_prune",
            "offload_layers": 39,
            "host_limit": "11GB",
            "lora_r": 16,
            "lora_alpha": 32,
            "estimated_cost": "$0 (100% local offline)",
            "verified_basis": "script defaults in scripts/run_local_v030.sh",
        },
        {
            "tier": "workstation_24gb_hybrid",
            "min_vram_gb": 24,
            "recommended": 20 <= vram_gb < 48,
            "hardware_example": "RTX 3090 / 4090 (24 GB VRAM)",
            "training_script": "scripts/run_cloud_round2_gguf.py",
            "mode": "Unsloth gguf_packed=True + partial offload_layers=auto + tail_prune",
            "max_seq_len": 16384,
            "window_mode": "tail_prune",
            "offload_layers": "auto",
            "host_limit": "auto",
            "lora_r": 32,
            "lora_alpha": 64,
            "estimated_cost": "$0 local / ~$0.40-$0.80/hr cloud",
            "verified_basis": "interpolated estimate from 8 GB & 84 GB measured points",
        },
        {
            "tier": "cloud_80gb_full_40k",
            "min_vram_gb": 48,
            "recommended": vram_gb >= 48,
            "hardware_example": "1x RTX PRO 6000D (84 GB) / H100 / H200 / H20",
            "training_script": "scripts/run_cloud_round2_gguf.py",
            "mode": "Unsloth gguf_packed=True full 40K context (20.6/84 GB peak measured in R1)",
            "max_seq_len": 40960,
            "window_mode": "none",
            "offload_layers": 0,
            "host_limit": "n/a",
            "lora_r": 32,
            "lora_alpha": 64,
            "estimated_cost": "R1 measured: ¥13.75 (~$1.90) | R2 measured: <¥20 (~$2.50)",
            "verified_basis": "measured single-GPU runs documented in README.md",
        },
    ]
    selected = next(t for t in tiers if t["recommended"])
    return {
        "project": "harness-distill",
        "version": __version__,
        "input_vram_gb": vram_gb,
        "recommended_tier": selected["tier"],
        "adapter_artifact": {
            "base_model": "Qwen4-35B-A3B (UD-IQ4_XS, qwen4exp)",
            "gguf_lora_size_mb": 95.7,
            "tensors_exported": 440,
            "trainable_params_m": 38.34,
            "trainable_pct": 0.192,
            "fusion": "exact block-diagonal attn_qkv_gate",
        },
        "inference_hot_swap": {
            "server": "llama-server (llama-b13146)",
            "rpc_ms": 0.81,
            "kv_reprefill_sec": 8.59,
            "kv_cached_sec": 0.31,
            "static_blend_overhead_ms": 0,
        },
        "tiers": tiers,
    }


def build_task_matrix_payload(
    repo: str | None = None,
    lang: str | None = None,
    arm: str | None = None,
    only_diff: bool = False,
) -> dict[str, Any]:
    """Read per-task outcomes from round2_holdout_ab_30bug.json with optional filters."""
    path = _repo_root() / "benchmarks" / "results" / "round2_holdout_ab_30bug.json"
    if not path.exists():
        raise FileNotFoundError(f"Benchmark artifact not found: {path}")
    data = json.loads(path.read_text(encoding="utf-8"))
    details: dict[str, list[dict[str, Any]]] = data.get("details", {})
    arms = list(details.keys())
    if arm:
        if arm not in details:
            raise ValueError(f"Unknown arm '{arm}'. Available: {', '.join(arms)}")
        selected_arms = [arm]
    else:
        selected_arms = arms

    if lang and lang not in {"en", "zh"}:
        raise ValueError(f"Unknown lang '{lang}'. Available: en, zh")

    rows_by_key: dict[tuple[str, str], dict[str, Any]] = {}
    for arm_name in selected_arms:
        for rec in details[arm_name]:
            r_repo = str(rec.get("repo", ""))
            r_lang = str(rec.get("lang", ""))
            if repo and repo.lower() not in r_repo.lower():
                continue
            if lang and r_lang != lang:
                continue
            key = (str(rec["task_id"]), r_lang)
            entry = rows_by_key.setdefault(
                key,
                {"task_id": key[0], "repo": r_repo, "lang": r_lang, "arms": {}},
            )
            entry["arms"][arm_name] = {
                "passed": bool(rec.get("passed")),
                "turns": rec.get("turns"),
                "duration_sec": rec.get("duration_sec"),
                "error": rec.get("error", ""),
                "seeded_from_round1": bool(rec.get("seeded_from_round1", False)),
            }

    tasks = []
    for key in sorted(rows_by_key):
        entry = rows_by_key[key]
        if only_diff:
            vals = {v["passed"] for v in entry["arms"].values()}
            if len(vals) <= 1:
                continue
        tasks.append(entry)

    return {
        "source": "benchmarks/results/round2_holdout_ab_30bug.json",
        "note": data.get("note", ""),
        "available_arms": arms,
        "filters": {"repo": repo, "lang": lang, "arm": arm, "only_diff": only_diff},
        "total_rows": len(tasks),
        "tasks": tasks,
    }


def build_quickstart_payload() -> dict[str, Any]:
    """Build 10-second offline onboarding payload backed by live benchmark JSONs."""
    metrics = _load_benchmark_metrics()
    h20_r1 = metrics.get("holdout_combined", {})
    h20_r2 = metrics.get("round2_vs_base_combined", {})
    h20_r2_zh = metrics.get("round2_vs_base_zh", {})
    h30_r1 = metrics.get("holdout30_r1_vs_base", {})
    h30_r2 = metrics.get("holdout30_r2_vs_base", {})
    h30_r1_zh = metrics.get("holdout30_r1_vs_base_zh", {})
    h20_blend = metrics.get("holdout20_blend_vs_base", {})
    return {
        "project": "harness-distill",
        "version": __version__,
        "links": {
            "explorer": PAGES_URL,
            "repository": REPO_URL,
            "codespaces": CODESPACES_URL,
            "colab": COLAB_URL,
            "hf_round2_lora": "https://huggingface.co/liubendou/Qwen4-35B-A3B-HarnessDistill-Round2",
            "hf_round2_dataset": "https://huggingface.co/datasets/liubendou/harness-distill-round2-swebench",
        },
        "verified_highlights": {
            "holdout20_base_to_r1_to_r2": {
                "base": f"{h20_r1.get('base_total_pass')}/{h20_r1.get('paired_trials')} ({100 * h20_r1.get('base_pass_rate', 0):.1f}%)",
                "r1_ep3": f"{h20_r1.get('lora_total_pass')}/{h20_r1.get('paired_trials')} ({100 * h20_r1.get('lora_pass_rate', 0):.1f}%, 1s p={h20_r1.get('mcnemar_one_sided_p')})",
                "r2_ep3": f"{h20_r2.get('lora_total_pass')}/{h20_r2.get('paired_trials')} ({100 * h20_r2.get('lora_pass_rate', 0):.1f}%, 1s p={h20_r2.get('mcnemar_one_sided_p')})",
                "blend_50_50": f"{h20_blend.get('lora_total_pass')}/{h20_blend.get('paired_trials')} ({100 * h20_blend.get('lora_pass_rate', 0):.1f}%, 1s p={h20_blend.get('mcnemar_one_sided_p')})",
            },
            "holdout20_zh_r2_vs_base": {
                "base": f"{h20_r2_zh.get('base_total_pass')}/{h20_r2_zh.get('paired_trials')} ({100 * h20_r2_zh.get('base_pass_rate', 0):.1f}%)",
                "r2_ep3": f"{h20_r2_zh.get('lora_total_pass')}/{h20_r2_zh.get('paired_trials')} ({100 * h20_r2_zh.get('lora_pass_rate', 0):.1f}%)",
                "discordant": f"{h20_r2_zh.get('discordant_lora_wins')}W/{h20_r2_zh.get('discordant_base_wins')}L",
                "mcnemar_one_sided_p": h20_r2_zh.get("mcnemar_one_sided_p"),
            },
            "holdout30": {
                "base": f"{h30_r1.get('base_total_pass')}/{h30_r1.get('paired_trials')} ({100 * h30_r1.get('base_pass_rate', 0):.1f}%)",
                "r1_ep3": f"{h30_r1.get('lora_total_pass')}/{h30_r1.get('paired_trials')} ({100 * h30_r1.get('lora_pass_rate', 0):.1f}%, 1s p={h30_r1.get('mcnemar_one_sided_p')})",
                "r2_ep3": f"{h30_r2.get('lora_total_pass')}/{h30_r2.get('paired_trials')} ({100 * h30_r2.get('lora_pass_rate', 0):.1f}%, 1s p={h30_r2.get('mcnemar_one_sided_p')})",
                "r1_zh_vs_base": f"{h30_r1_zh.get('base_total_pass')}/{h30_r1_zh.get('paired_trials')} -> {h30_r1_zh.get('lora_total_pass')}/{h30_r1_zh.get('paired_trials')} ({h30_r1_zh.get('discordant_lora_wins')}W/{h30_r1_zh.get('discordant_base_wins')}L, 1s p={h30_r1_zh.get('mcnemar_one_sided_p')})",
                "union_oracle_r1_r2": f"{metrics.get('holdout30_union_r1_r2_pass')}/60",
            },
            "cost_and_artifact": {
                "gguf_lora_mb": 95.7,
                "round1_cloud_cost": "¥13.75 (~$1.90)",
                "round2_cloud_cost": "<¥20 (~$2.50)",
                "local_8gb_script": "scripts/run_local_v030.sh",
            },
        },
        "llama_server_launch": (
            "MODEL_PATH=/path/to/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf "
            "LORA_PATH=/path/to/round2-epoch3.gguf "
            "bash scripts/start_qwen4_ab_fast.sh"
        ),
        "mcp_config": {
            "mcpServers": {
                "harness-distill": {
                    "command": "harness-distill",
                    "args": ["mcp"],
                }
            }
        },
        "next_steps": [
            "harness-distill doctor --offline --json",
            "harness-distill benchmarks",
            "harness-distill vram-plan --vram-gb 8",
            "harness-distill mcp --list-tools",
            "pytest -v",
        ],
    }


def _cmd_doctor(args: argparse.Namespace) -> int:
    payload = build_doctor_payload(config_path=args.config, offline=args.offline)
    if args.json:
        print(json.dumps(payload, ensure_ascii=False, indent=2))
    else:
        mode = "offline" if payload["offline_mode"] else "live"
        print(
            f"HarnessDistill v{payload['version']} Doctor ({mode}) | "
            f"endpoint={payload['llm_endpoint']} | healthy={payload['llm_healthy']} ({payload['llm_detail']})"
        )
        for name, st in payload["harnesses"].items():
            mark = "OK" if st["available"] else "MISSING"
            print(f"  - {name:14s}: {mark:7s} ({st.get('binary', st.get('kind'))})")
    return 0


def _cmd_quickstart(args: argparse.Namespace) -> int:
    payload = build_quickstart_payload()
    if args.json:
        print(json.dumps(payload, ensure_ascii=False, indent=2))
        return 0
    vh = payload["verified_highlights"]
    h20 = vh["holdout20_base_to_r1_to_r2"]
    zh = vh["holdout20_zh_r2_vs_base"]
    h30 = vh["holdout30"]
    print(f"=== HarnessDistill v{payload['version']} Quickstart (Offline, Zero GPU) ===")
    print(f"Interactive Explorer : {payload['links']['explorer']}")
    print(f"Codespaces           : {payload['links']['codespaces']}")
    print(f"Google Colab         : {payload['links']['colab']}")
    print("\n[Verified Benchmarks]")
    print(f"  Holdout-20 (en+zh) : Base {h20['base']} -> R1 {h20['r1_ep3']} -> R2 {h20['r2_ep3']}")
    print(f"  Holdout-20 (zh)    : Base {zh['base']} -> R2 {zh['r2_ep3']} ({zh['discordant']}, 1s p={zh['mcnemar_one_sided_p']})")
    print(f"  Holdout-20 blend   : {h20['blend_50_50']} (H20 only, not run on Django-10)")
    print(f"  Holdout-30 (en+zh) : Base {h30['base']} | R1 {h30['r1_ep3']} | R2 {h30['r2_ep3']} | Union {h30['union_oracle_r1_r2']}")
    print(f"  Holdout-30 R1 (zh) : {h30['r1_zh_vs_base']}")
    print("\n[Artifact & Cost]")
    ca = vh["cost_and_artifact"]
    print(f"  GGUF LoRA: {ca['gguf_lora_mb']} MB | R1: {ca['round1_cloud_cost']} | R2: {ca['round2_cloud_cost']}")
    print(f"  Local 8 GB 3-tier offload: {ca['local_8gb_script']}")
    print("\n[Launch LoRA with llama-server]")
    print(f"  {payload['llama_server_launch']}")
    print("\n[MCP Config]")
    print(json.dumps(payload["mcp_config"], indent=2))
    print("\n[Next Commands]")
    for step in payload["next_steps"]:
        print(f"  $ {step}")
    return 0


def _cmd_vram_plan(args: argparse.Namespace) -> int:
    try:
        payload = build_vram_plan_payload(vram_gb=args.vram_gb)
    except ValueError as exc:
        if args.json:
            print(json.dumps({"error": str(exc)}, ensure_ascii=False))
        else:
            print(f"[error] {exc}", file=sys.stderr)
        return 2
    if args.json:
        print(json.dumps(payload, ensure_ascii=False, indent=2))
        return 0
    art = payload["adapter_artifact"]
    print(f"=== HarnessDistill VRAM & Cost Plan (input={payload['input_vram_gb']} GB) ===")
    print(f"Recommended tier: {payload['recommended_tier']}")
    print(
        f"Artifact: {art['base_model']} | {art['gguf_lora_size_mb']} MB GGUF LoRA | "
        f"{art['tensors_exported']} tensors | {art['trainable_params_m']}M params ({art['trainable_pct']}%)"
    )
    for t in payload["tiers"]:
        mark = "*" if t["recommended"] else " "
        print(
            f" {mark} [{t['tier']}] min={t['min_vram_gb']}GB | seq={t['max_seq_len']} ({t['window_mode']}) | "
            f"offload={t['offload_layers']} | r={t['lora_r']}/{t['lora_alpha']} | {t['estimated_cost']}"
        )
        print(f"     script: {t['training_script']} | {t['hardware_example']}")
    return 0


def _cmd_export_gguf(args: argparse.Namespace) -> int:
    script = _repo_root() / "scripts" / "run_cloud_round1_gguf.py"
    cmd = [
        sys.executable,
        str(script),
        "--export-only-dir",
        args.adapter_dir,
        "--output-dir",
        args.output_dir,
    ]
    res = subprocess.run(cmd, check=False, capture_output=args.json, text=True)
    if args.json:
        print(json.dumps({
            "returncode": res.returncode,
            "adapter_dir": args.adapter_dir,
            "output_dir": args.output_dir,
            "stdout": res.stdout.strip(),
            "stderr": res.stderr.strip(),
        }, ensure_ascii=False, indent=2))
    return res.returncode


def _cmd_benchmark_stats(args: argparse.Namespace) -> int:
    script = _repo_root() / "benchmarks" / "reproduce_report.py"
    cmd = [sys.executable, str(script)]
    if args.json:
        cmd.append("--json")
    return subprocess.call(cmd)


def _cmd_mcp(args: argparse.Namespace) -> int:
    from .mcp_server import TOOLS, serve_stdio

    if args.list_tools:
        print(json.dumps({"server": "harness-distill", "version": __version__, "tools": TOOLS}, ensure_ascii=False, indent=2))
        return 0
    return serve_stdio()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="harness-distill",
        description="Multi-harness x multi-language RSI distillation into llama.cpp GGUF LoRA weights.",
    )
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    parser.add_argument("--config", default=None, help="Optional path to config.json")
    parser.add_argument("--json", action="store_true", default=False, help="Emit machine-readable JSON output")
    parser.add_argument("-y", "--yes", action="store_true", help="Non-interactive mode (accept defaults)")
    sub = parser.add_subparsers(dest="command", required=True)

    p_doc = sub.add_parser("doctor", help="Check local LLM server health and installed agent harnesses")
    p_doc.add_argument("--offline", action="store_true", help="Skip live HTTP probe to local LLM endpoint")
    p_doc.add_argument("--json", action="store_true", default=argparse.SUPPRESS, help="Emit JSON output")
    p_doc.set_defaults(func=_cmd_doctor)

    p_qs = sub.add_parser("quickstart", help="10-second offline summary of benchmarks, hardware tiers, and next steps")
    p_qs.add_argument("--json", action="store_true", default=argparse.SUPPRESS, help="Emit JSON output")
    p_qs.set_defaults(func=_cmd_quickstart)

    p_vp = sub.add_parser("vram-plan", help="Deterministic VRAM and cost estimator (8 GB offload vs 24 GB vs 80 GB cloud)")
    p_vp.add_argument("--vram-gb", type=float, default=8.0, help="Available GPU VRAM in GB (default: 8)")
    p_vp.add_argument("--json", action="store_true", default=argparse.SUPPRESS, help="Emit JSON output")
    p_vp.set_defaults(func=_cmd_vram_plan)

    p_exp = sub.add_parser("export-gguf", help="Convert a Qwen4 PEFT LoRA adapter (with fused attn_qkv_gate) to llama.cpp GGUF")
    p_exp.add_argument("--adapter-dir", required=True, help="Path to PEFT adapter_model.safetensors directory")
    p_exp.add_argument("--output-dir", required=True, help="Output directory for .gguf adapter")
    p_exp.add_argument("--json", action="store_true", default=argparse.SUPPRESS, help="Emit JSON output")
    p_exp.set_defaults(func=_cmd_export_gguf)

    p_bench = sub.add_parser("benchmarks", help="Print reproducible Round-1/Round-2/Holdout-30 funnel and A/B statistics")
    p_bench.add_argument("--json", action="store_true", default=argparse.SUPPRESS, help="Emit JSON output")
    p_bench.set_defaults(func=_cmd_benchmark_stats)

    p_mcp = sub.add_parser("mcp", help="Run zero-dep stdio MCP server or inspect its tool catalog")
    p_mcp.add_argument("--list-tools", action="store_true", help="Print JSON catalog of exposed MCP tools and exit")
    p_mcp.set_defaults(func=_cmd_mcp)

    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
