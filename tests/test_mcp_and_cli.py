"""Offline unit & subprocess integration tests for HarnessDistill CLI, MCP server, and onboarding assets."""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from rsi_lab import __version__
from rsi_lab.mcp_server import TOOLS, _handle_request

EXPECTED_MCP_TOOLS = {
    "hd_doctor",
    "hd_benchmarks",
    "hd_export_qwen4_gguf",
    "hd_quickstart",
    "hd_vram_plan",
    "hd_task_matrix",
}


def _run_cli(*args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, "-m", "rsi_lab.cli", *args],
        check=False,
        capture_output=True,
        text=True,
        cwd=str(ROOT),
    )


def _send_framed(proc_in: bytes) -> list[dict]:
    res = subprocess.run(
        [sys.executable, "-m", "rsi_lab.mcp_server"],
        check=True,
        input=proc_in,
        capture_output=True,
        cwd=str(ROOT),
    )
    out = res.stdout
    msgs: list[dict] = []
    idx = 0
    while idx < len(out):
        if out[idx:].startswith(b"Content-Length:"):
            hdr_end = out.index(b"\r\n\r\n", idx)
            length = int(out[idx:hdr_end].split(b":", 1)[1].strip())
            body_start = hdr_end + 4
            msgs.append(json.loads(out[body_start : body_start + length].decode("utf-8")))
            idx = body_start + length
        else:
            nl = out.find(b"\n", idx)
            line = out[idx:] if nl == -1 else out[idx:nl]
            idx = len(out) if nl == -1 else nl + 1
            if line.strip():
                msgs.append(json.loads(line.decode("utf-8")))
    return msgs


def test_cli_json_works_before_and_after_subcommand():
    pre = _run_cli("--json", "benchmarks")
    post = _run_cli("benchmarks", "--json")
    assert pre.returncode == 0 and post.returncode == 0
    data_pre = json.loads(pre.stdout)
    data_post = json.loads(post.stdout)
    assert data_pre == data_post
    assert data_pre["holdout30_r1_vs_base"]["lora_total_pass"] == 30
    assert data_pre["holdout30_r2_vs_base"]["lora_total_pass"] == 28
    assert data_pre["holdout30_union_r1_r2_pass"] == 36
    assert data_pre["holdout20_blend_vs_base"]["lora_total_pass"] == 15


def test_cli_offline_onboarding_commands():
    ver = _run_cli("--version")
    assert ver.returncode == 0 and __version__ in ver.stdout

    doc = _run_cli("doctor", "--offline", "--json")
    assert doc.returncode == 0
    doc_data = json.loads(doc.stdout)
    assert doc_data["version"] == __version__
    assert doc_data["offline_mode"] is True
    assert doc_data["llm_healthy"] is None
    assert doc_data["llm_detail"] == "skipped (--offline)"
    assert doc_data["harnesses"]["direct_react"]["available"] is True

    qs = _run_cli("quickstart", "--json")
    assert qs.returncode == 0
    qs_data = json.loads(qs.stdout)
    assert qs_data["version"] == __version__
    assert "https://liubendou.github.io/harness-distill/" == qs_data["links"]["explorer"]
    assert qs_data["verified_highlights"]["holdout30"]["union_oracle_r1_r2"] == "36/60"
    assert qs_data["verified_highlights"]["cost_and_artifact"]["gguf_lora_mb"] == 95.7

    qs_text = _run_cli("quickstart")
    assert qs_text.returncode == 0 and "Holdout-30" in qs_text.stdout

    vp8 = _run_cli("vram-plan", "--vram-gb", "8", "--json")
    assert vp8.returncode == 0
    assert json.loads(vp8.stdout)["recommended_tier"] == "local_8gb_3tier_offload"

    vp24 = _run_cli("vram-plan", "--vram-gb", "24", "--json")
    assert json.loads(vp24.stdout)["recommended_tier"] == "workstation_24gb_hybrid"

    vp80 = _run_cli("vram-plan", "--vram-gb", "80", "--json")
    assert json.loads(vp80.stdout)["recommended_tier"] == "cloud_80gb_full_40k"

    vp_bad = _run_cli("vram-plan", "--vram-gb", "0", "--json")
    assert vp_bad.returncode == 2 and "error" in json.loads(vp_bad.stdout)

    cat = _run_cli("mcp", "--list-tools")
    assert cat.returncode == 0
    cat_data = json.loads(cat.stdout)
    assert cat_data["version"] == __version__
    assert {t["name"] for t in cat_data["tools"]} == EXPECTED_MCP_TOOLS


def test_mcp_protocol_and_all_offline_tools():
    assert {t["name"] for t in TOOLS} == EXPECTED_MCP_TOOLS

    init_resp = _handle_request({"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}})
    assert init_resp is not None
    assert init_resp["result"]["serverInfo"]["version"] == __version__

    assert _handle_request({"jsonrpc": "2.0", "method": "notifications/initialized"}) is None

    ping_resp = _handle_request({"jsonrpc": "2.0", "id": 2, "method": "ping"})
    assert ping_resp == {"jsonrpc": "2.0", "id": 2, "result": {}}

    tools_resp = _handle_request({"jsonrpc": "2.0", "id": 3, "method": "tools/list"})
    assert tools_resp is not None
    assert {t["name"] for t in tools_resp["result"]["tools"]} == EXPECTED_MCP_TOOLS

    # Tool calls
    r_doc = _handle_request({"jsonrpc": "2.0", "id": 4, "method": "tools/call", "params": {"name": "hd_doctor", "arguments": {"offline": True}}})
    assert json.loads(r_doc["result"]["content"][0]["text"])["offline_mode"] is True

    r_bm = _handle_request({"jsonrpc": "2.0", "id": 5, "method": "tools/call", "params": {"name": "hd_benchmarks", "arguments": {}}})
    bm_payload = json.loads(r_bm["result"]["content"][0]["text"])
    assert bm_payload["holdout30_union_r1_r2_pass"] == 36

    r_qs = _handle_request({"jsonrpc": "2.0", "id": 6, "method": "tools/call", "params": {"name": "hd_quickstart", "arguments": {}}})
    assert json.loads(r_qs["result"]["content"][0]["text"])["version"] == __version__

    r_vp = _handle_request({"jsonrpc": "2.0", "id": 7, "method": "tools/call", "params": {"name": "hd_vram_plan", "arguments": {"vram_gb": 8}}})
    assert json.loads(r_vp["result"]["content"][0]["text"])["recommended_tier"] == "local_8gb_3tier_offload"

    r_tm = _handle_request({
        "jsonrpc": "2.0",
        "id": 8,
        "method": "tools/call",
        "params": {"name": "hd_task_matrix", "arguments": {"repo": "django", "lang": "zh", "only_diff": True}},
    })
    tm_payload = json.loads(r_tm["result"]["content"][0]["text"])
    assert tm_payload["total_rows"] >= 1
    assert all(row["repo"] == "django/django" and row["lang"] == "zh" for row in tm_payload["tasks"])

    # Invalid params return -32602 (not -32700)
    r_bad_exp = _handle_request({"jsonrpc": "2.0", "id": 9, "method": "tools/call", "params": {"name": "hd_export_qwen4_gguf", "arguments": {"adapter_dir": "x"}}})
    assert r_bad_exp["error"]["code"] == -32602

    r_bad_arm = _handle_request({"jsonrpc": "2.0", "id": 10, "method": "tools/call", "params": {"name": "hd_task_matrix", "arguments": {"arm": "nope"}}})
    assert r_bad_arm["error"]["code"] == -32602

    r_bad_vram = _handle_request({"jsonrpc": "2.0", "id": 11, "method": "tools/call", "params": {"name": "hd_vram_plan", "arguments": {"vram_gb": -1}}})
    assert r_bad_vram["error"]["code"] == -32602

    r_bad_tool = _handle_request({"jsonrpc": "2.0", "id": 12, "method": "tools/call", "params": {"name": "hd_missing", "arguments": {}}})
    assert r_bad_tool["error"]["code"] == -32601


def test_mcp_stdio_newline_and_content_length_framing():
    # Newline-delimited JSON-RPC 2.0
    nl_payload = (
        json.dumps({"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}}) + "\n"
        + json.dumps({"jsonrpc": "2.0", "id": 2, "method": "ping"}) + "\n"
        + json.dumps({"jsonrpc": "2.0", "id": 3, "method": "tools/call", "params": {"name": "hd_vram_plan", "arguments": {"vram_gb": 80}}}) + "\n"
    ).encode("utf-8")
    nl_msgs = _send_framed(nl_payload)
    assert [m["id"] for m in nl_msgs] == [1, 2, 3]
    assert json.loads(nl_msgs[2]["result"]["content"][0]["text"])["recommended_tier"] == "cloud_80gb_full_40k"

    # Content-Length framed JSON-RPC 2.0
    req1 = json.dumps({"jsonrpc": "2.0", "id": 10, "method": "ping"}).encode("utf-8")
    req2 = json.dumps({"jsonrpc": "2.0", "id": 11, "method": "tools/list"}).encode("utf-8")
    framed_payload = (
        f"Content-Length: {len(req1)}\r\n\r\n".encode("ascii") + req1
        + f"Content-Length: {len(req2)}\r\n\r\n".encode("ascii") + req2
    )
    framed_msgs = _send_framed(framed_payload)
    assert [m["id"] for m in framed_msgs] == [10, 11]
    assert len(framed_msgs[1]["result"]["tools"]) == len(EXPECTED_MCP_TOOLS)


def test_reproduce_report_human_text_includes_all_slices():
    res = subprocess.run(
        [sys.executable, str(ROOT / "benchmarks" / "reproduce_report.py")],
        check=True,
        capture_output=True,
        text=True,
        cwd=str(ROOT),
    )
    for token in (
        "holdout_combined",
        "round2_holdout_20_vs_base",
        "django10_r1_vs_base",
        "django10_r2_vs_base",
        "holdout30_r1_vs_base_en",
        "holdout30_r1_vs_base_zh",
        "holdout30_r2_vs_base_en",
        "holdout30_r2_vs_base_zh",
        "holdout20_blend_vs_base",
        "36/60",
    ):
        assert token in res.stdout, f"Missing '{token}' in reproduce_report.py output"


def test_onboarding_assets_valid_json_and_version_sync():
    dc = json.loads((ROOT / ".devcontainer" / "devcontainer.json").read_text(encoding="utf-8"))
    assert "pytest" in dc["postCreateCommand"]
    assert "quickstart" in dc["postCreateCommand"]

    nb = json.loads((ROOT / "notebooks" / "harness_distill_quickstart.ipynb").read_text(encoding="utf-8"))
    assert nb["nbformat"] == 4
    code_cells = [c for c in nb["cells"] if c["cell_type"] == "code"]
    assert len(code_cells) == 5

    pyproject_text = (ROOT / "pyproject.toml").read_text(encoding="utf-8")
    assert f'version = "{__version__}"' in pyproject_text
    assert 'Homepage = "https://liubendou.github.io/harness-distill/"' in pyproject_text
