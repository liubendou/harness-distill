#!/usr/bin/env python3
"""Live Real-Time Reasoning & Inference Viewer for RSI Harness Lab.

Zero external dependencies (pure Python stdlib HTTP server).
Launch:
    python3 scripts/live_viewer.py --port 8787 --run-name round1_swebench

Features:
  - Live `llama-server` slot status, TPS, context tokens, draft acceptance, KV cache hit
  - Live active sandbox `git diff` showing edits the running model is making RIGHT NOW
  - Live `autopilot.log` streaming tail
  - Full turn-by-turn `reasoning_content` + tool calls + tool outputs + Skill Card + git diff
    viewer for EVERY trajectory in `round1_gold.jsonl` and `trials.jsonl`!
"""
from __future__ import annotations

import argparse
import json
import re
import subprocess
import urllib.request
from collections import Counter
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlparse

ROOT = Path(__file__).resolve().parent.parent


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    rows = []
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError:
            continue
    return rows


def _parse_llama_log(log_path: Path | None) -> dict[str, Any]:
    info: dict[str, Any] = {
        "tg_tps": None,
        "tg_3s_tps": None,
        "prompt_tps": None,
        "n_gen": None,
        "n_tokens": None,
        "draft_accept": None,
        "kv_sim": None,
        "active_task": None,
        "recent_lines": [],
    }
    if not log_path or not log_path.exists():
        return info
    try:
        raw = log_path.read_bytes()[-32768:].decode("utf-8", errors="replace")
    except OSError:
        return info
    lines = [ln.strip() for ln in raw.splitlines() if ln.strip()]
    info["recent_lines"] = lines[-20:]
    for ln in reversed(lines):
        if info["tg_3s_tps"] is None and "tg_3s =" in ln:
            m = re.search(r"n_gen\s*=\s*(\d+),\s*tg\s*=\s*([\d.]+)\s*t/s,\s*tg_3s\s*=\s*([\d.]+)", ln)
            if m:
                info["n_gen"] = int(m.group(1))
                info["tg_tps"] = float(m.group(2))
                info["tg_3s_tps"] = float(m.group(3))
        if info["prompt_tps"] is None and "prompt eval time" in ln:
            m = re.search(r"([\d.]+)\s*tokens per second", ln)
            if m:
                info["prompt_tps"] = float(m.group(1))
        if info["draft_accept"] is None and "draft acceptance =" in ln:
            m = re.search(r"draft acceptance\s*=\s*([\d.]+)", ln)
            if m:
                info["draft_accept"] = round(float(m.group(1)) * 100, 1)
        if info["n_tokens"] is None and "n_tokens =" in ln:
            m = re.search(r"n_tokens\s*=\s*(\d+)", ln)
            if m:
                info["n_tokens"] = int(m.group(1))
        if info["kv_sim"] is None and "f_sim_best =" in ln:
            m = re.search(r"f_sim_best\s*=\s*([\d.]+)", ln)
            if m:
                info["kv_sim"] = round(float(m.group(1)) * 100, 1)
        if info["active_task"] is None and "launch_slot_:" in ln:
            m = re.search(r"task\s+(\d+)", ln)
            if m:
                info["active_task"] = int(m.group(1))
    return info


def _query_llama_slots() -> list[dict[str, Any]]:
    try:
        with urllib.request.urlopen("http://127.0.0.1:8080/slots", timeout=1.5) as resp:
            data = json.loads(resp.read().decode("utf-8"))
            if isinstance(data, list):
                return [
                    {
                        "id": s.get("id"),
                        "is_processing": s.get("is_processing"),
                        "n_ctx": s.get("n_ctx"),
                        "id_task": s.get("id_task"),
                        "next_token": s.get("next_token"),
                    }
                    for s in data
                ]
    except Exception:
        pass
    return []


def _inspect_active_worktrees(worktrees_root: Path) -> list[dict[str, Any]]:
    active = []
    if not worktrees_root.exists():
        return active
    for d in sorted(worktrees_root.iterdir(), key=lambda p: p.stat().st_mtime, reverse=True)[:3]:
        if not d.is_dir() or not (d / ".git").exists():
            continue
        try:
            st = subprocess.run(["git", "-C", str(d), "status", "--porcelain"], capture_output=True, text=True, timeout=2)
            df = subprocess.run(["git", "-C", str(d), "diff", "HEAD"], capture_output=True, text=True, timeout=2)
            active.append(
                {
                    "name": d.name,
                    "modified_files": [ln[3:].strip() for ln in st.stdout.splitlines() if len(ln) >= 4],
                    "live_diff": df.stdout[:8000],
                }
            )
        except Exception:
            continue
    return active


def _extract_raw_trial_events(trial: dict[str, Any]) -> list[dict[str, Any]]:
    """Parse reasoning & tool events from any harness trace (direct_react, pi, claude_code, codex, dsh, opencode)."""
    if trial.get("messages"):
        return trial["messages"]
    raw = trial.get("raw_trace") or ""
    if not raw.strip():
        return []
    # Try JSON array first (direct_react)
    if raw.lstrip().startswith("["):
        try:
            arr = json.loads(raw)
            if isinstance(arr, list):
                return arr
        except json.JSONDecodeError:
            pass

    # Parse NDJSON stream events from claude_code / pi / dsh / codex / opencode
    steps: list[dict[str, Any]] = []
    for line in raw.splitlines():
        line = line.strip()
        if not line or not line.startswith("{"):
            continue
        try:
            ev = json.loads(line)
        except json.JSONDecodeError:
            continue
        etype = ev.get("type", "")
        # Claude Code stream-json
        if etype == "assistant" and isinstance(ev.get("message"), dict):
            for blk in ev["message"].get("content", []):
                btype = blk.get("type")
                if btype == "thinking":
                    steps.append({"role": "assistant", "reasoning_content": blk.get("thinking", ""), "content": ""})
                elif btype == "text":
                    steps.append({"role": "assistant", "content": blk.get("text", "")})
                elif btype == "tool_use":
                    steps.append(
                        {
                            "role": "assistant",
                            "content": "",
                            "tool_calls": [
                                {"function": {"name": blk.get("name", ""), "arguments": json.dumps(blk.get("input", {}), ensure_ascii=False)}}
                            ],
                        }
                    )
        elif etype == "user" and isinstance(ev.get("message"), dict):
            for blk in ev["message"].get("content", []):
                if blk.get("type") == "tool_result":
                    c = blk.get("content", "")
                    if isinstance(c, list):
                        c = "\n".join(x.get("text", str(x)) for x in c if isinstance(x, dict))
                    steps.append({"role": "tool", "name": "tool_result", "content": str(c)[:3000]})
        # DSH headless JSON events
        elif etype == "thinking":
            steps.append({"role": "assistant", "reasoning_content": ev.get("text", ""), "content": ""})
        elif etype in ("text", "final"):
            if ev.get("text"):
                steps.append({"role": "assistant", "content": ev.get("text", "")})
        # Pi JSON mode events
        elif etype == "message_end" and isinstance(ev.get("message"), dict):
            m = ev["message"]
            role = m.get("role", "assistant")
            if isinstance(m.get("content"), list):
                rc_parts, txt_parts, tcs = [], [], []
                for blk in m["content"]:
                    bt = blk.get("type")
                    if bt == "thinking":
                        rc_parts.append(blk.get("thinking", ""))
                    elif bt == "text":
                        txt_parts.append(blk.get("text", ""))
                    elif bt == "toolCall":
                        tcs.append({"function": {"name": blk.get("name", ""), "arguments": json.dumps(blk.get("arguments", {}), ensure_ascii=False)}})
                if rc_parts or txt_parts or tcs:
                    steps.append({"role": role, "reasoning_content": "\n".join(rc_parts), "content": "\n".join(txt_parts), "tool_calls": tcs})
            elif role == "toolResult":
                txt = "\n".join(x.get("text", "") for x in m.get("content", []) if isinstance(x, dict))
                steps.append({"role": "tool", "name": m.get("toolName", "tool"), "content": txt[:3000]})
        # Codex exec JSONL events
        elif etype == "item.completed" and isinstance(ev.get("item"), dict):
            it = ev["item"]
            it_type = it.get("type", "")
            if it_type == "reasoning":
                steps.append({"role": "assistant", "reasoning_content": it.get("text", ""), "content": ""})
            elif it_type == "agent_message":
                steps.append({"role": "assistant", "content": it.get("text", "")})
            elif it_type == "command_execution":
                steps.append({"role": "assistant", "content": "", "tool_calls": [{"function": {"name": "bash", "arguments": json.dumps({"command": it.get("command", "")}, ensure_ascii=False)}}]})
                steps.append({"role": "tool", "name": "bash", "content": (it.get("aggregated_output") or "")[:3000]})
        # OpenCode JSON events
        elif etype == "text" and isinstance(ev.get("part"), dict):
            steps.append({"role": "assistant", "content": ev["part"].get("text", "")})
        elif etype == "reasoning" and isinstance(ev.get("part"), dict):
            steps.append({"role": "assistant", "reasoning_content": ev["part"].get("text", ""), "content": ""})
    return steps[:120]


HTML_PAGE = """<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="UTF-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>RSI 实时模型推理透视台 · Qwen4-35B-A3B</title>
<style>
  :root {
    --bg: #0d1117; --card: #161b22; --sidebar: #1c2128; --border: #30363d;
    --fg: #e6edf3; --muted: #8b949e; --primary: #58a6ff; --success: #3fb950;
    --purple: #bc8cff; --warn: #d29922; --err: #f85149;
  }
  * { box-sizing: border-box; }
  body { margin: 0; font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; background: var(--bg); color: var(--fg); font-size: 13px; }
  header { padding: 14px 20px; border-bottom: 1px solid var(--border); background: var(--card); display: flex; flex-wrap: wrap; justify-content: space-between; align-items: center; gap: 12px; position: sticky; top: 0; z-index: 20; }
  .brand { font-size: 16px; font-weight: 700; display: flex; align-items: center; gap: 10px; }
  .dot { width: 9px; height: 9px; border-radius: 50%; background: var(--success); display: inline-block; box-shadow: 0 0 8px var(--success); animation: pulse 1.6s infinite; }
  @keyframes pulse { 0%,100% { opacity: 1; } 50% { opacity: 0.35; } }
  .tabs { display: flex; gap: 6px; }
  .tab { background: transparent; border: 1px solid var(--border); color: var(--muted); padding: 6px 12px; border-radius: 6px; cursor: pointer; font-size: 12px; font-weight: 600; }
  .tab.active { background: var(--primary); color: #0d1117; border-color: var(--primary); }
  main { max-width: 1380px; margin: 0 auto; padding: 16px 20px; }
  .grid4 { display: grid; grid-template-columns: repeat(auto-fit, minmax(200px, 1fr)); gap: 12px; margin-bottom: 16px; }
  .card { background: var(--card); border: 1px solid var(--border); border-radius: 8px; padding: 14px; }
  .kpi-label { color: var(--muted); font-size: 12px; }
  .kpi-val { font-size: 22px; font-weight: 700; font-family: ui-monospace, SFMono-Regular, monospace; margin-top: 4px; }
  .kpi-sub { color: var(--muted); font-size: 11px; margin-top: 3px; }
  .split { display: grid; grid-template-columns: 320px 1fr; gap: 14px; }
  @media (max-width: 900px) { .split { grid-template-columns: 1fr; } }
  .list-item { padding: 9px 11px; border-bottom: 1px solid var(--border); cursor: pointer; transition: background .12s; }
  .list-item:hover { background: var(--sidebar); }
  .list-item.active { background: rgba(88,166,255,0.14); border-left: 3px solid var(--primary); }
  .badge { display: inline-block; padding: 2px 7px; border-radius: 999px; font-size: 11px; font-weight: 600; font-family: monospace; }
  .b-l1 { background: rgba(88,166,255,.15); color: var(--primary); }
  .b-l2 { background: rgba(188,140,255,.16); color: var(--purple); }
  .b-l3 { background: rgba(63,185,80,.18); color: var(--success); }
  .b-fail { background: rgba(248,81,73,.16); color: var(--err); }
  pre { background: #090d13; border: 1px solid var(--border); border-radius: 6px; padding: 10px 12px; overflow-x: auto; font-family: ui-monospace, SFMono-Regular, monospace; font-size: 12px; line-height: 1.5; white-space: pre-wrap; word-break: break-word; margin: 6px 0; }
  .msg { border: 1px solid var(--border); border-radius: 8px; margin-bottom: 10px; overflow: hidden; }
  .msg-head { padding: 7px 12px; font-size: 12px; font-weight: 600; display: flex; justify-content: space-between; background: var(--sidebar); border-bottom: 1px solid var(--border); }
  .msg-body { padding: 10px 12px; }
  .think-box { background: rgba(188,140,255,.07); border-left: 3px solid var(--purple); padding: 8px 11px; border-radius: 4px; margin-bottom: 8px; }
  .think-label { color: var(--purple); font-weight: 700; font-size: 11px; margin-bottom: 4px; }
  .tool-call { background: rgba(88,166,255,.08); border-left: 3px solid var(--primary); padding: 7px 10px; border-radius: 4px; margin-top: 6px; }
  .tool-out { background: rgba(63,185,80,.06); border-left: 3px solid var(--success); padding: 7px 10px; border-radius: 4px; }
  .hidden { display: none !important; }
  .scroll-pane { max-height: 76vh; overflow-y: auto; }
  .section-title { font-size: 13px; font-weight: 700; margin: 0 0 10px 0; display: flex; justify-content: space-between; align-items: center; }
</style>
</head>
<body>
<header>
  <div class="brand"><span class="dot"></span> RSI 模型推理过程实时透视台 <span style="color:var(--muted);font-weight:400;font-size:12px;">Qwen4-35B-A3B · 127.0.0.1:8080</span></div>
  <div class="tabs">
    <button class="tab active" data-view="live">🔴 实时推理监控</button>
    <button class="tab" data-view="gold">🧠 思维链回放 (黄金集)</button>
    <button class="tab" data-view="trials">⚔️ 多 Harness 原始对决轨迹</button>
  </div>
</header>

<main>
  <!-- VIEW 1: LIVE -->
  <section id="view-live">
    <div class="grid4">
      <div class="card">
        <div class="kpi-label">8080 实时生成速度</div>
        <div class="kpi-val" id="live-tps" style="color:var(--success)">--</div>
        <div class="kpi-sub" id="live-slot">等待槽位状态...</div>
      </div>
      <div class="card">
        <div class="kpi-label">当前上下文深度 / KV 复用</div>
        <div class="kpi-val" id="live-ctx">--</div>
        <div class="kpi-sub" id="live-draft">草稿命中率 --</div>
      </div>
      <div class="card">
        <div class="kpi-label">总通过率 (L1 → L2 → L3)</div>
        <div class="kpi-val" id="live-rate" style="color:var(--primary)">--</div>
        <div class="kpi-sub" id="live-stages">--</div>
      </div>
      <div class="card">
        <div class="kpi-label">已入库黄金三语轨迹</div>
        <div class="kpi-val" id="live-gold">--</div>
        <div class="kpi-sub" id="live-bundle">--</div>
      </div>
    </div>

    <div style="display:grid; grid-template-columns: 1fr 1fr; gap: 14px;">
      <div class="card">
        <h3 class="section-title"><span>📜 Autopilot 实时执行流</span><span id="live-ts" style="color:var(--muted);font-weight:400;font-size:11px;">每 2 秒刷新</span></h3>
        <pre id="autopilot-log" style="max-height:360px;overflow-y:auto;"></pre>
      </div>
      <div class="card">
        <h3 class="section-title"><span>⚡ llama-server (8080) 实时推理日志</span></h3>
        <pre id="llama-log" style="max-height:360px;overflow-y:auto;"></pre>
      </div>
    </div>

    <div class="card" style="margin-top:14px;">
      <h3 class="section-title"><span>🔬 正在运行的沙盒实时代码改动 (Live `git diff`)</span></h3>
      <div id="live-worktrees"><span style="color:var(--muted);">当前无活跃改动或正在深度推理中...</span></div>
    </div>
  </section>

  <!-- VIEW 2: GOLD REASONING REPLAY -->
  <section id="view-gold" class="hidden">
    <div class="split">
      <div class="card" style="padding:0;">
        <div style="padding:10px 12px;border-bottom:1px solid var(--border);font-weight:700;">选择已验真黄金轨迹 (<span id="gold-list-count">0</span>)</div>
        <div id="gold-list" class="scroll-pane"></div>
      </div>
      <div class="card scroll-pane" id="gold-detail">
        <div style="color:var(--muted);">请在左侧选择任意一条轨迹，即可逐轮展开模型完整思维链（reasoning_content）、工具调用、脱壳攻略与验证补丁。</div>
      </div>
    </div>
  </section>

  <!-- VIEW 3: RAW HARNESS TRIALS -->
  <section id="view-trials" class="hidden">
    <div class="split">
      <div class="card" style="padding:0;">
        <div style="padding:10px 12px;border-bottom:1px solid var(--border);font-weight:700;">多 Harness × 多语言原始对决记录 (<span id="trial-list-count">0</span>)</div>
        <div id="trial-list" class="scroll-pane"></div>
      </div>
      <div class="card scroll-pane" id="trial-detail">
        <div style="color:var(--muted);">请在左侧选择任意一次 Harness 试跑（含 pi / claude_code / codex / dsh / opencode / direct_react），查看其原始思考与工具步骤。</div>
      </div>
    </div>
  </section>
</main>

<script>
const esc = s => String(s ?? "").replace(/[&<>]/g, c => ({'&':'&amp;','<':'&lt;','>':'&gt;'}[c]));
let goldIndex = [], trialIndex = [];

document.querySelectorAll('.tab').forEach(btn => {
  btn.onclick = () => {
    document.querySelectorAll('.tab').forEach(b => b.classList.remove('active'));
    btn.classList.add('active');
    ['live','gold','trials'].forEach(v => document.getElementById('view-' + v).classList.toggle('hidden', btn.dataset.view !== v));
    if (btn.dataset.view === 'gold' && !goldIndex.length) loadGoldList();
    if (btn.dataset.view === 'trials' && !trialIndex.length) loadTrialList();
  };
});

function renderMessages(msgs) {
  if (!msgs || !msgs.length) return '<div style="color:var(--muted);">暂无可解析的消息步骤。</div>';
  return msgs.map((m, i) => {
    const role = m.role || 'assistant';
    const rc = m.reasoning_content || '';
    const content = m.content || '';
    const tcs = m.tool_calls || [];
    let body = '';
    if (rc) {
      body += `<div class="think-box"><div class="think-label">🧠 模型内部思考过程 (reasoning_content)</div><pre style="border:none;background:transparent;padding:0;margin:0;">${esc(rc)}</pre></div>`;
    }
    if (content) {
      if (role === 'tool') {
        body += `<div class="tool-out"><div style="color:var(--success);font-weight:700;font-size:11px;margin-bottom:4px;">📤 工具返回: ${esc(m.name || 'tool')}</div><pre style="max-height:240px;overflow-y:auto;">${esc(content.slice(0, 4000))}</pre></div>`;
      } else {
        body += `<pre>${esc(content.slice(0, 4000))}</pre>`;
      }
    }
    if (tcs.length) {
      body += tcs.map(tc => {
        const fn = tc.function || {};
        return `<div class="tool-call"><div style="color:var(--primary);font-weight:700;font-size:11px;">🔧 调用工具: ${esc(fn.name)}</div><pre style="margin:4px 0 0 0;">${esc(fn.arguments || '')}</pre></div>`;
      }).join('');
    }
    const roleColor = role === 'assistant' ? 'var(--purple)' : role === 'tool' ? 'var(--success)' : 'var(--primary)';
    return `<div class="msg"><div class="msg-head"><span style="color:${roleColor};">Step ${i} · ${esc(role.toUpperCase())}</span></div><div class="msg-body">${body}</div></div>`;
  }).join('');
}

async function pollLive() {
  try {
    const data = await (await fetch('/api/live')).json();
    const ll = data.llama || {};
    document.getElementById('live-tps').textContent = ll.tg_3s_tps ? `${ll.tg_3s_tps} tok/s` : (ll.tg_tps ? `${ll.tg_tps} tok/s` : '空闲/推理中');
    const slot = (data.slots && data.slots[0]) || {};
    document.getElementById('live-slot').textContent = slot.is_processing ? `槽位 #0 正在高速推理 (task=${slot.id_task})` : `槽位 #0 待命 · Prefill ${ll.prompt_tps || '--'} tok/s`;
    document.getElementById('live-ctx').textContent = ll.n_tokens ? `${ll.n_tokens.toLocaleString()} tok` : '--';
    document.getElementById('live-draft').textContent = `草稿命中 ${ll.draft_accept ?? '--'}% · KV 复用 ${ll.kv_sim ?? '--'}%`;

    const s = data.summary || {};
    document.getElementById('live-rate').textContent = s.total_tasks ? `${(s.solve_rate*100).toFixed(1)}% (${s.total_solved}/${s.total_tasks})` : '--';
    document.getElementById('live-stages').textContent = `L1:${s.l1_baseline_solved||0} · L2多框架:+${s.l2_multi_harness_recovered||0} · L3跨语言:+${s.l3_multi_language_recovered||0}`;
    document.getElementById('live-gold').textContent = `${data.gold_count} 条`;
    document.getElementById('live-bundle').textContent = `黄金集 ${data.gold_kb} KB · 云端包 ${data.bundle_kb} KB`;

    const alog = document.getElementById('autopilot-log');
    alog.textContent = (data.autopilot_tail || []).join('\\n');
    alog.scrollTop = alog.scrollHeight;

    const llog = document.getElementById('llama-log');
    llog.textContent = (ll.recent_lines || []).join('\\n');
    llog.scrollTop = llog.scrollHeight;

    const wt = data.active_worktrees || [];
    document.getElementById('live-worktrees').innerHTML = wt.length ? wt.map(w => `
      <div style="margin-bottom:10px;">
        <div style="font-weight:700;color:var(--primary);font-family:monospace;">📂 ${esc(w.name)}</div>
        <div style="color:var(--muted);font-size:12px;margin:3px 0;">已修改文件: ${w.modified_files.length ? esc(w.modified_files.join(', ')) : '尚在读取代码与推理，暂未落盘修改'}</div>
        ${w.live_diff ? `<pre style="max-height:260px;overflow-y:auto;">${esc(w.live_diff)}</pre>` : ''}
      </div>
    `).join('') : '<span style="color:var(--muted);">当前处于任务切换间隙或正在整理结果...</span>';

    document.getElementById('live-ts').textContent = '更新于 ' + new Date().toLocaleTimeString();
  } catch (e) {}
}

async function loadGoldList() {
  goldIndex = await (await fetch('/api/gold')).json();
  document.getElementById('gold-list-count').textContent = goldIndex.length;
  const el = document.getElementById('gold-list');
  el.innerHTML = goldIndex.map((g, idx) => {
    const cls = g.source_stage === 'L3_multi_language' ? 'b-l3' : g.source_stage === 'L2_multi_harness' ? 'b-l2' : 'b-l1';
    return `<div class="list-item" data-idx="${idx}">
      <div style="font-family:monospace;font-weight:700;">${esc(g.task_id)}</div>
      <div style="margin-top:4px;display:flex;gap:6px;flex-wrap:wrap;align-items:center;">
        <span class="badge ${cls}">${esc(g.source_stage.replace('_multi_',' '))}</span>
        <span class="badge b-l1">重构语种: ${esc(g.language)}</span>
        <span style="color:var(--muted);font-size:11px;">来源: ${esc(g.source_harness)}(${esc(g.source_language)}) · ${g.msgs_count} 步</span>
      </div>
    </div>`;
  }).join('');
  el.querySelectorAll('.list-item').forEach(item => {
    item.onclick = async () => {
      el.querySelectorAll('.list-item').forEach(x => x.classList.remove('active'));
      item.classList.add('active');
      const det = await (await fetch('/api/gold/' + item.dataset.idx)).json();
      document.getElementById('gold-detail').innerHTML = `
        <h3 style="margin-top:0;">${esc(det.task_id)} · 重构语种 <span class="badge b-l3">${esc(det.language)}</span></h3>
        <div style="color:var(--muted);margin-bottom:10px;">来源阶段: ${esc(det.source_stage)} · 原胜出组合: ${esc(det.source_harness)}(${esc(det.source_language)}) · 仓库: ${esc(det.repo)}</div>
        ${det.skill_card ? `<details style="margin-bottom:10px;"><summary style="cursor:pointer;font-weight:700;color:var(--warn);">🪪 展开查看脱壳攻略 (Skill Card)</summary><pre>${esc(det.skill_card)}</pre></details>` : ''}
        <details open style="margin-bottom:12px;"><summary style="cursor:pointer;font-weight:700;color:var(--success);">✅ 已通过官方测试的最终补丁 (git diff)</summary><pre>${esc(det.verified_patch)}</pre></details>
        <h4 style="margin:10px 0 8px 0;">🧠 完整逐轮思维链与工具调用过程 (${det.messages.length} 步)</h4>
        ${renderMessages(det.messages)}
      `;
    };
  });
  if (goldIndex.length) el.querySelector('.list-item').click();
}

async function loadTrialList() {
  trialIndex = await (await fetch('/api/trials')).json();
  document.getElementById('trial-list-count').textContent = trialIndex.length;
  const el = document.getElementById('trial-list');
  el.innerHTML = trialIndex.map((t, idx) => `
    <div class="list-item" data-idx="${t.idx}">
      <div style="font-family:monospace;font-weight:700;">#${t.idx} ${esc(t.task_id)}</div>
      <div style="margin-top:4px;display:flex;gap:6px;flex-wrap:wrap;">
        <span class="badge ${t.passed ? 'b-l3' : 'b-fail'}">${t.passed ? 'PASS' : 'FAIL'}</span>
        <span class="badge b-l2">${esc(t.harness)}(${esc(t.language)})</span>
        <span style="color:var(--muted);font-size:11px;">${t.duration_sec}s · trace ${t.trace_kb}KB</span>
      </div>
    </div>
  `).join('');
  el.querySelectorAll('.list-item').forEach(item => {
    item.onclick = async () => {
      el.querySelectorAll('.list-item').forEach(x => x.classList.remove('active'));
      item.classList.add('active');
      const det = await (await fetch('/api/trials/' + item.dataset.idx)).json();
      document.getElementById('trial-detail').innerHTML = `
        <h3 style="margin-top:0;">${esc(det.task_id)} · ${esc(det.harness)}(${esc(det.language)}) <span class="badge ${det.passed ? 'b-l3' : 'b-fail'}">${det.passed ? 'PASS' : 'FAIL'}</span></h3>
        <div style="color:var(--muted);margin-bottom:10px;">阶段: ${esc(det.stage)} · 耗时: ${det.duration_sec}s · 错误: ${esc(det.error || '无')}</div>
        ${det.agent_patch ? `<details open style="margin-bottom:10px;"><summary style="cursor:pointer;font-weight:700;color:var(--success);">补丁 (git diff)</summary><pre>${esc(det.agent_patch)}</pre></details>` : ''}
        <h4>🔍 解析出的原始思维链与动作步骤 (${det.parsed_steps.length} 步)</h4>
        ${renderMessages(det.parsed_steps)}
      `;
    };
  });
  if (trialIndex.length) el.querySelector('.list-item').click();
}

pollLive();
setInterval(pollLive, 2000);
</script>
</body>
</html>
"""


def make_handler(run_dir: Path, worktrees_root: Path, llama_log: Path | None):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt, *args):
            return

        def _send_json(self, obj: Any, status: int = 200) -> None:
            body = json.dumps(obj, ensure_ascii=False).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self) -> None:
            parsed = urlparse(self.path)
            path = parsed.path

            if path == "/" or path == "/index.html":
                body = HTML_PAGE.encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return

            if path == "/api/live":
                summary = {}
                if (run_dir / "funnel_summary.json").exists():
                    try:
                        summary = json.loads((run_dir / "funnel_summary.json").read_text(encoding="utf-8"))
                    except json.JSONDecodeError:
                        pass
                gold_path = run_dir / "round1_gold.jsonl"
                gold_rows = _read_jsonl(gold_path)
                bundle = run_dir / "cloud_upload_bundle.tar.gz"
                auto_log = run_dir / "autopilot.log"
                auto_tail = (
                    auto_log.read_text(encoding="utf-8", errors="replace").splitlines()[-35:]
                    if auto_log.exists()
                    else []
                )
                self._send_json(
                    {
                        "summary": summary,
                        "gold_count": len(gold_rows),
                        "gold_kb": (gold_path.stat().st_size // 1024) if gold_path.exists() else 0,
                        "bundle_kb": (bundle.stat().st_size // 1024) if bundle.exists() else 0,
                        "autopilot_tail": auto_tail,
                        "llama": _parse_llama_log(llama_log),
                        "slots": _query_llama_slots(),
                        "active_worktrees": _inspect_active_worktrees(worktrees_root),
                    }
                )
                return

            if path == "/api/gold":
                rows = _read_jsonl(run_dir / "round1_gold.jsonl")
                out = [
                    {
                        "task_id": r["task_id"],
                        "repo": r["repo"],
                        "language": r["language"],
                        "source_stage": r["source_stage"],
                        "source_harness": r["source_harness"],
                        "source_language": r["source_language"],
                        "msgs_count": len(r.get("messages", [])),
                    }
                    for r in rows
                ]
                self._send_json(out)
                return

            if path.startswith("/api/gold/"):
                idx = int(path.split("/")[-1])
                rows = _read_jsonl(run_dir / "round1_gold.jsonl")
                if idx < 0 or idx >= len(rows):
                    self._send_json({"error": "not found"}, 404)
                    return
                row = rows[idx]
                skills = {s["task_id"]: s["skill_card"] for s in _read_jsonl(run_dir / "skill_cards.jsonl")}
                row["skill_card"] = skills.get(row["task_id"], "")
                self._send_json(row)
                return

            if path == "/api/trials":
                rows = _read_jsonl(run_dir / "trials.jsonl")
                out = [
                    {
                        "idx": i,
                        "task_id": r["task_id"],
                        "stage": r["stage"],
                        "harness": r["harness"],
                        "language": r["language"],
                        "passed": r["passed"],
                        "duration_sec": r["duration_sec"],
                        "trace_kb": len(r.get("raw_trace", "")) // 1024,
                    }
                    for i, r in reversed(list(enumerate(rows)))
                ]
                self._send_json(out)
                return

            if path.startswith("/api/trials/"):
                idx = int(path.split("/")[-1])
                rows = _read_jsonl(run_dir / "trials.jsonl")
                if idx < 0 or idx >= len(rows):
                    self._send_json({"error": "not found"}, 404)
                    return
                row = dict(rows[idx])
                row["parsed_steps"] = _extract_raw_trial_events(row)
                row.pop("raw_trace", None)
                self._send_json(row)
                return

            self._send_json({"error": "unknown endpoint"}, 404)

    return Handler


def main() -> None:
    parser = argparse.ArgumentParser(description="Live Reasoning & Inference Viewer.")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8787)
    parser.add_argument("--run-name", default="round1_swebench")
    parser.add_argument("--llama-log", default=None)
    args = parser.parse_args()

    run_dir = ROOT / "runs" / args.run_name
    worktrees_root = ROOT / "data" / "worktrees"
    llama_log = Path(args.llama_log) if args.llama_log else None
    server = ThreadingHTTPServer((args.host, args.port), make_handler(run_dir, worktrees_root, llama_log))
    print(f"[live-viewer] Serving http://{args.host}:{args.port} (run={run_dir})", flush=True)
    server.serve_forever()


if __name__ == "__main__":
    main()
