#!/usr/bin/env python3
"""Query hf-mirror.com for exact Qwen4-35B-A3B abliterated repos and their files."""
import json
import urllib.request

def fetch(url):
    req = urllib.request.Request(url, headers={"User-Agent": "curl/8.0"})
    with urllib.request.urlopen(req, timeout=20) as r:
        return json.loads(r.read().decode("utf-8"))

for q in ["Qwen4-35B-A3B-abliterated", "Qwen4-35B-A3B"]:
    print(f"=== SEARCH: {q} ===")
    items = fetch(f"https://hf-mirror.com/api/models?search={q}&sort=downloads&direction=-1&limit=20")
    for m in items:
        mid = m.get("id", "")
        dl = m.get("downloads", 0)
        likes = m.get("likes", 0)
        print(f"  {mid:60s} dl={dl:<8d} likes={likes}")

print("\n=== INSPECT CANDIDATE FILES ===")
for repo in [
    "huihui-ai/Huihui-Qwen4-35B-A3B-abliterated",
    "FinisNontius/Qwen4-35B-A3B-abliterated-UD-GGUF",
    "unsloth/Qwen4-35B-A3B-unsloth-bnb-4bit",
]:
    try:
        info = fetch(f"https://hf-mirror.com/api/models/{repo}?blobs=true")
        sibs = info.get("siblings", [])
        total_gb = sum((s.get("size") or 0) for s in sibs) / (1024**3)
        print(f"\n[{repo}] files={len(sibs)} total={total_gb:.2f} GB")
        for s in sibs[:15]:
            sz = (s.get("size") or 0) / (1024**3)
            print(f"    {s.get('rfilename'):55s} {sz:6.2f} GB")
        if len(sibs) > 15:
            print(f"    ... ({len(sibs)-15} more files)")
    except Exception as e:
        print(f"\n[{repo}] ERROR: {e}")
