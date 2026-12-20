"""Offline verification tests for HarnessDistill web showcase and visual assets."""
from __future__ import annotations

import json
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DOCS = ROOT / "docs"
INDEX_HTML = DOCS / "index.html"
SOCIAL_SVG = DOCS / "social-preview.svg"
SOCIAL_PNG = DOCS / "social-preview.png"
HERO_GIF = ROOT / "assets" / "before_after_demo.gif"
HERO_SVG = ROOT / "assets" / "before_after_hero.svg"
BUILD_SCRIPT = ROOT / "scripts" / "build_showcase.py"
PAGES_YML = ROOT / ".github" / "workflows" / "pages.yml"


def test_build_showcase_check_passes() -> None:
    res = subprocess.run(
        [sys.executable, str(BUILD_SCRIPT), "--check"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert res.returncode == 0, f"build_showcase.py --check failed: {res.stdout}\n{res.stderr}"


def test_index_html_zero_cdn_and_no_home_leaks() -> None:
    html = INDEX_HTML.read_text(encoding="utf-8")
    assert "/home/" not in html, "Found '/home/' host path leak in docs/index.html"

    # Forbid external runtime assets (script src, link stylesheet/icon, img src, CSS @import/url, fetch)
    assert not re.search(r'<script[^>]+src\s*=\s*["\']https?://', html, re.IGNORECASE), "External <script src> found"
    assert not re.search(r'<link[^>]+rel\s*=\s*["\'](?:stylesheet|preload|preconnect|icon)["\'][^>]+href\s*=\s*["\']https?://', html, re.IGNORECASE), "External <link> resource found"
    assert not re.search(r'<img[^>]+src\s*=\s*["\']https?://', html, re.IGNORECASE), "External <img> found"
    assert not re.search(r"@import\s+url\(", html, re.IGNORECASE), "External CSS @import found"
    assert not re.search(r"url\(\s*['\"]?https?://", html, re.IGNORECASE), "External CSS url() found"
    assert not re.search(r"\bfetch\s*\(\s*['\"]https?://", html, re.IGNORECASE), "External fetch() found"


def test_index_html_seo_metadata_and_json_ld() -> None:
    html = INDEX_HTML.read_text(encoding="utf-8")
    assert '<link rel="canonical" href="https://liubendou.github.io/harness-distill/"' in html
    assert '<meta property="og:image" content="https://liubendou.github.io/harness-distill/social-preview.png"' in html
    assert '<meta name="twitter:card" content="summary_large_image"' in html
    assert '<link rel="icon" type="image/svg+xml" href="data:image/svg+xml,' in html

    m = re.search(r'<script type="application/ld\+json">\s*(.*?)\s*</script>', html, re.DOTALL)
    assert m is not None, "Missing JSON-LD block"
    ld = json.loads(m.group(1))
    types = {item["@type"] for item in ld.get("@graph", [])}
    assert {"SoftwareApplication", "Dataset"}.issubset(types)

    dm = re.search(r'<script id="hd-data" type="application/json">(.*?)</script>', html, re.DOTALL)
    assert dm is not None, "Missing embedded hd-data JSON"
    data = json.loads(dm.group(1))
    assert data["version"] == "0.3.0"
    assert len(data["matrix"]) == 30
    assert data["metrics"]["round2_vs_base_combined"]["lora_total_pass"] == 17
    assert data["metrics"]["holdout30_union_r1_r2_pass"] == 36


def test_inline_js_syntax_check() -> None:
    node = shutil.which("node")
    if not node:
        return
    html = INDEX_HTML.read_text(encoding="utf-8")
    # Grab the last inline <script> (the app script, not ld+json or hd-data)
    scripts = re.findall(r"<script(?![^>]*(?:type=|src=))[^>]*>(.*?)</script>", html, re.DOTALL)
    assert len(scripts) == 1, f"Expected 1 app inline script, got {len(scripts)}"
    with tempfile.NamedTemporaryFile("w", suffix=".js", encoding="utf-8", delete=False) as tf:
        tf.write(scripts[0])
        js_path = Path(tf.name)
    try:
        res = subprocess.run([node, "--check", str(js_path)], capture_output=True, text=True, check=False)
        assert res.returncode == 0, f"node --check failed: {res.stderr}"
    finally:
        js_path.unlink(missing_ok=True)


def test_visual_assets_and_pages_workflow() -> None:
    assert SOCIAL_SVG.exists() and "1280" in SOCIAL_SVG.read_text(encoding="utf-8")
    assert SOCIAL_PNG.exists()
    import struct

    png_head = SOCIAL_PNG.read_bytes()[:24]
    assert png_head[:8] == b"\x89PNG\r\n\x1a\n", "Invalid PNG signature"
    w, h = struct.unpack(">II", png_head[16:24])
    assert (w, h) == (1280, 640), f"Expected 1280x640 social preview, got {(w, h)}"

    assert HERO_SVG.exists() and "Holdout-30" in HERO_SVG.read_text(encoding="utf-8")
    assert HERO_GIF.exists() and HERO_GIF.stat().st_size < 500 * 1024, (
        f"Hero GIF exceeds 500 KB: {HERO_GIF.stat().st_size}"
    )

    assert PAGES_YML.exists()
    yml = PAGES_YML.read_text(encoding="utf-8")
    assert "actions/deploy-pages@v4" in yml
    assert "path: docs" in yml
    assert "build_showcase.py --check" in yml
