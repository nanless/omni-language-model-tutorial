"""Stage the course exactly as published and verify local links inside the bundle."""
from __future__ import annotations

import argparse
import csv
from html import escape as html_escape
from html.parser import HTMLParser
import json
from pathlib import Path
import re
import shutil
import sys
from urllib.parse import unquote, urlsplit

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.manifest_utils import (
    active_volume_keys,
    is_v4_active,
    pdf_delivery_mode,
    v3_architecture,
)
from scripts.site_shell import GITHUB_REPO_URL

BUNDLE_WARN_BYTES = 512 * 1024 * 1024  # 512 MiB soft warning threshold
BUNDLE_MAX_BYTES = 900 * 1024 * 1024   # 900 MiB hard block threshold
SHA256_HEX_RE = re.compile(r"^[0-9a-f]{64}$")

PREFIX = "/omni-language-model-tutorial/"
GUIDES = {
    "glossary": ("zh-CN", "术语表 · Glossary"),
    "learning-path": ("zh-CN", "四站练习"),
    "learning-path-en": ("en", "Four checkpoints"),
    "audio-listening": ("zh-CN", "试听与配对盲听"),
    "evidence-review": ("zh-CN", "查找原始依据 · Source finder"),
    "replay-duplex": ("zh-CN", "双工音频回放"),
    "source-authority": ("zh-CN", "权威指标基准表 · Source Authority"),
    "benchmark-sources": ("zh-CN", "评测矩阵原表核对 · Benchmark Sources"),
}

THEME_INIT_SCRIPT = (
    "<script>(function(){try{"
    "var t=localStorage.getItem('omni_tutorial_theme');"
    "if(t==='dark'||t==='light')document.documentElement.dataset.theme=t;"
    "}catch(e){}})();</script>"
)

GUIDE_CHROME_CSS = """
body {
  background: #F6F4EE;
  color: #14191F;
  margin: 0;
  overflow-x: clip;
}
:focus-visible {
  outline: 2.5px solid #1C4A86;
  outline-offset: 2px;
}
html[data-theme="dark"] :focus-visible {
  outline-color: #79AEF2;
}
.guide-topbar {
  position: sticky;
  top: 0;
  z-index: 30;
  background: rgba(246, 244, 238, 0.96);
  backdrop-filter: blur(8px);
  border-bottom: 1px solid #DBD5C7;
  padding: 0.6rem 1.25rem;
}
.guide-topbar-inner {
  max-width: 920px;
  margin: 0 auto;
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  gap: 0.45rem 0.7rem;
  font-size: 0.88rem;
}
.guide-topbar a {
  color: #1C4A86;
  text-decoration: none;
  font-weight: 600;
  padding: 0.22rem 0.55rem;
  border-radius: 5px;
}
.guide-topbar a:hover {
  background: #E9F0FA;
  text-decoration: none;
}
.guide-topbar a.guide-home {
  background: #1C4A86;
  color: #FFFFFF;
}
.guide-topbar a.guide-home:hover {
  background: #163B6B;
  color: #FFFFFF;
}
.guide-sep {
  color: #B8B09E;
  user-select: none;
}
.guide-theme-btn {
  margin-left: auto;
  padding: 0.22rem 0.62rem;
  border-radius: 5px;
  border: 1px solid #B8B09E;
  background: #FFFFFF;
  color: #333E4A;
  font: inherit;
  font-size: 0.82rem;
  font-weight: 600;
  cursor: pointer;
  line-height: 1.3;
  white-space: nowrap;
}
.guide-theme-btn:hover {
  border-color: #1C4A86;
  color: #1C4A86;
  background: #E9F0FA;
}
.guide-theme-btn[aria-pressed="true"] {
  background: #14191F;
  color: #F6F4EE;
  border-color: #14191F;
}
main.main {
  width: min(920px, calc(100% - 1.25rem));
  max-width: 920px;
  min-width: 0;
  box-sizing: border-box;
  margin: 1.25rem auto 2.5rem;
  padding: 1.5rem clamp(1rem, 3vw, 2.2rem) 2.25rem;
  background: #FFFFFF;
  border: 1px solid #DBD5C7;
  border-radius: 10px;
  box-shadow: 0 2px 10px rgba(20, 25, 31, 0.04);
}
html[data-theme="dark"] {
  color-scheme: dark;
  --bg: #101419;
  --panel: #171D25;
  --panel-soft: #1C242E;
  --ink: #EAE6DC;
  --muted: #93A1B2;
  --accent: #79AEF2;
  --accent-warm: #F07A6A;
  --ok: #49B8AE;
  --line: #2A333E;
  --code-bg: #232C37;
}
html[data-theme="dark"] body {
  background: #101419;
  color: #EAE6DC;
}
html[data-theme="dark"] .guide-topbar {
  background: rgba(16, 20, 25, 0.94);
  border-bottom-color: #2A333E;
}
html[data-theme="dark"] .guide-topbar a {
  color: #79AEF2;
}
html[data-theme="dark"] .guide-topbar a:hover {
  background: rgba(121, 174, 242, 0.16);
}
html[data-theme="dark"] .guide-topbar a.guide-home {
  background: #2C5EA0;
  color: #FFFFFF;
}
html[data-theme="dark"] .guide-topbar a.guide-home:hover {
  background: #3A72BC;
  color: #FFFFFF;
}
html[data-theme="dark"] .guide-sep {
  color: #4E5B6B;
}
html[data-theme="dark"] .guide-theme-btn {
  background: #171D25;
  color: #C8D1DC;
  border-color: #3E4B5B;
}
html[data-theme="dark"] .guide-theme-btn:hover {
  border-color: #79AEF2;
  color: #79AEF2;
  background: rgba(121, 174, 242, 0.16);
}
html[data-theme="dark"] .guide-theme-btn[aria-pressed="true"] {
  background: #EAE6DC;
  color: #101419;
  border-color: #EAE6DC;
}
html[data-theme="dark"] main.main {
  background: #171D25;
  border-color: #2A333E;
  box-shadow: 0 6px 20px rgba(0, 0, 0, 0.36);
}
html[data-theme="dark"] h1,
html[data-theme="dark"] h2,
html[data-theme="dark"] h3,
html[data-theme="dark"] h4 {
  color: #EAE6DC;
}
html[data-theme="dark"] blockquote {
  background: #1C242E;
  color: #C8D1DC;
  border-left-color: #49B8AE;
}
html[data-theme="dark"] table {
  border-top-color: #4E5B6B;
  border-bottom-color: #4E5B6B;
}
html[data-theme="dark"] th,
html[data-theme="dark"] td {
  border-bottom-color: #2A333E;
}
html[data-theme="dark"] thead th {
  background: #1C242E;
  border-bottom-color: #4E5B6B;
  color: #EAE6DC;
}
html[data-theme="dark"] .equation-anchor:target,
html[data-theme="dark"] .book-figure:target {
  background: rgba(233, 166, 77, 0.16);
  outline-color: rgba(233, 166, 77, 0.55);
}
@media (max-width: 640px) {
  .guide-topbar {
    padding: 0.45rem 0.75rem;
  }
  .guide-topbar-inner {
    gap: 0.35rem 0.5rem;
    font-size: 0.84rem;
  }
  .guide-sep {
    display: none;
  }
}
"""

GUIDE_TOPBAR_HTML = (
    '<header class="guide-topbar">'
    '<nav class="guide-topbar-inner" aria-label="返回课程主站">'
    '<a class="guide-home" href="../site/index.html">← 中文课程站</a>'
    '<span class="guide-sep" aria-hidden="true">|</span>'
    '<a href="../site_en/index.html">English Site</a>'
    '<span class="guide-sep" aria-hidden="true">|</span>'
    '<a href="../site/glossary.html">术语词典</a>'
    '<span class="guide-sep" aria-hidden="true">|</span>'
    '<a href="../site/ecosystem.html">生态看板</a>'
    '<span class="guide-sep" aria-hidden="true">|</span>'
    f'<a href="{GITHUB_REPO_URL}" target="_blank" rel="noopener noreferrer" aria-label="打开 GitHub 开源仓库（新标签页）">GitHub 仓库 ↗</a>'
    '<button type="button" class="guide-theme-btn" data-guide-theme-toggle aria-pressed="false">暗黑</button>'
    '</nav>'
    '</header>'
)

GUIDE_TOPBAR_HTML_EN = (
    '<header class="guide-topbar">'
    '<nav class="guide-topbar-inner" aria-label="Back to Course Site">'
    '<a class="guide-home" href="../site_en/index.html">← English Course Site</a>'
    '<span class="guide-sep" aria-hidden="true">|</span>'
    '<a href="../site/index.html">简体中文站</a>'
    '<span class="guide-sep" aria-hidden="true">|</span>'
    '<a href="../site_en/glossary.html">Glossary</a>'
    '<span class="guide-sep" aria-hidden="true">|</span>'
    '<a href="../site_en/ecosystem.html">Ecosystem</a>'
    '<span class="guide-sep" aria-hidden="true">|</span>'
    f'<a href="{GITHUB_REPO_URL}" target="_blank" rel="noopener noreferrer" aria-label="Open GitHub repository (opens in a new tab)">GitHub ↗</a>'
    '<button type="button" class="guide-theme-btn" data-guide-theme-toggle aria-pressed="false">Dark</button>'
    '</nav>'
    '</header>'
)

GUIDE_THEME_TOGGLE_SCRIPT = (
    "<script>(function(){"
    "var btn=document.querySelector('[data-guide-theme-toggle]');"
    "if(!btn)return;"
    "var isEn=/^en/i.test(document.documentElement.lang||'');"
    "function sync(t){"
    "var dark=t==='dark';"
    "document.documentElement.dataset.theme=dark?'dark':'light';"
    "btn.setAttribute('aria-pressed',String(dark));"
    "btn.textContent=isEn?(dark?'Light':'Dark'):(dark?'浅色':'暗黑');"
    "}"
    "sync(document.documentElement.dataset.theme==='dark'?'dark':'light');"
    "btn.addEventListener('click',function(){"
    "var next=document.documentElement.dataset.theme==='dark'?'light':'dark';"
    "try{localStorage.setItem('omni_tutorial_theme',next);}catch(e){}"
    "sync(next);"
    "});"
    "})();</script>"
)

ROOT_INDEX_HTML = (
    '<!doctype html><html lang="zh-CN"><head><meta charset="utf-8">'
    '<meta name="viewport" content="width=device-width,initial-scale=1">'
    '<meta http-equiv="refresh" content="0; url=./site/index.html">'
    '<title>全模态与语音语言模型教程 · Omni &amp; Speech LM Tutorial</title>'
    + THEME_INIT_SCRIPT
    + '<style>'
    '*,*::before,*::after{box-sizing:border-box;}'
    ':focus-visible{outline:2.5px solid #1C4A86;outline-offset:2px;}'
    'html[data-theme="dark"] :focus-visible{outline-color:#79AEF2;}'
    'body{margin:0;min-height:100vh;display:grid;place-items:center;padding:1.5rem;'
    'background:#F6F4EE;color:#14191F;font-family:"PingFang SC","Microsoft YaHei",-apple-system,BlinkMacSystemFont,sans-serif;}'
    '.gate-card{max-width:520px;width:100%;background:#FFFFFF;border:1px solid #DBD5C7;'
    'border-top:4px solid #1C4A86;border-radius:12px;padding:1.75rem 1.85rem;'
    'box-shadow:0 8px 24px rgba(20,25,31,0.06);}'
    '.gate-kicker{font-size:0.76rem;font-weight:700;letter-spacing:0.06em;text-transform:uppercase;color:#C43724;margin:0 0 0.4rem;}'
    '.gate-card h1{font-size:1.35rem;line-height:1.38;margin:0 0 0.35rem;}'
    '.gate-sub{font-size:0.9rem;color:#4E5A67;margin:0 0 1.25rem;line-height:1.55;}'
    '.gate-actions{display:flex;flex-wrap:wrap;gap:0.65rem;margin-bottom:1rem;}'
    '.gate-btn{display:inline-flex;align-items:center;justify-content:center;flex:1 1 180px;'
    'padding:0.65rem 1rem;border-radius:7px;font-weight:650;font-size:0.92rem;text-decoration:none;'
    'border:1px solid #1C4A86;color:#1C4A86;background:#FAF8F2;}'
    '.gate-btn:hover{background:#E9F0FA;}'
    '.gate-btn--primary{background:#1C4A86;color:#FFFFFF;}'
    '.gate-btn--primary:hover{background:#163B6B;color:#FFFFFF;}'
    '.gate-links{display:flex;flex-wrap:wrap;gap:0.5rem 1rem;padding-top:0.85rem;'
    'border-top:1px solid #EFEBE1;font-size:0.84rem;color:#4E5A67;}'
    '.gate-links a{color:#1C4A86;text-decoration:none;font-weight:600;}'
    '.gate-links a:hover{text-decoration:underline;}'
    'html[data-theme="dark"]{color-scheme:dark;}'
    'html[data-theme="dark"] body{background:#101419;color:#EAE6DC;}'
    'html[data-theme="dark"] .gate-card{background:#171D25;border-color:#2A333E;border-top-color:#79AEF2;box-shadow:0 10px 28px rgba(0,0,0,0.45);}'
    'html[data-theme="dark"] .gate-kicker{color:#F07A6A;}'
    'html[data-theme="dark"] .gate-sub{color:#93A1B2;}'
    'html[data-theme="dark"] .gate-btn{border-color:#79AEF2;color:#79AEF2;background:#1C242E;}'
    'html[data-theme="dark"] .gate-btn:hover{background:rgba(121,174,242,0.16);}'
    'html[data-theme="dark"] .gate-btn--primary{background:#2C5EA0;border-color:#2C5EA0;color:#FFFFFF;}'
    'html[data-theme="dark"] .gate-btn--primary:hover{background:#3A72BC;color:#FFFFFF;}'
    'html[data-theme="dark"] .gate-links{border-top-color:#2A333E;color:#93A1B2;}'
    'html[data-theme="dark"] .gate-links a{color:#79AEF2;}'
    '@media (max-width:480px){body{padding:1rem;}.gate-card{padding:1.25rem;}}'
    '</style></head><body>'
    '<main class="gate-card">'
    '<p class="gate-kicker">Bilingual Offline Course · Zero-GPU Textbook &amp; Labs</p>'
    '<h1>全模态与语音语言模型教程</h1>'
    '<p class="gate-sub">Omni &amp; Speech Language Model Tutorial — 正在自动跳转中文课程站，如未跳转请点击下方入口。</p>'
    '<div class="gate-actions">'
    '<a class="gate-btn gate-btn--primary" href="./site/index.html">进入中文课程站 →</a>'
    '<a class="gate-btn" href="./site_en/index.html">English Course Site →</a>'
    '</div>'
    '<div class="gate-links">'
    '<a href="./site/labs.html">交互实验室大厅</a>'
    '<a href="./site/architectures.html">系统架构图鉴</a>'
    '<a href="./site/glossary.html">交互术语词典</a>'
    '<a href="./site/ecosystem.html">生态图谱与成本看板</a>'
    '<a href="./site/index.html#course-pdfs">九卷 PDF 下载</a>'
    '<a href="./site_en/labs.html">EN Labs Hub</a>'
    '<a href="./site_en/architectures.html">EN Architecture Atlas</a>'
    '<a href="./site_en/glossary.html">EN Glossary</a>'
    '<a href="./site_en/ecosystem.html">EN Ecosystem</a>'
    '<a href="./site_en/index.html#course-pdfs">EN PDFs</a>'
    f'<a href="{GITHUB_REPO_URL}" target="_blank" rel="noopener noreferrer" aria-label="打开 GitHub 开源仓库（新标签页）">GitHub 仓库 ↗</a>'
    '</div></main></body></html>'
)


class Links(HTMLParser):
    def __init__(self, text: str):
        super().__init__()
        self.refs: list[tuple[int, str]] = []
        self.ids: set[str] = set()
        self.feed(text)
        self.close()

    def handle_starttag(self, tag, attrs):
        props = dict(attrs)
        for key in (("id", "name") if tag == "a" else ("id",)):
            if props.get(key):
                self.ids.add(props[key])
        for key in ("href", "src", "poster"):
            if props.get(key):
                self.refs.append((self.getpos()[0], props[key]))
        if tag == "meta" and (props.get("http-equiv") or "").lower() == "refresh":
            match = re.search(r";\s*url\s*=\s*(.+)", props.get("content", ""), re.I)
            if match:
                self.refs.append((self.getpos()[0], match[1].strip(" ' \"")))


def bundle_size_bytes(directory: Path) -> int:
    """Return total byte size of all regular files inside a staged bundle."""
    total = 0
    for path in directory.rglob("*"):
        if path.is_file() and not path.is_symlink():
            total += path.stat().st_size
    return total


def check_bundle_size(
    directory: Path,
    *,
    warn_bytes: int = BUNDLE_WARN_BYTES,
    max_bytes: int = BUNDLE_MAX_BYTES,
) -> int:
    """Enforce bundle size thresholds: [WARN] > 512 MiB, hard fail > 900 MiB."""
    total = bundle_size_bytes(directory)
    total_mib = total / (1024 * 1024)
    if total > max_bytes:
        max_mib = max_bytes / (1024 * 1024)
        raise ValueError(
            f"Staged bundle {directory} exceeds maximum allowed size: "
            f"{total_mib:.2f} MiB ({total} bytes) > {max_mib:.0f} MiB ({max_bytes} bytes)"
        )
    if total > warn_bytes:
        warn_mib = warn_bytes / (1024 * 1024)
        print(
            f"[WARN] Staged bundle {directory} size is {total_mib:.2f} MiB "
            f"({total} bytes), exceeding {warn_mib:.0f} MiB soft threshold",
            file=sys.stderr,
        )
    return total


def _validate_staged_pdf_manifest(
    directory: Path,
    errors: list[str],
    *,
    book_manifest: dict | None = None,
) -> None:
    """Validate staged dist/PDF_MANIFEST.json schema, volume coverage, and local PDF presence."""
    pdf_manifest_path = directory / "dist" / "PDF_MANIFEST.json"
    if not pdf_manifest_path.is_file():
        errors.append("Missing required staged PDF manifest: dist/PDF_MANIFEST.json")
        return
    try:
        data = json.loads(pdf_manifest_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        errors.append(f"Invalid JSON in staged dist/PDF_MANIFEST.json: {exc}")
        return
    if not isinstance(data, dict):
        errors.append("Staged dist/PDF_MANIFEST.json root must be a JSON object")
        return
    mode_field = data.get("mode")
    if mode_field is not None and mode_field not in {"local", "release-manifest"}:
        errors.append(f"Invalid mode in staged dist/PDF_MANIFEST.json: {mode_field!r}")
    raw_volumes = data.get("volumes")
    if not isinstance(raw_volumes, list) or not raw_volumes:
        errors.append("Staged dist/PDF_MANIFEST.json must contain a non-empty 'volumes' list")
        return
    declared_count = data.get("count")
    if declared_count is not None and (
        not isinstance(declared_count, int)
        or isinstance(declared_count, bool)
        or declared_count != len(raw_volumes)
    ):
        errors.append(
            f"Staged dist/PDF_MANIFEST.json count mismatch "
            f"(declared={declared_count!r}, actual={len(raw_volumes)})"
        )

    delivery_mode = pdf_delivery_mode(book_manifest) if book_manifest is not None else (
        mode_field if mode_field in {"local", "release-manifest"} else "local"
    )
    covered_pairs: set[tuple[str, str]] = set()
    for idx, entry in enumerate(raw_volumes):
        if not isinstance(entry, dict):
            errors.append(f"Staged dist/PDF_MANIFEST.json volumes[{idx}] must be a JSON object")
            continue
        fname = entry.get("file") or entry.get("filename")
        if not isinstance(fname, str) or not fname.endswith(".pdf") or "/" in fname or "\\" in fname:
            errors.append(f"Staged dist/PDF_MANIFEST.json volumes[{idx}] has invalid file: {fname!r}")
            continue
        sha = entry.get("sha256")
        if not isinstance(sha, str) or not SHA256_HEX_RE.match(sha.lower()):
            errors.append(f"Staged dist/PDF_MANIFEST.json volumes[{idx}] ({fname}) has invalid sha256: {sha!r}")
        lang = entry.get("lang") or entry.get("language")
        vol_key = entry.get("volume") or entry.get("vol")
        if isinstance(lang, str) and isinstance(vol_key, str):
            covered_pairs.add((lang, vol_key))
        if delivery_mode == "local" and not (directory / "dist" / fname).is_file():
            errors.append(f"Missing local staged PDF declared in PDF_MANIFEST.json: dist/{fname}")

    if book_manifest is not None:
        expected_vols = active_volume_keys(book_manifest)
        # During v4 zh_rewrite, v4 12-volume PDFs are not yet built/published;
        # dist/PDF_MANIFEST.json continues anchoring the published v3.0 9-volume
        # GitHub Release assets until bilingual_release / v4 PDF publication.
        pdf_schema = str(data.get("schema_version") or "").strip()
        if (
            book_manifest.get("workflow_stage") == "zh_rewrite"
            and is_v4_active(book_manifest)
            and delivery_mode == "release-manifest"
            and pdf_schema.startswith("3.")
        ):
            v3_pdf_vols = (v3_architecture(book_manifest) or {}).get("pdf_volumes")
            if isinstance(v3_pdf_vols, dict) and v3_pdf_vols:
                expected_vols = list(v3_pdf_vols.keys())
        missing_pairs = [
            f"{lang}:{vkey}"
            for lang in ("zh", "en")
            for vkey in expected_vols
            if (lang, vkey) not in covered_pairs
        ]
        if missing_pairs:
            errors.append(
                f"Staged dist/PDF_MANIFEST.json missing expected volume entries: {missing_pairs}"
            )


def check_bundle(directory: Path, *, check_size: bool = True) -> int:
    from scripts.quality_check import check_legacy_redirects

    errors: list[str] = []
    for site in ("site", "site_en"):
        site_dir = directory / site
        check_legacy_redirects(site_dir, errors, english=site == "site_en")
        if (site_dir / "architectures.html").is_file():
            for req_asset in ("assets/architectures_app.js", "assets/architectures_data.js"):
                if not (site_dir / req_asset).is_file():
                    errors.append(f"Missing required staged architecture asset: {site}/{req_asset}")
            if not (directory / "schema" / "architectures_ssot.json").is_file():
                errors.append("Missing required staged SSOT file: schema/architectures_ssot.json")

    manifest_path = directory / "scripts" / "book_manifest.json"
    if manifest_path.is_file():
        try:
            book_manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            errors.append(f"Invalid staged scripts/book_manifest.json: {exc}")
            book_manifest = None
        for rel_dir in ("ecosystem", "docs/extensions"):
            target_dir = directory / rel_dir
            if not target_dir.is_dir() or not any(p.is_file() for p in target_dir.glob("*.md")):
                errors.append(f"Missing required staged markdown directory or files: {rel_dir}/*.md")
        _validate_staged_pdf_manifest(directory, errors, book_manifest=book_manifest)
    else:
        for rel_dir in ("ecosystem", "docs/extensions"):
            target_dir = directory / rel_dir
            if target_dir.is_dir() and not any(p.is_file() for p in target_dir.glob("*.md")):
                errors.append(f"Staged directory has no markdown files: {rel_dir}/*.md")
        if (directory / "dist" / "PDF_MANIFEST.json").is_file():
            _validate_staged_pdf_manifest(directory, errors, book_manifest=None)

    if errors:
        raise ValueError("\n".join(errors))
    if check_size:
        check_bundle_size(directory)
    return check_links(directory)


def _load_staged_architecture_anchors(root: Path) -> set[str]:
    """Return valid dynamic SPA fragment anchors for architectures.html from staged SSOT."""
    arch_ssot = root / "schema" / "architectures_ssot.json"
    if not arch_ssot.is_file():
        return set()
    try:
        data = json.loads(arch_ssot.read_text(encoding="utf-8"))
    except Exception:
        return set()
    anchors: set[str] = set()
    for ex in data.get("exhibits") or []:
        if not isinstance(ex, dict):
            continue
        eid = str(ex.get("id") or "").strip()
        if eid:
            anchors.add(eid)
            anchors.add(eid if eid.lower().startswith("arch-") else f"arch-{eid}")
            if not eid.lower().startswith("arch-"):
                anchors.add(f"arch-{eid}")
    for cat in data.get("categories") or []:
        if isinstance(cat, dict):
            cid = str(cat.get("id") or "").strip()
            if cid:
                anchors.add(f"cat-{cid}")
    return anchors


def check_links(directory: Path) -> int:
    """Verify all HTML references, including fragments and fallback redirects."""
    root = directory.resolve(strict=True)
    pages = {f: Links(f.read_text(encoding="utf-8")) for f in root.rglob("*.html")}
    if root / "index.html" not in pages:
        raise ValueError("Missing bundle index.html")
    arch_dynamic_anchors = _load_staged_architecture_anchors(root)
    failures = []
    count = 0
    for f, page in pages.items():
        for line, raw in page.refs:
            url = urlsplit(raw)
            path = unquote(url.path)
            if url.netloc:
                if url.hostname != "nanless.github.io" or not path.startswith(PREFIX):
                    continue
            elif url.scheme:
                if url.scheme == "file":
                    failures.append(f"{f.relative_to(root)}:{line}: local file URI {raw}")
                continue
            if path.startswith(PREFIX):
                target = root / path[len(PREFIX):]
            elif path.startswith("/"):
                failures.append(f"{f.relative_to(root)}:{line}: outside Pages project prefix: {raw}")
                continue
            else:
                target = f.parent / path if path else f
            target = target.resolve()
            if target.is_dir():
                target = target / "index.html"
            count += 1
            frag = unquote(url.fragment)
            if not target.is_relative_to(root) or not target.is_file():
                reason = "missing or outside bundle"
            elif frag and target in pages and frag not in pages[target].ids:
                if target.name == "architectures.html" and frag in arch_dynamic_anchors:
                    continue
                reason = "missing anchor"
            else:
                continue
            failures.append(f"{f.relative_to(root)}:{line}: {reason}: {raw}")
    if failures:
        raise ValueError("\n".join(failures))
    return count


def guide_links(html: str) -> str:
    """Link rendered guides, including links from a handbook one level deeper."""
    for stem in GUIDES:
        html = re.sub(r'(href="(?:(?:\.\./)*docs/)?' + re.escape(stem) + r')\.md(?=["?#])',
                      r'\1.html', html)
    return html


def rewrite_guide_body(body: str) -> str:
    """Rewrite relative chapter/handbook links and inject the English anchor in rendered guides."""
    body = re.sub(r'href="\.\./chapters/00_overview\.md(?=["#])', 'href="../site/00_overview.html', body)
    body = re.sub(r'href="\.\./chapters/([^"#]+)\.md', r'href="../site/\1.html', body)
    body = re.sub(r'href="\.\./codes/chapters/ch00/research/README\.md(?=["#])',
                  'href="../site/research/index.html', body)
    body = re.sub(r'href="\.\./codes/chapters/ch00/research/([^"#]+)\.md',
                  r'href="../site/research/\1.html', body)
    body = re.sub(r'href="\.\./chapters_en/00_overview\.md(?=["#])', 'href="../site_en/00_overview.html', body)
    body = re.sub(r'href="\.\./chapters_en/([^"#]+)\.md', r'href="../site_en/\1.html', body)
    body = re.sub(r'href="\.\./codes/chapters/ch00/research_en/README\.md(?=["#])',
                  'href="../site_en/research/index.html', body)
    body = re.sub(r'href="\.\./codes/chapters/ch00/research_en/([^"#]+)\.md',
                  r'href="../site_en/research/\1.html', body)
    return body.replace("<h2>English</h2>", '<h2 id="english">English</h2>')


def _load_static_evidence_rows(base_dir: Path) -> list[list[str]]:
    """Load static evidence metadata rows without strict 1.x line-text assertions (v2 fallback)."""
    rows: list[list[str]] = []
    titles_path = base_dir / "reports" / "reference_titles.json"
    titles: dict[str, str] = (
        json.loads(titles_path.read_text(encoding="utf-8")) if titles_path.is_file() else {}
    )

    claims_path = base_dir / "reports" / "claim_readings.json"
    if claims_path.is_file():
        claims_data = json.loads(claims_path.read_text(encoding="utf-8"))
        for item in claims_data.get("claims") or []:
            if not isinstance(item, dict):
                continue
            cid = str(item.get("id") or "").strip()
            ref = str(item.get("reference") or "").strip()
            title = " · ".join(filter(None, [cid, ref]))
            review = str(item.get("review") or "static_metadata")
            statement = str(item.get("statement") or "")
            boundary = str(item.get("boundary") or "")
            source = str(item.get("source") or "")
            locator = str(item.get("locator") or "")
            doc_id = str(item.get("document") or "")
            rows.append(["claim", title, f"{review} (v2 static)", statement, boundary, source, locator, doc_id])

    papers_path = base_dir / "reports" / "paper_readings.tsv"
    if papers_path.is_file():
        with papers_path.open("r", encoding="utf-8", newline="") as fh:
            for rec in csv.DictReader(fh, delimiter="\t"):
                ref = str(rec.get("reference") or "").strip()
                base_ref = re.sub(r"v\d+$", "", ref)
                paper_title = titles.get(base_ref) or titles.get(ref) or ""
                label = f"{ref} · {paper_title}" if paper_title else ref
                status = (
                    "原稿 / at review: "
                    + str(rec.get("verdict_at_review") or "")
                    + " · "
                    + str(rec.get("passage") or "")
                ).strip(" ·")
                loc = " · ".join(filter(None, [str(rec.get("zh") or ""), str(rec.get("en") or "")]))
                rows.append([
                    "paper",
                    label,
                    status,
                    str(rec.get("claim") or ""),
                    str(rec.get("boundary") or ""),
                    str(rec.get("source") or ""),
                    str(rec.get("locator") or ""),
                    loc,
                ])

    catalog_path = base_dir / "reports" / "catalog_readings.tsv"
    if catalog_path.is_file():
        with catalog_path.open("r", encoding="utf-8", newline="") as fh:
            for rec in csv.DictReader(fh, delimiter="\t"):
                key = str(rec.get("id") or rec.get("key") or "").strip()
                name = str(rec.get("name") or "").strip()
                loc = " · ".join(filter(None, [str(rec.get("zh") or ""), str(rec.get("en") or "")]))
                rows.append([
                    "catalog",
                    " · ".join(filter(None, [key, name])),
                    str(rec.get("scope") or ""),
                    str(rec.get("finding") or ""),
                    "",
                    str(rec.get("source") or ""),
                    str(rec.get("locator") or ""),
                    loc,
                ])

    return rows


def render_guide_html(
    stem: str,
    *,
    base_dir: Path = ROOT,
    strict_evidence_search: bool = True,
) -> str:
    """Render one of the 8 docs/*.md guides into standalone HTML (shared by stage_pages and serve_site)."""
    if stem not in GUIDES:
        raise KeyError(f"Unknown guide stem: {stem}")
    language, title = GUIDES[stem]
    from scripts.build_site import SITE_CSS, enhance_tables, render_markdown

    md_path = base_dir / "docs" / f"{stem}.md"
    body = render_markdown(md_path.read_text(encoding="utf-8"))
    body = enhance_tables(rewrite_guide_body(body), english=(language == "en"))
    if stem == "evidence-review":
        from scripts.evidence_search import index_rows, render_search
        modern_arch_enabled = False
        active_edition = "3.0"
        manifest_path = base_dir / "scripts" / "book_manifest.json"
        if manifest_path.is_file():
            try:
                manifest_data = json.loads(manifest_path.read_text(encoding="utf-8"))
                v4_arch = manifest_data.get("v4_architecture")
                v3_arch = manifest_data.get("v3_architecture")
                v2_arch = manifest_data.get("v2_architecture")
                if isinstance(v4_arch, dict) and v4_arch.get("active") is True:
                    modern_arch_enabled = True
                    active_edition = str(v4_arch.get("edition") or "4.0").strip() or "4.0"
                elif isinstance(v3_arch, dict) and v3_arch.get("active", True):
                    modern_arch_enabled = True
                    active_edition = str(v3_arch.get("edition") or "3.0").strip() or "3.0"
                elif isinstance(v2_arch, dict) and v2_arch:
                    modern_arch_enabled = True
                    active_edition = str(v2_arch.get("edition") or "2.0").strip() or "2.0"
            except Exception:
                modern_arch_enabled = False
        edition_tag = active_edition if active_edition.lower().startswith("v") else f"v{active_edition}"
        try:
            body = render_search(index_rows()) + body
        except ValueError as exc:
            if not strict_evidence_search or modern_arch_enabled:
                fallback_rows = _load_static_evidence_rows(base_dir)
                notice = (
                    '<aside class="callout callout-note" role="note">'
                    f'<p><strong>{html_escape(edition_tag)} 溯源说明 / {html_escape(edition_tag)} Provenance Notice：</strong>'
                    f'当前站点采用 {html_escape(edition_tag)} 架构重构版，正文结构与行号已全面更新；1.x 历史 '
                    '<code>reports/claim_readings.json</code> 逐行文本锚点存在漂移，本页已自动切换为静态元数据检索模式，'
                    '完整展示 <code>reports/claim_readings.json</code>、<code>reports/paper_readings.tsv</code> 与 '
                    '<code>reports/catalog_readings.tsv</code> 中的原始溯源记录。</p>'
                    f'<p lang="en">Running in {html_escape(edition_tag)} static-metadata fallback mode ({html_escape(str(exc))}).</p>'
                    '</aside>'
                )
                body = notice + render_search(fallback_rows) + body
            else:
                raise
    return (
        f'<!doctype html><html lang="{language}"><head><meta charset="utf-8">'
        '<meta name="viewport" content="width=device-width,initial-scale=1">'
        f'<title>{title}</title>' + THEME_INIT_SCRIPT
        + '<style>' + SITE_CSS + GUIDE_CHROME_CSS + '</style>'
        '<script>window.MathJax={tex:{inlineMath:[["$","$"]],displayMath:[["$$","$$"]]}}</script>'
        '<script defer src="../scripts/vendor/mathjax-3.2.2/tex-svg.js"></script></head><body>'
        + (GUIDE_TOPBAR_HTML_EN if language == "en" else GUIDE_TOPBAR_HTML)
        + '<main class="main">' + guide_links(body) + '</main>'
        + GUIDE_THEME_TOGGLE_SCRIPT
        + '</body></html>'
    )


def stage(directory: Path) -> None:
    if directory.exists() and any(directory.iterdir()):
        raise ValueError(f"Choose an empty staging directory: {directory}")
    directory.mkdir(parents=True, exist_ok=True)
    for item in ("site", "site_en", "figures", "figures_en", "scripts/vendor/mathjax-3.2.2"):
        shutil.copytree(ROOT / item, directory / item)
    patterns = (
        "requirements.txt", "THIRD_PARTY.md", "LICENSE", "LICENSE-DOCS",
        "AGENTS.md", "AGENTS_EN.md", "docs/README.md",
        *(f"docs/{stem}.md" for stem in GUIDES),
        "scripts/review_evidence.py", "scripts/paper_readings.py", "scripts/benchmark_evidence.py",
        "scripts/review_benchmark_cells.py", "scripts/verify_arxiv_ids.py",
        "reports/catalog_readings.tsv", "reports/benchmark_sources.json",
        "reports/benchmark_followup.tsv", "reports/reference_titles.json", "reports/paper_readings.tsv",
        "reports/claim_readings.json", "reports/upstream_readings.json",
        "reports/bilingual_readings.json", "reports/bilingual_conditions.tsv",
        "reports/quant_part1_data.json", "reports/quant_part2_data.json",
        "reports/carbon_phase2_chapter_mapping_2026-12-21.json",
        "reports/phase2_conservation_baseline_2996be9.json",
        "reports/phase2_conservation_batch2.json", "reports/phase2_conservation_batch3.json",
        "reports/phase2_conservation_batch5.json",
        "reports/phase2_batch2_approved_deltas.json", "reports/phase2_batch3_approved_deltas.json",
        "reports/phase2_batch5_approved_deltas.json",
        "scripts/__init__.py", "scripts/learning_path.py", "scripts/listening_panel.py",
        "scripts/audit_audio_inventory.py", "scripts/replay_duplex.py", "reports/replay_duplex.json",
        "assets/audio/audio_peaks.json",
        "assets/audio/real_voice/MANIFEST.json", "assets/audio/real_voice/downloaded/*.wav",
        "assets/audio/v2/MANIFEST_V2.json", "assets/audio/v2/README*.md",
        "assets/audio/v2/hero/*.wav", "assets/audio/v2/scenes/*.wav",
        "assets/audio/real_voice/downloaded/*.json", "assets/readme/*.svg", "assets/readme/course-intro*.html",
        "assets/readme/lab/*.html", "assets/readme/lab/*.css", "assets/readme/lab/*.js",
        "assets/readme/lab/*.mjs", "assets/readme/lab/README*.md",
        "dist/PDF_MANIFEST.json", "scripts/book_manifest.json", "scripts/omni_lab.py", "scripts/README*.md",
        # The publication gate needs a source checkout. Keep the reader's lint
        # command self-contained, including both helpers and the package marker.
        "scripts/style_lint.py", "scripts/build_markdown_helpers.py", "scripts/shared_content_render.py", "scripts/manifest_utils.py",
        "scripts/site_search.py", "scripts/legacy_redirects.json", "scripts/legacy_redirects.py",
        "schema/symbols_ssot.json", "schema/glossary_ssot.json", "schema/architectures_ssot.json",
        "schema/counts_ssot.json", "schema/datasets_benchmarks_ssot.json",
        "schema/arxiv_verified_allowlist.json", "schema/exercise_registry_v3.json",
        "docs/maintainers/denylist-and-governance.md",
        "figures/papers/MANIFEST.json",
        "assets/audio/real_bench/MANIFEST_REAL.json",
        "assets/audio/real_bench/audio_peaks_opus.json",
        "ecosystem/*.md",
        "docs/extensions/*.md",
        "exercises/*.md", "exercises_en/*.md",
        "codes/__init__.py", "reports/snapshots/2026-12.json",
        "codes/kernels/README*.md", "codes/kernels/**/*.py",
        "codes/omni_mini/*.py",
        "codes/recipes/README*.md", "codes/recipes/*.py",
        "codes/toys/README*.md", "codes/toys/__init__.py", "codes/toys/toy*.py",
        "workshops/README*.md", "workshops/__init__.py", "workshops/conftest.py",
        "workshops/*/__init__.py", "workshops/*/*/*.py", "workshops/*/*/*.yaml",
        "codes/chapters/README*.md", "codes/chapters/ch00/SOURCES.lock.json",
        "codes/chapters/ch00/COVERAGE*.md", "codes/chapters/ch00/THIRD_PARTY*.md",
        "codes/chapters/ch00/upstream/README*.md", "codes/chapters/**/*.py",
        "codes/chapters/ch*/audio/*.wav", "codes/chapters/ch*/audio/MANIFEST.json",
        "codes/chapters/*/reports/*.json",
    )
    for pattern in patterns:
        sources = [p for p in ROOT.glob(pattern) if not {"__pycache__", "_downloads"}.intersection(p.parts)]
        if not sources:
            raise ValueError(f"Missing required publication input {pattern}")
        for source in sources:
            dest = directory / source.relative_to(ROOT)
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source, dest)

    # Dynamic conditional copies kept outside the static `patterns` tuple so AST
    # guards remain deterministic across both `local` and `release-manifest` modes.
    book_manifest = json.loads((directory / "scripts/book_manifest.json").read_text(encoding="utf-8"))
    if pdf_delivery_mode(book_manifest) == "local":
        local_pdfs = sorted(
            p for p in ROOT.glob("dist/omni-lm-tutorial*.pdf")
            if p.is_file() and not {"__pycache__", "_downloads"}.intersection(p.parts)
        )
        if not local_pdfs:
            raise ValueError("Missing required local PDF assets matching dist/omni-lm-tutorial*.pdf")
        for source in local_pdfs:
            dest = directory / source.relative_to(ROOT)
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source, dest)

    dynamic_asset_specs = (
        ("figures/papers/**/*", True),
        ("assets/audio/real_bench/**/*.ogg", False),
        ("assets/audio/v4_real/**/*", False),
        ("assets/annotations/specimens/**/*", False),
        ("assets/configs/specimens/**/*", False),
        ("assets/eval_recipes/**/*", False),
    )
    for rel_glob, require_nonempty in dynamic_asset_specs:
        for source in sorted(ROOT.glob(rel_glob)):
            if not source.is_file() or {"__pycache__", "_downloads"}.intersection(source.parts):
                continue
            if require_nonempty and source.stat().st_size <= 0:
                continue
            dest = directory / source.relative_to(ROOT)
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source, dest)

    optional_patterns = (
        "workshops/*/*/*.md",
        "workshops/*/README*.md",
        "workshops/*/pyproject.toml",
        "assets/audio/real_bench/README*.md",
    )
    for pattern in optional_patterns:
        for source in ROOT.glob(pattern):
            if {"__pycache__", "_downloads"}.intersection(source.parts) or not source.is_file():
                continue
            dest = directory / source.relative_to(ROOT)
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source, dest)

    # Generate lightweight index.html landing pages for staged workshop directories
    # and assets/audio/real_voice/downloaded/ so directory links resolve cleanly on Pages.
    dir_indexes: list[tuple[Path, str, str]] = []
    ws_root = directory / "workshops"
    if ws_root.is_dir():
        for ws_dir in sorted(p for p in ws_root.iterdir() if p.is_dir() and re.match(r"^\d{2}_", p.name)):
            dir_indexes.append(
                (
                    ws_dir,
                    f"workshops/{ws_dir.name}/",
                    '<a href="../README.md">workshops/README.md</a> · '
                    '<a href="../../site/research/05_exercises_audio_and_labs.html">HB-05 手册</a> · '
                    '<a href="../../site/index.html">中文课程站</a> · '
                    '<a href="../../site_en/index.html">English Site</a>',
                )
            )
    dl_audio_dir = directory / "assets" / "audio" / "real_voice" / "downloaded"
    if dl_audio_dir.is_dir():
        dir_indexes.append(
            (
                dl_audio_dir,
                "assets/audio/real_voice/downloaded/",
                '<a href="../MANIFEST.json">MANIFEST.json</a> · '
                '<a href="../../../../site/index.html">中文课程站</a> · '
                '<a href="../../../../site_en/index.html">English Site</a>',
            )
        )
    reports_dir = directory / "reports"
    if reports_dir.is_dir():
        dir_indexes.append(
            (
                reports_dir,
                "reports/",
                '<a href="../docs/evidence-review.html">证据台账导航</a> · '
                '<a href="../site/index.html">中文课程站</a> · '
                '<a href="../site_en/index.html">English Site</a>',
            )
        )
    for target_dir, rel_label, nav_links in dir_indexes:
        files = sorted(
            p.relative_to(target_dir).as_posix()
            for p in target_dir.rglob("*")
            if p.is_file() and p.name != "index.html"
        )
        items_html = "".join(
            f'<li><a href="{html_escape(rel, quote=True)}"><code>{html_escape(rel)}</code></a></li>'
            for rel in files
        )
        dir_index = (
            f'<!doctype html><html lang="zh-CN"><head><meta charset="utf-8">'
            f'<meta name="viewport" content="width=device-width,initial-scale=1">'
            f'<title>{html_escape(rel_label)}</title>'
            + THEME_INIT_SCRIPT
            + '<style>body{font-family:system-ui,-apple-system,sans-serif;max-width:780px;margin:2rem auto;padding:0 1.25rem;line-height:1.6;}'
            'a{color:#1C4A86;}html[data-theme="dark"] body{background:#101419;color:#EAE6DC;}'
            'html[data-theme="dark"] a{color:#79AEF2;}</style></head><body>'
            f'<h1><code>{html_escape(rel_label)}</code></h1>'
            f'<p>{nav_links}</p>'
            f'<ul>{items_html}</ul></body></html>'
        )
        (target_dir / "index.html").write_text(dir_index, encoding="utf-8")

    # The offline review commands need the authored Markdown at its original line numbers.
    manifest = json.loads((directory / "scripts/book_manifest.json").read_text(encoding="utf-8"))
    for name, root in (("chapters", "chapters"), ("research_handbooks", "codes/chapters/ch00/research")):
        for doc in manifest[name]:
            if Path(doc["file"]).name != doc["file"] or not doc["file"].endswith(".md"):
                raise ValueError(f"Invalid reading path: {doc['file']}")
            for suffix in ("", "_en"):
                relative = Path(root + suffix) / doc["file"]
                (directory / relative).parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(ROOT / relative, directory / relative)

    # Ship only declared recordings. Other local audio and panel responses stay private.
    audio = Path("assets/audio/real_voice")
    manifest = json.loads((directory / audio / "MANIFEST.json").read_text(encoding="utf-8"))
    for clip in manifest["clips"]:
        name = clip["file"]
        if not re.fullmatch(r"rv_\d{3}_\d+\.wav", name) or (ROOT / audio / name).is_symlink():
            raise ValueError(f"Invalid recording path: {name}")
        shutil.copy2(ROOT / audio / name, directory / audio / name)

    # Keep Markdown sources alongside the readable, fully local lesson pages.
    for stem in GUIDES:
        (directory / "docs" / f"{stem}.html").write_text(
            render_guide_html(stem, base_dir=directory), encoding="utf-8"
        )
    for site in ("site", "site_en"):
        ex_dir = "exercises_en" if site == "site_en" else "exercises"
        for f in (directory / site).rglob("*.html"):
            data = f.read_text(encoding="utf-8")
            rendered = guide_links(data)
            if f.parent == directory / site and f.name.startswith("ex"):
                rendered = re.sub(
                    r'href="README\.md(?=["?#])',
                    f'href="../{ex_dir}/README.md',
                    rendered,
                )
            if data != rendered:
                f.write_text(rendered, encoding="utf-8")
    (directory / "index.html").write_text(ROOT_INDEX_HTML, encoding="utf-8")
    check_bundle_size(directory)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, nargs="?", default=ROOT / "_pages")
    parser.add_argument("--check", action="store_true", help="Inspect an already staged bundle")
    args = parser.parse_args()
    try:
        if not args.check:
            stage(args.directory)
        link_count = check_bundle(args.directory, check_size=args.check)
        total_bytes = bundle_size_bytes(args.directory)
    except ValueError as exc:
        print(f"[ERROR] {exc}", file=sys.stderr)
        raise SystemExit(1) from exc
    print(
        f"Verified {link_count} local links inside {args.directory} "
        f"({total_bytes / (1024 * 1024):.2f} MiB / {total_bytes} bytes)"
    )
