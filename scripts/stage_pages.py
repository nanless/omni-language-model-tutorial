"""Stage the course exactly as published and verify local links inside the bundle."""
from __future__ import annotations

import argparse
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

from scripts.site_shell import GITHUB_REPO_URL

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
    '<a href="./site/glossary.html">交互术语词典</a>'
    '<a href="./site/ecosystem.html">生态图谱与成本看板</a>'
    '<a href="./site_en/glossary.html">EN Glossary</a>'
    '<a href="./site_en/ecosystem.html">EN Ecosystem</a>'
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


def check_bundle(directory: Path) -> int:
    from scripts.quality_check import check_legacy_redirects

    errors: list[str] = []
    for site in ("site", "site_en"):
        check_legacy_redirects(directory / site, errors, english=site == "site_en")
    if errors:
        raise ValueError("\n".join(errors))
    return check_links(directory)


def check_links(directory: Path) -> int:
    """Verify all HTML references, including fragments and fallback redirects."""
    root = directory.resolve(strict=True)
    pages = {f: Links(f.read_text(encoding="utf-8")) for f in root.rglob("*.html")}
    if root / "index.html" not in pages:
        raise ValueError("Missing bundle index.html")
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
            if not target.is_relative_to(root) or not target.is_file():
                reason = "missing or outside bundle"
            elif url.fragment and target in pages and unquote(url.fragment) not in pages[target].ids:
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
    body = re.sub(r'href="\.\./chapters/00_overview\.md(?=["#])', 'href="../site/index.html', body)
    body = re.sub(r'href="\.\./chapters/([^"#]+)\.md', r'href="../site/\1.html', body)
    body = re.sub(r'href="\.\./codes/chapters/ch00/research/README\.md(?=["#])',
                  'href="../site/research/index.html', body)
    body = re.sub(r'href="\.\./codes/chapters/ch00/research/([^"#]+)\.md',
                  r'href="../site/research/\1.html', body)
    body = re.sub(r'href="\.\./chapters_en/00_overview\.md(?=["#])', 'href="../site_en/index.html', body)
    body = re.sub(r'href="\.\./chapters_en/([^"#]+)\.md', r'href="../site_en/\1.html', body)
    body = re.sub(r'href="\.\./codes/chapters/ch00/research_en/README\.md(?=["#])',
                  'href="../site_en/research/index.html', body)
    body = re.sub(r'href="\.\./codes/chapters/ch00/research_en/([^"#]+)\.md',
                  r'href="../site_en/research/\1.html', body)
    return body.replace("<h2>English</h2>", '<h2 id="english">English</h2>')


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
        if strict_evidence_search:
            body = render_search(index_rows()) + body
        else:
            try:
                body = render_search(index_rows()) + body
            except Exception:
                pass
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
        *(f"docs/{stem}.md" for stem in GUIDES),
        "scripts/review_evidence.py", "scripts/paper_readings.py", "scripts/benchmark_evidence.py",
        "scripts/review_benchmark_cells.py", "reports/catalog_readings.tsv", "reports/benchmark_sources.json",
        "reports/benchmark_followup.tsv", "reports/reference_titles.json", "reports/paper_readings.tsv",
        "reports/claim_readings.json", "reports/upstream_readings.json",
        "scripts/__init__.py", "scripts/learning_path.py", "scripts/listening_panel.py",
        "scripts/audit_audio_inventory.py", "scripts/replay_duplex.py", "reports/replay_duplex.json",
        "assets/audio/audio_peaks.json",
        "assets/audio/real_voice/MANIFEST.json", "assets/audio/real_voice/downloaded/*.wav",
        "assets/audio/v2/MANIFEST_V2.json", "assets/audio/v2/hero/*.wav", "assets/audio/v2/scenes/*.wav",
        "assets/audio/real_voice/downloaded/*.json", "assets/readme/*.svg", "assets/readme/course-intro*.html",
        "assets/readme/lab/*.html", "assets/readme/lab/*.css", "assets/readme/lab/*.js",
        "assets/readme/lab/*.mjs", "assets/readme/lab/README*.md",
        "dist/omni-lm-tutorial*.pdf", "scripts/book_manifest.json", "scripts/omni_lab.py", "scripts/README*.md",
        # The publication gate needs a source checkout. Keep the reader's lint
        # command self-contained, including both helpers and the package marker.
        "scripts/style_lint.py", "scripts/build_markdown_helpers.py", "scripts/shared_content_render.py", "scripts/manifest_utils.py",
        "scripts/site_search.py", "scripts/legacy_redirects.json", "scripts/legacy_redirects.py",
        "codes/__init__.py", "reports/snapshots/2026-12.json",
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
        for f in (directory / site).rglob("*.html"):
            data = f.read_text(encoding="utf-8")
            rendered = guide_links(data)
            if data != rendered:
                f.write_text(rendered, encoding="utf-8")
    (directory / "index.html").write_text(ROOT_INDEX_HTML, encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, nargs="?", default=ROOT / "_pages")
    parser.add_argument("--check", action="store_true", help="Inspect an already staged bundle")
    args = parser.parse_args()
    if not args.check:
        stage(args.directory)
    print(f"Verified {check_bundle(args.directory)} local links inside {args.directory}")
