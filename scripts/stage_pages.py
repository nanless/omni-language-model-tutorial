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

PREFIX = "/omni-language-model-tutorial/"
GUIDES = {
    "glossary": ("zh-CN", "术语表 · Glossary"),
    "learning-path": ("zh-CN", "四站练习"),
    "learning-path-en": ("en", "Four checkpoints"),
    "audio-listening": ("zh-CN", "试听与配对盲听"),
    "evidence-review": ("zh-CN", "查找原始依据 · Source finder"),
    "replay-duplex": ("zh-CN", "双工音频回放"),
}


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


def stage(directory: Path) -> None:
    if directory.exists() and any(directory.iterdir()):
        raise ValueError(f"Choose an empty staging directory: {directory}")
    directory.mkdir(parents=True, exist_ok=True)
    for item in ("site", "site_en", "figures", "figures_en", "scripts/vendor/mathjax-3.2.2"):
        shutil.copytree(ROOT / item, directory / item)
    patterns = (
        "requirements.txt", "THIRD_PARTY.md", "LICENSE", "LICENSE-DOCS", "docs/source-authority.md",
        *(f"docs/{stem}.md" for stem in GUIDES),
        "scripts/review_evidence.py", "scripts/paper_readings.py", "scripts/benchmark_evidence.py",
        "scripts/review_benchmark_cells.py", "reports/catalog_readings.tsv", "reports/benchmark_sources.json",
        "reports/benchmark_followup.tsv", "reports/reference_titles.json", "reports/paper_readings.tsv",
        "reports/claim_readings.json", "reports/upstream_readings.json", "docs/benchmark-sources.md",
        "scripts/__init__.py", "scripts/learning_path.py", "scripts/listening_panel.py",
        "scripts/audit_audio_inventory.py", "scripts/replay_duplex.py", "reports/replay_duplex.json",
        "assets/audio/real_voice/MANIFEST.json", "assets/audio/real_voice/downloaded/*.wav",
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
    from scripts.build_site import SITE_CSS, render_markdown
    for stem, (language, title) in GUIDES.items():
        body = render_markdown((directory / "docs" / (stem + ".md")).read_text(encoding="utf-8"))
        body = rewrite_guide_body(body)
        if stem == "evidence-review":
            from scripts.evidence_search import index_rows, render_search
            body = render_search(index_rows()) + body
        (directory / "docs" / (stem + ".html")).write_text(
            f'<!doctype html><html lang="{language}"><meta charset="utf-8">'
            '<meta name="viewport" content="width=device-width,initial-scale=1">'
            f'<title>{title}</title><style>' + SITE_CSS + '</style>'
            '<script>window.MathJax={tex:{inlineMath:[["$","$"]]}}</script>'
            '<script defer src="../scripts/vendor/mathjax-3.2.2/tex-svg.js"></script>'
            '<main class="main">' + guide_links(body) + '</main></html>', encoding="utf-8")
    for site in ("site", "site_en"):
        for f in (directory / site).rglob("*.html"):
            data = f.read_text(encoding="utf-8")
            rendered = guide_links(data)
            if data != rendered:
                f.write_text(rendered, encoding="utf-8")
    (directory / "index.html").write_text(
        '<!doctype html><html lang="zh-CN"><meta charset="utf-8">'
        '<meta name="viewport" content="width=device-width,initial-scale=1">'
        '<meta http-equiv="refresh" content="0; url=./site/index.html"><title>全模态与语音语言模型教程</title>'
        '<p><a href="./site/index.html">进入中文课程站</a> · <a href="./site_en/index.html">English Course Site</a></p></html>',
        encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, nargs="?", default=ROOT / "_pages")
    parser.add_argument("--check", action="store_true", help="Inspect an already staged bundle")
    args = parser.parse_args()
    if not args.check:
        stage(args.directory)
    print(f"Verified {check_bundle(args.directory)} local links inside {args.directory}")
