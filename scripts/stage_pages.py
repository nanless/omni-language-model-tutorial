"""Stage the course exactly as published and verify local links inside the bundle."""
from __future__ import annotations

import argparse
from html.parser import HTMLParser
from pathlib import Path
import re
import shutil
import sys
from urllib.parse import unquote, urlsplit

ROOT = Path(__file__).resolve().parents[1]
PREFIX = "/omni-language-model-tutorial/"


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


def stage(directory: Path) -> None:
    if directory.exists() and any(directory.iterdir()):
        raise ValueError(f"Choose an empty staging directory: {directory}")
    directory.mkdir(parents=True, exist_ok=True)
    for item in ("site", "site_en", "figures", "figures_en", "scripts/vendor/mathjax-3.2.2"):
        shutil.copytree(ROOT / item, directory / item)
    patterns = (
        "requirements.txt", "THIRD_PARTY.md", "docs/glossary.md", "docs/source-authority.md", "docs/audio-listening.md",
        "assets/audio/real_voice/MANIFEST.json", "assets/readme/*.svg", "assets/readme/course-intro*.html",
        "assets/readme/lab/*.html", "assets/readme/lab/*.mjs", "assets/readme/lab/README*.md",
        "dist/omni-lm-tutorial*.pdf", "scripts/book_manifest.json", "scripts/README*.md",
        "scripts/quality_check.py", "scripts/style_lint.py", "reports/snapshots/2026-12.json",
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

    # Pages serves uploaded Markdown as a file. Render the bilingual glossary
    # for chapter fragments while preserving its canonical source alongside it.
    sys.path.insert(0, str(ROOT))
    from scripts.build_site import SITE_CSS, render_markdown
    glossary = render_markdown((ROOT / "docs/glossary.md").read_text(encoding="utf-8"))
    glossary = re.sub(r'href="\.\./chapters/([^"#]+)\.md', r'href="../site/\1.html', glossary)
    (directory / "docs/glossary.html").write_text(
        '<!doctype html><html lang="zh-CN"><meta charset="utf-8">'
        '<meta name="viewport" content="width=device-width,initial-scale=1">'
        '<title>术语表 · Glossary</title><style>' + SITE_CSS + '</style>'
        '<script>window.MathJax={tex:{inlineMath:[["$","$"]]}}</script>'
        '<script defer src="../scripts/vendor/mathjax-3.2.2/tex-svg.js"></script>'
        '<main class="main">' + glossary + '</main></html>', encoding="utf-8")
    for site in ("site", "site_en"):
        for f in (directory / site).rglob("*.html"):
            data = f.read_text(encoding="utf-8")
            rendered = data.replace('href="../docs/glossary.md', 'href="../docs/glossary.html')
            if data != rendered:
                f.write_text(rendered, encoding="utf-8")
    (directory / "index.html").write_text(
        '<!doctype html><html lang="zh-CN"><meta charset="utf-8">'
        '<meta name="viewport" content="width=device-width,initial-scale=1">'
        '<meta http-equiv="refresh" content="0; url=./site/"><title>全模态与语音语言模型教程</title>'
        '<p><a href="./site/">进入中文课程站</a> · <a href="./site_en/">English Course Site</a></p></html>',
        encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, nargs="?", default=ROOT / "_pages")
    parser.add_argument("--check", action="store_true", help="Inspect an already staged bundle")
    args = parser.parse_args()
    if not args.check:
        stage(args.directory)
    print(f"Verified {check_bundle(args.directory)} local links inside {args.directory}")
