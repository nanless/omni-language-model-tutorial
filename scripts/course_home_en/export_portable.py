#!/usr/bin/env python3
"""Export the standalone portable English course introduction HTML from course_home_en sources.

Usage:
    python3 scripts/course_home_en/export_portable.py          # Export assets/readme/course-intro-en.html
    python3 scripts/course_home_en/export_portable.py --check  # Read-only byte-exact + zero-CJK verification
"""
from __future__ import annotations

import argparse
from html import escape
import json
from pathlib import Path
import re
import sys
from urllib.parse import unquote, urlsplit

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from scripts.stage_pages import Links

SOURCE = Path(__file__).resolve().parent
DEST = ROOT / "assets" / "readme"
TARGET = DEST / "course-intro-en.html"

REPOSITORY = "https://github.com/nanless/omni-language-model-tutorial"
RELEASES = REPOSITORY + "/releases/latest"
BLOB = REPOSITORY + "/blob/main/"
PAGES = "https://nanless.github.io/omni-language-model-tutorial/"

AUTOPLAY_RE = re.compile(r"<(?:audio|video)\b[^>]*\bautoplay\b", re.I)
RELEASES_DOWNLOAD_RE = re.compile(
    r"^https://github\.com/[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+/releases/download/[^\s\"'<>]+$"
)
AUDIO_PAGES_SRC_RE = re.compile(
    r'<audio\b([^>]*?)\s+src="'
    + re.escape(PAGES)
    + r'((?:codes/chapters|assets/audio)/[^"]+\.(?:wav|ogg))"([^>]*)></audio>',
    re.I,
)
_ROUTE_SUFFIX = r"(?:\?[A-Za-z0-9_=&%.-]+)?(?:#[A-Za-z0-9_-]+)?"
CHAPTER_HTML_RE = re.compile(r"\d{2}[a-z]?_[a-z0-9-]+\.html" + _ROUTE_SUFFIX)
EXERCISE_HTML_RE = re.compile(r"ex\d{2}[a-z]?_[a-z0-9-]+\.html" + _ROUTE_SUFFIX)
RESEARCH_HTML_RE = re.compile(r"research/[A-Za-z0-9_-]+\.html" + _ROUTE_SUFFIX)
ECOSYSTEM_HTML_RE = re.compile(r"ecosystem/[A-Za-z0-9._-]+\.html" + _ROUTE_SUFFIX)
EXTENSION_HTML_RE = re.compile(r"(?:docs/)?extensions/[A-Za-z0-9._-]+\.html" + _ROUTE_SUFFIX)
ELECTIVE_HTML_RE = re.compile(r"elective_[A-Za-z0-9._-]+\.html" + _ROUTE_SUFFIX)
STANDALONE_HTML_RE = re.compile(
    r"(?:glossary|ecosystem|labs|architectures|capstones)\.html" + _ROUTE_SUFFIX
)
CJK_RE = re.compile(r"[\u4e00-\u9fff\u3000-\u303f\uff00-\uffef]")
ALLOWED_LANG_SWITCHER_RE = re.compile(
    r'<a class="course-lang"[^>]*\blang="zh-CN"[^>]*>简体中文</a>'
)


def assert_zero_cjk(name: str, text: str, *, allow_lang_switcher: bool = False) -> None:
    cleaned = ALLOWED_LANG_SWITCHER_RE.sub("", text) if allow_lang_switcher else text
    hits = CJK_RE.findall(cleaned)
    if hits:
        sample = "".join(hits[:16])
        raise ValueError(
            f"Stray CJK characters ({len(hits)}) detected in {name}: {sample!r}"
        )


def _strip_cjk_value(val: object) -> object:
    if isinstance(val, str):
        return CJK_RE.sub("", val).strip()
    if isinstance(val, list):
        return [_strip_cjk_value(item) for item in val]
    if isinstance(val, dict):
        return {k: _strip_cjk_value(v) for k, v in val.items()}
    return val


def _inline_pdf_manifest_script() -> str:
    """Inline sanitized (zero-CJK) dist/PDF_MANIFEST.json as window.OMNI_PDF_MANIFEST."""
    manifest_path = ROOT / "dist" / "PDF_MANIFEST.json"
    if not manifest_path.is_file():
        return ""
    try:
        raw_payload = json.loads(manifest_path.read_text(encoding="utf-8"))
    except Exception:
        return ""
    if not isinstance(raw_payload, dict) or not isinstance(raw_payload.get("volumes"), list):
        return ""
    payload = dict(raw_payload)
    sanitized_vols = []
    for vol in payload.get("volumes") or []:
        if not isinstance(vol, dict):
            continue
        vcopy = dict(vol)
        if str(vcopy.get("lang") or "").lower() != "en":
            slug = str(vcopy.get("slug") or vcopy.get("volume") or "volume").strip().upper()
            fname = str(vcopy.get("file") or "PDF").strip()
            vcopy["title"] = f"{slug} ({fname})"
        else:
            vcopy["title"] = _strip_cjk_value(str(vcopy.get("title") or ""))
        sanitized_vols.append(_strip_cjk_value(vcopy))
    payload = _strip_cjk_value(payload)  # type: ignore[assignment]
    payload["volumes"] = sanitized_vols
    raw = json.dumps(payload, sort_keys=True, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
    escaped = (
        raw.replace("<", "\\u003c")
        .replace(">", "\\u003e")
        .replace("&", "\\u0026")
        .replace("\u2028", "\\u2028")
        .replace("\u2029", "\\u2029")
    )
    return f"<script>window.OMNI_PDF_MANIFEST={escaped};</script>\n"


def validate_fragment_links(template: str) -> None:
    """Ensure every local href/src in scripts/course_home_en/index.html resolves from site_en/."""
    if AUTOPLAY_RE.search(template):
        raise ValueError("Course home EN template must never enable audio/video autoplay")
    site_base = ROOT / "site_en"
    missing: list[str] = []
    ids: dict[Path, set[str]] = {}
    for attr, raw in re.findall(r'(href|src)="([^"]+)"', template):
        if raw.startswith(("http://", "https://", "mailto:", "#")):
            continue
        clean = raw.split("#", 1)[0].split("?", 1)[0]
        resolved = (site_base / clean).resolve()
        frag = unquote(urlsplit(raw).fragment)
        if frag and resolved.is_file() and resolved.suffix == ".html":
            if resolved not in ids:
                ids[resolved] = Links(resolved.read_text(encoding="utf-8")).ids
            if frag not in ids[resolved]:
                missing.append(f'Missing fragment: {raw}')
        if not resolved.exists():
            missing.append(f'{attr}="{raw}" -> {resolved}')
    if missing:
        raise ValueError(
            "Broken relative asset/link in course_home_en/index.html:\n  " + "\n  ".join(missing)
        )


def portable(template: str, css: str, script: str) -> str:
    assert_zero_cjk("course_home_en/index.html", template, allow_lang_switcher=True)
    assert_zero_cjk("course_home_en/home.css", css, allow_lang_switcher=False)
    assert_zero_cjk("course_home_en/home.js", script, allow_lang_switcher=False)
    validate_fragment_links(template)

    root_open = '<div class="course" id="course-home" tabindex="-1">'
    if "</header>\n" not in template:
        raise ValueError("Course home EN template must contain a top-level '</header>\\n'")
    if not template.startswith(root_open) or not template.endswith("</div>\n"):
        raise ValueError("Course home EN template must be wrapped in div#course-home and end with '</div>\\n'")

    def rewrite_href(match: re.Match[str]) -> str:
        path = match.group(1)
        if path == "#main-content":
            path = PAGES + "site_en/00_overview.html"
        elif path == "#audio-assets":
            path = PAGES + "site_en/labs.html#labs-audio-v2"
        elif path.startswith("#"):
            pass
        elif path == "../site/index.html":
            path = PAGES + "assets/readme/course-intro.html"
        elif path.startswith("../site/"):
            path = PAGES + path[3:]
        elif path.startswith("../site_en/"):
            path = PAGES + path[3:]
        elif path.startswith("../assets/readme/lab/") and path.split("?", 1)[0].endswith(".html"):
            path = PAGES + path[3:]
        elif path.startswith("../docs/extensions/") and path.split("#", 1)[0].split("?", 1)[0].endswith(".html"):
            path = PAGES + path[3:]
        elif path.startswith("../dist/"):
            path = PAGES + path[3:]
        elif path.startswith("../codes/chapters/") and path.endswith("MANIFEST.json"):
            path = PAGES + path[3:]
        elif path.startswith("../"):
            path = BLOB + path[3:]
        elif STANDALONE_HTML_RE.fullmatch(path):
            path = PAGES + "site_en/" + path
        elif EXERCISE_HTML_RE.fullmatch(path):
            path = PAGES + "site_en/" + path
        elif RESEARCH_HTML_RE.fullmatch(path):
            path = PAGES + "site_en/" + path
        elif ECOSYSTEM_HTML_RE.fullmatch(path):
            path = PAGES + "site_en/" + path
        elif EXTENSION_HTML_RE.fullmatch(path):
            path = PAGES + "site_en/" + path
        elif ELECTIVE_HTML_RE.fullmatch(path):
            path = PAGES + "site_en/" + path
        elif CHAPTER_HTML_RE.fullmatch(path):
            path = PAGES + "site_en/" + path
        elif (
            path in (REPOSITORY, RELEASES)
            or path.startswith(PAGES)
            or RELEASES_DOWNLOAD_RE.fullmatch(path)
        ):
            pass
        else:
            raise ValueError(f"Unmapped portable link in course_home_en/index.html: {path}")
        return f'href="{escape(path, quote=True)}"'

    def rewrite_src(match: re.Match[str]) -> str:
        path = match.group(1)
        if path.startswith(("../codes/chapters/", "../assets/audio/", "../assets/readme/")):
            path = PAGES + path[3:]
        elif path.startswith(("http://", "https://")):
            pass
        else:
            raise ValueError(f"Unmapped portable src in course_home_en/index.html: {path}")
        return f'src="{escape(path, quote=True)}"'

    body = re.sub(r'href="([^"]+)"', rewrite_href, template)
    body = re.sub(r'src="([^"]+)"', rewrite_src, body)

    def add_audio_dual_source(match: re.Match[str]) -> str:
        before, rel, after = match.group(1), match.group(2), match.group(3)
        local_src = escape("../../" + rel, quote=True)
        remote_src = escape(PAGES + rel, quote=True)
        mime = "audio/ogg" if rel.lower().endswith(".ogg") else "audio/wav"
        return (
            f"<audio{before}{after}>"
            f'<source src="{local_src}" type="{mime}">'
            f'<source src="{remote_src}" type="{mime}">'
            f"</audio>"
        )

    body, audio_count = AUDIO_PAGES_SRC_RE.subn(add_audio_dual_source, body)
    expected_audio = len(re.findall(r"<audio\b", template))
    if audio_count != expected_audio:
        raise ValueError(
            f"Expected {expected_audio} dual-source audio rewrites in portable EN body, got {audio_count}"
        )

    cutoff_marker = '<p class="course-cutoff-note"'
    cutoff_idx = body.find(cutoff_marker)
    if cutoff_idx == -1:
        raise ValueError("Expected .course-cutoff-note in portable EN body")
    cutoff_end = body.find("</p>", cutoff_idx)
    if cutoff_end == -1:
        raise ValueError("Unterminated .course-cutoff-note in portable EN body")
    license_note = (
        '\n      <p class="course-license-note">'
        f'Dual License: Original code and scripts are licensed under <a href="{escape(BLOB + "LICENSE", quote=True)}">MIT</a>; '
        f'original text, handbooks, and teaching figures under <a href="{escape(BLOB + "LICENSE-DOCS", quote=True)}">CC BY-NC-SA 4.0</a>. '
        f'Third-party components and real audio assets retain their original licenses—see <a href="{escape(BLOB + "THIRD_PARTY.md", quote=True)}">THIRD_PARTY.md</a>.</p>'
    )
    body = body[: cutoff_end + len("</p>")] + license_note + body[cutoff_end + len("</p>") :]

    body = (
        '<main class="course" id="course-home" tabindex="-1">'
        + body[len(root_open):-len("</div>\n")]
        + "</main>\n"
    )
    theme_prepaint = (
        "<script>(function(){try{"
        "var r=document.documentElement;"
        "var t=localStorage.getItem('omni_tutorial_theme');"
        "if(t!=='dark'&&t!=='light'){"
        "t=(window.matchMedia&&window.matchMedia('(prefers-color-scheme: dark)').matches)?'dark':'light';"
        "}"
        "r.dataset.theme=t;"
        "var z=parseInt(localStorage.getItem('omni_content_zoom')||'',10);"
        "if(z>=70&&z<=150&&z!==100){r.dataset.contentZoom=String(z);r.style.setProperty('--omni-content-zoom',String(z/100));}"
        "}catch(e){}})();</script>"
    )
    pdf_manifest_script = _inline_pdf_manifest_script()
    favicon_data_uri = (
        "data:image/svg+xml,"
        "%3Csvg%20xmlns%3D%22http%3A%2F%2Fwww.w3.org%2F2000%2Fsvg%22%20viewBox%3D%220%200%2032%2032%22%3E"
        "%3Crect%20width%3D%2232%22%20height%3D%2232%22%20rx%3D%227%22%20fill%3D%22%231C4A86%22%2F%3E"
        "%3Cpath%20d%3D%22M5%2017c2.4-7%204.8-7%207.2%200s4.8%207%207.2%200%204.8-7%207.6%200%22%20"
        "fill%3D%22none%22%20stroke%3D%22%23FAF8F2%22%20stroke-width%3D%222.8%22%20stroke-linecap%3D%22round%22%2F%3E"
        "%3C%2Fsvg%3E"
    )
    rendered = f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<link rel="icon" type="image/svg+xml" href="{favicon_data_uri}">
<title>Omni &amp; Speech Language Model Tutorial: From Foundations to Real-Time Voice Agents</title>
{theme_prepaint}
<style>
*{{box-sizing:border-box}}body{{margin:0;font-family:-apple-system,BlinkMacSystemFont,"Helvetica Neue","Segoe UI",Roboto,Arial,sans-serif}}
.skip-link{{position:fixed;inset:8px auto auto 10px;z-index:30;background:#fff;color:#1C1E21;
  padding:8px 12px;border:2px solid #B84A2E;transform:translateY(calc(-100% - 8px));text-decoration:none;font-weight:700}}
.skip-link:focus{{transform:none}}
[data-theme="dark"] .skip-link{{background:#171D25;color:#EAE6DC;border-color:#F07A6A}}
{css}</style>
</head>
<body>
<a class="skip-link" tabindex="0" href="#course-title">Skip to course content</a>
{body}
{pdf_manifest_script}<script>{script}</script>
</body>
</html>
"""
    assert_zero_cjk("assets/readme/course-intro-en.html", rendered, allow_lang_switcher=True)
    return rendered


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="Verify exported file matches sources byte-for-byte")
    args = parser.parse_args()

    template, css, script = (
        (SOURCE / name).read_text(encoding="utf-8") for name in ("index.html", "home.css", "home.js")
    )
    output = portable(template, css, script)
    data = output.encode("utf-8")

    if args.check:
        if not TARGET.is_file() or TARGET.read_bytes() != data:
            raise SystemExit(f"Portable English course asset differs or is missing: {TARGET}")
        print(f"Portable English course checked OK ({TARGET.relative_to(ROOT)}, {len(data)} bytes, 0 stray CJK)")
    else:
        DEST.mkdir(parents=True, exist_ok=True)
        TARGET.write_bytes(data)
        print(f"Portable English course exported ({TARGET.relative_to(ROOT)}, {len(data)} bytes, 0 stray CJK)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
