"""Shared Markdown, disclosure, equation-anchor, and figure-reference renderers for Web & PDF editions.

Pure content-rendering primitives consumed by both `scripts/build_site.py` and `scripts/build_pdf.py`,
strictly isolated from web-only navigation, search, CSS, and legacy HTML redirect routing so site-only
changes never invalidate PDF source digests.
"""
from __future__ import annotations

from bisect import bisect_right
from html import unescape
import json
from pathlib import Path
import re

from scripts.build_markdown_helpers import (
    HTML_TAG_RE,
    INLINE_CODE_RE,
    _inside_sorted_ranges,
    _math_ranges,
    _merge_ranges,
    code_block_ranges,
    render_markdown as _base_render_markdown,
)

EXERCISE_H4_RE = re.compile(r"^(?:(?:练习|Exercise)\s+)?(E\d{2}[a-z]?-\d{2})(?=$|[\s：:（(—–-])", re.I)
ID_ATTR_RE = re.compile(r'\bid=(["\'])([^"\']+)\1')
TAG_NAME_RE = re.compile(r"</?([A-Za-z][A-Za-z0-9:-]*)")
DISPLAY_EQ_P_RE = re.compile(r"<p>(\s*\$\$(?:(?!\$\$|</?p\b).)*?\$\$\s*)</p>", re.S)
DISPLAY_EQ_ANY_RE = re.compile(r"\$\$(?:(?!\$\$).)*?\$\$", re.S)
_EQ_NUM_CORE = r"(?:0[a-c]?|[1-9]\d*|[ABC]|S\d+|H\d+)-\d+[a-z]?"
EQ_TAG_RE = re.compile(rf"\\tag\{{({_EQ_NUM_CORE})\}}")
_EQ_TOKEN_PAT = rf"(?:<code>(?:\({_EQ_NUM_CORE}\)|（{_EQ_NUM_CORE}）)</code>|\({_EQ_NUM_CORE}\)|（{_EQ_NUM_CORE}）)"
_EQ_TOKEN_RE = re.compile(
    rf"(?P<code><code>)?(?:(?P<open_h>\()(?P<num_h>{_EQ_NUM_CORE})(?P<close_h>\))"
    rf"|(?P<open_f>（)(?P<num_f>{_EQ_NUM_CORE})(?P<close_f>）))(?(code)</code>)"
)
_EQ_CONN_ZH_PAT = r"(?:[ \t]*(?:[,、，]|以及|与|和|及|至|到|～|~|–|—|-)[ \t]*|[ \t]+(?:and|or|to|through)\b[ \t]*)"
_EQ_CONN_EN_PAT = r"(?:[ \t]*,[ \t]+(?:and|or)\b[ \t]*|[ \t]+(?:and|or|to|through)\b[ \t]*|[ \t]*(?:,|&|–|—|~|～|-)[ \t]*)"
EQ_REF_ZH_RE = re.compile(rf"(公?式)([ \t]*)({_EQ_TOKEN_PAT}(?:{_EQ_CONN_ZH_PAT}{_EQ_TOKEN_PAT})*)")
EQ_REF_EN_RE = re.compile(rf"\b(Eqs?\.|Equations?)([ \t]*)({_EQ_TOKEN_PAT}(?:{_EQ_CONN_EN_PAT}{_EQ_TOKEN_PAT})*)")
STANDALONE_IMG_P_RE = re.compile(r"<p>\s*(<img\b[^>]*>)\s*</p>", re.S)
IMG_SRC_RE = re.compile(r'\bsrc=(["\'])(.*?)\1', re.I | re.S)
IMG_ALT_RE = re.compile(r'\balt=(["\'])(.*?)\1', re.I | re.S)
FIG_NUM_IN_SRC_RE = re.compile(r"fig(\d+)([a-z]?)_")
ALT_SUBFIG_ZH_RE = re.compile(r"^图[ \t]*(\d+-\d+)\b")
ALT_SUBFIG_EN_RE = re.compile(r"^(?:Fig\.?|Figure)[ \t]*(\d+-\d+)\b")
ALT_SVG_LABEL_ZH_RE = re.compile(
    r"^图[ \t]*(\d+)(?:-([Ss][Vv][Gg])(?:(-)?(\d+))?|-([A-Z])(?![A-Za-z]))?(?=$|[\s：:（(—–]|-(?![0-9A-Za-z]))"
)
ALT_SVG_LABEL_EN_RE = re.compile(
    r"^(?:[Ff]ig\.?|[Ff]igure)[ \t]*(\d+)(?:-([Ss][Vv][Gg])(?:(-)?(\d+))?|-([A-Z])(?![A-Za-z]))?(?=$|[\s:(—–]|-(?![0-9A-Za-z]))"
)
_FIG_TOKEN_PAT = (
    r"\d+(?:-[Ss][Vv][Gg](?:-\d+|\d+)?|-[A-Z](?![A-Za-z])|[a-z](?![a-zA-Z])|-\d+)?"
    r"(?!-[Ss][Vv][Gg])(?!-[A-Z](?![A-Za-z]))(?!\d)(?!\.\d)"
)
_FIG_TOKEN_RE = re.compile(_FIG_TOKEN_PAT)
_FIG_NORM_RE = re.compile(r"^(\d+)([a-z]?)$")
_FIG_SVG_NORM_RE = re.compile(r"^(\d+)-([Ss][Vv][Gg])(-)?(\d+)?$")
_FIG_ALPHA_NORM_RE = re.compile(r"^(\d+)-([A-Z])$")
_FIG_CONN_ZH_PAT = r"(?:[ \t]*(?:、|以及|与|和|及|至|到|～|~|–|—)[ \t]*|[ \t]+(?:and|or|to)\b[ \t]*)"
_FIG_CONN_EN_PLURAL_PAT = r"(?:[ \t]*,[ \t]+(?:and|or)\b[ \t]*|[ \t]+(?:and|or|to|through)\b[ \t]*|[ \t]*(?:,|&|–|—|~|～)[ \t]*)"
_FIG_CONN_EN_SING_PAT = r"(?:[ \t]+(?:and|or|to|through)\b[ \t]*|[ \t]*(?:&|–|—|~|～)[ \t]*)"
FIG_REF_ZH_RE = re.compile(rf"(图)([ \t]*)({_FIG_TOKEN_PAT}(?:{_FIG_CONN_ZH_PAT}{_FIG_TOKEN_PAT})*)")
FIG_REF_EN_RE = re.compile(
    rf"\b(?:(Figs\.|Figures)([ \t]*)({_FIG_TOKEN_PAT}(?:{_FIG_CONN_EN_PLURAL_PAT}{_FIG_TOKEN_PAT})*)"
    rf"|(Fig\.|Figure)([ \t]*)({_FIG_TOKEN_PAT}(?:{_FIG_CONN_EN_SING_PAT}{_FIG_TOKEN_PAT})*))"
)

_LEADING_SUMMARY_RE = re.compile(
    r'^[ \t\r\n]*(<summary(?:\s(?:[^"\'<>]|"[^"]*"|\'[^\']*\')*)?>)(.*?)(</summary>)',
    re.S | re.I,
)
_CLASS_ATTR_RE = re.compile(r'\bclass=(["\'])(.*?)\1', re.S | re.I)
_QUOTED_ATTR_VAL_RE = re.compile(r'"[^"]*"|\'[^\']*\'')
_OPEN_ATTR_RE = re.compile(r'(?<![\w-])open(?=\s|=|/|>|$)', re.I)
_LANG_BAR_IN_DETAILS_RE = re.compile(r"^🌐 ", re.M)
_HINT_SUMMARY_RE = re.compile(
    r"💡|思路提示|常见误区|解题提示|提示(?=[：:（(\s]|与常见误区|$)|"
    r"\b(?:intuition\s+hint|common\s+pitfalls?|hints?)\b",
    re.I,
)
_SOLUTION_SUMMARY_RE = re.compile(
    r"✅|参考答案|参考解答|完整解答|最终答案|解答(?=[：:（(\s]|$)|答案(?=[：:（(\s]|$)|"
    r"\b(?:reference\s+(?:answer|solution)|worked\s+solution|final\s+answer|solutions?|answers?)\b",
    re.I,
)

# ---------------------------------------------------------------------------
# Zero-Emoji 16x16 monochrome currentColor inline SVG icons (Web & PDF safe)
# ---------------------------------------------------------------------------

def _svg_icon(cls: str, body: str) -> str:
    return (
        f'<svg class="{cls}" width="16" height="16" viewBox="0 0 16 16" '
        'fill="none" stroke="currentColor" stroke-width="1.6" '
        'stroke-linecap="round" stroke-linejoin="round" '
        f'aria-hidden="true" focusable="false">{body}</svg>'
    )


CALLOUT_SPECS: tuple[tuple[str, re.Pattern[str], str], ...] = (
    (
        "boundary",
        re.compile(r"^(?:失效边界|Failure\s+Boundary)\s*[：:]", re.I),
        _svg_icon(
            "callout-icon",
            '<path d="M8 2.2 14 13H2L8 2.2Z"/><path d="M8 6.2v3.3"/><circle cx="8" cy="11.4" r="0.6" fill="currentColor" stroke="none"/>',
        ),
    ),
    (
        "calc",
        re.compile(r"^(?:30\s*秒代入验算|30-?Second\s+(?:Sanity\s+)?Check)\s*[：:]", re.I),
        _svg_icon(
            "callout-icon",
            '<rect x="3" y="2" width="10" height="12" rx="1.5"/><path d="M5.5 5h5M5.5 8h1.5M9 8h1.5M5.5 11h1.5M9 11h1.5"/>',
        ),
    ),
    (
        "symbols",
        re.compile(r"^(?:符号速译|Symbol\s+(?:Glossary|Legend))\s*[：:]", re.I),
        _svg_icon(
            "callout-icon",
            '<path d="M3 4.5h10M3 8h7M3 11.5h10"/><circle cx="12.5" cy="8" r="1.4"/>',
        ),
    ),
    (
        "intuition",
        re.compile(r"^(?:直觉锚点|Intuition\s+Anchor)\s*[：:]", re.I),
        _svg_icon(
            "callout-icon",
            '<circle cx="8" cy="8" r="5.6"/><polygon points="10.6,5.4 8.9,8.9 5.4,10.6 7.1,7.1" fill="currentColor" stroke="none"/>',
        ),
    ),
    (
        "simulator",
        re.compile(r"^(?:微模拟器|Micro-?Simulator)\s*[：:]", re.I),
        _svg_icon(
            "callout-icon",
            '<path d="M2.5 4.5h11M2.5 8h11M2.5 11.5h11"/><circle cx="6" cy="4.5" r="1.5" fill="currentColor"/><circle cx="10.5" cy="8" r="1.5" fill="currentColor"/><circle cx="5" cy="11.5" r="1.5" fill="currentColor"/>',
        ),
    ),
    (
        "listening",
        re.compile(r"^(?:听觉对照|(?:Listening|Audio)\s+Comparison)\s*[：:]", re.I),
        _svg_icon(
            "callout-icon",
            '<path d="M2.5 8v0M5 5.5v5M7.5 3.2v9.6M10 5v6M12.5 6.8v2.4"/>',
        ),
    ),
    (
        "guide",
        re.compile(r"^(?:前置与阅读指引|Prerequisites\s*(?:&|and)\s*Reading\s+Guide|Reading\s+Guide)\s*[：:]", re.I),
        _svg_icon(
            "callout-icon",
            '<path d="M3 3h4.2a1.8 1.8 0 0 1 1.8 1.8V13a1.4 1.4 0 0 0-1.4-1.4H3V3Z"/><path d="M13 3H8.8A1.8 1.8 0 0 0 7 4.8V13a1.4 1.4 0 0 1 1.4-1.4H13V3Z"/>',
        ),
    ),
)

DETAILS_SEMANTIC_SPECS: tuple[tuple[str, re.Pattern[str], str], ...] = (
    (
        "proof",
        re.compile(r"^(?:推导证明|Proof|Derivation)\s*[：:]", re.I),
        _svg_icon(
            "details-icon",
            '<path d="M4 3h8v10H4z"/><path d="M6.2 6h3.6M6.2 8.5h3.6M6.2 11h2.2"/>',
        ),
    ),
    (
        "reading",
        re.compile(r"^(?:扩展阅读|(?:Further|Extended)\s+Reading)\s*[：:]", re.I),
        _svg_icon(
            "details-icon",
            '<path d="M2.5 3.5h4.3a1.2 1.2 0 0 1 1.2 1.2v8.3H3.7a1.2 1.2 0 0 1-1.2-1.2V3.5Z"/><path d="M13.5 3.5H9.2A1.2 1.2 0 0 0 8 4.7V13h4.3a1.2 1.2 0 0 0 1.2-1.2V3.5Z"/>',
        ),
    ),
    (
        "script",
        re.compile(r"^(?:参考脚本|Reference\s+Script)\s*[：:]", re.I),
        _svg_icon(
            "details-icon",
            '<rect x="2" y="3" width="12" height="10" rx="1.5"/><path d="M4.8 6.5 6.8 8l-2 1.5M8.2 9.5h2.8"/>',
        ),
    ),
    (
        "keystep",
        re.compile(r"^(?:关键一步|Key\s+Step)(?=[：:（(\s]|$)", re.I),
        _svg_icon(
            "details-icon",
            '<circle cx="5.5" cy="8" r="2.5"/><path d="M8 8h5.5M11.5 8v2M13.2 8v1.5"/>',
        ),
    ),
    (
        "hint",
        re.compile(r"^(?:提示|思路提示|解题提示|Hint)(?=[：:（(\s]|与常见误区|$)", re.I),
        _svg_icon(
            "details-icon",
            '<path d="M5.5 11.2h5M6.3 13.2h3.4M8 2.5a3.8 3.8 0 0 0-2.3 6.8c.4.3.7.8.7 1.3h3.2c0-.5.3-1 .7-1.3A3.8 3.8 0 0 0 8 2.5Z"/>',
        ),
    ),
    (
        "answer",
        re.compile(r"^(?:最终答案|参考答案|参考解答|完整解答|Final\s+Answer|Reference\s+(?:Answer|Solution))(?=[：:（(\s]|$)", re.I),
        _svg_icon(
            "details-icon",
            '<circle cx="8" cy="8" r="5.6"/><path d="M5.4 8.2 7.2 10l3.6-3.8"/>',
        ),
    ),
)

_BLOCKQUOTE_OPEN_RE = re.compile(r"<blockquote(?:\s[^>]*)?>", re.I)
_LEADING_P_OPEN_RE = re.compile(r"^([ \t\r\n]*<p(?:\s[^>]*)?>)", re.I)
_ECOSYSTEM_SLICE_RE = re.compile(r"<!--\s*ECOSYSTEM_SLICE:\s*(.*?)\s*-->", re.S)
_PDF_OPEN_COMPACT_RE = re.compile(r'\bdata-pdf-mode=(["\'])open-compact\1', re.I)
_DATA_SKIP_TIER_RE = re.compile(r'\bdata-skip-tier=(["\'])([^"\']+)\1', re.I)
_DEFAULT_SNAPSHOT_PATH = Path(__file__).resolve().parent.parent / "reports" / "snapshots" / "2026-12.json"
_DEFAULT_MANIFEST_PATH = Path(__file__).resolve().parent / "book_manifest.json"

# ---------------------------------------------------------------------------
# Four silent "skip-on-demand" text badges (R14-06 §1.1.2, zero-emoji)
# ---------------------------------------------------------------------------

SKIP_BADGE_SPECS: tuple[tuple[str, str, str, re.Pattern[str]], ...] = (
    (
        "core",
        "core",
        "必读主干",
        re.compile(r"\[(必读主干|Core)\](?!\s*[\(\[:])"),
    ),
    (
        "practice",
        "practice",
        "工程实战",
        re.compile(r"\[(工程实战|Practice)\](?!\s*[\(\[:])"),
    ),
    (
        "math",
        "math-skip",
        "数学深潜·可跳过",
        re.compile(r"\[(数学深潜\s*·\s*可跳过|Deep\s+Math\s*·\s*Skippable)\](?!\s*[\(\[:])"),
    ),
    (
        "elective",
        "elective",
        "选修扩展",
        re.compile(r"\[(选修扩展|Elective)\](?!\s*[\(\[:])"),
    ),
)

_SKIP_BADGE_COMBINED_RE = re.compile(
    r"\[(?:"
    r"(?P<core>必读主干|Core)"
    r"|(?P<practice>工程实战|Practice)"
    r"|(?P<math>数学深潜\s*·\s*可跳过|Deep\s+Math\s*·\s*Skippable)"
    r"|(?P<elective>选修扩展|Elective)"
    r")\](?!\s*[\(\[:])"
)
_SKIP_BADGE_CLASS_TIER: dict[str, tuple[str, str]] = {
    "core": ("core", "core"),
    "practice": ("practice", "practice"),
    "math": ("math", "math-skip"),
    "elective": ("elective", "elective"),
}


def enhance_skip_badges(html_body: str) -> str:
    """Render the 4 standard reading-tier markers as silent ``.skip-badge`` spans.

    Matches ``[必读主干]``/``[Core]``, ``[工程实战]``/``[Practice]``,
    ``[数学深潜·可跳过]``/``[Deep Math · Skippable]``, and ``[选修扩展]``/``[Elective]``.
    Strictly skips code blocks (``<pre>``, ``<code>``, fenced/inline backticks),
    ``<script>``, ``<style>``, ``<a>``, HTML tags/comments, math spans, and Markdown
    links ``[text](url)`` / reference links ``[text][ref]`` / link defs ``[text]: url``.
    Idempotent and safe for both Web and PDF builds.
    """
    if "[" not in html_body:
        return html_body
    if not _SKIP_BADGE_COMBINED_RE.search(html_body):
        return html_body

    code_ranges = _tag_block_ranges(html_body, frozenset({"pre", "code", "script", "style", "a"}))
    md_code_ranges = _inline_and_block_code_ranges(html_body)
    tag_spans = [(m.start(), m.end()) for m in HTML_TAG_RE.finditer(html_body)]
    base_protected = _merge_ranges(code_ranges + md_code_ranges + tag_spans)
    masked = _mask_ranges(html_body, base_protected)
    math_spans = _math_ranges(masked)
    blocked = _merge_ranges(base_protected + math_spans)
    b_starts = [a for a, _ in blocked]
    b_ends = [b for _, b in blocked]

    def _repl(match: re.Match[str]) -> str:
        if _overlaps_sorted_ranges(b_starts, b_ends, match.start(), match.end()):
            return match.group(0)
        for group_name, (css_mod, tier) in _SKIP_BADGE_CLASS_TIER.items():
            label = match.group(group_name)
            if label is not None:
                norm_label = re.sub(r"\s*·\s*", " · " if group_name == "math" and "Deep" in label else "·", label)
                return (
                    f'<span class="skip-badge skip-badge--{css_mod}" '
                    f'data-skip-tier="{tier}">{norm_label}</span>'
                )
        return match.group(0)

    return _SKIP_BADGE_COMBINED_RE.sub(_repl, html_body)


def _inline_and_block_code_ranges(md_text: str) -> list[tuple[int, int]]:
    """Return merged (start, end) ranges for fenced/<pre>/<code> blocks and inline backticks."""
    blocks = _merge_ranges(code_block_ranges(md_text))
    ranges = list(blocks)
    cursor = 0
    for b_start, b_end in blocks + [(len(md_text), len(md_text))]:
        if cursor < b_start:
            segment = md_text[cursor:b_start]
            for m in INLINE_CODE_RE.finditer(segment):
                if m.group(2):
                    ranges.append((cursor + m.start(), cursor + m.end()))
        cursor = b_end
    return _merge_ranges(ranges)


def _safe_summary_math(raw_summary: str) -> str:
    """Escape '<' inside math spans within <summary> without disturbing HTML tags or code."""
    if "$" not in raw_summary:
        return raw_summary
    code_ranges = _tag_block_ranges(raw_summary, frozenset({"code", "pre"}))
    tag_spans = [(m.start(), m.end()) for m in HTML_TAG_RE.finditer(raw_summary)]
    masked = _mask_ranges(raw_summary, _merge_ranges(code_ranges + tag_spans))
    math_spans = _math_ranges(masked)
    if not math_spans:
        return raw_summary
    pieces: list[str] = []
    cursor = 0
    for start, end in math_spans:
        pieces.append(raw_summary[cursor:start])
        pieces.append(raw_summary[start:end].replace("<", r"\lt "))
        cursor = end
    pieces.append(raw_summary[cursor:])
    return "".join(pieces)


def _dedent_by_prefix(text: str, indent: str) -> str:
    """Strip up to ``indent`` leading whitespace from each line for <details> inside lists."""
    if not indent:
        return text
    width = len(indent)
    out: list[str] = []
    for line in text.splitlines(keepends=True):
        if line.startswith(indent):
            out.append(line[width:])
        else:
            stripped = 0
            while stripped < width and stripped < len(line) and line[stripped] in (" ", "\t"):
                stripped += 1
            out.append(line[stripped:])
    return "".join(out)


def render_markdown(text: str) -> str:
    """Render Markdown with full GitHub-Flavored <details> support (nested MD, MathJax, tables, code).

    Standard Python-Markdown leaves body text inside raw HTML ``<details>`` unparsed.
    This wrapper extracts balanced top-level ``<details>...</details>`` blocks outside
    fenced/raw/inline code, recursively renders their inner Markdown body through the
    shared math-shielded pipeline, and re-embeds them cleanly without ``<p>`` wrappers.
    """
    if "<details" not in text.lower():
        return enhance_skip_badges(_base_render_markdown(text))

    protected = _inline_and_block_code_ranges(text)
    p_starts = [a for a, _ in protected]
    p_ends = [b for _, b in protected]

    stack: list[tuple[int, int, str]] = []
    spans: list[tuple[int, int, int, int, str]] = []
    for match in HTML_TAG_RE.finditer(text):
        if _inside_sorted_ranges(p_starts, p_ends, match.start()):
            continue
        raw = match.group(0)
        if raw.startswith("<!--"):
            continue
        tag_m = TAG_NAME_RE.match(raw)
        if not tag_m or tag_m.group(1).lower() != "details":
            continue
        if raw.startswith("</"):
            if stack:
                open_start, open_end, open_tag = stack.pop()
                if not stack:
                    spans.append((open_start, open_end, match.start(), match.end(), open_tag))
        elif not raw.endswith("/>"):
            if not stack:
                line_start = text.rfind("\n", 0, match.start()) + 1
                if text[line_start:match.start()].strip():
                    continue
            stack.append((match.start(), match.end(), raw))

    if not spans:
        return enhance_skip_badges(_base_render_markdown(text))

    prefix = "@@DETAILBLOCK"
    while prefix in text:
        prefix += "X"

    rendered_blocks: list[str] = []
    outer_pieces: list[str] = []
    cursor = 0
    for idx, (open_start, open_end, close_start, close_end, open_tag) in enumerate(spans):
        line_start = text.rfind("\n", 0, open_start) + 1
        indent = text[line_start:open_start]
        inner = text[open_end:close_start]
        sum_m = _LEADING_SUMMARY_RE.match(inner)
        if sum_m:
            summary_html = f"{sum_m.group(1)}{_safe_summary_math(sum_m.group(2))}{sum_m.group(3)}"
            body_raw = inner[sum_m.end():]
        else:
            summary_html = ""
            body_raw = inner

        body_raw = _dedent_by_prefix(body_raw, indent).strip("\r\n")
        if body_raw.strip():
            # Prevent _strip_language_bar from removing a literal "🌐 " line inside a disclosure body.
            globe_token = None
            if _LANG_BAR_IN_DETAILS_RE.search(body_raw):
                globe_token = "@@DETAILGLOBE@@"
                while globe_token in body_raw:
                    globe_token = globe_token[:-2] + "X@@"
                body_raw = _LANG_BAR_IN_DETAILS_RE.sub(globe_token, body_raw)
            body_html = render_markdown(body_raw)
            if globe_token is not None:
                body_html = body_html.replace(globe_token, "🌐 ")
        else:
            body_html = ""

        parts = [open_tag]
        if summary_html:
            parts.append(summary_html)
        if body_html:
            parts.append(body_html)
        parts.append("</details>")
        rendered_blocks.append("\n".join(parts))

        token = f"{prefix}{idx}@@"
        outer_pieces.append(text[cursor:open_start])
        if indent:
            outer_pieces.append(token)
        else:
            outer_pieces.append(f"\n\n{token}\n\n")
        cursor = close_end

    outer_pieces.append(text[cursor:])
    outer_html = _base_render_markdown("".join(outer_pieces))

    token_group_p_re = re.compile(
        rf"<p>\s*((?:{re.escape(prefix)}\d+@@\s*)+)</p>"
    )
    token_bare_re = re.compile(rf"{re.escape(prefix)}(\d+)@@")
    outer_html = token_group_p_re.sub(
        lambda m: "\n".join(rendered_blocks[int(i)] for i in token_bare_re.findall(m.group(1))),
        outer_html,
    )
    outer_html = token_bare_re.sub(lambda m: rendered_blocks[int(m.group(1))], outer_html)
    return enhance_skip_badges(outer_html)


def _classify_details_semantic(summary_text: str) -> tuple[str | None, str]:
    """Match one of the 6 semantic disclosure prefixes and return ``(kind, svg_icon)``."""
    cleaned = summary_text.strip()
    for kind, pattern, svg in DETAILS_SEMANTIC_SPECS:
        if pattern.match(cleaned):
            return kind, svg
    return None, ""


def _classify_details_kind(existing_classes: list[str], summary_text: str) -> str | None:
    """Classify a content <details> block as 'hint', 'solution', or None (generic disclosure)."""
    cls_set = set(existing_classes)
    if cls_set & {"tutorial-hint", "tutorial-hint-box"}:
        return "hint"
    if cls_set & {"tutorial-solution", "tutorial-solution-box"}:
        return "solution"
    is_hint = bool(_HINT_SUMMARY_RE.search(summary_text))
    is_sol = bool(_SOLUTION_SUMMARY_RE.search(summary_text))
    if is_hint and not is_sol:
        return "hint"
    if is_sol:
        return "solution"
    if is_hint:
        return "hint"
    return None


def _update_tag_classes(open_tag: str, tag_name: str, add_classes: list[str]) -> str:
    """Merge ``add_classes`` into an HTML opening tag without duplicating existing classes."""
    prefix_len = len(f"<{tag_name}")
    inner = open_tag[prefix_len:-1]
    class_m = _CLASS_ATTR_RE.search(inner)
    if class_m:
        quote_ch = class_m.group(1)
        existing = class_m.group(2).split()
        merged = list(existing)
        for cls in add_classes:
            if cls not in merged:
                merged.append(cls)
        class_str = " ".join(merged)
        inner = inner[:class_m.start()] + f"class={quote_ch}{class_str}{quote_ch}" + inner[class_m.end():]
    elif add_classes:
        inner = f' class="{" ".join(add_classes)}"' + inner
    return f"<{tag_name}{inner}>"


def _update_details_open_tag(
    open_tag: str,
    add_classes: list[str],
    *,
    force_open: bool,
    skip_tier: str | None = None,
) -> str:
    """Merge ``add_classes`` into a ``<details ...>`` opening tag and optionally force ``open``."""
    updated = _update_tag_classes(open_tag, "details", add_classes)
    inner = updated[len("<details"):-1]
    if skip_tier and not _DATA_SKIP_TIER_RE.search(inner):
        inner = f'{inner} data-skip-tier="{skip_tier}"'
    if force_open and not _OPEN_ATTR_RE.search(_QUOTED_ATTR_VAL_RE.sub("", inner)):
        inner = f"{inner} open"
    return f"<details{inner}>"


def enhance_callouts(html_body: str) -> str:
    """Detect 7 semantic blockquote callout prefixes and inject CSS classes + 16x16 SVG icons.

    Idempotent and safe for both Web and PDF builds. Skips blockquotes inside
    ``<pre>``/``<code>``/``<script>``/``<style>``.
    """
    if "<blockquote" not in html_body.lower():
        return html_body
    code_ranges = _tag_block_ranges(html_body, frozenset({"pre", "code", "script", "style"}))
    c_starts = [a for a, _ in code_ranges]
    c_ends = [b for _, b in code_ranges]

    # Locate top-level and nested <blockquote> spans via stack matching
    stack: list[tuple[int, int, str]] = []
    spans: list[tuple[int, int, int, int, str]] = []
    for match in HTML_TAG_RE.finditer(html_body):
        if _inside_sorted_ranges(c_starts, c_ends, match.start()):
            continue
        raw = match.group(0)
        if raw.startswith("<!--"):
            continue
        tag_m = TAG_NAME_RE.match(raw)
        if not tag_m or tag_m.group(1).lower() != "blockquote":
            continue
        if raw.startswith("</"):
            if stack:
                o_s, o_e, o_raw = stack.pop()
                spans.append((o_s, o_e, match.start(), match.end(), o_raw))
        elif not raw.endswith("/>"):
            stack.append((match.start(), match.end(), raw))

    if not spans:
        return html_body

    edits: list[tuple[int, int, str]] = []
    for o_s, o_e, c_s, _c_e, o_raw in spans:
        inner = html_body[o_e:c_s]
        p_m = _LEADING_P_OPEN_RE.match(inner)
        probe_start = o_e + (p_m.end() if p_m else 0)
        probe_slice = html_body[probe_start : min(c_s, probe_start + 320)]
        plain_lead = strip_tags(probe_slice)
        matched_kind = None
        matched_svg = ""
        for kind, pattern, svg in CALLOUT_SPECS:
            if pattern.match(plain_lead):
                matched_kind = kind
                matched_svg = svg
                break
        if matched_kind is None:
            continue

        new_open = _update_tag_classes(o_raw, "blockquote", ["callout", f"callout-{matched_kind}"])
        if new_open != o_raw:
            edits.append((o_s, o_e, new_open))

        if "callout-icon" not in probe_slice:
            edits.append((probe_start, probe_start, matched_svg))

    if not edits:
        return html_body
    edits.sort(key=lambda item: (item[0], item[1]))
    out: list[str] = []
    cursor = 0
    for start, end, replacement in edits:
        if start < cursor:
            continue
        out.append(html_body[cursor:start])
        out.append(replacement)
        cursor = end
    out.append(html_body[cursor:])
    return "".join(out)


def enhance_details(
    html_body: str,
    *,
    force_open: bool = False,
    pdf_box_classes: bool = False,
) -> str:
    """Add semantic disclosure classes + 16x16 SVG icons to content <details> blocks.

    Optionally forces ``open`` (and ``pdf-open-compact`` when ``data-pdf-mode="open-compact"``)
    for PDF builds. Skips ``<details>`` inside ``<pre>``/``<code>``/``<script>``/``<style>``
    as well as navigation ``.sidebar-drawer`` and ``.topnav-dropdown`` elements.
    """
    if "<details" not in html_body.lower():
        return html_body
    code_ranges = _tag_block_ranges(html_body, frozenset({"pre", "code", "script", "style"}))
    c_starts = [a for a, _ in code_ranges]
    c_ends = [b for _, b in code_ranges]

    edits: list[tuple[int, int, str]] = []
    for match in HTML_TAG_RE.finditer(html_body):
        if _inside_sorted_ranges(c_starts, c_ends, match.start()):
            continue
        raw = match.group(0)
        if raw.startswith(("<!--", "</")) or raw.endswith("/>"):
            continue
        tag_m = TAG_NAME_RE.match(raw)
        if not tag_m or tag_m.group(1).lower() != "details":
            continue
        class_m = _CLASS_ATTR_RE.search(raw)
        existing_classes = class_m.group(2).split() if class_m else []
        if "sidebar-drawer" in existing_classes or "topnav-dropdown" in existing_classes:
            continue

        tail = html_body[match.end():]
        sum_m = _LEADING_SUMMARY_RE.match(tail)
        summary_inner = sum_m.group(2) if sum_m else ""
        summary_text = strip_tags(summary_inner) if sum_m else ""
        legacy_kind = _classify_details_kind(existing_classes, summary_text)
        sem_kind, sem_svg = _classify_details_semantic(summary_text)

        add_classes = ["tutorial-disclosure"]
        if sem_kind:
            add_classes.append(f"details-{sem_kind}")
        if legacy_kind == "hint" or sem_kind in ("hint", "keystep"):
            add_classes.append("tutorial-hint")
            if pdf_box_classes:
                add_classes.append("tutorial-hint-box")
        elif legacy_kind == "solution" or sem_kind == "answer":
            add_classes.append("tutorial-solution")
            if pdf_box_classes:
                add_classes.append("tutorial-solution-box")
        if force_open and _PDF_OPEN_COMPACT_RE.search(raw):
            add_classes.append("pdf-open-compact")

        tier_m = _DATA_SKIP_TIER_RE.search(summary_inner)
        inferred_tier = tier_m.group(2) if tier_m else None
        if inferred_tier not in ("math-skip", "elective"):
            if re.search(r"数学深潜\s*·\s*可跳过|Deep\s+Math\s*·\s*Skippable", summary_text, re.I):
                inferred_tier = "math-skip"
            elif re.search(r"选修扩展|\bElective\b", summary_text, re.I):
                inferred_tier = "elective"
            else:
                inferred_tier = None

        updated = _update_details_open_tag(
            raw,
            add_classes,
            force_open=force_open,
            skip_tier=inferred_tier,
        )
        if updated != raw:
            edits.append((match.start(), match.end(), updated))

        if sum_m and sem_svg and "details-icon" not in summary_inner:
            insert_pos = match.end() + sum_m.start(2)
            edits.append((insert_pos, insert_pos, sem_svg))

    if not edits:
        return html_body
    edits.sort(key=lambda item: (item[0], item[1]))
    out: list[str] = []
    cursor = 0
    for start, end, replacement in edits:
        if start < cursor:
            continue
        out.append(html_body[cursor:start])
        out.append(replacement)
        cursor = end
    out.append(html_body[cursor:])
    return "".join(out)


# ---------------------------------------------------------------------------
# Single-source static Markdown expansion for `<!-- ECOSYSTEM_SLICE: ... -->`
# ---------------------------------------------------------------------------

_LEGACY_CHAPTER_SLICE_FALLBACK: dict[str, tuple[str, str]] = {
    "ch01": ("section", "commercial_pricing"),
    "ch03": ("matrix", "matrix_3_neural_codec_reconstruction"),
    "ch04": ("matrix", "matrix_1_open_asr_leaderboard"),
    "ch05": ("matrix", "matrix_2_seed_tts_and_emergent_tts"),
    "ch06": ("matrix", "matrix_6_omni_modal_and_long_audio"),
    "ch07": ("matrix", "matrix_4_audio_understanding_and_reasoning"),
    "ch08": ("matrix", "matrix_7_audiogen_v2a_music_sep"),
    "ch09": ("matrix", "matrix_5_full_duplex_and_voice_agent"),
    "ch10": ("section", "api_lifecycle"),
    "ch15": ("section", "license_gotchas"),
    "ch17": ("matrix", "matrix_3_neural_codec_reconstruction"),
}

_SECTION_SLICE_NAMES: frozenset[str] = frozenset(
    {"api_lifecycle", "license_gotchas", "commercial_pricing"}
)

_MATRIX_ALIASES: dict[str, str] = {
    "asr": "matrix_1_open_asr_leaderboard",
    "tts": "matrix_2_seed_tts_and_emergent_tts",
    "codec": "matrix_3_neural_codec_reconstruction",
    "understanding": "matrix_4_audio_understanding_and_reasoning",
    "duplex": "matrix_5_full_duplex_and_voice_agent",
    "omni": "matrix_6_omni_modal_and_long_audio",
    "audiogen": "matrix_7_audiogen_v2a_music_sep",
}

_TOPIC_KEYWORDS_TO_SLICE: tuple[tuple[tuple[str, ...], tuple[str, str]], ...] = (
    (("pricing", "tco", "commercial", "problem-definition"), ("section", "commercial_pricing")),
    (("sunset", "api-lifecycle", "voice-agent", "streaming-serving"), ("section", "api_lifecycle")),
    (("license", "evaluation-benchmarks", "benchmarks", "safety", "watermark", "privacy"), ("section", "license_gotchas")),
    (("full-duplex", "duplex-dialogue", "webrtc-svad"), ("matrix", "matrix_5_full_duplex_and_voice_agent")),
    (("multistream-omni", "omni-architectures", "omni-backbone", "long-audio"), ("matrix", "matrix_6_omni_modal_and_long_audio")),
    (("audio-understanding", "paralinguistic", "acoustic-reasoning", "interpretability"), ("matrix", "matrix_4_audio_understanding_and_reasoning")),
    (("music-sfx", "av-generation", "audiogen", "foley", "spatial-audio", "separation"), ("matrix", "matrix_7_audiogen_v2a_music_sep")),
    (("neural-audio-codecs", "codec", "continuous-latents", "diffusion-lm", "tokeniz"), ("matrix", "matrix_3_neural_codec_reconstruction")),
    (("tts", "speech-generation", "voice-cloning", "vocoder"), ("matrix", "matrix_2_seed_tts_and_emergent_tts")),
    (("asr", "ctc-rnnt", "multispeaker", "diariz", "speech-recognition"), ("matrix", "matrix_1_open_asr_leaderboard")),
)

_MANIFEST_SLICE_CACHE: dict[tuple[Path, int], dict[str, tuple[str, str]]] = {}


def _parse_manifest_slice_spec(spec: object) -> tuple[str, str] | None:
    """Normalize an explicit ``ecosystem_slice`` declaration from ``book_manifest.json``."""
    if isinstance(spec, dict):
        kind = str(spec.get("kind") or "").strip().lower()
        target = str(spec.get("target") or spec.get("slice") or "").strip()
        if not target:
            return None
        if not kind:
            kind = "section" if target in _SECTION_SLICE_NAMES else "matrix"
        if kind == "matrix":
            target = _MATRIX_ALIASES.get(target.lower(), target)
        return kind, target
    if isinstance(spec, (list, tuple)) and len(spec) == 2:
        kind = str(spec[0]).strip().lower()
        target = str(spec[1]).strip()
        if kind in ("matrix", "section") and target:
            if kind == "matrix":
                target = _MATRIX_ALIASES.get(target.lower(), target)
            return kind, target
        return None
    if isinstance(spec, str):
        raw = spec.strip()
        if not raw:
            return None
        if ":" in raw:
            kind, _, target = raw.partition(":")
            kind = kind.strip().lower()
            target = target.strip()
            if kind in ("matrix", "section") and target:
                if kind == "matrix":
                    target = _MATRIX_ALIASES.get(target.lower(), target)
                return kind, target
        low = raw.lower()
        if low in _SECTION_SLICE_NAMES:
            return "section", low
        return "matrix", _MATRIX_ALIASES.get(low, raw)
    return None


def _infer_chapter_slice_from_entry(entry: dict) -> tuple[str, str] | None:
    """Resolve a chapter's ecosystem slice from explicit manifest config or slug/title keywords."""
    explicit = _parse_manifest_slice_spec(entry.get("ecosystem_slice"))
    if explicit is not None:
        return explicit
    haystack = " ".join(
        str(entry.get(k) or "")
        for k in ("file", "html", "id", "title_en", "title_zh")
    ).lower()
    for keywords, mapping in _TOPIC_KEYWORDS_TO_SLICE:
        if any(kw in haystack for kw in keywords):
            return mapping
    return None


def resolve_chapter_slice_map(
    manifest: dict | None = None,
    *,
    manifest_path: Path | None = None,
) -> dict[str, tuple[str, str]]:
    """Build dynamic chapter-token -> ``(kind, target)`` map from ``book_manifest.json``.

    Reads explicit ``ecosystem_slice`` fields first, then infers from chapter slugs/titles,
    and retains the legacy 11-chapter fallback for zero regression.
    """
    if manifest is None:
        m_path = manifest_path or _DEFAULT_MANIFEST_PATH
        if m_path.is_file():
            mtime_ns = m_path.stat().st_mtime_ns
            cache_key = (m_path, mtime_ns)
            cached = _MANIFEST_SLICE_CACHE.get(cache_key)
            if cached is not None:
                return cached
            try:
                manifest = json.loads(m_path.read_text(encoding="utf-8"))
            except Exception:
                return dict(_LEGACY_CHAPTER_SLICE_FALLBACK)
            resolved = resolve_chapter_slice_map(manifest)
            _MANIFEST_SLICE_CACHE.clear()
            _MANIFEST_SLICE_CACHE[cache_key] = resolved
            return resolved
        return dict(_LEGACY_CHAPTER_SLICE_FALLBACK)

    resolved_map: dict[str, tuple[str, str]] = {}
    for ch in manifest.get("chapters") or []:
        if not isinstance(ch, dict):
            continue
        cid = str(ch.get("id") or "").strip().lower()
        inferred = _infer_chapter_slice_from_entry(ch)
        if inferred is None:
            continue
        if cid:
            resolved_map[cid] = inferred
        fname = str(ch.get("file") or "").strip()
        if fname:
            stem = Path(fname).stem.lower()
            resolved_map[stem] = inferred
            if "_" in stem:
                resolved_map.setdefault(stem.split("_", 1)[1], inferred)

    # Also honor optional explicit ecosystem_slice entries in active architecture's ecosystem_pages
    from scripts.manifest_utils import active_architecture

    active_arch = active_architecture(manifest)
    if isinstance(active_arch, dict):
        for page in active_arch.get("ecosystem_pages") or []:
            if isinstance(page, dict):
                spec = _parse_manifest_slice_spec(page.get("ecosystem_slice"))
                if spec is None:
                    continue
                for key_name in ("id", "slug", "file"):
                    val = str(page.get(key_name) or "").strip()
                    if val:
                        resolved_map[Path(val).stem.lower()] = spec

    # Zero-regression fallback for the historical 11 chapter tokens if not overridden
    for legacy_key, legacy_val in _LEGACY_CHAPTER_SLICE_FALLBACK.items():
        resolved_map.setdefault(legacy_key, legacy_val)
    return resolved_map


def _md_cell(val: object) -> str:
    if val is None or val == "":
        return "—"
    if isinstance(val, list):
        text = ", ".join(str(x) for x in val[:4])
    elif isinstance(val, dict):
        parts = [f"{k}={v}" for k, v in list(val.items())[:3] if v is not None]
        text = "; ".join(parts)
    else:
        text = str(val)
    return text.replace("|", "\\|").replace("\n", " ").strip() or "—"


def _pick_first(row: dict, keys: tuple[str, ...]) -> object:
    for k in keys:
        if k in row and row[k] not in (None, ""):
            return row[k]
    return None


def _extract_matrix_rows(matrix_obj: dict, subtable: str | None = None) -> list[dict]:
    if subtable and subtable in matrix_obj:
        node = matrix_obj[subtable]
        if isinstance(node, list):
            return [r for r in node if isinstance(r, dict)]
        if isinstance(node, dict) and isinstance(node.get("entries"), list):
            return [r for r in node["entries"] if isinstance(r, dict)]
    for key, val in matrix_obj.items():
        if key == "protocol_8_elements":
            continue
        if isinstance(val, list) and val and isinstance(val[0], dict):
            return val
        if isinstance(val, dict):
            if isinstance(val.get("entries"), list) and val["entries"]:
                return [r for r in val["entries"] if isinstance(r, dict)]
            for sub_val in val.values():
                if isinstance(sub_val, list) and sub_val and isinstance(sub_val[0], dict):
                    return sub_val
                if isinstance(sub_val, dict) and isinstance(sub_val.get("entries"), list):
                    return [r for r in sub_val["entries"] if isinstance(r, dict)]
    return []


def _format_metric_summary(row: dict) -> str:
    skip = {"model", "system", "name", "codec", "params", "architecture", "arch", "suite", "note", "notes", "source", "license", "provider"}
    parts: list[str] = []
    for k, v in row.items():
        if k in skip or v is None or isinstance(v, (dict, list)):
            continue
        parts.append(f"{k}: {v}")
        if len(parts) >= 3:
            break
    return " · ".join(parts) if parts else "—"


def _render_ecosystem_slice_table(
    snapshot: dict,
    kind: str,
    target: str,
    *,
    max_rows: int = 6,
    subtable: str | None = None,
    english: bool = False,
) -> str | None:
    cutoff = str(snapshot.get("snapshot_date") or "2026-12-25")
    limit = max(1, min(max_rows, 20))

    if kind == "section" and target == "api_lifecycle":
        rows = [r for r in snapshot.get("api_lifecycle_notices", []) if isinstance(r, dict)][:limit]
        if not rows:
            return None
        headers = (
            ("Provider", "API / Product", "Status", "Key Date / Note")
            if english
            else ("厂商", "API / 产品", "状态", "关键日期与备注")
        )
        lines = [
            f"| {' | '.join(headers)} |",
            "|---|---|---|---|",
        ]
        for r in rows:
            api_val = _pick_first(r, ("api", "apis", "product", "models"))
            date_val = _pick_first(r, ("scheduled_shutdown", "effective_date", "release_date", "notice_date"))
            note_val = r.get("note") or r.get("recommended_replacement") or ""
            detail = f"{date_val} · {note_val}".strip(" ·") if date_val else str(note_val or "—")
            lines.append(
                f"| {_md_cell(r.get('provider'))} | {_md_cell(api_val)} | {_md_cell(r.get('status'))} | {_md_cell(detail)} |"
            )
    elif kind == "section" and target == "license_gotchas":
        rows = [r for r in snapshot.get("four_layer_license_gotchas", []) if isinstance(r, dict)][:limit]
        if not rows:
            return None
        headers = (
            ("Code", "Layer / Scope", "Risk Summary")
            if english
            else ("编号", "层级 / 适用对象", "许可风险摘要")
        )
        lines = [f"| {' | '.join(headers)} |", "|---|---|---|"]
        for r in rows:
            code = _pick_first(r, ("id", "gotcha_id"))
            proj = _pick_first(r, ("project", "title", "name", "layer", "scope", "family"))
            code_lic = r.get("code")
            scope = f"{proj} ({code_lic})" if (proj and code_lic) else (proj or code_lic)
            summary = _pick_first(r, ("weight_or_dep_trap", "summary", "risk", "detail", "note", "description"))
            lines.append(f"| {_md_cell(code)} | {_md_cell(scope)} | {_md_cell(summary)} |")
    elif kind == "section" and target == "commercial_pricing":
        pricing = snapshot.get("commercial_voice_pricing_2026_12")
        if not isinstance(pricing, dict):
            return None
        rows = _extract_matrix_rows(pricing, subtable or "native_s2s_apis")[:limit]
        if not rows:
            return None
        headers = (
            ("Provider / API", "Unit & Rate", "Notes")
            if english
            else ("厂商 / API", "计费与单价", "说明")
        )
        lines = [f"| {' | '.join(headers)} |", "|---|---|---|"]
        for r in rows:
            name = _pick_first(r, ("api", "model", "provider", "architecture", "name"))
            rate = _format_metric_summary(r)
            note = _pick_first(r, ("note", "notes", "billing_unit"))
            lines.append(f"| {_md_cell(name)} | {_md_cell(rate)} | {_md_cell(note)} |")
    else:
        matrices = snapshot.get("sota_matrices", {})
        matrix_key = _MATRIX_ALIASES.get(target, target)
        matrix_obj = matrices.get(matrix_key) if isinstance(matrices, dict) else None
        if not isinstance(matrix_obj, dict):
            return None
        rows = _extract_matrix_rows(matrix_obj, subtable)[:limit]
        if not rows:
            return None
        headers = (
            ("Model / System", "Architecture / Params", "Key Metrics", "Notes")
            if english
            else ("代表模型 / 系统", "架构与规模", "核心同口径指标", "条件与说明")
        )
        lines = [f"| {' | '.join(headers)} |", "|---|---|---|---|"]
        for r in rows:
            model = _pick_first(r, ("model", "system", "name", "codec"))
            arch = " · ".join(
                str(x) for x in (_pick_first(r, ("architecture", "arch")), _pick_first(r, ("params", "size"))) if x
            ) or "—"
            metrics = _format_metric_summary(r)
            note = _pick_first(r, ("note", "notes", "suite", "license"))
            lines.append(f"| {_md_cell(model)} | {_md_cell(arch)} | {_md_cell(metrics)} | {_md_cell(note)} |")

    footer = (
        f"\n*Snapshot cutoff: `{cutoff}` · Representative slice (top {len(lines) - 2} entries); "
        f"see `ecosystem.html` for the full filterable board.*"
        if english
        else f"\n*快照截止：`{cutoff}` · 正文静态代表切片（前 {len(lines) - 2} 条）；完整可筛选台账见课程站 `ecosystem.html`。*"
    )
    return "\n".join(lines) + footer


def _parse_slice_directive(
    raw_spec: str,
    *,
    chapter_slice_map: dict[str, tuple[str, str]] | None = None,
) -> tuple[str, str, int, str | None, bool]:
    tokens = raw_spec.strip().split()
    kind = "matrix"
    target = ""
    max_rows = 6
    subtable: str | None = None
    english = False
    slice_map = chapter_slice_map if chapter_slice_map is not None else resolve_chapter_slice_map()

    for tok in tokens:
        if "=" in tok:
            k, _, v = tok.partition("=")
            kl = k.strip().lower()
            v = v.strip().strip("\"'")
            if kl == "max" and v.isdigit():
                max_rows = int(v)
            elif kl in ("matrix", "m"):
                kind, target = "matrix", v
            elif kl in ("section", "sec"):
                kind, target = "section", v
            elif kl in ("subtable", "sub"):
                subtable = v
            elif kl == "lang":
                english = v.lower().startswith("en")
        else:
            tl = tok.strip().lower()
            if tl in slice_map:
                kind, target = slice_map[tl]
            elif tl in _SECTION_SLICE_NAMES:
                kind, target = "section", tl
            elif not target:
                kind, target = "matrix", tok.strip()
    return kind, target, max_rows, subtable, english


def expand_ecosystem_slices(
    md_text: str,
    snapshot_path: str | Path | None = None,
    *,
    english: bool | None = None,
    manifest: dict | None = None,
) -> str:
    """Expand `<!-- ECOSYSTEM_SLICE: ... -->` directives into single-source Markdown tables.

    Ignores directives inside fenced or inline code blocks so documentation examples stay verbatim.
    """
    if "ECOSYSTEM_SLICE:" not in md_text:
        return md_text

    snap_file = Path(snapshot_path) if snapshot_path is not None else _DEFAULT_SNAPSHOT_PATH
    if not snap_file.is_file():
        return md_text
    snapshot = json.loads(snap_file.read_text(encoding="utf-8"))
    chapter_slice_map = resolve_chapter_slice_map(manifest)

    protected = _inline_and_block_code_ranges(md_text)
    p_starts = [a for a, _ in protected]
    p_ends = [b for _, b in protected]

    def _replace(match: re.Match) -> str:
        if _inside_sorted_ranges(p_starts, p_ends, match.start()):
            return match.group(0)
        kind, target, max_rows, subtable, parsed_en = _parse_slice_directive(
            match.group(1),
            chapter_slice_map=chapter_slice_map,
        )
        if not target:
            return match.group(0)
        rendered = _render_ecosystem_slice_table(
            snapshot,
            kind,
            target,
            max_rows=max_rows,
            subtable=subtable,
            english=parsed_en if english is None else bool(english),
        )
        return rendered if rendered is not None else match.group(0)

    return _ECOSYSTEM_SLICE_RE.sub(_replace, md_text)


def strip_tags(raw: str) -> str:
    return unescape(re.sub(r"<[^>]+>", "", raw)).strip()


def _collect_existing_ids(html_body: str) -> set[str]:
    return {m.group(2) for m in ID_ATTR_RE.finditer(html_body)}


def _tag_block_ranges(html_body: str, tag_names: frozenset[str]) -> list[tuple[int, int]]:
    """Return merged (start, end) ranges covering elements in ``tag_names`` and HTML comments."""
    stack: list[tuple[str, int]] = []
    ranges: list[tuple[int, int]] = []
    for match in HTML_TAG_RE.finditer(html_body):
        raw = match.group(0)
        if raw.startswith("<!--"):
            ranges.append((match.start(), match.end()))
            continue
        tag_match = TAG_NAME_RE.match(raw)
        if not tag_match:
            continue
        tag = tag_match.group(1).lower()
        if tag not in tag_names:
            continue
        if raw.startswith("</"):
            for idx in range(len(stack) - 1, -1, -1):
                if stack[idx][0] == tag:
                    _, start = stack[idx]
                    del stack[idx:]
                    ranges.append((start, match.end()))
                    break
        elif not raw.endswith("/>"):
            stack.append((tag, match.start()))
    ranges.extend((start, len(html_body)) for _, start in stack)
    return _merge_ranges(ranges)


def _mask_ranges(text: str, ranges: list[tuple[int, int]]) -> str:
    """Replace each (start, end) span with equal-length spaces, preserving newlines."""
    if not ranges:
        return text
    parts: list[str] = []
    cursor = 0
    for start, end in ranges:
        parts.append(text[cursor:start])
        parts.append(re.sub(r"[^\n]", " ", text[start:end]))
        cursor = end
    parts.append(text[cursor:])
    return "".join(parts)


def _overlaps_sorted_ranges(starts: list[int], ends: list[int], start: int, end: int) -> bool:
    idx = bisect_right(starts, start) - 1
    if idx >= 0 and ends[idx] > start:
        return True
    nxt = idx + 1
    if nxt < len(starts) and starts[nxt] < end:
        return True
    return False


def _prose_protected_ranges(html_body: str, *, include_code: bool = True) -> tuple[list[int], list[int]]:
    """Sorted (starts, ends) spans where prose auto-linking must never run."""
    tags = {"pre", "a", "audio", "figcaption", "script", "style", "summary", "h1", "h2", "h3", "h4", "h5", "h6"}
    if include_code:
        tags.add("code")
    block_ranges = _tag_block_ranges(html_body, frozenset(tags))
    tag_spans = [(m.start(), m.end()) for m in HTML_TAG_RE.finditer(html_body)]
    masked = _mask_ranges(html_body, _merge_ranges(block_ranges + tag_spans))
    math_spans = _math_ranges(masked)
    merged = _merge_ranges(block_ranges + tag_spans + math_spans)
    return [a for a, _ in merged], [b for _, b in merged]



def anchor_numbered_equations(html_body: str) -> tuple[str, set[str]]:
    """Anchor every display equation carrying \\tag{c-k} with unique id="eq-c-k"."""
    existing_ids = _collect_existing_ids(html_body)
    anchored_ids: set[str] = set()

    code_ranges = _tag_block_ranges(html_body, frozenset({"pre", "code", "script", "style"}))
    c_starts = [a for a, _ in code_ranges]
    c_ends = [b for _, b in code_ranges]

    def anchor_p(match: re.Match) -> str:
        if _inside_sorted_ranges(c_starts, c_ends, match.start()):
            return match.group(0)
        formula = match.group(1)
        tag_m = EQ_TAG_RE.search(formula)
        if not tag_m:
            return match.group(0)
        eq_id = f"eq-{tag_m.group(1)}"
        if eq_id in existing_ids:
            return match.group(0)
        existing_ids.add(eq_id)
        anchored_ids.add(eq_id)
        return f'<p id="{eq_id}" class="equation-anchor">{formula}</p>'

    html_body = DISPLAY_EQ_P_RE.sub(anchor_p, html_body)

    code_ranges = _tag_block_ranges(html_body, frozenset({"pre", "code", "script", "style"}))
    tag_spans = [(m.start(), m.end()) for m in HTML_TAG_RE.finditer(html_body)]
    blocked = _merge_ranges(code_ranges + tag_spans)
    b_starts = [a for a, _ in blocked]
    b_ends = [b for _, b in blocked]

    def anchor_embedded(match: re.Match) -> str:
        if _inside_sorted_ranges(b_starts, b_ends, match.start()):
            return match.group(0)
        formula = match.group(0)
        tag_m = EQ_TAG_RE.search(formula)
        if not tag_m:
            return formula
        eq_id = f"eq-{tag_m.group(1)}"
        if eq_id in existing_ids:
            return formula
        existing_ids.add(eq_id)
        anchored_ids.add(eq_id)
        return f'<span id="{eq_id}" class="equation-anchor">{formula}</span>'

    html_body = DISPLAY_EQ_ANY_RE.sub(anchor_embedded, html_body)
    return html_body, anchored_ids


def link_equation_references(
    html_body: str,
    eq_ids: set[str] | dict[str, str],
    *,
    english: bool = False,
) -> str:
    """Auto-link single and chained prose equation citations (including fullwidth parens) to #eq-c-k."""
    if not eq_ids:
        return html_body
    p_starts, p_ends = _prose_protected_ranges(html_body, include_code=True)
    nc_starts, nc_ends = _prose_protected_ranges(html_body, include_code=False)
    pattern = EQ_REF_EN_RE if english else EQ_REF_ZH_RE
    is_map = isinstance(eq_ids, dict)

    def resolve_target(eq_id: str) -> str | None:
        if is_map:
            return eq_ids.get(eq_id)
        return eq_id if eq_id in eq_ids else None

    def repl(match: re.Match) -> str:
        prefix = match.group(1)
        sep = match.group(2)
        chain = match.group(3)
        if _overlaps_sorted_ranges(p_starts, p_ends, match.start(1), match.end(1)):
            return match.group(0)
        if sep and _overlaps_sorted_ranges(p_starts, p_ends, match.start(2), match.end(2)):
            return match.group(0)

        chain_abs = match.start(3)
        tokens = list(_EQ_TOKEN_RE.finditer(chain))
        if not tokens:
            return match.group(0)

        if len(tokens) == 1:
            tok = tokens[0]
            num = tok.group("num_h") or tok.group("num_f")
            open_p = tok.group("open_h") or tok.group("open_f")
            close_p = tok.group("close_h") or tok.group("close_f")
            target = resolve_target(f"eq-{num}")
            if target is None:
                return match.group(0)
            tok_s, tok_e = chain_abs + tok.start(), chain_abs + tok.end()
            if tok.group("code"):
                if _overlaps_sorted_ranges(nc_starts, nc_ends, tok_s + 6, tok_e - 7):
                    return match.group(0)
            else:
                if _overlaps_sorted_ranges(p_starts, p_ends, match.start(), match.end()):
                    return match.group(0)
            label = f"{prefix}{open_p}{num}{close_p}" if open_p == "（" else f"{prefix} ({num})"
            return f'<a class="eq-ref" href="#{target}">{label}</a>'

        out: list[str] = [prefix, sep]
        cursor = 0
        any_linked = False
        for tok in tokens:
            if tok.start() > cursor:
                if _overlaps_sorted_ranges(p_starts, p_ends, chain_abs + cursor, chain_abs + tok.start()):
                    out.append(chain[cursor:])
                    cursor = len(chain)
                    break
                out.append(chain[cursor:tok.start()])
            tok_s, tok_e = chain_abs + tok.start(), chain_abs + tok.end()
            if tok.group("code"):
                chk_s, chk_e, span_s, span_e = nc_starts, nc_ends, tok_s + 6, tok_e - 7
            else:
                chk_s, chk_e, span_s, span_e = p_starts, p_ends, tok_s, tok_e
            num = tok.group("num_h") or tok.group("num_f")
            open_p = tok.group("open_h") or tok.group("open_f")
            close_p = tok.group("close_h") or tok.group("close_f")
            target = resolve_target(f"eq-{num}")
            if target is not None and not _overlaps_sorted_ranges(chk_s, chk_e, span_s, span_e):
                out.append(f'<a class="eq-ref" href="#{target}">{open_p}{num}{close_p}</a>')
                any_linked = True
            else:
                out.append(tok.group(0))
            cursor = tok.end()
        if cursor < len(chain):
            out.append(chain[cursor:])
        return "".join(out) if any_linked else match.group(0)

    return pattern.sub(repl, html_body)



def normalize_figure_key(raw_key: str) -> str:
    """Normalize a figure reference token (numeric, letter-suffixed, or teaching SVG label)."""
    norm_m = _FIG_NORM_RE.match(raw_key)
    if norm_m:
        return f"{int(norm_m.group(1))}{norm_m.group(2)}"
    svg_m = _FIG_SVG_NORM_RE.match(raw_key)
    if svg_m:
        chap_num = int(svg_m.group(1))
        hyphen = svg_m.group(3) or ""
        sub = svg_m.group(4)
        if sub is not None:
            return f"{chap_num}-SVG{hyphen}{int(sub)}"
        return f"{chap_num}-SVG"
    alpha_m = _FIG_ALPHA_NORM_RE.match(raw_key)
    if alpha_m:
        return f"{int(alpha_m.group(1))}-{alpha_m.group(2)}"
    return raw_key


def extract_svg_figure_keys(alt_text: str, *, english: bool = False) -> list[str]:
    """Extract canonical figure lookup keys from a teaching SVG's alt text (e.g. 图 4-SVG-1, Fig. 23-SVG1, 图3-A, 图168)."""
    if not alt_text:
        return []
    m = (ALT_SVG_LABEL_EN_RE if english else ALT_SVG_LABEL_ZH_RE).match(alt_text.strip())
    if not m:
        return []
    chap_num = int(m.group(1))
    svg_tok, hyphen, sub_num, alpha_tok = m.group(2), m.group(3), m.group(4), m.group(5)
    if svg_tok:
        if sub_num is not None:
            sub_val = int(sub_num)
            primary = f"{chap_num}-SVG-{sub_val}" if hyphen else f"{chap_num}-SVG{sub_val}"
            alias = f"{chap_num}-SVG{sub_val}" if hyphen else f"{chap_num}-SVG-{sub_val}"
            return [primary, alias]
        return [f"{chap_num}-SVG"]
    if alpha_tok:
        return [f"{chap_num}-{alpha_tok}"]
    return [str(chap_num)]


def _lookup_fig_id(fig_map: dict[str, str], raw_key: str) -> str | None:
    norm_key = normalize_figure_key(raw_key)
    fig_id = fig_map.get(norm_key)
    if fig_id:
        return fig_id
    svg_m = _FIG_SVG_NORM_RE.match(norm_key)
    if svg_m and svg_m.group(4) is not None:
        chap_num = int(svg_m.group(1))
        sub_val = int(svg_m.group(4))
        alt_key = f"{chap_num}-SVG{sub_val}" if svg_m.group(3) else f"{chap_num}-SVG-{sub_val}"
        return fig_map.get(alt_key)
    return None


def link_figure_references(html_body: str, fig_map: dict[str, str], *, english: bool = False) -> str:
    """Auto-link single, plural, and chained prose figure mentions (PNG & teaching SVG) outside code/links/captions/math."""
    if not fig_map:
        return html_body
    p_starts, p_ends = _prose_protected_ranges(html_body)

    def link_chain(match: re.Match, prefix: str, sep: str, chain: str, chain_abs: int) -> str:
        if _overlaps_sorted_ranges(p_starts, p_ends, match.start(), match.end()):
            return match.group(0)
        tokens = list(_FIG_TOKEN_RE.finditer(chain))
        if not tokens:
            return match.group(0)
        if len(tokens) == 1:
            fig_id = _lookup_fig_id(fig_map, tokens[0].group(0))
            if not fig_id:
                return match.group(0)
            return f'<a class="fig-ref" href="#{fig_id}">{match.group(0)}</a>'

        out: list[str] = [prefix, sep]
        cursor = 0
        any_linked = False
        for tok in tokens:
            if tok.start() > cursor:
                out.append(chain[cursor:tok.start()])
            raw_key = tok.group(0)
            fig_id = _lookup_fig_id(fig_map, raw_key)
            if fig_id:
                out.append(f'<a class="fig-ref" href="#{fig_id}">{raw_key}</a>')
                any_linked = True
            else:
                out.append(raw_key)
            cursor = tok.end()
        if cursor < len(chain):
            out.append(chain[cursor:])
        return "".join(out) if any_linked else match.group(0)

    if english:
        def repl_en(match: re.Match) -> str:
            if match.group(1) is not None:
                return link_chain(match, match.group(1), match.group(2), match.group(3), match.start(3))
            return link_chain(match, match.group(4), match.group(5), match.group(6), match.start(6))

        return FIG_REF_EN_RE.sub(repl_en, html_body)

    def repl_zh(match: re.Match) -> str:
        return link_chain(match, match.group(1), match.group(2), match.group(3), match.start(3))

    return FIG_REF_ZH_RE.sub(repl_zh, html_body)
