"""Shared Markdown, disclosure, equation-anchor, and figure-reference renderers for Web & PDF editions.

Pure content-rendering primitives consumed by both `scripts/build_site.py` and `scripts/build_pdf.py`,
strictly isolated from web-only navigation, search, CSS, and legacy HTML redirect routing so site-only
changes never invalidate PDF source digests.
"""
from __future__ import annotations

from bisect import bisect_right
from html import unescape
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
EQ_TAG_RE = re.compile(r"\\tag\{(\d+[a-z]?-\d+[a-z]?)\}")
_EQ_TOKEN_PAT = r"(?:<code>(?:\(\d+[a-z]?-\d+[a-z]?\)|（\d+[a-z]?-\d+[a-z]?）)</code>|\(\d+[a-z]?-\d+[a-z]?\)|（\d+[a-z]?-\d+[a-z]?）)"
_EQ_TOKEN_RE = re.compile(
    r"(?P<code><code>)?(?:(?P<open_h>\()(?P<num_h>\d+[a-z]?-\d+[a-z]?)(?P<close_h>\))"
    r"|(?P<open_f>（)(?P<num_f>\d+[a-z]?-\d+[a-z]?)(?P<close_f>）))(?(code)</code>)"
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
_FIG_TOKEN_PAT = r"\d+(?:[a-z](?![a-zA-Z])|-\d+)?(?!\d)(?!\.\d)"
_FIG_TOKEN_RE = re.compile(_FIG_TOKEN_PAT)
_FIG_NORM_RE = re.compile(r"^(\d+)([a-z]?)$")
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
    r"✅|参考答案|参考解答|完整解答|解答(?=[：:（(\s]|$)|答案(?=[：:（(\s]|$)|"
    r"\b(?:reference\s+(?:answer|solution)|worked\s+solution|solutions?|answers?)\b",
    re.I,
)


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
        return _base_render_markdown(text)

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
        return _base_render_markdown(text)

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
    return outer_html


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


def _update_details_open_tag(open_tag: str, add_classes: list[str], *, force_open: bool) -> str:
    """Merge ``add_classes`` into a ``<details ...>`` opening tag and optionally force ``open``."""
    inner = open_tag[len("<details"):-1]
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

    if force_open and not _OPEN_ATTR_RE.search(_QUOTED_ATTR_VAL_RE.sub("", inner)):
        inner = f"{inner} open"
    return f"<details{inner}>"


def enhance_details(
    html_body: str,
    *,
    force_open: bool = False,
    pdf_box_classes: bool = False,
) -> str:
    """Add semantic disclosure classes to content <details> blocks and optionally force ``open`` for PDF.

    Skips ``<details>`` inside ``<pre>``/``<code>``/``<script>``/``<style>`` as well as the
    navigation ``.sidebar-drawer`` element.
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
        summary_text = strip_tags(sum_m.group(2)) if sum_m else ""
        kind = _classify_details_kind(existing_classes, summary_text)

        add_classes = ["tutorial-disclosure"]
        if kind == "hint":
            add_classes.append("tutorial-hint")
            if pdf_box_classes:
                add_classes.append("tutorial-hint-box")
        elif kind == "solution":
            add_classes.append("tutorial-solution")
            if pdf_box_classes:
                add_classes.append("tutorial-solution-box")

        updated = _update_details_open_tag(raw, add_classes, force_open=force_open)
        if updated != raw:
            edits.append((match.start(), match.end(), updated))

    if not edits:
        return html_body
    out: list[str] = []
    cursor = 0
    for start, end, replacement in edits:
        out.append(html_body[cursor:start])
        out.append(replacement)
        cursor = end
    out.append(html_body[cursor:])
    return "".join(out)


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



def link_figure_references(html_body: str, fig_map: dict[str, str], *, english: bool = False) -> str:
    """Auto-link single, plural, and chained prose figure mentions to #fig-N outside code/links/captions/math."""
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
            raw_key = tokens[0].group(0)
            norm_m = _FIG_NORM_RE.match(raw_key)
            norm_key = f"{int(norm_m.group(1))}{norm_m.group(2)}" if norm_m else raw_key
            fig_id = fig_map.get(norm_key)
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
            norm_m = _FIG_NORM_RE.match(raw_key)
            norm_key = f"{int(norm_m.group(1))}{norm_m.group(2)}" if norm_m else raw_key
            fig_id = fig_map.get(norm_key)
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
