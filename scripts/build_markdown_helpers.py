"""Markdown syntax boundaries shared by both publishers, without publishing policy.

The pinned Markdown parser owns fence, indentation, list and heading grammar.
Math must be stashed before its table parser sees TeX ``|`` characters. Restore
math in parsed code as literal code, rather than guessing whether four spaces
mean a code block or a paragraph inside a list.
"""

from bisect import bisect_right
from functools import cache
import re
from html.parser import HTMLParser
from urllib.parse import urlparse

import markdown
from markdown.extensions import Extension
from markdown.extensions.fenced_code import FencedBlockPreprocessor
from markdown.inlinepatterns import BACKTICK_RE
from markdown.treeprocessors import Treeprocessor


INLINE_CODE_RE = re.compile(BACKTICK_RE, re.S)
ALLOWED_LINK_SCHEMES = {"http", "https", "mailto"}
MARKDOWN_EXTENSIONS = ("tables", "fenced_code", "sane_lists")
# Tokenize HTML tags, not arbitrary '<...>' in TeX. Quoted attributes may contain
# '<' and '>'; neither their values nor raw code contents are mathematical text.
HTML_TAG_RE = re.compile(
    r"<!--.*?-->|</?[A-Za-z][A-Za-z0-9:-]*(?=[\s>]|/>)"
    r'''(?:[^"'<>]|"[^"]*"|'[^']*')*>''', re.S)


class _Stash(list):
    def __init__(self, source, kind):
        super().__init__()
        self.prefix = "@@" + kind
        while self.prefix in source:
            self.prefix += "X"
        self.literal = set()

    def stash(self, value, literal=False):
        index = len(self)
        self.append(value)
        if literal:
            self.literal.add(index)
        return f"{self.prefix}{index}@@"

    def substitute(self, text, transform=lambda value, _index: value):
        return re.sub(re.escape(self.prefix) + r"(\d+)@@",
                      lambda m: transform(self[int(m[1])], int(m[1])), text)


def _raw_code_ranges(text):
    stack, ranges = [], []
    for match in HTML_TAG_RE.finditer(text):
        tag_match = re.match(r"</?([A-Za-z][A-Za-z0-9:-]*)", match[0])
        if not tag_match or tag_match[1].lower() not in {"pre", "code"}:
            continue
        tag = tag_match[1].lower()
        if match[0].startswith("</"):
            if stack and stack[-1][0] == tag:
                _, start = stack.pop()
                ranges.append((start, match.end()))
        elif not match[0].endswith("/>"):
            stack.append((tag, match.start()))
    ranges.extend((start, len(text)) for _, start in stack)
    return ranges


_FENCE_OPEN_LINE_RE = re.compile(r"^( {0,8})(`{3,}|~{3,})([^\n]*)$")
_LIST_ITEM_HEAD_RE = re.compile(r"^(?:[-*+]|\d+\.)[ \t]+\S")


def _fenced_block_spans(normalized):
    """Locate closed fenced code blocks (root 0-3 spaces, or 4-8 spaces inside a list)."""
    lines = normalized.splitlines(keepends=True)
    line_offsets = []
    pos = 0
    for ln in lines:
        line_offsets.append(pos)
        pos += len(ln)

    spans = []
    in_list = False
    i = 0
    n = len(lines)
    while i < n:
        raw = lines[i]
        stripped_nl = raw[:-1] if raw.endswith("\n") else raw
        m_open = _FENCE_OPEN_LINE_RE.match(stripped_nl)
        if m_open:
            indent_len = len(m_open.group(1))
            marker = m_open.group(2)
            info = m_open.group(3)
            valid_info = ("`" not in info) if marker[0] == "`" else True
            if valid_info and (indent_len <= 3 or in_list):
                close_re = re.compile(
                    rf"^ {{0,8}}{re.escape(marker[0])}{{{len(marker)},}}[ \t]*$"
                )
                j = i + 1
                while j < n:
                    cand = lines[j][:-1] if lines[j].endswith("\n") else lines[j]
                    if close_re.match(cand):
                        end_off = line_offsets[j] + len(lines[j])
                        spans.append((line_offsets[i], end_off, indent_len))
                        if indent_len == 0:
                            in_list = False
                        i = j + 1
                        break
                    j += 1
                else:
                    i += 1
                continue

        if not stripped_nl.strip():
            i += 1
            continue
        if _LIST_ITEM_HEAD_RE.match(stripped_nl):
            in_list = True
        elif not stripped_nl.startswith(" "):
            in_list = False
        i += 1
    return spans


def code_block_ranges(text):
    """Locate raw <pre>/<code> ranges plus root and list-nested fenced code blocks."""
    ranges = _raw_code_ranges(text)
    # Normalize line endings exactly as Markdown does, retaining source offsets
    # so protected code and subsequent line-number diagnostics stay unchanged.
    normalized, offsets, index = [], [0], 0
    while index < len(text):
        char = text[index]
        if char == "\r":
            index += 2 if text[index:index + 2] == "\r\n" else 1
            normalized.append("\n")
        else:
            index += 1
            normalized.append(char)
        offsets.append(index)
    normalized = "".join(normalized)
    ranges.extend(
        (offsets[start], offsets[min(end, len(normalized))])
        for start, end, _indent in _fenced_block_spans(normalized)
    )
    return ranges


def _math_ranges(text):
    """Paired dollar delimiters, respecting backslash parity and paragraph bounds.

    Blank paragraphs terminate an unmatched delimiter. This prevents a dollar
    in one code/prose paragraph from consuming a later unrelated equation;
    multiline equations within one paragraph remain supported.
    """
    delimiters = list(re.finditer(r"\$+", text))
    result, index = [], 0
    while index < len(delimiters):
        opening = delimiters[index]
        if len(opening[0]) not in (1, 2) or _backslashes_before(text, opening.start()) % 2:
            index += 1
            continue
        closing_index = index + 1
        while closing_index < len(delimiters):
            closing = delimiters[closing_index]
            if re.search(r"\n[ \t]*\n", text[opening.end():closing.start()]):
                break
            if (closing[0] == opening[0]
                    and not _backslashes_before(text, closing.start()) % 2):
                result.append((opening.start(), closing.end()))
                index = closing_index + 1
                break
            closing_index += 1
        else:
            index += 1
            continue
        if closing_index == len(delimiters) or not result or result[-1][0] != opening.start():
            index += 1
    return result


def _backslashes_before(text, position):
    start = position
    while start and text[start - 1] == "\\":
        start -= 1
    return position - start


def _inside_sorted_ranges(starts, ends, start, end=None):
    i = bisect_right(starts, start) - 1
    if i < 0:
        return False
    return (end <= ends[i]) if end is not None else (start < ends[i])


def _replace_non_overlapping(text, ordered_spans, tokens):
    pieces, cursor = [], 0
    for (start, end), token in zip(ordered_spans, tokens):
        pieces.append(text[cursor:start])
        pieces.append(token)
        cursor = end
    pieces.append(text[cursor:])
    return "".join(pieces)


def _merge_ranges(ranges):
    merged = []
    for start, end in sorted(ranges):
        if merged and start <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(end, merged[-1][1]))
        else:
            merged.append((start, end))
    return merged


def protect_code(md_text):
    """Protect native fences/backticks and raw HTML boundaries before math."""
    repo = _Stash(md_text, "CODETOKEN")
    ranges = code_block_ranges(md_text)
    math_ranges = _math_ranges(md_text)
    m_starts = [a for a, _ in math_ranges]
    m_ends = [b for _, b in math_ranges]
    ranges.extend((m.start(), m.end()) for m in HTML_TAG_RE.finditer(md_text)
                  if not _inside_sorted_ranges(m_starts, m_ends, m.start()))
    ranges.extend((m.start(), m.end()) for m in INLINE_CODE_RE.finditer(md_text)
                  if m.group(2))
    merged = _merge_ranges(ranges)
    tokens = [repo.stash(md_text[start:end]) for start, end in reversed(merged)]
    tokens.reverse()
    return _replace_non_overlapping(md_text, merged, tokens), repo


def restore_code(text, repo):
    return repo.substitute(text)


_LANGUAGE_BAR = re.compile(r"^🌐 [^\n]*\n?(?:[ \t]*\n)?", re.M)


def _strip_language_bar(text):
    """Drop the GitHub-only 中文 / English switch line; sites and the PDF have their own pills."""
    match = _LANGUAGE_BAR.search(text)
    if match is None or match.start() > 600:
        return text
    return text[:match.start()] + text[match.end():]


_CHAPTER_GITHUB_ANCHOR = re.compile(r'^<a name="sec-\d+[a-z]?(?:-\d+)+"></a>\r?\n(?:\r?\n)?', re.M)


def without_chapter_anchors(text):
    """Sites and monographs put the same ID directly on the heading instead."""
    if '<a name="sec-' not in text:
        return text
    ranges = _merge_ranges(code_block_ranges(text))
    starts = [a for a, _ in ranges]
    ends = [b for _, b in ranges]
    return _CHAPTER_GITHUB_ANCHOR.sub(
        lambda match: match[0] if _inside_sorted_ranges(starts, ends, match.start()) else "", text)


def shield_math(text):
    """Stash math before table parsing; retain original text for literal code."""
    text = without_chapter_anchors(_strip_language_bar(text))
    source = text
    text, code_repo = protect_code(text)
    repo = _Stash(source, "MATH")
    replacements = [(a - _backslashes_before(text, a), b, False)
                    for a, b in _math_ranges(text)]
    r_starts = [a for a, _, _ in replacements]
    r_ends = [b for _, b, _ in replacements]
    # Keep escape parity through Markdown's own backslash processing.
    for match in re.finditer(r"\\+\$", text):
        if len(match[0][:-1]) % 2 and not _inside_sorted_ranges(r_starts, r_ends, match.start()):
            replacements.append((match.start(), match.end(), True))
    ordered = sorted(replacements)
    tokens = [repo.stash(text[start:end], literal) for start, end, literal in reversed(ordered)]
    tokens.reverse()
    text = _replace_non_overlapping(text, [(s, e) for s, e, _ in ordered], tokens)
    return restore_code(text, code_repo), repo


def unshield_math(html, repo):
    """Restore TeX in prose, but original escaped text in parsed code nodes."""
    from html import escape
    code_ranges = _merge_ranges(_raw_code_ranges(html))
    c_starts = [a for a, _ in code_ranges]
    c_ends = [b for _, b in code_ranges]
    def restore(match):
        index = int(match[1])
        value = repo[index]
        if _inside_sorted_ranges(c_starts, c_ends, match.start()):
            return escape(value, quote=True)
        return value if index in repo.literal else value.replace("<", r"\lt ")
    return re.sub(re.escape(repo.prefix) + r"(\d+)@@", restore, html)


_BQ_LINE_RE = re.compile(r"^([ \t]*>(?:[ \t]*>)*)(.*)$")
_BQ_FENCE_RE = re.compile(r"^[ \t]*(`{3,}|~{3,})")
_BQ_LIST_ITEM_RE = re.compile(r"^[ \t]*(?:[-*+]|\d+\.)[ \t]+\S")
_BQ_HR_RE = re.compile(r"^[ \t]*([-*_])(?:[ \t]*\1){2,}[ \t]*$")


def normalize_blockquote_lists(text):
    """Ensure a blank blockquote separator line precedes a list inside a blockquote.

    Python-Markdown merges ``> - item`` or ``> 1. item`` into the preceding
    blockquote paragraph unless separated by a blank ``>`` line. Applied only
    outside fenced code blocks and raw ``<pre>``/``<code>`` blocks.
    """
    if ">" not in text:
        return text
    ranges = _merge_ranges(code_block_ranges(text))
    starts = [a for a, _ in ranges]
    ends = [b for _, b in ranges]

    out = []
    offset = 0
    bq_fence_char = None
    bq_fence_len = 0
    prev_bq_depth = 0
    prev_bq_nonblank = False
    in_bq_list = False

    for raw_line in text.splitlines(keepends=True):
        line_start = offset
        offset += len(raw_line)
        if raw_line.endswith("\r\n"):
            line, eol = raw_line[:-2], "\r\n"
        elif raw_line.endswith("\n"):
            line, eol = raw_line[:-1], "\n"
        elif raw_line.endswith("\r"):
            line, eol = raw_line[:-1], "\r"
        else:
            line, eol = raw_line, ""

        if _inside_sorted_ranges(starts, ends, line_start):
            prev_bq_depth = 0
            prev_bq_nonblank = False
            in_bq_list = False
            out.append(raw_line)
            continue

        match = _BQ_LINE_RE.match(line)
        if not match:
            bq_fence_char = None
            bq_fence_len = 0
            prev_bq_depth = 0
            prev_bq_nonblank = False
            in_bq_list = False
            out.append(raw_line)
            continue

        prefix, rest = match.group(1), match.group(2)
        depth = prefix.count(">")

        fence_m = _BQ_FENCE_RE.match(rest)
        if fence_m:
            marker = fence_m.group(1)
            if bq_fence_char is None:
                bq_fence_char = marker[0]
                bq_fence_len = len(marker)
            elif marker[0] == bq_fence_char and len(marker) >= bq_fence_len and rest[fence_m.end():].strip() == "":
                bq_fence_char = None
                bq_fence_len = 0
            prev_bq_depth = depth
            prev_bq_nonblank = False
            in_bq_list = False
            out.append(raw_line)
            continue

        if bq_fence_char is not None:
            out.append(raw_line)
            continue

        if not rest.strip():
            prev_bq_depth = depth
            prev_bq_nonblank = False
            in_bq_list = False
            out.append(raw_line)
            continue

        is_hr = bool(_BQ_HR_RE.match(rest))
        is_list_item = (not is_hr) and bool(_BQ_LIST_ITEM_RE.match(rest))

        if is_list_item:
            if prev_bq_nonblank and prev_bq_depth == depth and not in_bq_list:
                out.append(prefix + (eol or "\n"))
            in_bq_list = True
            prev_bq_nonblank = True
        else:
            if depth != prev_bq_depth or rest.lstrip().startswith("#"):
                in_bq_list = False
            if not in_bq_list:
                prev_bq_nonblank = not is_hr

        prev_bq_depth = depth
        out.append(raw_line)

    return "".join(out)


_TOP_LIST_ITEM_RE = re.compile(r"^(?:[-*+]|\d+\.)[ \t]+\S")
_ORDERED_TOP_ITEM_RE = re.compile(r"^(\d+)\.[ \t]+\S")
_NESTED_23_BULLET_RE = re.compile(r"^( {2,3})([-*+][ \t]+\S.*)$")
_CONT_23_RE = re.compile(r"^( {2,3})(\S.*)$")
_NON_PROSE_START_RE = re.compile(
    r"^(?:#|>|\||`{3}|~{3}|<|!\[|[-*+][ \t]|\d+\.[ \t]|---+|\*\*\*+|___+)"
)


def _split_eol(raw_line):
    if raw_line.endswith("\r\n"):
        return raw_line[:-2], "\r\n"
    if raw_line.endswith("\n"):
        return raw_line[:-1], "\n"
    if raw_line.endswith("\r"):
        return raw_line[:-1], "\r"
    return raw_line, ""


def normalize_nested_list_indent(text, math_prefix=None):
    """Promote 2- or 3-space list continuations/nested bullets to 4 spaces.

    CommonMark/GFM allows 3-space nested bullets and continuations under ``1. ``
    items, whereas Python-Markdown requires 4 spaces (default ``tab_length=4``).
    Applied strictly outside fenced code blocks and raw ``<pre>``/``<code>`` blocks.
    Also bridges a single unindented prose paragraph inside an ordered item when
    preceded by indented continuation and followed directly by ``(N+1). ``.
    """
    ranges = _merge_ranges(code_block_ranges(text))
    starts = [a for a, _ in ranges]
    ends = [b for _, b in ranges]

    def _is_non_prose(ln):
        if _NON_PROSE_START_RE.match(ln):
            return True
        if math_prefix and ln.startswith(math_prefix):
            return True
        return False

    raw_lines = text.splitlines(keepends=True)
    offsets = []
    pos = 0
    for rl in raw_lines:
        offsets.append(pos)
        pos += len(rl)

    out = []
    in_top_list = False
    in_nested_23 = False
    last_ol_num = None
    saw_indented_cont = False

    i = 0
    n = len(raw_lines)
    while i < n:
        raw_line = raw_lines[i]
        line_start = offsets[i]
        line, eol = _split_eol(raw_line)

        if _inside_sorted_ranges(starts, ends, line_start):
            r_idx = bisect_right(starts, line_start) - 1
            r_start, r_end = starts[r_idx], ends[r_idx]
            open_indent = len(text[r_start:r_end]) - len(text[r_start:r_end].lstrip(" "))
            if in_top_list and open_indent > 0:
                pad = " " * max(0, 4 - open_indent)
                while i < n and offsets[i] < r_end:
                    cl, ce = _split_eol(raw_lines[i])
                    out.append((pad + cl + ce) if cl.strip() else raw_lines[i])
                    i += 1
                in_nested_23 = False
                saw_indented_cont = True
                continue
            in_top_list = False
            in_nested_23 = False
            last_ol_num = None
            saw_indented_cont = False
            out.append(raw_line)
            i += 1
            continue

        if not line.strip():
            in_nested_23 = False
            out.append(raw_line)
            i += 1
            continue

        m_ol = _ORDERED_TOP_ITEM_RE.match(line)
        if m_ol:
            in_top_list = True
            in_nested_23 = False
            last_ol_num = int(m_ol.group(1))
            saw_indented_cont = False
            out.append(raw_line)
            i += 1
            continue

        if _TOP_LIST_ITEM_RE.match(line):
            in_top_list = True
            in_nested_23 = False
            last_ol_num = None
            saw_indented_cont = False
            out.append(raw_line)
            i += 1
            continue

        if in_top_list:
            m_nested = _NESTED_23_BULLET_RE.match(line)
            if m_nested:
                in_nested_23 = True
                saw_indented_cont = True
                out.append("    " + m_nested.group(2) + eol)
                i += 1
                continue
            if line.startswith(" "):
                if in_nested_23 and re.match(r"^ {4,5}\S", line):
                    saw_indented_cont = True
                    out.append("  " + line + eol)
                elif not in_nested_23 and (m_cont := _CONT_23_RE.match(line)):
                    saw_indented_cont = True
                    out.append("    " + m_cont.group(2) + eol)
                else:
                    saw_indented_cont = True
                    out.append(raw_line)
                i += 1
                continue
            if (
                last_ol_num is not None
                and saw_indented_cont
                and not _is_non_prose(line)
            ):
                j = i + 1
                while j < n:
                    jl, _ = _split_eol(raw_lines[j])
                    if not jl.strip():
                        break
                    if (
                        jl.startswith(" ")
                        or _is_non_prose(jl)
                        or _inside_sorted_ranges(starts, ends, offsets[j])
                    ):
                        j = -1
                        break
                    j += 1
                if j != -1:
                    k = j
                    while k < n and not _split_eol(raw_lines[k])[0].strip():
                        k += 1
                    if k < n:
                        kl, _ = _split_eol(raw_lines[k])
                        m_next = _ORDERED_TOP_ITEM_RE.match(kl)
                        if m_next and int(m_next.group(1)) == last_ol_num + 1:
                            for idx in range(i, j):
                                pl, pe = _split_eol(raw_lines[idx])
                                out.append("    " + pl + pe)
                            i = j
                            continue
            # Non-indented non-list line terminates the top-level list
            in_top_list = False
            in_nested_23 = False
            last_ol_num = None
            saw_indented_cont = False

        out.append(raw_line)
        i += 1

    return "".join(out)


def _shield_indented_fences(text):
    """Pre-render indented fenced code blocks so Python-Markdown keeps <pre><code> inside <li>."""
    normalized = text.replace("\r\n", "\n").replace("\r", "\n")
    indented_spans = [
        (start, end, indent_len)
        for start, end, indent_len in _fenced_block_spans(normalized)
        if indent_len > 0
    ]
    if not indented_spans:
        return text, None

    ifence_repo = _Stash(normalized, "IFENCE")
    ordered = []
    tokens = []
    for start, end, indent_len in indented_spans:
        block = normalized[start:end]
        dedented_lines = []
        for raw_ln in block.splitlines(keepends=True):
            ln, eol = _split_eol(raw_ln)
            strip_n = min(indent_len, len(ln) - len(ln.lstrip(" ")))
            dedented_lines.append(ln[strip_n:] + (eol or "\n"))
        rendered_pre = markdown.markdown("".join(dedented_lines), extensions=("fenced_code",))
        tok = ifence_repo.stash(rendered_pre)
        ordered.append((start, end))
        tokens.append(f"\n{' ' * max(4, indent_len)}{tok}\n\n")
    return _replace_non_overlapping(normalized, ordered, tokens), ifence_repo


def _unshield_indented_fences(html, ifence_repo):
    if ifence_repo is None:
        return html
    html = re.sub(
        r"<p>\s*" + re.escape(ifence_repo.prefix) + r"(\d+)@@\s*</p>",
        lambda m: ifence_repo[int(m[1])],
        html,
    )
    return ifence_repo.substitute(html)


def render_markdown(text):
    protected, repo = shield_math(text)
    protected = normalize_blockquote_lists(protected)
    protected = normalize_nested_list_indent(protected, math_prefix=repo.prefix)
    protected, ifence_repo = _shield_indented_fences(protected)
    html = markdown.markdown(protected, extensions=MARKDOWN_EXTENSIONS)
    html = _unshield_indented_fences(html, ifence_repo)
    return unshield_math(html, repo)


@cache
def _math_punctuation_pattern():
    """Build the N7 punctuation class only when a quality gate requests it."""
    from unicodedata import category

    # CJK punctuation, vertical forms, CJK compatibility forms, small forms,
    # and fullwidth/halfwidth punctuation. Their other code points include
    # letters, currency, and mathematical symbols, which this rule leaves alone.
    blocks = ((0x3000, 0x303F), (0xFE10, 0xFE1F), (0xFE30, 0xFE4F),
              (0xFE50, 0xFE6F), (0xFF01, 0xFF65))
    # The shared prose quotation marks and the fullwidth range sign occur
    # outside the selected punctuation classes.
    marks = list("“”‘’～")
    for first, last in blocks:
        for point in range(first, last + 1):
            char = chr(point)
            if category(char).startswith("P"):
                marks.append(char)
    return re.compile("[" + re.escape("".join(marks)) + "]")


def math_punctuation_issues(text):
    """Inspect math actually parsed in prose; code samples may reproduce invalid TeX."""
    punctuation = _math_punctuation_pattern()
    if not punctuation.search(text):
        return []
    protected, repo = shield_math(text)
    flagged = {i for i, value in enumerate(repo)
               if i not in repo.literal and punctuation.search(value)}
    if not flagged:
        return []
    html = markdown.markdown(protected, extensions=MARKDOWN_EXTENSIONS)
    ranges = _merge_ranges(_raw_code_ranges(html))
    starts = [a for a, _ in ranges]
    ends = [b for _, b in ranges]
    issues = []
    for match in re.finditer(re.escape(repo.prefix) + r"(\d+)@@", html):
        index = int(match[1])
        if index in flagged and not _inside_sorted_ranges(starts, ends, match.start()):
            value = repo[index]
            hit = punctuation.search(value)
            excerpt = value[max(0, hit.start()-24):hit.end()+24].replace("\n", " ")
            issues.append(f"N7: Chinese punctuation {hit[0]!r} in TeX: {excerpt}")
    return issues


def parsed_markdown_headings(text):
    """Return raw heading labels selected by Markdown, not a second fence scanner.

    Only syntax recognition is shared. Each publisher/validator still owns its
    labels, expected quantities, historical aliases and anchor calculations.
    """
    protected, repo = shield_math(text)
    records = []
    class Collect(Treeprocessor):
        def run(self, root):
            records.extend((int(node.tag[1]), repo.substitute(node.text or "").strip())
                           for node in root.iter()
                           if re.fullmatch(r"h[1-6]", node.tag))
    class HeadingExtension(Extension):
        def extendMarkdown(self, md):
            md.treeprocessors.register(Collect(md), "tutorial_heading_source", 25)
    markdown.markdown(protected, extensions=[*MARKDOWN_EXTENSIONS, HeadingExtension()])
    return records


def map_table_cell_text(html, transform):
    """Map table label text only, excluding attributes, pre and existing links."""
    starts = [0] + [m.end() for m in re.finditer("\n", html)]
    edits = []
    class CellText(HTMLParser):
        def __init__(self):
            super().__init__(convert_charrefs=False)
            self.stack = []

        def handle_starttag(self, tag, attrs):
            if tag in {"table", "th", "td", "pre", "a"}:
                self.stack.append(tag)

        def handle_endtag(self, tag):
            if tag in self.stack:
                # A closed parent also closes any tracked children.
                position = len(self.stack) - 1 - self.stack[::-1].index(tag)
                del self.stack[position:]

        def handle_data(self, data):
            if ("table" in self.stack and ({"th", "td"} & set(self.stack))
                    and not {"pre", "a"} & set(self.stack)):
                line, column = self.getpos()
                start = starts[line - 1] + column
                edits.append((start, start + len(data), transform(data)))
    parser = CellText()
    parser.feed(html)
    parser.close()
    for start, end, replacement in reversed(edits):
        html = html[:start] + replacement + html[end:]
    return html


def validate_url_schemes(html):
    """只允许相对链接以及 http、https、mailto 外链。"""
    class TargetParser(HTMLParser):
        def __init__(self):
            super().__init__(convert_charrefs=True)
            self.targets = []

        def handle_starttag(self, _tag, attrs):
            self.targets.extend((key, value) for key, value in attrs
                                if key.lower() in {"href", "src"} and value is not None)

    parser = TargetParser()
    parser.feed(html)
    for attribute, value in parser.targets:
        parsed = urlparse(value.strip())
        scheme = parsed.scheme.lower()
        if parsed.netloc and not scheme:
            raise ValueError(f"不允许省略协议的外部 {attribute}：{value}")
        if scheme and scheme not in ALLOWED_LINK_SCHEMES:
            raise ValueError(f"不安全或不支持的 {attribute} 协议：{scheme}")
