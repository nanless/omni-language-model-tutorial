#!/usr/bin/env python3
"""Read-only, fail-closed TeX & offline MathJax 3.2.2 preflight verifier for PDF & Markdown math.

Catches before headless Chrome printing:
1. Unbraced TeX double subscripts / double superscripts (including prime-after-superscript and
   prime-between-subscripts such as ``\\tau_{\\mathrm{mask}}'_{\\mathrm{mask},k}``) and unbalanced braces.
2. Chinese characters inside TeX formulas that are missing from ``scripts/pdf_math.js`` ``englishLabels``
   (which would otherwise fail inside Chrome SRE ``englishFormulaSpeech``).
3. Any ``<merror>`` node emitted by the repository's vendored offline MathJax 3.2.2
   (``scripts/vendor/mathjax-3.2.2/tex-svg.js`` + ``input/tex/extensions/boldsymbol.js``) via Node.js.

Usage (100% read-only; never writes to dist/ or invokes Chrome):
    PYTHONPATH=.venv/lib/python3.13/site-packages python3 scripts/verify_pdf_math_preflight.py --build-date 2026-12-25
"""
from __future__ import annotations

import argparse
import hashlib
import html as html_lib
import json
from pathlib import Path
import re
import shutil
import subprocess
import sys

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts import build_pdf, build_pdf_en, verify_phase2_conservation as vpc
from scripts.manifest_utils import active_volume_keys, edition_cutoff_date, load_manifest

_TEX_TEXT_MODE_CMDS = frozenset({
    "text", "textrm", "textbf", "textit", "texttt", "textup", "textsf", "textnormal",
    "mbox", "hbox", "tag",
})
_TEX_ONE_ARG_SCRIPT_CMDS = _TEX_TEXT_MODE_CMDS | frozenset({
    "mathrm", "mathbf", "mathcal", "mathbb", "mathsf", "mathit", "mathtt", "mathfrak",
    "mathscr", "boldsymbol", "bm", "operatorname",
    "hat", "widehat", "tilde", "widetilde", "bar", "overline", "underline", "vec",
    "dot", "ddot", "check", "acute", "grave", "breve", "mathring", "sqrt",
})
_TEX_TWO_ARG_SCRIPT_CMDS = frozenset({
    "frac", "dfrac", "tfrac", "binom", "dbinom", "tbinom", "overset", "underset", "stackrel",
})
_TEX_LIMIT_MODIFIER_CMDS = frozenset({"limits", "nolimits"})
_HAN_LABELS_CACHE: frozenset[str] | None = None

MARKDOWN_SCAN_DIRS = (
    "chapters",
    "chapters_en",
    "exercises",
    "exercises_en",
    "codes/chapters/ch00/research",
    "codes/chapters/ch00/research_en",
    "ecosystem",
    "docs",
    "docs/extensions",
)


def load_pdf_math_han_labels(pdf_math_js_path: Path | None = None) -> frozenset[str]:
    """Load the authoritative Chinese->English formula speech dictionary keys from pdf_math.js."""
    global _HAN_LABELS_CACHE
    target = pdf_math_js_path or build_pdf.PDF_MATH_SCRIPT
    if pdf_math_js_path is None and _HAN_LABELS_CACHE is not None:
        return _HAN_LABELS_CACHE
    src = target.read_text(encoding="utf-8")
    m = re.search(r"const\s+englishLabels\s*=\s*\{(.*?)\};", src, re.S)
    if m is None:
        raise RuntimeError(f"Unable to locate englishLabels in {target}")
    keys = frozenset(re.findall(r'"([^"]+)"\s*:', m.group(1)))
    if not keys:
        raise RuntimeError(f"Parsed empty englishLabels from {target}")
    if pdf_math_js_path is None:
        _HAN_LABELS_CACHE = keys
    return keys


def strip_outer_math_delimiters(raw_tex: str) -> tuple[str, bool]:
    """Match pdf_math.js HTML-entity decoding and strip outer $...$ / $$...$$ delimiters."""
    decoded = html_lib.unescape(raw_tex.replace("<", r"\lt ")).strip()
    if decoded.startswith("$$") and decoded.endswith("$$") and len(decoded) >= 4:
        return decoded[2:-2], True
    if decoded.startswith("$") and decoded.endswith("$") and len(decoded) >= 2:
        return decoded[1:-1], False
    return decoded, False


def strip_tex_comments(expr: str) -> str:
    out_lines: list[str] = []
    for line in expr.splitlines():
        i = 0
        n = len(line)
        cut = n
        while i < n:
            if line[i] == "\\":
                i += 2
                continue
            if line[i] == "%":
                cut = i
                break
            i += 1
        out_lines.append(line[:cut])
    return "\n".join(out_lines)


def find_tex_double_script(raw_tex: str) -> str | None:
    """Return a diagnostic reason if ``raw_tex`` has unbalanced braces or TeX double sub/superscripts."""
    inner, _is_display = strip_outer_math_delimiters(raw_tex)
    s = strip_tex_comments(inner)
    n = len(s)

    def _skip_ws(idx: int) -> int:
        while idx < n and s[idx].isspace():
            idx += 1
        return idx

    def _scan_text_group(open_brace_idx: int) -> tuple[int, str | None]:
        depth = 0
        i = open_brace_idx
        while i < n:
            ch = s[i]
            if ch == "\\":
                i += 2
                continue
            if ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
                if depth == 0:
                    return i + 1, None
            i += 1
        return n, "unbalanced braces in text/tag group"

    def _consume_atom(idx: int) -> tuple[int, str | None, bool]:
        """Consume one TeX atom at non-whitespace ``idx`` -> ``(next_idx, error, resets_scripts)``."""
        ch = s[idx]
        if ch == "{":
            end_k, err = _scan_math_list(idx + 1, expect_close=True)
            return end_k, err, True
        if ch == "\\":
            if idx + 1 >= n:
                return n, "trailing backslash", True
            nxt = s[idx + 1]
            if not nxt.isalpha():
                return idx + 2, None, True
            j = idx + 1
            while j < n and s[j].isalpha():
                j += 1
            cmd = s[idx + 1 : j]
            if j < n and s[j] == "*" and cmd in ("operatorname", "tag"):
                j += 1
            if cmd in _TEX_LIMIT_MODIFIER_CMDS:
                return j, None, False
            if cmd in ("left", "right"):
                k = _skip_ws(j)
                if k >= n:
                    return n, f"missing delimiter after \\{cmd}", True
                if s[k] == "\\":
                    m = k + 1
                    if m < n and s[m].isalpha():
                        while m < n and s[m].isalpha():
                            m += 1
                    elif m < n:
                        m += 1
                    return m, None, True
                return k + 1, None, True
            if cmd in _TEX_TEXT_MODE_CMDS:
                k = _skip_ws(j)
                if k < n and s[k] == "{":
                    end_k, err = _scan_text_group(k)
                    return end_k, err, True
                return j, None, True
            if cmd == "sqrt":
                k = _skip_ws(j)
                if k < n and s[k] == "[":
                    close_b = s.find("]", k + 1)
                    if close_b != -1:
                        k = _skip_ws(close_b + 1)
                if k < n and s[k] == "{":
                    end_k, err = _scan_math_list(k + 1, expect_close=True)
                    return end_k, err, True
                return j, None, True
            if cmd in _TEX_ONE_ARG_SCRIPT_CMDS:
                k = _skip_ws(j)
                if k < n and s[k] == "{":
                    end_k, err = _scan_math_list(k + 1, expect_close=True)
                    return end_k, err, True
                return j, None, True
            if cmd in _TEX_TWO_ARG_SCRIPT_CMDS:
                cur = j
                for _ in range(2):
                    k = _skip_ws(cur)
                    if k < n and s[k] == "{":
                        cur, err = _scan_math_list(k + 1, expect_close=True)
                        if err is not None:
                            return cur, err, True
                    else:
                        break
                return cur, None, True
            return j, None, True
        return idx + 1, None, True

    def _scan_math_list(start_idx: int, *, expect_close: bool) -> tuple[int, str | None]:
        i = start_idx
        has_sub = False
        has_sup = False
        while i < n:
            i = _skip_ws(i)
            if i >= n:
                break
            ch = s[i]
            if ch == "}":
                if expect_close:
                    return i + 1, None
                return i + 1, "unexpected closing brace '}'"
            if ch == "&":
                has_sub = False
                has_sup = False
                i += 1
                continue
            if ch == "'":
                if has_sup:
                    return i, "double superscript (prime after superscript)"
                while i < n and s[i] == "'":
                    i += 1
                has_sup = True
                continue
            if ch in ("_", "^"):
                if ch == "_" and has_sub:
                    return i, "double subscript"
                if ch == "^" and has_sup:
                    return i, "double superscript"
                if ch == "_":
                    has_sub = True
                else:
                    has_sup = True
                k = _skip_ws(i + 1)
                if k >= n or s[k] in ("_", "^", "}", "&"):
                    return k, f"missing argument for '{ch}'"
                if s[k] == "'":
                    return k, f"invalid prime directly after '{ch}'"
                end_k, err, _resets = _consume_atom(k)
                if err is not None:
                    return end_k, err
                i = end_k
                continue
            end_i, err, resets = _consume_atom(i)
            if err is not None:
                return end_i, err
            if resets:
                has_sub = False
                has_sup = False
            i = end_i
        if expect_close:
            return n, "unclosed opening brace '{'"
        return n, None

    _pos, error = _scan_math_list(0, expect_close=False)
    return error


def validate_pdf_math_sources_tex(
    sources: list[dict[str, str]],
    *,
    check_han_labels: bool = False,
) -> None:
    """Fail-closed TeX syntax and Chinese speech-dictionary validation."""
    han_labels = load_pdf_math_han_labels() if check_han_labels else frozenset()
    for item in sources:
        ident = item.get("id", "?")
        raw_tex = item.get("tex", "")
        reason = find_tex_double_script(raw_tex)
        if reason is not None:
            raise ValueError(f"Invalid TeX in math source {ident} ({reason}): {raw_tex[:140]!r}")
        if check_han_labels:
            inner, _ = strip_outer_math_delimiters(raw_tex)
            clean_inner = strip_tex_comments(inner)
            for han_run in re.findall(r"[\u3400-\u9fff]+", clean_inner):
                if han_run not in han_labels:
                    raise ValueError(
                        f"Untranslated Chinese formula annotation in math source {ident}: "
                        f"{han_run!r} not in scripts/pdf_math.js englishLabels ({raw_tex[:120]!r})"
                    )


def verify_math_sources_with_mathjax_node(
    sources: list[dict[str, str]],
    *,
    require_node: bool = True,
) -> int:
    """Compile unique TeX sources offline via local vendored MathJax 3.2.2 in Node and fail on <merror>."""
    validate_pdf_math_sources_tex(sources, check_han_labels=False)
    if not sources:
        return 0
    node_bin = (
        shutil.which("node")
        or next((p for p in ("/opt/homebrew/bin/node", "/usr/local/bin/node") if Path(p).is_file()), None)
    )
    if node_bin is None:
        if require_node:
            raise RuntimeError("Node.js binary not found for offline MathJax 3.2.2 preflight")
        return 0

    unique_payload: list[dict[str, object]] = []
    seen_keys: set[tuple[bool, str]] = set()
    for item in sources:
        inner, is_display = strip_outer_math_delimiters(item["tex"])
        key = (is_display, inner)
        if key in seen_keys:
            continue
        seen_keys.add(key)
        unique_payload.append({"id": item["id"], "display": is_display, "math": inner})

    js_runner = (
        'const fs = require("fs");\n'
        'global.MathJax = { startup: { typeset: false } };\n'
        'global.window = global;\n'
        'global.document = {\n'
        '  getElementById: () => null,\n'
        '  createElement: () => ({ style: {}, setAttribute: () => {} }),\n'
        '  head: { appendChild: () => {} },\n'
        '  body: {}, documentElement: {},\n'
        '  getElementsByTagName: () => [], querySelectorAll: () => []\n'
        '};\n'
        'global.DOMParser = function() { this.parseFromString = () => global.document; };\n'
        'global.navigator = { userAgent: "" };\n'
        'process.on("unhandledRejection", () => {});\n'
        'require(process.argv[1]);\n'
        'require(process.argv[2]);\n'
        'const { TeX } = MathJax._.input.tex_ts;\n'
        'const { MmlFactory } = MathJax._.core.MmlTree.MmlFactory;\n'
        'const { SerializedMmlVisitor } = MathJax._.core.MmlTree.SerializedMmlVisitor;\n'
        'const pkgs = (MathJax.config.tex.packages || [])'
        '.filter(p => p !== "noundefined" && p !== "autoload" && p !== "require").concat(["boldsymbol"]);\n'
        'const tex = new TeX({ packages: pkgs });\n'
        'const factory = new MmlFactory();\n'
        'tex.setMmlFactory(factory);\n'
        'const visitor = new SerializedMmlVisitor();\n'
        'const doc = { mmlFactory: factory };\n'
        'const items = JSON.parse(fs.readFileSync(0, "utf8"));\n'
        'const errors = [];\n'
        'for (const item of items) {\n'
        '  const node = tex.compile({ math: item.math, display: item.display, inputData: {} }, doc);\n'
        '  const mml = visitor.visitTree(node);\n'
        '  if (/<merror(?:\\s|>)/.test(mml)) {\n'
        '    const m = mml.match(/data-mjx-error="([^"]+)"/);\n'
        '    errors.push({ id: item.id, error: m ? m[1] : "merror", math: item.math.slice(0, 140) });\n'
        '    if (errors.length >= 10) break;\n'
        '  }\n'
        '}\n'
        'process.stdout.write(JSON.stringify({ checked: items.length, errors }));\n'
        'process.exit(0);\n'
    )
    proc = subprocess.run(
        [
            node_bin,
            "-e",
            js_runner,
            str(build_pdf.MATHJAX_SCRIPT),
            str(build_pdf.MATHJAX_DIR / "input" / "tex" / "extensions" / "boldsymbol.js"),
        ],
        input=json.dumps(unique_payload, ensure_ascii=False),
        capture_output=True,
        text=True,
        cwd=ROOT,
        timeout=60,
    )
    if proc.returncode != 0:
        raise RuntimeError(f"MathJax 3.2.2 Node preflight failed (exit {proc.returncode}): {proc.stderr[:400]}")
    result = json.loads(proc.stdout)
    errs = result.get("errors") or []
    if errs:
        first = errs[0]
        raise ValueError(
            f"MathJax 3.2.2 TeX error in math source {first['id']} ({first['error']}): {first['math']!r}"
        )
    return int(result.get("checked", len(unique_payload)))


def scan_markdown_tree_math(root: Path = ROOT) -> tuple[int, list[str]]:
    """Scan every $...$ / $$...$$ math span across all Markdown documents in MARKDOWN_SCAN_DIRS."""
    total_spans = 0
    errors: list[str] = []
    for doc_dir in MARKDOWN_SCAN_DIRS:
        target_dir = root / doc_dir
        if not target_dir.is_dir():
            continue
        for md_p in sorted(target_dir.glob("*.md")):
            if md_p.name.startswith("._"):
                continue
            txt = md_p.read_text(encoding="utf-8")
            masked = vpc.mask_fenced_and_inline_code(txt)
            for m_start, m_end in build_pdf._math_ranges(masked):
                total_spans += 1
                span = txt[m_start:m_end]
                reason = find_tex_double_script(span)
                if reason is not None:
                    line_no = txt.count("\n", 0, m_start) + 1
                    errors.append(
                        f"{md_p.relative_to(root).as_posix()}:{line_no}: {reason} in {span[:120]!r}"
                    )
    return total_spans, errors


def run_readonly_edition_preflight(
    build_date: str,
    *,
    english: bool = False,
    volumes: tuple[str, ...] | list[str] | None = None,
) -> dict[str, object]:
    """Build combined HTML in memory (zero disk writes) across all volumes and verify TeX + Han labels + MathJax 3.2.2 Node."""
    build_pdf.check_mathjax_assets()
    if volumes is not None:
        target_vols = tuple(volumes)
    else:
        manifest = load_manifest(ROOT)
        active_vols = active_volume_keys(manifest)
        if not active_vols:
            raise RuntimeError("No active pdf_volumes found in scripts/book_manifest.json")
        target_vols = tuple(active_vols)
    per_volume: dict[str, dict[str, object]] = {}
    total_spans = 0
    total_unique = 0
    total_bookmarks = 0

    for vol in target_vols:
        if english:
            html_text, outline = build_pdf_en.build_combined_html_en(build_date, volume=vol)
            source_digest = build_pdf_en.pdf_en_source_digest(volume=vol)
        else:
            html_text, outline = build_pdf.build_combined_html(build_date, volume=vol)
            source_digest = build_pdf.pdf_source_digest(volume=vol)

        html_bytes = html_text.encode("utf-8")
        html_sha256 = hashlib.sha256(html_bytes).hexdigest()
        sources = build_pdf.pdf_math_sources(html_text)
        validate_pdf_math_sources_tex(sources, check_han_labels=True)
        unique_checked = verify_math_sources_with_mathjax_node(sources, require_node=True)

        flat_bookmarks = build_pdf._flatten_outline_items(outline)
        h1 = len(outline)
        h2 = sum(len(ch.get("children", [])) for ch in outline)
        h3 = sum(len(sec.get("children", [])) for ch in outline for sec in ch.get("children", []))
        per_volume[vol] = {
            "source_digest": source_digest,
            "html_input_sha256": html_sha256,
            "html_bytes": len(html_bytes),
            "bookmarks_h1_h2_h3": (h1, h2, h3),
            "bookmarks_total": len(flat_bookmarks),
            "formula_spans_total": len(sources),
            "formula_unique_mathjax_checked": unique_checked,
        }
        total_spans += len(sources)
        total_unique += unique_checked
        total_bookmarks += len(flat_bookmarks)

    primary = per_volume.get(build_pdf.DEFAULT_PDF_VOLUME) or next(iter(per_volume.values()))
    return {
        "edition": "en" if english else "zh",
        "build_date": build_date,
        "volumes_checked": list(target_vols),
        "source_digest": primary["source_digest"],
        "html_input_sha256": primary["html_input_sha256"],
        "html_bytes": primary["html_bytes"],
        "bookmarks_h1_h2_h3": primary["bookmarks_h1_h2_h3"],
        "bookmarks_total": total_bookmarks,
        "formula_spans_total": total_spans,
        "formula_unique_mathjax_checked": total_unique,
        "volumes": per_volume,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--build-date", default=edition_cutoff_date())
    parser.add_argument(
        "--lang",
        choices=("zh", "en", "both"),
        default="both",
        help="Edition(s) to preflight-compile in memory: zh, en, or both (default: both).",
    )
    args = parser.parse_args(argv)

    md_spans, md_errors = scan_markdown_tree_math(ROOT)
    if md_errors:
        for err in md_errors[:20]:
            print(f"[FAIL] Markdown TeX error: {err}", file=sys.stderr)
        return 1

    summary: dict[str, object] = {
        "markdown_math_spans_checked": md_spans,
    }
    if args.lang in ("zh", "both"):
        summary["zh"] = run_readonly_edition_preflight(args.build_date, english=False)
    if args.lang in ("en", "both"):
        summary["en"] = run_readonly_edition_preflight(args.build_date, english=True)
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
