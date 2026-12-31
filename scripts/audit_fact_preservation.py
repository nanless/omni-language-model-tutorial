#!/usr/bin/env python3
"""Fact-preservation, single-source cutoff date, and Formula Diff Guard auditor.

Guards the Chinese-first rewrite (Phase A) and bilingual release (Phase B/C) against
silent factual loss, formula corruption, denylisted arXiv leakage, and cutoff date drift.

Checks:
  (a) Denylisted arXiv IDs (21 IDs in book_manifest.json): 0 leaks across the repo.
  (b) Cross-file `edition_cutoff_date` consistency:
      `scripts/book_manifest.json` vs `reports/snapshots/2026-12.json` vs
      `README.md` vs `README_EN.md` vs `chapters/00_overview.md` vs
      `chapters_en/00_overview.md` vs `AGENTS.md` vs `AGENTS_EN.md`.
  (c) Optional `--baseline-ref <git-ref>` diff on Chinese chapters:
      - Numeric + unit fact set diff (detects silently dropped measurements/constants).
      - Formula Diff Guard on block-level equations (`$$...$$`): flags sign/polarity flips,
        relational operator flips, log-base/function swaps, summation/integral bounds changes,
        normalization denominator changes, and removed symbols/tagged equations.

Usage:
    python3 scripts/audit_fact_preservation.py
    python3 scripts/audit_fact_preservation.py --chapters chapters/03_neural-codecs-tokenizers.md
    python3 scripts/audit_fact_preservation.py --baseline-ref HEAD --mode check
    python3 scripts/audit_fact_preservation.py --baseline-ref HEAD --mode report --json
"""
from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import asdict, dataclass
import json
from pathlib import Path
import re
import subprocess
import sys
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from codes.chapters.ch00.io_contracts import strict_json_loads
from scripts.manifest_utils import (
    authored_chapters,
    authored_exercise_docs,
    edition_cutoff_date,
    exercise_doc_path,
    load_manifest,
    workflow_stage,
)
from scripts.style_lint import URL_RE, mask_fenced_code

SKIP_DIR_NAMES = frozenset({
    ".git",
    ".venv",
    ".agents",
    "__pycache__",
    "site",
    "site_en",
    "tmp",
    "_downloads",
    "node_modules",
    "dist",
})

ISO_DATE_PATTERN = r"\d{4}-\d{2}-\d{2}"
ZH_CUTOFF_RE = re.compile(rf"信息截止日期(?:为|[：:])\s*[*`]*({ISO_DATE_PATTERN})[*`]*")
EN_CUTOFF_RE = re.compile(
    rf"(?:Information\s+cutoff|Cutoff)(?:\s+(?:date\s+)?(?:of|is)|[：:\s])+\s*[*`]*({ISO_DATE_PATTERN})[*`]*",
    re.IGNORECASE,
)
BADGE_CUTOFF_RE = re.compile(r"Cutoff-(\d{4})--(\d{2})--(\d{2})")

# Numeric + unit facts (e.g., 24 kHz, 1,150 ms, 98.09 dB, 16-bit, 500 bps, $0.05/min, 3.7 GiB)
UNIT_ALT = (
    r"kHz|MHz|GHz|Hz|ms|μs|us|kbps|Mbps|Gbps|bps|dB|GiB|MiB|KiB|TiB|"
    r"GB/s|MB/s|TB/s|GB|MB|KB|TB|bits?|tok/s|tokens/s|FPS|fps|NFE|RTFx|"
    r"cm|mm|m/s|deg|°|%|×|x"
)
NUM_UNIT_RE = re.compile(
    rf"(?<![A-Za-z0-9_.])(-?\d{{1,3}}(?:,\d{{3}})+(?:\.\d+)?|-?\d+(?:\.\d+)?)\s*-?\s*({UNIT_ALT})(?![A-Za-z0-9_])"
)
USD_RATE_RE = re.compile(
    r"\$\s*(\d+(?:\.\d+)?)\s*/\s*(min|1M|hour|hr|s|track|song|曲|条|字符|UTF-8\s*bytes)",
    re.IGNORECASE,
)

TAG_RE = re.compile(r"\\tag\{([^}]+)\}")
GREEK_SYMBOL_RE = re.compile(
    r"\\(?:alpha|beta|gamma|delta|epsilon|varepsilon|zeta|eta|theta|vartheta|iota|kappa|"
    r"lambda|mu|nu|xi|pi|varpi|rho|varrho|sigma|varsigma|tau|upsilon|phi|varphi|chi|psi|omega|"
    r"Gamma|Delta|Theta|Lambda|Xi|Pi|Sigma|Upsilon|Phi|Psi|Omega|ell|varnothing|partial|nabla)(?![A-Za-z])"
)
BOLD_OR_CAL_RE = re.compile(r"\\(?:mathbf|boldsymbol|mathcal|mathbb)\{[A-Za-z0-9_\\]+\}")
REL_OP_RE = re.compile(r"\\(?:leq|le|geq|ge|approx|equiv|neq|ne|propto|sim)(?![A-Za-z])|[<>]")
LOG_FN_RE = re.compile(
    r"\\log_\{?10\}?|\\log_\{?2\}?|\\log(?![A-Za-z])|\\ln(?![A-Za-z])|\\exp(?![A-Za-z])|"
    r"\\sin(?![A-Za-z])|\\cos(?![A-Za-z])|\\tan(?![A-Za-z])|\\tanh(?![A-Za-z])|"
    r"\\sigma(?![A-Za-z])|\\mathbb\{E\}|\\arg\\max(?![A-Za-z])|\\arg\\min(?![A-Za-z])|"
    r"\\operatorname\{[A-Za-z0-9_]+\}"
)
BOUNDED_OP_RE = re.compile(r"\\(?:sum|prod|int|lim|max|min|mathbb\{E\})(?![A-Za-z])")
DETAILS_BLOCK_RE = re.compile(r"<details\b[^>]*>.*?</details>", re.S | re.I)
FP_RESIDUAL_SCI_RE = re.compile(
    r"(?:(?:-?\d+(?:\.\d+)?)\s*(?:[eE]\s*-\s*1[0-8]|(?:\\times|×)\s*10\^\{?-1[0-8]\}?)|10\^\{?-1[0-8]\}?)"
)
FP_RESIDUAL_LATEX_TERM_RE = re.compile(
    r"(?:[+\-<>]|\\(?:le|leq|ge|geq|approx|sim|pm))?\s*"
    r"(?:\d+(?:\.\d+)?\s*(?:\\times\s*)?)?"
    r"(?:10\^\{?-1[0-8]\}?|\d+(?:\.\d+)?[eE]-1[0-8])"
)
V2_NUMERIC_REL_TOL = 0.01


def _strip_fp_residuals_from_latex(latex: str) -> str:
    return FP_RESIDUAL_LATEX_TERM_RE.sub("", latex)


def _count_derivation_lines(latex: str) -> int:
    return len(re.findall(r"\\\\", latex)) + 1


def _parse_numeric_fact(fact: str) -> tuple[str, float, str] | None:
    if fact.startswith("$"):
        m = re.fullmatch(r"\$(-?\d+(?:\.\d+)?)/(.+)", fact)
        if not m:
            return None
        return ("usd", float(m.group(1)), m.group(2))
    parts = fact.rsplit(" ", 1)
    if len(parts) != 2:
        return None
    try:
        return ("unit", float(parts[0]), parts[1])
    except ValueError:
        return None


def _is_fp_residual_fact(fact: str, baseline_text: str) -> bool:
    parsed = _parse_numeric_fact(fact)
    if parsed is None:
        return False
    _, val, _ = parsed
    if 0.0 < abs(val) <= 1e-9:
        return True
    # Detect scientific-notation float residuals like `1.2e-16` / `10^{-15}` where NUM_UNIT_RE
    # may match an adjacent exponent token such as `-16 x` or `-15 db`.
    if val in {-10.0, -11.0, -12.0, -13.0, -14.0, -15.0, -16.0, -17.0, -18.0}:
        exp_int = int(abs(val))
        if re.search(rf"(?:[eE]-{exp_int}\b|10\^\{{?-{exp_int}\}}?)", baseline_text):
            return True
    return False


@dataclass(frozen=True)
class FormulaBlock:
    line: int
    tag: str | None
    body: str


def _line_number_at(text: str, index: int) -> int:
    return text.count("\n", 0, index) + 1


def _strip_latex_braced_arg(text: str, pos: int) -> tuple[str, int] | None:
    """Parse one TeX argument starting at `pos` (either `{...}` or a single token)."""
    n = len(text)
    while pos < n and text[pos].isspace():
        pos += 1
    if pos >= n:
        return None
    if text[pos] == "{":
        depth = 1
        i = pos + 1
        while i < n and depth > 0:
            if text[i] == "\\" and i + 1 < n:
                i += 2
                continue
            if text[i] == "{":
                depth += 1
            elif text[i] == "}":
                depth -= 1
            i += 1
        if depth == 0:
            return text[pos + 1 : i - 1], i
        return None
    if text[pos] == "\\":
        m = re.match(r"\\[A-Za-z]+", text[pos:])
        if m:
            return m.group(0), pos + len(m.group(0))
        return text[pos : pos + 2], min(n, pos + 2)
    return text[pos], pos + 1


def _normalize_tex_fragment(frag: str) -> str:
    return re.sub(r"\s+", "", frag).replace(r"\left", "").replace(r"\right", "")


def _extract_frac_denominators(latex: str) -> list[str]:
    denoms: list[str] = []
    idx = 0
    for m in re.finditer(r"\\(?:d|t)?frac(?![A-Za-z])", latex):
        idx = m.end()
        num = _strip_latex_braced_arg(latex, idx)
        if num is None:
            continue
        den = _strip_latex_braced_arg(latex, num[1])
        if den is None:
            continue
        denoms.append(_normalize_tex_fragment(den[0]))
    return sorted(denoms)


def _extract_operator_bounds(latex: str) -> list[tuple[str, str, str]]:
    bounds: list[tuple[str, str, str]] = []
    n = len(latex)
    for m in BOUNDED_OP_RE.finditer(latex):
        op = m.group(0)
        pos = m.end()
        # Skip optional \limits / \nolimits
        lim_m = re.match(r"\s*\\(?:no)?limits\b", latex[pos:])
        if lim_m:
            pos += lim_m.end()
        lower = ""
        upper = ""
        for _ in range(2):
            while pos < n and latex[pos].isspace():
                pos += 1
            if pos >= n or latex[pos] not in ("_", "^"):
                break
            kind = latex[pos]
            parsed = _strip_latex_braced_arg(latex, pos + 1)
            if parsed is None:
                break
            val, pos = parsed
            norm = _normalize_tex_fragment(val)
            if kind == "_":
                lower = norm
            else:
                upper = norm
        if lower or upper:
            bounds.append((op, lower, upper))
    return sorted(bounds)


def _extract_add_sub_counts(latex: str) -> dict[str, int]:
    """Count top-level/expression-level +, -, \\pm, \\mp outside \\text/\\mathrm/\\tag spans."""
    cleaned = TAG_RE.sub("", latex)
    cleaned = re.sub(r"\\(?:text|mathrm|operatorname|label)\{[^{}]*\}", "", cleaned)
    # Remove simple subscript/superscript hyphens like x_{t-1} -> keep them, actually t-1 vs t+1 matters!
    # Only strip minus signs inside identifiers like \mathrm{SIM-o} (already stripped above).
    counts = {
        "+": cleaned.count("+"),
        "-": cleaned.count("-"),
        "\\pm": len(re.findall(r"\\pm(?![A-Za-z])", cleaned)),
        "\\mp": len(re.findall(r"\\mp(?![A-Za-z])", cleaned)),
    }
    return counts


def extract_display_formulas(text: str) -> list[FormulaBlock]:
    """Extract all `$$...$$` display formula blocks (outside fenced code blocks)."""
    masked = mask_fenced_code(text)
    lines = masked.splitlines()
    blocks: list[FormulaBlock] = []
    in_block = False
    start_line = 1
    buf: list[str] = []

    for idx, line in enumerate(lines, 1):
        stripped = line.strip()
        if stripped == "$$":
            if not in_block:
                in_block = True
                start_line = idx
                buf = []
            else:
                in_block = False
                body = "\n".join(buf).strip()
                tag_m = TAG_RE.search(body)
                blocks.append(FormulaBlock(start_line, tag_m.group(1).strip() if tag_m else None, body))
            continue
        if in_block:
            buf.append(line)
            continue
        if stripped.startswith("$$") and stripped.endswith("$$") and len(stripped) > 4:
            body = stripped[2:-2].strip()
            tag_m = TAG_RE.search(body)
            blocks.append(FormulaBlock(idx, tag_m.group(1).strip() if tag_m else None, body))
        elif stripped.startswith("$$") and len(stripped) > 2 and not stripped.endswith("$$"):
            in_block = True
            start_line = idx
            buf = [stripped[2:]]
        elif in_block and stripped.endswith("$$"):
            buf.append(stripped[:-2])
            in_block = False
            body = "\n".join(buf).strip()
            tag_m = TAG_RE.search(body)
            blocks.append(FormulaBlock(start_line, tag_m.group(1).strip() if tag_m else None, body))

    return blocks


def extract_formula_signature(latex: str) -> dict[str, Any]:
    """Compute structural math signature for Formula Diff Guard comparison."""
    body_no_tag = TAG_RE.sub("", latex)
    rel_ops = Counter(
        op.replace("\\leq", "\\le").replace("\\geq", "\\ge").replace("\\ne", "\\neq")
        for op in REL_OP_RE.findall(body_no_tag)
    )
    log_ops = Counter(
        op.replace("{10}", "10").replace("{2}", "2")
        for op in LOG_FN_RE.findall(body_no_tag)
    )
    symbols = sorted(set(GREEK_SYMBOL_RE.findall(body_no_tag)) | set(BOLD_OR_CAL_RE.findall(body_no_tag)))
    return {
        "add_sub": _extract_add_sub_counts(body_no_tag),
        "rel_ops": dict(sorted(rel_ops.items())),
        "log_ops": dict(sorted(log_ops.items())),
        "bounds": _extract_operator_bounds(body_no_tag),
        "frac_denominators": _extract_frac_denominators(body_no_tag),
        "core_symbols": symbols,
    }


def _normalize_chapter_rel(raw: str) -> str | None:
    """Normalize a chapter HTML/MD reference to `chapters/<name>.md`, skipping non-chapter files."""
    if not raw or not isinstance(raw, str):
        return None
    clean = raw.split("#", 1)[0].strip()
    if not clean:
        return None
    name = Path(clean).name
    if name == "index.html":
        return "chapters/00_overview.md"
    if name.startswith(("ex", "hb", "lab", "sim")):
        return None
    if name.endswith(".html"):
        stem = name[:-5]
        return f"chapters/{stem}.md"
    if name.endswith(".md"):
        if clean.startswith("chapters/"):
            return clean
        if "/" not in clean:
            return f"chapters/{name}"
    return None


def _extract_eq_tag_from_fragment(fragment: str) -> str | None:
    frag = fragment.strip().lstrip("#")
    m = re.fullmatch(r"eq-(.+)", frag)
    return m.group(1) if m else None


def load_chapter_mapping(path: Path) -> dict[str, Any]:
    """Load chapter rename/split mapping from legacy_redirects.json or explicit mapping JSON."""
    if not path.is_file():
        raise FileNotFoundError(f"Chapter mapping file not found: {path}")
    data = strict_json_loads(path.read_bytes())
    if not isinstance(data, dict):
        raise ValueError(f"Chapter mapping JSON must be an object: {path}")

    new_to_old: dict[str, list[str]] = {}
    old_to_new: dict[str, list[str]] = {}
    tag_remap_by_old: dict[str, dict[str, str]] = {}
    global_tag_remap: dict[str, str] = {}

    def _link(old_rel: str | None, new_rel: str | None) -> None:
        if not old_rel or not new_rel:
            return
        olds = new_to_old.setdefault(new_rel, [])
        if old_rel not in olds:
            olds.append(old_rel)
        news = old_to_new.setdefault(old_rel, [])
        if new_rel not in news:
            news.append(new_rel)

    if isinstance(data.get("redirects"), dict):
        for old_html, spec in data["redirects"].items():
            old_rel = _normalize_chapter_rel(old_html)
            if not old_rel or not isinstance(spec, dict):
                continue
            default_new = _normalize_chapter_rel(spec.get("default", ""))
            _link(old_rel, default_new)
            frags = spec.get("fragments")
            if isinstance(frags, dict):
                old_tags = tag_remap_by_old.setdefault(old_rel, {})
                for src_frag, dst in frags.items():
                    if not isinstance(dst, str):
                        continue
                    if "#" in dst:
                        dst_page, dst_frag = dst.split("#", 1)
                        _link(old_rel, _normalize_chapter_rel(dst_page))
                    else:
                        dst_frag = dst
                    old_tag = _extract_eq_tag_from_fragment(src_frag)
                    new_tag = _extract_eq_tag_from_fragment(dst_frag)
                    if old_tag and new_tag:
                        old_tags[old_tag] = new_tag
                        global_tag_remap.setdefault(old_tag, new_tag)
    elif isinstance(data.get("option_c_chapters"), list):
        for item in data["option_c_chapters"]:
            if not isinstance(item, dict):
                continue
            new_rel = _normalize_chapter_rel(str(item.get("new_file", "")))
            for raw_src in item.get("old_sources", []):
                if not isinstance(raw_src, str):
                    continue
                for md_name in re.findall(r"[0-9a-zA-Z_-]+\.md", raw_src):
                    _link(_normalize_chapter_rel(md_name), new_rel)
    else:
        raw_map = data.get("chapter_mapping") or data.get("mappings") or data
        if isinstance(raw_map, dict):
            for k, v in raw_map.items():
                if k in {"schema_version", "tag_mapping", "equation_tag_mapping", "description"}:
                    continue
                new_rel = _normalize_chapter_rel(k)
                if not new_rel:
                    continue
                vals = v if isinstance(v, list) else [v]
                for item in vals:
                    if isinstance(item, str):
                        _link(_normalize_chapter_rel(item), new_rel)
        raw_tags = data.get("tag_mapping") or data.get("equation_tag_mapping")
        if isinstance(raw_tags, dict):
            for k, v in raw_tags.items():
                if isinstance(k, str) and isinstance(v, str):
                    global_tag_remap[k.strip()] = v.strip()

    return {
        "source_path": str(path),
        "new_to_old": new_to_old,
        "old_to_new": old_to_new,
        "tag_remap_by_old": tag_remap_by_old,
        "global_tag_remap": global_tag_remap,
    }


def _normalize_fact_key(raw: str) -> str:
    extracted = extract_numeric_unit_facts(raw, strip_fp_residuals=False)
    if len(extracted) == 1:
        return next(iter(extracted))
    text = re.sub(r"\s+", " ", raw.strip())
    if text.startswith("$"):
        return re.sub(r"\s*/\s*", "/", text.lower())
    text = re.sub(r"(?<=\d),(?=\d{3}\b)", "", text)
    parts = text.rsplit(" ", 1)
    if len(parts) == 2:
        unit = parts[1].lower()
        if unit == "bits":
            unit = "bit"
        elif unit == "×":
            unit = "x"
        elif unit == "°":
            unit = "deg"
        elif unit == "μs":
            unit = "us"
        return f"{parts[0]} {unit}"
    return text.lower()


def _path_matches_rule(rel_path: str, rule_path: str | None) -> bool:
    if not rule_path or rule_path in {"*", "all"}:
        return True
    norm_rel = rel_path.replace("\\", "/")
    norm_rule = rule_path.strip().replace("\\", "/")
    if norm_rel == norm_rule:
        return True
    if "/" not in norm_rule and Path(norm_rel).name == norm_rule:
        return True
    norm_chapter = _normalize_chapter_rel(norm_rule)
    return norm_chapter is not None and norm_rel == norm_chapter


def load_approved_deltas(path: Path) -> dict[str, Any]:
    """Load reviewed errata numeric/formula delta allowlist JSON."""
    if not path.is_file():
        raise FileNotFoundError(f"Approved deltas file not found: {path}")
    data = strict_json_loads(path.read_bytes())
    if not isinstance(data, dict):
        raise ValueError(f"Approved deltas JSON must be an object: {path}")

    numeric_rules: list[dict[str, Any]] = []
    formula_rules: list[dict[str, Any]] = []

    for key in ("approved_numeric_deltas", "numeric_deltas", "numeric", "deltas"):
        entries = data.get(key)
        if isinstance(entries, list):
            for entry in entries:
                if not isinstance(entry, dict):
                    continue
                rule_path = entry.get("path") or entry.get("chapter") or entry.get("file")
                raw_removed = (
                    entry.get("removed")
                    if "removed" in entry
                    else entry.get("baseline", entry.get("fact", entry.get("old")))
                )
                if raw_removed is None:
                    continue
                removed_list = raw_removed if isinstance(raw_removed, list) else [raw_removed]
                raw_repl = entry.get("replacement", entry.get("current", entry.get("new")))
                repl_facts: set[str] = set()
                if isinstance(raw_repl, str) and raw_repl.strip():
                    repl_facts = extract_numeric_unit_facts(raw_repl, strip_fp_residuals=False)
                elif isinstance(raw_repl, list):
                    for item in raw_repl:
                        if isinstance(item, str):
                            repl_facts |= extract_numeric_unit_facts(item, strip_fp_residuals=False)
                reason = str(entry.get("reason") or entry.get("rationale") or "approved errata delta").strip()
                for item in removed_list:
                    if isinstance(item, str) and item.strip():
                        numeric_rules.append({
                            "path": str(rule_path).strip() if isinstance(rule_path, str) else None,
                            "removed": _normalize_fact_key(item),
                            "raw_removed": item.strip(),
                            "replacement_facts": sorted(repl_facts),
                            "replacement": raw_repl,
                            "reason": reason,
                        })
        elif isinstance(entries, dict):
            for ch_key, items in entries.items():
                if not isinstance(items, list):
                    continue
                for item in items:
                    if isinstance(item, str) and item.strip():
                        numeric_rules.append({
                            "path": str(ch_key).strip(),
                            "removed": _normalize_fact_key(item),
                            "raw_removed": item.strip(),
                            "replacement_facts": [],
                            "replacement": None,
                            "reason": "approved errata delta",
                        })

    by_chapter = data.get("numeric_by_chapter")
    if isinstance(by_chapter, dict):
        for ch_key, items in by_chapter.items():
            if not isinstance(items, list):
                continue
            for item in items:
                if isinstance(item, str) and item.strip():
                    numeric_rules.append({
                        "path": str(ch_key).strip(),
                        "removed": _normalize_fact_key(item),
                        "raw_removed": item.strip(),
                        "replacement_facts": [],
                        "replacement": None,
                        "reason": "approved errata delta",
                    })

    for key in ("approved_formula_deltas", "formula_deltas", "formulas"):
        entries = data.get(key)
        if isinstance(entries, list):
            for entry in entries:
                if not isinstance(entry, dict) or not entry.get("tag"):
                    continue
                rule_path = entry.get("path") or entry.get("chapter") or entry.get("file")
                raw_kinds = entry.get("kinds") or ([entry["kind"]] if entry.get("kind") else [])
                kinds = [str(k).strip() for k in raw_kinds if isinstance(k, str) and k.strip()]
                formula_rules.append({
                    "path": str(rule_path).strip() if isinstance(rule_path, str) else None,
                    "tag": str(entry["tag"]).strip(),
                    "kinds": kinds,
                    "reason": str(entry.get("reason") or entry.get("rationale") or "approved formula delta").strip(),
                })

    return {
        "source_path": str(path),
        "numeric_rules": numeric_rules,
        "formula_rules": formula_rules,
    }


def _match_approved_formula_rule(
    rel_path: str,
    tag: str,
    kind: str,
    approved_deltas: dict[str, Any] | None,
) -> dict[str, Any] | None:
    if not approved_deltas:
        return None
    for rule in approved_deltas.get("formula_rules", ()):
        if rule["tag"] != tag:
            continue
        if not _path_matches_rule(rel_path, rule.get("path")):
            continue
        if rule["kinds"] and kind not in rule["kinds"]:
            continue
        return rule
    return None


def diff_formula_blocks(
    baseline_text: str,
    current_text: str,
    rel_path: str = "<memory>",
    *,
    v2_tolerance: bool = False,
    extra_curr_by_tag: dict[str, FormulaBlock] | None = None,
    tag_remap: dict[str, str] | None = None,
    approved_deltas: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Compare tagged display equations between baseline and current markdown text."""
    base_blocks = extract_display_formulas(baseline_text)
    curr_blocks = extract_display_formulas(current_text)

    base_by_tag: dict[str, FormulaBlock] = {}
    for b in base_blocks:
        if b.tag is not None:
            mapped_tag = tag_remap.get(b.tag, b.tag) if tag_remap else b.tag
            base_by_tag[mapped_tag] = b
    curr_by_tag = {b.tag: b for b in curr_blocks if b.tag is not None}
    if extra_curr_by_tag:
        for tag, blk in extra_curr_by_tag.items():
            curr_by_tag.setdefault(tag, blk)

    details_blob = "\n".join(m.group(0) for m in DETAILS_BLOCK_RE.finditer(current_text))
    details_sig = extract_formula_signature(details_blob) if details_blob else None

    alerts: list[dict[str, Any]] = []
    removed_tags = sorted(set(base_by_tag) - set(curr_by_tag))
    added_tags = sorted(set(curr_by_tag) - set(base_by_tag))

    for tag in removed_tags:
        alert: dict[str, Any] = {
            "path": rel_path,
            "tag": tag,
            "line": base_by_tag[tag].line,
            "severity": "info" if v2_tolerance else "medium",
            "kind": "tagged_equation_removed",
            "detail": f"Equation \\tag{{{tag}}} present in baseline was removed",
        }
        matched_rule = _match_approved_formula_rule(rel_path, tag, alert["kind"], approved_deltas)
        if matched_rule is not None:
            alert["severity"] = "info"
            alert["kind"] = f"approved_delta_{alert['kind']}"
            alert["approved_reason"] = matched_rule["reason"]
        alerts.append(alert)

    for tag in sorted(set(base_by_tag) & set(curr_by_tag)):
        base_body = base_by_tag[tag].body
        curr_body = curr_by_tag[tag].body
        if v2_tolerance:
            base_body_cmp = _strip_fp_residuals_from_latex(base_body)
            curr_body_cmp = _strip_fp_residuals_from_latex(curr_body)
        else:
            base_body_cmp = base_body
            curr_body_cmp = curr_body

        b_sig = extract_formula_signature(base_body_cmp)
        c_sig = extract_formula_signature(curr_body_cmp)
        line = curr_by_tag[tag].line

        tag_alerts: list[dict[str, Any]] = []

        # 1. Sign / polarity check
        if b_sig["add_sub"] != c_sig["add_sub"]:
            tag_alerts.append({
                "path": rel_path,
                "tag": tag,
                "line": line,
                "severity": "high",
                "kind": "sign_or_polarity_change",
                "detail": f"Add/sub/pm operator counts changed: {b_sig['add_sub']} -> {c_sig['add_sub']}",
            })

        # 2. Relational operator flip check
        if b_sig["rel_ops"] != c_sig["rel_ops"]:
            tag_alerts.append({
                "path": rel_path,
                "tag": tag,
                "line": line,
                "severity": "high",
                "kind": "relational_op_change",
                "detail": f"Relational operators changed: {b_sig['rel_ops']} -> {c_sig['rel_ops']}",
            })

        # 3. Log base / core function swap check
        if b_sig["log_ops"] != c_sig["log_ops"]:
            tag_alerts.append({
                "path": rel_path,
                "tag": tag,
                "line": line,
                "severity": "high",
                "kind": "log_base_or_fn_change",
                "detail": f"Log/exp/trig/expectation operators changed: {b_sig['log_ops']} -> {c_sig['log_ops']}",
            })

        # 4. Summation / integral / product bounds check
        if b_sig["bounds"] != c_sig["bounds"]:
            tag_alerts.append({
                "path": rel_path,
                "tag": tag,
                "line": line,
                "severity": "high",
                "kind": "bounds_change",
                "detail": f"Operator bounds changed: {b_sig['bounds']} -> {c_sig['bounds']}",
            })

        # 5. Normalization / fraction denominator check
        if b_sig["frac_denominators"] != c_sig["frac_denominators"]:
            tag_alerts.append({
                "path": rel_path,
                "tag": tag,
                "line": line,
                "severity": "high",
                "kind": "normalization_factor_change",
                "detail": (
                    f"Fraction denominators changed: "
                    f"{b_sig['frac_denominators']} -> {c_sig['frac_denominators']}"
                ),
            })

        # 6. Core Greek / matrix symbol removal check
        dropped_syms = sorted(set(b_sig["core_symbols"]) - set(c_sig["core_symbols"]))
        if dropped_syms:
            tag_alerts.append({
                "path": rel_path,
                "tag": tag,
                "line": line,
                "severity": "medium",
                "kind": "symbol_removed",
                "detail": f"Core symbols removed from \\tag{{{tag}}}: {dropped_syms}",
            })

        if approved_deltas and tag_alerts:
            for alert in tag_alerts:
                matched_rule = _match_approved_formula_rule(rel_path, tag, alert["kind"], approved_deltas)
                if matched_rule is not None:
                    alert["severity"] = "info"
                    alert["kind"] = f"approved_delta_{alert['kind']}"
                    alert["approved_reason"] = matched_rule["reason"]

        if v2_tolerance and tag_alerts:
            base_lines = _count_derivation_lines(base_body)
            curr_lines = _count_derivation_lines(curr_body)
            simplified_multistep = base_lines > curr_lines and base_lines >= 2
            folded_to_details = bool(
                details_sig
                and dropped_syms
                and set(dropped_syms).issubset(set(details_sig["core_symbols"]))
            )
            if simplified_multistep or folded_to_details:
                for alert in tag_alerts:
                    if not alert["kind"].startswith("approved_delta_"):
                        alert["severity"] = "info"
                        alert["kind"] = f"v2_tolerated_{alert['kind']}"

        alerts.extend(tag_alerts)

    high_alerts = [a for a in alerts if a["severity"] == "high"]
    return {
        "path": rel_path,
        "baseline_display_count": len(base_blocks),
        "current_display_count": len(curr_blocks),
        "matched_tagged_count": len(set(base_by_tag) & set(curr_by_tag)),
        "removed_tags": removed_tags,
        "added_tags": added_tags,
        "high_alert_count": len(high_alerts),
        "alerts": alerts,
        "v2_tolerance": v2_tolerance,
    }


def extract_numeric_unit_facts(
    text: str,
    *,
    strip_fp_residuals: bool = False,
) -> set[str]:
    """Extract normalized `(number, unit)` fact strings from Markdown prose & tables."""
    masked = mask_fenced_code(text)
    masked = URL_RE.sub(" ", masked)
    if strip_fp_residuals:
        masked = FP_RESIDUAL_SCI_RE.sub(" ", masked)
    facts: set[str] = set()

    for m in NUM_UNIT_RE.finditer(masked):
        num = m.group(1).replace(",", "")
        unit = m.group(2).lower()
        if unit == "bits":
            unit = "bit"
        elif unit == "×":
            unit = "x"
        elif unit == "°":
            unit = "deg"
        elif unit == "μs":
            unit = "us"
        facts.add(f"{num} {unit}")

    for m in USD_RATE_RE.finditer(masked):
        num = m.group(1)
        denom = re.sub(r"\s+", " ", m.group(2).strip().lower())
        facts.add(f"${num}/{denom}")

    return facts


def diff_numeric_unit_facts(
    baseline_text: str,
    current_text: str,
    rel_path: str = "<memory>",
    *,
    v2_tolerance: bool = False,
    rel_tol: float = V2_NUMERIC_REL_TOL,
    extra_curr_facts: set[str] | None = None,
    approved_deltas: dict[str, Any] | None = None,
) -> dict[str, Any]:
    raw_base_facts = extract_numeric_unit_facts(baseline_text, strip_fp_residuals=False)
    base_facts = (
        extract_numeric_unit_facts(baseline_text, strip_fp_residuals=True)
        if v2_tolerance
        else raw_base_facts
    )
    curr_facts = extract_numeric_unit_facts(current_text, strip_fp_residuals=v2_tolerance)
    effective_curr_facts = (curr_facts | extra_curr_facts) if extra_curr_facts else curr_facts
    raw_removed = sorted(base_facts - effective_curr_facts)
    added = sorted(curr_facts - base_facts)

    rounded_preserved: list[dict[str, Any]] = []
    approved_exempted: list[dict[str, Any]] = []
    stripped_fp: list[str] = sorted(raw_base_facts - base_facts) if v2_tolerance else []
    extra_fp_ignored: list[str] = []
    candidate_removed: list[str] = []

    if v2_tolerance:
        parsed_curr: dict[tuple[str, str], list[tuple[float, str]]] = {}
        for cf in effective_curr_facts:
            p = _parse_numeric_fact(cf)
            if p is not None:
                parsed_curr.setdefault((p[0], p[2]), []).append((p[1], cf))

        for bf in raw_removed:
            if _is_fp_residual_fact(bf, baseline_text):
                extra_fp_ignored.append(bf)
                continue
            bp = _parse_numeric_fact(bf)
            matched_rounded = None
            if bp is not None:
                bkind, bval, bunit = bp
                best_err = None
                for cval, cf in parsed_curr.get((bkind, bunit), ()):
                    denom = max(abs(bval), 1e-12)
                    rel_err = abs(cval - bval) / denom
                    if rel_err <= rel_tol and (best_err is None or rel_err < best_err):
                        best_err = rel_err
                        matched_rounded = {
                            "baseline": bf,
                            "current": cf,
                            "rel_err_pct": round(rel_err * 100.0, 4),
                        }
            if matched_rounded is not None:
                rounded_preserved.append(matched_rounded)
            else:
                candidate_removed.append(bf)
    else:
        candidate_removed = raw_removed

    removed: list[str] = []
    if approved_deltas and candidate_removed:
        applicable_rules = [
            rule
            for rule in approved_deltas.get("numeric_rules", ())
            if _path_matches_rule(rel_path, rule.get("path"))
        ]
        for bf in candidate_removed:
            matched_rule = None
            for rule in applicable_rules:
                if rule["removed"] != bf:
                    continue
                repl_facts = rule.get("replacement_facts") or []
                if repl_facts and not any(rf in effective_curr_facts for rf in repl_facts):
                    continue
                matched_rule = rule
                break
            if matched_rule is not None:
                approved_exempted.append({
                    "baseline": bf,
                    "replacement": matched_rule.get("replacement"),
                    "reason": matched_rule["reason"],
                })
            else:
                removed.append(bf)
    else:
        removed = candidate_removed

    fp_residual_ignored = stripped_fp + extra_fp_ignored
    effective_base = len(base_facts) - len(extra_fp_ignored) - len(approved_exempted)
    preserved = len(base_facts & effective_curr_facts) + len(rounded_preserved)
    rate = 100.0 if effective_base <= 0 else round(100.0 * preserved / effective_base, 2)
    result: dict[str, Any] = {
        "path": rel_path,
        "baseline_count": len(base_facts),
        "current_count": len(curr_facts),
        "preserved_count": preserved,
        "preservation_rate_pct": rate,
        "removed_count": len(removed),
        "added_count": len(added),
        "removed": removed,
        "added": added,
        "rounded_preserved": rounded_preserved,
        "fp_residual_ignored": fp_residual_ignored,
        "v2_tolerance": v2_tolerance,
    }
    if approved_deltas is not None:
        result["approved_delta_exempted"] = approved_exempted
    return result


def _iter_repo_markdown_files(root: Path) -> list[Path]:
    files: list[Path] = []
    for path in sorted(root.rglob("*.md")):
        rel_parts = path.relative_to(root).parts
        if any(part in SKIP_DIR_NAMES for part in rel_parts):
            continue
        files.append(path)
    return files


def audit_denylisted_arxiv(root: Path, manifest: dict[str, Any]) -> dict[str, Any]:
    """Verify all 21 denylisted arXiv IDs have 0 leaks across the repository."""
    denylist = [str(x) for x in manifest.get("denylisted_arxiv_ids", [])]
    if not denylist:
        return {"denylist_size": 0, "checked_files": 0, "leaks": [], "passed": True}

    pattern = re.compile(r"\b(?:" + "|".join(re.escape(item) for item in denylist) + r")\b")
    leaks: list[dict[str, Any]] = []
    checked = 0

    for md_path in _iter_repo_markdown_files(root):
        checked += 1
        text = mask_fenced_code(md_path.read_text(encoding="utf-8", errors="replace"))
        rel = md_path.relative_to(root).as_posix()
        for m in pattern.finditer(text):
            leaks.append({
                "path": rel,
                "line": _line_number_at(text, m.start()),
                "arxiv_id": m.group(0),
            })

    # Also inspect live snapshot JSON and SOURCES.lock.json repository entries
    snap_path = root / "reports" / "snapshots" / "2026-12.json"
    if snap_path.is_file():
        checked += 1
        snap_text = snap_path.read_text(encoding="utf-8", errors="replace")
        for m in pattern.finditer(snap_text):
            leaks.append({
                "path": "reports/snapshots/2026-12.json",
                "line": _line_number_at(snap_text, m.start()),
                "arxiv_id": m.group(0),
            })

    lock_path = root / "codes" / "chapters" / "ch00" / "SOURCES.lock.json"
    if lock_path.is_file():
        checked += 1
        lock_data = strict_json_loads(lock_path.read_bytes())
        repos_blob = json.dumps(lock_data.get("repositories", []), ensure_ascii=False)
        for m in pattern.finditer(repos_blob):
            leaks.append({
                "path": "codes/chapters/ch00/SOURCES.lock.json#repositories",
                "line": 1,
                "arxiv_id": m.group(0),
            })

    return {
        "denylist_size": len(denylist),
        "checked_files": checked,
        "leak_count": len(leaks),
        "leaks": leaks,
        "passed": len(leaks) == 0,
    }


def _extract_declared_cutoff_dates(text: str, *, include_badges: bool = False) -> list[str]:
    found: list[str] = []
    for m in ZH_CUTOFF_RE.finditer(text):
        found.append(m.group(1))
    for m in EN_CUTOFF_RE.finditer(text):
        found.append(m.group(1))
    if include_badges:
        for m in BADGE_CUTOFF_RE.finditer(text):
            found.append(f"{m.group(1)}-{m.group(2)}-{m.group(3)}")
    return sorted(set(found))


def audit_edition_cutoff_date(root: Path, manifest: dict[str, Any]) -> dict[str, Any]:
    """Check cross-file `edition_cutoff_date` consistency across SSOT and primary surfaces."""
    expected = edition_cutoff_date(manifest)
    checks: list[dict[str, Any]] = [
        {
            "surface": "scripts/book_manifest.json",
            "expected": expected,
            "observed": [expected],
            "ok": True,
        }
    ]
    mismatches: list[dict[str, Any]] = []

    def _record(surface: str, observed: list[str], note: str = "") -> None:
        ok = bool(observed) and all(d == expected for d in observed)
        entry: dict[str, Any] = {
            "surface": surface,
            "expected": expected,
            "observed": observed,
            "ok": ok,
        }
        if note:
            entry["note"] = note
        checks.append(entry)
        if not ok:
            mismatches.append(entry)

    # 1. reports/snapshots/2026-12.json
    snap_path = root / "reports" / "snapshots" / "2026-12.json"
    if snap_path.is_file():
        snap = strict_json_loads(snap_path.read_bytes())
        snap_date = snap.get("snapshot_date")
        _record("reports/snapshots/2026-12.json", [str(snap_date)] if snap_date else [], "snapshot_date")
    else:
        _record("reports/snapshots/2026-12.json", [], "missing file")

    # 2. README.md & README_EN.md
    for readme_rel in ("README.md", "README_EN.md"):
        readme_path = root / readme_rel
        if readme_path.is_file():
            readme_dates = _extract_declared_cutoff_dates(
                readme_path.read_text(encoding="utf-8"), include_badges=True
            )
            _record(readme_rel, readme_dates)
        else:
            _record(readme_rel, [], "missing file")

    # 3. chapters/00_overview.md & chapters_en/00_overview.md
    for overview_rel in ("chapters/00_overview.md", "chapters_en/00_overview.md"):
        overview_path = root / overview_rel
        if overview_path.is_file():
            overview_dates = _extract_declared_cutoff_dates(
                overview_path.read_text(encoding="utf-8"), include_badges=False
            )
            _record(overview_rel, overview_dates)
        else:
            _record(overview_rel, [], "missing file")

    # 4. AGENTS.md & AGENTS_EN.md
    for agents_rel in ("AGENTS.md", "AGENTS_EN.md"):
        agents_path = root / agents_rel
        if agents_path.is_file():
            agents_dates = _extract_declared_cutoff_dates(
                agents_path.read_text(encoding="utf-8"), include_badges=False
            )
            _record(agents_rel, agents_dates)
        else:
            _record(agents_rel, [], "missing file")

    return {
        "expected_date": expected,
        "checks": checks,
        "mismatch_count": len(mismatches),
        "mismatches": mismatches,
        "passed": len(mismatches) == 0,
    }


def _resolve_target_chapters(root: Path, manifest: dict[str, Any], raw_chapters: list[str] | None) -> list[Path]:
    chapters_dir = root / "chapters"
    if not raw_chapters:
        return [chapters_dir / ch["file"] for ch in authored_chapters(manifest) if (chapters_dir / ch["file"]).is_file()]

    by_id = {str(ch["id"]): str(ch["file"]) for ch in authored_chapters(manifest)}
    resolved: list[Path] = []
    seen: set[Path] = set()
    for item in raw_chapters:
        if item in by_id:
            cand = (chapters_dir / by_id[item]).resolve()
        else:
            p = Path(item)
            if p.is_absolute():
                cand = p.resolve()
            elif (root / p).is_file():
                cand = (root / p).resolve()
            elif (chapters_dir / p).is_file():
                cand = (chapters_dir / p).resolve()
            else:
                raise FileNotFoundError(f"Chapter target not found: {item}")
        if not cand.is_file():
            raise FileNotFoundError(f"Chapter target not found: {item}")
        if cand not in seen:
            seen.add(cand)
            resolved.append(cand)
    return resolved


def _read_git_file(root: Path, git_ref: str, rel_posix: str) -> str | None:
    proc = subprocess.run(
        ["git", "show", f"{git_ref}:{rel_posix}"],
        cwd=root,
        capture_output=True,
        text=True,
        encoding="utf-8",
    )
    if proc.returncode != 0:
        return None
    return proc.stdout


def audit_baseline_diff(
    root: Path,
    manifest: dict[str, Any],
    baseline_ref: str,
    raw_chapters: list[str] | None = None,
    *,
    v2_tolerance: bool | None = None,
    chapter_mapping: dict[str, Any] | None = None,
    approved_deltas: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Compare current Chinese chapters against `<baseline_ref>` via numeric-unit & Formula Diff Guard."""
    effective_v2_tol = (
        (workflow_stage(manifest) == "zh_rewrite") if v2_tolerance is None else bool(v2_tolerance)
    )
    targets = _resolve_target_chapters(root, manifest, raw_chapters)
    exercise_curr_by_tag: dict[str, FormulaBlock] = {}
    for ex_doc in authored_exercise_docs(manifest):
        ex_path = exercise_doc_path(ex_doc, english=False, root=root)
        if ex_path.is_file():
            for blk in extract_display_formulas(ex_path.read_text(encoding="utf-8")):
                if blk.tag is not None:
                    exercise_curr_by_tag.setdefault(blk.tag, blk)

    current_text_cache: dict[str, str] = {}

    def _get_current_text(rel_posix: str) -> str | None:
        if rel_posix not in current_text_cache:
            cand = root / rel_posix
            if cand.is_file():
                current_text_cache[rel_posix] = cand.read_text(encoding="utf-8")
            else:
                return None
        return current_text_cache[rel_posix]

    chapter_reports: list[dict[str, Any]] = []
    total_high_formula_alerts = 0
    total_formula_alerts = 0
    total_numeric_removed = 0
    total_approved_numeric_exempted = 0

    for path in targets:
        rel = path.relative_to(root).as_posix()
        curr_text = path.read_text(encoding="utf-8")
        current_text_cache[rel] = curr_text

        baseline_paths: list[str] = []
        tag_remap: dict[str, str] | None = None
        extra_curr_facts: set[str] | None = None
        extra_curr_by_tag = dict(exercise_curr_by_tag)

        if chapter_mapping is not None:
            mapped_olds = chapter_mapping["new_to_old"].get(rel) or []
            base_chunks: list[str] = []
            for old_rel in mapped_olds:
                txt = _read_git_file(root, baseline_ref, old_rel)
                if txt is not None:
                    baseline_paths.append(old_rel)
                    base_chunks.append(txt)
            if base_chunks:
                base_text: str | None = "\n\n".join(base_chunks)
                # Build tag remap from mapped old files if distinct from current path.
                merged_remap: dict[str, str] = {}
                for old_rel in baseline_paths:
                    if old_rel != rel:
                        merged_remap.update(chapter_mapping["tag_remap_by_old"].get(old_rel, {}))
                if not merged_remap and any(old_rel != rel for old_rel in baseline_paths):
                    merged_remap.update(chapter_mapping["global_tag_remap"])
                tag_remap = merged_remap or None

                # For 1-to-N chapter splits, include sibling chapters' facts & tagged equations.
                siblings: list[str] = []
                for old_rel in baseline_paths:
                    for sib in chapter_mapping["old_to_new"].get(old_rel, ()):
                        if sib != rel and sib not in siblings:
                            siblings.append(sib)
                if siblings:
                    sib_facts: set[str] = set()
                    for sib in siblings:
                        sib_text = _get_current_text(sib)
                        if sib_text is None:
                            continue
                        sib_facts |= extract_numeric_unit_facts(sib_text, strip_fp_residuals=effective_v2_tol)
                        for blk in extract_display_formulas(sib_text):
                            if blk.tag is not None:
                                extra_curr_by_tag.setdefault(blk.tag, blk)
                    extra_curr_facts = sib_facts or None
            else:
                base_text = _read_git_file(root, baseline_ref, rel)
                if base_text is not None:
                    baseline_paths = [rel]
        else:
            base_text = _read_git_file(root, baseline_ref, rel)
            if base_text is not None:
                baseline_paths = [rel]

        if base_text is None:
            chapter_reports.append({
                "path": rel,
                "status": "new_file_not_in_baseline",
                "numeric_diff": None,
                "formula_diff": None,
            })
            continue
        num_diff = diff_numeric_unit_facts(
            base_text,
            curr_text,
            rel_path=rel,
            v2_tolerance=effective_v2_tol,
            extra_curr_facts=extra_curr_facts,
            approved_deltas=approved_deltas,
        )
        form_diff = diff_formula_blocks(
            base_text,
            curr_text,
            rel_path=rel,
            v2_tolerance=effective_v2_tol,
            extra_curr_by_tag=extra_curr_by_tag or None,
            tag_remap=tag_remap,
            approved_deltas=approved_deltas,
        )
        total_numeric_removed += num_diff["removed_count"]
        total_formula_alerts += len(form_diff["alerts"])
        total_high_formula_alerts += form_diff["high_alert_count"]
        total_approved_numeric_exempted += len(num_diff.get("approved_delta_exempted", ()))
        entry: dict[str, Any] = {
            "path": rel,
            "status": "compared",
            "numeric_diff": num_diff,
            "formula_diff": form_diff,
        }
        if chapter_mapping is not None:
            entry["baseline_paths"] = baseline_paths
        chapter_reports.append(entry)

    out: dict[str, Any] = {
        "baseline_ref": baseline_ref,
        "v2_tolerance": effective_v2_tol,
        "chapters_checked": len(targets),
        "total_numeric_removed": total_numeric_removed,
        "total_formula_alerts": total_formula_alerts,
        "total_high_formula_alerts": total_high_formula_alerts,
        "chapters": chapter_reports,
        "passed": total_high_formula_alerts == 0,
    }
    if chapter_mapping is not None:
        out["chapter_mapping"] = chapter_mapping["source_path"]
    if approved_deltas is not None:
        out["approved_deltas"] = approved_deltas["source_path"]
        out["total_approved_numeric_exempted"] = total_approved_numeric_exempted
    return out


def run_audit(
    root: Path = ROOT,
    *,
    chapters: list[str] | None = None,
    baseline_ref: str | None = None,
    fail_on_numeric_drop: bool = False,
    v2_tolerance: bool | None = None,
    chapter_mapping: Path | dict[str, Any] | None = None,
    approved_deltas: Path | dict[str, Any] | None = None,
) -> dict[str, Any]:
    manifest = load_manifest(root)
    denylist_res = audit_denylisted_arxiv(root, manifest)
    cutoff_res = audit_edition_cutoff_date(root, manifest)
    loaded_mapping = (
        load_chapter_mapping(chapter_mapping)
        if isinstance(chapter_mapping, Path)
        else chapter_mapping
    )
    loaded_deltas = (
        load_approved_deltas(approved_deltas)
        if isinstance(approved_deltas, Path)
        else approved_deltas
    )
    baseline_res = (
        audit_baseline_diff(
            root,
            manifest,
            baseline_ref,
            chapters,
            v2_tolerance=v2_tolerance,
            chapter_mapping=loaded_mapping,
            approved_deltas=loaded_deltas,
        )
        if baseline_ref
        else None
    )

    overall_passed = denylist_res["passed"] and cutoff_res["passed"]
    if baseline_res is not None:
        overall_passed = overall_passed and baseline_res["passed"]
        if fail_on_numeric_drop and baseline_res["total_numeric_removed"] > 0:
            overall_passed = False

    return {
        "root": str(root),
        "denylisted_arxiv": denylist_res,
        "edition_cutoff_date": cutoff_res,
        "baseline_diff": baseline_res,
        "passed": overall_passed,
    }


def _print_text_report(report: dict[str, Any]) -> None:
    deny = report["denylisted_arxiv"]
    cutoff = report["edition_cutoff_date"]
    base = report["baseline_diff"]

    print("=== FACT PRESERVATION AUDIT ===")
    deny_status = "PASS (0 leaks)" if deny["passed"] else f"FAIL ({deny['leak_count']} leaks)"
    print(
        f"[A] Denylisted arXiv IDs ({deny['denylist_size']} IDs across {deny['checked_files']} files): "
        f"{deny_status}"
    )
    for leak in deny["leaks"][:25]:
        print(f"    [LEAK] {leak['path']}:{leak['line']} -> {leak['arxiv_id']}")

    cutoff_status = "PASS" if cutoff["passed"] else f"FAIL ({cutoff['mismatch_count']} mismatch(es))"
    print(
        f"[B] Edition Cutoff Date SSOT (expected={cutoff['expected_date']}): "
        f"{cutoff_status}"
    )
    for chk in cutoff["checks"]:
        mark = "OK" if chk["ok"] else "MISMATCH"
        obs = ", ".join(chk["observed"]) if chk["observed"] else "(none)"
        print(f"    [{mark}] {chk['surface']}: observed=[{obs}]")

    if base is not None:
        extra_bits = []
        if base.get("chapter_mapping"):
            extra_bits.append(f"mapping={base['chapter_mapping']}")
        if base.get("approved_deltas"):
            extra_bits.append(
                f"approved_deltas={base['approved_deltas']} "
                f"(exempted_num={base.get('total_approved_numeric_exempted', 0)})"
            )
        suffix = f" [{', '.join(extra_bits)}]" if extra_bits else ""
        print(
            f"[C] Baseline Diff vs `{base['baseline_ref']}` ({base['chapters_checked']} chapter(s)): "
            f"high_formula_alerts={base['total_high_formula_alerts']}, "
            f"all_formula_alerts={base['total_formula_alerts']}, "
            f"removed_numeric_facts={base['total_numeric_removed']}{suffix}"
        )
        for ch in base["chapters"]:
            if ch["status"] != "compared":
                print(f"    [INFO] {ch['path']}: {ch['status']}")
                continue
            nd = ch["numeric_diff"]
            fd = ch["formula_diff"]
            if nd["removed_count"] or fd["alerts"]:
                print(
                    f"    [DIFF] {ch['path']}: numeric_preserved={nd['preservation_rate_pct']}% "
                    f"(-{nd['removed_count']}/+{nd['added_count']}), "
                    f"formula_alerts={len(fd['alerts'])} (high={fd['high_alert_count']})"
                )
                for alert in fd["alerts"][:10]:
                    print(
                        f"      [{alert['severity'].upper()}] \\tag{{{alert['tag']}}} L{alert['line']} "
                        f"({alert['kind']}): {alert['detail']}"
                    )
                if nd["removed"]:
                    preview = ", ".join(nd["removed"][:12])
                    more = f" (+{len(nd['removed']) - 12} more)" if len(nd["removed"]) > 12 else ""
                    print(f"      [NUM-] {preview}{more}")
    else:
        print("[C] Baseline Diff: skipped (pass --baseline-ref <git-ref> to enable numeric & Formula Diff Guard)")

    print(f"Overall: {'PASS' if report['passed'] else 'FAIL'}")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--chapters",
        nargs="*",
        default=None,
        help="Optional chapter paths or manifest IDs (e.g., ch03 chapters/03_neural-codecs-tokenizers.md).",
    )
    parser.add_argument(
        "--baseline-ref",
        default=None,
        help="Git ref (commit/tag/branch) to diff Chinese chapters against for numeric+unit & Formula Diff Guard.",
    )
    parser.add_argument(
        "--chapter-mapping",
        type=Path,
        default=None,
        help=(
            "Optional JSON mapping (e.g. scripts/legacy_redirects.json) to pair renamed/split "
            "chapters and remapped equation tags against --baseline-ref."
        ),
    )
    parser.add_argument(
        "--approved-deltas",
        type=Path,
        default=None,
        help=(
            "Optional JSON allowlist of reviewed errata numeric/formula deltas to exempt from "
            "silent factual-loss alerts."
        ),
    )
    parser.add_argument(
        "--mode",
        choices=("check", "report"),
        default="check",
        help="'check' returns 1 on hard violations (default); 'report' prints full findings and returns 0.",
    )
    parser.add_argument(
        "--fail-on-numeric-drop",
        action="store_true",
        help="In check mode with --baseline-ref, also fail if any numeric+unit fact was removed.",
    )
    parser.add_argument(
        "--v2-tolerance",
        action=argparse.BooleanOptionalAction,
        default=None,
        help=(
            "Enable v2.0 rewrite tolerance (<=1%% significant-digit rounding, e-10..e-18 float residual "
            "stripping, and <details>-folded/simplified derivation non-blocking). "
            "Defaults to enabled when workflow_stage=='zh_rewrite'."
        ),
    )
    parser.add_argument("--json", action="store_true", help="Emit structured JSON report to stdout.")
    parser.add_argument("--output", type=Path, default=None, help="Optional path to save JSON report.")
    parser.add_argument("--root", type=Path, default=ROOT, help="Repository root directory.")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        report = run_audit(
            args.root.resolve(),
            chapters=args.chapters,
            baseline_ref=args.baseline_ref,
            fail_on_numeric_drop=args.fail_on_numeric_drop,
            v2_tolerance=args.v2_tolerance,
            chapter_mapping=args.chapter_mapping,
            approved_deltas=args.approved_deltas,
        )
    except (FileNotFoundError, ValueError, OSError) as exc:
        print(f"audit_fact_preservation error: {exc}", file=sys.stderr)
        return 2

    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    if args.json:
        print(json.dumps(report, ensure_ascii=False, indent=2))
    else:
        _print_text_report(report)

    if args.mode == "report":
        return 0
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
