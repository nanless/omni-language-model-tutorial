#!/usr/bin/env python3
"""Read-only arithmetic & count-closure consistency gate (N-03).

Pure Python stdlib + ``wave`` (no third-party dependencies).

Checks enforced:
  1. Markdown ``<!-- sum-check -->`` tables across repository documentation:
     independently recomputes each numeric column sum and verifies it against
     the final ``总计 / Total / 合计`` summary row.
  2. Parent-child count closure in ``schema/counts_ssot.json`` (if present) and
     ``schema/datasets_benchmarks_ssot.json`` (if present), e.g.
     ``active == len(items) - len(tombstones)``, duplicate-ID checks, and
     ``by_*`` / partition breakdown sums.
  3. Audio manifest & header consistency for ``assets/audio/v2/MANIFEST_V2.json``
     and ``assets/audio/real_bench/MANIFEST_REAL.json`` (if present & non-empty):
     verifies declared counts, per-group counts, shared ``export_gain`` per
     ``group_id``, byte size, channels, sample rate, and physical header
     duration (WAV via ``wave``; Ogg Opus via pure-stdlib ``OggS`` / ``OpusHead``
     + final page granule position parsing).

Usage:
  python scripts/audit_arithmetic_consistency.py
  python scripts/audit_arithmetic_consistency.py --check
  python scripts/audit_arithmetic_consistency.py --strict
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import json
import math
from pathlib import Path
import re
import struct
import sys
from typing import Any
import wave

ROOT = Path(__file__).resolve().parents[1]

SKIP_DIR_NAMES = frozenset(
    {
        ".git",
        ".venv",
        "venv",
        "__pycache__",
        "node_modules",
        "site",
        "site_en",
        "_pages",
        "_downloads",
        "dist",
        ".mypy_cache",
        ".pytest_cache",
    }
)

SUM_CHECK_MARKER_RE = re.compile(
    r"<!--\s*sum-check(?P<opts>[^>]*)-->",
    re.IGNORECASE,
)
FENCE_RE = re.compile(r"^\s*(`{3,}|~{3,})")
TABLE_SEP_CELL_RE = re.compile(r"^:?-{3,}:?$")
TOTAL_ROW_LABEL_RE = re.compile(
    r"^(?:总计|合计|总和|小计|total|grand\s+total|sum)\b",
    re.IGNORECASE,
)

# Strictly matches a single scalar number with optional formatting & unit.
# Rejects ranges (10-20, 10~20), dates (2026-12-25), ratios (3/5, 1:2),
# plus/minus expressions (1.2±0.1), and dimensions (1920x1080).
SCALAR_VALUE_RE = re.compile(
    r"^(?P<approx>[~≈])?\s*"
    r"(?P<sign>[+-])?\s*"
    r"(?P<prefix>[$¥€£])?\s*"
    r"(?P<num>\d{1,3}(?:,\d{3})+|\d+)(?P<frac>\.\d+)?\s*"
    r"(?P<unit>%|GiB|MiB|KiB|GB|MB|KB|B|ms|s|hrs?|h|kHz|Hz|kbps|bps|"
    r"篇|项|张|段|套|道|页|个|仓|册|题|条|组|枚|对|路|营|份|款)?$",
    re.IGNORECASE,
)
EMPTY_CELL_RE = re.compile(r"^(?:—|--|-|N/?A|n/?a|待定|TBD)?$")

# Explicit partition tuples checked when all keys exist alongside a parent sum key
KNOWN_PARTITION_SETS: tuple[tuple[tuple[str, ...], tuple[str, ...]], ...] = (
    (("tier1", "tier2"), ("total",)),
    (("tier_1", "tier_2"), ("total",)),
    (("paper_figures_tier1", "paper_figures_tier2"), ("paper_figures_total",)),
    (("bilingual_svg_arch_pairs", "bilingual_svg_teaching_pairs"), ("bilingual_svg_pairs",)),
    (("new_v2_clips", "reused_real_masters"), ("total",)),
    (
        (
            "chapter_comparison_wavs",
            "librivox_real_voice_wavs",
            "downloaded_master_wavs",
            "audio_pack_v2_wavs",
        ),
        ("bundled_wav_total",),
    ),
    (("datasets", "benchmarks"), ("active", "total")),
    (("datasets_active", "benchmarks_active"), ("datasets_benchmarks_active_total",)),
    (
        ("datasets_benchmarks_active_total", "datasets_benchmarks_tombstones"),
        ("datasets_benchmarks_total_slots",),
    ),
    (("corpora_active", "benchmarks_active"), ("active_total",)),
    (("corpora_total", "benchmarks_total"), ("total_slots",)),
    (("active_total", "tombstone_count"), ("total_slots",)),
    (("active_labs", "active_micro_simulators"), ("active_browser_tools",)),
    (("active_browser_tools", "redirect_shells"), ("total_lab_html_files",)),
    (("active_cli_specs", "archived_cli_extensions"), ("registered_cli_specs_total",)),
    (("labs", "micro_simulators"), ("active", "total")),
    (("browser_labs", "micro_simulators"), ("active", "total")),
    (("print", "web"), ("active", "total")),
    (("paper", "web"), ("active", "total")),
    (("pdf", "web_only"), ("active", "total")),
    (("default_fetchable", "explicit_auth"), ("total",)),
    (("active", "tombstones"), ("total",)),
    (("live_pages", "redirect_pages"), ("total_pages", "total")),
)

UNIT_CONVERSIONS: dict[str, tuple[str, float]] = {
    "b": ("bytes", 1.0),
    "kib": ("bytes", 1024.0),
    "mib": ("bytes", 1024.0 * 1024.0),
    "gib": ("bytes", 1024.0 * 1024.0 * 1024.0),
    "kb": ("dec_bytes", 1000.0),
    "mb": ("dec_bytes", 1_000_000.0),
    "gb": ("dec_bytes", 1_000_000_000.0),
    "ms": ("time_s", 0.001),
    "s": ("time_s", 1.0),
    "hz": ("freq_hz", 1.0),
    "khz": ("freq_hz", 1000.0),
    "bps": ("rate_bps", 1.0),
    "kbps": ("rate_bps", 1000.0),
}


def _is_int(val: Any) -> bool:
    return isinstance(val, int) and not isinstance(val, bool)


def _is_num(val: Any) -> bool:
    return isinstance(val, (int, float)) and not isinstance(val, bool) and math.isfinite(val)


def _strip_md_inline(text: str) -> str:
    s = text.strip()
    # Strip surrounding markdown bold/italic/code/brackets cleanly
    s = re.sub(r"<[^>]+>", "", s).strip()
    prev = None
    while prev != s:
        prev = s
        for wrapper in ("**", "__", "`", "*", "_"):
            if len(s) >= 2 * len(wrapper) and s.startswith(wrapper) and s.endswith(wrapper):
                s = s[len(wrapper) : -len(wrapper)].strip()
    # Remove trailing footnote markers like [1] or (*)
    s = re.sub(r"\s*\[\d+\]\s*$", "", s).strip()
    return s


def _split_md_row(line: str) -> list[str]:
    raw = line.strip()
    if raw.startswith("|"):
        raw = raw[1:]
    if raw.endswith("|"):
        raw = raw[:-1]
    cells: list[str] = []
    buf: list[str] = []
    escaped = False
    for ch in raw:
        if escaped:
            buf.append(ch)
            escaped = False
        elif ch == "\\":
            escaped = True
        elif ch == "|":
            cells.append("".join(buf).strip())
            buf = []
        else:
            buf.append(ch)
    cells.append("".join(buf).strip())
    return cells


def _is_separator_row(cells: list[str]) -> bool:
    return bool(cells) and all(bool(TABLE_SEP_CELL_RE.match(c.strip())) for c in cells)


def _parse_scalar_cell(raw_cell: str) -> tuple[float, int, str, bool] | None:
    """Parse a table cell into (value, decimals, unit_key, is_int_literal).

    Returns None if the cell is not a single scalar numeric quantity.
    """
    cleaned = _strip_md_inline(raw_cell)
    if not cleaned:
        return None
    m = SCALAR_VALUE_RE.match(cleaned)
    if not m:
        return None
    num_str = m.group("num").replace(",", "")
    frac = m.group("frac") or ""
    sign = -1.0 if m.group("sign") == "-" else 1.0
    val = sign * float(num_str + frac)
    decimals = len(frac) - 1 if frac else 0
    unit = (m.group("unit") or "").lower()
    prefix = m.group("prefix") or ""
    unit_key = f"{prefix}:{unit}" if prefix else unit
    is_int_lit = (decimals == 0) and (m.group("approx") is None)
    return val, decimals, unit_key, is_int_lit


def _normalize_column_units(
    parsed_items: list[tuple[float, int, str, bool]],
    total_item: tuple[float, int, str, bool],
) -> tuple[list[tuple[float, int, bool]], tuple[float, int, bool]] | None:
    """Ensure all items and the total share a compatible unit, converting if needed."""
    all_units = {item[2] for item in parsed_items} | {total_item[2]}
    if len(all_units) == 1:
        return (
            [(v, d, is_i) for v, d, _, is_i in parsed_items],
            (total_item[0], total_item[1], total_item[3]),
        )
    # Allow unitless data rows when total carries a pure count unit, or vice versa
    non_empty = {u for u in all_units if u}
    if len(non_empty) == 1:
        u = next(iter(non_empty))
        if u not in UNIT_CONVERSIONS and u != "%":
            return (
                [(v, d, is_i) for v, d, _, is_i in parsed_items],
                (total_item[0], total_item[1], total_item[3]),
            )
    # Allow metric/binary family conversion (e.g., KiB + MiB -> bytes)
    families: set[str] = set()
    for u in all_units:
        if u not in UNIT_CONVERSIONS:
            return None
        families.add(UNIT_CONVERSIONS[u][0])
    if len(families) != 1:
        return None
    # Convert everything into the total row's unit so tolerance stays intuitive
    tot_scale = UNIT_CONVERSIONS[total_item[2]][1]
    conv_items: list[tuple[float, int, bool]] = []
    for v, d, u, _ in parsed_items:
        scale = UNIT_CONVERSIONS[u][1] / tot_scale
        conv_items.append((v * scale, max(d, total_item[1]), False))
    return conv_items, (total_item[0], total_item[1], False)


def _parse_sum_check_options(opt_str: str) -> tuple[float | None, set[int] | None]:
    tol: float | None = None
    cols: set[int] | None = None
    m_tol = re.search(r"\btol\s*=\s*([0-9]+(?:\.[0-9]+)?)", opt_str, re.IGNORECASE)
    if m_tol:
        tol = float(m_tol.group(1))
    m_cols = re.search(r"\bcols\s*=\s*([0-9,\s]+)", opt_str, re.IGNORECASE)
    if m_cols:
        cols = {int(tok.strip()) for tok in m_cols.group(1).split(",") if tok.strip().isdigit()}
    return tol, cols


def iter_markdown_files(root: Path) -> list[Path]:
    md_files: list[Path] = []
    for path in sorted(root.rglob("*.md")):
        rel_parts = path.relative_to(root).parts
        if any(part in SKIP_DIR_NAMES or part.startswith(".") for part in rel_parts[:-1]):
            continue
        md_files.append(path)
    return md_files


def check_markdown_sum_tables(root: Path, strict: bool = False) -> tuple[list[str], dict[str, int]]:
    """Scan all Markdown files for ``<!-- sum-check -->`` tables and verify column sums."""
    errors: list[str] = []
    files_scanned = 0
    tables_checked = 0
    columns_checked = 0

    for md_path in iter_markdown_files(root):
        files_scanned += 1
        rel = md_path.relative_to(root).as_posix()
        try:
            lines = md_path.read_text(encoding="utf-8").splitlines()
        except OSError as exc:
            errors.append(f"[sum-check] Failed to read {rel}: {exc}")
            continue

        in_fence = False
        fence_char = ""
        fence_len = 0
        i = 0
        n_lines = len(lines)

        while i < n_lines:
            line = lines[i]
            fm = FENCE_RE.match(line)
            if fm:
                marker = fm.group(1)
                if not in_fence:
                    in_fence = True
                    fence_char = marker[0]
                    fence_len = len(marker)
                elif marker[0] == fence_char and len(marker) >= fence_len:
                    in_fence = False
                i += 1
                continue

            if in_fence:
                i += 1
                continue

            sm = SUM_CHECK_MARKER_RE.search(line)
            if not sm:
                i += 1
                continue

            marker_lineno = i + 1
            custom_tol, explicit_cols = _parse_sum_check_options(sm.group("opts") or "")

            # Locate the immediately following Markdown pipe table (skip blank lines / comments)
            j = i + 1
            while j < n_lines:
                s = lines[j].strip()
                if not s or (s.startswith("<!--") and s.endswith("-->")):
                    j += 1
                    continue
                break

            table_lines: list[tuple[int, list[str]]] = []
            while j < n_lines and "|" in lines[j] and lines[j].strip():
                if FENCE_RE.match(lines[j]):
                    break
                table_lines.append((j + 1, _split_md_row(lines[j])))
                j += 1

            if len(table_lines) < 3 or not _is_separator_row(table_lines[1][1]):
                errors.append(
                    f"[sum-check] {rel}:{marker_lineno}: found <!-- sum-check --> marker "
                    f"but no valid Markdown table immediately follows."
                )
                i = max(i + 1, j)
                continue

            header_cells = table_lines[0][1]
            body_rows = [
                (ln, row)
                for ln, row in table_lines[2:]
                if not _is_separator_row(row)
            ]
            if len(body_rows) < 2:
                errors.append(
                    f"[sum-check] {rel}:{marker_lineno}: table needs at least 1 data row "
                    f"and 1 summary row."
                )
                i = j
                continue

            total_lineno, total_row = body_rows[-1]
            data_rows = body_rows[:-1]
            first_cell_clean = _strip_md_inline(total_row[0]) if total_row else ""
            if not TOTAL_ROW_LABEL_RE.match(first_cell_clean):
                errors.append(
                    f"[sum-check] {rel}:{total_lineno}: last row label {first_cell_clean!r} "
                    f"is not a recognized summary row (总计 / Total / 合计)."
                )
                i = j
                continue

            tables_checked += 1
            n_cols = max(len(header_cells), len(total_row))
            checked_this_table = 0

            for col_idx in range(1, n_cols):
                if explicit_cols is not None and col_idx not in explicit_cols:
                    continue
                if col_idx >= len(total_row):
                    continue

                tot_raw = total_row[col_idx]
                if EMPTY_CELL_RE.match(_strip_md_inline(tot_raw)):
                    continue
                parsed_tot = _parse_scalar_cell(tot_raw)
                if parsed_tot is None:
                    if explicit_cols is not None:
                        errors.append(
                            f"[sum-check] {rel}:{total_lineno} col {col_idx}: "
                            f"cannot parse explicit summary cell {tot_raw!r}."
                        )
                    continue

                parsed_data: list[tuple[float, int, str, bool]] = []
                unparseable = False
                for d_ln, d_row in data_rows:
                    cell = d_row[col_idx] if col_idx < len(d_row) else ""
                    if EMPTY_CELL_RE.match(_strip_md_inline(cell)):
                        # Treat dash/empty cell as 0 with total row's unit
                        parsed_data.append((0.0, parsed_tot[1], parsed_tot[2], parsed_tot[3]))
                        continue
                    pc = _parse_scalar_cell(cell)
                    if pc is None:
                        unparseable = True
                        if explicit_cols is not None:
                            errors.append(
                                f"[sum-check] {rel}:{d_ln} col {col_idx}: "
                                f"cannot parse data cell {cell!r}."
                            )
                        break
                    parsed_data.append(pc)

                if unparseable or not parsed_data:
                    continue

                normalized = _normalize_column_units(parsed_data, parsed_tot)
                if normalized is None:
                    if explicit_cols is not None:
                        errors.append(
                            f"[sum-check] {rel}:{total_lineno} col {col_idx}: "
                            f"incompatible units in column."
                        )
                    continue

                norm_data, (tot_val, tot_dec, tot_is_int) = normalized
                computed = sum(v for v, _, _ in norm_data)
                all_ints = tot_is_int and all(is_i for _, _, is_i in norm_data)

                if custom_tol is not None:
                    tol = custom_tol
                elif all_ints:
                    tol = 0.0
                else:
                    # Exact rounding-error bound for N rounded summands + rounded total
                    min_item_dec = min(d for _, d, _ in norm_data)
                    bound = 0.5 * (10.0 ** -min_item_dec) * len(norm_data) + 0.5 * (10.0 ** -tot_dec)
                    if strict:
                        tol = max(1e-6, bound + 1e-9)
                    else:
                        tol = max(1e-6, bound * 1.1 + 1e-9)

                checked_this_table += 1
                columns_checked += 1
                diff = abs(computed - tot_val)
                if diff > tol:
                    col_name = (
                        _strip_md_inline(header_cells[col_idx])
                        if col_idx < len(header_cells)
                        else f"col#{col_idx}"
                    )
                    errors.append(
                        f"[sum-check] {rel}:{total_lineno} column {col_idx} ({col_name!r}): "
                        f"recomputed sum={computed:g} != declared total={tot_val:g} "
                        f"(diff={diff:g}, tol={tol:g})."
                    )

            if checked_this_table == 0:
                errors.append(
                    f"[sum-check] {rel}:{marker_lineno}: <!-- sum-check --> table had 0 "
                    f"verifiable numeric summary columns."
                )

            i = j

    stats = {
        "markdown_files_scanned": files_scanned,
        "sum_check_tables": tables_checked,
        "sum_check_columns": columns_checked,
    }
    return errors, stats


def _check_dict_count_closure(
    obj: dict[str, Any],
    path_label: str,
    errors: list[str],
    checks_run: list[int],
) -> None:
    """Recursively verify parent-child count closures inside a JSON dict."""
    # 1. Check `by_*` breakdown dictionaries against parent `total` or `active`
    for key, val in obj.items():
        if key.startswith("by_") and isinstance(val, dict) and val:
            if all(_is_int(v) for v in val.values()):
                subtotal = sum(val.values())
                parent_targets: list[tuple[str, int]] = []
                if _is_int(obj.get("total")):
                    parent_targets.append(("total", obj["total"]))
                if _is_int(obj.get("active")):
                    parent_targets.append(("active", obj["active"]))
                if parent_targets:
                    checks_run[0] += 1
                    if not any(subtotal == t_val for _, t_val in parent_targets):
                        target_desc = " or ".join(f"{k}={v}" for k, v in parent_targets)
                        errors.append(
                            f"[ssot] {path_label}.{key}: sum(values)={subtotal} != {target_desc}"
                        )

    # 2. Check explicit partition key sets
    for part_keys, parent_candidates in KNOWN_PARTITION_SETS:
        if all(_is_int(obj.get(pk)) for pk in part_keys):
            for parent_key in parent_candidates:
                if _is_int(obj.get(parent_key)):
                    # Skip datasets+benchmarks == total when tombstones also exist and active is present
                    if (
                        part_keys == ("datasets", "benchmarks")
                        and parent_key == "total"
                        and _is_int(obj.get("active"))
                    ):
                        continue
                    checks_run[0] += 1
                    subtotal = sum(obj[pk] for pk in part_keys)
                    if subtotal != obj[parent_key]:
                        lhs = " + ".join(f"{pk}({obj[pk]})" for pk in part_keys)
                        errors.append(
                            f"[ssot] {path_label}: {lhs} = {subtotal} != {parent_key}({obj[parent_key]})"
                        )
                    break

    # 3. Check `items` / `tombstones` / `active` / `total` closure
    items = obj.get("items")
    if isinstance(items, list):
        item_ids: list[str] = []
        in_items_tombstones = 0
        for idx, it in enumerate(items):
            if isinstance(it, dict):
                it_id = it.get("id")
                if isinstance(it_id, str) and it_id:
                    item_ids.append(it_id)
                status = str(it.get("status", "")).lower()
                if status in {"tombstone", "retired", "removed"} or it.get("tombstone") is True:
                    in_items_tombstones += 1

        if item_ids:
            checks_run[0] += 1
            dups = [k for k, c in Counter(item_ids).items() if c > 1]
            if dups:
                errors.append(f"[ssot] {path_label}.items: duplicate IDs {dups}")

        tombstones_raw = obj.get("tombstones")
        tombstone_ids: set[str] = set()
        tombstone_count: int | None = None
        if isinstance(tombstones_raw, list):
            tombstone_count = len(tombstones_raw)
            for t in tombstones_raw:
                if isinstance(t, str):
                    tombstone_ids.add(t)
                elif isinstance(t, dict) and isinstance(t.get("id"), str):
                    tombstone_ids.add(t["id"])
        elif _is_int(tombstones_raw):
            tombstone_count = tombstones_raw

        # Collect counts container (either same dict or nested `counts`/`summary`)
        count_holders: list[tuple[str, dict[str, Any]]] = [(path_label, obj)]
        for sub_key in ("counts", "summary"):
            if isinstance(obj.get(sub_key), dict):
                count_holders.append((f"{path_label}.{sub_key}", obj[sub_key]))

        item_id_set = set(item_ids)
        tombstones_inside_items = (
            in_items_tombstones > 0
            or (bool(tombstone_ids) and tombstone_ids.issubset(item_id_set))
        )

        for holder_label, holder in count_holders:
            declared_active = holder.get("active")
            declared_total = holder.get("total")
            declared_tomb = holder.get("tombstones")
            t_cnt = (
                len(declared_tomb)
                if isinstance(declared_tomb, list)
                else (declared_tomb if _is_int(declared_tomb) else tombstone_count)
            )
            eff_tomb = in_items_tombstones if in_items_tombstones > 0 else (t_cnt or 0)

            if _is_int(declared_active):
                checks_run[0] += 1
                if tombstones_inside_items:
                    expected_active = len(items) - eff_tomb
                    if declared_active != expected_active:
                        errors.append(
                            f"[ssot] {holder_label}: active={declared_active} != "
                            f"len(items)({len(items)}) - tombstones({eff_tomb}) = {expected_active}"
                        )
                elif t_cnt is not None:
                    # Compatible with either:
                    # (a) items includes tombstones without status flag: active == len(items) - t_cnt
                    # (b) items holds active entries only, tombstones separate: active == len(items)
                    #     and (total is absent or total == len(items) + t_cnt)
                    case_a = declared_active == len(items) - t_cnt
                    case_b = (
                        declared_active == len(items)
                        and (not _is_int(declared_total) or declared_total == len(items) + t_cnt)
                    )
                    if not (case_a or case_b):
                        errors.append(
                            f"[ssot] {holder_label}: active={declared_active} does not close "
                            f"with len(items)={len(items)} and tombstones={t_cnt}"
                        )
                else:
                    if declared_active != len(items):
                        errors.append(
                            f"[ssot] {holder_label}: active={declared_active} != len(items)={len(items)}"
                        )

            if _is_int(declared_total):
                checks_run[0] += 1
                expected_totals = {len(items)}
                if not tombstones_inside_items and t_cnt is not None:
                    expected_totals.add(len(items) + t_cnt)
                if declared_total not in expected_totals:
                    errors.append(
                        f"[ssot] {holder_label}: total={declared_total} not in expected "
                        f"{sorted(expected_totals)} (len(items)={len(items)}, tombstones={t_cnt})"
                    )

            # Cross-check dataset / benchmark counts against active item kinds when present
            active_items = [
                it
                for it in items
                if isinstance(it, dict)
                and str(it.get("status", "")).lower() not in {"tombstone", "retired", "removed"}
                and it.get("tombstone") is not True
                and it.get("id") not in tombstone_ids
            ]
            if active_items:
                kinds = Counter(
                    str(it.get("kind") or it.get("type") or "").lower()
                    for it in active_items
                    if it.get("kind") or it.get("type")
                )
                if kinds:
                    if _is_int(holder.get("datasets")) and "dataset" in kinds:
                        checks_run[0] += 1
                        if holder["datasets"] != kinds["dataset"]:
                            errors.append(
                                f"[ssot] {holder_label}: datasets={holder['datasets']} != "
                                f"counted active kind=='dataset' ({kinds['dataset']})"
                            )
                    if _is_int(holder.get("benchmarks")) and "benchmark" in kinds:
                        checks_run[0] += 1
                        if holder["benchmarks"] != kinds["benchmark"]:
                            errors.append(
                                f"[ssot] {holder_label}: benchmarks={holder['benchmarks']} != "
                                f"counted active kind=='benchmark' ({kinds['benchmark']})"
                            )

    # 4. Also check `datasets` / `corpora` + `benchmarks` list style in datasets_benchmarks_ssot.json
    def _is_entry_tombstone(it: Any) -> bool:
        if not isinstance(it, dict):
            return False
        status = str(it.get("status", "")).strip().lower()
        return status in {"tombstone", "retracted_tombstone", "retired", "removed"} or it.get("tombstone") is True

    def _is_entry_active(it: Any) -> bool:
        if not isinstance(it, dict):
            return True
        if isinstance(it.get("active"), bool):
            return bool(it["active"])
        return not _is_entry_tombstone(it)

    if isinstance(obj.get("corpora"), list) and isinstance(obj.get("benchmarks"), list):
        corp_list = obj["corpora"]
        bm_list = obj["benchmarks"]
        all_entries = [*corp_list, *bm_list]
        entry_ids = [
            str(it.get("id")).strip()
            for it in all_entries
            if isinstance(it, dict) and isinstance(it.get("id"), str) and it.get("id").strip()
        ]
        if entry_ids:
            checks_run[0] += 1
            dups = [k for k, c in Counter(entry_ids).items() if c > 1]
            if dups:
                errors.append(f"[ssot] {path_label}: duplicate IDs across corpora/benchmarks: {dups}")

        corp_total = len(corp_list)
        corp_active = sum(1 for it in corp_list if _is_entry_active(it))
        bm_total = len(bm_list)
        bm_active = sum(1 for it in bm_list if _is_entry_active(it))
        tomb_in_items = sum(1 for it in all_entries if _is_entry_tombstone(it))
        tomb_raw = obj.get("tombstones", [])
        if isinstance(tomb_raw, list):
            tomb_list_cnt = len(tomb_raw)
            checks_run[0] += 1
            if tomb_list_cnt != tomb_in_items:
                errors.append(
                    f"[ssot] {path_label}.tombstones: len(tombstones)={tomb_list_cnt} != "
                    f"retracted/tombstone entries in corpora+benchmarks ({tomb_in_items})"
                )
        elif _is_int(tomb_raw):
            tomb_list_cnt = tomb_raw
        else:
            tomb_list_cnt = tomb_in_items

        active_total = corp_active + bm_active
        total_slots = corp_total + bm_total

        for sub_key in ("counts", "summary"):
            holder = obj.get(sub_key)
            if not isinstance(holder, dict):
                continue
            expected_fields = (
                ("corpora_total", corp_total),
                ("corpora_active", corp_active),
                ("benchmarks_total", bm_total),
                ("benchmarks_active", bm_active),
                ("tombstone_count", tomb_in_items),
                ("active_total", active_total),
                ("total_slots", total_slots),
            )
            for field_name, expected_val in expected_fields:
                if _is_int(holder.get(field_name)):
                    checks_run[0] += 1
                    if holder[field_name] != expected_val:
                        errors.append(
                            f"[ssot] {path_label}.{sub_key}.{field_name}={holder[field_name]} != "
                            f"recomputed {expected_val}"
                        )

    if isinstance(obj.get("datasets"), list) and isinstance(obj.get("benchmarks"), list):
        ds_list = obj["datasets"]
        bm_list = obj["benchmarks"]
        tomb_raw = obj.get("tombstones", [])
        tomb_cnt = len(tomb_raw) if isinstance(tomb_raw, list) else (tomb_raw if _is_int(tomb_raw) else 0)
        ds_active = sum(1 for it in ds_list if _is_entry_active(it))
        bm_active = sum(1 for it in bm_list if _is_entry_active(it))
        for sub_key in ("counts", "summary"):
            holder = obj.get(sub_key)
            if not isinstance(holder, dict):
                continue
            if _is_int(holder.get("datasets")):
                checks_run[0] += 1
                if holder["datasets"] != ds_active:
                    errors.append(
                        f"[ssot] {path_label}.{sub_key}.datasets={holder['datasets']} != {ds_active}"
                    )
            if _is_int(holder.get("benchmarks")):
                checks_run[0] += 1
                if holder["benchmarks"] != bm_active:
                    errors.append(
                        f"[ssot] {path_label}.{sub_key}.benchmarks={holder['benchmarks']} != {bm_active}"
                    )
            if _is_int(holder.get("active")):
                checks_run[0] += 1
                if holder["active"] != ds_active + bm_active:
                    errors.append(
                        f"[ssot] {path_label}.{sub_key}.active={holder['active']} != "
                        f"datasets({ds_active}) + benchmarks({bm_active})"
                    )
            if _is_int(holder.get("total")):
                checks_run[0] += 1
                expected = {len(ds_list) + len(bm_list), ds_active + bm_active + tomb_cnt}
                if holder["total"] not in expected:
                    errors.append(
                        f"[ssot] {path_label}.{sub_key}.total={holder['total']} not in {sorted(expected)}"
                    )

    # 4b. Check reports_guard closure: reports_file_count == expected_exact_count == len(files)
    if _is_int(obj.get("reports_file_count")) and _is_int(obj.get("expected_exact_count")):
        checks_run[0] += 1
        if obj["reports_file_count"] != obj["expected_exact_count"]:
            errors.append(
                f"[ssot] {path_label}: reports_file_count({obj['reports_file_count']}) != "
                f"expected_exact_count({obj['expected_exact_count']})"
            )
    if _is_int(obj.get("reports_file_count")) and isinstance(obj.get("files"), list):
        files_list = obj["files"]
        checks_run[0] += 1
        if obj["reports_file_count"] != len(files_list):
            errors.append(
                f"[ssot] {path_label}: reports_file_count({obj['reports_file_count']}) != "
                f"len(files)({len(files_list)})"
            )
        if _is_int(obj.get("expected_exact_count")):
            checks_run[0] += 1
            if obj["expected_exact_count"] != len(files_list):
                errors.append(
                    f"[ssot] {path_label}: expected_exact_count({obj['expected_exact_count']}) != "
                    f"len(files)({len(files_list)})"
                )

    # 5. Recurse into nested dicts
    for key, val in obj.items():
        if isinstance(val, dict) and not key.startswith("by_"):
            _check_dict_count_closure(val, f"{path_label}.{key}", errors, checks_run)


def check_ssot_schemas(root: Path) -> tuple[list[str], dict[str, Any]]:
    """Validate parent-child count closure for optional SSOT schema files."""
    errors: list[str] = []
    checks_run = [0]
    checked_files: list[str] = []
    skipped_files: list[str] = []

    for rel_str in (
        "schema/counts_ssot.json",
        "schema/datasets_benchmarks_ssot.json",
    ):
        path = root / rel_str
        if not path.exists():
            skipped_files.append(rel_str)
            continue
        checked_files.append(rel_str)
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            errors.append(f"[ssot] Failed to parse {rel_str}: {exc}")
            continue
        if not isinstance(data, dict):
            errors.append(f"[ssot] {rel_str}: root JSON must be an object.")
            continue
        _check_dict_count_closure(data, rel_str, errors, checks_run)

    return errors, {
        "ssot_files_checked": checked_files,
        "ssot_files_skipped": skipped_files,
        "ssot_closure_checks": checks_run[0],
    }


def _read_wav_header(path: Path) -> tuple[int, int, float]:
    """Return (sample_rate, channels, duration_s) from WAV header via stdlib wave."""
    with wave.open(str(path), "rb") as w:
        sr = w.getframerate()
        ch = w.getnchannels()
        n_frames = w.getnframes()
        if sr <= 0 or ch <= 0 or n_frames <= 0:
            raise ValueError(f"Invalid WAV header: sr={sr}, ch={ch}, frames={n_frames}")
    return sr, ch, n_frames / float(sr)


def _read_ogg_opus_header(path: Path) -> tuple[int, int, float]:
    """Return (input_sample_rate, channels, duration_s) from Ogg Opus via pure stdlib.

    Per RFC 7845, Opus granule positions are always measured at 48,000 Hz;
    duration is ``(last_granule_position - pre_skip) / 48000.0``.
    """
    data = path.read_bytes()
    if len(data) < 47 or data[:4] != b"OggS":
        raise ValueError("Missing OggS capture pattern at offset 0")

    # Parse first Ogg page to extract OpusHead payload
    n_segments = data[26]
    header_end = 27 + n_segments
    if header_end > len(data):
        raise ValueError("Truncated Ogg page segment table")
    seg_table = data[27:header_end]
    payload_len = sum(seg_table)
    payload = data[header_end : header_end + payload_len]
    if len(payload) < 19 or payload[:8] != b"OpusHead":
        raise ValueError("First Ogg page does not start with OpusHead")

    version = payload[8]
    if version != 1:
        raise ValueError(f"Unsupported OpusHead version: {version}")
    channels = payload[9]
    pre_skip = struct.unpack_from("<H", payload, 10)[0]
    input_sr = struct.unpack_from("<I", payload, 12)[0]

    # Walk backward to find the final valid OggS page with non-negative granule position
    pos = len(data)
    last_granule: int | None = None
    while True:
        idx = data.rfind(b"OggS", 0, pos)
        if idx < 0:
            break
        if idx + 27 <= len(data) and data[idx + 4] == 0:
            granule = struct.unpack_from("<q", data, idx + 6)[0]
            if granule >= 0:
                last_granule = granule
                break
        pos = idx

    if last_granule is None or last_granule <= pre_skip:
        raise ValueError(f"Invalid Ogg Opus final granule position: {last_granule} (pre_skip={pre_skip})")

    duration_s = (last_granule - pre_skip) / 48000.0
    return input_sr, channels, duration_s


def _verify_audio_manifest(
    root: Path,
    manifest_rel: str,
    *,
    required: bool,
    strict: bool,
) -> tuple[list[str], dict[str, Any]]:
    errors: list[str] = []
    manifest_path = root / manifest_rel
    if not manifest_path.exists():
        if required:
            errors.append(f"[audio] Required manifest missing: {manifest_rel}")
        return errors, {"path": manifest_rel, "status": "absent", "clips_checked": 0}

    try:
        data = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        return [f"[audio] Failed to parse {manifest_rel}: {exc}"], {
            "path": manifest_rel,
            "status": "parse_error",
            "clips_checked": 0,
        }

    if not isinstance(data, dict):
        return [f"[audio] {manifest_rel}: root JSON must be an object."], {
            "path": manifest_rel,
            "status": "invalid",
            "clips_checked": 0,
        }

    clips = data.get("clips")
    if clips is None:
        clips = data.get("entries")
    if clips is None:
        clips = data.get("items")
    if not isinstance(clips, list):
        return [f"[audio] {manifest_rel}: missing clips/entries/items list."], {
            "path": manifest_rel,
            "status": "invalid",
            "clips_checked": 0,
        }

    counts = data.get("counts")
    if not clips:
        if isinstance(counts, dict) and _is_int(counts.get("total")) and counts["total"] != 0:
            errors.append(
                f"[audio] {manifest_rel}: counts.total={counts['total']} != 0 for empty clips list."
            )
        return errors, {"path": manifest_rel, "status": "empty_scaffold", "clips_checked": 0}

    # 1. Verify declared counts closure against actual clips list
    tier_counter: Counter[str] = Counter()
    group_counter: Counter[str] = Counter()
    group_gains: dict[str, list[tuple[str, float]]] = defaultdict(list)
    seen_ids: set[str] = set()
    v2_owned = 0
    reused_masters = 0

    for idx, clip in enumerate(clips):
        if not isinstance(clip, dict):
            errors.append(f"[audio] {manifest_rel} clip[{idx}] is not an object.")
            continue
        cid = str(clip.get("id") or f"clip#{idx}")
        if cid in seen_ids:
            errors.append(f"[audio] {manifest_rel}: duplicate clip id {cid!r}")
        seen_ids.add(cid)

        tier = clip.get("provenance_tier")
        if isinstance(tier, str) and tier:
            tier_counter[tier] += 1

        gid = clip.get("group_id")
        if isinstance(gid, str) and gid:
            group_counter[gid] += 1
            gain = clip.get("export_gain")
            if _is_num(gain):
                group_gains[gid].append((cid, float(gain)))

        rel_clip_path = clip.get("path") or clip.get("file")
        if not isinstance(rel_clip_path, str) or not rel_clip_path.strip():
            errors.append(f"[audio] {manifest_rel} ({cid}): missing path/file field.")
            continue

        if rel_clip_path.startswith("assets/audio/v2/"):
            v2_owned += 1
        else:
            reused_masters += 1

        clip_path = root / rel_clip_path
        if not clip_path.exists():
            # Also try relative to manifest directory if bare filename was given
            alt = manifest_path.parent / rel_clip_path
            if alt.exists():
                clip_path = alt
            else:
                errors.append(f"[audio] {manifest_rel} ({cid}): audio file not found: {rel_clip_path}")
                continue

        # Byte size consistency
        actual_bytes = clip_path.stat().st_size
        if _is_int(clip.get("bytes")) and actual_bytes != clip["bytes"]:
            errors.append(
                f"[audio] {manifest_rel} ({cid}): bytes={clip['bytes']} != actual file size {actual_bytes}"
            )
        if _is_int(clip.get("file_bytes")) and actual_bytes != clip["file_bytes"]:
            errors.append(
                f"[audio] {manifest_rel} ({cid}): file_bytes={clip['file_bytes']} != actual file size {actual_bytes}"
            )

        # Header consistency (WAV vs Ogg Opus)
        suffix = clip_path.suffix.lower()
        try:
            if suffix == ".wav":
                hdr_sr, hdr_ch, hdr_dur = _read_wav_header(clip_path)
                dur_tol = 0.001 if strict else 0.002
            elif suffix in {".ogg", ".opus"}:
                hdr_sr, hdr_ch, hdr_dur = _read_ogg_opus_header(clip_path)
                dur_tol = 0.02 if strict else 0.05
            else:
                errors.append(
                    f"[audio] {manifest_rel} ({cid}): unsupported audio extension {suffix!r}"
                )
                continue
        except (OSError, ValueError, wave.Error) as exc:
            errors.append(f"[audio] {manifest_rel} ({cid}): header read failed: {exc}")
            continue

        if _is_int(clip.get("channels")) and hdr_ch != clip["channels"]:
            errors.append(
                f"[audio] {manifest_rel} ({cid}): channels={clip['channels']} != header {hdr_ch}"
            )
        if suffix == ".wav" and _is_int(clip.get("sample_rate")) and hdr_sr != clip["sample_rate"]:
            errors.append(
                f"[audio] {manifest_rel} ({cid}): sample_rate={clip['sample_rate']} != header {hdr_sr}"
            )
        if _is_num(clip.get("duration_s")):
            decl_dur = float(clip["duration_s"])
            if abs(hdr_dur - decl_dur) > dur_tol:
                errors.append(
                    f"[audio] {manifest_rel} ({cid}): duration_s={decl_dur:.6f} != "
                    f"header={hdr_dur:.6f} (diff={abs(hdr_dur - decl_dur):.6f}s > {dur_tol}s)"
                )

    # 2. Verify counts object closure
    if isinstance(counts, dict):
        if _is_int(counts.get("total")) and counts["total"] != len(clips):
            errors.append(
                f"[audio] {manifest_rel}: counts.total={counts['total']} != len(clips)={len(clips)}"
            )
        if _is_int(counts.get("groups")) and counts["groups"] != len(group_counter):
            errors.append(
                f"[audio] {manifest_rel}: counts.groups={counts['groups']} != unique group_id count {len(group_counter)}"
            )
        if _is_int(counts.get("new_v2_clips")) and _is_int(counts.get("reused_real_masters")):
            if counts["new_v2_clips"] != v2_owned:
                errors.append(
                    f"[audio] {manifest_rel}: counts.new_v2_clips={counts['new_v2_clips']} != {v2_owned}"
                )
            if counts["reused_real_masters"] != reused_masters:
                errors.append(
                    f"[audio] {manifest_rel}: counts.reused_real_masters={counts['reused_real_masters']} != {reused_masters}"
                )
            if _is_int(counts.get("total")) and counts["new_v2_clips"] + counts["reused_real_masters"] != counts["total"]:
                errors.append(
                    f"[audio] {manifest_rel}: new_v2_clips + reused_real_masters != total"
                )
        by_tier = counts.get("by_provenance_tier")
        if isinstance(by_tier, dict):
            if sum(v for v in by_tier.values() if _is_int(v)) != len(clips):
                errors.append(
                    f"[audio] {manifest_rel}: sum(counts.by_provenance_tier) != len(clips)={len(clips)}"
                )
            if dict(tier_counter) != by_tier:
                errors.append(
                    f"[audio] {manifest_rel}: counts.by_provenance_tier={by_tier} != actual={dict(tier_counter)}"
                )
        by_group = counts.get("by_group") or counts.get("by_group_id")
        if isinstance(by_group, dict):
            if dict(group_counter) != by_group:
                errors.append(
                    f"[audio] {manifest_rel}: counts.by_group={by_group} != actual={dict(group_counter)}"
                )

    # 3. Verify shared export_gain within each group_id
    for gid, entries in sorted(group_gains.items()):
        if len(entries) < 2:
            continue
        base_cid, base_gain = entries[0]
        for cid, gain in entries[1:]:
            if abs(gain - base_gain) > 1e-6:
                errors.append(
                    f"[audio] {manifest_rel}: group_id={gid!r} export_gain mismatch: "
                    f"{base_cid}={base_gain} vs {cid}={gain} (diff={abs(gain - base_gain):.2e} > 1e-6)"
                )

    return errors, {
        "path": manifest_rel,
        "status": "checked",
        "clips_checked": len(clips),
        "groups_checked": len(group_counter),
    }


MIN_VOL1_5_NON_TALKER_TO_TALKER_RATIO = 20.0
MIN_RL_THINKER_SHARE_PCT = 95.0
MAX_CH26_TALKER_SHARE_PCT = 8.0


def _extract_h2_section_bytes(md_path: Path, heading_re: re.Pattern[str]) -> int | None:
    text = md_path.read_text(encoding="utf-8")
    m = heading_re.search(text)
    if not m:
        return None
    m_next = re.search(r"^##\s+", text[m.end() :], re.MULTILINE)
    end = m.end() + m_next.start() if m_next else len(text)
    return len(text[m.start() : end].encode("utf-8"))


def _parse_role_chapter_nums(raw: Any) -> list[int]:
    """Parse a list of chapter numbers or chapter IDs (e.g. [34], ['ch34'], ['27'])."""
    if not isinstance(raw, (list, tuple)):
        return []
    nums: list[int] = []
    for item in raw:
        if isinstance(item, int) and not isinstance(item, bool):
            nums.append(item)
        elif isinstance(item, str):
            m = re.search(r"(\d+)", item)
            if m:
                nums.append(int(m.group(1)))
    return nums


def _parse_talker_sidebars(raw: Any) -> dict[int, list[str]]:
    """Parse Talker sidebar section specs such as {24: '24.6', 26: '26.5'} or ['24.6', '26.5']."""
    sidebars: dict[int, list[str]] = defaultdict(list)
    if isinstance(raw, dict):
        for k, v in raw.items():
            k_nums = _parse_role_chapter_nums([k])
            if not k_nums:
                continue
            ch_num = k_nums[0]
            vals = v if isinstance(v, (list, tuple)) else [v]
            for sec in vals:
                if isinstance(sec, str) and sec.strip():
                    sidebars[ch_num].append(sec.strip())
    elif isinstance(raw, (list, tuple)):
        for item in raw:
            if isinstance(item, str) and "." in item:
                head = item.strip().split(".", 1)[0]
                if head.isdigit():
                    sidebars[int(head)].append(item.strip())
    return dict(sidebars)


def _load_manifest_for_ratios(root: Path) -> dict[str, Any]:
    mpath = root / "scripts" / "book_manifest.json"
    if not mpath.is_file():
        return {}
    try:
        data = json.loads(mpath.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except (OSError, json.JSONDecodeError):
        return {}


def check_thinker_talker_ratios(root: Path) -> tuple[list[str], dict[str, Any]]:
    """Recompute Thinker-first ratios across Vol.1-Vol.5 core track and RL chapters
    for ZH (and EN unless workflow_stage == 'zh_rewrite') to guard against silent claim drift.

    Reads ``book_manifest.json:role_chapters`` (supporting both v3.0 44-doc layout
    and v4.0 12-volume 70-doc layout with ``[0-6][0-9]_*.md``).
    Skips gracefully on minimal synthetic temp roots that do not include chapter trees.
    """
    errors: list[str] = []
    metrics: dict[str, Any] = {}
    is_main_repo = root.resolve() == ROOT.resolve()
    manifest = _load_manifest_for_ratios(root)
    stage = str(manifest.get("workflow_stage") or "bilingual_release")
    v4_arch = manifest.get("v4_architecture") if isinstance(manifest.get("v4_architecture"), dict) else {}
    v3_arch = manifest.get("v3_architecture") if isinstance(manifest.get("v3_architecture"), dict) else {}
    is_v4_manifest = bool(v4_arch.get("active") is True) or len(manifest.get("chapters", [])) >= 60

    if stage == "zh_rewrite":
        lang_dirs: tuple[tuple[str, Path], ...] = (("zh", root / "chapters"),)
    else:
        lang_dirs = (("zh", root / "chapters"), ("en", root / "chapters_en"))

    present = [(lang, d) for lang, d in lang_dirs if d.is_dir()]
    if not present and not is_main_repo:
        return errors, {"status": "skipped_no_chapters", "editions": {}}

    raw_roles = (
        (v4_arch.get("role_chapters") if is_v4_manifest else None)
        or manifest.get("role_chapters")
        or (v3_arch.get("role_chapters") if not is_v4_manifest else None)
        or {}
    )
    if not isinstance(raw_roles, dict):
        raw_roles = {}

    for lang, ch_dir in lang_dirs:
        if not ch_dir.is_dir():
            if is_main_repo:
                errors.append(f"[ratio] Missing chapter directory for {lang}: {ch_dir.name}/")
            continue

        all_numbered: dict[int, Path] = {}
        for p in sorted(ch_dir.glob("[0-6][0-9]_*.md")):
            if "appendix" in p.name.lower():
                continue
            m = re.match(r"^(\d{2})_", p.name)
            if m:
                num = int(m.group(1))
                if num >= 1:
                    all_numbered[num] = p

        # Activate v4 70-doc ratio mode only when v4 numbered chapters (> 37) exist on disk;
        # during pre-migration zh_rewrite staging (disk still at v3 01..37), seamlessly keep v3 ratios.
        has_v4_disk = any(num > 37 for num in all_numbered)
        is_v4 = has_v4_disk
        max_ch_num = 63 if is_v4 else 37
        ch_map: dict[int, Path] = {n: p for n, p in all_numbered.items() if 1 <= n <= max_ch_num}
        effective_roles = raw_roles if is_v4 else (
            v3_arch.get("role_chapters") if isinstance(v3_arch.get("role_chapters"), dict) else {}
        )

        talker_chapters = _parse_role_chapter_nums(effective_roles.get("talker_chapters"))
        if not talker_chapters:
            talker_chapters = [34] if is_v4 else [17]

        talker_rl_chapters = _parse_role_chapter_nums(effective_roles.get("talker_rl_chapters"))
        if not talker_rl_chapters and is_v4 and "talker_rl_chapters" not in effective_roles:
            talker_rl_chapters = [30]

        rl_chapters = _parse_role_chapter_nums(effective_roles.get("rl_chapters"))
        if not rl_chapters:
            rl_chapters = [27, 28, 29, 30] if is_v4 else [25, 26]

        elective_chapters = _parse_role_chapter_nums(effective_roles.get("elective_chapters"))
        gen_elective_chapters = _parse_role_chapter_nums(
            effective_roles.get("gen_elective_chapters") or effective_roles.get("generation_elective_chapters")
        )
        if not is_v4:
            if not elective_chapters:
                elective_chapters = [35, 36, 37]
            if not gen_elective_chapters:
                gen_elective_chapters = [35, 36]

        core_chapters = _parse_role_chapter_nums(
            effective_roles.get("core_backbone_chapters")
            or effective_roles.get("core_chapters")
            or effective_roles.get("vol1_5_chapters")
            or effective_roles.get("main_track_chapters")
        )
        if not core_chapters:
            if is_v4:
                elective_set = set(elective_chapters)
                core_chapters = [n for n in range(1, max_ch_num + 1) if n not in elective_set]
            else:
                core_chapters = list(range(1, 35))

        if "talker_sidebars" in effective_roles or "talker_sidebar_sections" in effective_roles:
            talker_sidebars = _parse_talker_sidebars(
                effective_roles.get("talker_sidebars")
                if "talker_sidebars" in effective_roles
                else effective_roles.get("talker_sidebar_sections")
            )
        else:
            talker_sidebars = {} if is_v4 else {24: ["24.6"], 26: ["26.5"]}

        required_nums = sorted(
            set(core_chapters) | set(talker_chapters) | set(talker_rl_chapters) | set(rl_chapters)
        )
        missing_core = [i for i in required_nums if i not in ch_map]
        if missing_core:
            if is_main_repo:
                errors.append(f"[ratio] {lang}: missing required chapters {missing_core[:5]}")
            continue

        sidebar_bytes_by_ch: dict[int, int] = {}
        sidebar_missing = False
        for sb_ch, sec_ids in sorted(talker_sidebars.items()):
            if sb_ch not in ch_map:
                errors.append(f"[ratio] {lang}: missing Talker sidebar host chapter {sb_ch}")
                sidebar_missing = True
                continue
            ch_sb_total = 0
            for sec_id in sec_ids:
                sb_bytes = _extract_h2_section_bytes(
                    ch_map[sb_ch], re.compile(rf"^##\s+{re.escape(sec_id)}\b", re.MULTILINE)
                )
                if sb_bytes is None or sb_bytes <= 0:
                    errors.append(
                        f"[ratio] {lang}: missing Talker sidebar heading '## {sec_id}' in {ch_map[sb_ch].name}"
                    )
                    sidebar_missing = True
                else:
                    ch_sb_total += sb_bytes
            sidebar_bytes_by_ch[sb_ch] = ch_sb_total
        if sidebar_missing:
            continue

        core_set = set(core_chapters)
        talker_set = set(talker_chapters)
        talker_rl_set = set(talker_rl_chapters)
        all_talker_chapters_set = talker_set | talker_rl_set
        vol1_5_bytes = sum(len(ch_map[i].read_bytes()) for i in core_chapters)
        talker_chapter_bytes = sum(
            len(ch_map[i].read_bytes()) for i in sorted(all_talker_chapters_set) if i in core_set
        )
        talker_sidebar_bytes = sum(
            b
            for ch_num, b in sidebar_bytes_by_ch.items()
            if ch_num in core_set and ch_num not in all_talker_chapters_set
        )
        talker_v1_5 = talker_chapter_bytes + talker_sidebar_bytes
        if talker_v1_5 <= 0 or vol1_5_bytes <= 0:
            errors.append(f"[ratio] {lang}: non-positive Talker or core track bytes ({talker_v1_5}/{vol1_5_bytes})")
            continue

        non_talker_v1_5 = vol1_5_bytes - talker_v1_5
        v1_5_ratio = non_talker_v1_5 / float(talker_v1_5)
        v1_5_talker_pct = 100.0 * talker_v1_5 / float(vol1_5_bytes)

        rl_bytes = sum(len(ch_map[i].read_bytes()) for i in rl_chapters)
        rl_talker_bytes = sum(
            len(ch_map[i].read_bytes()) if i in all_talker_chapters_set else sidebar_bytes_by_ch.get(i, 0)
            for i in rl_chapters
        )
        rl_thinker_pct = 100.0 * (rl_bytes - rl_talker_bytes) / float(rl_bytes)
        rl_talker_pct = 100.0 * rl_talker_bytes / float(rl_bytes)

        max_rl_ch_talker_pct = 0.0
        max_rl_ch_num: int | None = None
        for rl_ch in rl_chapters:
            if rl_ch in all_talker_chapters_set:
                pct = 100.0 * len(ch_map[rl_ch].read_bytes()) / float(rl_bytes) if rl_bytes > 0 else 0.0
            else:
                sb_b = sidebar_bytes_by_ch.get(rl_ch, 0)
                pct = 100.0 * sb_b / float(len(ch_map[rl_ch].read_bytes())) if sb_b > 0 else 0.0
            if pct > 0.0 and pct >= max_rl_ch_talker_pct:
                max_rl_ch_talker_pct = pct
                max_rl_ch_num = rl_ch

        v1_6_ratio: float | None = None
        if elective_chapters and all(i in ch_map for i in elective_chapters):
            extra_electives = [i for i in elective_chapters if i not in core_set]
            vol1_6_bytes = vol1_5_bytes + sum(len(ch_map[i].read_bytes()) for i in extra_electives)
            gen_v1_6 = talker_v1_5 + sum(
                len(ch_map[i].read_bytes())
                for i in gen_elective_chapters
                if i in ch_map and i not in all_talker_chapters_set
            )
            if gen_v1_6 > 0:
                v1_6_ratio = round((vol1_6_bytes - gen_v1_6) / float(gen_v1_6), 2)

        ed_metrics: dict[str, Any] = {
            "vol1_5_non_talker_to_talker_ratio": round(v1_5_ratio, 2),
            "vol1_5_talker_pct": round(v1_5_talker_pct, 2),
            "vol1_6_non_gen_to_gen_ratio": v1_6_ratio,
            "rl_ch25_26_thinker_pct": round(rl_thinker_pct, 2),
            "rl_ch25_26_talker_pct": round(rl_talker_pct, 2),
            "ch26_talker_pct": round(max_rl_ch_talker_pct, 2),
        }
        if is_v4:
            ed_metrics["rl_thinker_pct"] = round(rl_thinker_pct, 2)
            ed_metrics["rl_talker_pct"] = round(rl_talker_pct, 2)
            ed_metrics["rl_chapters"] = rl_chapters
            ed_metrics["talker_chapters"] = talker_chapters
            ed_metrics["talker_rl_chapters"] = talker_rl_chapters
            ed_metrics["core_chapter_count"] = len(core_chapters)
        metrics[lang] = ed_metrics

        if v1_5_ratio < MIN_VOL1_5_NON_TALKER_TO_TALKER_RATIO:
            errors.append(
                f"[ratio] {lang}: Vol.1-Vol.5 non-Talker:Talker ratio={v1_5_ratio:.2f}:1 "
                f"< {MIN_VOL1_5_NON_TALKER_TO_TALKER_RATIO:.1f}:1 floor."
            )
        if rl_thinker_pct < MIN_RL_THINKER_SHARE_PCT:
            rl_label = f"Ch{rl_chapters[0]}-{rl_chapters[-1]}" if len(rl_chapters) > 1 else f"Ch{rl_chapters[0]}"
            errors.append(
                f"[ratio] {lang}: {rl_label} RL Thinker share={rl_thinker_pct:.2f}% "
                f"< {MIN_RL_THINKER_SHARE_PCT:.1f}% floor."
            )
        if max_rl_ch_talker_pct > MAX_CH26_TALKER_SHARE_PCT:
            ch_lbl = f"Ch{max_rl_ch_num}" if max_rl_ch_num is not None else "RL chapter"
            share_kind = "Talker RL share" if (max_rl_ch_num in all_talker_chapters_set) else "Talker sidebar share"
            errors.append(
                f"[ratio] {lang}: {ch_lbl} {share_kind}={max_rl_ch_talker_pct:.2f}% "
                f"> {MAX_CH26_TALKER_SHARE_PCT:.1f}% cap."
            )

    return errors, {"status": "checked" if metrics else "skipped_no_chapters", "editions": metrics}


def run_audit(root: Path = ROOT, *, strict: bool = False) -> tuple[list[str], dict[str, Any]]:
    all_errors: list[str] = []

    md_errors, md_stats = check_markdown_sum_tables(root, strict=strict)
    all_errors.extend(md_errors)

    ssot_errors, ssot_stats = check_ssot_schemas(root)
    all_errors.extend(ssot_errors)

    v2_errors, v2_stats = _verify_audio_manifest(
        root, "assets/audio/v2/MANIFEST_V2.json", required=True, strict=strict
    )
    all_errors.extend(v2_errors)

    real_errors, real_stats = _verify_audio_manifest(
        root, "assets/audio/real_bench/MANIFEST_REAL.json", required=False, strict=strict
    )
    all_errors.extend(real_errors)

    ratio_errors, ratio_stats = check_thinker_talker_ratios(root)
    all_errors.extend(ratio_errors)

    summary = {
        "strict": strict,
        "markdown": md_stats,
        "ssot": ssot_stats,
        "audio_v2": v2_stats,
        "audio_real_bench": real_stats,
        "thinker_talker_ratios": ratio_stats,
        "error_count": len(all_errors),
    }
    return all_errors, summary


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Audit arithmetic & count-closure consistency across Markdown tables, SSOT schemas, and audio manifests."
    )
    parser.add_argument(
        "--check",
        action="store_true",
        help="Run full read-only audit (default behavior when invoked with no arguments).",
    )
    parser.add_argument(
        "--strict",
        action="store_true",
        help="Use tighter floating-point tolerances for table sums and audio header durations.",
    )
    parser.add_argument(
        "--root",
        type=Path,
        default=ROOT,
        help="Repository root directory (defaults to parent of scripts/).",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        dest="emit_json",
        help="Emit machine-readable JSON summary to stdout.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    errors, summary = run_audit(args.root.resolve(), strict=args.strict)

    if args.emit_json:
        print(json.dumps({"summary": summary, "errors": errors}, ensure_ascii=False, indent=2))
    else:
        md = summary["markdown"]
        ssot = summary["ssot"]
        v2 = summary["audio_v2"]
        rb = summary["audio_real_bench"]
        if errors:
            for err in errors:
                print(f"[FAIL] {err}", file=sys.stderr)
            print(
                f"[FAIL] audit_arithmetic_consistency: {len(errors)} error(s) "
                f"(md_tables={md['sum_check_tables']}, ssot_checks={ssot['ssot_closure_checks']}, "
                f"v2_clips={v2['clips_checked']}, real_bench={rb['clips_checked']}).",
                file=sys.stderr,
            )
            return 1

        ratio_editions = summary.get("thinker_talker_ratios", {}).get("editions", {})
        ratio_str = ""
        if "zh" in ratio_editions:
            rz = ratio_editions["zh"]
            ratio_str = (
                f", thinker_ratio(zh)={rz['vol1_5_non_talker_to_talker_ratio']}:1 "
                f"(RL={rz['rl_ch25_26_thinker_pct']}%)"
            )
        print(
            f"[OK] audit_arithmetic_consistency passed: "
            f"md_files={md['markdown_files_scanned']}, sum_check_tables={md['sum_check_tables']} "
            f"(cols={md['sum_check_columns']}), "
            f"ssot_checked={len(ssot['ssot_files_checked'])} "
            f"(skipped={len(ssot['ssot_files_skipped'])}, closure_checks={ssot['ssot_closure_checks']}), "
            f"audio_v2={v2['clips_checked']} clips/{v2.get('groups_checked', 0)} groups, "
            f"audio_real_bench={rb['clips_checked']} ({rb['status']}){ratio_str}."
        )
    return 1 if errors else 0


if __name__ == "__main__":
    raise SystemExit(main())
