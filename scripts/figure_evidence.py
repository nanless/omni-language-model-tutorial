#!/usr/bin/env python3
"""Inspect bilingual figure sources, reports, PNG readability cues and entry SVGs without drawing."""
from __future__ import annotations

import argparse
import ast
from collections import Counter, defaultdict
from functools import lru_cache
import json
from pathlib import Path
import re
import sys
from xml.etree import ElementTree

from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.manifest_utils import (
    is_v3_or_v4_active,
    load_manifest,
    valid_figure_host_dirs,
    workflow_stage,
)
from scripts.portable_figure_report_checks import FIGURE_CONTRACTS, _REPORT_ORACLES

INDEX = ROOT / "docs/figure-evidence.md"
GRAYSCALE_INDEX = ROOT / "docs/figure-grayscale.md"
SERIES = frozenset("plot scatter bar barh step hist imshow contour contourf pcolormesh "
                   "quiver fill_between axhline axvline axhspan axvspan hlines vlines".split())
AXES = frozenset("set_title set_xlabel set_ylabel set_xscale set_yscale set_xticks set_yticks "
                 "set_xticklabels set_yticklabels legend set_xlim set_ylim tick_params colorbar".split())
STYLES = {"marker", "hatch", "linestyle", "ls", "dashes"}
SVG_NAMES = ("course-cover", "course-cover-still", "duplex-compare")


def _is_v2_manifest() -> bool:
    manifest_path = ROOT / "scripts/book_manifest.json"
    if not manifest_path.is_file():
        return False
    try:
        data = load_manifest(ROOT)
        return bool(data.get("v2_architecture") or data.get("v3_architecture") or data.get("v4_architecture"))
    except Exception:
        return False


def _current_workflow_stage() -> str:
    manifest_path = ROOT / "scripts/book_manifest.json"
    if not manifest_path.is_file():
        return "bilingual_release"
    return workflow_stage(load_manifest(ROOT))


def _normalize_bilingual_basename(rel_path: str) -> str:
    name = Path(rel_path).name
    if name.endswith("_EN.md"):
        return name[:-6] + ".md"
    return name


def _host_markdown_files(folder: str) -> list[Path]:
    """Expand valid figure host directories from manifest_utils for ZH ('chapters') or EN ('chapters_en')."""
    if folder not in ("chapters", "chapters_en"):
        base = ROOT / folder
        return sorted(base.glob("*.md")) if base.is_dir() else []

    is_en = folder == "chapters_en"
    manifest_path = ROOT / "scripts/book_manifest.json"
    host_dirs = (
        valid_figure_host_dirs(load_manifest(ROOT))
        if manifest_path.is_file()
        else ("chapters/", "exercises/", "docs/extensions/", "ecosystem/")
    )
    paths: list[Path] = []
    seen: set[Path] = set()
    for raw_dir in host_dirs:
        rel_dir = raw_dir.strip("/")
        if rel_dir in ("chapters", "exercises"):
            target_dir = ROOT / (f"{rel_dir}_en" if is_en else rel_dir)
            if not target_dir.is_dir():
                continue
            for p in sorted(target_dir.glob("*.md")):
                if p not in seen:
                    seen.add(p)
                    paths.append(p)
        else:
            target_dir = ROOT / rel_dir
            if target_dir.is_dir():
                for p in sorted(target_dir.glob("*.md")):
                    if is_en and not p.name.endswith("_EN.md"):
                        continue
                    if not is_en and p.name.endswith("_EN.md"):
                        continue
                    if p not in seen:
                        seen.add(p)
                        paths.append(p)
            if is_en:
                en_sibling = ROOT / f"{rel_dir}_en"
                if en_sibling.is_dir():
                    for p in sorted(en_sibling.glob("*.md")):
                        if p not in seen:
                            seen.add(p)
                            paths.append(p)
    paths.sort(key=lambda p: p.relative_to(ROOT).as_posix())
    return paths


def read_notes():
    """The last column is authored. Treat duplicates, lost notes and misdirected links as errors."""
    notes = {}
    links = {}
    for line in INDEX.read_text(encoding="utf-8").splitlines():
        match = re.match(r"^\| (\d+[a-z]?) \| .* \| ([^|]+) \|$", line)
        if match:
            key, note = match.groups()
            if key in notes:
                raise ValueError(f"Duplicate note {key}")
            notes[key] = note
            links[key] = re.findall(r"\]\(\.\./([^)]*)\)", line)
    expected = {str(c.number) for c in FIGURE_CONTRACTS}
    if set(notes) != expected:
        raise ValueError(f"Missing or unknown figure notes: {expected ^ set(notes)}")
    v2 = _is_v2_manifest()
    stage = _current_workflow_stage()
    zh_caps = captions("chapters")
    en_caps = captions("chapters_en")
    for contract in FIGURE_CONTRACTS:
        name, key = contract.filename, str(contract.number)
        zh_chapter = zh_caps[name]["chapter"]
        en_cap = en_caps.get(name)
        if stage == "zh_rewrite":
            en_chapter = en_cap["chapter"] if en_cap is not None else None
        else:
            if en_cap is None:
                raise ValueError(f"Missing English figure caption: {name}")
            en_chapter = en_cap["chapter"]
        tail = [f"figures/{name}", f"figures_en/{name}"]
        fn = sources(contract.source_script)[name]
        tail.append(f"{contract.source_script}#L{fn.lineno}")
        if contract.report_path:
            tail.append(contract.report_path)
        entries = [zh_chapter, en_chapter, *tail]
        actual = links[key]
        if stage == "zh_rewrite":
            if len(actual) != len(entries) or actual[2:] != tail:
                raise ValueError(f"Stale index links for {name}, expected {entries}")
            if actual[0] != zh_chapter:
                if not v2 or not (ROOT / actual[0]).is_file():
                    raise ValueError(f"Stale index links for {name}, expected {entries}")
                actual_stem = Path(actual[0]).name.removeprefix("ex")
                expected_stem = Path(zh_chapter).name.removeprefix("ex")
                if actual_stem != expected_stem:
                    raise ValueError(f"Stale index links for {name}, expected {entries}")
            continue
        if actual != entries:
            if not v2 or len(actual) != len(entries):
                raise ValueError(f"Stale index links for {name}, expected {entries}")
            # Under v2/v3 architecture, enforce exact figures, script#Llineno, and report path,
            # while allowing chapter<->exercise relocation within the same chapter.
            if actual[2:] != entries[2:]:
                raise ValueError(f"Stale index links for {name}, expected {entries}")
            for idx_pos in (0, 1):
                if actual[idx_pos] != entries[idx_pos]:
                    if not (ROOT / actual[idx_pos]).is_file():
                        raise ValueError(f"Stale index links for {name}, expected {entries}")
                    actual_stem = _normalize_bilingual_basename(actual[idx_pos]).removeprefix("ex")
                    expected_stem = _normalize_bilingual_basename(entries[idx_pos]).removeprefix("ex")
                    if actual_stem != expected_stem:
                        raise ValueError(f"Stale index links for {name}, expected {entries}")
    check_grayscale_index()
    return notes


def check_grayscale_index():
    """Validate every script#Llineno reference in docs/figure-grayscale.md (ZH and EN sections)."""
    if not GRAYSCALE_INDEX.is_file():
        raise ValueError(f"Missing grayscale index: {GRAYSCALE_INDEX}")
    by_filename = {c.filename: c for c in FIGURE_CONTRACTS}
    seen = {"zh": set(), "en": set()}
    section = "zh"
    for line_no, line in enumerate(GRAYSCALE_INDEX.read_text(encoding="utf-8").splitlines(), 1):
        if re.match(r"^##\s+English\s*$", line):
            section = "en"
            continue
        script_refs = re.findall(r"\]\(\.\./(scripts/[^)#]+)#L(\d+)\)", line)
        if not script_refs:
            continue
        fig_match = re.search(r"\]\(\.\./figures(?:_en)?/(fig\w+\.png)\)", line)
        if not fig_match:
            raise ValueError(f"Missing figure link for source ref at {GRAYSCALE_INDEX.name}:{line_no}")
        fname = fig_match.group(1)
        contract = by_filename.get(fname)
        if contract is None:
            raise ValueError(f"Unknown figure {fname} in {GRAYSCALE_INDEX.name}:{line_no}")
        fn = sources(contract.source_script)[fname]
        expected_ref = f"{contract.source_script}#L{fn.lineno}"
        for script_path, ref_lineno in script_refs:
            actual_ref = f"{script_path}#L{ref_lineno}"
            if actual_ref != expected_ref:
                raise ValueError(
                    f"Stale grayscale source line for {fname} at {GRAYSCALE_INDEX.name}:{line_no}, "
                    f"got {actual_ref}, expected {expected_ref}"
                )
        if fname in seen[section]:
            raise ValueError(f"Duplicate grayscale figure {fname} in {section} section")
        seen[section].add(fname)
    if not seen["zh"] or seen["zh"] != seen["en"]:
        raise ValueError(
            f"Bilingual grayscale figure mismatch: zh={sorted(seen['zh'])}, en={sorted(seen['en'])}"
        )


@lru_cache
def sources(path):
    """Match the actual saved filename, even when function and chapter numbers differ."""
    found = {}
    for fn in ast.parse((ROOT / path).read_text(encoding="utf-8")).body:
        if not isinstance(fn, ast.FunctionDef) or not fn.name.startswith("make_fig"):
            continue
        for item in ast.walk(fn):
            if isinstance(item, ast.Constant) and isinstance(item.value, str) and item.value.endswith(".png"):
                if item.value in found:
                    raise ValueError(f"Ambiguous source for {item.value}")
                found[item.value] = fn
    return found


@lru_cache
def _manifest_figure_chapters() -> dict[str, str]:
    """Map figure filename -> canonical chapter/host path registered in scripts/book_manifest.json."""
    manifest_path = ROOT / "scripts/book_manifest.json"
    if not manifest_path.is_file():
        return {}
    data = load_manifest(ROOT)
    mapping: dict[str, str] = {}
    for entry in data.get("figures", []):
        if not isinstance(entry, dict):
            continue
        raw_file = str(entry.get("file") or "").strip()
        chapter = str(entry.get("chapter") or "").strip()
        if raw_file and chapter:
            mapping[Path(raw_file).name] = chapter
    return mapping


def _is_v3_manifest() -> bool:
    manifest_path = ROOT / "scripts/book_manifest.json"
    if not manifest_path.is_file():
        return False
    try:
        return is_v3_or_v4_active(load_manifest(ROOT))
    except Exception:
        return False


def _matches_manifest_chapter(rel_path: str, manifest_chapter: str) -> bool:
    """Return True if a scanned host Markdown path matches the manifest's canonical chapter."""
    norm_manifest = manifest_chapter.replace("\\", "/").lstrip("./")
    norm_rel = rel_path.replace("\\", "/").lstrip("./")
    if norm_rel == norm_manifest:
        return True
    if "/" not in norm_manifest:
        if norm_rel in (f"chapters/{norm_manifest}", f"chapters_en/{norm_manifest}"):
            return True
    return _normalize_bilingual_basename(norm_rel) == _normalize_bilingual_basename(norm_manifest)


def _resolve_manifest_fallback_path(folder: str, manifest_chapter: str) -> str | None:
    """Resolve a manifest figure chapter entry to an existing ZH or EN repo-relative path."""
    norm = manifest_chapter.replace("\\", "/").lstrip("./")
    is_en = folder == "chapters_en"
    if "/" not in norm:
        prefix = "chapters_en" if is_en else "chapters"
        cand = ROOT / prefix / norm
        return f"{prefix}/{norm}" if cand.is_file() else None
    if is_en:
        if norm.startswith("chapters/"):
            rel = "chapters_en/" + norm[len("chapters/"):]
            return rel if (ROOT / rel).is_file() else None
        if norm.startswith("exercises/"):
            rel = "exercises_en/" + norm[len("exercises/"):]
            return rel if (ROOT / rel).is_file() else None
        if norm.endswith(".md") and not norm.endswith("_EN.md"):
            en_rel = norm[:-3] + "_EN.md"
            if (ROOT / en_rel).is_file():
                return en_rel
    return norm if (ROOT / norm).is_file() else None


@lru_cache
def captions(folder):
    occurrences: dict[str, list[dict[str, object]]] = defaultdict(list)
    image = re.compile(r"!\[(.*?)\]\((?:\.\./)+figures(?:_en)?/(fig\w+\.png)\)")
    for path in _host_markdown_files(folder):
        rel = path.relative_to(ROOT).as_posix()
        for lineno, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
            for text, filename in image.findall(line):
                if not text.strip():
                    raise ValueError(f"Missing or ambiguous caption: {folder}/{filename}")
                occurrences[filename].append({"chapter": rel, "line": lineno, "title": text})

    manifest_chapters = _manifest_figure_chapters()
    found: dict[str, dict[str, object]] = {}
    for filename, items in occurrences.items():
        if len(items) == 1:
            found[filename] = items[0]
            continue
        canonical = manifest_chapters.get(filename)
        if canonical:
            primary = [it for it in items if _matches_manifest_chapter(str(it["chapter"]), canonical)]
            if len(primary) == 1:
                found[filename] = primary[0]
                continue
        raise ValueError(f"Missing or ambiguous caption: {folder}/{filename}")

    if folder in ("chapters", "chapters_en") and _is_v3_manifest():
        for filename, canonical in manifest_chapters.items():
            if filename in found:
                continue
            resolved = _resolve_manifest_fallback_path(folder, canonical)
            if resolved is not None:
                found[filename] = {
                    "chapter": resolved,
                    "line": None,
                    "title": None,
                    "manifest_fallback": True,
                }
    return found


def provenance(fn):
    """Record static plotting calls and direct local definitions, including surrounding loops."""
    calls, definitions, loops, axes, series, arrows, fonts = [], defaultdict(list), [], [], [], [], []
    for node in ast.walk(fn):
        if isinstance(node, (ast.Assign, ast.AnnAssign, ast.AugAssign, ast.For)):
            targets = node.targets if isinstance(node, ast.Assign) else [node.target]
            if isinstance(node, ast.For):
                loops.append(node)
            val = node.iter if isinstance(node, ast.For) else node.value
            if val is None:
                continue
            for target in targets:
                for sub in ast.walk(target):
                    if isinstance(sub, ast.Name) and isinstance(sub.ctx, ast.Store):
                        definitions[sub.id].append((node.lineno, ast.unparse(val)))
        if isinstance(node, ast.Call):
            calls.append(node)
    for call in sorted(calls, key=lambda n: n.lineno):
        method = ast.unparse(call.func).rsplit(".", 1)[-1]
        kw = {k.arg: k.value for k in call.keywords if k.arg}
        size = kw.get("fontsize")
        if isinstance(size, ast.Constant) and isinstance(size.value, (int, float)):
            fonts.append(size.value)
        if method in AXES or method == "add_takeaway_suptitle":
            axes.append((call.lineno, ast.unparse(call)))
        if "arrow" in method.lower() or "arrowprops" in kw:
            arrows.append((call.lineno, ast.unparse(call)))
        if method not in SERIES or not isinstance(call.func, ast.Attribute):
            continue
        args = list(call.args) + [kw[k] for k in ("x", "y", "width", "height", "bottom", "left",
                                                  "label", "color", "c", "s", "extent") if k in kw]
        names = sorted({n.id for arg in args for n in ast.walk(arg) if isinstance(n, ast.Name)})
        direct = {key: sorted((line, expr) for line, expr in definitions[key] if line < call.lineno)
                  for key in names if key in definitions}
        series.append({
            "line": call.lineno, "call": ast.unparse(call),
            "loops": [f"{ast.unparse(l.target)} in {ast.unparse(l.iter)}" for l in loops
                      if l.lineno < call.lineno <= l.end_lineno],
            "direct_definitions": direct,
            "style_cues": {k: ast.unparse(kw[k]) for k in sorted(STYLES & kw.keys())},
        })
    return {"series": series, "axes": axes, "arrows": arrows,
            "min_literal_font_pt": min(fonts) if fonts else None}


@lru_cache
def rgb_prefixes():
    # Read only the literal prefix registry, without loading a plotting backend.
    tree = ast.parse((ROOT / "scripts/quant_style.py").read_text(encoding="utf-8"))
    for item in tree.body:
        if isinstance(item, ast.AnnAssign) and ast.unparse(item.target) == "RGB_EXEMPT_QUANT_PREFIXES":
            return tuple(sorted(ast.literal_eval(item.value.args[0])))
    raise ValueError("Missing RGB exemption policy")


def png(path, expected_mode, font):
    with Image.open(path) as im:
        if im.mode != expected_mode or "transparency" in im.info:
            raise ValueError(f"Expected opaque {expected_mode}: {path}")
        dpi = im.info.get("dpi", ())
        if len(dpi) != 2 or any(abs(v - 160) > 0.1 for v in dpi):
            raise ValueError(f"Expected 160 DPI: {path}, got {dpi}")
        result = {"pixels": im.size, "dpi": dpi, "mode": im.mode}
        if font:
            result["estimated_literal_font_px_by_width"] = {
                str(w): round(font * dpi[1] / 72 * min(1, w / im.width), 2) for w in (375, 960)
            }
        im.verify()
    return result


def svg_record(path):
    doc = ElementTree.parse(path).getroot()
    refs = doc.get("aria-labelledby", "").split()
    title, desc = doc.find("{*}title"), doc.find("{*}desc")
    if doc.get("role") != "img" or any(node is None or node.get("id") not in refs or
                                      not (node.text or "").strip() for node in (title, desc)):
        raise ValueError(f"SVG accessible name or description missing: {path}")
    labels = defaultdict(list)
    for text in doc.findall(".//{*}text"):
        labels[text.get("fill", "inherited")].append("".join(text.itertext()).strip())
    if not labels.get("#1F5A92") or not labels.get("#237263"):
        raise ValueError(f"Missing text cues on blue or teal series: {path}")
    return {"filename": path.name, "title": title.text, "desc": desc.text,
            "viewBox": doc.get("viewBox"), "text_by_fill": dict(labels)}


def record(c, note):
    name = c.filename
    fn = sources(c.source_script)[name]
    row = provenance(fn)
    stage = _current_workflow_stage()
    continuous = any(re.match(r".*\.(?:imshow|contourf|pcolormesh)\(", r["call"]) for r in row["series"])
    mode = "RGB" if c.kind == "quant" and (continuous or name.startswith(rgb_prefixes())) else "P"
    row.update(number=c.number, filename=name, kind=c.kind, source=c.source_script,
               function=fn.name, source_lines=[fn.lineno, fn.end_lineno], reading=note)
    zh_cap = captions("chapters")[name]
    row["zh"] = {**zh_cap, **png(ROOT / "figures" / name, mode, row["min_literal_font_pt"])}
    en_caps = captions("chapters_en")
    en_png_meta = png(ROOT / "figures_en" / name, mode, row["min_literal_font_pt"])
    if stage == "zh_rewrite":
        en_cap = en_caps.get(name) or {
            "chapter": None,
            "line": None,
            "title": None,
            "deferred_in_zh_rewrite": True,
        }
        row["en"] = {**en_cap, **en_png_meta}
    else:
        if name not in en_caps:
            raise ValueError(f"Missing English figure caption: {name}")
        row["en"] = {**en_caps[name], **en_png_meta}
        if _normalize_bilingual_basename(row["zh"]["chapter"]) != _normalize_bilingual_basename(row["en"]["chapter"]):
            raise ValueError(f"Bilingual chapter mismatch: {name}")
    if c.report_path:
        report = json.loads((ROOT / c.report_path).read_text(encoding="utf-8"))
        if report["figure"] != name or report["source_script"] != c.source_script or not row["series"]:
            raise ValueError(f"Missing series or report mismatch: {name}")
        row.update(report=c.report_path, seed=report["seed"], metrics=report["metrics"],
                   inputs=sorted(report["generator_inputs"]), has_numeric_oracle=c.number in _REPORT_ORACLES)
    return row


def _format_zh_host_label(rel_path: str) -> str:
    p = Path(rel_path)
    stem = p.stem
    if rel_path.startswith("chapters/"):
        m = re.match(r"^(\d+[a-z]?)_", stem)
        if m:
            raw = m.group(1)
            return raw if raw.startswith("00") else str(int(raw)) if raw.isdigit() else raw.lstrip("0")
    if rel_path.startswith("exercises/"):
        m = re.match(r"^(ex\d+[a-z]?)_", stem)
        if m:
            return m.group(1)
    if rel_path.startswith("docs/extensions/"):
        return f"ext/{stem}"
    if rel_path.startswith("ecosystem/"):
        return f"eco/{stem}"
    return stem


def build_index_sync():
    """Recompute the docs/figure-evidence.md reference index across all valid host dirs."""
    stage = _current_workflow_stage()
    host_dirs = list(valid_figure_host_dirs(load_manifest(ROOT))) if (ROOT / "scripts/book_manifest.json").is_file() else []
    zh_caps = captions("chapters")
    en_caps = captions("chapters_en")
    by_key = {str(c.number): c for c in FIGURE_CONTRACTS}

    original_text = INDEX.read_text(encoding="utf-8")
    original_lines = original_text.splitlines()
    new_lines: list[str] = []
    index_rows: list[dict[str, object]] = []
    drifted: list[str] = []

    row_re = re.compile(
        r"^\| (?P<key>\d+[a-z]?) \| \[(?P<zh_label>[^\]]+)\]\(\.\./(?P<old_zh>[^)]+)\) · \[英\]\(\.\./(?P<old_en>[^)]+)\) \| (?P<imgs>[^|]+) \| (?P<src>[^|]+) \| (?P<note>[^|]+) \|$"
    )
    for line in original_lines:
        m = row_re.match(line)
        if not m or m.group("key") not in by_key:
            new_lines.append(line)
            continue
        key = m.group("key")
        c = by_key[key]
        name = c.filename
        zh_cap = zh_caps.get(name)
        if zh_cap is None:
            raise ValueError(f"Missing Chinese figure caption while syncing index: {name}")
        en_cap = en_caps.get(name)
        zh_path = zh_cap["chapter"]
        if en_cap is not None:
            en_path = en_cap["chapter"]
        elif stage == "zh_rewrite":
            en_path = m.group("old_en")
        else:
            raise ValueError(f"Missing English figure caption while syncing index: {name}")

        zh_label = m.group("zh_label") if zh_path == m.group("old_zh") else f"{_format_zh_host_label(zh_path)} 中"
        fn = sources(c.source_script)[name]
        src_col = f"[函数](../{c.source_script}#L{fn.lineno})"
        if c.report_path:
            src_col += f" · [报告](../{c.report_path})"
        imgs_col = f"[中](../figures/{name}) · [英](../figures_en/{name})"
        rebuilt = f"| {key} | [{zh_label}](../{zh_path}) · [英](../{en_path}) | {imgs_col} | {src_col} | {m.group('note')} |"
        if rebuilt != line:
            drifted.append(key)
        new_lines.append(rebuilt)
        index_rows.append({
            "number": c.number,
            "filename": name,
            "kind": c.kind,
            "zh_host": zh_path,
            "zh_line": zh_cap["line"],
            "en_host": en_cap["chapter"] if en_cap is not None else None,
            "en_line": en_cap["line"] if en_cap is not None else None,
            "source": f"{c.source_script}#L{fn.lineno}",
            "report": c.report_path,
        })

    trailing_nl = "\n" if original_text.endswith("\n") else ""
    synced_text = "\n".join(new_lines) + trailing_nl
    return {
        "workflow_stage": stage,
        "valid_host_dirs": host_dirs,
        "total_figures": len(index_rows),
        "drifted": drifted,
        "synced_text": synced_text,
        "changed": synced_text != original_text,
        "figures": index_rows,
    }


def review_line_styles(row):
    """Surface possible dependence on color. This is a shortlist, not a pass/fail verdict."""
    unmarked = [s for s in row["series"] if ".plot(" in s["call"] and not s["style_cues"]]
    return len(unmarked) > 1 or any(s["loops"] for s in unmarked)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="Validate all bilingual figure pairs, reports, and entry SVGs")
    parser.add_argument("--figure", help="Number, e.g. 0, 80b, 81, 143")
    parser.add_argument("--json", action="store_true", help="Print static series, axis and arrow evidence")
    parser.add_argument("--sync-index", action="store_true",
                        help="Output or verify/sync docs/figure-evidence.md across all valid figure host directories")
    args = parser.parse_args()
    if args.sync_index:
        sync = build_index_sync()
        if args.json:
            payload = {k: v for k, v in sync.items() if k != "synced_text"}
            print(json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False))
            return
        if args.check:
            if sync["changed"]:
                raise ValueError(
                    f"docs/figure-evidence.md index out of sync for figures: {sync['drifted'][:10]} "
                    f"({len(sync['drifted'])} total)"
                )
            print(
                f"OK: docs/figure-evidence.md in sync ({sync['total_figures']} figures, "
                f"stage={sync['workflow_stage']}, host_dirs={sync['valid_host_dirs']})"
            )
            return
        if sync["changed"]:
            INDEX.write_text(sync["synced_text"], encoding="utf-8")
            print(
                f"Synced docs/figure-evidence.md ({len(sync['drifted'])} updated / "
                f"{sync['total_figures']} total, stage={sync['workflow_stage']})"
            )
        else:
            print(
                f"OK: docs/figure-evidence.md already in sync ({sync['total_figures']} figures, "
                f"stage={sync['workflow_stage']})"
            )
        return
    notes = read_notes()
    charts = [c for c in FIGURE_CONTRACTS if args.figure is None or str(c.number) == args.figure]
    if not charts:
        parser.error(f"Unknown figure {args.figure!r}")
    rows = [record(c, notes[str(c.number)]) for c in charts]
    svgs = [] if args.figure else [svg_record(ROOT / f"assets/readme/{name}{suffix}.svg")
                                   for name in SVG_NAMES for suffix in ("", "-en")]
    if args.json or args.figure:
        print(json.dumps({"figures": rows, "svg": svgs}, ensure_ascii=False, indent=2, allow_nan=False))
        return
    print(f"{len(rows)} bilingual pairs, {sum('report' in row for row in rows)} reports, {len(svgs)} SVGs")
    print("Per-language PNG modes:", dict(Counter(row["zh"]["mode"] for row in rows)))
    print("Static plotting calls:", sum(len(r["series"]) for r in rows if r["kind"] == "quant"))
    print("Review multi-line charts with no literal style cue:", [
        r["number"] for r in rows if r["kind"] == "quant" and review_line_styles(r)
    ])


if __name__ == "__main__":
    main()
