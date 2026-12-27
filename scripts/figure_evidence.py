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
        return bool(json.loads(manifest_path.read_text(encoding="utf-8")).get("v2_architecture"))
    except Exception:
        return False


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
    for contract in FIGURE_CONTRACTS:
        name, key = contract.filename, str(contract.number)
        entries = [captions(folder)[name]["chapter"] for folder in ("chapters", "chapters_en")]
        entries.extend((f"figures/{name}", f"figures_en/{name}"))
        fn = sources(contract.source_script)[name]
        entries.append(f"{contract.source_script}#L{fn.lineno}")
        if contract.report_path:
            entries.append(contract.report_path)
        actual = links[key]
        if actual != entries:
            if not v2 or len(actual) != len(entries):
                raise ValueError(f"Stale index links for {name}, expected {entries}")
            # Under v2_architecture, enforce exact figures, script#Llineno, and report path,
            # while allowing chapter<->exercise relocation within the same chapter.
            if actual[2:] != entries[2:]:
                raise ValueError(f"Stale index links for {name}, expected {entries}")
            for idx_pos in (0, 1):
                if actual[idx_pos] != entries[idx_pos]:
                    if not (ROOT / actual[idx_pos]).is_file():
                        raise ValueError(f"Stale index links for {name}, expected {entries}")
                    actual_stem = Path(actual[idx_pos]).name.removeprefix("ex")
                    expected_stem = Path(entries[idx_pos]).name.removeprefix("ex")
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
def captions(folder):
    found = {}
    image = re.compile(r"!\[(.*?)\]\(\.\./figures(?:_en)?/(fig\w+\.png)\)")
    scan_folders = [folder]
    if _is_v2_manifest():
        extra = {"chapters": "exercises", "chapters_en": "exercises_en"}.get(folder)
        if extra and (ROOT / extra).is_dir():
            scan_folders.append(extra)
    for cur_folder in scan_folders:
        for path in sorted((ROOT / cur_folder).glob("*.md")):
            for lineno, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
                for text, filename in image.findall(line):
                    if filename in found or not text.strip():
                        raise ValueError(f"Missing or ambiguous caption: {folder}/{filename}")
                    found[filename] = {"chapter": path.relative_to(ROOT).as_posix(), "line": lineno, "title": text}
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
    continuous = any(re.match(r".*\.(?:imshow|contourf|pcolormesh)\(", r["call"]) for r in row["series"])
    mode = "RGB" if c.kind == "quant" and (continuous or name.startswith(rgb_prefixes())) else "P"
    row.update(number=c.number, filename=name, kind=c.kind, source=c.source_script,
               function=fn.name, source_lines=[fn.lineno, fn.end_lineno], reading=note)
    for lang, folder in (("zh", "chapters"), ("en", "chapters_en")):
        cap = captions(folder)[name]
        image = ROOT / ("figures" if lang == "zh" else "figures_en") / name
        row[lang] = {**cap, **png(image, mode, row["min_literal_font_pt"])}
    if row["zh"]["chapter"].split("/")[-1] != row["en"]["chapter"].split("/")[-1]:
        raise ValueError(f"Bilingual chapter mismatch: {name}")
    if c.report_path:
        report = json.loads((ROOT / c.report_path).read_text(encoding="utf-8"))
        if report["figure"] != name or report["source_script"] != c.source_script or not row["series"]:
            raise ValueError(f"Missing series or report mismatch: {name}")
        row.update(report=c.report_path, seed=report["seed"], metrics=report["metrics"],
                   inputs=sorted(report["generator_inputs"]), has_numeric_oracle=c.number in _REPORT_ORACLES)
    return row


def review_line_styles(row):
    """Surface possible dependence on color. This is a shortlist, not a pass/fail verdict."""
    unmarked = [s for s in row["series"] if ".plot(" in s["call"] and not s["style_cues"]]
    return len(unmarked) > 1 or any(s["loops"] for s in unmarked)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="Validate all bilingual figure pairs, reports, and entry SVGs")
    parser.add_argument("--figure", help="Number, e.g. 0, 80b, 81, 143")
    parser.add_argument("--json", action="store_true", help="Print static series, axis and arrow evidence")
    args = parser.parse_args()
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
