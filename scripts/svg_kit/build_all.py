#!/usr/bin/env python3
"""Unified renderer and read-only byte-parity verifier for all instructional & architecture SVGs.

Dual-track SVG pipeline:
1. Legacy Chinese renderers (``RENDERER_MODULES``, translated to English by ``scripts/make_svgs_en.py``):
   - render_mvp_svgs.py      (8 SVGs)
   - render_pedagogy_svgs.py (8 SVGs)
   - render_wave2_svgs.py    (8 SVGs)
   - render_wave3_svgs.py    (6 SVGs)
   - render_wave4_svgs.py    (9 SVGs)
   - render_wave5_svgs.py    (6 SVGs)
2. Native bilingual renderers (``NATIVE_BILINGUAL_MODULES``), each exposing
   ``SPECS: list[tuple[str, Callable[[str], tuple[str, SvgCanvas]]]]`` where the builder
   accepts ``lang`` (``"zh"`` or ``"en"``) and renders directly into ``figures/svg/`` and
   ``figures_en/svg/`` without post-hoc dictionary translation:
   - render_arch_m1_frontends_codecs_asr.py
   - render_arch_m2_omni_understanding_media.py
   - render_arch_m3_duplex_agent_training.py
   - render_arch_m4_serving_frontiers_hb.py

Usage (from repository root):
    .venv/bin/python scripts/svg_kit/build_all.py                         # Render all instructional & architecture SVGs
    .venv/bin/python scripts/svg_kit/build_all.py --lang zh               # Render Chinese SVGs into figures/svg/
    .venv/bin/python scripts/svg_kit/build_all.py --lang en               # Render native bilingual English SVGs into figures_en/svg/
    .venv/bin/python scripts/svg_kit/build_all.py --check                 # Read-only in-memory byte-parity check
    .venv/bin/python scripts/svg_kit/build_all.py --check --chrome-audit  # Byte-parity check + headless Chrome getBBox() audit
"""
from __future__ import annotations

import argparse
from collections.abc import Iterator
import importlib
from pathlib import Path
import re
import sys
from typing import Callable
from xml.etree import ElementTree as ET

ROOT = Path(__file__).resolve().parent.parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.svg_kit import (
    render_mvp_svgs,
    render_pedagogy_svgs,
    render_wave2_svgs,
    render_wave3_svgs,
    render_wave4_svgs,
    render_wave5_svgs,
)
from scripts.svg_kit.chrome_audit import run_chrome_audit
from scripts.svg_kit.layouts import SvgCanvas, validate_svg_xml

OUT_DIR = ROOT / "figures" / "svg"
EN_OUT_DIR = ROOT / "figures_en" / "svg"

BANNED_TERMS: tuple[str, ...] = (
    "踩坑",
    "喂给",
    "硬核",
    "兜底",
    "鲁棒",
    "词元",
    "批大小",
    "倒置缩放",
)

# Forbidden glyphs in English SVGs: CJK ideographs/punctuation, fullwidth forms,
# curly quotes, and circled digits (U+2460..U+2473).
EN_FORBIDDEN_RE = re.compile(
    r"[\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff\u3000-\u303f\uff00-\uffef\u201c\u201d\u2018\u2019\u2460-\u2473]"
)

RENDERER_MODULES: tuple[tuple[str, list[tuple[str, Callable[[], tuple[str, SvgCanvas]]]]], ...] = (
    ("render_mvp_svgs", render_mvp_svgs.MVP_SPECS),
    ("render_pedagogy_svgs", render_pedagogy_svgs.PEDAGOGY_SPECS),
    ("render_wave2_svgs", render_wave2_svgs.WAVE2_SPECS),
    ("render_wave3_svgs", render_wave3_svgs.WAVE3_SPECS),
    ("render_wave4_svgs", render_wave4_svgs.WAVE4_SPECS),
    ("render_wave5_svgs", render_wave5_svgs.WAVE5_SPECS),
)

# Reserved registry for native bilingual architecture diagram modules:
# each entry is (module_name, specs_attr_name), e.g.:
#   ("render_arch_m1_frontends_codecs_asr", "SPECS"),
#   ("render_arch_m2_omni_understanding_media", "SPECS"),
#   ("render_arch_m3_duplex_agent_training", "SPECS"),
#   ("render_arch_m4_serving_frontiers_hb", "SPECS"),
# where the module attribute exposes:
#   SPECS: list[tuple[str, Callable[[str], tuple[str, SvgCanvas]]]]
NATIVE_BILINGUAL_MODULES: list[tuple[str, str]] = [
    ("render_arch_01_frontends_codecs", "SPECS"),
    ("render_arch_02_tts_omni", "SPECS"),
    ("render_arch_03_duplex_flagship", "SPECS"),
    ("render_arch_04_reasoning_agent_train", "SPECS"),
    ("render_arch_05_serving_frontiers", "SPECS"),
    ("render_arch_06_hb01_hb02_part1", "SPECS"),
    ("render_arch_07_hb02_hb04_part1", "SPECS"),
    ("render_arch_08_hb04_hb07_ch18", "SPECS"),
    ("render_v3_vol1", "SPECS"),
    ("render_v3_vol2", "SPECS"),
    ("render_v3_vol3", "SPECS"),
    ("render_v3_vol4", "SPECS"),
    ("render_v3_vol5", "SPECS"),
    ("render_v3_vol6", "SPECS"),
    ("render_v3_vol8", "SPECS"),
]


def _load_native_module_specs(
    module_name: str,
    specs_attr: str,
) -> list[tuple[str, Callable[[str], tuple[str, SvgCanvas]]]]:
    full_name = module_name if "." in module_name else f"scripts.svg_kit.{module_name}"
    mod = importlib.import_module(full_name)
    specs = getattr(mod, specs_attr)
    return list(specs)


def _iter_native_bilingual_specs() -> Iterator[tuple[str, str, Callable[[str], tuple[str, SvgCanvas]]]]:
    for module_name, specs_attr in NATIVE_BILINGUAL_MODULES:
        for filename, builder in _load_native_module_specs(module_name, specs_attr):
            yield module_name, filename, builder


def get_native_bilingual_svgs() -> frozenset[str]:
    """Return the set of SVG filenames produced natively in both ZH and EN."""
    return frozenset(filename for _, filename, _ in _iter_native_bilingual_specs())


NATIVE_BILINGUAL_SVGS: frozenset[str] = get_native_bilingual_svgs()


def _validate_rendered_svg(
    filename: str,
    svg_text: str,
    canvas: SvgCanvas,
    *,
    lang: str = "zh",
) -> list[str]:
    failures: list[str] = []
    try:
        root = validate_svg_xml(svg_text)
    except ET.ParseError as exc:
        return [f"{filename}: XML ParseError: {exc}"]

    role = root.attrib.get("role")
    has_title = root.find("{http://www.w3.org/2000/svg}title") is not None
    if role != "img" or not has_title:
        failures.append(f"{filename}: missing role='img' or <title>")
    if "http://" in svg_text.replace("http://www.w3.org/2000/svg", "") or "https://" in svg_text:
        failures.append(f"{filename}: unexpected external URL detected")
    if "_{" in svg_text:
        failures.append(f"{filename}: raw LaTeX subscript '_{{' detected")

    if lang == "zh":
        for term in BANNED_TERMS:
            if re.search(re.escape(term), svg_text):
                failures.append(f"{filename}: banned colloquial term {term!r} detected")
    elif lang == "en":
        m = EN_FORBIDDEN_RE.search(svg_text)
        if m:
            start = max(0, m.start() - 25)
            end = min(len(svg_text), m.end() + 25)
            snippet = svg_text[start:end].replace("\n", " ")
            failures.append(
                f"{filename}: forbidden CJK/fullwidth/quote/circled-digit char U+{ord(m.group(0)):04X} near {snippet!r}"
            )

    for issue in canvas.validate_bounds(tol=3.0):
        failures.append(f"{filename}: {issue}")
    return failures


def _rel_display(path: Path) -> str:
    try:
        return path.relative_to(ROOT).as_posix()
    except ValueError:
        return str(path)


def verify_native_en(out_dir: Path = EN_OUT_DIR) -> tuple[int, list[str]]:
    """Verify all native bilingual English SVGs against ``builder("en")``.

    Checks byte parity on disk, XML well-formedness, bounds, 0 CJK, 0 fullwidth/
    curly-quote/circled-digit glyphs, and 0 raw ``_{`` subscripts.
    Returns ``(checked_count, errors)``.
    """
    seen_names: set[str] = set()
    errors: list[str] = []
    checked_count = 0

    for module_name, filename, builder in _iter_native_bilingual_specs():
        if filename in seen_names:
            errors.append(f"{filename}: duplicate native bilingual SVG spec registered in {module_name}")
            continue
        seen_names.add(filename)

        svg_text, canvas = builder("en")
        checked_count += 1
        errors.extend(_validate_rendered_svg(filename, svg_text, canvas, lang="en"))

        out_path = out_dir / filename
        expected_bytes = svg_text.encode("utf-8")
        if not out_path.is_file():
            errors.append(f"{filename}: missing native EN SVG on disk at {_rel_display(out_path)}")
        else:
            actual_bytes = out_path.read_bytes()
            if actual_bytes != expected_bytes:
                errors.append(
                    f"{filename}: native EN byte mismatch "
                    f"(disk={len(actual_bytes)} B, rendered={len(expected_bytes)} B)"
                )

    return checked_count, errors


def run(
    *,
    check: bool = False,
    out_dir: Path = OUT_DIR,
    en_out_dir: Path = EN_OUT_DIR,
    lang: str = "both",
    chrome_audit: bool = False,
) -> int:
    if lang not in ("zh", "en", "both"):
        print(f"[SVG-BUILD] Unsupported --lang value: {lang!r}", file=sys.stderr)
        return 2

    failures: list[str] = []
    mismatches: list[str] = []
    zh_legacy_count = 0
    zh_native_count = 0
    en_native_count = 0

    if lang in ("zh", "both"):
        seen_zh_names: set[str] = set()
        if not check:
            out_dir.mkdir(parents=True, exist_ok=True)

        for module_name, specs in RENDERER_MODULES:
            for filename, builder in specs:
                if filename in seen_zh_names:
                    failures.append(f"{filename}: duplicate SVG spec registered in {module_name}")
                    continue
                seen_zh_names.add(filename)

                svg_text, canvas = builder()
                zh_legacy_count += 1
                failures.extend(_validate_rendered_svg(filename, svg_text, canvas, lang="zh"))

                out_path = out_dir / filename
                expected_bytes = svg_text.encode("utf-8")
                if check:
                    if not out_path.is_file():
                        mismatches.append(f"{filename}: missing on disk at {_rel_display(out_path)}")
                    else:
                        actual_bytes = out_path.read_bytes()
                        if actual_bytes != expected_bytes:
                            mismatches.append(
                                f"{filename}: byte mismatch (disk={len(actual_bytes)} B, rendered={len(expected_bytes)} B)"
                            )
                else:
                    out_path.write_bytes(expected_bytes)

        for module_name, filename, builder in _iter_native_bilingual_specs():
            if filename in seen_zh_names:
                failures.append(f"{filename}: duplicate SVG spec registered in {module_name}")
                continue
            seen_zh_names.add(filename)

            svg_text, canvas = builder("zh")
            zh_native_count += 1
            failures.extend(_validate_rendered_svg(filename, svg_text, canvas, lang="zh"))

            out_path = out_dir / filename
            expected_bytes = svg_text.encode("utf-8")
            if check:
                if not out_path.is_file():
                    mismatches.append(f"{filename}: missing on disk at {_rel_display(out_path)}")
                else:
                    actual_bytes = out_path.read_bytes()
                    if actual_bytes != expected_bytes:
                        mismatches.append(
                            f"{filename}: byte mismatch (disk={len(actual_bytes)} B, rendered={len(expected_bytes)} B)"
                        )
            else:
                out_path.write_bytes(expected_bytes)

        if check and out_dir.is_dir():
            disk_names = {p.name for p in out_dir.glob("*.svg")}
            extra = sorted(disk_names - seen_zh_names)
            if extra:
                mismatches.append(f"Unexpected extra SVG files in {_rel_display(out_dir)}: {extra}")

    if lang in ("en", "both"):
        if check:
            en_native_count, en_errors = verify_native_en(out_dir=en_out_dir)
            for err in en_errors:
                if "byte mismatch" in err or "missing native EN SVG" in err:
                    mismatches.append(err)
                else:
                    failures.append(err)
        else:
            seen_en_names: set[str] = set()
            native_specs = list(_iter_native_bilingual_specs())
            if native_specs:
                en_out_dir.mkdir(parents=True, exist_ok=True)
            for module_name, filename, builder in native_specs:
                if filename in seen_en_names:
                    failures.append(f"{filename}: duplicate native EN SVG spec registered in {module_name}")
                    continue
                seen_en_names.add(filename)

                svg_text, canvas = builder("en")
                en_native_count += 1
                failures.extend(_validate_rendered_svg(filename, svg_text, canvas, lang="en"))
                (en_out_dir / filename).write_bytes(svg_text.encode("utf-8"))

    if failures or mismatches:
        for msg in failures:
            print(f"[SVG-FAIL] {msg}", file=sys.stderr)
        for msg in mismatches:
            print(f"[SVG-DIFF] {msg}", file=sys.stderr)
        print(
            f"[SVG-BUILD] FAILED ({len(failures)} validation error(s), {len(mismatches)} parity mismatch(es)).",
            file=sys.stderr,
        )
        return 1

    zh_total = zh_legacy_count + zh_native_count
    if check:
        if lang == "zh":
            print(
                f"[SVG-BUILD] CHECK PASS: {zh_total}/{zh_total} Chinese SVGs "
                f"({zh_legacy_count} legacy + {zh_native_count} native-bilingual) "
                f"byte-identical to upstream builders, valid XML, 0 bounds/hygiene issues."
            )
        elif lang == "en":
            print(
                f"[SVG-BUILD] CHECK PASS: {en_native_count}/{en_native_count} native-bilingual English SVGs "
                f"byte-identical to upstream builders, valid XML, 0 CJK/bounds/hygiene issues."
            )
        else:
            print(
                f"[SVG-BUILD] CHECK PASS: {zh_total}/{zh_total} Chinese SVGs "
                f"({zh_legacy_count} legacy + {zh_native_count} native-bilingual) "
                f"and {en_native_count}/{en_native_count} native-bilingual English SVGs "
                f"byte-identical to upstream builders, valid XML, 0 bounds/hygiene issues."
            )
    else:
        if lang == "zh":
            print(
                f"[SVG-BUILD] Rendered {zh_total}/{zh_total} Chinese SVGs "
                f"({zh_legacy_count} legacy + {zh_native_count} native-bilingual) "
                f"into {_rel_display(out_dir)} with 0 validation errors."
            )
        elif lang == "en":
            print(
                f"[SVG-BUILD] Rendered {en_native_count}/{en_native_count} native-bilingual English SVGs "
                f"into {_rel_display(en_out_dir)} with 0 validation errors."
            )
        else:
            print(
                f"[SVG-BUILD] Rendered {zh_total}/{zh_total} Chinese SVGs "
                f"({zh_legacy_count} legacy + {zh_native_count} native-bilingual) into {_rel_display(out_dir)} "
                f"and {en_native_count}/{en_native_count} native-bilingual English SVGs into {_rel_display(en_out_dir)} "
                f"with 0 validation errors."
            )

    if chrome_audit:
        audit_rc = 0
        if lang in ("zh", "both") and out_dir.is_dir() and any(out_dir.glob("*.svg")):
            rc_zh = run_chrome_audit(
                out_dir,
                check_circled_digits=False,
                html_lang="zh-CN",
                label=f"zh:{_rel_display(out_dir)}",
            )
            if rc_zh != 0:
                audit_rc = rc_zh
        if lang in ("en", "both") and en_out_dir.is_dir() and any(en_out_dir.glob("*.svg")):
            rc_en = run_chrome_audit(
                en_out_dir,
                check_circled_digits=True,
                html_lang="en",
                label=f"en:{_rel_display(en_out_dir)}",
            )
            if rc_en != 0:
                audit_rc = rc_en
        return audit_rc

    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--check",
        action="store_true",
        help="Read-only mode: render all instructional & architecture SVGs in memory and verify byte parity on disk.",
    )
    parser.add_argument(
        "--lang",
        choices=("zh", "en", "both"),
        default="both",
        help="Language track to build/verify: 'zh' (all ZH), 'en' (native bilingual EN), or 'both' (default).",
    )
    parser.add_argument(
        "--chrome-audit",
        action="store_true",
        help="Run headless Chrome getBBox() geometric & font-floor audit on rendered ZH and/or EN SVG directories.",
    )
    args = parser.parse_args(argv)
    return run(check=args.check, lang=args.lang, chrome_audit=args.chrome_audit)


if __name__ == "__main__":
    raise SystemExit(main())
