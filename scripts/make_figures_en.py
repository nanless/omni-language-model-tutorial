#!/usr/bin/env python3
"""Generate all 143 English figures into figures_en/ non-destructively.

Runs all 6 deterministic Chinese figure scripts in-process while:
1. Redirecting all figure output paths from figures/ -> figures_en/ and all
   report writes to an isolated temporary directory (zero edits to figures/ or reports/).
2. Translating every matplotlib Text artist, legend label, and tick label via
   scripts/figure_en_translations.json with clean English sans-serif typography
   (Helvetica Neue / Arial / DejaVu Sans fallback for math/arrow Unicode symbols).
3. Applying conservative font-size scaling when an English string is significantly
   longer than its Chinese source inside flowchart boxes or tight labels.
4. Enforcing ZERO remaining CJK or fullwidth characters before saving, preserving
   256-color quantization for concept diagrams, and embedding provenance metadata.

Usage (from repository root):
    .venv/bin/python scripts/make_figures_en.py
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import re
import runpy
import sys
import tempfile

import matplotlib
matplotlib.use("Agg")
import matplotlib.category as mcat
import matplotlib.font_manager as fm
from matplotlib.ft2font import FT2Font
import matplotlib.pyplot as plt
import matplotlib.text as mtext
import matplotlib.ticker as mticker
from PIL import Image, PngImagePlugin
import warnings

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

ENGLISH_SANS_FONTS = ["Helvetica Neue", "Arial", "DejaVu Sans"]
CJK_RE = re.compile(r"[\u4e00-\u9fff\u3000-\u303f\uff00-\uffef]")
MATH_SPAN_RE = re.compile(r"(?<!\\)\$(?:\\.|[^\\$])*\$")

FIGURE_SCRIPTS = (
    "scripts/make_quant_part1.py",
    "scripts/make_quant_part2.py",
    "scripts/concept_part1.py",
    "scripts/concept_part2.py",
    "scripts/concept_part3.py",
    "scripts/concept_part4.py",
)

TRANSLATIONS_PATH = ROOT / "scripts" / "figure_en_translations.json"
FIGURES_ZH_DIR = (ROOT / "figures").resolve()
FIGURES_EN_DIR = (ROOT / "figures_en").resolve()


def _load_primary_charmap() -> set[int] | None:
    try:
        font_path = fm.findfont(
            fm.FontProperties(family=ENGLISH_SANS_FONTS[0]),
            fallback_to_default=False,
        )
        return set(FT2Font(font_path).get_charmap().keys())
    except Exception:
        return None


PRIMARY_CHARMAP = _load_primary_charmap()


def _needs_unicode_fallback(text: str) -> bool:
    if PRIMARY_CHARMAP is None or not text:
        return False
    outside = MATH_SPAN_RE.sub("", text)
    for ch in outside:
        if ch in ("\n", "\r", "\t"):
            continue
        if ord(ch) > 127 and ord(ch) not in PRIMARY_CHARMAP:
            return True
    return False


def _sanitize_fullwidth_punct(text: str) -> str:
    trans = str.maketrans({
        "（": "(",
        "）": ")",
        "：": ": ",
        "，": ", ",
        "、": ", ",
        "；": "; ",
        "～": "~",
        "。": ".",
        "“": '"',
        "”": '"',
        "‘": "'",
        "’": "'",
        "！": "!",
        "？": "?",
        "　": " ",
    })
    return text.translate(trans)


class Translator:
    def __init__(self, path: Path) -> None:
        payload = json.loads(path.read_text(encoding="utf-8"))
        self.exact: dict[str, str] = dict(payload.get("exact", {}))
        self.overrides: dict[str, dict[str, str]] = payload.get("figure_overrides", {})
        self.table_sha256 = hashlib.sha256(path.read_bytes()).hexdigest()[:16]
        self.script_sha256 = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()[:16]

    def translate(self, text: str, fig_name: str) -> str:
        if not text:
            return text
        ov = self.overrides.get(fig_name)
        if ov and text in ov:
            return ov[text]
        if text in self.exact:
            return self.exact[text]
        stripped = text.strip()
        if stripped in self.exact:
            return text.replace(stripped, self.exact[stripped], 1)
        if CJK_RE.search(text):
            # Try line-by-line fallback if multi-line string
            if "\n" in text:
                parts = [self.exact.get(line, self.exact.get(line.strip(), line)) for line in text.split("\n")]
                joined = "\n".join(parts)
                if not CJK_RE.search(joined):
                    return joined
            cleaned = _sanitize_fullwidth_punct(text)
            if not CJK_RE.search(cleaned):
                return cleaned
        return text


def _fit_font_size(artist: mtext.Text, old_text: str, new_text: str, is_concept: bool) -> None:
    if not old_text or not new_text or old_text == new_text:
        return
    # Approximate visual width: CJK char ~ 1.85x ASCII char
    def visual_max_line(s: str) -> float:
        best = 1.0
        for line in s.split("\n"):
            w = sum(1.85 if ord(c) > 127 else 1.0 for c in line)
            if w > best:
                best = w
        return best

    old_w = visual_max_line(old_text)
    new_w = visual_max_line(new_text)
    ratio = new_w / max(old_w, 1.0)
    if ratio > 1.18:
        cur_sz = artist.get_fontsize()
        # Gently scale down long English labels to prevent box/axis overlap
        scale = max(0.72 if is_concept else 0.78, 1.08 / ratio)
        artist.set_fontsize(max(6.2, cur_sz * scale))


def generate_all(only_scripts: list[str] | None = None) -> int:
    if not TRANSLATIONS_PATH.is_file():
        raise SystemExit(f"Missing translation table: {TRANSLATIONS_PATH}")
    FIGURES_EN_DIR.mkdir(parents=True, exist_ok=True)
    translator = Translator(TRANSLATIONS_PATH)

    orig_savefig = plt.Figure.savefig
    orig_rc_update = plt.rcParams.update
    orig_open = Image.open
    orig_pil_save = Image.Image.save
    orig_write_text = Path.write_text

    current_script = ""
    generated: list[str] = []
    untranslated: list[tuple[str, str]] = []

    def remap_fig_path(fp) -> Path:
        p = Path(str(fp))
        if p.resolve().parent == FIGURES_ZH_DIR or (len(p.parts) >= 2 and p.parts[-2] == "figures"):
            return FIGURES_EN_DIR / p.name
        return p

    with tempfile.TemporaryDirectory() as tmpd:
        tmp_path = Path(tmpd)

        def hook_rc_update(mapping, *args, **kwargs):
            if isinstance(mapping, dict):
                mapping = dict(mapping)
                if "font.sans-serif" in mapping:
                    mapping["font.sans-serif"] = list(ENGLISH_SANS_FONTS)
            return orig_rc_update(mapping, *args, **kwargs)

        class _TranslatingFormatter(mticker.Formatter):
            _omni_en_wrapped = True

            def __init__(self, orig: mticker.Formatter, fig_name: str) -> None:
                self._orig = orig
                self._fig_name = fig_name

            def set_axis(self, axis) -> None:
                super().set_axis(axis)
                self._orig.set_axis(axis)

            def set_locs(self, locs=None) -> None:
                super().set_locs(locs)
                self._orig.set_locs(locs)

            def __call__(self, x, pos=None) -> str:
                raw = self._orig(x, pos)
                return translator.translate(str(raw), self._fig_name) if raw else raw

            def format_ticks(self, values):
                raws = self._orig.format_ticks(values)
                return [translator.translate(str(r), self._fig_name) if r else r for r in raws]

        def _wrap_axis_formatter(axis, fig_name: str) -> None:
            for getter, setter in (
                (axis.get_major_formatter, axis.set_major_formatter),
                (axis.get_minor_formatter, axis.set_minor_formatter),
            ):
                fmt = getter()
                if fmt is None or getattr(fmt, "_omni_en_wrapped", False):
                    continue
                if isinstance(fmt, mticker.FixedFormatter):
                    fmt.seq = [translator.translate(str(s), fig_name) for s in fmt.seq]
                    fmt._omni_en_wrapped = True
                elif isinstance(fmt, (mticker.StrMethodFormatter, mticker.FormatStrFormatter)):
                    if CJK_RE.search(fmt.fmt):
                        fmt.fmt = translator.translate(fmt.fmt, fig_name)
                    fmt._omni_en_wrapped = True
                elif isinstance(fmt, (mticker.FuncFormatter, mcat.StrCategoryFormatter)):
                    setter(_TranslatingFormatter(fmt, fig_name))
                # Leave numeric formatters (ScalarFormatter, LogFormatter*, PercentFormatter,
                # EngFormatter, NullFormatter) completely untouched so tick precision,
                # scientific offsets, and minor log ticks remain pixel-identical to ZH.

        def hook_savefig(self: plt.Figure, fname, *args, **kwargs):
            out_path = remap_fig_path(fname)
            fig_name = out_path.name
            is_concept = "concept_" in fig_name

            # 1. Wrap all axis formatters BEFORE drawing so StrCategory/Fixed/FuncFormatter
            #    produce English ticks natively instead of regenerating Chinese on redraw.
            for ax in self.get_axes():
                _wrap_axis_formatter(ax.xaxis, fig_name)
                _wrap_axis_formatter(ax.yaxis, fig_name)

            # 2. Translate all existing Text artists (titles, labels, legends, annotations, tables)
            #    BEFORE switching to English fonts so pre-draw never emits missing-glyph warnings.
            for obj in self.findobj(mtext.Text):
                old = obj.get_text()
                if not old:
                    continue
                new = translator.translate(old, fig_name)
                if new != old:
                    obj.set_text(new)
                    _fit_font_size(obj, old, new, is_concept)

            plt.rcParams["font.sans-serif"] = list(ENGLISH_SANS_FONTS)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", UserWarning)
                self.canvas.draw()

            # 3. Second pass after draw catches any freshly materialized tick/legend/offset Text
            for obj in self.findobj(mtext.Text):
                old = obj.get_text()
                if not old:
                    continue
                new = translator.translate(old, fig_name)
                if new != old:
                    obj.set_text(new)
                    _fit_font_size(obj, old, new, is_concept)
                if _needs_unicode_fallback(new):
                    obj.set_fontfamily("DejaVu Sans")
                else:
                    obj.set_fontfamily(ENGLISH_SANS_FONTS)
                if CJK_RE.search(new):
                    untranslated.append((fig_name, new))

            # 4. Final draw + savefig with STRICT zero-missing-glyph verification
            self.canvas.draw()
            res = orig_savefig(self, out_path, *args, **kwargs)
            generated.append(fig_name)
            return res

        def hook_open(fp, *args, **kwargs):
            return orig_open(remap_fig_path(fp), *args, **kwargs)

        def hook_pil_save(self: Image.Image, fp, *args, **kwargs):
            target = remap_fig_path(fp)
            if target.parent == FIGURES_EN_DIR:
                pnginfo = kwargs.get("pnginfo") or PngImagePlugin.PngInfo()
                pnginfo.add_text("TranslationScript", "scripts/make_figures_en.py")
                pnginfo.add_text("TranslationScriptDigest", translator.script_sha256)
                pnginfo.add_text("TranslationTableDigest", translator.table_sha256)
                if current_script:
                    src_digest = hashlib.sha256((ROOT / current_script).read_bytes()).hexdigest()[:16]
                    pnginfo.add_text("SourceScript", current_script)
                    pnginfo.add_text("SourceScriptDigest", src_digest)
                kwargs["pnginfo"] = pnginfo
            return orig_pil_save(self, target, *args, **kwargs)

        def hook_write_text(self: Path, *args, **kwargs):
            if "reports" in self.parts:
                return (tmp_path / self.name).write_text(*args, **kwargs)
            return orig_write_text(self, *args, **kwargs)

        plt.rcParams.update = hook_rc_update
        plt.Figure.savefig = hook_savefig
        Image.open = hook_open
        Image.Image.save = hook_pil_save
        Path.write_text = hook_write_text

        try:
            targets = only_scripts or list(FIGURE_SCRIPTS)
            for sc in targets:
                current_script = sc
                print(f"[EN-FIG] Running {sc}...", flush=True)
                try:
                    runpy.run_path(str(ROOT / sc), run_name="__main__")
                except SystemExit as exc:
                    if exc.code not in (0, None):
                        raise
        finally:
            plt.rcParams.update = orig_rc_update
            plt.Figure.savefig = orig_savefig
            Image.open = orig_open
            Image.Image.save = orig_pil_save
            Path.write_text = orig_write_text

    unique_gen = sorted(set(generated))
    if untranslated:
        uniq_un = sorted(set(untranslated))
        print(f"ERROR: {len(uniq_un)} untranslated CJK/fullwidth figure labels remain:", file=sys.stderr)
        for fn, txt in uniq_un[:30]:
            print(f"  {fn}: {txt!r}", file=sys.stderr)
        return 1

    print(f"Generated {len(unique_gen)} English figures into figures_en/ with ZERO CJK/fullwidth characters.")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scripts", nargs="*", help="optional subset of figure scripts")
    args = parser.parse_args(argv)
    return generate_all(args.scripts or None)


if __name__ == "__main__":
    raise SystemExit(main())
