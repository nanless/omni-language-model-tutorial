---
name: omni-figure-pipeline
description: >-
  Guides authoring, modifying, translating, laying out, and verifying the
  repository's 169 bilingual figures, 99 quantitative JSON reports, and 6
  README SVGs. Activate when creating, editing, deleting, or debugging figures,
  PNG provenance digests, English figure translations, or figure layout audits.
---

# Omni Figure Pipeline Runbook

Ground truth: **169 + 169** bilingual PNGs (**99** quant: 44 Part 1 + 55 Part 2; **70** concept; **12** 24-bit RGB heatmaps `fig02/16/32/34/35/37/40/42/51/71/84/161`), **99** JSON reports (**729** numeric schema paths, **54** domain oracles, **2,927** SHA-256 digests), **3,468** exact EN translation keys + **14** figure-specific overrides across **2** figures (`fig133`: 12, `fig153`: 2), and **6** README SVGs (`<text>` floor `>= 9.6 px`, `<tspan>` subscripts `>= 8.4 px`).

## 1. Styling & Raster Format Contract

- Always save figures via `scripts/quant_style.py:save_figure_png(..., dpi=160, palette_quantize="auto")`.
  - Preserves PNG `pHYs` at 160 DPI, writes ONLY exact provenance `tEXt` keys (strips matplotlib `Software`), and composites RGBA onto opaque paper background.
  - Line/bar/scatter quant plots and all 70 concept figures use opaque adaptive 256-color palette mode `P` (`dither=NONE`).
  - Continuous `imshow`/`pcolormesh`/`contourf` heatmaps (`tests/test_pedagogical_guardrails.py:CONTINUOUS_HEATMAP_QUANT_PREFIXES`: all 12 heatmaps `fig02/16/32/34/35/37/40/42/51/71/84/161`, combining the 5 explicit `scripts/quant_style.py:RGB_EXEMPT_QUANT_PREFIXES` `fig02/16/32/51/71` with 7 auto-detected heatmaps) MUST remain 24-bit opaque `RGB` to prevent color banding.
- Never hand-edit `figures/*.png`, `figures_en/*.png`, or JSON reports; never bake internal audit terms, SHAs, or test names into plot text.

## 2. Modifying Existing Figures

1. Edit the authoritative generator (`scripts/make_quant_part1.py`, `scripts/make_quant_part2.py`, or `scripts/concept_part{1..5}.py`).
2. Regenerate ZH PNGs (and 99 JSON reports for quant scripts):
   ```bash
   .venv/bin/python scripts/make_quant_part1.py
   .venv/bin/python scripts/make_quant_part2.py
   .venv/bin/python scripts/concept_part1.py  # repeat for part2..part5 as touched
   ```
3. Extract any new untranslated CJK strings into a staging JSON and add exact EN entries to `scripts/figure_en_translations.json`:
   ```bash
   .venv/bin/python scripts/make_figures_en.py scripts/make_quant_part2.py --extract-missing /tmp/missing_en.json
   ```
   > `--extract-missing` ALSO writes PNGs into `figures_en/`. Pass only the touched generator script during extraction, then always run `.venv/bin/python scripts/make_figures_en.py --strict-layout` after adding translations.
4. Regenerate EN figures with strict overflow/tick-overlap enforcement:
   ```bash
   .venv/bin/python scripts/make_figures_en.py --strict-layout
   ```
   > Pass specific script names only when `scripts/figure_en_translations.json` did NOT change. Any edit to `figure_en_translations.json` or `make_figures_en.py` invalidates `TranslationTableDigest` / `TranslationScriptDigest` on ALL 169 `figures_en/*.png` and requires a full run with no subset filter.
5. **Generator typography & routing gotchas**:
   - `scripts/make_quant_part2.py`: `CHAPTER_BY_TAG` retains pre-renumbering legacy mappings (`"ch09": "ch11"`, `"ch10": "ch12"`, `"ch11": "ch10"`, etc.). Any new Part-2 figure using modern chapter tags MUST register its prefix in `FIGURE_CHAPTER_OVERRIDES`, or its JSON report silently routes to the wrong chapter.
   - `scripts/quant_style.py`: `register_system_cjk_fonts()` auto-discovers macOS Sequoia `AssetsV2` `PingFang.ttc` faces idempotently so isolated runtimes and `scripts/audit_figure_layout.py` share identical `PingFang SC` glyph metrics (`resolve_cjk_font()`). Both `make_quant_part1.py` and `make_quant_part2.py` enforce `8.0 pt` (`DEFAULT_MIN_FONT_PT`) via `audit_figure_typography(fig)`, which requires non-empty `fig._suptitle`, font floor compliance, and `style_dual_axis()` for `twinx`. On macOS `PingFang SC`, bold uses weight `600` via `configure_quant_rcparams()` / `_resolve_bold_weight()`, auto-restored to `"bold"` in EN by `make_figures_en.py`.
   - Simulation, toy-model, and schematic quantitative panels must carry explicit bilingual on-figure epistemological badges (e.g., `（机理仿真）` / `(Mechanistic Sim.)`, `（蒙特卡洛仿真）` / `(Monte Carlo Sim.)`, `（教学示意）` / `(Illustrative)`), panel-scoped whenever empirical benchmarks share a canvas with mechanistic simulations.
   - Call `prepare_print_layout` before saving the Chinese canvas. Reapply `apply_print_font_floor` after English labels are fitted. The target is 5.22 pt at 180 × 220 mm, with an independent check of both canvas and tight crop dimensions. A change to `quant_style.py` invalidates all 169 pairs including the 70 concept pairs.

## 3. Safe Runtime-Instrumented Pruning of `figure_en_translations.json`

NEVER prune `scripts/figure_en_translations.json` with static regex/grep—many labels are dynamically assembled via f-strings or helpers and static scans delete live keys.

1. Run a full pass of `scripts/make_figures_en.py` across all 7 generator scripts while recording every runtime key hit in `exact` (and `figure_overrides`) via a temporary wrapper/instrumentation hook.
2. Drop ONLY keys with zero runtime lookups across all 169 figures.
3. Re-run `.venv/bin/python scripts/make_figures_en.py --strict-layout` (full run so all 169 `TranslationTableDigest` chunks update) and verify `portable_figure_report_checks.py` passes.

## 4. Layout Audit & Multimodal PNG QA Checklist

Run automated layout checks via `scripts/audit_figure_layout.py`. It validates:
- **2D box & elliptical chord overflow** across `FancyBboxPatch`, `Rectangle`, `Ellipse`, and filled `Circle` node containers, plus centered in-bar labels inside quantitative `BarContainer`s;
- **Same-axis adjacent tick collisions & crowding** (`TICK-OVERLAP` / `TICK-CROWDING`; add `--strict-crowding` to promote crowding warnings to failures) and same-baseline inline text collisions;
- **Axes-clipped glyphs** (`TEXT-CLIPPED`), legend/badge collisions, the A4 effective font floor, and missing-glyph warnings.

Use `--only <figID> --errors-only` for fast single-figure checks, full `--lang both --fail-on-error` before commit, and `--strict-font-floor` when enforcing hard A4 effective-pt gating instead of the default `WARN` severity:
```bash
.venv/bin/python scripts/audit_figure_layout.py --lang both --fail-on-error --strict-font-floor
```

Visually inspect every added/edited pair (`figures/fig*.png` AND `figures_en/fig*.png`):
- Zero overlapping text/legends/tick labels; zero clipped callout boxes or axis spines.
- Zero CJK leakage in `figures_en/*.png`; English text fits cleanly without awkward wrapping.
- Distinct line styles/markers/hatching readable in grayscale (see `docs/figure-grayscale.md`).
- Crisp 160 DPI rendering, smooth gradients on the 12 RGB heatmaps, zero internal audit jargon.

## 5. 8-Point SSOT Sync (Adding or Deleting a Figure)

When adding, renumbering, or deleting any figure, update ALL 8 locations atomically:
1. `chapters/*.md` and `chapters_en/*.md` — inline `![...](../figures{,_en}/fig*.png)` links and prose references.
2. `chapters/00_overview.md` and `chapters_en/00_overview.md` — figure totals and chapter map.
3. `scripts/book_manifest.json` — `authored` figure entries and quality floors.
4. `scripts/portable_figure_report_checks.py` — `FIGURE_CONTRACTS`, `expected_inputs`, numeric schema paths, and domain oracles.
5. `docs/figure-evidence.md` — table row and exact `#L<lineno>` pointers to generator functions and chapters.
6. `tests/test_revision_a.py` — total figure count assertion (`169`).
7. `tests/test_quality_gates_adversarial.py` — manifest/contract parity and negative mutation coverage.
8. `tests/test_pedagogical_guardrails.py` — `CONTINUOUS_HEATMAP_QUANT_PREFIXES` (plus `scripts/quant_style.py:RGB_EXEMPT_QUANT_PREFIXES` if a heatmap needs explicit exemption), DPI/palette, and orphan checks.

## 6. Digest-Invalidation Matrix

| Modified Upstream File | Invalidated Figures / Digests | Required Rebuild |
|---|---|---|
| `scripts/book_manifest.json` | `fig26` (Part 1), `fig67` (Part 2) via `ASR_TABLE_INPUTS` | `make_quant_part1.py`, `make_quant_part2.py`, `make_figures_en.py` |
| `reports/benchmark_sources.json`, `scripts/asr_plot_data.py`, `scripts/benchmark_evidence.py` | `fig26` (Part 1), `fig67` (Part 2) via `ASR_TABLE_INPUTS` | `make_quant_part1.py`, `make_quant_part2.py`, `make_figures_en.py` |
| `codes/chapters/ch00/SOURCES.lock.json` | `fig68` (Part 2) via `PART2_LOCKFILE_INPUTS` | `make_quant_part2.py`, `make_figures_en.py` |
| `reports/snapshots/2026-12.json` | `fig26`, `fig49`, `fig52`, `fig53`, `fig67` | `make_quant_part1.py`, `make_quant_part2.py`, `make_figures_en.py` |
| `codes/chapters/ch00/io_contracts.py` | All 99 quant PNGs (Part 1 + Part 2) + EN twins | `make_quant_part{1,2}.py` + `make_figures_en.py` |
| `codes/chapters/ch00/core/math_foundations.py` or `codes/chapters/ch00/quickstart_demo.py` | All 44 Part 1 quant PNGs + EN twins | `make_quant_part1.py` + `make_figures_en.py` |
| `scripts/figure_dependencies.py` | All 55 Part 2 quant PNGs + EN twins | `make_quant_part2.py` + `make_figures_en.py` |
| `codes/chapters/ch10/core/data_curriculum_mixer.py` | `fig54` (`ch09`, explicit dep in `portable_figure_report_checks.py`) | `make_quant_part2.py` + `make_figures_en.py` |
| `codes/chapters/**/core/*.py` (imported by Part 2) | Auto-tracked per chart via `scripts/figure_dependencies.py` | `make_quant_part2.py` + `make_figures_en.py` |
| `scripts/quant_style.py` | All 99 quant PNGs (`SourceScriptDigest`) + EN twins | `make_quant_part{1,2}.py` + `make_figures_en.py` |
| `scripts/figure_en_translations.json` / `make_figures_en.py` | All 169 `figures_en/*.png` (`TranslationTableDigest` / `TranslationScriptDigest`) | Full `make_figures_en.py --strict-layout` |

## 7. Validation Gates

```bash
.venv/bin/python scripts/portable_figure_report_checks.py
.venv/bin/python scripts/figure_evidence.py
.venv/bin/python scripts/audit_figure_layout.py --lang both --fail-on-error --strict-font-floor --strict-crowding
.venv/bin/python scripts/generate_readme_svgs.py --check
.venv/bin/python -m unittest tests/test_revision_a.py tests/test_quality_gates_adversarial.py tests/test_pedagogical_guardrails.py tests/test_quant_style.py tests/test_skills_and_layout_guards.py tests/test_phase1b_regressions.py
```
