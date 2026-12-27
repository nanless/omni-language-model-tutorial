---
name: omni-figure-pipeline
description: >-
  Guides authoring, modifying, translating, laying out, and verifying the
  repository's 169 bilingual PNG figures, 45 bilingual pedagogical chapter SVGs,
  99 quantitative JSON reports, and 6 README SVGs. Activate when creating,
  editing, deleting, or debugging figures, PNG provenance digests, English
  figure/SVG translations, or figure layout audits. Do not use for chapter
  prose sync, audio/browser labs, or PDF/site builds.
---

# Omni Figure Pipeline Runbook

Ground truth: **169 + 169** bilingual PNG figures (**99** quant: 44 Part 1 + 55 Part 2; **70** concept; **12** 24-bit RGB heatmaps `fig02/16/32/34/35/37/40/42/51/71/84/161`), **45 + 45** bilingual pedagogical chapter SVGs (`figures/svg/*.svg` & `figures_en/svg/*.svg`, authored via 6 `scripts/svg_kit/*.py` renderers incl. `scripts/svg_kit/render_wave5_svgs.py` and deterministically translated by `scripts/make_svgs_en.py` using `scripts/svg_en_translations.json`: **1,990** `exact` keys + **4** `svg_overrides` + **6** `style_overrides`), **99** JSON reports (**729** numeric schema paths, **54** domain oracles, **2,930** SHA-256 digests), **3,820** exact EN PNG translation keys + **18** figure-specific overrides across **3** figures (`fig133`: 12, `fig117`: 4, `fig153`: 2), and **6** README SVGs (`<text>` floor `>= 9.6 px`, `<tspan>` subscript hard gate `>= 8.0 px`, currently measured `8.4 px`).

## 1. Styling & Raster Format Contract

- Always save figures via `scripts/quant_style.py:save_figure_png(..., dpi=160, palette_quantize="auto")`.
  - Preserves PNG `pHYs` at 160 DPI, writes ONLY exact provenance `tEXt` keys (strips matplotlib `Software`), and composites RGBA onto opaque paper background.
  - Line/bar/scatter quant plots and all 70 concept figures use opaque adaptive 256-color palette mode `P` (`dither=NONE`).
  - Continuous `imshow`/`pcolormesh`/`contourf` heatmaps (`tests/test_pedagogical_guardrails.py:CONTINUOUS_HEATMAP_QUANT_PREFIXES`: all 12 heatmaps `fig02/16/32/34/35/37/40/42/51/71/84/161`, combining the 5 explicit `scripts/quant_style.py:RGB_EXEMPT_QUANT_PREFIXES` `fig02/16/32/51/71` with 7 auto-detected heatmaps) MUST remain 24-bit opaque `RGB` to prevent color banding.
- Never hand-edit `figures/*.png`, `figures_en/*.png`, or JSON reports; never bake internal audit terms, SHAs, or test names into plot text.
- **Declarative SVG templates (`scripts/svg_kit/*.py`) & EN SVG pipeline (`scripts/make_svgs_en.py`)**:
  - New and migrated concept/architecture/flow/timeline figures MUST be authored via the 6 declarative Python layout templates under `scripts/svg_kit/*.py` (`PipelineFlow`, `LayerStack`, `TimelineTracks`, `MatrixGrid`, `CompareSplit`, `NodeGraph`; ~20–45 lines of structured data per figure, reserving 25% width headroom for EN labels) and emitted as external `.svg` assets under `figures/svg/*.svg` (currently **45** pairs across 6 renderers incl. `scripts/svg_kit/render_wave5_svgs.py`; vector-native in web & Chrome PDF). Do NOT hand-write raw coordinate SVG exceeding 50 lines.
  - After changing any `scripts/svg_kit/*.py` renderer or `scripts/svg_en_translations.json` (`1,990` `exact` + `4` `svg_overrides` + `6` `style_overrides`), regenerate and verify BOTH ZH and EN SVGs via `.venv/bin/python scripts/svg_kit/build_all.py && .venv/bin/python scripts/svg_kit/build_all.py --check && .venv/bin/python scripts/make_svgs_en.py && .venv/bin/python scripts/make_svgs_en.py --check` (and `--chrome-audit` for headless Chrome `getBBox()` bounds/overlap verification).
  - Scientific function plots, spectrograms, and continuous heatmaps remain in matplotlib (`make_quant_part{1,2}.py`).
  - Numbering discipline: splitting an existing figure uses `figNb`/`figNc` suffixes; brand-new figures append monotonically from `fig168+` (never backfill retired `fig05`).
- **G3 stale chapter/equation/exercise number guard**:
  - Rendered figure labels MUST match current 26-chapter numbering, section/equation tags, and exercise IDs (zero pre-renumbering legacy chapter/equation/exercise tags).
  - Route chapter ownership from `scripts/book_manifest.json` instead of legacy `CHAPTER_BY_TAG` tables, and verify zero stale numbers plus headless Chrome `getBBox()` zero-overflow / zero-overlap (via `scripts/verify_site_browser.mjs`) for all external and inline SVGs.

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
   - `scripts/make_quant_part2.py:chapter_for_figure()`: resolves each figure's destination `code_pkg` directly from `scripts/book_manifest.json` (`_manifest_figure_code_pkgs()`), raising `ValueError` immediately for any unregistered figure filename. Always register new/split Part-2 figures in `scripts/book_manifest.json` before running the generator.
   - `scripts/quant_style.py` & macOS font-isolation rule: `register_system_cjk_fonts()` auto-discovers macOS Sequoia `AssetsV2` `PingFang.ttc` faces idempotently so isolated runtimes and `scripts/audit_figure_layout.py` share identical `PingFang SC` glyph metrics (`resolve_cjk_font()`). Rasterized matplotlib PNGs safely use `PingFang SC`, whereas embedded vector SVGs exported to PDF via Chrome MUST be temporarily bridged to `STHeiti` by `scripts/build_pdf.py` (stripping `PingFang SC`/`Songti SC`) to prevent Kangxi radical codepoint corruption (`U+2E80..U+2FDF`). Both `make_quant_part1.py` and `make_quant_part2.py` enforce `8.0 pt` (`DEFAULT_MIN_FONT_PT`) via `audit_figure_typography(fig)`, which requires non-empty `fig._suptitle`, font floor compliance, and `style_dual_axis()` for `twinx`. On macOS `PingFang SC`, bold uses weight `600` via `configure_quant_rcparams()` / `_resolve_bold_weight()`, auto-restored to `"bold"` in EN by `make_figures_en.py`.
   - Simulation, toy-model, and schematic quantitative panels must carry explicit bilingual on-figure epistemological badges (e.g., `（机理仿真）` / `(Mechanistic Sim.)`, `（蒙特卡洛仿真）` / `(Monte Carlo Sim.)`, `（教学示意）` / `(Illustrative)`), panel-scoped whenever empirical benchmarks share a canvas with mechanistic simulations.
   - **Print font-floor enforcement (`scripts/quant_style.py`)**: call `prepare_print_layout` before saving the Chinese canvas. Reapply `apply_print_font_floor` after English labels are fitted. The target is 5.22 pt at 180 × 220 mm, with an independent check of both canvas and tight crop dimensions. A change to `quant_style.py` invalidates all 169 pairs including the 70 concept pairs.

## 3. Safe Runtime-Instrumented Pruning of `figure_en_translations.json`

NEVER prune `scripts/figure_en_translations.json` with static regex/grep—many labels are dynamically assembled via f-strings or helpers and static scans delete live keys.

1. Audit unused runtime keys directly via `.venv/bin/python scripts/make_figures_en.py --check-unused-translations` (executes a full pass across all 7 generator scripts and reports any key in `exact` or `figure_overrides` with zero runtime lookups across all 169 figures).
2. Drop ONLY keys with zero runtime lookups reported by `--check-unused-translations`.
3. Re-run `.venv/bin/python scripts/make_figures_en.py --strict-layout` (full run so all 169 `TranslationTableDigest` chunks update) and verify both `make_figures_en.py --check-unused-translations` and `portable_figure_report_checks.py` pass.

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

## 5. 2-Point SSOT Sync (Adding, Splitting, or Migrating a Figure)

Downstream unit tests and audits dynamically read `scripts/book_manifest.json`. When adding, splitting (`figNb`/`figNc`), migrating (`png -> svg`), or removing a figure, update ONLY **2 authoritative locations** (plus the figure generator/template itself):
1. **`scripts/book_manifest.json`** — for raster PNG figures, register/update the `figures[]` entry (`id`, `file`, `script`, `chapter`, `authored`); count floors such as `min_figures: 169` and `min_quant_reports: 99` are still strictly enforced via `scripts/book_manifest.json:quality_floors`. Pedagogical chapter SVGs live under `figures/svg/*.svg` and `figures_en/svg/*.svg` and are discovered automatically by `scripts/publication_inputs.py` and `scripts/make_svgs_en.py` (they are NOT registered with separate `format`/`wave` keys inside `book_manifest.json`).
2. **Authoritative chapter prose & generator source** — update inline Markdown image links targeting `../figures/` or `../figures_en/` (`fig*.png` / `svg/*.svg`) in `chapters/*.md` (and `chapters_en/*.md` in Phase B `bilingual_release`), generator or `scripts/svg_kit/*.py` definition, and `scripts/portable_figure_report_checks.py` contracts if the figure produces a quantitative JSON report (or `scripts/quant_style.py:RGB_EXEMPT_QUANT_PREFIXES` if a new heatmap needs explicit RGB preservation).

Legacy figure evidence pointers in `docs/figure-evidence.md` and `chapters{,_en}/00_overview.md` are synced at release barrier rather than hand-maintained per figure.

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
| `codes/chapters/ch10/core/data_curriculum_mixer.py` | `fig54` (`ch11` / legacy `code_pkg: ch09`, explicit dep in `scripts/portable_figure_report_checks.py`) | `make_quant_part2.py` + `make_figures_en.py` |
| `codes/chapters/**/core/*.py` (imported by Part 2) | Auto-tracked per chart via `scripts/figure_dependencies.py` | `make_quant_part2.py` + `make_figures_en.py` |
| `scripts/quant_style.py` | All **169** ZH PNGs (99 quant + 70 concept `SourceScriptDigest`) + all **169** EN twins | `make_quant_part{1,2}.py` + `concept_part{1..5}.py` + `make_figures_en.py --strict-layout` |
| `scripts/figure_en_translations.json` / `scripts/make_figures_en.py` | All 169 `figures_en/*.png` (`TranslationTableDigest` / `TranslationScriptDigest`) | Full `make_figures_en.py --strict-layout` |
| `scripts/svg_kit/*.py` / `scripts/make_svgs_en.py` / `scripts/svg_en_translations.json` | All **45** `figures/svg/*.svg` & **45** `figures_en/svg/*.svg` (invalidates BOTH `site{,_en}/` and `dist/*.pdf` via `scripts/publication_inputs.py`) | `.venv/bin/python scripts/svg_kit/build_all.py && .venv/bin/python scripts/svg_kit/build_all.py --check && .venv/bin/python scripts/make_svgs_en.py && .venv/bin/python scripts/make_svgs_en.py --check` |

## 7. Validation Gates

```bash
.venv/bin/python scripts/portable_figure_report_checks.py
.venv/bin/python scripts/figure_evidence.py
.venv/bin/python scripts/audit_figure_layout.py --lang both --fail-on-error --strict-font-floor --strict-crowding
.venv/bin/python scripts/make_figures_en.py --check-unused-translations
.venv/bin/python scripts/generate_readme_svgs.py --check
.venv/bin/python scripts/svg_kit/build_all.py --check
.venv/bin/python scripts/make_svgs_en.py --check
.venv/bin/python -m unittest tests/test_revision_a.py tests/test_quality_gates_adversarial.py tests/test_pedagogical_guardrails.py tests/test_quant_style.py tests/test_skills_and_layout_guards.py tests/test_phase1b_regressions.py
```
