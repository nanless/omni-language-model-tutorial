---
name: omni-figure-pipeline
description: >-
  Guides authoring, modifying, translating, laying out, and verifying the
  repository's 169 bilingual self-drawn PNG figures, 145 bilingual SVG pairs
  (290 SVGs: 45 pedagogical plus 47 native bilingual architecture plus 53 v3
  native bilingual SVGs), 87 compliant third-party paper figures
  (figures/papers/MANIFEST.json guarded by scripts/audit_paper_figures.py), 99
  quantitative JSON reports, and 6 README SVGs. Activate when creating,
  editing, deleting, or debugging figures, PNG provenance digests, English
  figure/SVG translations, paper-figure manifests, or figure layout audits. Do
  not use for chapter prose sync, audio/browser labs, or PDF/site builds.
---

# Omni Figure Pipeline Runbook

Ground truth (`schema/counts_ssot.json`):
- **169 + 169** bilingual self-drawn PNG figures (**99** quant: 44 Part 1 + 55 Part 2; **70** concept; **12** 24-bit RGB heatmaps `fig02/16/32/34/35/37/40/42/51/71/84/161`), **99** quantitative JSON reports (**729** numeric schema paths, **54** domain oracles, **2,930** SHA-256 digests), and **3,943** exact EN PNG translation keys + figure-specific overrides across **3** figures (`scripts/figure_en_translations.json`).
- **145 + 145** (**290** total) bilingual SVGs under `figures/svg/*.svg` & `figures_en/svg/*.svg`: **98** teaching SVG pairs (**45** pedagogical + **53** v3 native bilingual via `scripts/svg_kit/render_v3_vol{1,2,3,4,5,6,8}.py`) + **47** native bilingual architecture SVG pairs (`svg_arch_*.svg`) = **145** pairs, authored via **21** `scripts/svg_kit/*.py` renderers (6 pedagogical + 8 `scripts/svg_kit/render_arch_01..08_*.py` + 7 `scripts/svg_kit/render_v3_vol*.py`) plus `scripts/svg_kit/layouts.py`, `scripts/svg_kit/arch_primitives.py`, `scripts/svg_kit/build_all.py`, `scripts/svg_kit/chrome_audit.py`, and `scripts/svg_kit/shape_overlap_audit.py`; translated/verified by `scripts/make_svgs_en.py` using `scripts/svg_en_translations.json` (**1,994** `exact` keys + **7** `svg_overrides` + **7** `style_overrides`); architecture exhibits indexed in `architectures.html` via `schema/architectures_ssot.json` (**59** exhibits across **12** tracks).
- **87** compliant third-party paper figures under `figures/papers/` governed by `figures/papers/MANIFEST.json` (**54** Tier-1 + **33** Tier-2, original license and attribution preserved, never re-licensed) and audited by Guard N-04 (`scripts/audit_paper_figures.py --strict`).
- **6** README SVGs (`<text>` floor `>= 9.6 px`, `<tspan>` subscript hard gate `>= 8.0 px`, measured `8.4 px`).

## 1. Styling, Raster, Declarative SVG & Paper-Figure Contracts

- **Matplotlib PNG raster contract**: Always save figures via `scripts/quant_style.py:save_figure_png(..., dpi=160, palette_quantize="auto")`.
  - Preserves PNG `pHYs` at 160 DPI, writes ONLY exact provenance `tEXt` keys (strips matplotlib `Software`), and composites RGBA onto opaque paper background.
  - Line/bar/scatter quant plots and all 70 concept figures use opaque adaptive 256-color palette mode `P` (`dither=NONE`).
  - Continuous `imshow`/`pcolormesh`/`contourf` heatmaps (`tests/test_pedagogical_guardrails.py:CONTINUOUS_HEATMAP_QUANT_PREFIXES`: all 12 heatmaps `fig02/16/32/34/35/37/40/42/51/71/84/161`, combining the 5 explicit `scripts/quant_style.py:RGB_EXEMPT_QUANT_PREFIXES` `fig02/16/32/51/71` with 7 auto-detected heatmaps) MUST remain 24-bit opaque `RGB` to prevent color banding.
- Never hand-edit `figures/*.png`, `figures_en/*.png`, `figures/svg/*.svg`, `figures_en/svg/*.svg`, or JSON reports; never bake internal audit terms, SHAs, or test names into plot text.
- **Declarative SVG templates (`scripts/svg_kit/*.py`) & EN SVG pipeline (`scripts/make_svgs_en.py`)**:
  - Concept, architecture, flow, timeline, and v3 volume diagrams MUST be authored via the declarative Python layout templates under `scripts/svg_kit/*.py` (`scripts/svg_kit/layouts.py`: `PipelineFlow`, `LayerStack`, `TimelineTracks`, `MatrixGrid`, `CompareSplit`, `NodeGraph`; `scripts/svg_kit/arch_primitives.py` for native bilingual architecture SVGs; and `scripts/svg_kit/render_v3_vol{1,2,3,4,5,6,8}.py` for the 53 v3 native bilingual SVGs, reserving 25% width headroom for EN labels) and emitted as external `.svg` assets under `figures/svg/*.svg` and `figures_en/svg/*.svg` (**145** pairs = **45** pedagogical + **47** architecture + **53** v3 native bilingual). Do NOT hand-write raw coordinate SVG exceeding 50 lines.
  - After changing any `scripts/svg_kit/*.py` renderer or `scripts/svg_en_translations.json`, regenerate and verify BOTH ZH and EN SVGs via `.venv/bin/python scripts/svg_kit/build_all.py && .venv/bin/python scripts/svg_kit/build_all.py --check && .venv/bin/python scripts/make_svgs_en.py && .venv/bin/python scripts/make_svgs_en.py --check` plus `scripts/svg_kit/chrome_audit.py` for headless Chrome `getBBox()` bounds/overlap verification.
  - Optional manual review aid: `.venv/bin/python scripts/svg_kit/shape_overlap_audit.py figures/svg` (and `figures_en/svg`; `--only <prefix>`, `--threshold`) is a read-only headless-Chrome audit reporting non-container `<rect>/<circle>/<ellipse>` shapes whose bbox overlaps a `<text>` bbox beyond threshold (default `0.10`); it complements `chrome_audit.py` (text-vs-text) and writes no files.
  - Scientific function plots, spectrograms, and continuous heatmaps remain in matplotlib (`scripts/make_quant_part{1,2}.py`).
  - Numbering discipline: splitting an existing PNG figure uses `figNb`/`figNc` suffixes; brand-new PNG figures append monotonically from `fig168+` (never backfill retired `fig05`).
- **Compliant third-party paper figures (`figures/papers/MANIFEST.json`, Guard N-04)**:
  - All **87** bundled paper figures (**54** Tier-1 + **33** Tier-2) live under `figures/papers/` and MUST carry all 12 required metadata fields in `figures/papers/MANIFEST.json` (source arXiv ID / URL, original license, copyright attribution, SHA-256, tier, owning chapter). Both the English static site (`site_en/`) and English PDF volumes share and reuse `figures/papers/` directly—NEVER duplicate artwork into or rewrite references to `figures_en/papers/`.
  - Preserve original upstream license and attribution per item; NEVER re-license third-party paper artwork as CC BY-NC-SA or strip provenance fields. Validate with `.venv/bin/python scripts/audit_paper_figures.py --strict`, which enforces bidirectional zero-orphan coverage: zero unregistered image files on disk plus mandatory **87/87** forward coverage across all 88 ZH/EN chapters (**54** Tier-1 embedded figures with pixel/aspect-ratio gates + **33** Tier-2 link-only figures forbidden from PDF embedding, alongside `external_link_only: 1`).
- **G3 stale chapter/equation/exercise number guard**:
  - Rendered figure labels MUST match current v3 44-chapter (`Vol.0`–`Vol.8`), 90-namespace equation tag, and exercise ID numbering (zero stale pre-renumbering tags).
  - Route chapter ownership from `scripts/book_manifest.json` instead of legacy hardcoded tables, and verify zero stale numbers plus headless Chrome `getBBox()` zero-overflow / zero-overlap (via `scripts/verify_site_browser.mjs` and `scripts/svg_kit/chrome_audit.py`).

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
   - `scripts/make_quant_part2.py:chapter_for_figure()`: resolves each figure's destination `code_pkg` directly from `scripts/book_manifest.json`, raising `ValueError` immediately for any unregistered figure filename. Register new/split Part-2 figures in `scripts/book_manifest.json` before running the generator.
   - `scripts/quant_style.py` & macOS font-isolation rule: `register_system_cjk_fonts()` auto-discovers macOS `PingFang.ttc` faces idempotently so isolated runtimes and `scripts/audit_figure_layout.py` share identical `PingFang SC` glyph metrics (`resolve_cjk_font()`). Rasterized matplotlib PNGs safely use `PingFang SC`, whereas embedded vector SVGs exported to PDF via Chrome MUST be temporarily bridged to `STHeiti` by `scripts/build_pdf.py` (stripping `PingFang SC`/`Songti SC`) to prevent Kangxi radical codepoint corruption (`U+2E80..U+2FDF`). Both `make_quant_part1.py` and `make_quant_part2.py` enforce `8.0 pt` (`DEFAULT_MIN_FONT_PT`) via `audit_figure_typography(fig)`, which requires non-empty `fig._suptitle`, font floor compliance, and `style_dual_axis()` for `twinx`.
   - Simulation, toy-model, and schematic quantitative panels must carry explicit bilingual on-figure epistemological badges (e.g., `（机理仿真）` / `(Mechanistic Sim.)`, `（蒙特卡洛仿真）` / `(Monte Carlo Sim.)`, `（教学示意）` / `(Illustrative)`), panel-scoped whenever empirical benchmarks share a canvas with mechanistic simulations.
   - **Print font-floor enforcement (`scripts/quant_style.py`)**: call `prepare_print_layout` before saving the Chinese canvas and reapply `apply_print_font_floor` after English labels are fitted (target `5.22 pt` at `180 x 220 mm`). A change to `quant_style.py` invalidates all 169 pairs including the 70 concept pairs.

## 3. Safe Runtime-Instrumented Pruning of `figure_en_translations.json`

NEVER prune `scripts/figure_en_translations.json` with static regex/grep—many labels are dynamically assembled via f-strings or helpers and static scans delete live keys.

1. Audit unused runtime keys directly via `.venv/bin/python scripts/make_figures_en.py --check-unused-translations` (executes a full pass across all 7 generator scripts and reports any key in `exact` or `figure_overrides` with zero runtime lookups across all 169 figures).
2. Drop ONLY keys with zero runtime lookups reported by `--check-unused-translations`.
3. Re-run `.venv/bin/python scripts/make_figures_en.py --strict-layout` (full run so all 169 `TranslationTableDigest` chunks update) and verify both `make_figures_en.py --check-unused-translations` and `portable_figure_report_checks.py` pass.

## 4. Layout Audit & Multimodal PNG/SVG QA Checklist

Run automated layout checks via `scripts/audit_figure_layout.py` (2D box & elliptical chord overflow, centered in-bar labels, same-axis `TICK-OVERLAP` / `TICK-CROWDING`, `TEXT-CLIPPED`, legend/badge collisions, A4 effective font floor, and missing-glyph warnings). Use `--only <figID> --errors-only` for fast single-figure checks and full `--lang both --fail-on-error --strict-font-floor` before commit:
```bash
.venv/bin/python scripts/audit_figure_layout.py --lang both --fail-on-error --strict-font-floor
```

Visually inspect every added/edited pair (`figures/fig*.png` & `figures_en/fig*.png`, plus new SVGs / paper figures):
- Zero overlapping text/legends/tick labels; zero clipped callout boxes or axis spines.
- Zero CJK leakage in `figures_en/*.png` and `figures_en/svg/*.svg`; English text fits cleanly without awkward wrapping.
- Distinct line styles/markers/hatching readable in grayscale (see `docs/figure-grayscale.md`).
- Crisp 160 DPI rendering, smooth gradients on the 12 RGB heatmaps, zero internal audit jargon.

## 5. SSOT Sync (Adding, Splitting, or Migrating a Figure)

Downstream unit tests and audits dynamically read `scripts/book_manifest.json` and `schema/counts_ssot.json`:
1. **`scripts/book_manifest.json` & manifests**: register/update raster PNG entries in `figures[]`, architecture exhibits in `schema/architectures_ssot.json` (59 exhibits / 12 tracks), or third-party paper artwork in `figures/papers/MANIFEST.json` (87 items). Bilingual SVGs under `figures/svg/*.svg` and `figures_en/svg/*.svg` (**145** pairs) are discovered automatically by `scripts/publication_inputs.py` and `scripts/make_svgs_en.py`. Refresh/check `schema/counts_ssot.json` via `scripts/sync_counts_ssot.py --check`.
2. **Authoritative chapter prose & generator source**: update inline Markdown image links in `chapters/*.md` and `chapters_en/*.md`, generator or `scripts/svg_kit/*.py` definition, and `scripts/portable_figure_report_checks.py` contracts if the figure produces a quantitative JSON report (or `scripts/quant_style.py:RGB_EXEMPT_QUANT_PREFIXES` for a new continuous heatmap).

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
| `codes/chapters/ch10/core/data_curriculum_mixer.py` | `fig54` (explicit dep in `scripts/portable_figure_report_checks.py`) | `make_quant_part2.py` + `make_figures_en.py` |
| `codes/chapters/**/core/*.py` (imported by Part 2) | Auto-tracked per chart via `scripts/figure_dependencies.py` | `make_quant_part2.py` + `make_figures_en.py` |
| `scripts/quant_style.py` | All **169** ZH PNGs (99 quant + 70 concept `SourceScriptDigest`) + all **169** EN twins | `make_quant_part{1,2}.py` + `concept_part{1..5}.py` + `make_figures_en.py --strict-layout` |
| `scripts/figure_en_translations.json` / `scripts/make_figures_en.py` | All 169 `figures_en/*.png` (`TranslationTableDigest` / `TranslationScriptDigest`) | Full `make_figures_en.py --strict-layout` |
| `scripts/svg_kit/*.py` / `scripts/make_svgs_en.py` / `scripts/svg_en_translations.json` | All **145** `figures/svg/*.svg` & **145** `figures_en/svg/*.svg` pairs (45 pedagogical + 47 architecture + 53 v3 native bilingual; invalidates `site{,_en}/` and `dist/*.pdf` via `scripts/publication_inputs.py`) | `.venv/bin/python scripts/svg_kit/build_all.py && .venv/bin/python scripts/svg_kit/build_all.py --check && .venv/bin/python scripts/make_svgs_en.py && .venv/bin/python scripts/make_svgs_en.py --check` |
| `figures/papers/MANIFEST.json` or `figures/papers/**` | Guard N-04 paper-figure compliance, `schema/counts_ssot.json`, `site{,_en}/`, PDFs | `.venv/bin/python scripts/audit_paper_figures.py --strict && .venv/bin/python scripts/sync_counts_ssot.py --check` |

## 7. Validation Gates

```bash
.venv/bin/python scripts/portable_figure_report_checks.py
.venv/bin/python scripts/figure_evidence.py
.venv/bin/python scripts/audit_figure_layout.py --lang both --fail-on-error --strict-font-floor --strict-crowding
.venv/bin/python scripts/make_figures_en.py --check-unused-translations
.venv/bin/python scripts/generate_readme_svgs.py --check
.venv/bin/python scripts/svg_kit/build_all.py --check
.venv/bin/python scripts/make_svgs_en.py --check
.venv/bin/python scripts/svg_kit/chrome_audit.py
.venv/bin/python scripts/audit_paper_figures.py --strict
.venv/bin/python scripts/sync_counts_ssot.py --check
.venv/bin/python -m unittest tests/test_revision_a.py tests/test_quality_gates_adversarial.py tests/test_pedagogical_guardrails.py tests/test_quant_style.py tests/test_skills_and_layout_guards.py tests/test_phase1b_regressions.py tests/test_v3_fact_guards.py
```
