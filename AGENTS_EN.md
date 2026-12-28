# AGENTS_EN.md — Long-Term Collaboration & Quality Governance

🌐 [简体中文](AGENTS.md) ｜ **English**

> Read this document before making any change to the repository. It defines content quality standards, mathematical and experimental conventions, three-layer separation, Single Source of Truth (SSOT) ownership, engineering boundaries, and release verification gates.
> When rules conflict, resolve them strictly by the priority order in Section 2.1 rather than enforcing lower-priority clauses mechanically.

## 1. Project Scope & File Map

### 1.1 Tutorial Positioning & Pedagogical Commitment

This bilingual open-source textbook—*Omni & Speech Language Model Tutorial: From Foundations to Real-Time Voice Agents* (`omni-language-model-tutorial`)—follows its companion *Microphone Array Signal Processing* to serve beginners, researchers, and voice systems engineers.

Guarded by `scripts/run_portable_ci.py`, Edition 2.0 delivers **26 + 26 bilingual core documents** (Overview, `00a`, Ch. 0–16 core spine, 4 frontier topics, 3 appendices), **8 + 8 Layer-2 handbooks** (`HB-00`–`HB-07`), and **23 + 23 standalone exercise workbooks** (332 chapter exercises + 6 Appendix C checks = **338 CLI exercises**, plus **12 standalone `CAP-XX` system-design capstones** `CAP-03/04/05/06/07/09/10/11/13/14/15/19` counted separately). Chapter prose contains **441 single-numbered `\tag{c-k}` display equations** (plus 3 grouped-tag blocks in Ch. 15 = 444 prose `\tag` equations; floor `min_equations: 420`). The verified upstream and evidence base spans **268 pinned repos**, **88 D2 extended models (`extended_catalog`)**, **7 global audio AI regulations (`regulations`)**, **28 API lifecycle notices**, **831 active papers**, **88 datasets + 88 benchmarks**, **1,070 evidence locks**, **17 closed-source systems**, and `L01–L29` (29) four-layer license checks.

Companion practice assets cover **36 zero-GPU pure-NumPy kernels**, **14 `<120`-line micro-toys** (`codes/toys/toy01..14`, including `toy13` audio sarcasm and `toy14` evaluation traps), **4 zero-GPU workshops** (`workshops/01..04/`, 20 smoke tests: `6+3+5+6`), and **86 unit-test suites / 896 test cases**. Visual and interactive assets include **92 bilingual SVG pairs** (45 pedagogical teaching SVGs + 47 native bilingual architecture SVGs `svg_arch_*.svg`), **169 + 169 bilingual PNG figures** (with 99 quantitative JSON reports), **162 bundled WAVs** (including Audio Pack v2), and **17 offline bilingual interactive browser tools** (6 labs + 11 chapter micro-simulators `sim01..19`; 9 audio-enabled). Offline sites ship **62 live pages + 28 redirects = 90 HTML per site** (four workbenches `labs.html` / `architectures.html` [59 exhibits / 12 tracks] / `ecosystem.html` / `glossary.html` and **315 `<audio>` players per site**: 12 homepage + 269 chapters & appendices + 6 handbooks + 5 workbooks + 23 labs hub) alongside **140 bilingual language-bar documents (70 pairs)**. `dist/` holds 8 committed 2026-12-25 tagged three-volume PDF/UA-1 volumes (6 volume editions + 2 compatible default volumes: ZH total `1,002 pp / 48.61 MiB / 764 bookmarks / 8,952 formulas`; EN total `1,056 pp / 41.23 MiB / 764 bookmarks / 8,897 formulas`; see `README_EN.md` and `scripts/book_manifest.json` for granular breakdowns).

Every core chapter simultaneously delivers four elements:

1. **Precise definitions and physical or information-theoretic intuition** (zero prior-use-before-definition);
2. **Complete derivations without skipped steps** (no hand-waving shortcuts such as "obviously", "trivially", or "immediately follows");
3. **Hand-verifiable numerical examples backed by zero-GPU pure-NumPy code** (paired with shared-export-gain WAV clips for key auditory mechanisms);
4. **Explicit validity conditions, one-sentence falsifiable failure boundaries, and engineering selection criteria**.

### 1.2 Authoritative Sources vs. Generated Artifacts

Before editing any file, determine whether it is an **authoritative source** or a **generated artifact**. Whenever a generated artifact exhibits an issue, fix the corresponding source file or build script and regenerate; never hand-edit PNG, WAV, HTML, or PDF outputs.

| Asset Class | Authoritative Paths & Outputs | Role | Edit & Verification Rules |
|---|---|---|---|
| **Book Manifest (SSOT)** | `scripts/book_manifest.json` | Single authoritative config for chapters, handbooks, interactive tools, figures, 21 denylisted arXiv IDs, 6 retired acronyms, and size caps | Keep `authored` flags synchronized whenever updating chapters or figures; read jointly by builders and gates |
| **Core Chapters & Workbooks** | `chapters/*.md`, `chapters_en/*.md`, `exercises/*.md`, and `exercises_en/*.md` | 26 + 26 bilingual core documents and 23 + 23 standalone exercise workbooks (441 single-numbered `\tag{c-k}` display equations in prose + 3 grouped-tag blocks in Ch. 15 = 444 prose `\tag` equations) | Soft cap `<= 235 KB` per chapter, **CI hard cap `250 KB`**; verify cross-links, exercise anchors, heading levels, and monotonic ZH/EN `\tag{c-k}` parity; **never hardcode exact current PDF page counts in PDF-compiled chapter prose** |
| **Zero-GPU Kernels, Micro-Toys & Workshops** | `codes/chapters/{ch00..ch19,appendix_a..c}/` (23 packages; Ch. 12–13 share `ch10`—see `scripts/omni_lab.py list` for the mapping), `codes/toys/`, `workshops/01..04/`, `codes/chapters/ch00/cli_runner.py`, `scripts/omni_lab.py` | 36 pure-NumPy logical kernels (58 `core/*.py` modules), 14 `<120`-line micro-toys (`toy01..14`), 4 workshops (20 smoke tests: `6+3+5+6`), shared `cli_runner.py` + `omni_lab.py` **8 subcommands** (`list / labs / run / audio / doctor / toy / check / workshop`), 338 CLI exercises (+ 4 CLI-only extensions `E11-09`–`E11-12`; plus 12 standalone `CAP-XX` system-design capstones counted separately), and `io_contracts.py` | Edit only the single canonical implementation; per-chapter run `<= 0.6 s` on CPU; `pyproject.toml` core needs only `numpy>=1.26` (Python `>=3.10`) with 5 publish packages under `.[publish]`; all unit tests and workshop smoke tests run offline on CPU; never write circular self-comparing tests |
| **Audition Audio Assets** | `codes/chapters/ch00/audio/MANIFEST.json`, per-chapter `audio/`, `assets/audio/real_voice/`, `assets/audio/real_voice/downloaded/`, `assets/audio/v2/MANIFEST_V2.json`, and `assets/audio/audio_peaks.json` | 162 bundled WAVs (real masters, LibriVox excerpts, 18 chapter contrastive suites, and dedicated Audio Pack v2 teaching WAVs), waveform peak index, plus specs for 16 planned CC0/CC-BY real short anchors | Share an explicit export gain within each comparison group; never per-file peak-normalize; disable HTML `<audio>` autoplay and include volume warnings; verify Audio Pack v2 via `build_audio_pack_v2.py --check` and `audit_audio_v2.py` |
| **Layer-2 Handbooks & Lockfiles** | `codes/chapters/ch00/research/*.md`, `research_en/*.md`, `SOURCES.lock.json`, `COVERAGE{,_EN}.md`, `THIRD_PARTY{,_EN}.md`, root `THIRD_PARTY.md`, `docs/` (incl. `docs/beginner_qa.json` & `docs/maintainers/denylist-and-governance.md`), and `reports/` (incl. `reports/snapshots/2026-12.json`) | `HB-00`–`HB-07` bilingual handbooks, 268-repo 5-tier 4-layer lockfile (201 default + 67 opt-in incl. `strong_copyleft`), dataset/benchmark/evidence ledgers, `docs/` review guides, and 21 `reports/` ledgers | Record only first-party official sources and four-layer licenses (code/weights/data/dependencies); isolate volatile prices and leaderboards in date-stamped snapshots; keep ONLY the 13 core evidence ledgers + 8 Phase 2 conservation JSONs (21 files total) in `reports/`—never add process review Markdown or delete those 21 files |
| **Figure Scripts & Numbered Figures** | `scripts/make_quant_part{1,2}.py`, `scripts/quant_style.py`, `scripts/concept_part{1..5}.py`, `scripts/make_figures_en.py`, `scripts/svg_kit/` (14 renderers: 6 teaching + 8 `render_arch_01..08_*.py`, plus `layouts.py`, `arch_primitives.py`, `build_all.py`, `chrome_audit.py`), `scripts/make_svgs_en.py`, `scripts/svg_en_translations.json` (`1,994` exact / `7` `svg_overrides` / `7` `style_overrides`) → `figures/`, `figures_en/`, `figures/svg/` & `figures_en/svg/` | 92 bilingual SVG pairs (45 pedagogical teaching SVGs + 47 native bilingual architecture SVGs `svg_arch_*.svg`), 169 + 169 bilingual numbered PNGs (99 strictly opaque 160-DPI quant PNGs + 70 opaque 256-color `P` concept PNGs), and 99 JSON reports; continuous spectrogram/heatmap figures using `imshow`/`pcolormesh`/`contourf` (`fig02/16/32/34/35/37/40/42/51/71/84/161`) stay 24-bit `RGB` to prevent banding | Route quant saves through `quant_style.save_figure_png(..., palette_quantize="auto")` preserving 160 DPI (`pHYs`), `SourceScript`/`SourceScriptDigest`, `NumericalReportDigest`, and `TranslationTableDigest`; `pdf_optimize.py` losslessly converts `<= 256`-color rasters to PDF `/Indexed` 8-bit; never hand-edit PNGs/SVGs or bake audit labels into graphics |
| **Interactive Browser Tools** | `assets/readme/lab/lab01..lab06_*.html`, `sim01..sim19_*.html`, `export-labs.mjs`, `check-labs-browser.mjs` | 17 zero-install offline bilingual interactive browser tools (6 labs + 11 chapter micro-simulators, including `sim17_audio_reasoning_sarcasm.html`, `sim18_duplex_timeline_microscope.html`, and `sim19_serving_rl_step_sandbox.html`; Labs 1/3/4/5/6 and Sim-01/02/13/16 include audio/Audio Pack v2 players; all supporting `?embed=1&tab=<name>`) | Every lab must include a "critical counterexample" toggle and shared-gain synthesis, cross-validated against its Python kernel, verified offline via `export-labs.mjs`, and smoke-tested with `check-labs-browser.mjs`; append `?lang=en` on all English links |
| **Build & Release Gates** | 70 top-level `.py` scripts under `scripts/` (excluding `__init__.py`; incl. `build_{site,pdf}{,_en}.py`, `build_pdf_both.py`, `pdf_optimize.py`, `stage_pages.py`, `site_shell.py`, `site_data_bundle.py`, `omni_lab.py`, `quality_check{,_en}.py` [default `--strict-deep-links`], `portable_figure_report_checks.py`, `style_lint.py`, `prose_lint_en.py` [default `--strict-fragments`], `sync_ssot_artifacts.py`, `build_audio_pack_v2.py`, `audit_audio_v2.py`, `extract_exercises_v2.py`, `run_portable_ci.py`), `schema/architectures_ssot.json`, `scripts/site_assets/{site.js,architectures_app.js}`, `serve_site.py`, `verify_site_browser.mjs`, `scripts/vendor/mathjax-3.2.2/` | Bilingual static course sites (**62 live pages + 28 redirects = 90 HTML per site**; four workbenches `labs.html` / `architectures.html` [59 exhibits / 12 tracks] / `ecosystem.html` / `glossary.html`; 315 `<audio>` players per site; `site_shell.py` 5 left-nav entries + 4 right-topbar controls; `site.js` `mathReflowChain` + `watchMathStartup()` + `fitWideDisplayMath`), GitHub Pages staging, local HTTP 206 preview & 3-viewport CDP verification (`--viewports 1440x900,1280x800,390x844`), 140 bilingual language-bar docs (70 pairs), evidence line relocation & SHA-256 verification, offline MathJax SVG tagged three-volume PDF/UA publications (`--volume all`), and GitHub Actions | Preserve `scripts/vendor/mathjax-3.2.2/` byte-for-byte under Apache-2.0; `quality_check{,_en}.py` enable `--strict-deep-links` by default and `prose_lint_en.py` enables `--strict-fragments` by default (pass `--no-strict-*` for audit-only diagnostics); enforce PDF `< 50 MiB`, body CTM `>= 0.74`, `pdf_min_pages: 320`, and `pdf_min_formulas: 2500` |
| **Workspace Workflow Skills** | [`omni-figure-pipeline`](.agents/skills/omni-figure-pipeline/SKILL.md), [`omni-chapter-evidence-sync`](.agents/skills/omni-chapter-evidence-sync/SKILL.md), [`omni-release-and-ci`](.agents/skills/omni-release-and-ci/SKILL.md), [`omni-audio-lab-authoring`](.agents/skills/omni-audio-lab-authoring/SKILL.md), [`omni-exercises-and-kernels`](.agents/skills/omni-exercises-and-kernels/SKILL.md), [`omni-upstream-and-benchmarks`](.agents/skills/omni-upstream-and-benchmarks/SKILL.md) | 6 standardized workflow skills covering figure pipelines, chapter evidence sync, release/CI gates, audio/browser labs, zero-GPU kernels/exercises, and upstream lockfiles/benchmarks | Follow the matching `SKILL.md` before executing its workflow; update skill instructions whenever underlying script interfaces change |
| **Compiled Outputs** | `site/**`, `site_en/**`, `dist/combined*.html`, `dist/omni-lm-tutorial-vol{1,2,3}.pdf`, `dist/omni-lm-tutorial-en-vol{1,2,3}.pdf`, `dist/omni-lm-tutorial.pdf`, `dist/omni-lm-tutorial-en.pdf` | Derived build outputs | Never hand-edit; keep `combined*.html` untracked; commit all 8 release PDFs (6 three-volume editions + 2 compatible default volumes) with `/SourceDigest`, `/HTMLInputSHA256`, and `/BuildDate` |

### 1.3 Frequent Build & Verification Commands

Run all commands from the repository root using `.venv` (`pyproject.toml` core depends only on `numpy>=1.26` for Python `>=3.10`; the 5 publication packages live in `.[publish]`):

```bash
# 1. Run health check, micro-toy, workshop smoke checks, and full unit tests (86 suites / 896 tests + 4 workshops / 20 smoke tests)
.venv/bin/python scripts/omni_lab.py doctor
.venv/bin/python scripts/omni_lab.py toy 01
.venv/bin/python scripts/omni_lab.py workshop smoke
.venv/bin/python -m unittest discover -s tests -v

# 2. Generate figures, sync chapter anchors, and verify all 140 language-bar docs (70 pairs)
.venv/bin/python scripts/make_quant_part1.py
.venv/bin/python scripts/chapter_anchors.py --write
.venv/bin/python scripts/language_bars.py --check

# 3. Build bilingual static course sites (62 live pages + 28 redirects = 90 HTML per site) and offline MathJax tagged three-volume A4 PDFs
.venv/bin/python scripts/build_site.py
.venv/bin/python scripts/build_site_en.py
# Local interactive release builds MUST use fault-isolated dual-process parallel execution (each commits independently via dist/.publication.lock; --fast is draft-only, never for releases)
# Note: scripts/build_pdf_both.py is restricted to stateless CI workflows (e.g., .github/workflows/candidate.yml) because single-side failure destroys the other edition's finished PDF in its shared staging dir.
.venv/bin/python scripts/build_pdf.py --volume all --build-date 2026-12-25 &
.venv/bin/python scripts/build_pdf_en.py --volume all --build-date 2026-12-25 &
wait

# 4. Run bilingual style/prose linters, fact/SSOT/Audio Pack v2/bundle/SVG/audio/glossary gates, evidence checks, figure audits, publication gates, and portable CI
.venv/bin/python scripts/style_lint.py --strict
.venv/bin/python scripts/style_lint.py --strict --en
.venv/bin/python scripts/prose_lint_en.py --strict
.venv/bin/python scripts/audit_fact_preservation.py --baseline-ref HEAD --mode check
.venv/bin/python scripts/sync_ssot_artifacts.py --check
.venv/bin/python scripts/site_data_bundle.py --check
.venv/bin/python scripts/apply_real_voice_fade.py --check
.venv/bin/python scripts/build_audio_pack_v2.py --check
.venv/bin/python scripts/audit_audio_v2.py
.venv/bin/python scripts/sync_glossary.py --check
.venv/bin/python scripts/svg_kit/build_all.py --check
.venv/bin/python scripts/make_svgs_en.py --check
.venv/bin/python scripts/build_audio_peaks.py --check
.venv/bin/python scripts/relocate_evidence_lines.py --check
.venv/bin/python scripts/portable_figure_report_checks.py
.venv/bin/python scripts/audit_figure_layout.py --lang both --fail-on-error
.venv/bin/python scripts/figure_evidence.py
.venv/bin/python scripts/quality_check.py
.venv/bin/python scripts/quality_check_en.py
.venv/bin/python scripts/run_portable_ci.py

# 5. Optional: headless browser smoke checks for all 17 interactive browser tools (6 labs + 11 chapter micro-simulators; requires Node.js 22+ & Chrome/Chromium via raw CDP, zero npm installs)
node assets/readme/lab/check-labs-browser.mjs
```

## 2. Rule Priority, Single-Source Ownership & Change Boundaries

### 2.1 Three Non-Negotiable Hard Constraints

- **System security and data integrity**: Never execute unauthorized or destructive operations, overwrite existing user work, or corrupt Git history.
- **Task scope and factual honesty**: Never fabricate facts, equations, benchmark scores, URLs, or arXiv IDs to fill tables or smooth prose; mark undisclosed hyperparameters explicitly.
- **Factual and mathematical accuracy**: Every citation must map to a verified primary source. Never insert any of the **21 denylisted arXiv IDs** (`denylisted_arxiv_ids`) or **6 retired acronyms** (`retired_acronyms`) registered in [`scripts/book_manifest.json`](scripts/book_manifest.json) and audited in `HB-06`.

Once these three hard constraints hold, quality trade-offs follow strict precedence: **1. Primary-source reliability & reproducibility → 2. Reader comprehension & natural teaching narrative → 3. Cross-chapter consistency & synced build outputs → 4. Layout & local polish**.

### 2.2 Single Source of Truth (SSOT) Anti-Duplication Rules

- **Unique chapter ownership for models, algorithms, and benchmarks**: Each flagship model or pillar gets full anatomical coverage only in its owning chapter—`Mimi`/`NeuCodec` in Ch. 3, `Qwen3/3.5-Omni` in Ch. 6, `Audio Flamingo 3`/`Step-Audio-R1` in Ch. 7, `Meta SAM Audio` in Ch. 8, `Moshi`/`PersonaPlex`/`MiniCPM-o 4.5` in Ch. 9, `Gander` in Ch. 10, audio data engineering & pretraining in **Ch. 11**, multimodal SFT & audio RL derivations exclusively in **Ch. 12–13** + Appendix C `§23.1` (Chapters 5, 7, and 9 must not preempt RL derivations), 7 SOTA matrices + 88 datasets/88 benchmarks in Ch. 15 + `HB-06`, `VibeVoice`/`VoxCPM2`/`DIFFA-2` in Ch. 17, and end-to-end capstones in **`HB-07`**. Other chapters give at most 1–3 comparative sentences plus a cross-reference. **Ch. 3 §3.3.4** (tone) and **Ch. 4 §4.2.5** (code-switching) are designated as a Track B Core Extension alongside **Ch. 4 `§4.3`**.
- **Zero Prior-Use-Before-Definition (Zero-PUBD)**: When Chapters 3, 4, 8, or 11 first mention an evaluation metric, they must include a five-line "minimal operational metric box" pointing to Chapter 15; never leak Gate 3 mathematics into Chapter 0.
- **Zero-placeholder releases**: Released Markdown, HTML, and PDF files must never retain unfinished placeholder markers or unfilled links.

## 3. Four Audio Evaluation Red Lines & Eight-Element Reporting Standard

Every quantitative metric in prose or tables must disclose eight elements—dataset and split, acoustic conditions, algorithm and causal/lookahead setup, exact metric definition and direction, like-for-like baseline, statistical aggregation and seeds, compute/latency context, and primary source—while obeying four audio evaluation red lines:

1. **Never compare absolute MOS scores across separate listening panels** (restrict comparisons to same-panel blind tests, CMOS, MUSHRA, or confidence intervals);
2. **Proxy metrics (UTMOS, FAD, Whisper/Audio-LLM judges) never substitute for human blind listening** (always distinguish `SIM-o` from `SIM-r` and account for Whisper text-normalization traps);
3. **Strictly separate `streaming`, `strictly causal`, and measured real-time operation** (specify lookahead frames, hardware SKU, concurrency, and `RTF` normalized by **incremental frame-hop duration**);
4. **Mandatory artifact probe checks** (denoising, quantization, and low-bitrate codecs must be checked simultaneously for paralinguistic, tonal, and high-frequency fricative degradation).

## 4. Five-Step Deep Math Protocol, Global Notation (`N1–N9`) & Style Charter

- **Five-step derivation protocol**: (1) physical or information-theoretic intuition ($\le 120$ Chinese characters / $\le 75$ English words, zero undefined symbols) → (2) minimal 1D/2D hand-worked toy example → (3) zero-skip `aligned` derivation with limiting-case sanity check → (4) guided walkthrough of the companion figure → (5) one-sentence falsifiable failure boundary.
- **Global notation standard `N1–N9`** (detailed in Appendix A, `21_appendix-symbols-math.md`):
  - `N1`: waveform sample $n$ ($f_s$), STFT $[k,\ell]$, discrete token step $t$ ($f_r$), codebook level $q\in\{1,\dots,Q\}$, text index $i$, RNN-T label $u$;
  - `N2`: continuous flow time $\tau\in[0,1]$ (endpoints $\tau_{\mathrm{src}},\tau_{\mathrm{dst}}$), delay offset $\Delta$;
  - `N3`: vector $\mathbf{h}_t$, matrix $\mathbf{W}$, Mel spectrogram $\mathbf{M}_{\mathrm{mel}}$, binary mask $\mathbf{m}_{\mathrm{bin}}$, codebook centroid $\mathbf{e}_{q,k}$;
  - `N4`: dual-stream superscripts $^{(\mathrm{usr})}, ^{(\mathrm{sys})}$, dual-system superscripts $^{\mathrm{think}}, ^{\mathrm{talk}}$;
  - `N5`: guidance strength $w_{\mathrm{cfg}}$, temperatures $T_{\mathrm{temp}}, T_g$, policy $\pi_\theta$, group-relative advantage $\hat{A}_j$;
  - `N6`: fundamental frequency $f_0$, FOA pressure $W_{\mathrm{FOA}}$, discriminator $\mathcal{D}_\phi$ vs. WER deletions $N_D$;
  - `N7`: decimal `bps/kbps`, binary `MiB/GiB`, `RTF` normalized by frame hop;
  - `N8`: `\mathrm{j}`, `^\top`, `^H`, `\mathbb{E}[\cdot]`, only `$`/`$$` math delimiters, zero CJK punctuation inside TeX;
  - `N9`: cross-repo tensor axis conventions mapped explicitly in Appendix A (e.g., `(B,T,Q)` vs. `(B,Q,T)`).
- **Editorial style & three-layer separation**: Keep prose plain and restrained, referring to "this book / this tutorial". Use leading zeros on decimals and follow calibrated beginner-friendly paragraph target bands: **200–520 Chinese characters** (soft warning `long_para` `> 580`, anti-dump hard ceiling `1,200`) and **60–155 English words** (soft warning `long_para` `> 175`, single-sentence soft warning `> 110`, anti-dump hard ceiling `360`), with parenthetical soft warnings `long_paren` `> 120` chars (expand complex explanations into standalone prose sentences; hard ceiling `360` chars) and tiered citation-density checks (soft `survey_wall`: `>= 5` unique arXiv IDs or `>= 4` years in `> 300` chars; hard `citation_dump_wall`: `>= 8` unique arXiv IDs or `>= 7` years in `> 300` chars). Eliminate nested parentheticals, skipped-step jump phrases, alarmist imperatives, colloquial slang, and repetitive defensive disclaimers. Never leak Layer 2 (SDK boilerplate and GPU commands) or Layer 3 (raw Git SHAs, unit-test names, internal audit codes) into Layer 1 chapter prose.

## 5. Dual Licensing & Multi-Round Adversarial Convergence

- **Dual licensing**: Original code, scripts, and tests are released under the **MIT License** ([`LICENSE`](LICENSE)); original prose, research handbooks, and figures are released under **CC BY-NC-SA 4.0** ([`LICENSE-DOCS`](LICENSE-DOCS)). Third-party assets (vendored `scripts/vendor/mathjax-3.2.2/`), bundled real human speech clips (`assets/audio/real_voice/`), planned real short speech anchors, and `_downloads/` strictly retain their original upstream licenses and are never relicensed; see [`THIRD_PARTY.md`](THIRD_PARTY.md#english).
- **Multi-round adversarial convergence**: Multi-module or book-wide revisions and blind audits default to **8 parallel independent subagents** with strictly disjoint writable file scopes. After parallel edits land, dispatch fresh read-only blind-review subagents for independent cross-verification and iterate until one consecutive round converges to **`0 P0 / 0 P1`** (major release sign-offs further clear all actionable **`P2`** findings) and re-verify the freshly built outputs against all release gates: `style_lint.py --strict`, `style_lint.py --strict --en`, `prose_lint_en.py --strict` (`--strict-fragments` enabled by default, pass `--no-strict-fragments` for diagnostics; defaults to all `chapters_en/*.md`, pass `--files <paths...>` to cover edited English workbooks or handbooks), `sync_ssot_artifacts.py --check`, `build_audio_pack_v2.py --check`, `audit_audio_v2.py`, `portable_figure_report_checks.py`, `quality_check.py`, `quality_check_en.py` (both enable `--strict-deep-links` by default; pass `--no-strict-deep-links` for diagnostics), `run_portable_ci.py`, plus **`omni_lab.py workshop smoke`** (note: `run_portable_ci.py` does not run `workshops/` automatically).
