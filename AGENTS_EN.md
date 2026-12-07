# AGENTS_EN.md — Long-Term Collaboration & Quality Governance

🌐 [简体中文](AGENTS.md) ｜ **English**

> Read this document before making any change to the repository. It defines content quality standards, mathematical and experimental conventions, three-layer separation, Single Source of Truth (SSOT) ownership, engineering boundaries, and release verification gates.
> When rules conflict, resolve them strictly by the priority order in Section 2.1 rather than enforcing lower-priority clauses mechanically.

## 1. Project Scope & File Map

### 1.1 Tutorial Positioning & Pedagogical Commitment

This project is a bilingual (Chinese and English) open-source textbook titled *Omni, Speech & Audio Language Models and Real-Time Voice Agents: From Foundations to Production* (`omni-language-model-tutorial`). Modeled on its companion monograph *Microphone Array Signal Processing*, it serves undergraduate/first-year graduate beginners, algorithm researchers, and real-time voice systems engineers.

The full bilingual release is complete and continuously guarded by `scripts/run_portable_ci.py`: it delivers **24 Chinese + 24 English core documents** (Overview + 15-Minute Quickstart + Chapter 0 math & deep learning foundations + 13 core spine chapters + 5 frontier extension topics + 3 appendix toolboxes), **7 + 7 Layer-2 source-code and GPU reproduction handbooks**, **331 worked exercises**, **143 + 143 bilingual numbered figures**, **88 JSON numerical reports**, **102 deterministic WAVs**, **6 bilingual browser labs**, offline static course sites (`site/` + `site_en/`), and tagged PDF/UA monographs (`dist/omni-lm-tutorial*.pdf`).

Every core chapter simultaneously delivers four elements:

1. **Precise definitions and physical or information-theoretic intuition** (zero prior-use-before-definition);
2. **Complete derivations without skipped steps** (no hand-waving shortcuts such as "obviously", "trivially", or "immediately follows");
3. **Hand-verifiable numerical examples backed by zero-GPU pure-NumPy code** (paired with shared-export-gain WAV clips for key auditory mechanisms);
4. **Explicit validity conditions, one-sentence falsifiable failure boundaries, and engineering selection criteria**.

### 1.2 Authoritative Sources vs. Generated Artifacts

Before editing any file, determine whether it is an **authoritative source** or a **generated artifact**. Whenever a generated artifact exhibits an issue, fix the corresponding source file or build script and regenerate; never hand-edit PNG, WAV, HTML, or PDF outputs.

| Asset Class | Authoritative Paths & Outputs | Role | Edit & Verification Rules |
|---|---|---|---|
| **Book Manifest (SSOT)** | `scripts/book_manifest.json` | Single authoritative config for chapters, handbooks, labs, figures, denylists, and size caps | Update `authored` flags whenever adding or completing chapters/figures; read jointly by builders and gates |
| **Core Chapter Sources** | `chapters/*.md` and `chapters_en/*.md` | 24 + 24 core bilingual documents | Soft cap `<= 235 KB` per chapter, **CI hard cap `250 KB`**; verify cross-links, heading levels, and monotonic ZH/EN `\tag{c-k}` parity |
| **Zero-GPU Instructional Kernels** | `codes/chapters/{ch00..ch18,appendix_a..c}/` | 35 pure-NumPy algorithm kernels, 331 stably numbered exercises (`E00`–`E20`), and `io_contracts.py` | Edit only the single canonical implementation; per-chapter run `<= 0.6 s` (full CPU CI `< 20 s`); never write circular self-comparing tests |
| **Audition Audio Assets** | `codes/chapters/ch00/audio/MANIFEST.json` and per-chapter `audio/` | 102 deterministic pure-NumPy synthetic WAV clips (15 chapters) + specs for 16 CC0/CC-BY real short anchors | Share an explicit export gain within each comparison group; never per-file peak-normalize; disable HTML `<audio>` autoplay and include volume warnings |
| **Layer-2 Handbooks & Lockfiles** | `codes/chapters/ch00/research/*.md`, `research_en/*.md`, `SOURCES.lock.json`, `COVERAGE{,_EN}.md`, `THIRD_PARTY{,_EN}.md`, `reports/snapshots/*.json` | 7 + 7 real-source/GPU reproduction handbooks, 141-repo four-layer license lockfile, and date-stamped benchmark/pricing snapshots | Record only first-party official sources and four-layer licenses (code/weights/data/dependencies); isolate volatile prices and leaderboards in date-stamped snapshots |
| **Figure Scripts & Numbered Figures** | `scripts/make_quant_part{1,2}.py`, `scripts/concept_part{1..4}.py`, `scripts/make_figures_en.py` -> `figures/` & `figures_en/` | 143 + 143 bilingual deterministic numbered PNGs (88 quantitative + 55 conceptual, 256-color quantized each) + 88 JSON reports | Fix RNG seeds and embed `SourceScript`/`SourceScriptDigest` and `TranslationTableDigest`; never hand-edit PNGs or bake internal audit labels into graphics |
| **Interactive Browser Labs** | `assets/readme/lab/lab01..lab06_*.html` | 6 zero-install offline bilingual WebAudio interactive labs | Every lab must include a "critical counterexample" toggle and shared-gain synthesis, cross-validated against its Python kernel |
| **Build & Release Gates** | `scripts/build_{site,pdf}{,_en}.py`, `quality_check.py`, `quality_check_en.py`, `portable_figure_report_checks.py`, `style_lint.py`, `chapter_anchors.py`, `language_bars.py`, `run_portable_ci.py`, `vendor/mathjax-3.2.2/` | Bilingual static course sites, offline MathJax SVG tagged PDF/UA monographs, and automated quality gates | Preserve `mathjax-3.2.2/` byte-for-byte under Apache-2.0; enforce PDF `< 50 MiB` and body CTM `>= 0.74` |
| **Compiled Outputs** | `site/**`, `site_en/**`, `dist/combined*.html`, `dist/omni-lm-tutorial.pdf`, `dist/omni-lm-tutorial-en.pdf` | Derived build outputs | Never hand-edit; keep `combined*.html` untracked; commit release PDFs with `/SourceDigest`, `/HTMLInputSHA256`, and `/BuildDate` |

### 1.3 Frequent Build & Verification Commands

Run all commands from the repository root using `.venv` (which locks only six zero-GPU dependencies):

```bash
# 1. Run quickstart demo, Chapter 0 math exercises, and unit tests
.venv/bin/python -m codes.chapters.ch00.quickstart_demo
.venv/bin/python -m codes.chapters.ch00.chapter00_exercises
.venv/bin/python -m unittest discover -s tests -v

# 2. Generate figures and synchronize chapter anchors
.venv/bin/python scripts/make_quant_part1.py
.venv/bin/python scripts/chapter_anchors.py --write

# 3. Build static course site and offline MathJax tagged A4 PDF
.venv/bin/python scripts/build_site.py
.venv/bin/python scripts/build_pdf.py --build-date 2026-12-07

# 4. Run style linter, figure/report verifier, bilingual publication gates, and full portable CI
.venv/bin/python scripts/style_lint.py --strict
.venv/bin/python scripts/portable_figure_report_checks.py
.venv/bin/python scripts/quality_check.py
.venv/bin/python scripts/quality_check_en.py
.venv/bin/python scripts/run_portable_ci.py
```

## 2. Rule Priority, Single-Source Ownership & Change Boundaries

### 2.1 Three Non-Negotiable Hard Constraints

- **System security and data integrity**: Never execute unauthorized or destructive operations, overwrite existing user work, or corrupt Git history.
- **Task scope and factual honesty**: Never fabricate facts, equations, benchmark scores, URLs, or arXiv IDs to fill tables or smooth prose; mark undisclosed hyperparameters explicitly.
- **Factual and mathematical accuracy**: Every citation must map to a verified primary source. Never insert any of the six denylisted erroneous arXiv IDs (`2409.15258`, `2502.03613`, `2502.17515`, `2309.06824`, `2310.17577`, `2406.14606`) or the three retired fabricated acronyms (`AudioSafe`, `SafetyBench-Audio`, `LongAudioBench`).

Once these three hard constraints hold, quality trade-offs follow strict precedence: **1. Primary-source reliability & reproducibility -> 2. Reader comprehension & natural teaching narrative -> 3. Cross-chapter consistency & synced build outputs -> 4. Layout & local polish**.

### 2.2 Single Source of Truth (SSOT) Anti-Duplication Rules

- **Unique chapter ownership for models, algorithms, and benchmarks**: Each flagship model (e.g., `Mimi` in Ch. 3, `Qwen3/3.5-Omni` in Ch. 4, `Moshi/PersonaPlex/MiniCPM-o 4.5` in Ch. 9, `Gander` in Ch. 10, `Audio Flamingo 3/Step-Audio-R1` in Ch. 7, `Meta SAM Audio` in Ch. 8, `VibeVoice/VoxCPM2/DIFFA-2` in Ch. 15), core algorithm family (audio RL derivations reside exclusively in Ch. 11 and Appendix C `§21.1`; Ch. 6/7/9 never preempt RL derivations), and benchmark matrix (exclusively in Ch. 13) receives **full anatomical coverage only in its owning chapter**. Other chapters give at most 1–3 comparative sentences plus a cross-reference `[see Chapter X, §X.Y]`.
- **Zero Prior-Use-Before-Definition (Zero-PUBD)**: When Chapters 3, 5, 8, or 9 first mention an evaluation metric, they must include a five-line "minimal operational metric box" pointing to Chapter 13; never leak Gate 3 mathematics into Chapter 0.
- **Zero-placeholder releases**: Released Markdown, HTML, and PDF files must never contain placeholders such as `TODO`, `TBD`, or `FIXME`.

## 3. Four Audio Evaluation Red Lines & Eight-Element Reporting Standard

Every quantitative metric in prose or tables must disclose eight elements—dataset and split, acoustic conditions, algorithm and causal/lookahead setup, exact metric definition and direction, like-for-like baseline, statistical aggregation and seeds, compute/latency context, and primary source—while obeying four audio evaluation red lines:

1. **Never compare absolute MOS scores across separate listening panels** (restrict comparisons to same-panel blind tests, CMOS, MUSHRA, or confidence intervals);
2. **Proxy metrics (UTMOS, FAD, Whisper/Audio-LLM judges) never substitute for human blind listening** (always distinguish `SIM-o` from `SIM-r` and account for Whisper text-normalization traps);
3. **Strictly separate `streaming`, `strictly causal`, and measured real-time operation** (specify lookahead frames, hardware SKU, concurrency, and `RTF` normalized by **incremental frame-hop duration**);
4. **Mandatory artifact probe checks** (denoising, quantization, and low-bitrate codecs must be checked simultaneously for paralinguistic, tonal, and high-frequency fricative degradation).

## 4. Five-Step Deep Math Protocol, Global Notation (`N1–N9`) & Style Charter

- **Five-step derivation protocol**: (1) physical or information-theoretic intuition ($\le 120$ Chinese characters / $\le 75$ English words, zero undefined symbols) -> (2) minimal 1D/2D hand-worked toy example -> (3) zero-skip `aligned` derivation with limiting-case sanity check -> (4) guided walkthrough of the companion figure -> (5) one-sentence falsifiable failure boundary.
- **Global notation standard `N1–N9`** (detailed in Appendix A, `19_appendix-symbols-math.md`):
  - `N1`: waveform sample $n$ ($f_s$), STFT $[k,\ell]$, discrete token step $t$ ($f_r$), codebook level $q\in\{1,\dots,Q\}$, text index $i$, RNN-T label $u$;
  - `N2`: continuous flow time $\tau\in[0,1]$ (endpoints $\tau_{\mathrm{src}},\tau_{\mathrm{dst}}$), delay offset $\Delta$;
  - `N3`: vector $\mathbf{h}_t$, matrix $\mathbf{W}$, Mel spectrogram $\mathbf{M}_{\mathrm{mel}}$, binary mask $\mathbf{m}_{\mathrm{bin}}$, codebook centroid $\mathbf{e}_{q,k}$;
  - `N4`: dual-stream superscripts $^{(\mathrm{usr})}, ^{(\mathrm{sys})}$, dual-system superscripts $^{\mathrm{think}}, ^{\mathrm{talk}}$;
  - `N5`: guidance strength $w_{\mathrm{cfg}}$, temperatures $T_{\mathrm{temp}}, T_g$, policy $\pi_\theta$, group-relative advantage $\hat{A}_j$;
  - `N6`: fundamental frequency $f_0$, FOA pressure $W_{\mathrm{FOA}}$, discriminator $\mathcal{D}_\phi$ vs. WER deletions $N_D$;
  - `N7`: decimal `bps/kbps`, binary `MiB/GiB`, `RTF` normalized by frame hop;
  - `N8`: `\mathrm{j}`, `^\top`, `^H`, `\mathbb{E}[\cdot]`, only `$`/`$$` math delimiters, zero CJK punctuation inside TeX;
  - `N9`: cross-repo tensor axis conventions mapped explicitly in Appendix A (e.g., `(B,T,Q)` vs. `(B,Q,T)`).
- **Editorial style & three-layer separation**: Keep prose plain and restrained, referring to "this book / this tutorial". Use leading zeros on decimals, keep paragraphs compact (120–260 Chinese characters; `<= 100` English words, `<= 75` words for single-sentence paragraphs), and eliminate nested parentheticals, skipped-step jump phrases, alarmist imperatives, colloquial slang, and repetitive defensive disclaimers. Never leak Layer 2 (SDK boilerplate and GPU commands) or Layer 3 (raw Git SHAs, unit-test names, internal audit codes) into Layer 1 chapter prose.

## 5. Dual Licensing & Multi-Round Adversarial Convergence

- **Dual licensing**: Original code, scripts, and tests are released under the **MIT License** ([`LICENSE`](LICENSE)); original prose, research handbooks, and figures are released under **CC BY-NC-SA 4.0** ([`LICENSE-DOCS`](LICENSE-DOCS)). Third-party assets (vendored `mathjax-3.2.2/`), real short speech anchors, and `_downloads/` strictly retain their original upstream licenses and are never relicensed.
- **Multi-round adversarial convergence**: Every chapter or book-wide release must pass independent read-only adversarial review and iterate to **`0 P0 / 0 P1`**, passing `style_lint.py --strict`, `portable_figure_report_checks.py`, `quality_check.py`, `quality_check_en.py`, and `run_portable_ci.py` cleanly.
