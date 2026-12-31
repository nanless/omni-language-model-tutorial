---
name: omni-chapter-evidence-sync
description: >-
  Enforces 1:1 Chinese-English parity across 44+44 chapters (Vol.0-Vol.8),
  38+38 standalone pure-solution workbooks (ex01..ex38, 420 CLI exercises),
  16+16 system-design capstones (exercises/capstones.md), 8+8 Layer-2 handbooks
  (HB-00-HB-07), 1+1 extension page, and 4+4 Layer-4 ecosystem boards; guards
  90 equation prefix namespaces, v3 SSOT schemas (symbols, glossary, counts,
  datasets/benchmarks, exercise registry, arXiv allowlist), native-English prose
  lint (scripts/prose_lint_en.py), cryptographic citation/claim ledgers, Wave-0
  fact guards (N-01..N-03), and anchor/language-bar sync. Activate when editing
  chapters, handbooks, exercise workbooks, citations, arXiv references,
  benchmark tables, equations, or bilingual alignment metadata. Do not use for
  matplotlib figure rendering, zero-GPU kernel authoring, or full site/PDF
  release pipelines.
---

# Omni Chapter & Evidence Sync Runbook

Ground truth (`schema/counts_ssot.json` + `scripts/book_manifest.json`, `edition_cutoff_date: "2026-12-25"`, `v3_architecture.active = true`, `workflow_stage = "bilingual_release"`):
- **9-volume architecture (`1+8`: `Vol.0`–`Vol.8`)**: **44 + 44** bilingual chapters (`00_overview`, `00a`, `00b`, `00c`, `01..37`, `38..40` Appendices A/B/C), **38 + 38** standalone pure-solution workbooks (`exercises/ex01..ex38*.md` & `exercises_en/ex01..ex38*.md`, exact **420** CLI exercises), **16 + 16** standalone system-design capstones (`exercises/capstones.md` & `exercises_en/capstones.md`, `CAP-01..16` + 12 backward-compatible `legacy-cap-XX` anchors), **8 + 8** Layer-2 handbooks (`HB-00`–`HB-07` preserving physical filenames under `codes/chapters/ch00/research{,_en}/`), **1 + 1** extension page (`docs/extensions/clinical-neuro-scientific-acoustics{,_EN}.md`), and **4 + 4** Layer-4 ecosystem boards (`ecosystem/{README,pricing-and-tco,quarterly-selection,sunset-calendar}{,_EN}.md`).
- **Math, SSOT & visual/evidence inventory**: **90** equation prefix namespaces (`0, 0a..0c, 1..37, A/B/C, S1..S38, H0..H7`), `schema/symbols_ssot.json` (**137** symbols + **30** red-team locked collision rules), `schema/glossary_ssot.json` (**151** terms + `avoid_en_global`), `schema/architectures_ssot.json` (**59** exhibits / **12** tracks), `schema/counts_ssot.json` (`scripts/sync_counts_ssot.py`), `schema/arxiv_verified_allowlist.json` (**898** verified arXiv IDs via `scripts/verify_arxiv_ids.py`), `schema/datasets_benchmarks_ssot.json` (**269** active = **144** corpora + **125** active benchmarks + `B46` retracted tombstone), `docs/beginner_qa.json` (96 questions), `docs/maintainers/denylist-and-governance.md`, **169 + 169** self-drawn PNG figures + **145 + 145** bilingual SVGs (45 pedagogical + 47 architecture + 53 v3 native bilingual) + **87** compliant paper figures (`figures/papers/MANIFEST.json`), `reports/reference_titles.json`, `reports/paper_readings.tsv`, and `reports/claim_readings.json`.
- **Default strict gates**: `scripts/quality_check{,_en}.py` enable `--strict-deep-links` (`default=True`) and `scripts/prose_lint_en.py` enables `--strict-fragments` (`default=True`; pass `--no-strict-*` for audit-only diagnostics).

## 1. Bilingual Sync on main (bilingual_release Baseline & Optional zh_rewrite Mode)

Following the `v3.0.0` (S3) release, the repository operates in single-`main` bilingual maintenance mode (`workflow_stage = "bilingual_release"`), with `zh_rewrite` / `--profile zh-dev` retained only as an optional local temporary mode (`scripts/run_portable_ci.py --profile zh-dev | ci-headless | full-release`):

- **Optional local Chinese-first mode (`zh_rewrite` / `--profile zh-dev`)**: edit `chapters/*.md`, `exercises/*.md`, `codes/chapters/ch00/research/*.md`, `ecosystem/*.md`, and `docs/extensions/*.md` cleanly without blocking on immediate 1:1 EN mirroring (`scripts/bilingual_triage.py`, `scripts/review_bilingual.py`, and EN strict parity gates are deferred until mirroring to EN). Preserve factual fidelity via `scripts/audit_fact_preservation.py --baseline-ref HEAD --mode check` (MUST pass `--baseline-ref HEAD --mode check` to enable per-chapter number+unit diffing and Formula Diff Guard) plus Wave-0 guards (`scripts/verify_arxiv_ids.py --check`, `scripts/sync_counts_ssot.py --check`, `scripts/audit_arithmetic_consistency.py --strict`), `scripts/style_lint.py --strict`, and `edition_cutoff_date: "2026-12-25"` cross-file consistency.
- **Default `main` bilingual maintenance baseline (`bilingual_release` / `--profile ci-headless | full-release`)**: mirror every Chinese change into `chapters_en/*.md`, `exercises_en/*.md`, `codes/chapters/ch00/research_en/*.md`, `ecosystem/*_EN.md`, and `docs/extensions/*_EN.md`, maintaining full 1:1 bilingual parity:
  - **Display math & 90 equation namespaces**: maintain exact 1:1 `$$` block counts and monotonic chapter/handbook/solution-prefixed `\tag{<ns>-k}` numbering across all **90** namespaces (`0, 0a..0c, 1..37, A/B/C, S1..S38, H0..H7`; enforced by `scripts/quality_check{,_en}.py`).
  - **H2 sections & equation notes**: `reports/bilingual_readings.json` tracks H2 section parity and SHA-256-keyed `display_differences` notes—whenever you add, remove, or rename an H2 heading in ANY chapter or `HB-00`–`HB-07` handbook, update `reports/bilingual_readings.json` in lockstep; `reports/bilingual_conditions.tsv` is an archival snapshot and NOT a live sync target.
  - **EN interactive tool links, cross-language link guard & TeX CJK**: every EN Markdown link to any of the **18** offline browser HTML files (**14** active bilingual tools incl. `assets/readme/lab/sim21_token_packing_mask_formats.html`, plus **4** `< 1.5 KB` fused redirect shells `sim02/sim14/sim18/sim19`) MUST include `?lang=en`; `scripts/quality_check_en.py:check_en_cross_language_links()` hard-blocks English prose from linking non-`_EN` Chinese pages; and `scripts/pdf_math.js:englishLabels` checks EVERY Han phrase emitted by SRE inside any ZH TeX formula, not only `\text{...}`.
- **Single-chapter budget & no hardcoded PDF page counts**: soft target `<= 235 KB`, CI hard ceiling **`250 KB`**; visible prose follows zero-Emoji Chinese semantic callout prefixes and `<details data-pdf-mode="open-compact">` for long proofs. **Never hardcode exact current PDF page counts in PDF-compiled `chapters/*.md` or `chapters_en/*.md` prose** (page numbers drift across typesetting rebuilds and belong only in release notes, `dist/PDF_MANIFEST.json`, or the PDF's generated TOC).
- **Cross-skill boundary**: cross-project tutorial architecture design and 10-dimension / 50-point pedagogical quality reviews belong to `tutorial-design-and-pedagogy` (this runbook governs Omni-repo evidence sync, bilingual parity, and lint gates only).

## 2. Evidence Ledgers & Wave-0 Fact Guards

Hard invariants ALWAYS enforced across all profiles: allowlist-only arXiv IDs & zero denylisted IDs / retired acronyms (Guard N-01 `scripts/verify_arxiv_ids.py --check`; full scan scope & counts in [`omni-release-and-ci`](../omni-release-and-ci/SKILL.md)), unique-key count conservation & 21-file `reports/` red line (Guard N-02 `scripts/sync_counts_ssot.py --check`), table/audio arithmetic closure plus `check_thinker_talker_ratios()` auto-recomputation (Thinker:Talker `Vol.1–5 >= 20:1`, measured `25.35:1` ZH / `23.60:1` EN; RL `Ch25–26 >= 95%`, measured `97.0%`; `Ch26 §26.5 <= 8%`) via Guard N-03 (`scripts/audit_arithmetic_consistency.py --strict`), valid upstream SHAs (`codes/chapters/ch00/SOURCES.lock.json`, **278** repos), consistent `edition_cutoff_date: "2026-12-25"`, and zero silent factual loss verified by `scripts/audit_fact_preservation.py`.

1. **Active arXiv Set (`schema/arxiv_verified_allowlist.json` & `reports/reference_titles.json`)**:
   - Never introduce any denylisted arXiv ID or retired acronym enforced by Guard N-01 (see [`omni-release-and-ci`](../omni-release-and-ci/SKILL.md) for the live allowlist/denylist contract).
   - Adding/removing an arXiv ID updates `schema/arxiv_verified_allowlist.json` (verified against primary source), `reports/reference_titles.json`, and `reports/paper_readings.tsv`, and passes `scripts/verify_arxiv_ids.py --check`.
2. **Claim & Upstream Ledgers (`reports/claim_readings.json` & `reports/upstream_readings.json`)**:
   - In optional `zh-dev` (`zh_rewrite`) local mode, prose edits are guarded semantically via `scripts/audit_fact_preservation.py`.
   - On the default `main` `bilingual_release` baseline (and before release), re-verify any modified claim against its primary source (`scripts/review_evidence.py --claim <ID>`) and run `scripts/review_evidence.py --check`.
3. **Paper Readings (`reports/paper_readings.tsv`) & Line Relocation**:
   - When prose edits shift line spans without changing cited facts, relocate spans at the release barrier with `scripts/relocate_evidence_lines.py` (`--check` / `--dry-run` / `--apply` / `--backup` / `--rename-map <map.json>` / `--cross-file`).
   - Fail-closed contract: `scripts/relocate_evidence_lines.py` aborts on zero matches, `>= 2` ambiguous matches, or altered factual text (never blindly re-hash changed claims—re-verify the primary source first).
4. **Upstreams, Snapshots & Benchmark Catalogs**:
   - Follow [`omni-upstream-and-benchmarks`](../omni-upstream-and-benchmarks/SKILL.md) for `SOURCES.lock.json` (278 repos), `schema/datasets_benchmarks_ssot.json` (269 active + `B46` tombstone), `reports/snapshots/2026-12.json`, `reports/benchmark_sources.json`, `reports/benchmark_followup.tsv`, and key-anchored `HB-06` verification.

## 3. Editorial, Notation & Markdown Traps

- **Hard CI failures vs. soft style telemetry (`scripts/style_lint.py`)**:
  - **Hard failures under `--strict` (exit code `1`)**: `250 KB` chapter bloat cap, TeX CJK punctuation, **21** manifest `denylisted_arxiv_ids` (+**3** historical permanently banned enforced by Guard N-01), 6 `retired_acronyms`, 40-char raw Git SHAs, `#sec-u-*` auto-hash links, raw Python matrices, Layer-3 harness leaks, `TODO/TBD` placeholders, legacy chapter-count refs, Appendix A notation rules `N1/N5/N6/N7/N8`, `details_numbered_equation_tag` (forbids `\tag{...}` inside `<details>` blocks), `p3_retired_symbol` (forbids `H_{\mathrm{kv}}`, `H_q`, `d_h`, `M_{\mathrm{KV}}`, `B_{\mathrm{rope}}`, `T_{\mathrm{hop}}`, `T_{\mathrm{win}}`, and `C_L/C_M/C_R` outside Appendix A), G7 sunset-API production-table blocks (auto-exempting lines inside `<details>` blocks and lines explicitly tagged `sunset` / `deprecated` / `shutdown` / `已停服` / `历史归档`), and anti-dump ceilings (`extreme_para_bloat`: `> 1,200` ZH chars / `> 360` EN words; `extreme_paren_bloat`: `> 360` chars; `citation_dump_wall`: `>= 8` unique arXiv IDs or `>= 7` years in `> 300` chars).
  - **Soft warnings (telemetry only; opt-in fail via `--fail-on-soft` / `--max-soft-warnings`)**: calibrated beginner-friendly prose target bands are ZH `200–520` chars (`long_para` `> 580`), EN `60–155` words (`long_para` `> 175`, single-sentence `> 110`), parentheticals (`long_paren` `> 120` chars—expand complex explanations into standalone prose sentences), moderate `survey_wall` (`>= 5` unique arXiv IDs or `>= 4` years in `> 300` chars), `nested_paren`, `speedrun`, `alarmist`, and `slang`.
- **Forbidden ZH ML calques** (`tests/test_pedagogical_guardrails.py`): NEVER use `词元`, `分词器`, `屋顶线`, `预填充`, `奖励黑客`, `批大小`, `反义采样`, or `曝光偏差` in ZH chapters or handbooks.
- **Unescaped `|` inside table math**: Markdown splits table cells on raw `|`. Inside `$...$` on any table row, ALWAYS write `\lvert x \rvert`, `\lVert x \rVert`, or `\mid` instead of `|`.
- **Table width ceiling**: strictly **`<= 7` columns** across all 88 ZH/EN chapters (`44 + 44`).
- **Markdown, MathJax & notation hygiene**:
  - No collapsed blockquote bullet lists; no stray spaces inside HTTP(S) URLs; no raw MathJax text-mode backslash escapes; no Chinese punctuation inside `$`/`$$`; no worked-example clone declarations.
  - Binary memory units (`KiB/MiB/GiB`) vs decimal bitrates (`bps/kbps`) per Appendix A `N7`; no `\ell` layer collision (`N1`); no Layer-2/Layer-3 leaks (raw git SHAs, unit-test names, internal audit IDs) into Layer-1 prose.

## 3b. v3 Bilingual SSOT Schemas & Native-English Prose Lint

- **Bilingual SSOT JSON schemas & sync validators (`scripts/sync_ssot_artifacts.py --check` & `scripts/sync_counts_ssot.py --check`)**:
  - `schema/symbols_ssot.json`: **137** canonical notation entries + **30** red-team locked collision rules (`red_team_required_ids`) + 12 Tier-C local-scope disambiguations, aligned with global rules `N1`–`N9` and `chapters/38_appendix-symbols-math.md`.
  - `schema/glossary_ssot.json`: **151** bilingual terms (`001`–`151`, synced with `docs/glossary.md`) + `avoid_en_global` + per-term `avoid_en`.
  - `schema/counts_ssot.json`: live disk-verified inventory across documents, figures, audio, interactive tools, micro-toys/workshops, upstreams/benchmarks, exercises, and the exact 21-file `reports/` red line.
  - `docs/beginner_qa.json`: **96** bilingual Q&A entries verified for valid target hrefs, aliases, and interactive lab/sim IDs.
  - Always run `.venv/bin/python scripts/sync_ssot_artifacts.py --check && .venv/bin/python scripts/sync_counts_ssot.py --check` after editing any SSOT schema, glossary term, or Q&A target.
- **Native-English Prose Lint (`scripts/prose_lint_en.py`)**:
  - Full CI scope covers **99** English Markdown files via `--strict --files`: **44** `chapters_en/*.md` + **8** `codes/chapters/ch00/research_en/*.md` + **38** `exercises_en/ex*.md` + `exercises_en/capstones.md` + `exercises_en/README.md` + **4** `ecosystem/*_EN.md` + **2** `docs/extensions/*_EN.md` + root `README_EN.md`. Note that `--all-en` alone expands **98** files (omitting root `README_EN.md`); pass explicit `--files ... README_EN.md` (as below) to match CI's 99-file scope.
  - Enforced rules: **`--strict-fragments` enabled by default (`default=True`)** to hard-fail standalone `Where ...` sentence fragments (pass `--no-strict-fragments` for audit-only diagnostics), **zero CJK character leaks** (exempting the standard top bilingual language switcher), **zero circled numerals `①–⑩`**, **zero fullwidth CJK punctuation**, **Chinglish / mechanical boilerplate blacklist**, **floating-point machine-zero artifacts**, and **overly long sentences** (`>= 60` words default) plus callout density & 4-column symbol table checks.

## 4. Structural Metadata Sync & Validation Gates

After any heading, exercise anchor, glossary, or chapter-list edit, sync anchors and check bilingual language bars, glossary, and v3 SSOT schemas:
```bash
.venv/bin/python scripts/chapter_anchors.py --write
.venv/bin/python scripts/chapter_anchors.py --check
.venv/bin/python scripts/language_bars.py --check
.venv/bin/python scripts/sync_glossary.py --check
.venv/bin/python scripts/sync_ssot_artifacts.py --check
.venv/bin/python scripts/sync_counts_ssot.py --check
```

Run full editorial, Wave-0, parity, and cryptographic ledger gates:
```bash
# 1. Wave-0 zero-hallucination guards (N-01..N-03)
.venv/bin/python scripts/verify_arxiv_ids.py --check
.venv/bin/python scripts/sync_counts_ssot.py --check
.venv/bin/python scripts/audit_arithmetic_consistency.py --strict

# 2. Strict editorial, notation & native-English prose lint (ZH and EN, matching run_portable_ci.py target lists)
.venv/bin/python scripts/style_lint.py --strict chapters exercises codes/chapters/ch00/research codes/chapters/ch00/COVERAGE.md codes/chapters/ch00/THIRD_PARTY.md README.md scripts/README.md codes/chapters/README.md codes/chapters/ch00/upstream/README.md codes/kernels/README.md codes/recipes/README.md ecosystem/README.md ecosystem/pricing-and-tco.md ecosystem/quarterly-selection.md ecosystem/sunset-calendar.md docs/extensions/README.md docs/extensions/clinical-neuro-scientific-acoustics.md
.venv/bin/python scripts/style_lint.py --strict --en chapters_en exercises_en codes/chapters/ch00/research_en codes/chapters/ch00/COVERAGE_EN.md codes/chapters/ch00/THIRD_PARTY_EN.md README_EN.md scripts/README_EN.md codes/chapters/README_EN.md codes/chapters/ch00/upstream/README_EN.md codes/kernels/README_EN.md codes/recipes/README_EN.md ecosystem/README_EN.md ecosystem/pricing-and-tco_EN.md ecosystem/quarterly-selection_EN.md ecosystem/sunset-calendar_EN.md docs/extensions/README_EN.md docs/extensions/clinical-neuro-scientific-acoustics_EN.md
.venv/bin/python scripts/prose_lint_en.py --strict --files chapters_en/*.md codes/chapters/ch00/research_en/*.md exercises_en/*.md ecosystem/*_EN.md docs/extensions/*_EN.md README_EN.md

# 3. Cryptographic citation, claim, line-relocation, bilingual & benchmark ledgers
.venv/bin/python scripts/relocate_evidence_lines.py --check
.venv/bin/python scripts/review_evidence.py --check
.venv/bin/python scripts/bilingual_triage.py
.venv/bin/python scripts/review_bilingual.py
.venv/bin/python scripts/benchmark_evidence.py
.venv/bin/python scripts/review_benchmark_cells.py

# 4. Semantic fact preservation (MUST pass --baseline-ref HEAD --mode check)
.venv/bin/python scripts/audit_fact_preservation.py --baseline-ref HEAD --mode check

# 5. Full ZH/EN publication gates (default --strict-deep-links) & unit tests
.venv/bin/python scripts/quality_check.py
.venv/bin/python scripts/quality_check_en.py
.venv/bin/python -m unittest tests/test_claim_evidence.py tests/test_paper_readings.py tests/test_relocate_evidence_lines.py tests/test_style_lint_thresholds.py tests/test_v2_ssot_and_lint.py tests/test_v3_fact_guards.py tests/test_bilingual_triage.py tests/test_pedagogical_guardrails.py tests/test_benchmark_sources.py tests/test_benchmark_followup.py
```

## 5. Equation Sub-Tags (`\tag{<ns>-ka}`) & Audio Provenance

- **Alphanumeric Equation Sub-Tags**: Optional single-letter suffixes (`\tag{4-27a}`) are supported across all 90 namespaces when inserting an equation between existing numbered tags without shifting downstream cross-references; `quality_check{,_en}.py` enforces consecutive monotonicity (`4-27 -> 4-27a -> 4-28`) and `build_site.py` emits `id="eq-4-27a"`.
- **Real Human Speech Anchors, Audio Pack v2 & Real-Bench Opus Provenance**: Inline `.wav` links under `assets/audio/real_voice/` must belong to `assets/audio/real_voice/MANIFEST.json` (CC0 / Public Domain Mark 1.0) and keep 1:1 ZH/EN `.audio-sample` parity; Audio Pack v2 clips MUST declare honest `provenance_tier` in `assets/audio/v2/MANIFEST_V2.json` and pass `scripts/audit_audio_v2.py`; real-world benchmark Opus clips under `assets/audio/real_bench/` MUST belong to `assets/audio/real_bench/MANIFEST_REAL.json` and pass `scripts/audit_audio_real_bench.py` (never masquerade synthesized demos as human recordings).
