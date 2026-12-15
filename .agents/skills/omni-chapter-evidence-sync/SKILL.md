---
name: omni-chapter-evidence-sync
description: >-
  Enforces 1:1 Chinese-English chapter parity, cryptographic citation/claim
  ledgers, editorial/notation lint, and anchor/language-bar synchronization.
  Activate when editing chapters, handbooks, citations, arXiv references,
  benchmark tables, equations, or bilingual alignment metadata.
---

# Omni Chapter & Evidence Sync Runbook

Ground truth: **25 + 25** chapters, **8 + 8** Layer-2 handbooks, **84** language-bar docs, **209** H2 sections, **681** `$$` display blocks, **544** `\tag{c-k}` equations, **892** active arXiv IDs (**29** primary + **863** in `paper_readings.tsv`), **92** `claim_readings.json` records, and **176** catalog rows (**88** datasets + **88** benchmarks) / **1,154** benchmark fields.

## 1. 1:1 Bilingual Structural Parity Contracts

Every edit to `chapters/*.md` MUST be mirrored in `chapters_en/*.md` (and `codes/chapters/ch00/research/*.md` <-> `codes/chapters/ch00/research_en/*.md`):

- **Display math (`681`) & tags (`544`)**: maintain exact 1:1 `$$` block counts and monotonic chapter-prefixed `\tag{c-k}` numbering across ZH and EN.
- **H2 sections (`209`) & equation notes (`27`)**: `reports/bilingual_readings.json` tracks BOTH the `209` H2 sections across 33 docs (exact ZH/EN titles, `claim`, `boundary`) AND `27` SHA-256-keyed `display_differences` equation notes across `8` docs. Editing a covered `$$` block invalidates its SHA-256. Note that `reports/bilingual_conditions.tsv` (`1,912` rows) is an archival snapshot from commit `061d576`, NOT a live sync target.
- **EN lab links & TeX CJK**: every EN Markdown link to `assets/readme/lab/lab0*.html` MUST include `?lang=en`; `scripts/pdf_math.js:englishLabels` checks EVERY Han phrase emitted by SRE inside any ZH TeX formula, not only `\text{...}`.
- **Single-chapter budget**: soft target `<= 235 KB`, CI hard ceiling **`250 KB`**.

## 2. Cryptographic Evidence Ledgers

Editing text near citations, claims, or benchmarks invalidates SHA-256 digests or line-span anchors. Update affected ledgers in the same commit:

1. **Active arXiv Set (`reports/reference_titles.json` — exact `892` IDs)**:
   - The active arXiv ID set extracted from ZH (`chapters/` + `research/`) MUST match the EN set AND `reports/reference_titles.json` with zero drift.
   - Never introduce any of the **21** `denylisted_arxiv_ids` or **6** `retired_acronyms` in `scripts/book_manifest.json`.
   - Adding/removing an arXiv ID requires updating BOTH ZH & EN, `reports/reference_titles.json`, and `reports/paper_readings.tsv`.
2. **Claim & Upstream Ledgers (`reports/claim_readings.json` — `92` claims; `reports/upstream_readings.json` — `29` repos / `49` files)**:
   - Each claim record pins `document`, `same_line` (a list of substring tokens), `text_sha256` (a bilingual dict `{"zh": ..., "en": ...}`), and `reading_sha256` (computed via `scripts/review_evidence.py:reading_digest(row)`).
   - Inspect a specific claim with `.venv/bin/python scripts/review_evidence.py --claim <ID>`. `scripts/review_evidence.py --check` validates all four evidence ledgers (`reports/claim_readings.json`, `reports/upstream_readings.json`, `reports/paper_readings.tsv`, and `reports/reference_titles.json`). If you edit a tracked line, verify `same_line` matches uniquely, re-verify against the primary source, and recompute `text_sha256` and `reading_sha256`.
3. **Paper Readings (`reports/paper_readings.tsv` — `863` rows)**:
   - Columns `zh` and `en` pin `path:LINE` or `path:START-END` spans (same logical document, `end - start <= 8`, must contain the base arXiv ID), `source` requires a versioned arXiv URL (`...vN`), `verdict_at_review` in `{supported, limited, contradicted, bibliography}`, `passage` in `{unchanged, edited}`.
   - Inserting/deleting lines above a cited passage shifts line numbers: relocate `zh`/`en` spans in `reports/paper_readings.tsv` and recompute `reading_sha256` via `scripts/paper_readings.py:record_digest(row, spans)`.
   - Never blindly re-hash after changing a factual claim—re-read the cited primary passage first.
4. **Upstreams, Snapshots & Benchmark Catalogs (`176` rows / `1,154` fields)**:
   - Follow [`omni-upstream-and-benchmarks`](../omni-upstream-and-benchmarks/SKILL.md) for `SOURCES.lock.json`, `reports/snapshots/2026-12.json`, `reports/benchmark_sources.json`, `reports/benchmark_followup.tsv`, and the fragile `reports/catalog_readings.tsv` exact-line (`L56–L317`) + exact-raw-text SHA-256 pin on `HB-06`—never shift lines above `L592` in `HB-06` without re-sealing both `catalog_readings.tsv` and `paper_readings.tsv`.

## 3. Editorial, Notation & Markdown Traps

- **Forbidden ZH ML calques** (`tests/test_pedagogical_guardrails.py`): NEVER use `词元`, `分词器`, `屋顶线`, `预填充`, `奖励黑客`, `批大小`, `反义采样`, or `曝光偏差` in ZH chapters or handbooks.
- **Unescaped `|` inside table math**: Markdown splits table cells on raw `|`. Inside `$...$` on any table row, ALWAYS write `\lvert x \rvert`, `\lVert x \rVert`, or `\mid` instead of `|`.
- **Table width ceiling**: strictly **`<= 7` columns** across all 50 ZH/EN chapters.
- **Markdown, MathJax & notation hygiene**:
  - No collapsed blockquote bullet lists; no stray spaces inside HTTP(S) URLs; no raw MathJax text-mode backslash escapes; no Chinese punctuation inside `$`/`$$`; no worked-example clone declarations.
  - Binary memory units (`KiB/MiB/GiB`) vs decimal bitrates (`bps/kbps`) per Appendix A `N7`; no `\ell` layer collision (`N1`); no Layer-2/Layer-3 leaks (raw git SHAs, unit-test names, internal audit IDs) into Layer-1 prose.

## 4. Structural Metadata Sync & Validation Gates

After any heading, exercise anchor, or chapter-list edit, sync anchors and check all 84 bilingual language bars:
```bash
.venv/bin/python scripts/chapter_anchors.py --write
.venv/bin/python scripts/chapter_anchors.py --check
.venv/bin/python scripts/language_bars.py --check
```

Run full editorial, parity, and cryptographic ledger gates:
```bash
# 1. Strict editorial & notation lint (ZH and EN)
.venv/bin/python scripts/style_lint.py --strict chapters codes/chapters/ch00/research codes/chapters/ch00/COVERAGE.md codes/chapters/ch00/THIRD_PARTY.md README.md scripts/README.md codes/chapters/README.md codes/chapters/ch00/upstream/README.md
.venv/bin/python scripts/style_lint.py --strict --en chapters_en codes/chapters/ch00/research_en codes/chapters/ch00/COVERAGE_EN.md codes/chapters/ch00/THIRD_PARTY_EN.md README_EN.md scripts/README_EN.md codes/chapters/README_EN.md codes/chapters/ch00/upstream/README_EN.md

# 2. Cryptographic citation, claim, bilingual & benchmark ledgers
.venv/bin/python scripts/review_evidence.py --check
.venv/bin/python scripts/bilingual_triage.py
.venv/bin/python scripts/review_bilingual.py
.venv/bin/python scripts/benchmark_evidence.py
.venv/bin/python scripts/review_benchmark_cells.py

# 3. Full ZH/EN publication gates & unit tests
.venv/bin/python scripts/quality_check.py
.venv/bin/python scripts/quality_check_en.py
.venv/bin/python -m unittest tests/test_claim_evidence.py tests/test_paper_readings.py tests/test_bilingual_triage.py tests/test_pedagogical_guardrails.py tests/test_benchmark_sources.py tests/test_benchmark_followup.py
```
