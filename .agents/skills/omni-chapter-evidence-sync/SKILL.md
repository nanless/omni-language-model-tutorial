---
name: omni-chapter-evidence-sync
description: >-
  Enforces 1:1 Chinese-English chapter parity, cryptographic citation/claim
  ledgers, editorial/notation lint, and anchor/language-bar synchronization.
  Activate when editing chapters, handbooks, citations, arXiv references,
  benchmark tables, equations, or bilingual alignment metadata.
---

# Omni Chapter & Evidence Sync Runbook

Ground truth: **25 + 25** chapters, **8 + 8** Layer-2 handbooks, **84** language-bar docs, **209** H2 sections, **681** `$$` display blocks, **544** `\tag{c-k}` equations, **869** active arXiv IDs (**29** primary + **840** in `paper_readings.tsv`), **92** `claim_readings.json` records, and **176** catalog rows (**88** datasets + **88** benchmarks) / **1,154** benchmark fields.

## 1. 1:1 Bilingual Structural Parity Contracts

Every edit to `chapters/*.md` MUST be mirrored in `chapters_en/*.md` (and `codes/chapters/ch00/research/*.md` <-> `codes/chapters/ch00/research_en/*.md`):
- **Display math (`681`) & tags (`544`)**: maintain exact 1:1 `$$` block counts and monotonic chapter-prefixed `\tag{c-k}` numbering across ZH and EN.
- **H2 sections (`209`)**: tracked in `reports/bilingual_readings.json` (plus `reports/bilingual_conditions.tsv`). Adding, splitting, or renaming an H2 requires updating both editions and `reports/bilingual_readings.json`.
- **EN lab links & TeX CJK**: every EN Markdown link to `assets/readme/lab/lab0*.html` MUST include `?lang=en`; every ZH `\text{...}` containing CJK inside math MUST be registered in `scripts/pdf_math.js`.
- **Single-chapter budget**: soft target `<= 235 KB`, CI hard ceiling **`250 KB`**.

## 2. Cryptographic Evidence Ledgers

Editing text near citations, claims, or benchmarks invalidates SHA-256 digests or line-span anchors. Update affected ledgers in the same commit:

1. **Active arXiv Set (`reports/reference_titles.json` — exact `869` IDs)**:
   - The active arXiv ID set extracted from ZH (`chapters/` + `research/`) MUST match the EN set AND `reports/reference_titles.json` with zero drift.
   - Never introduce any of the **21** `denylisted_arxiv_ids` or **6** `retired_acronyms` in `scripts/book_manifest.json`.
   - Adding/removing an arXiv ID requires updating BOTH ZH & EN, `reports/reference_titles.json`, and `reports/paper_readings.tsv`.
2. **Claim Ledger (`reports/claim_readings.json` — `92` claims)**:
   - Each record pins `document`, `same_line` substring anchor, `text_sha256` (exact line/passage hash), and `reading_sha256` (review digest).
   - Inspect a specific claim with `.venv/bin/python scripts/review_evidence.py --claim <ID>`. If you edit a tracked line, verify `same_line` matches uniquely, re-verify the claim against the primary source, and recompute `text_sha256` and `reading_sha256`.
3. **Paper Readings (`reports/paper_readings.tsv` — `840` rows)**:
   - Columns `zh` and `en` pin `path:LINE` or `path:START-END` spans (same logical document, `end - start <= 8`, must contain the base arXiv ID), `source` requires a versioned arXiv URL (`...vN`), `verdict_at_review` in `{supported, limited, contradicted, bibliography}`, `passage` in `{unchanged, edited}`.
   - Inserting/deleting lines above a cited passage shifts line numbers: relocate `zh`/`en` spans in `reports/paper_readings.tsv` and recompute `reading_sha256` via `scripts/paper_readings.py:record_digest(row, spans)`.
   - Never blindly re-hash after changing a factual claim—re-read the cited primary passage first.
4. **Benchmark & Catalog Ledgers (`176` rows / `1,154` fields)**:
   - Keep `reports/benchmark_sources.json`, `reports/benchmark_followup.tsv`, and `reports/catalog_readings.tsv` synchronized with Ch. 14 SOTA tables and `HB-06` (inspect single cells with `benchmark_evidence.py --pointer` or `review_benchmark_cells.py --catalog D11`).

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
