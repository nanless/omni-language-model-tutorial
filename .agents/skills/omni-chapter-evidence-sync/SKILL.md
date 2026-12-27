---
name: omni-chapter-evidence-sync
description: >-
  Enforces 1:1 Chinese-English chapter parity, 23+23 standalone exercise
  workbooks (exercises{,_en}/), v2 SSOT schemas (schema/{symbols,glossary}_ssot.json
  via scripts/sync_ssot_artifacts.py), native-English prose lint
  (scripts/prose_lint_en.py), cryptographic citation/claim ledgers,
  editorial/notation lint, and anchor/language-bar synchronization. Activate
  when editing chapters, handbooks, exercise workbooks, citations, arXiv
  references, benchmark tables, equations, or bilingual alignment metadata. Do
  not use for matplotlib figure rendering, zero-GPU kernel authoring, or full
  site/PDF release pipelines.
---

# Omni Chapter & Evidence Sync Runbook

Ground truth: **26 + 26** chapters, **8 + 8** Layer-2 handbooks (`HB-00`–`HB-07`), **23 + 23** standalone exercise workbooks (`exercises/` & `exercises_en/`, 332 chapter exercises + 6 Appendix C checks = 338 CLI exercises, plus **12** standalone `CAP-XX` system-design capstones `CAP-03/04/05/06/07/09/10/11/13/14/15/19` counted separately), **169 + 169** PNG figures + **92 + 92** bilingual SVGs (**45** pedagogical + **47** native architecture `svg_arch_*.svg` under `figures/svg/*.svg` & `figures_en/svg/*.svg`), **140** language-bar docs (**70** bilingual pairs), `schema/symbols_ssot.json` (113 symbols + 18 red-team locked collision rules), `schema/glossary_ssot.json` (151 terms + `avoid_en_global`), `schema/architectures_ssot.json` (59 exhibits / 12 tracks), `docs/beginner_qa.json` (96 questions), `docs/maintainers/denylist-and-governance.md`, `edition_cutoff_date: "2026-12-25"` (single source of truth in `scripts/book_manifest.json`), **441** single-numbered `\tag{c-k}` + 3 grouped Ch. 15 = **444** total chapter-prose `\tag` equations (`min_equations: 420`; `bilingual_triage`: `205` H2 sections, `463` display blocks, `272` tables), **831** active arXiv IDs (`reports/reference_titles.json` & `802` `reports/paper_readings.tsv` rows), **92** `claim_readings.json` records, and **176** catalog rows (**88** datasets + **88** benchmarks) / **1,211** benchmark fields. Default strict gates: `scripts/quality_check{,_en}.py` enable `--strict-deep-links` (`default=True`) and `scripts/prose_lint_en.py` enables `--strict-fragments` (`default=True`; pass `--no-strict-*` for diagnostics).

## 1. Two-Phase Bilingual Sync (`zh_rewrite` vs `bilingual_release`)

Bilingual synchronization follows two explicit workflow stages tracked by `workflow_stage` (`"zh_rewrite" | "bilingual_release"`) and `scripts/run_portable_ci.py --profile zh-dev | full-release`:

- **Phase A (`zh_rewrite` / `--profile zh-dev`)**: edit `chapters/*.md` and `codes/chapters/ch00/research/*.md` cleanly without blocking on immediate 1:1 EN mirroring (`scripts/bilingual_triage.py`, `scripts/review_bilingual.py`, and EN strict parity gates are deferred to Phase B). Preserve factual fidelity via `scripts/audit_fact_preservation.py --baseline-ref HEAD --mode check` (MUST pass `--baseline-ref HEAD --mode check` to enable per-chapter number+unit diffing and Formula Diff Guard; omitting `--baseline-ref` skips Section `[C]` baseline diffing) plus `scripts/style_lint.py --strict` and `edition_cutoff_date: "2026-12-25"` cross-file consistency.
- **Phase B (`bilingual_release` / `--profile full-release`)**: mirror every `chapters/*.md` change into `chapters_en/*.md` (and `codes/chapters/ch00/research/*.md` <-> `codes/chapters/ch00/research_en/*.md`), restoring full 1:1 bilingual parity:
  - **Display math & monotonic `\tag{c-k}`**: maintain exact 1:1 `$$` block counts and monotonic chapter-prefixed `\tag{c-k}` numbering across ZH and EN (currently **441** single-numbered `\tag{c-k}` + 3 grouped Ch. 15 = **444** total chapter-prose `\tag` equations; `scripts/book_manifest.json:quality_floors.min_equations: 420` is active and strictly enforced by `scripts/quality_check{,_en}.py`).
  - **H2 sections & equation notes**: `reports/bilingual_readings.json` tracks H2 section parity and SHA-256-keyed `display_differences` notes—whenever you add, remove, or rename an H2 heading in ANY chapter or `HB-00`–`HB-07` handbook (e.g., `HB-05` `codes/chapters/ch00/research{,_en}/05_exercises_audio_and_labs.md`), you MUST update `reports/bilingual_readings.json` in lockstep; `reports/bilingual_conditions.tsv` (`1,912` rows, archival snapshot from commit `f81f88c4`) is NOT a live sync target.
  - **EN interactive tool links & TeX CJK**: every EN Markdown link to any of the **17** offline interactive tools (`assets/readme/lab/lab0*.html` and `assets/readme/lab/sim*.html`, incl. `sim17_audio_reasoning_sarcasm.html`, `sim18_duplex_timeline_microscope.html`, `sim19_serving_rl_step_sandbox.html`) MUST include `?lang=en`; `scripts/pdf_math.js:englishLabels` checks EVERY Han phrase emitted by SRE inside any ZH TeX formula, not only `\text{...}`.
- **Single-chapter budget & no hardcoded PDF page counts**: soft target `<= 235 KB`, CI hard ceiling **`250 KB`**; visible prose follows zero-Emoji Chinese semantic callout prefixes and `<details data-pdf-mode="open-compact">` for long proofs. **Never hardcode exact current PDF page counts in PDF-compiled `chapters/*.md` or `chapters_en/*.md` prose** (page numbers drift across typesetting rebuilds and belong only in release notes, README summaries, or the PDF's generated TOC).
- **Cross-skill boundary**: cross-project tutorial architecture design and 10-dimension / 50-point pedagogical quality reviews belong to `tutorial-design-and-pedagogy` (this runbook governs Omni-repo evidence sync, bilingual parity, and lint gates only).

## 2. Evidence Ledgers (De-Line-Numbered in Phase A, Full Re-Pin in Phase B)

Hard invariants ALWAYS enforced across both stages: zero `denylisted_arxiv_ids` (**21** in `scripts/book_manifest.json`), zero `retired_acronyms` (**6**), valid upstream SHAs (`codes/chapters/ch00/SOURCES.lock.json`), authoritative arXiv titles (`reports/reference_titles.json`), consistent `edition_cutoff_date: "2026-12-25"`, and zero silent factual loss verified by `audit_fact_preservation.py`.

1. **Active arXiv Set (`reports/reference_titles.json`)**:
   - Never introduce any of the **21** `denylisted_arxiv_ids` or **6** `retired_acronyms` in `scripts/book_manifest.json`.
   - Adding/removing an arXiv ID updates `reports/reference_titles.json` and `reports/paper_readings.tsv` (and mirrors ZH/EN in Phase B).
2. **Claim & Upstream Ledgers (`reports/claim_readings.json` — `92` claims; `reports/upstream_readings.json` — `29` repos / `49` files)**:
   - During Phase A (`zh_rewrite`), prose edits are NOT hard-blocked by brittle line-number or literal `text_sha256` drift; instead, factual preservation is guarded semantically via `audit_fact_preservation.py`.
   - Before Phase B release (`bilingual_release`), re-verify any modified claim against its primary source (`scripts/review_evidence.py --claim <ID>`) and run `scripts/review_evidence.py --check`.
3. **Paper Readings (`reports/paper_readings.tsv`) & Line Relocation**:
   - When prose edits shift line spans without changing cited facts, relocate spans at the release barrier with `scripts/relocate_evidence_lines.py` (`--check` / `--dry-run` / `--apply` / `--backup` / `--rename-map <map.json>` / `--cross-file`).
   - Fail-closed contract: `scripts/relocate_evidence_lines.py` aborts on zero matches, `>= 2` ambiguous matches, or altered factual text (never blindly re-hash changed claims—re-verify the primary source first).
4. **Upstreams, Snapshots & Benchmark Catalogs (`176` rows / `1,211` fields)**:
   - Follow [`omni-upstream-and-benchmarks`](../omni-upstream-and-benchmarks/SKILL.md) for `SOURCES.lock.json`, `reports/snapshots/2026-12.json` (`edition_cutoff_date: "2026-12-25"`), `reports/benchmark_sources.json`, `reports/benchmark_followup.tsv`, and key-anchored (non-line-locked) `HB-06` verification.

## 3. Editorial, Notation & Markdown Traps

- **Hard CI failures vs. soft style telemetry (`scripts/style_lint.py`)**:
  - **Hard failures under `--strict` (exit code `1`)**: `250 KB` chapter bloat cap, TeX CJK punctuation, 21 `denylisted_arxiv_ids`, 6 `retired_acronyms`, 40-char raw Git SHAs, `#sec-u-*` auto-hash links, raw Python matrices, Layer-3 harness leaks, `TODO/TBD` placeholders, legacy 21-doc refs, Appendix A notation rules `N1/N5/N6/N7/N8`, and anti-dump ceilings (`extreme_para_bloat`: `> 1,200` ZH chars / `> 360` EN words; `extreme_paren_bloat`: `> 360` chars; `citation_dump_wall`: `>= 8` unique arXiv IDs or `>= 7` years in `> 300` chars).
  - **Soft warnings (telemetry only; opt-in fail via `--fail-on-soft` / `--max-soft-warnings`)**: calibrated beginner-friendly prose target bands are ZH `200–520` chars (`long_para` `> 580`), EN `60–155` words (`long_para` `> 175`, single-sentence `> 110`), parentheticals (`long_paren` `> 120` chars—expand complex explanations into standalone prose sentences), moderate `survey_wall` (`>= 5` unique arXiv IDs or `>= 4` years in `> 300` chars), `nested_paren`, `speedrun`, `alarmist`, and `slang`. Thresholds are CLI-configurable (`--max-zh-chars`, `--max-en-words`, `--max-en-single-sentence-words`, `--max-paren-chars`).
- **Forbidden ZH ML calques** (`tests/test_pedagogical_guardrails.py`): NEVER use `词元`, `分词器`, `屋顶线`, `预填充`, `奖励黑客`, `批大小`, `反义采样`, or `曝光偏差` in ZH chapters or handbooks.
- **Unescaped `|` inside table math**: Markdown splits table cells on raw `|`. Inside `$...$` on any table row, ALWAYS write `\lvert x \rvert`, `\lVert x \rVert`, or `\mid` instead of `|`.
- **Table width ceiling**: strictly **`<= 7` columns** across all 52 ZH/EN chapters (`26 + 26`).
- **Markdown, MathJax & notation hygiene**:
  - No collapsed blockquote bullet lists; no stray spaces inside HTTP(S) URLs; no raw MathJax text-mode backslash escapes; no Chinese punctuation inside `$`/`$$`; no worked-example clone declarations.
  - Binary memory units (`KiB/MiB/GiB`) vs decimal bitrates (`bps/kbps`) per Appendix A `N7`; no `\ell` layer collision (`N1`); no Layer-2/Layer-3 leaks (raw git SHAs, unit-test names, internal audit IDs) into Layer-1 prose.

## 3b. v2 Bilingual SSOT Schema & Native-English Prose Lint

- **Bilingual SSOT JSON schemas & sync validator (`scripts/sync_ssot_artifacts.py --check`)**:
  - `schema/symbols_ssot.json`: **113** canonical notation entries + **18** collision-prevention / red-team locked symbols (`RED_TEAM_REQUIRED_SYMBOL_IDS` spanning forward/reverse flow time `tau_flow`/`tau_rev`/`tau_mask`, same-chapter face-to-face collisions in Ch10/13/14/17, and legacy alias consolidation) aligned with global rules `N1`–`N9`.
  - `schema/glossary_ssot.json`: **151** bilingual terms (`001`–`151`, synced with `docs/glossary.md`) + `avoid_en_global` (global banned Chinglish / literal-translation phrases) + per-term `avoid_en`.
  - `docs/beginner_qa.json`: **96** bilingual Q&A entries verified for valid target hrefs, aliases, and interactive lab/sim IDs.
  - Always run `.venv/bin/python scripts/sync_ssot_artifacts.py --check` after editing any SSOT schema, glossary term, or Q&A target (also supports `--render-symbols-md --lang {zh,en}` and `--export-dir`).
- **Native-English Prose Lint (`scripts/prose_lint_en.py`)**:
  - Full-release scope covers **59** English Markdown files via `--strict --files`: **26** `chapters_en/*.md` + **8** `codes/chapters/ch00/research_en/*.md` + **24** `exercises_en/*.md` (23 workbooks + `README.md`) + `README_EN.md`.
  - Enforced rules: **`--strict-fragments` enabled by default (`default=True`)** to hard-fail standalone `Where ...` sentence fragments (pass `--no-strict-fragments` for audit-only diagnostics), **zero CJK character leaks** (exempting the standard top bilingual language switcher), **zero circled numerals `①–⑩`**, **zero fullwidth CJK punctuation**, **Chinglish / mechanical boilerplate blacklist** (`30-Second Hand/Plug-In/Numerical/Worked Calculation/Check`, `Three Questions to Read Fig`, `sole primary home`, `Six Gauntlet Gates`, `curved marginal road`), **floating-point machine-zero artifacts** (`e-13..e-19` / `10^{-13..-19}` outside fenced code blocks), and **overly long sentences** (`>= 60` words default) plus callout density & 4-column symbol table checks.

## 4. Structural Metadata Sync & Validation Gates

After any heading, exercise anchor, glossary, or chapter-list edit, sync anchors and check all 140 bilingual language bars (70 pairs) plus bilingual glossary and v2 SSOT sync:
```bash
.venv/bin/python scripts/chapter_anchors.py --write
.venv/bin/python scripts/chapter_anchors.py --check
.venv/bin/python scripts/language_bars.py --check
.venv/bin/python scripts/sync_glossary.py --check
.venv/bin/python scripts/sync_ssot_artifacts.py --check
```

Run full editorial, parity, and cryptographic ledger gates:
```bash
# 1. Strict editorial, notation & native-English prose lint (ZH and EN; soft warnings are telemetry unless --fail-on-soft is passed)
.venv/bin/python scripts/style_lint.py --strict chapters codes/chapters/ch00/research codes/chapters/ch00/COVERAGE.md codes/chapters/ch00/THIRD_PARTY.md README.md scripts/README.md codes/chapters/README.md codes/chapters/ch00/upstream/README.md
.venv/bin/python scripts/style_lint.py --strict --en chapters_en codes/chapters/ch00/research_en codes/chapters/ch00/COVERAGE_EN.md codes/chapters/ch00/THIRD_PARTY_EN.md README_EN.md scripts/README_EN.md codes/chapters/README_EN.md codes/chapters/ch00/upstream/README_EN.md
.venv/bin/python scripts/prose_lint_en.py --strict --files chapters_en/*.md codes/chapters/ch00/research_en/*.md exercises_en/*.md README_EN.md

# 2. Cryptographic citation, claim, line-relocation, bilingual & benchmark ledgers
.venv/bin/python scripts/relocate_evidence_lines.py --check
# After line-only shifts with unchanged passages, preview then apply with backup:
# .venv/bin/python scripts/relocate_evidence_lines.py --dry-run
# .venv/bin/python scripts/relocate_evidence_lines.py --apply --backup
.venv/bin/python scripts/review_evidence.py --check
.venv/bin/python scripts/bilingual_triage.py
# Optional manual parity locator (not invoked inside scripts/run_portable_ci.py):
.venv/bin/python scripts/review_bilingual.py
.venv/bin/python scripts/benchmark_evidence.py
.venv/bin/python scripts/review_benchmark_cells.py

# 2b. Semantic fact preservation (MUST pass --baseline-ref HEAD --mode check to enable
#     number+unit diffing & Formula Diff Guard; legacy 1.x verify_phase2_conservation.py
#     is retired and auto-skipped by run_portable_ci.py under v2_architecture)
.venv/bin/python scripts/audit_fact_preservation.py --baseline-ref HEAD --mode check

# 3. Full ZH/EN publication gates (default --strict-deep-links; pass --no-strict-deep-links for diagnostics) & unit tests
.venv/bin/python scripts/quality_check.py
.venv/bin/python scripts/quality_check_en.py
.venv/bin/python -m unittest tests/test_claim_evidence.py tests/test_paper_readings.py tests/test_relocate_evidence_lines.py tests/test_style_lint_thresholds.py tests/test_v2_ssot_and_lint.py tests/test_bilingual_triage.py tests/test_pedagogical_guardrails.py tests/test_benchmark_sources.py tests/test_benchmark_followup.py
```

## 5. Equation Sub-Tags (`\tag{c-ka}`) & Real Human Speech Anchors
- **Alphanumeric Equation Sub-Tags**: Optional single-letter suffixes (`\tag{4-27a}`) are supported when inserting an equation between existing numbered tags without shifting downstream cross-references; `quality_check{,_en}.py` enforces consecutive monotonicity (`4-27 -> 4-27a -> 4-28`) and `build_site.py` emits `id="eq-4-27a"`.
- **Real Human Speech Anchors & Audio Pack v2 Provenance**: Inline `.wav` links under `assets/audio/real_voice/` must belong to `assets/audio/real_voice/MANIFEST.json` (CC0 / Public Domain Mark 1.0) and keep 1:1 ZH/EN `.audio-sample` parity; Audio Pack v2 clips MUST declare their honest `provenance_tier` in `assets/audio/v2/MANIFEST_V2.json` (`real_public_archive` / `real_derived_dsp` / `controlled_tts_demo`) and pass `scripts/audit_audio_v2.py` (never masquerade synthesized demos as human recordings).
