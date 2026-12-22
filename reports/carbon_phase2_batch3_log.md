# Carbon Phase 2 Batch 3+4 (Merged Option C v2.5) Execution & Release Closeout Report

- **Closeout Date**: `2026-12-22` (Finalized after V2 official Host Mac dual PDF/UA-1 atomic build, `fitz` whitespace verification, and supervisor's subsequent frozen-tree single-serial full verification; earlier 120-step pause and V1 pre-rebuild checkpoints are retained below as historical execution records)
- **Git Branch & Baseline HEAD**: `main` @ `f9aca7d97c2f976f1d5355ca3ae20649f785b751` (`0` `git add` / `commit` / `push` / `reset` / `clean` / branch switches by Carbon; frozen working tree verified green and ready for supervisor staging & commit)
- **Frozen Historical Baseline Integrity**:
  - `reports/phase2_conservation_baseline_2996be9.json` SHA-256 = `139a89c2e8f121a6fa9c6a6a5391cece1640d7192c8d1a1fa18cfd3007b20cb7` (`0` diff)
  - `reports/phase2_conservation_batch2.json` & `reports/phase2_batch2_approved_deltas.json` (`0` diff)
  - `169 + 169` PNGs, `99` quant JSONs, `112 + 9` WAVs, `20` `student/stubs.py` (`48` TODOs), `251` `SOURCES.lock.json` repos (`0` diff)
- **Working Tree Hygiene**:
  - `git diff HEAD --check`: `exit_code=0` (`0` whitespace errors; `0` untracked trailing whitespace)
  - Mode changes: `0` (`ZERO_MODE_CHANGES`)
  - `dist/` directory hygiene: clean atomic publication (`dist/omni-lm-tutorial.pdf`, `dist/omni-lm-tutorial-en.pdf`, zero residual `.print-*` or `combined*.html` build artifacts)

---

## 1. Final V2 Official Dual PDF/UA-1 Artifacts & Measured `fitz` Whitespace Verification

Built and atomically installed on Host Mac via `.venv/bin/python scripts/build_pdf_both.py --build-date 2026-12-22` (`exit 0`):

| Metric | Chinese Monograph (`dist/omni-lm-tutorial.pdf`) | English Monograph (`dist/omni-lm-tutorial-en.pdf`) |
| :--- | :--- | :--- |
| **Build Exit & Elapsed** | `exit 0` (`2,677.9 s`) | `exit 0` (`3,321.1 s`) |
| **File Size** | `42,801,471` B (`40.82 MiB < 50 MiB`) | `40,852,887` B (`38.96 MiB < 50 MiB`) |
| **SHA-256** | `54afe58229d80be83fa521e3234c2e6dd680290c0859ee5a30f0a534eb67fe89` | `4aae39f2ab7a1b1ea9a088bacdb8d5dc43321c37eba206a11d185a84ce5fa32b` |
| **Pages & Bookmarks** | **`1,290` pages** · **`632` bookmarks** (`26` top-level chapters) | **`1,350` pages** · **`632` bookmarks** (`26` top-level chapters) |
| **`/BuildDate`** | `2026-12-22` | `2026-12-22` |
| **`/SourceDigest`** | **`6db056ab9421`** | **`a2b18387300f`** |
| **`/HTMLInputSHA256`** | `007c5b6cd8f375321d43d0981c73eed290e7df0c6557573e91ed1eaf79f1eecc` | `d7a761e950e95fe9e60d545e115413862856c81a70abdbaaac36db0d76355ae1` |
| **PDF/UA-1 & Structure** | `/Marked true`, `/StructTreeRoot`, `<pdfuaid:part>1</pdfuaid:part>` valid | `/Marked true`, `/StructTreeRoot`, `<pdfuaid:part>1</pdfuaid:part>` valid |
| **Strict `<120`-char `0`-img Orphans** | **`0`** | **`0`** |
| **Measured `fitz` `>65%` Pages** | **`7` pages** (vs. Batch 2 baseline `12`, V1 candidate `12`) | **`5` pages** (vs. Batch 2 baseline `8`, V1 candidate `12`) |
| **Measured `fitz` Worst `>65%`** | **`80.6%`** (vs. Batch 2 baseline `89.6%`, V1 candidate `89.7%`) | **`77.3%`** (vs. Batch 2 baseline `89.7%`, V1 candidate `89.7%`) |

### Measured `fitz` `>65%` Bottom-Whitespace Progression (Baseline $\rightarrow$ Historical V1 Rejected $\rightarrow$ Final V2 Accepted)

- **Unified Metric**: per-page lowest non-empty text block `max_y1` $\Rightarrow$ bottom whitespace $= (\text{page.height} - \max y_1)/\text{page.height}$ ($H = 841.89\text{ pt}$).
- **Chinese Edition (`ZH`)**:
  - **Batch 2 Committed Baseline (`HEAD = f9aca7d`, `1,293` pp)**: `12` pages `>65%`, `worst = 89.6%`:
    `[(142, 82.3), (247, 80.6), (466, 68.0), (489, 79.1), (547, 84.1), (595, 75.5), (787, 75.1), (849, 66.2), (959, 89.6), (1130, 74.1), (1251, 74.6), (1293, 73.3)]`
  - **Historical V1 Candidate (superseded, digest `cebdb3defae8`, `1,294` pp)**: `12` pages `>65%`, `worst = 89.7%` (plus borderline `p46 = 65.0%`):
    `[(138, 82.3), (243, 80.6), (462, 68.0), (485, 79.1), (543, 84.1), (605, 75.0), (668, 75.1), (716, 89.7), (851, 66.2), (962, 74.3), (1252, 74.6), (1294, 73.3)]`
  - **Final V2 Official Build (digest `6db056ab9421`, `1,290` pp)**: **`7` pages `>65%` (`-5` vs. baseline)**, **`worst = 80.6%` (`-9.0` pp vs. baseline)**, `0` sparse `<120`-char pages:
    `[(242, 80.6), (461, 68.0), (484, 79.1), (665, 75.1), (847, 66.2), (1248, 74.6), (1290, 73.3)]`
    *(All 7 remaining pages correspond 1-to-1 to pre-existing Batch 2 baseline natural breaks: `ch03` end, `ch07` pre-Fig.39, `ch07` end, `ch10` end, `ch14` end, `appendix_b` end, `appendix_c` end; `quickstart`, `ch01`, `ch08`, `ch09`, `ch11`, and `ch16` trailing/borderline spills were all cleanly resolved.)*
- **English Edition (`EN`)**:
  - **Batch 2 Committed Baseline (`HEAD = f9aca7d`, `1,352` pp)**: `8` pages `>65%`, `worst = 89.7%`:
    `[(262, 67.0), (453, 89.7), (573, 73.7), (622, 72.4), (754, 77.3), (1067, 73.7), (1184, 87.9), (1352, 73.5)]`
  - **Historical V1 Candidate (superseded, digest `eaf39ffc6342`, `1,356` pp)**: `12` pages `>65%`, `worst = 89.7%`:
    `[(36, 85.7), (258, 67.0), (449, 89.7), (569, 73.7), (632, 77.3), (700, 71.2), (749, 77.6), (782, 75.9), (826, 67.2), (1068, 73.7), (1188, 87.9), (1356, 73.5)]`
  - **Final V2 Official Build (digest `a2b18387300f`, `1,350` pp)**: **`5` pages `>65%` (`-3` vs. baseline, `-7` vs. V1)**, **`worst = 77.3%` (`-12.4` pp vs. baseline)**, `0` sparse `<120`-char pages:
    `[(257, 67.0), (567, 73.7), (630, 77.3), (1063, 73.7), (1350, 73.5)]`
    *(All 5 remaining pages correspond 1-to-1 to pre-existing Batch 2 baseline natural breaks: `ch03` end, `ch08` end, `ch09` end, `ch17` end, `appendix_c` end; `overview`, `ch06`, `ch10`, `ch11`, `ch12`, `ch13`, and `ch19` trailing spills were all cleanly resolved.)*

---

## 2. Closeout Verification & Executed Gate Evidence

### 2.1 Supervisor Post-V2 Frozen-Tree Single-Serial Final Verification (Completed Subsequently by Supervisor, Non-Prewritten)

After V2 dual PDF atomic installation and Carbon's report handoff, the supervisor independently executed single-serial end-to-end verification on the frozen Host Mac working tree (appended here post-completion, not pre-written):

- **Full Portable CI Suite (`.venv/bin/python scripts/run_portable_ci.py`)**: `exit 0` — `=== ALL PORTABLE CI GATES PASSED (3185.86s) ===`.
- **Full `unittest` Suite (`.venv/bin/python -m unittest`)**: `Ran 802 tests in 2126.078s — OK` (including live V2 bilingual PDF release contract & quality regression tests).
- **Full Bilingual Quality Gates (incl. live V2 PDFs)**:
  - ZH (`.venv/bin/python scripts/quality_check.py`): `414.40 s` — **`OK`**.
  - EN (`.venv/bin/python scripts/quality_check_en.py`): `491.69 s` — **`OK`**.
- **Dual Conservation Verification (`scripts/verify_phase2_conservation.py`)**:
  - Migration conservation (`--mode migration` vs. `2996be9`): `chapters=25+25`, `549` eq, `338` ex, `169+169` fig, `121` audio (`112+9`), `251` locks, `1,131` evidence — **`PASS`**.
  - Batch 3 baseline conservation (`--mode baseline` vs. `phase2_conservation_batch3.json`): `chapters=26+26` — **`PASS`**.
- **Fresh Pages Staging & Link Verification**: `.venv/bin/python scripts/stage_pages.py` (`RC=0`) followed by `.venv/bin/python scripts/stage_pages.py --check` (`RC=0`, `Verified 14988 links`; an earlier bare `--check` failure was solely due to `_pages` being absent/stale prior to fresh staging, and passed dual-green after rebuild).

### 2.2 Earlier Carbon Wave 5A / 5B Pre-Freeze Gate & Unit-Test Evidence

- **Conservation & Cryptographic Ledger Locks (`scripts/verify_phase2_conservation.py`, verified after Wave 5B CSS update)**:
  - `--mode migration --baseline reports/phase2_conservation_baseline_2996be9.json --allow-approved-deltas reports/phase2_batch3_approved_deltas.json`: **`[PASS]`** (`chapters=25+25, eq_tags=549 (548+1), exercises=338+338, todos=48/20, figs=169+169, reports=99, audio=112+9, locks=251, evidence=1131`).
  - `--mode baseline --baseline reports/phase2_conservation_batch3.json` (`fingerprint_sha256 = ebd5bee2db0d5b51265da9ef0e2f052df8faffceaabe389e2ed32c580fa90470`): **`[PASS]`** (`chapters=26+26`, `65` `exercise_locks`, `67` `claim_locks`, `22` `paper_locks`, `6` `catalog_locks`).
- **Dual Static Sites & Portable Landing Pages (Wave 5A — untouched by Wave 5B PDF CSS fix)**:
  - `site/` (`26` chapters + `8` handbooks + `28` flat 1-hop redirects, `digest=7161dc32834f`) & `site_en/` (`26` chapters + `8` handbooks + `28` flat 1-hop redirects, `digest=27f552c2a9c7`).
  - `scripts/course_home/export_portable.py --check` (`98,975` B, `RC=0`) & `scripts/course_home_en/export_portable.py --check` (`98,094` B, `0` stray CJK, `RC=0`).
- **Wave 5A / 5B Unit-Test Evidence**:
  - **Wave 5A non-PDF unit-test sweep**: `779/779` tests across all 77 non-PDF test modules (`OK`, `skipped=1` headless Chrome probe) + pure-Python postprocessor tests in `test_phase5_pdf_regressions.py` (`OK`).
  - **Wave 5B post-CSS targeted unit tests**: `62` tests (`12.736 s`, `OK (skipped=1)`) across `tests.test_build_site_and_pdf`, `tests.test_phase2_batch0_pdf_compact`, `tests.test_phase2_batch3_option_c`, `TestPdfTocPageNumbers`, and `TestPdfNarrowTableNoWrap`.
  - **Supervisor initial post-V2 spot check**: `py_compile` + `tests.test_build_site_and_pdf` (`31` tests `OK`), plus full `build_pdf_both.py` internal self-validation.

---

## 3. Historical Wave-by-Wave Execution Record (Waves 0–5B, All Completed `[x]`)

- **[x] Wave 0 & Wave 1 (Baseline Audit & Migration Tooling)**:
  - Verified `f9aca7d` baseline and backed up clean originals outside the repository working tree.
- **[x] Wave 2 (All 26 Bilingual Main Documents Migrated, Split & Polished)**:
  - Physical rename & Option C (`v2.5`) renumbering across all `26 + 26` bilingual chapters (`00_overview`, `00a_quickstart`, `Ch 00..20`, `Appendix A..C [21..23]`).
  - `Ch 00 §0.2.6` (`Eq. 0-13..15`) relocated cleanly to `Ch 13 ## 13.1` (`### 13.1.1..3`, `Eq. 13-1..3`) with bridge notice in `Ch 00`; `Ch 00` holds `12` tags (`0-1..12`) & `8` exercises (`E00-01..08`).
  - `old Ch 10` split cleanly into `12_multimodal-sft-and-preference.md` (`12` tags `12-1..12`, `10` exercises `E12-01..10`, `3` figures `166, 123, 157`) and `13_audio-reinforcement-learning.md` (`15` tags `13-1..15`, `8` exercises `E13-01..08`, `6` figures `56, 151, 57, 158, 58, 124`, `4` WAVs, crisp `Ch 09 §9.1–§9.4` recall).
  - Verified `549` unique equation tags (`548` numeric + `c-k`), `161` untagged display equations (`0` multiset drift), `338` book exercises, `0` jump banners, and `chapter_anchors.py --check` (`0` drift).
- **[x] Wave 3A (SSOT Manifest, 28 Flat 1-Hop Redirects & Core Infra)**:
  - `scripts/book_manifest.json` updated (`26` chapters, `min_chapters = 26`, `169` figures re-bound).
  - `scripts/legacy_redirects.json` promoted to `28` flat 1-hop routes (evicting restored canonicals `09_full-duplex`, `10_voice-agent`, `16_safety`, adding cross-split `#sec-10-*` / `#eq-10-*` / `#e10-*` and 2-gen `#eq-11-*` / `#e11-*` fragment maps to `12_*` & `13_*`).
  - Updated `scripts/build_pdf.py` & `scripts/portable_figure_report_checks.py` (`0755` preserved).
- **[x] Wave 3B (Bidirectional CLI Aliases, `STUDENT_TASKS`, Numeric/Transfer Oracles & 128 Unit Tests)**:
  - Updated `cli_runner.py`, 14 CLI runners (`ch09..19`, `appendix_a..c`), `appendix_a/core/numerical_traps.py`, `ch09..19/student/__init__.py` `STUDENT_TASKS` (`0` edits to `stubs.py`), `exercise_numeric_checks.py`, `exercise_transfer_checks.py`, and `tests/test_codes_{ch09..19,appendices}.py`.
- **[x] Wave 3C (Glossary, Peripherals, Handbooks, Labs, Evidence Ledgers & Conservation Hardening)**:
  - Synced `README{,_EN}.md`, `AGENTS{,_EN}.md`, `docs/*`, `scripts/README{,_EN}.md`, `scripts/site_search.py`, `SKILL.md`, `codes/chapters/README{,_EN}.md`, `COVERAGE{,_EN}.md`, all `8 + 8` handbooks (`HB-00..07`), `assets/readme/lab/{README*,export-labs.mjs,lab01..06.html}`, `scripts/course_home{,_en}/index.html`, and `assets/readme/course-intro{,-en}.html`.
  - Synced all 4 evidence ledgers (`paper_readings.tsv` `863` rows, `catalog_readings.tsv` `176` rows, `claim_readings.json` `92` rows, `bilingual_readings.json` `212` sections) and hardened `scripts/verify_phase2_conservation.py` (`0755`) with `catalog_locks` disk seal verification + 1-to-1 split-chapter equation order conservation; added `tests/test_phase2_batch3_option_c.py`.
- **[x] Wave 4 (Three Parallel Independent Read-Only Red-Team Subagents & Main-Thread Remediation)**:
  - Completed Track 1 (`c_1939b4d219fa7a3e` — Pedagogy & `Ch12/13` Split), Track 2 (`c_3970ed66ec9f9b2e` — Cross-Refs, Single-Pass `sync_glossary.py`, Labs & Landing Pages), and Track 3 (`c_f3d0e85662af666c` — Conservation Verifier Security & 2-Gen Split Redirects), resolving all findings in `Self`.
- **[x] Wave 5A (Post-Red-Team Dual Site Rebuild & Historical V1 PDF Pre-Flight)**:
  - Rebuilt `site/` (`7161dc32834f`) & `site_en/` (`27f552c2a9c7`), staged `14,988` local links (`RC=0`), and completed V1 combined HTML pre-flight (historical digests `cebdb3defae8` / `eaf39ffc6342`, later superseded by Wave 5B V2).
- **[x] Wave 5B (Post-Batch 3+4 PDF Bottom-Whitespace Root-Cause Fix & V2 Official Host Build)**:
  - Removed stale pre-Option-C `.tutorial-bib-list` selectors (`zh-CN ch16`, `en ch10`) in `scripts/build_pdf.py` (restoring `ZH ch16` Safety from `74.3% -> <65%` and `EN ch10` Voice Agent from `71.2% -> <65%`); calibrated `.tutorial-bib-list` (`zh-CN ch01/02/08/09/11/18`, `en ch06/11/12/13/19`), post-figure exercise disclosure tail rhythm (`zh-CN ch01/09`, `en ch11/12/13`), and onboarding tail rhythm (`en overview #ch-overview-sec-4 ~ ...`, `zh-CN quickstart #ch-quickstart-sec-15 ~ ...`); locked in `tests/test_build_site_and_pdf.py`.
  - Supervisor compiled and verified V2 official PDFs (`ZH`: `42,801,471` B, `1,290` pp, `632` bookmarks, `SourceDigest=6db056ab9421`, `7` pages `>65%`, `worst=80.6%`; `EN`: `40,852,887` B, `1,350` pp, `632` bookmarks, `SourceDigest=a2b18387300f`, `5` pages `>65%`, `worst=77.3%`; `0` `<120`-char sparse orphans in both).
