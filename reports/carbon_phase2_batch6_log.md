# Carbon Phase 2 Batch 6 Final Release Report — Forensic Diagnosis, MathJax Preflight, Print-CSS Calibration, Dual PDF/UA-1 Acceptance & Full Portable CI Closure

- **Release Dates**: `2026-12-22 / 2026-12-23` (`--build-date 2026-12-23`)
- **Final Release Gate Status**: **`[x] ALL RELEASE GATES PASSED & VERIFIED`**
  - **Dual PDF/UA-1 Monographs (`dist/omni-lm-tutorial.pdf` & `dist/omni-lm-tutorial-en.pdf`)**: **`[x] Build 4 EXIT 0 (`2,355.0 s`), Atomically Installed & Post-Install Supervisor Independently Verified`** (`SourceDigest`: `6548f9053107` ZH / `a81ecbec7421` EN)
  - **Bilingual Static Sites (`site/` & `site_en/`) & Pages Link Gate (`15,185` links)**: **`[x] Rebuilt & Verified`** (`site/` `digest = c5f6cb1d46d7`; `site_en/` `digest = f28e90476263`)
  - **Full Frozen `scripts/run_portable_ci.py` End-to-End Verification (`Run 3`, `/tmp/sup_b6_final_portable_ci_v3.log`)**: **`[x] PASS (`FINAL_PORTABLE_CI_V3_RC = 0`, `=== ALL PORTABLE CI GATES PASSED (1718.99s) ===`)`** — `Conservation migration` `OK (7.45s)`, `Conservation baseline` `OK (2.76s)`, `Unit Tests` **`Ran 811 tests in 1153.819s — OK`**, `Publication Quality Gate (ZH)` **`OK (223.18s)`**, `Publication Quality Gate (EN)` **`OK (258.90s)`**
- **Frozen Source & Conservation Baseline**:
  - Git `HEAD` (pre-commit working tree base): `cfa45ffc6719774122612ab9baf1191a0fd0ddb7` (`main = origin/main`)
  - Final Batch 5/6 Conservation Snapshot: `reports/phase2_conservation_batch5.json` (`fingerprint_sha256 = 82c18236cbb3643a95d53d086e4558b4c67a69feefe0cb5939008a77f57afb9b`) & `reports/phase2_batch5_approved_deltas.json` (`baseline` and `2996be9` `migration` modes both `PASS`)
  - Frozen Historical Ledgers (`5` files): `reports/phase2_conservation_baseline_2996be9.json` (`SHA-256 = 139a89c2e8f121a6fa9c6a6a5391cece1640d7192c8d1a1fa18cfd3007b20cb7`), `phase2_conservation_batch2.json`, `phase2_batch2_approved_deltas.json`, `phase2_conservation_batch3.json`, `phase2_batch3_approved_deltas.json` — strictly **`0` diff**

## 1. Final Installed Dual PDF/UA-1 Artifacts (`Build 4`, Exit `0`) & Bilingual Static Sites

Host official build `.venv/bin/python scripts/build_pdf_both.py --build-date 2026-12-23` completed `Build 4` cleanly (`16:46 -> 17:24`, total elapsed `2,355.0 s`; ZH `1,955.6 s` `EXIT 0`, EN `2,354.8 s` `EXIT 0`), atomically installed both tagged PDF/UA-1 monographs into `dist/`, and passed post-install independent supervisor verification + full `run_portable_ci.py` publication quality gates:

| Metric / Verification Gate | Chinese Monograph (`dist/omni-lm-tutorial.pdf`) | English Monograph (`dist/omni-lm-tutorial-en.pdf`) | Final Verification Status |
|---|---|---|---|
| **Installed File Size** | **`43,054,040` bytes** (`42,044.96 KiB`) | **`41,153,561` bytes** (`40,189.02 KiB`) | Installed in `dist/` & verified (`EXIT 0`) |
| **Installed PDF `SHA-256`** | **`a0cf887dd69b9ce2a845c28204a90bbdb90c11b24a0a849db5310a9f6d776af6`** | **`5a721d89cff80e051dc71327dc1b0c34e01e8a8f9ec85d1250fd69bf3f8f0128`** | Post-install independently verified |
| **Final Page Count** | **`1,296` pages** | **`1,353` pages** | Trailing fractional orphan pages absorbed |
| **`/SourceDigest` (Final)** | **`6548f9053107`** | **`a81ecbec7421`** | Matches frozen `build_pdf{,_en}.py` + `82c18236...` chapters |
| **`/HTMLInputSHA256` (`2026-12-23`)** | **`2c56e49f338e52c8166e9b9dfa15085aa39cb4a50017d12a126b66945c237303`** | **`a1f0dc59ccb28b40ad9d2ba5d64bc0670ee394d86d34e789cd53224bdbdfc105`** | Combined HTML `10,422,340 B` (ZH) / `10,241,635 B` (EN) |
| **`HTMLInputSHA256` (`2026-12-22` ref)** | `f7aefe157c808b84151c317fe1525860dd58c47fded51811192a6b32f2f793d4` | `c981f23d3afbf86dfd08f48c5128891c7223f90705a1c2da85739f2da374f950` | Same-digest date-only reference hash |
| **PDF/UA-1 & Outline Bookmarks** | `UA / Lang / Marked / StructTree / pdfua = true`, **`632`** (`26/159/447`) | `UA / Lang / Marked / StructTree / pdfua = true`, **`632`** (`26/159/447`) | Exact `1:1` ZH/EN outline parity (`top 26 / total 632`) |
| **Formula Tagging (`/Formula` `/ActualText`)** | **`22,298 / 22,298`** (`14,362` unique, `0` `<merror>`) | **`21,459 / 21,459`** (`14,092` unique, `0` `<merror>`) | `100%` source-bound SVG + English MathSpeak |
| **`fitz` Pages `>65%` Bottom Whitespace** | **`3` pages**: `[(100, 76.8%), (464, 68.0%), (1255, 79.9%)]` | **`2` pages**: `[(393, 66.4%), (747, 67.1%)]` | **PASS** (ZH `3 <= 7`; EN `2 <= 5` baseline) |
| **`fitz` Worst Bottom Whitespace** | **`79.9%`** (Batch 3+4 V2 baseline ceiling `80.6%`) | **`67.1%`** (Batch 3+4 V2 baseline ceiling `77.3%`) | **PASS** (ZH `<= 80.6%`; EN `<= 77.3%` baseline) |
| **Strict Sparse Body Pages (`<120` chars, `0` imgs)** | **`0`** | **`0`** | **PASS** (`0` sparse body pages) |
| **Publication Quality Gate (`run_portable_ci.py`)** | **`quality_check.py`: `OK (223.18s)`** | **`quality_check_en.py`: `OK (258.90s)`** | **PASS** in full frozen CI Run 3 |

- **Bilingual Static Sites & GitHub Pages Bundle (Aligned to Final `82c18236...` Sources)**:
  - `site/` (`scripts/build_site.py`): `26` chapters + `8` research handbooks + `28` flat 1-hop legacy redirects (`digest = c5f6cb1d46d7`), `site/search_index.js` `SHA-256 = b03a160e2c53e0387b5a39d9bb71682f8d3185218df053ff93bdb1e6061a81af`.
  - `site_en/` (`scripts/build_site_en.py`): `26` chapters + `8` research handbooks + `28` flat 1-hop legacy redirects (`digest = f28e90476263`), `site_en/search_index.js` `SHA-256 = b3ee7ad525d74f867f9828d64b3e33ed9e44ccee17c78fe5b25cc0fe1d01d130`.
  - `scripts/stage_pages.py`: **`Verified 15185 local links`** across `26+26` chapters, `8+8` research handbooks, `6` zero-GPU browser labs, and `28+28` redirects; temporary `_pages/` directory removed cleanly after verification.

## 2. Host PDF Build Evolution (`Build 1 -> Build 2 -> Build 3 -> Build 4`)

### 2.1 Build 1 Forensic Diagnosis (`/tmp/sup_b6_build_pdf_both.log`, `RC = 1`) & Fail-Closed MathJax Remediation
1. **Fatal Root Cause**: Batch 5 Wave 2 (`P1-H02` $\tau \to \tau_{\mathrm{mask}}$) introduced `7` double-subscript TeX spans per edition in `chapters/17_continuous-and-diffusion-audio-lm.md:640,643,647,706` and `chapters_en/17_continuous-and-diffusion-audio-lm.md:626,629,633,688` (`\tau_{\mathrm{mask}}'_{\mathrm{mask},k}` including `\tag{17-23}`, and `\Delta\tau_{\mathrm{mask}}_{\mathrm{mask}}`). MathJax 3.2.2 emitted `<merror>`, `scripts/pdf_math.js` threw `Error("Unknown or invalid TeX: 016608")` (ZH) / `"016028"` (EN), and `build_pdf.py:tag_pdf_formulas` aborted fail-closed (`0/22298` ZH, `0/21459` EN) without overwriting `dist/*.pdf`.
2. **Secondary Diagnostic Observations Confirmed Non-Bugs**:
   - Raw byte occurrences of `b"/Type /Page"` (`1,310` ZH / `1,560` EN) included `b"/Type /Pages"` internal tree nodes (`1,145 + 165` ZH; `1,363 + 197` EN); zero pages were dropped.
   - `pypdf` `Object count 164963 exceeds defined trailer size 164797` was a non-fatal `logger_warning` in `clone_reader_document_root()` prior to `write_pdf_with_object_streams` writing a fresh valid `/Size`. `scripts/build_pdf_both.py` now prepends `FATAL: <last_non_diag_stderr_line>` on non-zero exit.
3. **Remediations Landed**:
   - Fixed all `7 + 7` `Ch17` TeX spans (`\tau'_{\mathrm{mask},k}` and `\Delta\tau_{\mathrm{mask}}`).
   - Added offline & inline fail-closed MathJax 3.2.2 preflight (`scripts/verify_pdf_math_preflight.py`, `tests/test_pdf_math_preflight.py` `7/7 PASS`, `scripts/pdf_math.js` `data-mjx-error` detail, `build_pdf.label_pdf_math_sources` TeX/Han speech validation, and `publish_edition` pre-Chrome Node `<merror>` gate).

### 2.2 Build 2 Chapter-Tail Whitespace Audit & Scoped Print-CSS Calibration (`Verified in Final Build 4`)
- **Build 2 (Superseded Intermediate Run)**: Exited `0` (`ZH 1,300 pp`, `EN 1,364 pp`), confirming the MathJax fix, but failed `fitz` chapter-tail whitespace thresholds (`ZH >65% = 7 pp, worst = 83.9% > 80.6%`; `EN >65% = 11 pp, worst = 91.5% > 77.3%`).
- **Scoped Print-CSS Calibration (`scripts/build_pdf.py` `PDF_CSS`)**: Calibrated per-chapter `[data-chapter-id="..."]` bibliography (`0.84em/1.32` & `0.80em/1.25`) and post-figure `h4.tutorial-exercise-heading ~ ...` spacing inside `[net + 45 pt, net + 365 pt]` across `6` ZH chapter tails (`ch00, ch02, ch07, ch12, appendix_b, appendix_c`) and `11` EN chapter tails (`ch00, ch05, ch08, ch09, ch11, ch12, ch15, ch17, ch20, appendix_b, appendix_c`), keeping healthy borderline chapters (`ZH quickstart, ch13, ch16`; `EN ch02, ch10, ch16`) untouched:

| Edition & Chapter (`data-chapter-id`) | Build 2 Tail Page (`>65%`) | `net` (`pt`) | Safe Window (`pt`) | Scoped Print-CSS Rule Applied (`scripts/build_pdf.py`) | Final Build 4 Verified Result |
|---|---:|---:|---:|---|---|
| **ZH `ch00`** | `p.100` (`65.9%`) | `223.5` | `[268.5..588.5]` | `p { margin: 0 0 0.85em }` + `:is(ul,ol) li { margin: 0.18em 0 }` + `h4.tutorial-exercise-heading ~ .tutorial-problem-box` (`5px 0 7px / 5px 10px`) | `p.100` at `76.8% <= 80.6%` |
| **ZH `ch02`** | `p.189` (**`83.9%` worst ZH**) | `84.7` | `[129.7..449.7]` | `bib 0.84em/1.32` + `ex_mild` (`details` `6px 0 9px / 6px 10px` + `.tutorial-problem-box` `6px 0 8px / 6px 10px`) | **Eliminated (`<= 65%`)** |
| **ZH `ch07`** | `p.488` (`79.1%`) | `114.7` | `[159.7..479.7]` | `bib 0.84em/1.32` + post-figure `ex_mild` (mid-chapter `p.464` figure break remains `68.0% <= 80.6%`) | **Tail `p.488` eliminated (`<= 65%`)** |
| **ZH `ch12`** | `p.749` (`73.7%`) | `169.5` | `[214.5..534.5]` | `bib 0.80em/1.25` (`li 0.015em`) + `ex_med` (`5px 0 8px / 5px 10px` + `summary` + `.tutorial-problem-box`) | **Eliminated (`<= 65%`)** |
| **ZH `appendix_b`** | `p.1258` (`74.6%`) | `147.0` | `[192.0..512.0]` | `ex_med` (`12` exercises) | `p.1255` at `79.9% <= 80.6%` |
| **ZH `appendix_c`** | `p.1300` (`73.3%`) | `75.7` | `[120.7..440.7]` | `ex_med` + post-exercise fine-fit (`h4` `11px 0 4px`, box `3.5px 0 5.5px / 4px 9px`, inner `p 0.70em`, `li 0.12em`) | **Eliminated (`<= 65%`, book ends `p.1296`)** |
| **EN `ch00`** | `p.106` (`78.0%`) | `53.9` | `[98.9..418.9]` | `ex_med` (`8` exercises) | **Eliminated (`<= 65%`)** |
| **EN `ch05`** | `p.395` (`68.3%`) | `203.2` | `[248.2..568.2]` | `bib 0.84em/1.32` + `ex_mild` (`18` exercises) | Pulled `-1 pp` (`p.393` at `66.4% <= 77.3%`) |
| **EN `ch08`** | `p.571` (`73.7%`) | `151.4` | `[196.4..516.4]` | `bib 0.84em/1.32` (`134` bib lines) | **Eliminated (`<= 65%`)** |
| **EN `ch09`** | `p.635` (`87.9%`) | `45.7` | `[90.7..410.7]` | `bib 0.84em/1.32` (`86` bib lines) | **Eliminated (`<= 65%`)** |
| **EN `ch11`** | `p.752` (`90.2%`) | `7.5` | `[52.5..372.5]` | `bib 0.80em/1.25` + post-exercise fine-fit (`8` exercises) | Pulled `-1 pp` (`p.747` at `67.1% <= 77.3%`) |
| **EN `ch12`** | `p.785` (`84.1%`) | `80.9` | `[125.9..445.9]` | `bib 0.80em/1.25` + post-exercise fine-fit (`10` exercises) | **Eliminated (`<= 65%`)** |
| **EN `ch15`** | `p.953` (`80.9%`) | `97.5` | `[142.5..462.5]` | `bib 0.84em/1.32` + `ex_mild` (`16` exercises) | **Eliminated (`<= 65%`)** |
| **EN `ch17`** | `p.1074` (`73.7%`) | `166.4` | `[211.4..531.4]` | `bib 0.84em/1.32` + `ex_mild` (`14` exercises) | **Eliminated (`<= 65%`)** |
| **EN `ch20`** | `p.1236` (**`91.5%` worst EN**) | `13.5` | `[58.5..378.5]` | `bib 0.84em/1.32` (`119` bib lines, aligned to Option C `ch20`) | **Eliminated (`<= 65%`)** |
| **EN `appendix_b`** | `p.1322` (`86.6%`) | `13.4` | `[58.4..378.4]` | `ex_mild` + `.tutorial-problem-box` (`6px 0 8px / 6px 10px`) | **Eliminated (`<= 65%`)** |
| **EN `appendix_c`** | `p.1364` (`73.5%`) | `132.5` | `[177.5..497.5]` | `ex_med` + post-exercise fine-fit (`6` exercises) | **Eliminated (`<= 65%`, book ends `p.1353`)** |

## 3. Full Portable CI Verification History & Final Green Closure (`Run 1 -> Run 2 -> Run 3 PASS`)

### 3.1 CI Run 1 (`/tmp/sup_b6_final_portable_ci.log`, `RC = 1`) — Stale Runner Conservation Path Fixed
- Passed all 16 pre-conservation checks, then failed at `Phase 2 Conservation vs 2996be9` because `scripts/run_portable_ci.py:169,173-182` still referenced `phase2_batch3_approved_deltas.json` and `phase2_conservation_batch3.json`.
- Fixed `scripts/run_portable_ci.py` to wire `reports/phase2_batch5_approved_deltas.json` and `reports/phase2_conservation_batch5.json`, guarded permanently by `TestPhase2Conservation.test_run_portable_ci_wires_final_batch5_conservation_ledgers`.

### 3.2 CI Run 2 (`/tmp/sup_b6_final_portable_ci_v2.log`, `811` Tests in `1,336.246 s`, `5F + 1E`) — All 6 Root Causes Remediated
CI Run 2 passed all prerequisite linters, both Batch 5 conservation modes (`migration` + `baseline`), and all zero-GPU experiment/appendix/audio verification steps, then executed `811` unit tests (`805` passed, `5 failures + 1 error`). All `6` issues were remediated without relaxing any gate:

| # | Test Module & Failing Case | Root Cause | Exact Fix Applied | Verified Status |
|---|---|---|---|---|
| **A (Fail #1)** | `tests.test_publication_regressions` (`test_25_zh_and_25_en_chapters_parity_and_whole_book_hygiene`) | **Authored Markdown defect**: `13 ZH + 13 EN` `#omni-mini-*` / `#omni-mini-14d` blockquotes omitted an empty `>` line between the lead paragraph and first `> - ` bullet (`chapters/{00_math:1062, 00_overview:156, 02:766, 03:791, 04:776, 05:800, 06:748, 09:703, 10:834, 12:444, 13:729, 14:720, 15:790}` & EN `1054, 160, 749, 779, 758, 782, 727, 701, 816, 436, 699, 734, 778`). | Inserted empty `>` line at all `13+13` boundaries (`0` residual collapsed bullets across all `68` docs; `render_markdown` `<ul><li>` verified), relocated `32` `paper_readings.tsv` rows (`1134/1134 ok`), refreshed `phase2_conservation_batch5.json` (`82c18236...`), rebuilt `site/` + `site_en/`, and recompiled Build 4 dual PDFs (`6548f9053107` / `a81ecbec7421`). | **`PASS` in Full CI Run 3** |
| **B.1 (Error #1)** | `tests.test_revision_handbooks` (`TestCapstone.test_delayed_interruption_through_processor`) | **Stale test mock**: Line `234` passed `StartInterruptionFrame=Interrupt`, whereas Batch 5 `SA-06` migrated `HB-07` (`pipecat-ai==1.18.0`) to `InterruptionFrame`. | Updated mock namespace key at `tests/test_revision_handbooks.py:234` to `InterruptionFrame=Interrupt`. | **`PASS` in Full CI Run 3** |
| **B.2 (Fail #2)** | `tests.test_edition_contracts` (`EditionTests.test_equation_count_by_chapter`) | **Stale test tuple**: `DISPLAY_COUNTS[16]` (`Ch14`) had `(23, 4)` instead of `(23, 5)` (`SA-03` $\mathbf{H}_2$ untagged display formula). | Updated `DISPLAY_COUNTS[16]` in `tests/test_edition_contracts.py:24` to `(23, 5)`. | **`PASS` in Full CI Run 3** |
| **B.3 (Fail #3)** | `tests.test_evidence_search` (`SearchTest.test_scope_and_keys`) | **Stale test count**: Line `20` had `paper=863` instead of `866` (`+3` `SA-03` readings). | Updated `paper=863` to `paper=866` in `tests/test_evidence_search.py:20`. | **`PASS` in Full CI Run 3** |
| **B.4 (Fail #4)** | `tests.test_phase3_regressions` (`test_reference_titles_and_evidence_relocate_check`) | **Stale test counts**: Line `423` had `892` (`ref_titles`) and line `426` had `1131` (`unchanged_count`). | Updated `tests/test_phase3_regressions.py:11,423,426` to `895` and `1134`. | **`PASS` in Full CI Run 3** |
| **B.5 (Fail #5)** | `tests.test_relocate_evidence_lines` (`test_live_repository_ledgers_pass_check_and_simulated_copy_shift`) | **Stale test count**: Line `637` had `863` (`paper` ledger total). (`test_phase2_conservation.py:131/134` historical `2996be9` assertions preserved untouched.) | Updated `tests/test_relocate_evidence_lines.py:637` to `866`. | **`PASS` in Full CI Run 3** |

### 3.3 CI Run 3 Final Green Verification (`/tmp/sup_b6_final_portable_ci_v3.log`, `FINAL_PORTABLE_CI_V3_RC = 0`)
Supervisor single-stream host execution of `.venv/bin/python scripts/run_portable_ci.py` against the frozen Build 4 workspace passed every gate end-to-end (`=== ALL PORTABLE CI GATES PASSED (1718.99s) ===`, exit code `0`):
- **Structural, Style, Course Home, SVGs, Browser Labs, Lockfile, Benchmark, Triage, Figure, Duplex, Audio, Evidence & Relocator Gates**: **All `OK`** (`169+169` figures, `99` quant JSON reports, `2,927/2,927` portable SHA-256 digests, `121` WAVs, `251` lockfile repos, `1,134/1,134` evidence locks).
- **Phase 2 Conservation Gates**:
  - `Phase 2 Conservation vs 2996be9 (Migration + Approved Deltas)`: **`OK (7.45s)`**
  - `Phase 2 Conservation vs Batch 5 Snapshot (Exact Baseline Lock)` (`82c18236cbb3643a95d53d086e4558b4c67a69feefe0cb5939008a77f57afb9b`): **`OK (2.76s)`**
- **Executable Zero-GPU Labs, `19` Chapter Experiment Suites, `3` Appendix Verifiers & `18` Audio Manifests**: **All `OK`**.
- **Full Unit Test Discovery (`python -m unittest discover -s tests -v`)**: **`Ran 811 tests in 1153.819s — OK`** (`811/811` passed, `0` failures, `0` errors).
- **Full Bilingual Publication Quality Gates**:
  - `Publication Quality Gate (ZH)` (`scripts/quality_check.py`): **`OK (223.18s)`**
  - `Publication Quality Gate (EN)` (`scripts/quality_check_en.py`): **`OK (258.90s)`**
