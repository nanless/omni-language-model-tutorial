---
name: omni-upstream-and-benchmarks
description: >-
  Guides upstream repository pinning in SOURCES.lock.json (278 repos: 210
  default fetch-enabled / 68 isolated), four-layer license compliance via
  fetch_upstreams.py, schema/datasets_benchmarks_ssot.json (269 active: 144
  corpora plus 125 benchmarks plus B46 tombstone),
  schema/arxiv_verified_allowlist.json (898 verified IDs), 20-group / 25-file
  HF Config specimens, 21 annotation specimens (SPEC-01..21), 60 CLI benchmark
  recipes (assets/eval_recipes/benchmarks_cli.json), 7 regulations, 27 API
  lifecycle notices, date-stamped SOTA snapshots, and HB-06 catalog
  verification. Activate when modifying lockfiles, upstream SHAs, snapshots,
  specimens, eval recipes, benchmark ledgers, or HB-06 tables. Do not use for
  chapter style lint, figure generation, or PDF/site releases.
---

# Omni Upstreams, Licensing & Benchmarks Runbook

Ground truth (`schema/counts_ssot.json`, `edition_cutoff_date: "2026-12-25"` in `scripts/book_manifest.json`):
- **Upstream lockfile (`codes/chapters/ch00/SOURCES.lock.json`)**: **278** locked repos (**267** GitHub + **11** Hugging Face; **210** default `fetch_enabled: true` = **206** `permissive` + **4** `weak_copyleft`; **68** isolated `fetch_enabled: false` = **66** `non_commercial_research` + **2** `strong_copyleft`; `omitted_extension_count: 42` in `codes/chapters/ch00/upstream/fetch_upstreams.py`).
- **Datasets, benchmarks & arXiv SSOT**: `schema/datasets_benchmarks_ssot.json` (**269** active items = **144** corpora + **125** active benchmarks + **1** retracted tombstone `B46`, totaling 270 slots; reconciled with baseline `reports/catalog_readings.tsv` 176 rows), `schema/arxiv_verified_allowlist.json` (**898** verified arXiv IDs enforced by Guard N-01 `scripts/verify_arxiv_ids.py --check`; full scan scope & denylist contract in [`omni-release-and-ci`](../omni-release-and-ci/SKILL.md)), `reports/upstream_readings.json` (**29** commit-pinned repos / **49** files), `reports/benchmark_sources.json` (**94** sub-tables / **1,211** fields), and `reports/benchmark_followup.tsv` (**387** follow-up rows).
- **Specimens, CLI eval recipes & ecosystem**: `assets/configs/specimens/CONFIGS_MANIFEST.json` (**20** groups / **25** files of anonymously reproducible HF/GitHub config specimens, `budget_max_bytes: 122880`), `assets/annotations/specimens/SPECIMENS_MANIFEST.json` (**21** real-format audio/speech annotation specimens `SPEC-01..21`), `assets/eval_recipes/benchmarks_cli.json` (**60** reproducible multi-angle CLI evaluation recipes `Q-01..Q-60` across 16 diagnostic angles, zero hardcoded model scores, paired with `codes/recipes/eval_bench.py`), `reports/snapshots/2026-12.json` (**27** `api_lifecycle_notices`, **7** `sota_matrices`, **7** `commercial_voice_pricing_2026_12` rate cards, **29** `four_layer_license_gotchas`), **7** global audio AI regulations + **88** D2 extended models (`scripts/site_data_bundle.py`), and **4 + 4** Layer-4 ecosystem boards under `ecosystem/`.

## 1. Inventory & Authority

- **Lockfile & fetcher**: `codes/chapters/ch00/SOURCES.lock.json` (**278** repos = **267** GH + **11** HF; dual-date contract preserving untouched baseline `commit_verified_date` without fabricated re-verification) and `codes/chapters/ch00/upstream/fetch_upstreams.py` (exact filename—NOT `fetch_sources.py`; enforces `omitted_extension_count: 42` sparse exclusions = 41 binary/model/audio/video/archive extensions + `*.tar.*`).
- **5 license tiers across 278 repos**: **206** `permissive` + **4** `weak_copyleft` = **210** default fetchable; **2** `strong_copyleft` + **66** `non_commercial_research` = **68** opt-in isolated; **0** `closed_api_metadata_only` fetchable.
- **Compliance, maintainer governance & coverage mirrors**: `codes/chapters/ch00/COVERAGE{,_EN}.md`, `codes/chapters/ch00/THIRD_PARTY{,_EN}.md`, root `THIRD_PARTY.md`, `ecosystem/{README,pricing-and-tco,quarterly-selection,sunset-calendar}{,_EN}.md`, and `docs/maintainers/denylist-and-governance.md` (**21** manifest + **3** permanently banned = **24** denylisted arXiv IDs, 6 retired acronyms, disambiguation table, and canonical repo migrations).
- **Specimens & eval recipes**:
  - `assets/configs/specimens/CONFIGS_MANIFEST.json` (20 groups / 25 files; 16 required fields per entry; gated exclusions tracked explicitly).
  - `assets/annotations/specimens/SPECIMENS_MANIFEST.json` (21 specimens `SPEC-01..21` covering Kaldi, Lhotse, Praat TextGrid, NIST RTTM, STM/CTM, AVA-VAD, AudioSet Strong, WebVTT, Full-Duplex, WebDataset/Megatron, Audio-CoT Mask, MCP Rollback, DPO Counterfactual, RLVR Rubrics, Red-Team/PartialSpoof, WebRTC Telemetry, Hotword Diff, SOT vs RTTM, Music JAMS/ABC, AVSR Lip ROI, TTS SSML).
  - `assets/eval_recipes/benchmarks_cli.json` (60 recipes `Q-01..Q-60`, `no_hardcoded_scores: true`) and `assets/eval_recipes/demo_cards_v3.json`.
- **Snapshots & benchmark ledgers**: `reports/snapshots/2026-12.json` (**27** API lifecycle notices, **7** SOTA matrices, **7** commercial voice rate cards, **29** four-layer license gotchas anchored to `edition_cutoff_date: "2026-12-25"`; retired/sunset APIs are blocked from active production main tables by gate G7, which auto-exempts lines inside `<details>` blocks and lines explicitly tagged `sunset` / `deprecated` / `shutdown` / `已停服` / `历史归档`; feeds `ecosystem.html` via `scripts/site_data_bundle.py`), `reports/benchmark_sources.json`, `reports/benchmark_followup.tsv`, `reports/catalog_readings.tsv`, and `scripts/evidence_search.py` (import-only helper invoked by `scripts/stage_pages.py` with `scripts/evidence_search.html`, not a standalone CLI).

## 2. Lockfile & Four-Layer Licensing Rules

Every upstream entry tracks four distinct license layers: **code**, **weights**, **data**, and **dependencies**:

- `strong_copyleft`, `non_commercial_research`, and `closed_api_metadata_only` entries MUST keep `fetch_enabled: false`.
- Fetching opt-in tiers requires explicit CLI flags: `--allow-copyleft` for the **2** `strong_copyleft` repos and `--allow-non-commercial` for the **66** `non_commercial_research` repos; `closed_api_metadata_only` entries are unconditionally refused and never fetchable.
- `fetch_upstreams.py` performs source-only sparse checkouts into `codes/chapters/ch00/upstream/_downloads/`. NEVER install, import, build, or execute `_downloads/`, and NEVER re-license upstream or vendored files.

## 3. Fragile Pin Traps, Tombstone Policy & De-Line-Locked `HB-06` Workflow

- **Upstream commit bumps**: bumping `commit_sha` in `SOURCES.lock.json` for any of the **29** repos tracked in `reports/upstream_readings.json` invalidates `review_evidence.py --check` (`stale reading`) and `check_pin()` on GitHub-backed claims in `reports/claim_readings.json`. Re-read the target upstream files at the new SHA and update both ledgers in the same commit.
- **Tombstone preservation (`B46`)**: `schema/datasets_benchmarks_ssot.json` retains retracted benchmark `B46` as an explicit tombstone (`tombstones: 1`, `target_active_v3: 269`, `datasets_benchmarks_total_slots: 270`)—never reuse retracted slot IDs or silently delete tombstones.
- **`HB-06` key-anchored verification**: on the post-`v3.0.0` single-`main` bilingual maintenance baseline, `codes/chapters/ch00/research{,_en}/06_benchmarks_errata_and_licenses.md` uses key-anchored verification (`D01..`, `B01..`, repo ID, and benchmark matrix cell) rather than absolute line-range locks. When `HB-06`, `schema/datasets_benchmarks_ssot.json`, or its ledgers change, keep `reports/catalog_readings.tsv`, `schema/counts_ssot.json`, `reports/bilingual_readings.json` (if any H2 heading changes), and `scripts/stage_pages.py` staging integrity synchronized.
- **Release-barrier ledger sync**: before committing or cutting bilingual releases on `main`, synchronize `reports/catalog_readings.tsv` and `reports/paper_readings.tsv` spans for unchanged passages via `.venv/bin/python scripts/relocate_evidence_lines.py --ledgers catalog,paper --apply` (followed by `--check`), and re-verify primary sources whenever cell values or factual passages changed.

## 4. Cross-Pipeline Blast Radius

- **Quantitative figures** (see [`omni-figure-pipeline`](../omni-figure-pipeline/SKILL.md) §6): `codes/chapters/ch00/SOURCES.lock.json` invalidates `fig68`; `reports/snapshots/2026-12.json` invalidates `fig26/49/52/53/67`; `reports/benchmark_sources.json` invalidates `fig26/67` (plus EN twins).
- **Static course sites, Wave-0 guards & 9-volume PDFs** (see [`omni-release-and-ci`](../omni-release-and-ci/SKILL.md) §2):
  - `reports/snapshots/2026-12.json` invalidates **BOTH `site{,_en}/` AND PDF volumes** (hashed by `scripts/build_pdf.py:pdf_source_digest()`) **plus 5 quant figures** (`fig26/49/52/53/67` and EN twins);
  - `codes/chapters/ch00/research{,_en}/06_benchmarks_errata_and_licenses.md` (`HB-06`) invalidates **BOTH `site{,_en}/` AND the handbook PDF volume** (`vol8_handbooks_workshops`);
  - `codes/chapters/ch00/SOURCES.lock.json`, `schema/datasets_benchmarks_ssot.json`, and `schema/arxiv_verified_allowlist.json` feed `schema/counts_ssot.json`, Guard N-01/N-02, and `site{,_en}/` (`ecosystem.html`); updating `schema/counts_ssot.json` directly invalidates `site{,_en}/` (`site_source_digest`) and requires rebuilding both static course sites (`scripts/build_site.py` and `scripts/build_site_en.py`).

## 5. Verification Commands

```bash
# 1. Verify 278-repo lockfile schema, tiers & offline metadata report
.venv/bin/python codes/chapters/ch00/upstream/fetch_upstreams.py --verify --report

# 2. Run Wave-0 arXiv, counts/dataset SSOT & arithmetic guards (N-01..N-03)
.venv/bin/python scripts/verify_arxiv_ids.py --check
.venv/bin/python scripts/sync_counts_ssot.py --check
.venv/bin/python scripts/audit_arithmetic_consistency.py --strict

# 3. Verify claim/upstream/paper ledgers, line-relocation spans & semantic fact preservation
.venv/bin/python scripts/review_evidence.py --check
.venv/bin/python scripts/relocate_evidence_lines.py --ledgers catalog,paper --check
.venv/bin/python scripts/audit_fact_preservation.py --baseline-ref HEAD --mode check

# 4. Verify 7 SOTA matrices (94 sub-tables / 1,211 fields), 387 follow-up rows & HB-06 catalog pins
.venv/bin/python scripts/benchmark_evidence.py
.venv/bin/python scripts/review_benchmark_cells.py

# 5. Run lockfile, benchmark, SSOT, Wave-0 & paper-reading unit tests
.venv/bin/python scripts/sync_ssot_artifacts.py --check
.venv/bin/python -m unittest tests/test_codes_ch00.py tests/test_quality_gates_adversarial.py tests/test_benchmark_sources.py tests/test_claim_evidence.py tests/test_benchmark_followup.py tests/test_paper_readings.py tests/test_v2_ssot_and_lint.py tests/test_v3_fact_guards.py
```
