---
name: omni-upstream-and-benchmarks
description: >-
  Guides upstream repository pinning in SOURCES.lock.json, four-layer license
  compliance via fetch_upstreams.py, commit-pinned upstream passage readings,
  date-stamped SOTA snapshots, benchmark cell verification, and the HB-06
  176-row dataset and benchmark catalog. Activate when modifying lockfiles,
  upstream SHAs, snapshots, benchmark ledgers, or HB-06 tables. Do not use for
  chapter style lint, figure generation, or PDF/site releases.
---

# Omni Upstreams, Licensing & Benchmarks Runbook

Ground truth: `edition_cutoff_date: "2026-12-25"` (single source of truth in `scripts/book_manifest.json`), **268** locked upstream repos (**259** GitHub + **9** Hugging Face in `codes/chapters/ch00/SOURCES.lock.json`, `schema_version: 2.1`, `verified_date: "2026-12-25"` vs historical baseline `commit_verified_date: "2026-12-15"`, `omitted_extension_count: 42` in `fetch_upstreams.py`, **9** categories, **5** license tiers), **29** commit-pinned upstream reading records across **49** files (`reports/upstream_readings.json`), `reports/snapshots/2026-12.json` (**27** `api_lifecycle_notices`, expanded to **28** in `scripts/site_data_bundle.py`, **7** `sota_matrices`, **7** `commercial_voice_pricing_2026_12` rate cards, **29** `four_layer_license_gotchas`), ecosystem bundle extensions in `scripts/site_data_bundle.py` (**88** D2 extended models `extended_catalog` + **7** global audio AI regulations `regulations`), **94** benchmark sub-tables / **1,211** fields (`reports/benchmark_sources.json`), **387** follow-up rows (`reports/benchmark_followup.tsv`), and **176** catalog rows (`D01–D88` + `B01–B88` in `reports/catalog_readings.tsv`).

## 1. Inventory & Authority

- **Lockfile & fetcher**: `codes/chapters/ch00/SOURCES.lock.json` (**268** repos = **259** GH + **9** HF; dual-date contract: `verified_date: "2026-12-25"` covers the incremental audit and 17 newly live-verified 2025–2026 repos, while untouched baseline entries preserve `commit_verified_date: "2026-12-15"` without fabricated re-verification) and `codes/chapters/ch00/upstream/fetch_upstreams.py` (exact filename—NOT `fetch_sources.py`; enforces `omitted_extension_count: 42` sparse exclusions = 41 binary/model/audio/video/archive extensions + `*.tar.*`).
- **5 license tiers across 268 repos**: **197** `permissive` + **4** `weak_copyleft` = **201** default fetchable; **2** `strong_copyleft` (`C9-08`, `C4-07`) + **65** `non_commercial_research` = **67** opt-in only; **0** `closed_api_metadata_only` fetchable.
- **Compliance, maintainer governance & coverage mirrors**: `codes/chapters/ch00/COVERAGE{,_EN}.md`, `codes/chapters/ch00/THIRD_PARTY{,_EN}.md`, root `THIRD_PARTY.md`, and `docs/maintainers/denylist-and-governance.md` (21 denylisted arXiv IDs, 6 retired acronyms, disambiguation table, and 18 canonical repo migrations maintained separately from `HB-06`).
- **Snapshots & benchmark ledgers**: `reports/snapshots/2026-12.json` (**27** API lifecycle notices, merged to **28** in `scripts/site_data_bundle.py` alongside **88** D2 `extended_catalog` models and **7** global audio AI `regulations`, **7** SOTA matrices, **7** commercial voice rate cards, and **29** four-layer license gotchas anchored to `edition_cutoff_date: "2026-12-25"`; retired/sunset APIs are blocked from active production main tables by gate G7; feeds the 6-Tab `ecosystem.html` dashboard via `scripts/site_data_bundle.py`), `reports/benchmark_sources.json` (**94** sub-tables / **1,211** fields), `reports/benchmark_followup.tsv` (**387** rows), `reports/catalog_readings.tsv` (**176** rows), and `scripts/evidence_search.py` (import-only helper invoked by `scripts/stage_pages.py` with `scripts/evidence_search.html`, not a standalone CLI).

## 2. Lockfile & Four-Layer Licensing Rules

Every upstream entry tracks four distinct license layers: **code**, **weights**, **data**, and **dependencies**:

- `strong_copyleft`, `non_commercial_research`, and `closed_api_metadata_only` entries MUST keep `fetch_enabled: false`.
- Fetching opt-in tiers requires explicit CLI flags: `--allow-copyleft` for the **2** `strong_copyleft` repos and `--allow-non-commercial` for the **65** `non_commercial_research` repos; `closed_api_metadata_only` entries are unconditionally refused and never fetchable.
- `fetch_upstreams.py` performs source-only sparse checkouts into `codes/chapters/ch00/upstream/_downloads/`. NEVER install, import, build, or execute `_downloads/`, and NEVER re-license upstream or vendored files.

## 3. Fragile Pin Traps & De-Line-Locked `HB-06` Workflow

- **Upstream commit bumps**: bumping `commit_sha` in `SOURCES.lock.json` for any of the **29** repos tracked in `reports/upstream_readings.json` invalidates `review_evidence.py --check` (`stale reading`) and `check_pin()` on GitHub-backed claims in `reports/claim_readings.json`. Re-read the target upstream files at the new SHA and update both ledgers in the same commit.
- **`HB-06` key-anchored verification (`zh_rewrite` & `bilingual_release`)**: `codes/chapters/ch00/research{,_en}/06_benchmarks_errata_and_licenses.md` uses key-anchored verification (`D01–D88`, `B01–B88`, repo ID, and benchmark matrix cell) rather than absolute line-range locks across both `zh_rewrite` and `bilingual_release`—you may insert, reorganize, or update rows in `HB-06` once verified against primary sources. When `HB-06` or its ledgers change, keep `reports/catalog_readings.tsv`, `reports/bilingual_readings.json` (if any H2 heading changes), and `scripts/stage_pages.py` staging integrity synchronized.
- **Release-barrier ledger sync**: before release (`bilingual_release`), synchronize `reports/catalog_readings.tsv` and `reports/paper_readings.tsv` spans for unchanged passages via `.venv/bin/python scripts/relocate_evidence_lines.py --ledgers catalog,paper --apply` (followed by `--check`), and re-verify primary sources whenever cell values or factual passages changed.

## 4. Cross-Pipeline Blast Radius

- **Quantitative figures** (see [`omni-figure-pipeline`](../omni-figure-pipeline/SKILL.md) §6): `codes/chapters/ch00/SOURCES.lock.json` invalidates `fig68`; `reports/snapshots/2026-12.json` invalidates `fig26/49/52/53/67`; `reports/benchmark_sources.json` invalidates `fig26/67` (plus EN twins).
- **Static course sites & three-volume PDFs** (see [`omni-release-and-ci`](../omni-release-and-ci/SKILL.md) §2):
  - `reports/snapshots/2026-12.json` invalidates **BOTH `site{,_en}/` AND ALL 3 volumes of `dist/*.pdf`** (hashed directly by `scripts/build_pdf.py:pdf_source_digest()`) **plus 5 quant figures** (`fig26/49/52/53/67` and EN twins);
  - `codes/chapters/ch00/research{,_en}/06_benchmarks_errata_and_licenses.md` (`HB-06`) invalidates **BOTH `site{,_en}/` AND Vol. II PDF** (`vol2_frontiers_handbooks`);
  - `codes/chapters/ch00/SOURCES.lock.json` alone invalidates **ONLY `site{,_en}/`** (including `ecosystem.html` data bundles) and does **not** directly invalidate PDF digests unless `fig68` PNGs are also rebuilt.

## 5. Verification Commands

```bash
# 1. Verify 268-repo lockfile schema, tiers & offline metadata report
.venv/bin/python codes/chapters/ch00/upstream/fetch_upstreams.py --verify --report

# 2. Verify claim_readings.json + upstream_readings.json + paper_readings.tsv + reference_titles.json,
#    line-relocation spans (catalog + paper), and semantic fact preservation (MUST pass --baseline-ref HEAD
#    to enable per-chapter number+unit diffing and Formula Diff Guard)
.venv/bin/python scripts/review_evidence.py --check
.venv/bin/python scripts/relocate_evidence_lines.py --ledgers catalog,paper --check
.venv/bin/python scripts/audit_fact_preservation.py --baseline-ref HEAD --mode check

# 3. Verify 7 SOTA matrices (94 sub-tables / 1,211 fields), 387 follow-up rows & 176 HB-06 catalog pins
.venv/bin/python scripts/benchmark_evidence.py
.venv/bin/python scripts/review_benchmark_cells.py

# 4. Run lockfile, benchmark, SSOT & paper-reading unit tests
.venv/bin/python scripts/sync_ssot_artifacts.py --check
.venv/bin/python -m unittest tests/test_codes_ch00.py tests/test_quality_gates_adversarial.py tests/test_benchmark_sources.py tests/test_claim_evidence.py tests/test_benchmark_followup.py tests/test_paper_readings.py tests/test_v2_ssot_and_lint.py
```
