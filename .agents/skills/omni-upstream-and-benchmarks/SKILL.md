---
name: omni-upstream-and-benchmarks
description: >-
  Guides upstream repository pinning in SOURCES.lock.json, four-layer license
  compliance via fetch_upstreams.py, commit-pinned upstream passage readings,
  date-stamped SOTA snapshots, benchmark cell verification, and the HB-06
  176-row dataset and benchmark catalog. Activate when modifying lockfiles,
  upstream SHAs, snapshots, benchmark ledgers, or HB-06 tables.
---

# Omni Upstreams, Licensing & Benchmarks Runbook

Ground truth: **251** locked upstream repos (`codes/chapters/ch00/SOURCES.lock.json`, `schema_version: 2.1`, **9** categories, **5** license tiers), **29** commit-pinned upstream reading records across **49** files (`reports/upstream_readings.json`), **7** SOTA matrices / **1,154** fields (`reports/benchmark_sources.json`), **360** follow-up rows (`reports/benchmark_followup.tsv`), and **176** catalog rows (`D01–D88` + `B01–B88` in `reports/catalog_readings.tsv`).

## 1. Inventory & Authority

- **Lockfile & fetcher**: `codes/chapters/ch00/SOURCES.lock.json` and `codes/chapters/ch00/upstream/fetch_upstreams.py` (exact filename—NOT `fetch_sources.py`).
- **5 license tiers across 251 repos**: **184** `permissive` + **4** `weak_copyleft` = **188** default fetchable; **2** `strong_copyleft` (`C9-08`, `C4-07`) + **61** `non_commercial_research` = **63** opt-in only; **0** `closed_api_metadata_only` fetchable.
- **Compliance & coverage mirrors**: `codes/chapters/ch00/COVERAGE{,_EN}.md`, `codes/chapters/ch00/THIRD_PARTY{,_EN}.md`, and root `THIRD_PARTY.md`.
- **Snapshots & benchmark ledgers**: `reports/snapshots/2026-12.json` (volatile pricing/leaderboards), `reports/benchmark_sources.json`, `reports/benchmark_followup.tsv`, `reports/catalog_readings.tsv`, and `scripts/evidence_search.py` (renders the offline searchable evidence index from all ledgers).

## 2. Lockfile & Four-Layer Licensing Rules

Every upstream entry tracks four distinct license layers: **code**, **weights**, **data**, and **dependencies**:

- `strong_copyleft`, `non_commercial_research`, and `closed_api_metadata_only` entries MUST keep `fetch_enabled: false`.
- Fetching `strong_copyleft` repos requires explicit opt-in via `--allow-copyleft`; never enable them by default.
- `fetch_upstreams.py` performs source-only sparse checkouts into `codes/chapters/ch00/upstream/_downloads/`. NEVER install, import, build, or execute `_downloads/`, and NEVER re-license upstream or vendored files.

## 3. Fragile Pin Traps

- **Upstream commit bumps**: bumping `commit_sha` in `SOURCES.lock.json` for any of the **29** repos tracked in `reports/upstream_readings.json` immediately breaks `review_evidence.py --check` (`stale reading`) and `check_pin()` on GitHub-backed claims in `reports/claim_readings.json`. Re-read the target upstream files at the new SHA and update both ledgers in the same commit.
- **`reports/catalog_readings.tsv` exact-line + exact-text pin**: pins ALL **176** catalog rows (`D01–D88`, `B01–B88`) in `codes/chapters/ch00/research{,_en}/06_benchmarks_errata_and_licenses.md` at exact line numbers **`L56–L317`** AND hashes the exact raw Markdown row text including punctuation. Meanwhile `reports/paper_readings.tsv` pins lines up to **`L588` ZH / `L592` EN** in `HB-06`.
- **Never insert or delete lines above `L592` in `HB-06`** without simultaneously updating line spans and recomputing SHA-256 digests in BOTH `reports/catalog_readings.tsv` and `reports/paper_readings.tsv`.

## 4. Cross-Pipeline Blast Radius

| Modified Upstream / Benchmark File | Invalidated Downstream Outputs | Required Follow-Up |
|---|---|---|
| `codes/chapters/ch00/SOURCES.lock.json` | `fig68` (`PART2_LOCKFILE_INPUTS`) + EN twin | Rebuild Part 2 + EN figures |
| `reports/snapshots/2026-12.json` | `fig26`, `fig49`, `fig52`, `fig53`, `fig67` + EN twins | Rebuild Part 1/2 + EN figures |
| `reports/benchmark_sources.json` | `fig26`, `fig67` (`ASR_TABLE_INPUTS`) + EN twins | Rebuild Part 1/2 + EN figures |
| `codes/chapters/ch00/research{,_en}/06_*.md` (`HB-06`) | `site/` and `site_en/` digests (PDFs unaffected) | Rebuild `build_site.py` & `build_site_en.py` |

## 5. Verification Commands

```bash
# 1. Verify 251-repo lockfile schema, tiers & offline metadata report
.venv/bin/python codes/chapters/ch00/upstream/fetch_upstreams.py --verify --report

# 2. Verify claim_readings.json + upstream_readings.json + paper_readings.tsv
.venv/bin/python scripts/review_evidence.py --check

# 3. Verify 7 SOTA matrices, 360 follow-up rows & 176 HB-06 catalog pins
.venv/bin/python scripts/benchmark_evidence.py
.venv/bin/python scripts/review_benchmark_cells.py

# 4. Run lockfile, benchmark & paper-reading unit tests
.venv/bin/python -m unittest tests/test_upstream_lockfile.py tests/test_benchmark_followup.py tests/test_paper_readings.py
```
