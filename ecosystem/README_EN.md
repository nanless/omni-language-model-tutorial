# Layer-4 Live Ecosystem Board (`ecosystem/`)

🌐 [简体中文](README.md) ｜ **English**

This directory houses the **Layer-4 live ecosystem and quarterly decision boards** for *Omni and Speech Language Model Tutorial* (data snapshot as of `2026-12-25`). It is decoupled by information half-life from the stable printed core chapters (Layer 1), source-code research handbooks (Layer 2), and machine-readable evidence ledgers (Layer 3).

## Quarterly Board Index (`2026-12-25` Snapshot)

This directory provides three standalone bilingual quarterly boards (4 + 4 documents including this index). Every commercial list rate, lifecycle cutoff, quantitative matrix, and four-layer license tally is single-sourced from [`reports/snapshots/2026-12.json`](../reports/snapshots/2026-12.json) and [`SOURCES.lock.json`](../codes/chapters/ch00/SOURCES.lock.json), with parameterized models explicitly tagged `[Parameterized Estimate]`:

| Quarterly Board | Core Coverage | Primary Audience | Refresh Cadence |
| --- | --- | --- | --- |
| [`pricing-and-tco_EN.md`](pricing-and-tco_EN.md) | Three-track commercial voice API pricing, implicit caching and $O(K^2)$ curves (Figures 52 and 53), diurnal utilization, and `1x A800` / `1x L4` / `2x H100` self-hosted TCO break-even math | Tech leads, architects, FinOps reviewers, and infrastructure engineers | Quarterly (or immediately on major rate shifts) |
| [`quarterly-selection_EN.md`](quarterly-selection_EN.md) | `2026 Q4` seven-track practical selection matrix, four-layer open-source license traffic light across `278` pinned repos (`L01–L29`), and six common selection pitfalls | ML leads, voice backend engineers, and compliance reviewers | Quarterly |
| [`sunset-calendar_EN.md`](sunset-calendar_EN.md) | Full timeline of all `27` API lifecycle notices, permanent shutdown archives, `90`-day red-alert cutoffs and price hikes, active GA endpoints, and five-step safe migration checklist | On-call engineers, voice gateway maintainers, and architects | Monthly / quarterly |

## Scope and Publication Policy

- **Online and repository only, excluded from printed PDFs**: Content in this directory tracks fast-moving commercial rates, open-source releases, API sunset notices, and compliance status. It serves GitHub browsing and the static course-site ecosystem workbench (`ecosystem.html`), and is never compiled into printed PDF volumes under `dist/` so bound books never go stale from price or endpoint churn.
- **Date-stamped primary provenance**: Every ecosystem entry, model status, benchmark figure, and unit rate carries an explicit capture date and links back to primary repositories, release notes, or technical reports. Commercial list prices, open-source measurements, and parameterized TCO estimates remain strictly separated from long-lived Layer-1 conceptual derivations.
- **Separation from `reports/` evidence ledgers**: This directory holds reader-facing and site-facing quarterly boards only. Machine-readable audit baselines, JSON snapshots, and conservation ledgers live under `reports/` (indexed in [`docs/evidence-review.md#english`](../docs/evidence-review.md#english) with the active snapshot at [`reports/snapshots/2026-12.json`](../reports/snapshots/2026-12.json)), while executable multi-angle evaluation recipes live in [`assets/eval_recipes/benchmarks_cli.json`](../assets/eval_recipes/benchmarks_cli.json).

## Related Entry Points

- Repository collaboration contract and four-layer architecture: [`AGENTS_EN.md`](../AGENTS_EN.md)
- `2026-12-25` commercial pricing, lifecycle, and seven-track snapshot: [`reports/snapshots/2026-12.json`](../reports/snapshots/2026-12.json)
- Upstream `278`-repository four-layer license lockfile: [`codes/chapters/ch00/SOURCES.lock.json`](../codes/chapters/ch00/SOURCES.lock.json)
- `60`-question, `16`-angle practical evaluation CLI registry: [`assets/eval_recipes/benchmarks_cli.json`](../assets/eval_recipes/benchmarks_cli.json)
- Documentation index and maintainer governance ledgers: [`docs/README.md`](../docs/README.md)
