# Reading checks for the three-volume PDF editions

[简体中文](pdf-reading-check.md)

## Comparing two builds

Keep both final PDFs of one language and volume as `original.pdf` and `rebuilt.pdf`. For a reproducibility test, use separate clean directories with the same sources, build date, dependencies, browser and fonts. Archive both PDFs with the JSON output below. A size difference, the original checksum and screenshots alone cannot recover the first differing object.

```bash
.venv/bin/python scripts/compare_pdf_editions.py original.pdf rebuilt.pdf > comparison.json
.venv/bin/python -m unittest tests.test_pdf_comparison
```

Read `byte_equal` first. Identical files skip duplicate parsing. For other pairs, `first_byte_difference` gives the zero-based offset. The cross-reference tables identify the corresponding physical objects in `physical_details`. When both are object streams, `packed_member_difference` can also locate the first differing member after decompression. Object numbers identify storage locations within a file.

Then inspect `checked_semantics_equal` and `semantic_difference`. For example, `page/2/annotation/0` means the first annotation on page 2 and `tags/K/0` means the first child of the structure root. The comparison covers bookmark and link targets, structure and reverse associations, spoken text, page geometry, paint streams, embedded font programs and mappings, images and nested graphics. It reports the first differing record. Matching records give exit code 0 by default. Add `--require-byte-equal` to reject changes in storage as well.

This diagnostic targets the book's generated PDFs. Matching records cannot establish agreement on all metadata, visual appearance or screen-reader behavior. Run both publication checks before release.

## Current Edition 2.0 three-volume PDF baseline (6 volumes + 2 compatible main files)

All six PDF/UA volumes use the `2026-12-25` edition cutoff and build date (measured on the `2026-12-28` final release build). Two default compatible main files ([`dist/omni-lm-tutorial.pdf`](../dist/omni-lm-tutorial.pdf) and [`dist/omni-lm-tutorial-en.pdf`](../dist/omni-lm-tutorial-en.pdf)) are emitted alongside the series and are byte-identical to their respective Volume I files. All six volumes pass PDF/UA-1 with `min_CTM=0.7500`, zero Kangxi radical corruption, and zero orphan wraps.

- **Chinese three-volume total**: **1,002 pages** · `48.61 MiB` (`49,776.6 KiB`) · `764` bookmarks · `8,952` `/Formula` and `/ActualText` nodes · `min_CTM=0.7500` across all volumes
- **English three-volume total**: **1,056 pages** · `41.23 MiB` (`42,223.9 KiB`) · `764` bookmarks · `8,897` `/Formula` and `/ActualText` nodes · `min_CTM=0.7500` across all volumes

| Language & Volume | Output Path | Pages | Size (KiB / B) | Bookmarks (L1/L2/L3) | `/Formula` · `/LBody` | Internal / External Links | `/SourceDigest` | SHA-256 (verified baseline) |
|---|---|---:|---:|---:|---:|---:|---|---|
| Chinese Vol. I (byte-identical to `dist/omni-lm-tutorial.pdf`) | [`dist/omni-lm-tutorial-vol1.pdf`](../dist/omni-lm-tutorial-vol1.pdf) | **449** | `27.00 MiB` (`27,648.8 KiB` / `28,312,414 B`) | `430` (19/115/296) | `4,128` · `682` | `885` / `1,333` | `10bfdd734f23` | `541447f0a4c2bb7a58ad49b9b330d95e6cf1302e3aa38fcda6ccd263708efe5e` |
| Chinese Vol. II (Frontiers & Handbooks) | [`dist/omni-lm-tutorial-vol2.pdf`](../dist/omni-lm-tutorial-vol2.pdf) | **244** | `12.12 MiB` (`12,406.2 KiB` / `12,703,941 B`) | `239` (12/74/153) | `1,034` · `407` | `341` / `816` | `8b7f79d83ff9` | `c71daa364db257ca8570660a70d488dc818a8cb79816381a62e1a1e448853365` |
| Chinese Vol. III (Workbook & Reference) | [`dist/omni-lm-tutorial-vol3.pdf`](../dist/omni-lm-tutorial-vol3.pdf) | **309** | `9.49 MiB` (`9,721.5 KiB` / `9,954,858 B`) | `95` (26/25/44) | `3,790` · `650` | `386` / `438` | `7063220f5594` | `db0b0ab2c1a1109ba184cb0418167107919fcf8ded656d9e9f53f6b7fe6e2d55` |
| English Vol. I (byte-identical to `dist/omni-lm-tutorial-en.pdf`) | [`dist/omni-lm-tutorial-en-vol1.pdf`](../dist/omni-lm-tutorial-en-vol1.pdf) | **481** | `23.56 MiB` (`24,129.6 KiB` / `24,708,708 B`) | `430` (19/115/296) | `4,094` · `750` | `872` / `1,350` | `baca34a18ce7` | `6eeb61a3c3fd216e0f66dac14b795dbde68cb69ae43f22fce9449f3e365e924f` |
| English Vol. II (Frontiers & Handbooks) | [`dist/omni-lm-tutorial-en-vol2.pdf`](../dist/omni-lm-tutorial-en-vol2.pdf) | **256** | `9.25 MiB` (`9,474.3 KiB` / `9,701,701 B`) | `239` (12/74/153) | `1,005` · `400` | `369` / `827` | `bd517d4d10ef` | `595a1e7aa9ceb38188136ef1c21e1fd2f610bcdf623ead7557afabc39700067b` |
| English Vol. III (Workbook & Reference) | [`dist/omni-lm-tutorial-en-vol3.pdf`](../dist/omni-lm-tutorial-en-vol3.pdf) | **319** | `8.42 MiB` (`8,620.0 KiB` / `8,826,872 B`) | `95` (26/25/44) | `3,798` · `652` | `345` / `463` | `6fdf506b8afa` | `1834bd4aafa4979e4745787f3ba85367ab50434df290d7f137b2116044ed40fd` |

> **Digest & tag note**: `/ActualText` counts match `/Formula` 1:1 in every volume, and `min_CTM=0.7500` holds across all six volumes. `/SourceDigest` identifies the build inputs, and SHA-256 verifies downloaded bytes. The values above were measured on the real `2026-12-28` build; both default compatible main files are byte-identical to the Volume I file of their language. After any final rebuild following manuscript edits, record the exact digests measured on the release commit.

## Edition 2.0 physical page inspection log

The physical page numbers below refer to the current verified Edition 2.0 three-volume build (edition date `2026-12-25`, verified `2026-12-28`), counting each volume cover as page `1`. On every release rebuild, log the commit, build date, all six file hashes, page counts, sizes, operating system, browser, fonts, and screen-reader versions; inspect at 100% and 200%. Raster visual inspection verifies static page layout only; live screen-reader testing, accessible reflow, and physical printing remain marked unverified until actually performed.

The table lists only the pages that were actually rendered to PNG and viewed for this build; pages that were not viewed are not listed.

| Volume & Sampled Physical Page | Checked Content | Visual Raster Check | Screen Reader / Print |
|---|---|---|---|
| Chinese Vol. I `p.21` | Quickstart closing page (web prev/next bar stripped; clean full-page close) | Passed | Unverified |
| Chinese Vol. I `p.22` | Ch. 0 opening page (zero sparse orphan page; pacing & 4-parts callouts intact) | Passed | Unverified |
| Chinese Vol. I `p.219` | Ch. 7 §7.4.1 TSR / ATT stacked comparison block | Passed | Unverified |
| English Vol. I `p.238` | Ch. 7 §7.4.1 stacked comparison block (English edition) | Passed | Unverified |
| English Vol. I `p.321` | Ch. 10 three-element transaction closed-loop figure | Passed | Unverified |
| English Vol. II `p.20` | Ch. 17 figures 133 / 73 and the `47.8% -> …` line | Passed | Unverified |

These six pages were rendered to PNG and inspected by eye; no overlapping lines, broken SVGs, orphan wraps, or corrupted CJK/Kangxi radical glyphs (`U+2E80–U+2FDF`) were seen. `min_CTM=0.7500` across all six volumes comes from the build gate, not from these six pages. All other pages rely on the build gates and automatic audits and were not inspected one by one. For failures, record the page, visible or spoken symptom, reproduction steps, and retest. In a disposable copy, remove one figure description or swap two formula descriptions to confirm that the difference is detectable even when appearance is unchanged. File comparisons alone cannot certify screen-reader usability.

## Overwide `<pre>` blocks and the wrap audit

When a `<pre>` block (code, aligned ASCII diagrams, rule lines) is wider than the A4 text column, the build first shrinks its font size automatically, down to a floor of `9 px`. Lines that still do not fit at the floor wrap with `pre-wrap`. A wrap can split a rule line in two, so `scripts/pdf_wrap_audit.py` scans the compiled PDFs read-only for a stray fragment made only of rule characters directly under a full-width rule, and lists each suspicious page. The current six volumes show `0` hits. The script detects only this one kind of break and does not cover other layout problems.

```bash
.venv/bin/python scripts/pdf_wrap_audit.py
```

## Known open item

- **Ch. 7 §7.4.2**: on a few lines containing inline math, the right end sits close to the edge of the text column in the rendered image. This has not been confirmed with a reliable method as either a real overflow or a visual impression of the raster, so it is recorded neither as "zero clipping" nor as a defect. It should be decided later with a method that reads the actual right boundary of the text.
